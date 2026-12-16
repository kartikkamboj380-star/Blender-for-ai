# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Asset streaming + memory-aware cache.

The goal: a scene may reference far more texture/geometry data than fits in RAM, and a long
animation must not grow the process footprint frame after frame. This module provides the
:class:`AssetStream` -- an LRU cache keyed by (asset, mip level) that:

* loads a **mip pyramid level lazily** and only what the current render resolution needs;
* keeps a hard byte budget, evicting least-recently-used entries and reporting it;
* stores decoded tiles on disk in a compressed cache (``.kartikcache``) so re-renders after a
  worker recycle are cheap instead of re-decoding everything;
* exposes the counters the UI/memory gauge and ``kas.memory_report()`` display.

The Blender backend cooperates with it by setting ``image.user_bytes``/mipmaps,
``cycles.texture_limit`` and by unloading image datablocks between chunks.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from .errors import MemoryBudgetError
from .memory import MB, detect_machine, rss_mb

__all__ = ["AssetStream", "AssetHandle", "CacheStats", "default_stream", "reset_default_stream"]


@dataclass
class CacheStats:
    loads: int = 0
    hits: int = 0
    evictions: int = 0
    discards: int = 0
    bytes_resident: int = 0
    peak_bytes: int = 0
    disk_hits: int = 0
    total_requested_bytes: int = 0
    _t0: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        hit_rate = self.hits / max(1, self.hits + self.loads)
        return {
            "loads": self.loads, "hits": self.hits, "evictions": self.evictions,
            "discards": self.discards, "disk_hits": self.disk_hits,
            "resident_mb": round(self.bytes_resident / MB, 2),
            "peak_mb": round(self.peak_bytes / MB, 2),
            "hit_rate": round(hit_rate, 3),
            "uptime_s": round(time.time() - self._t0, 1),
        }


@dataclass
class AssetHandle:
    """A pinned asset: the caller must ``release()`` (or use it as a context manager)."""

    key: str
    nbytes: int
    mip: int
    data: Any
    stream: "AssetStream | None" = None
    meta: dict = field(default_factory=dict)

    def release(self) -> None:
        """Unpin this handle (the counterpart of ``get(pin=True)``)."""
        if self.stream is not None:
            self.stream.release(self.key)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.stream is not None:
            self.stream.release(self.key)
        return False


def _mip_bytes(width: int, height: int, bpp: int, mip: int) -> int:
    w, h = max(1, width >> mip), max(1, height >> mip)
    return w * h * bpp


def _tile_size(arr: np.ndarray) -> int:
    return int(arr.nbytes)


class AssetStream:
    """Budgeted, thread-safe, LRU asset cache with an optional on-disk tile store."""

    def __init__(self, budget_mb: float | None = None, cache_dir: str | None = None,
                 compress: str = "zlib", verbose: bool = False):
        machine = detect_machine()
        self.budget = int((budget_mb or max(128.0, machine.effective_ram_mb * 0.20)) * MB)
        self.cache_dir = cache_dir or os.environ.get("KARTIK_CACHE_DIR") or None
        self.compress = compress
        self.verbose = verbose
        self._lock = threading.RLock()
        self._mem: OrderedDict[str, tuple[np.ndarray, dict]] = OrderedDict()
        self._res: dict[str, int] = {}
        self._pins: dict[str, int] = {}
        self.stats = CacheStats()
        self._resident = 0

    # -- introspection ------------------------------------------------------
    @property
    def resident_bytes(self) -> int:
        return self._resident

    @property
    def free_bytes(self) -> int:
        """Headroom left in the cache (a property, like ``resident_bytes``)."""
        return max(0, self.budget - self._resident)

    def report(self) -> dict:
        with self._lock:
            return {
                "budget_mb": round(self.budget / MB, 1),
                "resident_mb": round(self._resident / MB, 2),
                "entries": len(self._mem),
                "pinned": sum(1 for v in self._pins.values() if v > 0),
                "cache_dir": self.cache_dir,
                "rss_mb": round(rss_mb(), 1),
                **self.stats.as_dict(),
            }

    # -- core ---------------------------------------------------------------
    def key_for(self, name: str, mip: int = 0, kind: str = "texture") -> str:
        return f"{kind}:{name}:m{mip}"

    def get(self, name: str, loader: Callable[[], np.ndarray], *, mip: int = 0,
            kind: str = "texture", meta: dict | None = None, pin: bool = False) -> AssetHandle:
        """Return a handle to ``name`` at ``mip``, loading/decoding only on a miss."""
        key = self.key_for(name, mip, kind)
        with self._lock:
            entry = self._mem.get(key)
            if entry is not None:
                self._mem.move_to_end(key)
                self.stats.hits += 1
                if pin:
                    self._pins[key] = self._pins.get(key, 0) + 1
                return AssetHandle(key=key, nbytes=entry[0].nbytes, mip=mip, data=entry[0],
                                   stream=self, meta=entry[1])
        data, m = self._load_from_disk(name, mip, kind)
        if data is None:
            data = loader()
            m = dict(meta or {})
            self.stats.loads += 1
        else:
            m = {**(meta or {}), **m}
            self.stats.disk_hits += 1
        data = np.ascontiguousarray(data)
        need = int(data.nbytes)
        self.stats.total_requested_bytes += need
        if need > self.budget:
            raise MemoryBudgetError(
                f"asset {name!r} at mip {mip} is {need / MB:.1f}MB but the whole stream budget "
                f"is {self.budget / MB:.1f}MB -- lower the resolution or raise memory.max_texture_mb",
                requested_mb=need / MB, budget_mb=self.budget / MB,
            )
        self._ensure_room(need)
        with self._lock:
            self._mem[key] = (data, m)
            self._res[key] = need
            self._resident += need
            self._pins[key] = self._pins.get(key, 0) + (1 if pin else 0)
            self.stats.bytes_resident = self._resident
            self.stats.peak_bytes = max(self.stats.peak_bytes, self._resident)
        if self.verbose:
            print(f"[stream] load {key} {need / MB:.2f}MB (resident {self._resident / MB:.1f}MB)")
        return AssetHandle(key=key, nbytes=need, mip=mip, data=data, stream=self, meta=m)

    def _ensure_room(self, need: int) -> None:
        """Evict unpinned LRU entries until ``need`` bytes fit."""
        victims: list[str] = []
        with self._lock:
            while self._resident + need > self.budget:
                victim = None
                for k in self._mem:  # oldest first, skip pinned
                    if self._pins.get(k, 0) <= 0:
                        victim = k
                        break
                if victim is None:
                    break
                entry = self._mem.pop(victim)
                self._resident -= self._res.pop(victim, 0)
                self.stats.evictions += 1
                victims.append(victim)
                self._spill(victim, entry[0])
            self.stats.bytes_resident = self._resident
        if self._resident + need > self.budget:
            raise MemoryBudgetError(
                f"stream cache saturated: need {need / MB:.1f}MB, {self._resident / MB:.1f}MB "
                f"pinned by in-flight jobs", requested_mb=need / MB, budget_mb=self.budget / MB)

    def release(self, key: str) -> None:
        with self._lock:
            if key in self._pins and self._pins[key] > 0:
                self._pins[key] -= 1
                if self._pins[key] == 0 and self._mem.get(key, (None,))[0] is None:
                    self._res.pop(key, None)

    def discard(self, name: str = "", kind: str = "") -> int:
        """Drop entries (all, or by asset name / kind). Returns bytes freed."""
        freed = 0
        with self._lock:
            for k in list(self._mem):
                if (not name or f":{name}:" in k) and (not kind or k.startswith(kind + ":")):
                    if self._pins.get(k, 0) > 0:
                        continue
                    freed += self._res.pop(k, 0)
                    self._mem.pop(k, None)
                    self.stats.discards += 1
            self._resident = sum(self._res.values())
            self.stats.bytes_resident = self._resident
        return freed

    def trim_to(self, resident_mb: float) -> int:
        """Force the cache down to a resident ceiling (used after a chunk finishes)."""
        target = int(resident_mb * MB)
        freed = 0
        with self._lock:
            for k in list(self._mem):
                if self._resident <= target:
                    break
                if self._pins.get(k, 0) > 0:
                    continue
                size = self._res.pop(k, 0)
                self._mem.pop(k, None)
                self._resident -= size
                freed += size
                self.stats.evictions += 1
            self._resident = sum(self._res.values())
            self.stats.bytes_resident = self._resident
        return freed

    # -- mip helpers --------------------------------------------------------
    @staticmethod
    def required_mip(width: int, height: int, target_px: int) -> int:
        """Smallest mip level whose pixel count still covers ``target_px`` texels."""
        mip = 0
        while mip < 10 and (max(1, width >> mip) * max(1, height >> mip)) > target_px * 4:
            mip += 1
        return mip

    def mip_chain(self, name: str, array: np.ndarray, max_mip: int = 4) -> list[AssetHandle]:
        """Downsample-and-register a chain so previews cost ~nothing but keep sharpness."""
        out = []
        cur = np.asarray(array)
        for m in range(max(0, int(max_mip)) + 1):
            # levels must be copies: a strided view keeps the full-resolution base resident, so the
            # whole point of streaming a mip chain (not paying for the big one) is lost
            cur = np.ascontiguousarray(cur)
            out.append(self.get(f"{name}", lambda c=cur: c, mip=m, meta={"shape": list(cur.shape)}))
            shortest = min(cur.shape[0], cur.shape[1]) if cur.ndim >= 2 else cur.size
            if shortest <= 1:
                break                                          # nothing left to halve
            cur = cur[::2, ::2] if cur.ndim >= 2 else cur[::2]
        return out

    # -- disk spill ---------------------------------------------------------
    def _disk_path(self, key: str) -> str | None:
        if not self.cache_dir:
            return None
        os.makedirs(self.cache_dir, exist_ok=True)
        h = hashlib.sha1(key.encode()).hexdigest()[:20]
        return os.path.join(self.cache_dir, h + ".kc")

    def _spill(self, key: str, data: np.ndarray) -> None:
        path = self._disk_path(key)
        if not path or self.compress == "none":
            return
        try:
            blob = zlib.compress(np.ascontiguousarray(data, np.float16).tobytes(), 3)
            with open(path + ".hdr", "w") as fh:
                fh.write(f"{data.dtype}|{data.shape}|{len(blob)}")
            with open(path, "wb") as fh:
                fh.write(blob)
        except OSError:
            pass

    def _load_from_disk(self, name: str, mip: int, kind: str):
        key = self.key_for(name, mip, kind)
        path = self._disk_path(key)
        if not path or not os.path.exists(path) or not os.path.exists(path + ".hdr"):
            return None, {}
        try:
            dtype, shape, size = open(path + ".hdr").read().split("|")
            raw = open(path, "rb").read(int(size))
            arr = np.frombuffer(zlib.decompress(raw), dtype=np.dtype(dtype)).reshape(tuple(int(x) for x in shape.split(",")))
            return arr.astype(np.float32) if arr.dtype == np.float16 else arr.copy(), {"dtype": dtype}
        except Exception:
            return None, {}

    def clear_disk(self) -> int:
        if not self.cache_dir or not os.path.isdir(self.cache_dir):
            return 0
        n = 0
        for f in os.listdir(self.cache_dir):
            if f.endswith((".kc", ".kc.hdr")):
                try:
                    os.remove(os.path.join(self.cache_dir, f))
                    n += 1
                except OSError:
                    pass
        return n


_default: AssetStream | None = None
_default_lock = threading.Lock()


def default_stream(budget_mb: float | None = None) -> AssetStream:
    global _default
    with _default_lock:
        if _default is None:
            _default = AssetStream(budget_mb=budget_mb,
                                   cache_dir=os.environ.get("KARTIK_CACHE_DIR", ".kartikcache"))
        return _default


def reset_default_stream() -> None:
    global _default
    with _default_lock:
        _default = None
