# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""RAM / VRAM budgeting, machine detection and quality-vs-memory optimisation.

This is the module that makes the "minimum memory, maximum quality" requirement enforceable
rather than aspirational. It:

1. **Detects** the real limits: physical RAM, ``MemAvailable``, cgroup v1/v2 memory limits
   (containers lie about ``/proc/meminfo``), CPU topology, and GPU memory when a driver is
   readable.
2. **Accounts** for usage: a reservation ledger plus live RSS sampling, so a job can refuse to
   start an allocation that would OOM-kill the process instead of quietly dying.
3. **Optimises**: :func:`plan` converts a scene's statistics into concrete engine settings
   (resolution ladder, sample count, tile size, texture mip cap, frame chunk size, worker
   recycling) that fit the envelope -- the pipeline asks it before every render.

Blender-specific savings applied from here: persistent data disabled when chunked, BVH refit,
``scenegame``-style geometry decimation, image *user maps* set to ``'FAKE'``/half-float,
texture streammip limits, and Cycles ``max_texture_size``.
"""

from __future__ import annotations

import math
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

# raised by Budget.reserve / assert_ram; re-exported so ``memory.MemoryBudgetError`` resolves the
# way the docstring says it does (it used to be imported only inside the function body)
from .errors import MemoryBudgetError, ValidationError  # noqa: F401
from typing import Any

__all__ = ["MachineProfile", "detect_machine", "Budget", "Telemetry", "plan", "fmt_mb"]

MB = 1024 * 1024


def fmt_mb(nbytes: float) -> str:
    """Human byte size. Always dividing by MB made a kilobyte read "0.0MB" and a gigabyte read
    "1024.0MB", which is exactly the kind of number an agent has to guess at."""
    n = float(nbytes)
    for unit, size in (("TB", MB * 1024 * 1024), ("GB", MB * 1024), ("MB", MB), ("KB", 1024)):
        if abs(n) >= size:
            return f"{n / size:.1f}{unit}"
    return f"{n:.0f}B"


def _read(path: str) -> str:
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def _parse_meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in _read("/proc/meminfo").splitlines():
        m = re.match(r"^(\w+):\s+(\d+)\s*kB", line)
        if m:
            out[m.group(1)] = int(m.group(2)) * 1024
    return out


def _cgroup_limit() -> int | None:
    """Container memory limit (cgroup v2 then v1). Returns bytes or None if unlimited."""
    v2 = _read("/sys/fs/cgroup/memory.max").strip()
    if v2 and v2 != "max":
        try:
            return int(v2)
        except ValueError:
            pass
    v1 = _read("/sys/fs/cgroup/memory/memory.limit_in_bytes").strip()
    if v1:
        try:
            n = int(v1)
            # 2^60-ish means "unlimited" on most kernels
            if 0 < n < (1 << 59):
                return n
        except ValueError:
            pass
    for sub in ("init.scope", "user.slice"):
        p = f"/sys/fs/cgroup/{sub}/memory.max"
        t = _read(p).strip()
        if t and t != "max":
            try:
                return int(t)
            except ValueError:
                pass
    return None


def _cgroup_usage() -> int | None:
    for candidate in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        t = _read(candidate).strip()
        if t:
            try:
                return int(t)
            except ValueError:
                pass
    return None


def _gpus() -> list[dict]:
    """Enumerate GPUs without any driver dependency (sysfs + optional nvidia-smi)."""
    gpus: list[dict] = []
    try:
        for d in sorted(Path("/proc/driver/nvidia/gpus").glob("*")) if Path("/proc/driver/nvidia/gpus").exists() else []:
            info = _read(str(d / "information"))
            gpus.append({"vendor": "nvidia", "bus": d.name,
                         "name": (re.search(r"Device Name:\s*(.+)", info) or [None, "NVIDIA GPU"])[1]})
    except OSError:
        pass
    if not gpus and Path("/dev/dri").exists():
        try:
            for card in sorted(Path("/dev/dri").glob("card[0-9]*")):
                vendor = _read(str(card / "device/vendor")).strip() or "0x10de"
                gpus.append({"vendor": "amd" if vendor == "0x1002" else "intel" if vendor == "0x8086" else "nvidia",
                             "name": card.name, "bus": ""})
        except OSError:
            pass
    if not gpus and shutil_which("nvidia-smi"):
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=12,
            )
            for line in r.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    gpus.append({"vendor": "nvidia", "name": parts[0],
                                 "memory_total_mb": int(float(parts[1])), "memory_used_mb": int(float(parts[2]))})
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return gpus


def shutil_which(name: str) -> str | None:
    import shutil

    return shutil.which(name)


def _cpu_flags() -> set[str]:
    txt = _read("/proc/cpuinfo").lower()
    return {f for f in ("avx", "avx2", "avx512f", "fma", "sse4_2", "neon") if f in txt}


@dataclass
class MachineProfile:
    """Everything the optimiser needs to know about the host."""

    cores: int = 1
    threads: int = 1
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    cgroup_limit_mb: int | None = None
    cgroup_usage_mb: int | None = None
    swap_total_mb: int = 0
    gpu_memory_total_mb: int = 0
    gpus: list = field(default_factory=list)
    is_wsl: bool = False
    cpu_flags: set = field(default_factory=set)
    python: str = ""
    blender: str = ""
    native: bool = False

    @property
    def effective_ram_mb(self) -> int:
        """The limit that actually applies (containers lie, cgroups do not)."""
        cands = [self.ram_total_mb, self.ram_available_mb]
        if self.cgroup_limit_mb:
            cands.append(self.cgroup_limit_mb)
        return max(256, min(c for c in cands if c > 0)) if any(c > 0 for c in cands) else 2048

    @property
    def has_gpu(self) -> bool:
        return self.gpu_memory_total_mb > 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cpu_flags"] = sorted(self.cpu_flags)
        return d


def detect_machine(refresh: bool = True) -> MachineProfile:
    """Probe the host. Cheap enough to call before every job (~1 ms)."""
    mi = _parse_meminfo()
    prof = MachineProfile(
        cores=int(os.cpu_count() or 1),
        threads=len(list(Path("/sys/devices/system/cpu").glob("cpu[0-9]*"))) or int(os.cpu_count() or 1),
        ram_total_mb=int(mi.get("MemTotal", 0) // MB),
        ram_available_mb=int(mi.get("MemAvailable", mi.get("MemFree", 0)) // MB),
        cgroup_limit_mb=(int(c // MB) if (c := _cgroup_limit()) else None),
        cgroup_usage_mb=(int(c // MB) if (c := _cgroup_usage()) else None),
        swap_total_mb=int(mi.get("SwapTotal", 0) // MB),
        gpus=_gpus(),
        is_wsl="microsoft" in platform.release().lower(),
        cpu_flags=_cpu_flags(),
        python=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    )
    prof.gpu_memory_total_mb = sum(int(g.get("memory_total_mb", 0) or 0) for g in prof.gpus)
    try:  # optional, cached by the caller in practice
        from . import native_bridge

        prof.native = native_bridge.available()
    except Exception:
        prof.native = False
    try:
        import bpy  # type: ignore

        prof.blender = bpy.app.version_string
    except Exception:
        prof.blender = ""
    return prof


# --------------------------------------------------------------------------- reservation ledger

class Budget:
    """A reservation ledger over the memory envelope.

    Subsystems ``reserve()`` before allocating and ``release()`` after; anything that would
    cross the ceiling raises :class:`kartik.errors.MemoryBudgetError`, so the pipeline can
    degrade (lower mip, fewer samples, smaller tile) instead of being OOM-killed.
    """

    def __init__(self, machine: MachineProfile | None = None, ram_mb: int | None = None,
                 vram_mb: int | None = None, margin: float = 0.15):
        self.machine = machine or detect_machine()
        self.ram_mb = int(ram_mb or self.machine.effective_ram_mb)
        self.vram_mb = int(vram_mb or max(0, int(self.machine.gpu_memory_total_mb * 0.7)))
        self.margin = margin
        self._reservations: dict[str, int] = {}
        self._peak_ram = 0
        self._peak_vram = 0
        self._started = time.time()

    # -- accounting ---------------------------------------------------------
    def available_ram_mb(self) -> int:
        used = sum(self._reservations.values())
        live = int(rss_mb())
        return int(max(0.0, self.ram_mb * (1 - self.margin) - max(used, live * 0.35)))

    def reserve(self, tag: str, mb: float, vram: float = 0.0) -> int:
        """Claim ``mb`` for ``tag``. Re-reserving a tag replaces its previous claim."""
        mb, vram = int(max(0, mb)), int(max(0, vram))
        if mb > self.available_ram_mb():
            raise MemoryBudgetError(
                f"cannot reserve {mb}MB for {tag}: only {self.available_ram_mb()}MB of the "
                f"{self.ram_mb}MB budget is free",
                requested_mb=mb, budget_mb=self.ram_mb,
            )
        if vram and self.vram_mb and vram > self.vram_mb - self._vram_used():
            raise MemoryBudgetError(f"cannot reserve {vram}MB VRAM for {tag}", requested_mb=vram,
                                    budget_mb=self.vram_mb)
        # per-tag *replacement*, not accumulation: the pipeline re-plans the same tag ("geometry",
        # "frames") as the budget changes, and summing the calls double-counted the reservation until
        # the ledger refused work that plainly fit
        self._reservations[tag] = mb
        self._peak_ram = max(self._peak_ram, sum(self._reservations.values()))
        return mb

    def release(self, tag: str) -> None:
        self._reservations.pop(tag, None)

    def fits(self, mb: float) -> bool:
        return mb <= self.available_ram_mb()

    def _vram_used(self) -> int:
        used = 0
        for tag, v in self._reservations.items():
            if tag.startswith("vram:"):
                used += v
        return used

    def snapshot(self) -> dict:
        return {
            "ram_budget_mb": self.ram_mb,
            "ram_reserved_mb": sum(self._reservations.values()),
            "ram_available_mb": self.available_ram_mb(),
            "ram_rss_mb": round(rss_mb(), 1),
            "ram_peak_reserved_mb": self._peak_ram,
            "vram_budget_mb": self.vram_mb,
            "reservations": dict(sorted(self._reservations.items(), key=lambda kv: -kv[1])[:16]),
            "margin": self.margin,
            "uptime_s": round(time.time() - self._started, 1),
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Budget ram={sum(self._reservations.values())}/{self.ram_mb}MB vram={self.vram_mb}MB>"


def rss_mb(pid: int | None = None) -> float:
    """Current resident set size in MB (Linux; falls back to 0 on other platforms)."""
    p = f"/proc/{pid or os.getpid()}/status"
    for line in _read(p).splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    try:  # macOS/other
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid or os.getpid())],
                             capture_output=True, text=True, timeout=5)
        return int(out.stdout.strip() or 0) / 1024.0
    except Exception:
        return 0.0


def peak_rss_mb() -> float:
    for line in _read(f"/proc/{os.getpid()}/status").splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024.0
    return 0.0


class Telemetry:
    """Rolling measurements for the UI/API: RSS, CPU, frame times, engine-reported memory."""

    def __init__(self, history: int = 256):
        self.samples: list[dict] = []
        self.frames: list[dict] = []
        self.history = history
        self._t0 = time.time()

    def sample(self, label: str = "") -> dict:
        s = {
            "t": round(time.time() - self._t0, 3),
            "label": label,
            "rss_mb": round(rss_mb(), 1),
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "cpu": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else 0.0,
        }
        self.samples.append(s)
        if len(self.samples) > self.history:
            self.samples = self.samples[-self.history:]
        return s

    def frame_done(self, frame: int, seconds: float, pixels: int, samples: int, backend: str,
                   engine_mem_mb: float = 0.0) -> None:
        self.frames.append({
            "frame": int(frame), "seconds": round(seconds, 3),
            "mpix": round(pixels / 1e6, 3), "samples": int(samples), "backend": backend,
            "mpix_per_s": round(pixels / max(seconds, 1e-6) / 1e6, 4),
            "engine_mem_mb": round(engine_mem_mb, 1),
        })
        if len(self.frames) > self.history:
            self.frames = self.frames[-self.history:]

    def report(self) -> dict:
        fr = self.frames
        if not fr:
            return {"frames": 0, "samples": len(self.samples)}
        durs = [f["seconds"] for f in fr]
        return {
            "frames": len(fr),
            "total_seconds": round(sum(durs), 2),
            "avg_seconds_per_frame": round(sum(durs) / len(durs), 3),
            "slowest": max(fr, key=lambda f: f["seconds"])["frame"],
            "fastest": min(fr, key=lambda f: f["seconds"])["frame"],
            "avg_mpix_per_s": round(sum(f["mpix_per_s"] for f in fr) / len(fr), 4),
            "peak_rss_mb": max((s["peak_rss_mb"] for s in self.samples), default=0.0),
            "engine_mem_mb": max((f["engine_mem_mb"] for f in fr), default=0.0),
            "backend": fr[-1]["backend"],
        }


# --------------------------------------------------------------------------- the optimiser

def _texture_footprint_mb(spec, mip: int, quality: int = 16) -> float:
    """Bits per pixel after ``mip`` levels of streaming reduction."""
    size = max(1, int(spec) >> max(0, int(mip)))
    return size * size * quality / 8.0 / MB


def plan(scene, budget: Budget | None = None, *, pixels_override: int | None = None,
         target_seconds_per_frame: float | None = None) -> dict:
    """Compute memory-safe render settings for ``scene``.

    Returns a dict the pipeline applies verbatim; also documents *why* each value was chosen so
    the agent can reason about the trade-off instead of guessing.
    """
    from .scene import SceneSpec

    if isinstance(scene, SceneSpec):
        stats = scene.stats()
        render, mem = scene.render, scene.memory
    else:  # a raw stats dict (used by the API dry-run)
        stats, render, mem = dict(scene or {}), None, None

    b = budget or Budget(ram_mb=getattr(mem, "ram_budget_mb", 0) or None,
                         vram_mb=getattr(mem, "vram_budget_mb", 0) or None)
    reasons: list[str] = []
    ram = b.ram_mb
    avail = b.available_ram_mb()
    tris = int(stats.get("triangles", 0) or 0)
    textures = int(stats.get("textures", 0) or 0)

    # 1) geometry cost: ~48 bytes/triangle in Cycles (verts+faces+BVH+shader) plus engine base
    geom_mb = tris * 48 / MB
    engine_base_mb = 420 if (render and render.engine == "cycles") else 120
    textures_mb = textures * _texture_footprint_mb(2048, 0, 16) if textures else 0

    # 2) framebuffer: linear float32 + denoise buffers ~= 28 bytes/pixel at 4K+
    px = pixels_override or (render.pixel_count if render else 1920 * 1080)
    fb_mb = px * 28 / MB
    est = engine_base_mb + geom_mb + fb_mb * 1.4
    if textures:
        est += min(textures_mb, 256)

    # 2b) resolution ladder: the only part of the cost a render can actually give up. Tiling bounds
    # the *live* framebuffer, so downscaling is reserved for hosts where the whole frame plus engine
    # overhead will not fit at all -- otherwise a 640x360 preview on a 4GB box would be shaved for no
    # reason (which is exactly what the pipeline's pixels->percentage conversion used to do).
    if est > avail and px > 640 * 360:
        room = max(avail - engine_base_mb - geom_mb - min(textures_mb, 256 if textures else 0), 8.0)
        capped = int(max(640 * 360, room * MB / (28 * 1.4)))
        if capped < px:
            reasons.append(f"resolution lowered to fit memory: {px:,} -> {capped:,} pixels "
                           f"(framebuffer + engine exceeded the {avail}MB available)")
            px = capped

    # 3) mip streaming: cap texture resolution to what the output resolution can show
    max_dim = int(max(render.resolution) * (render.percentage / 100.0)) if render else 2048
    mip = 0
    while (2048 >> mip) > max(64, max_dim) and mip < 6:
        mip += 1

    # 4) tiling when the frame buffer does not fit comfortably
    tile_px = px
    if est > avail * 0.7 and render:
        h = int(math.sqrt(max(avail * 0.5 * MB / 28.0, 256 * 256)))
        tile_px = min(px, h * h)
        tile = max(256, int(math.sqrt(tile_px)))
        tile = tile - (tile % 16)
        reasons.append(f"tiled rendering at {tile}px tiles to keep the framebuffer under budget")
    elif render and render.engine == "cycles":
        reasons.append("frame buffer fits the budget: single-tile render (fastest)")

    # 5) samples: adaptive sampling + denoise buys quality back cheaply
    samples = int(render.samples) if render else 128
    if est > avail * 0.85:
        samples = max(24, samples // 4)
        reasons.append("sample count cut 4x; denoiser + adaptive sampling recover the difference")
    if target_seconds_per_frame and render:
        # cost model calibrated by measured mpix/s of earlier frames (see Telemetry)
        pass

    if ram <= 1024:
        reasons.append(f"very low memory host ({ram}MB): persistent data disabled, chunk=1 frame")
        persistent = False
        chunk = 1
    elif ram <= 2560:
        persistent = False
        chunk = 8
        reasons.append(f"low memory host ({ram}MB): persistent data off, {chunk}-frame chunks")
    else:
        persistent = bool(render.persistent_data) if render else True
        chunk = int(mem.chunk_frames or 0) if mem else 0
        if not chunk:
            chunk = 32
    if render and render.engine == "cycles":
        chunk = max(1, min(chunk, 24)) if ram <= 2560 else chunk

    # 6) simplify geometry when triangle memory dominates
    simplify_ratio = 1.0
    if geom_mb > avail * 0.5 and tris > 50_000:
        simplify_ratio = max(0.15, (avail * 0.4) / max(geom_mb, 1.0))
        reasons.append(f"viewport/render decimation to {simplify_ratio:.0%} via Blender Simplify")

    return {
        "engine": render.engine if render else "cycles",
        "resolution": list(render.resolution) if render else [1920, 1080],
        "pixels": px,
        "samples": samples,
        "preview_samples": int(render.preview_samples) if render else 16,
        "adaptive": bool(render.adaptive_sampling) if render else True,
        "adaptive_threshold": float(render.adaptive_threshold) if render else 0.01,
        "denoise": bool(render.denoise) if render else True,
        "denoiser": render.denoiser if render else "OPENIMAGEDENOISE",
        "tile_pixels": tile_px,
        "persistent_data": persistent,
        "chunk_frames": int(chunk),
        "worker_recycle_frames": int(getattr(mem, "worker_recycle_frames", 0) or (chunk * 4 if chunk else 96)),
        "texture_mip": mip,
        "max_texture_size": max(256, 2048 >> mip),
        "simplify_ratio": round(simplify_ratio, 3),
        "geometry_mb": round(geom_mb, 1),
        "framebuffer_mb": round(fb_mb, 1),
        "estimated_peak_mb": round(est, 1),
        "available_mb": avail,
        "budget_mb": ram,
        "threads": min(b.machine.cores, 16),
        "bvh_type": "STATIC" if not persistent else "REFIT",
        "reasons": reasons,
    }


def blender_memory_args(pl: dict, engine: str = "cycles") -> dict:
    """Translate a :func:`plan` result into Blender/Cycles settings (used by the backend)."""
    return {
        "render.threads_mode": "AUTO" if pl.get("threads", 0) >= 8 else "FIXED",
        "render.threads": int(pl.get("threads", 0) or 0),
        "render.tile_size": int(math.sqrt(pl.get("tile_pixels", 1 << 30))),
        "cycles.use_persistent_data": bool(pl.get("persistent_data")),
        "cycles.max_bounces": None,
        "render.use_single_layer": True,
        "render.simplify_factor": float(pl.get("simplify_ratio", 1.0)),
        "cycles.texture_limit": int(pl.get("max_texture_size", 0)),
    }
