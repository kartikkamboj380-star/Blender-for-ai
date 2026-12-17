# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Bridge to the optional native kernel library (:file:`native/kartik_kernels.c`).

Loaded with ``ctypes`` rather than the CPython C-API on purpose: no ``Python.h`` is required, so
``make native`` works on a bare interpreter, inside the ``bpy`` wheel, and in Blender's own
bundled Python. If the library is absent, every entry point transparently falls back to the
numpy reference implementation and :func:`info` reports ``native: false`` -- nothing breaks.

The test suite (:file:`tests/test_native_parity.py`) asserts the compiled kernels and the
numpy references agree numerically, so choosing either path is safe.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from .errors import NativeExtensionError

__all__ = ["available", "info", "load", "fbm", "worley", "value_noise", "tonemap_aces",
           "box_blur", "bilateral", "ggx_direct", "get", "lib"]

_HERE = Path(__file__).resolve().parent
_CANDIDATES = (
    "lib/libkartik_native.so",
    "lib/libkartik_native.dylib",
    "libkartik_native.so",
    os.environ.get("KARTIK_NATIVE_LIB", ""),
)

lib: ctypes.CDLL | None = None
_load_error: str = ""
_FEATURES = 0


def _find_library() -> Path | None:
    root = _HERE.parent
    for rel in _CANDIDATES:
        if not rel:
            continue
        p = Path(rel)
        if not p.is_absolute():
            p = root / rel
        if p.exists():
            return p
    # also accept a build/ tree produced by setup.py
    for p in sorted(root.glob("build/**/*.so")) + sorted(root.glob("*.so")):
        if "kartik_native" in p.name or "kartik_kernels" in p.name:
            return p
    return None


def load(verbose: bool = False) -> ctypes.CDLL | None:
    """Locate and bind the kernel library. Idempotent; returns None on absence."""
    global lib, _load_error, _FEATURES
    if lib is not None:
        return lib
    path = _find_library()
    if path is None:
        _load_error = "libkartik_native not built (run ./build.sh)"
        return None
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as e:
        _load_error = f"{path}: {e}"
        lib = None
        return None
    f32p = ctypes.POINTER(ctypes.c_float)
    u64 = ctypes.c_uint64
    sigs = {
        "kas_abi_version": ([], ctypes.c_int),
        "kas_features": ([], ctypes.c_int),
        "kas_openmp_threads": ([], ctypes.c_int),
        "kas_build_info": ([], ctypes.c_char_p),
        "kas_fbm": ([f32p, ctypes.c_int, ctypes.c_int, ctypes.c_float, u64, ctypes.c_float, f32p], None),
        "kas_worley": ([f32p, ctypes.c_int, ctypes.c_float, u64, ctypes.c_int, f32p], None),
        "kas_value_noise": ([f32p, ctypes.c_int, ctypes.c_float, u64, f32p], None),
        "kas_tonemap_aces": ([f32p, ctypes.c_long, ctypes.c_float, f32p], None),
        "kas_box_blur": ([f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, f32p, f32p], None),
        "kas_bilateral": ([f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                           ctypes.c_float, ctypes.c_float, f32p], None),
        "kas_ggx_direct": ([f32p] * 8 + [ctypes.c_int, ctypes.c_float, f32p], None),
        "kas_perlin3": ([ctypes.c_float, ctypes.c_float, ctypes.c_float, u64], ctypes.c_float),
    }
    for name, (args, restype) in sigs.items():
        try:
            fn = getattr(lib, name)
        except AttributeError:
            if name == "kas_perlin3":
                continue
            _load_error = f"missing symbol {name} in {path}"
            lib = None
            return None
        fn.argtypes = args
        fn.restype = restype
    _FEATURES = lib.kas_features()
    if verbose:
        print(f"[native] loaded {path} abi={lib.kas_abi_version()} features={_FEATURES:#x}")
    return lib


def available() -> bool:
    return load() is not None


def info() -> dict:
    load()
    if lib is None:
        return {"native": False, "reason": _load_error,
                "hint": "run ./build.sh (needs only gcc/clang + libc)"}
    return {
        "native": True,
        "path": str(_find_library()),
        "abi": lib.kas_abi_version(),
        "features": [n for n, bit in (("fbm", 1), ("worley", 2), ("bilateral", 4), ("boxblur", 8),
                                      ("aces", 16), ("ggx", 32), ("openmp", 64), ("value", 128))
                     if _FEATURES & bit],
        "openmp_threads": lib.kas_openmp_threads(),
        "build": (lib.kas_build_info() or b"").decode("utf-8", "replace"),
    }


# --------------------------------------------------------------------------- helpers

def _ptr(a: np.ndarray):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), a


def _out(n: int) -> np.ndarray:
    return np.zeros(int(n), dtype=np.float32)


# --------------------------------------------------------------------------- kernels

def fbm(points: np.ndarray, octaves: int = 4, scale: float = 1.0, *,
        lacunarity: float = 2.0, gain: float = 0.5, seed: int = 0) -> np.ndarray:
    """Native fBm. ``points`` is (N,3); returns (N,) float32 in [0,1].

    The keyword-only marker is load-bearing: ``procedural.fbm`` is ``(..., scale, lacunarity, gain,
    seed, ...)``, so with ``seed`` third here a positional call swapped a seed integer into
    ``lacunarity`` and the two implementations returned different fields -- a 0.70 max deviation that
    looks like noise, not like a bug, from the caller's side.
    """
    load()
    if lacunarity != 2.0:
        from .procedural import fbm as ref
        return ref(points, octaves=octaves, scale=scale, lacunarity=lacunarity, gain=gain, seed=seed)
    p, parr = _ptr(np.asarray(points, np.float32).reshape(-1, 3))
    n = parr.shape[0]
    out = _out(n)
    if lib is None:
        from .procedural import fbm as ref

        return ref(points, octaves=octaves, scale=scale, gain=gain, seed=seed)
    lib.kas_fbm(p, n, int(octaves), ctypes.c_float(scale), ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                ctypes.c_float(gain), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out


def worley(points: np.ndarray, scale: float = 1.0, seed: int = 0,
           metric: int | str = 0) -> np.ndarray:
    load()
    p, parr = _ptr(np.asarray(points, np.float32).reshape(-1, 3))
    n = parr.shape[0]
    if lib is None:
        from .procedural import worley as ref

        name = metric if isinstance(metric, str) else ("f1", "f2", "f2-f1")[int(metric)]
        return ref(points, scale, seed, metric=name)
    out = _out(n)
    index = metric if isinstance(metric, int) else ("f1", "f2", "f2-f1").index(metric)
    lib.kas_worley(p, n, ctypes.c_float(scale), ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                   int(index), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out


def value_noise(points: np.ndarray, scale: float = 1.0, seed: int = 0) -> np.ndarray:
    load()
    p, parr = _ptr(np.asarray(points, np.float32).reshape(-1, 3))
    n = parr.shape[0]
    if lib is None:
        from .procedural import value_noise as ref

        return ref(points, scale, seed)
    out = _out(n)
    lib.kas_value_noise(p, n, ctypes.c_float(scale), ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out


def tonemap_aces(rgb: np.ndarray, exposure: float = 0.0) -> np.ndarray:
    """rgb: (H,W,3) or (N,3) linear float32 -> display-referred float32."""
    load()
    a = np.asarray(rgb, np.float32)
    flat = a.ndim == 2
    arr = a.reshape(-1, 3) if not flat else a.reshape(1, -1, 3).reshape(-1, 3)
    n = arr.shape[0]
    if lib is None:
        from . import mathx

        return mathx.aces_tonemap(arr, exposure).reshape(a.shape)
    src, sarr = _ptr(arr)
    out = _out(n * 3)
    lib.kas_tonemap_aces(src, n, ctypes.c_float(exposure),
                         out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out.reshape(a.shape)


def box_blur(img: np.ndarray, w: int, h: int, c: int, radius: int) -> np.ndarray:
    load()
    arr = np.ascontiguousarray(np.asarray(img, np.float32).reshape(h, w, c))
    if lib is None:
        from .post import _box_blur

        return _box_blur(arr, radius)
    tmp, out = _out(h * w * c), _out(h * w * c)
    src, _ = _ptr(arr)
    lib.kas_box_blur(src, w, h, c, radius,
                     tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                     out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out.reshape(h, w, c)


def bilateral(img: np.ndarray, radius: int = 4, sigma_space: float = 3.0,
              sigma_color: float = 0.08) -> np.ndarray:
    """Edge-preserving denoise. Defaults mirror ``kartik.post.bilateral`` exactly.

    They used to differ (radius 3 / sigma_color 0.1), so the same render denoised through the
    accelerated path and the numpy reference came out visibly different -- 0.028 of a unit-range
    image, which reads as a real change in the picture rather than a rounding difference.
    """
    load()
    from .errors import ValidationError

    a = np.asarray(img, np.float32)
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3:
        raise ValidationError(
            "bilateral needs an image shaped (height, width, channels); a flat buffer is ambiguous "
            "because the kernel cannot infer the width",
            detail={"got": list(a.shape), "example": "np.asarray(img).reshape(h, w, 3)"},
        )
    h, w, c = a.shape
    if lib is None:
        from .post import bilateral as ref

        return ref(a, radius, sigma_space, sigma_color)
    src, _ = _ptr(a)
    out = _out(h * w * c)
    lib.kas_bilateral(src, w, h, c, radius, ctypes.c_float(sigma_space),
                      ctypes.c_float(sigma_color), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out.reshape(h, w, c)


def ggx_direct(pos, nor, light, view, base, rough, metal, light_color=None, ambient: float = 0.0):
    """Vectorised GGX direct lighting (preview renderer hot loop)."""
    load()
    n = int(np.asarray(nor).reshape(-1, 3).shape[0])
    args = [np.ascontiguousarray(np.asarray(x, np.float32).reshape(-1, 3))
            for x in (pos, nor, light, view, base)]
    rough = np.ascontiguousarray(np.asarray(rough, np.float32).reshape(-1))
    metal = np.ascontiguousarray(np.asarray(metal, np.float32).reshape(-1))
    lc = None if light_color is None else np.ascontiguousarray(np.asarray(light_color, np.float32).reshape(-1, 3))
    if lib is None:
        raise NativeExtensionError("native ggx kernel unavailable; use kartik.materials.evaluate_surface")
    out = _out(n * 3)
    ptrs = [a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in args]
    lc_ptr = (lc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if lc is not None
              else ctypes.cast(ctypes.c_void_p(0), ctypes.POINTER(ctypes.c_float)))
    lib.kas_ggx_direct(*ptrs,
                       rough.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                       metal.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                       lc_ptr, n, ctypes.c_float(ambient),
                       out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out.reshape(n, 3)


_REGISTRY: dict[str, Callable] = {
    "fbm": fbm, "worley": worley, "value_noise": value_noise, "tonemap_aces": tonemap_aces,
    "box_blur": box_blur, "denoise": bilateral, "bilateral": bilateral, "ggx": ggx_direct,
}


def get(name: str) -> Callable:
    """Return the fastest available implementation of a kernel by name.

    An unknown name raises a structured error listing the real kernels instead of a bare KeyError:
    this is the discovery entry point an agent uses, so it needs a correction it can act on.
    """
    if name not in _REGISTRY:
        from .errors import ValidationError

        raise ValidationError(f"unknown native kernel {name!r}", detail=sorted(_REGISTRY))
    return _REGISTRY[name]
