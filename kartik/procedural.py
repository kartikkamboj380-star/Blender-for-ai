# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Procedural noise and texture synthesis.

Every generator is pure numpy and *coordinate based* (3-D point -> scalar/colour), which means:

* the built-in preview renderer can evaluate textures without any baking;
* the Blender backend maps the same ``TextureSpec`` onto Blender's built-in shader nodes
  (Noise Texture / Wave / Brick / Voronoi / Color Ramp) so final frames get GPU-side,
  zero-memory-cost procedural shading instead of a baked bitmap;
* only when an agent explicitly asks for an *image* texture does the pipeline bake, and then
  it bakes at the streaming mip level the current resolution actually needs.

``seed`` fully determines the output, so a scene rebuilt hours later is pixel-identical.
"""

from __future__ import annotations

import hashlib
import math
from typing import Callable

import numpy as np

from . import mathx
from .errors import ValidationError

__all__ = [
    "hash_float", "value_noise", "perlin", "perlin3", "worley", "voronoi",
    "fbm", "ridged", "multifractal", "musgrave", "checker", "brick", "marble", "wood",
    "clouds", "stucci", "gradient", "spiral", "windows", "evaluate", "color_ramp", "sample_ramp",
    "bake", "GENERATORS", "noise2d_from_points",
]

_INV = np.float32(1.0 / 2 ** 32)


def _seed_offset(seed: int) -> np.ndarray:
    h = hashlib.sha256(str(int(seed)).encode()).digest()
    return np.frombuffer(h[:12], dtype=np.uint8).astype(np.float32) - 127.5


def hash_float(points: np.ndarray, seed: int = 0) -> np.ndarray:
    """Deterministic hash of an (N,>=2) coordinate array into [0,1)."""
    p = np.ascontiguousarray(points, dtype=np.float32)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    n = min(p.shape[1], 3)
    o = _seed_offset(seed)
    x, y, z = p[:, 0] + o[0], p[:, 1] + o[1], (p[:, 2] + o[2]) if n > 2 else np.zeros(len(p), np.float32)
    xi = np.floor(x).astype(np.int64)
    yi = np.floor(y).astype(np.int64)
    zi = np.floor(z).astype(np.int64)
    return _hash_unit(_grid_hash(xi, yi, zi, seed))


def _fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


_K1 = np.uint64(0x9E3779B97F4A7C15)
_K2 = np.uint64(0xC2B2AE3D27D4EB5F)
_K3 = np.uint64(0x165667B19E3779F9)
_MC1 = np.uint64(0xBF58476D1CE4E5B9)
_MC2 = np.uint64(0x94D049BB133111EB)
_MADD = np.uint64(0x9E3779B97F4A7C15)
_U30, _U27, _U31, _U24 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(0xFFFFFF)
_SCALE24 = np.float32(1.0 / 16777216.0)


def _mix64(z: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser -- must stay byte-identical to mix64() in the C kernel."""
    z = (z ^ (z >> np.uint64(30))) * _MC1
    z = (z ^ (z >> np.uint64(27))) * _MC2
    return z ^ (z >> _U31)


def _grid_hash(xi, yi, zi, seed) -> np.ndarray:
    """uint64 lattice hash. Vectorised mirror of ``kas_cell_hash()``.

    Negative lattice coordinates wrap modulo 2**64 here exactly as the C ``(uint64_t)`` cast
    does, which is what makes the native and numpy paths produce identical textures.
    """
    x = (xi.astype(np.uint64) * _K1) ^ (yi.astype(np.uint64) * _K2)
    x = x ^ (zi.astype(np.uint64) * _K3) ^ np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)
    return _mix64(x + _MADD)


def _hash_unit(h: np.ndarray) -> np.ndarray:
    """Uniform float in [0,1) from the low 24 bits (C: ``hash_unit``)."""
    return ((h & _U24).astype(np.float32) * _SCALE24).astype(np.float32)


def value_noise(points: np.ndarray, scale: float = 1.0, seed: int = 0, smooth: bool = True) -> np.ndarray:
    """Trilinear-interpolated hash noise in [0,1]."""
    p = np.asarray(points, dtype=np.float32) * float(scale)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.shape[1] == 2:
        p = np.concatenate([p, np.zeros((len(p), 1), np.float32)], axis=1)
    i0 = np.floor(p).astype(np.int64)
    f = p - i0
    u = _fade(f) if smooth else f
    out = np.zeros(len(p), np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                v = _hash_unit(_grid_hash(i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz, seed))
                w = (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1]) * (u[:, 2] if dz else 1 - u[:, 2])
                out += v * w
    return out.astype(np.float32)


def _grad(hashvals: np.ndarray) -> np.ndarray:
    """12-edge gradient vectors for Perlin noise."""
    idx = (hashvals % np.uint64(12)).astype(np.int64)
    g = np.array(
        [[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
         [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
         [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1]], dtype=np.float32
    )
    return g[idx]


def perlin3(points: np.ndarray, scale: float = 1.0, seed: int = 0) -> np.ndarray:
    """3-D gradient (Perlin) noise in ~[-1,1]; the workhorse for organic surfaces."""
    p = np.asarray(points, dtype=np.float32) * float(scale)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.shape[1] == 2:
        p = np.concatenate([p, np.zeros((len(p), 1), np.float32)], axis=1)
    i0 = np.floor(p).astype(np.int64)
    f = p - i0
    u = _fade(f)
    acc = np.zeros(len(p), np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                gi = i0 + np.array([dx, dy, dz], np.int64)
                h = _grid_hash(gi[:, 0], gi[:, 1], gi[:, 2], seed)
                g = _grad(h)
                d = f - np.array([dx, dy, dz], np.float32)
                w = (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1]) * (u[:, 2] if dz else 1 - u[:, 2])
                acc += w * np.einsum("ij,ij->i", g, d)
    return np.clip(acc * 1.9, -1.0, 1.0).astype(np.float32)


def perlin(points: np.ndarray, scale: float = 1.0, seed: int = 0) -> np.ndarray:
    """Alias for :func:`perlin3` accepting 2-D input as well."""
    return perlin3(points, scale, seed)


def noise2d_from_points(points: np.ndarray, scale: float = 1.0, seed: int = 0) -> np.ndarray:
    """Perlin sampled on a 2-D plane, mapped to [0,1] (terrain/height usage)."""
    return (perlin3(points, scale, seed) * 0.5 + 0.5).astype(np.float32)


def worley(points: np.ndarray, scale: float = 1.0, seed: int = 0, metric: str = "f1") -> np.ndarray:
    """Cellular/Worley distance field. ``metric``: f1 | f2 | f2-f1 | id."""
    p = np.asarray(points, dtype=np.float32) * float(scale)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.shape[1] == 2:
        p = np.concatenate([p, np.zeros((len(p), 1), np.float32)], axis=1)
    cell = np.floor(p).astype(np.int64)
    best1 = np.full(len(p), np.inf, np.float32)
    best2 = np.full(len(p), np.inf, np.float32)
    bid = np.zeros(len(p), np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = cell + np.array([dx, dy, dz], np.int64)
                # feature offsets: same three salted hashes the C kernel uses
                r1 = _hash_unit(_grid_hash(c[:, 0], c[:, 1], c[:, 2], seed))
                r2 = _hash_unit(_grid_hash(c[:, 0], c[:, 1], c[:, 2], (int(seed) + 11) & 0xFFFFFFFFFFFFFFFF))
                r3 = _hash_unit(_grid_hash(c[:, 0], c[:, 1], c[:, 2], (int(seed) + 23) & 0xFFFFFFFFFFFFFFFF))
                feature = np.stack([c[:, 0] + r1, c[:, 1] + r2, c[:, 2] + r3], axis=1).astype(np.float32)
                d = np.sqrt(((feature - p) ** 2).sum(axis=1))
                m1 = d < best1
                best2 = np.where(m1, best1, np.minimum(best2, d))
                bid = np.where(m1, (c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791), bid)
                best1 = np.where(m1, d, best1)
    if metric == "f1":
        return np.clip(best1 * 2.0, 0, 1).astype(np.float32)
    if metric == "f2":
        return np.clip(best2 * 2.0, 0, 1).astype(np.float32)
    if metric == "f2-f1":
        return np.clip((best2 - best1) * 2.5, 0, 1).astype(np.float32)
    if metric == "id":
        return ((bid.astype(np.uint32) & np.uint32(0xFFFF)).astype(np.float32) / 65535.0).astype(np.float32)
    raise ValidationError(f"worley metric must be f1|f2|f2-f1|id, got {metric!r}")


voronoi = worley


def fbm(points: np.ndarray, octaves: int = 4, scale: float = 1.0, lacunarity: float = 2.0,
        gain: float = 0.5, seed: int = 0, warp: float = 0.0, mode: str = "perlin") -> np.ndarray:
    """Fractal Brownian motion -- the default for terrain, clouds, rust and marble veins."""
    octaves = max(1, min(16, int(octaves)))
    p = np.asarray(points, dtype=np.float32)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.shape[1] == 2:
        p = np.concatenate([p, np.zeros((len(p), 1), np.float32)], axis=1)
    if warp > 0:
        w = np.stack([
            perlin3(p, scale * 0.7, seed + 101),
            perlin3(p, scale * 0.7, seed + 202),
            perlin3(p, scale * 0.7, seed + 303),
        ], axis=1)
        p = p + w * warp
    total = np.zeros(len(p), np.float32)
    amp, freq, norm = 1.0, float(scale), 0.0
    kern = perlin3 if mode == "perlin" else value_noise
    for o in range(octaves):
        n = kern(p * freq, 1.0, seed + o * 7919)
        if mode == "perlin":
            n = n * 0.5 + 0.5
        total += amp * n
        norm += amp
        amp *= gain
        freq *= lacunarity
    return np.clip(total / max(norm, 1e-6), 0.0, 1.0).astype(np.float32)


def ridged(points: np.ndarray, octaves: int = 5, scale: float = 1.0, seed: int = 0) -> np.ndarray:
    """Ridged multifractal (mountain crests, wood grain, torn fabric)."""
    p = np.asarray(points, np.float32)
    n = fbm(p, octaves, scale, seed=seed)
    return (1.0 - np.abs(n * 2 - 1)) ** 2


def multifractal(points: np.ndarray, octaves: int = 5, scale: float = 1.0, h: float = 1.0,
                 lacunarity: float = 2.0, seed: int = 0) -> np.ndarray:
    p = np.asarray(points, np.float32)
    total = np.zeros(len(p), np.float32)
    amp, freq, norm = 1.0, float(scale), 0.0
    for o in range(max(1, octaves)):
        n = np.abs(perlin3(p * freq, 1.0, seed + o * 7919)) + 1e-3
        total += amp * (n ** h)
        norm += amp
        amp *= 0.5 * (n ** 2).mean() ** 0.35
        freq *= 2.0
    return np.clip(total / max(norm, 1e-6), 0, 1)


def musgrave(points: np.ndarray, kind: str = "fbm", octaves: int = 5, scale: float = 1.0,
             detail: float = 1.0, roughness: float = 0.5, seed: int = 0) -> np.ndarray:
    """Blender's Musgrave-style set: fbm | ridged multifractal | hybrid multifractal."""
    kind = kind.lower()
    if kind in ("fbm", "multi_fractal"):
        return fbm(points, octaves, scale, seed=seed, gain=roughness)
    if kind.startswith("ridge"):
        return ridged(points, octaves, scale, seed=seed)
    if kind.startswith("hybrid"):
        p = np.asarray(points, np.float32)
        h = np.ones(len(p), np.float32)
        r = np.zeros(len(p), np.float32)
        w = np.zeros(len(p), np.float32)
        amp, freq, norm = 1.0, float(scale), 0.0
        for o in range(max(1, octaves)):
            n = np.abs(perlin3(p * freq, 1.0, seed + o * 7919)) * 2 - 1
            rr = np.clip(n * h * 0.5 + 0.5, 0, 1)
            r += w * rr
            w = np.clip(w + rr * detail, 0, 1)
            h = h * (1 + detail * rr)
            norm += w
            freq *= 2.0
        return np.clip(r / max(norm, 1e-6), 0, 1).astype(np.float32)
    raise ValidationError(f"musgrave kind must be fbm|ridged|hybrid, got {kind!r}")


# --------------------------------------------------------------------------- pattern generators

def checker(points: np.ndarray, scale: float = 1.0, color1=(0, 0, 0), color2=(1, 1, 1),
            softness: float = 0.0) -> np.ndarray:
    p = np.asarray(points, np.float32) * float(scale)
    if p.shape[1] < 2:
        p = np.concatenate([p, np.zeros((len(p), 2 - p.shape[1] + 1))], axis=1)
    m = ((np.floor(p[:, 0]).astype(np.int64) + np.floor(p[:, 1]).astype(np.int64)) % 2).astype(np.float32)
    if softness > 0:
        fx = 1.0 - np.abs((p[:, 0] % 1.0) - 0.5) * 2.0
        fy = 1.0 - np.abs((p[:, 1] % 1.0) - 0.5) * 2.0
        edge = np.minimum(fx, fy) / max(softness, 1e-4)
        m = np.where(m > 0.5, np.clip(edge, 0, 1), 1.0 - np.clip(edge, 0, 1))
    return sample_ramp(m, [[0.0, *color1], [1.0, *color2]])


def brick(points: np.ndarray, scale: float = 1.0, color1=(0.55, 0.25, 0.18),
          color2=(0.85, 0.85, 0.82), mortar: float = 0.02, offset: float = 0.5,
          row_height: float = 1.0, squash: float = 1.0) -> np.ndarray:
    p = np.asarray(points, np.float32) * float(scale)
    x, y = p[:, 0] / max(squash, 1e-4), p[:, 1] / max(row_height, 1e-4)
    row = np.floor(y).astype(np.int64)
    xx = x + (row % 2) * offset
    fx, fy = xx % 1.0, y % 1.0
    m = np.minimum(
        np.minimum(np.abs(fx - 0.5) * 2.0, 1.0),
        np.abs(fy - 0.5) * 2.0,
    )
    mask = (m > (1.0 - mortar * 2.0)).astype(np.float32)
    shade = value_noise(np.stack([np.floor(xx), row], axis=1), 1.0, 7) * 0.12
    base = np.where(mask > 0, 0.0, 1.0)
    col = sample_ramp(base, [[0.0, *color1], [1.0, *color2]])
    col = col * (1.0 - shade[:, None] * (1 - base)[:, None])
    return col


def windows(points: np.ndarray, pane: float = 2.2, floor: float = 3.2, duty: float = 0.16,
            mullion: float = 0.22, seed: int = 0, axis: str = "z",
            color_on=(1.0, 0.88, 0.72), color_off=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Facade lattice: a per-window lit/unlit mask, evaluated at metric world positions.

    This is the portable twin of :func:`kartik.backends.blender._build_windows`, which builds the
    same pattern out of Cycles nodes. ``points`` are metres; ``pane`` and ``floor`` are the pane
    pitch and storey height; ``mullion`` is the fraction of each cell that is dark structure; and
    ``duty`` is the fraction of windows that are on, chosen by a hash of the *cell index* so the
    lit panes are scattered rather than striped.

    The horizontal coordinate is the distance around the block (``hypot(x, y)``) and the vertical
    is ``z``, which makes the storey lines stay level on every facade without needing a normal --
    the preview layer evaluates generators at points only.

    Returns ``(N, 3)`` colours: ``color_on`` for a lit pane, ``color_off`` for dark spandrel, so
    the same function works as an emission mask and as a base colour.
    """
    p = np.asarray(points, np.float64)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.shape[-1] == 2:
        p = np.concatenate([p, np.zeros((len(p), 1))], axis=1)
    a = int("xyz".index(axis)) if axis in "xyz" else 2
    horiz = np.hypot(p[..., 0], p[..., 1]) if a == 2 else p[..., (a + 1) % 3]
    vert = p[..., a]
    u = np.asarray(horiz, np.float64) / max(1e-3, float(pane))
    v = np.asarray(vert, np.float64) / max(1e-3, float(floor))
    cu, cv = np.floor(u), np.floor(v)
    fu, fv = u - cu, v - cv
    m = float(np.clip(mullion, 0.0, 0.9)) * 0.5
    glass = (fu > m) & (fu < 1.0 - m) & (fv > m) & (fv < 1.0 - m)
    rnd = hash_float(np.stack([cu, cv, np.zeros_like(cu)], axis=-1), int(seed))
    on = glass & (rnd > 1.0 - float(np.clip(duty, 0.0, 1.0)))
    out = np.tile(np.asarray(color_off, np.float64), (len(p), 1))
    out[on] = np.asarray(color_on, np.float64)
    return out


def marble(points: np.ndarray, scale: float = 1.0, turbulence: float = 1.0, octaves: int = 5,
           axis: str = "x", seed: int = 0, ramp=None) -> np.ndarray:
    p = np.asarray(points, np.float32) * float(scale)
    t = fbm(p, octaves, 1.0, seed=seed) * turbulence
    k = {"x": 0, "y": 1, "z": 2}.get(axis, 0)
    v = np.sin((p[:, k] + t) * math.pi * 2.0) * 0.5 + 0.5
    return sample_ramp(v, ramp or [[0.0, 0.05, 0.05, 0.06], [1.0, 0.95, 0.95, 0.97]])


def wood(points: np.ndarray, scale: float = 1.0, axis: str = "z", rings: float = 6.0,
         distortion: float = 1.0, seed: int = 0, ramp=None) -> np.ndarray:
    p = np.asarray(points, np.float32) * float(scale)
    d = fbm(p * 0.6, 3, 1.0, seed=seed) * distortion
    r = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2) if axis == "z" else np.linalg.norm(p[:, :2], axis=1)
    v = np.sin((r + d) * math.pi * rings) * 0.5 + 0.5
    return sample_ramp(v, ramp or [[0.0, 0.28, 0.16, 0.08], [1.0, 0.62, 0.44, 0.24]])


def clouds(points: np.ndarray, scale: float = 1.0, octaves: int = 6, seed: int = 0,
           height: float = 0.6, bias: float = 0.0) -> np.ndarray:
    n = fbm(points, octaves, scale, seed=seed)
    n = np.clip((n - (height * 0.5)) * 2.0 + bias, 0, 1)
    return sample_ramp(n, [[0.0, 0.0, 0.0, 0.0], [0.55, 0.35, 0.4, 0.55], [1.0, 1.0, 1.0, 1.0]])


def stucci(points: np.ndarray, scale: float = 2.0, turbulence: float = 2.0, octaves: int = 4,
           seed: int = 0) -> np.ndarray:
    p = np.asarray(points, np.float32) * scale
    n = fbm(p + fbm(p, octaves, 1.0, seed=seed)[:, None] * turbulence, octaves, 1.0, seed=seed + 3)
    return np.clip(n, 0, 1)


def gradient(points: np.ndarray, kind: str = "linear", axis: str = "x", scale: float = 1.0,
             ramp=None) -> np.ndarray:
    p = np.asarray(points, np.float32) * float(scale)
    k = {"x": 0, "y": 1, "z": 2}.get(axis, 0)
    if kind in ("linear", "x", "y", "z"):
        v = p[:, k]
    elif kind == "spherical":
        v = 1.0 - np.linalg.norm(p, axis=1)
    elif kind == "radial":
        v = np.linalg.norm(p[:, [0, 1]], axis=1) if p.shape[1] > 1 else p[:, 0]
    elif kind == "quadratic":
        v = 1.0 - (p[:, k] ** 2)
    elif kind == "easing":
        v = mathx.smoothstep(p[:, k])
    else:
        raise ValidationError(f"gradient kind must be linear|spherical|radial|quadratic|easing, got {kind!r}")
    return sample_ramp(np.clip(v, 0, 1), ramp or [[0.0, 0, 0, 0], [1.0, 1, 1, 1]])


def spiral(points: np.ndarray, scale: float = 1.0, turns: float = 3.0) -> np.ndarray:
    p = np.asarray(points, np.float32) * scale
    a = np.arctan2(p[:, 1], p[:, 0]) / (2 * math.pi)
    r = np.linalg.norm(p[:, :2], axis=1)
    return np.clip((a * turns + r) % 1.0, 0, 1).astype(np.float32)


def color_ramp(stops: list[list[float]]) -> np.ndarray:
    """Normalise ramp stops to a dense 256x4 LUT (same layout Blender uses internally)."""
    lut = np.zeros((256, 4), np.float32)
    if not stops:
        lut[:, :3] = 1.0
        lut[:, 3] = 1.0
        return lut
    pts = sorted([[float(x) for x in s] for s in stops], key=lambda s: s[0])
    if len(pts) == 1:
        pts = [pts[0], list(pts[0])]
    if pts[0][0] > 0:
        pts.insert(0, [0.0] + pts[0][1:])
    if pts[-1][0] < 1:
        pts.append([1.0] + pts[-1][1:])
    for i in range(256):
        x = i / 255.0
        for k in range(len(pts) - 1):
            a, b = pts[k], pts[k + 1]
            if a[0] <= x <= b[0]:
                t = 0.0 if b[0] <= a[0] else (x - a[0]) / (b[0] - a[0])
                t = t * t * (3 - 2 * t)
                lut[i, 1:] = np.array(a[1:4], np.float32) * (1 - t) + np.array(b[1:4], np.float32) * t
                break
    lut[:, 3] = 1.0
    return lut


def sample_ramp(value: np.ndarray, stops: list[list[float]] | None = None) -> np.ndarray:
    """Map a scalar field through a colour ramp -> (N,3) RGB."""
    v = np.clip(np.asarray(value, np.float32), 0, 1)
    if not stops:
        return np.stack([v, v, v], axis=1).astype(np.float32)
    lut = color_ramp(stops)
    return lut[(v * 255).astype(np.int32)][:, 1:4].astype(np.float32)


# --------------------------------------------------------------------------- dispatch

GENERATORS: dict[str, Callable] = {
    "perlin": lambda p, **k: (perlin3(p, k.get("scale", 1.0), k.get("seed", 0)) * 0.5 + 0.5),
    "noise": lambda p, **k: value_noise(p, k.get("scale", 1.0), k.get("seed", 0)),
    "worley": lambda p, **k: worley(p, k.get("scale", 1.0), k.get("seed", 0), k.get("metric", "f1")),
    "voronoi": lambda p, **k: worley(p, k.get("scale", 1.0), k.get("seed", 0), k.get("metric", "f2-f1")),
    "clouds": lambda p, **k: fbm(p, k.get("octaves", 6), k.get("scale", 1.0), seed=k.get("seed", 0),
                                 warp=k.get("warp", 0.0)),
    "musgrave": lambda p, **k: musgrave(p, k.get("kind", "fbm"), k.get("octaves", 5), k.get("scale", 1.0)),
    "checker": lambda p, **k: checker(p, k.get("scale", 1.0), k.get("color1", (0, 0, 0)), k.get("color2", (1, 1, 1))),
    "brick": lambda p, **k: brick(p, k.get("scale", 1.0), k.get("brick_color", (.55, .25, .18)),
                                  k.get("mortar_color", (.85, .85, .82)), k.get("mortar", 0.02), k.get("offset", 0.5)),
    "marble": lambda p, **k: marble(p, k.get("scale", 1.0), k.get("turbulence", 1.0), k.get("octaves", 5),
                                    k.get("axis", "x"), k.get("seed", 0), k.get("ramp")),
    "wood": lambda p, **k: wood(p, k.get("scale", 1.0), k.get("axis", "z"), k.get("frequency", 6.0),
                                k.get("turbulence", 1.0), k.get("seed", 0), k.get("ramp")),
    "stucci": lambda p, **k: stucci(p, k.get("scale", 2.0), k.get("turbulence", 2.0), k.get("octaves", 4), k.get("seed", 0)),
    "gradient": lambda p, **k: gradient(p, k.get("kind", "linear"), k.get("axis", "x"), k.get("scale", 1.0), k.get("ramp")),
    "windows": lambda p, **k: windows(p, k.get("pane", 2.2), k.get("floor", 3.2),
                                      k.get("duty", 0.16), k.get("mullion", 0.22),
                                      k.get("seed", 0), k.get("axis", "z")),
    "ramp": lambda p, **k: sample_ramp((fbm(p, 1, k.get("scale", 1.0)) * 0.5 + 0.5), k.get("ramp")),
    "constant": lambda p, **k: np.tile(np.asarray(k.get("value", (1, 1, 1)), np.float32), (len(p), 1)),
}


def evaluate(kind: str, points: np.ndarray, params: dict | None = None) -> np.ndarray:
    """Evaluate a generator by name. Returns (N,3) colour or (N,) scalar."""
    fn = GENERATORS.get(kind)
    if fn is None:
        raise ValidationError(f"unknown texture generator {kind!r}", detail=sorted(GENERATORS))
    return fn(np.asarray(points, np.float32), **(params or {}))


def bake(spec, size: int = 256, seed: int | None = None, tile: bool = True) -> np.ndarray:
    """Rasterise a ``TextureSpec`` into an (size,size,3) float image for streaming/preview.

    Uses the optional C kernels when built (:mod:`kartik.native_bridge`) -- they are 4-6x
    faster for fbm/worley and let the UI show texture thumbnails instantly.
    """
    from .scene import TextureSpec

    if isinstance(spec, str):
        spec = TextureSpec(kind=spec)
    size = int(max(8, min(4096, size)))
    g = (np.arange(size, dtype=np.float32) + 0.5) / size
    U, V = np.meshgrid(g, g)
    pts = np.stack([U.ravel(), V.ravel(), np.zeros(size * size, np.float32)], axis=1) * spec.scale
    params = {
        "scale": 1.0,
        "seed": int(seed if seed is not None else spec.seed),
        "octaves": spec.octaves,
        "color1": spec.color1,
        "color2": spec.color2,
        "brick_color": spec.brick_color,
        "mortar_color": spec.mortar_color,
        "mortar": spec.mortar,
        "offset": spec.offset,
        "axis": spec.axis,
        "kind": spec.custom.get("kind", "linear" if spec.kind == "gradient" else "fbm"),
        "metric": spec.custom.get("metric", "f1"),
        "turbulence": spec.turbulence,
        "frequency": spec.frequency,
        "ramp": spec.ramp,
        "warp": spec.warp,
        "pane": spec.pane, "floor": spec.floor, "duty": spec.duty, "mullion": spec.mullion,
    }
    out = evaluate(spec.kind, pts, params)
    if out.ndim == 1:
        out = np.stack([out, out, out], axis=1)
    img = out.reshape(size, size, 3)
    if spec.contrast != 1.0 or spec.brightness:
        img = np.clip((img - 0.5) * spec.contrast + 0.5 + spec.brightness, 0, 1)
    if spec.invert:
        img = 1.0 - img
    if spec.detail and spec.kind in ("perlin", "clouds", "marble", "wood", "stucci"):
        fine = evaluate("perlin", pts * (1.0 + spec.detail * 4.0), {"scale": 1.0, "seed": params["seed"] + 5, "octaves": 2})
        fine = np.asarray(fine, np.float32).reshape(size, size, *(() if np.asarray(fine).ndim == 1 else (-1,)))
        if fine.ndim == 2:
            fine = fine[..., None]
        img = np.clip(img * 0.9 + fine * 0.1, 0, 1)
    return img.astype(np.float32)
