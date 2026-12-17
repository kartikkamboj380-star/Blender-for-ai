# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Procedural geometry: primitive generators, mesh operations and spatial acceleration.

Design goals:

* **Engine independent.** Everything returns ``verts``/``faces`` numpy arrays, which are fed
  either to ``MeshSpec`` (preview renderer) or to ``bpy.data.meshes.from_pydata`` (Blender).
* **Budget aware.** Generators accept a ``segments``/``rings``/``subdiv`` dial and
  :func:`estimate_tris` lets the pipeline clamp procedural detail to the RAM budget *before*
  generating, instead of generating and discarding.
* **Deterministic.** No unseeded randomness; same parameters -> same vertex order (essential
  for reproducible renders and meaningful diffs between agent iterations).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from . import mathx
from .errors import ValidationError
from .scene import MeshSpec

__all__ = [
    "PRIMITIVES",
    "make_primitive",
    "estimate_tris",
    "plane", "cube", "uv_sphere", "ico_sphere", "cylinder", "cone", "torus", "torus_knot",
    "capsule", "grid", "stairs", "disc", "line_box",
    "terrain", "heightfield", "scatter", "spiral_stairs",
    "mesh_normals", "vertex_normals", "recalc_face_normals", "merge_by_distance",
    "subdivide", "bevel_edges", "solidify", "mirror", "array_transform", "displace",
    "smooth_laplacian", "decimate_cluster", "triangulate", "uv_from_bounds",
    "uv_box_project", "bounds", "fit_to_box", "center_mesh", "weld_mesh",
    "BVH", "mesh_hash",
]

TRI = np.int32
VEC = np.float32


# --------------------------------------------------------------------------- primitives

def pad_faces(faces) -> np.ndarray:
    """Normalise a face list to a rectangular (M,4) int32 array padded with -1.

    Mixed triangles/quads/n-gons are legal in a scene document (Blender stores n-gons), so
    every generator funnels through here instead of assuming homogeneous tuples.
    """
    if isinstance(faces, np.ndarray):
        a = faces.astype(np.int32)
        if a.ndim == 1:
            return a.reshape(-1, 4) if a.size % 4 == 0 else a.reshape(-1, 3)
        if a.shape[1] == 4:
            return a
        if a.shape[1] == 3:
            return np.concatenate([a, np.full((a.shape[0], 1), -1, np.int32)], axis=1)
        pad = np.full((a.shape[0], max(0, 4 - a.shape[1])), -1, np.int32)
        return np.concatenate([a, pad], axis=1) if a.shape[1] < 4 else a[:, :4]
    rows = [list(f) for f in faces]
    if not rows:
        return np.zeros((0, 4), np.int32)
    if max(len(r) for r in rows) > 4:  # fan-triangulate big n-gons, keep quads intact
        flat = []
        for r in rows:
            r = [int(x) for x in r]
            if len(r) <= 4:
                flat.append(r)
            else:
                flat += [(r[0], r[k], r[k + 1]) for k in range(1, len(r) - 1)]
        rows = flat
    width = max(4, max(len(r) for r in rows))
    out = np.full((len(rows), width), -1, np.int32)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return out


def _finish(verts: np.ndarray, faces, smooth: bool = True, name: str = "mesh") -> MeshSpec:
    faces = pad_faces(faces)
    if faces.ndim == 2 and faces.shape[1] == 3:
        pad = np.full((faces.shape[0], 1), -1, dtype=np.int32)
        faces = np.concatenate([faces, pad], axis=1)
    return MeshSpec(verts=np.asarray(verts, dtype=np.float32), faces=faces,
                    smooth=smooth, name=name)


def plane(size: float = 2.0, subdivisions: int = 0) -> MeshSpec:
    s = size / 2.0
    verts = [(-s, -s, 0.0), (s, -s, 0.0), (s, s, 0.0), (-s, s, 0.0)]
    faces = [(0, 1, 2, 3)]
    m = _finish(np.array(verts, dtype=np.float32), faces, name="plane")
    return subdivide(m, level=subdivisions) if subdivisions else m


def cube(size: float = 2.0, subdivisions: int = 0) -> MeshSpec:
    s = size / 2.0
    v = np.array(
        [
            [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
            [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s],
        ],
        dtype=np.float32,
    )
    f = np.array(
        [
            [0, 4, 7, 3], [1, 2, 6, 5], [2, 3, 7, 6], [0, 1, 5, 4],
            [3, 2, 1, 0], [4, 5, 6, 7],
        ],
        dtype=np.int32,
    )
    m = _finish(v, f, smooth=False, name="cube")
    return subdivide(m, level=subdivisions) if subdivisions else m


def uv_sphere(radius: float = 1.0, segments: int = 32, rings: int = 16) -> MeshSpec:
    segments = max(3, int(segments))
    rings = max(2, int(rings))
    vs = np.linspace(0, math.pi, rings + 1)
    us = np.linspace(0, 2 * math.pi, segments + 1)
    zs, rs = np.cos(vs), np.sin(vs)
    ax, ay = np.cos(us), np.sin(us)
    x = (rs[:, None] * ax[None, :]) * radius
    y = (rs[:, None] * ay[None, :]) * radius
    z = (zs[:, None] * np.ones_like(us)[None, :]) * radius
    pts = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    idx = lambda r, s: r * (segments + 1) + s  # noqa: E731
    faces = []
    for r in range(rings):
        for s in range(segments):
            a, b = idx(r, s), idx(r + 1, s)
            c, d = idx(r + 1, s + 1), idx(r, s + 1)
            if r == 0:
                faces.append((a, c, b))
            elif r == rings - 1:
                faces.append((a, d, c, b))
            else:
                faces.append((a, d, c, b))
    return _finish(pts, faces, name="uv_sphere")


def ico_sphere(radius: float = 1.0, subdivisions: int = 2) -> MeshSpec:
    t = (1.0 + math.sqrt(5.0)) / 2.0
    v = np.array(
        [
            (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
            (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
            (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
        ],
        dtype=np.float32,
    )
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = np.array(
        [
            (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
            (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
            (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
            (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
        ],
        dtype=np.int32,
    )
    m = MeshSpec(verts=v * radius, faces=np.column_stack([f, np.full(len(f), -1, np.int32)]),
                 smooth=True, name="ico_sphere")
    for _ in range(max(0, int(subdivisions))):
        m = subdivide(m, level=1, smooth_only=True)
        n = np.linalg.norm(m.verts, axis=1, keepdims=True)
        m.verts = (m.verts / np.maximum(n, 1e-7) * radius).astype(np.float32)
    return m


def lathe(profile=None, segments: int = 32, close_top: bool = True, close_bottom: bool = True,
          name: str = "lathe", scale: float = 1.0) -> MeshSpec:
    """Revolve a (radius, height) profile around Z.

    This is the general procedural-turning primitive: vases, bottles, pillars, lenses and
    capsules are all one profile away, and it is how KARTIK avoids shipping mesh files.
    ``profile`` is a sequence of ``(radius, z)`` pairs, ordered bottom to top; a radius of 0
    closes that end on the axis.
    """
    if profile is None:  # a default vase, so make_primitive("lathe") is useful on its own
        profile = [(0, -1.0), (0.42, -0.85), (0.62, -0.3), (0.34, 0.25), (0.3, 0.6),
                   (0.46, 0.95), (0.44, 1.0), (0, 1.0)]
    raw = np.asarray(profile, dtype=np.float32)
    if raw.ndim == 1:
        raw = raw.reshape(-1, 2)
    if raw.ndim != 2 or raw.shape[1] != 2:
        # A (N,3) profile used to be reshape(-1,2)'d into scrambled-but-valid geometry.
        raise ValidationError(
            f"lathe profile must be (radius, z) pairs, got shape {raw.shape}",
            detail="pass [(r0, z0), (r1, z1), ...] ordered bottom to top; a radius of 0 closes that end")
    prof = raw * float(scale)
    if len(prof) < 2:
        raise ValidationError("lathe profile needs at least two (radius, z) points")
    segments = max(3, int(segments))
    a = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    rings = [np.stack([ca * r, sa * r, np.full(segments, z)], axis=1) for r, z in prof]
    verts = np.concatenate(rings).astype(np.float32)
    faces: list[tuple] = []
    for i in range(len(prof) - 1):
        r0, r1 = i * segments, (i + 1) * segments
        for j in range(segments):
            k = (j + 1) % segments
            faces.append((r0 + j, r0 + k, r1 + k, r1 + j))
    if close_bottom and prof[0, 0] > 0:
        c = len(verts)
        verts = np.concatenate([verts, np.array([[0.0, 0.0, prof[0, 1]]], np.float32)])
        faces += [tuple((c,) + tuple(range(i + 1, i - 1 if i else segments, -1)))[:1] + (i, (i + 1) % segments)
                  for i in range(segments)]
    if close_top and prof[-1, 0] > 0:
        c = len(verts)
        verts = np.concatenate([verts, np.array([[0.0, 0.0, prof[-1, 1]]], np.float32)])
        base = (len(prof) - 1) * segments
        faces += [(c, base + (i + 1) % segments, base + i) for i in range(segments)]
    return _finish(verts, faces, name=name)


def cylinder(radius: float = 1.0, depth: float = 2.0, segments: int = 32, cap: bool = True) -> MeshSpec:
    segments = max(3, int(segments))
    h = depth / 2.0
    a = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    top = np.stack([ca * radius, sa * radius, np.full(segments, h)], axis=1).astype(np.float32)
    bot = np.stack([ca * radius, sa * radius, np.full(segments, -h)], axis=1).astype(np.float32)
    # vertex layout: [0..S) bottom ring, [S..2S) top ring, 2S = bottom centre, 2S+1 = top centre
    S = segments
    ct, cb = 2 * S, 2 * S + 1
    verts = np.concatenate([bot, top, np.array([[0.0, 0.0, -h], [0.0, 0.0, h]], np.float32)])
    faces: list[tuple] = []
    for i in range(S):
        j = (i + 1) % S
        faces.append((i, j, j + S, i + S))          # wall (outward normal via CCW from outside)
    if cap:
        for i in range(S):
            j = (i + 1) % S
            faces.append((ct, j, i))                # bottom cap, facing -Z
            faces.append((cb, i + S, j + S))        # top cap, facing +Z
    return _finish(verts, faces, name="cylinder")


def cone(radius: float = 1.0, depth: float = 2.0, segments: int = 32, apex: bool = True) -> MeshSpec:
    segments = max(3, int(segments))
    h = depth / 2.0
    a = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    base = np.stack([np.cos(a) * radius, np.sin(a) * radius, np.full(segments, -h)], axis=1)
    faces: list[tuple] = []
    if apex:
        verts = np.concatenate([base.astype(np.float32), np.array([[0.0, 0.0, h]], np.float32)])
        for i in range(segments):
            faces.append((segments, i, (i + 1) % segments))
    else:
        top = np.stack([np.cos(a) * radius * 0.35, np.sin(a) * radius * 0.35,
                        np.full(segments, h)], axis=1).astype(np.float32)
        verts = np.concatenate([base.astype(np.float32), top])
        for i in range(segments):
            j = (i + 1) % segments
            faces.append((i, j, j + segments, i + segments))
        faces.append(tuple(range(segments, 2 * segments)))
    faces.append(tuple(range(segments - 1, -1, -1)))  # base cap
    return _finish(verts, faces, name="cone")


def torus(major_radius: float = 1.0, minor_radius: float = 0.35,
          major_segments: int = 48, minor_segments: int = 16) -> MeshSpec:
    ms, ns = max(3, int(major_segments)), max(3, int(minor_segments))
    u = np.linspace(0, 2 * math.pi, ms, endpoint=False)
    v = np.linspace(0, 2 * math.pi, ns, endpoint=False)
    U, V = np.meshgrid(u, v, indexing="ij")
    x = (major_radius + minor_radius * np.cos(V)) * np.cos(U)
    y = (major_radius + minor_radius * np.cos(V)) * np.sin(U)
    z = minor_radius * np.sin(V)
    verts = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32)
    idx = lambda i, j: (i % ms) * ns + (j % ns)  # noqa: E731
    faces = [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1))
             for i in range(ms) for j in range(ns)]
    return _finish(verts, faces, name="torus")


def torus_knot(p: int = 2, q: int = 3, radius: float = 1.0, thickness: float = 0.25,
               segments: int = 128, sides: int = 12) -> MeshSpec:
    segments, sides = max(8, int(segments)), max(3, int(sides))
    ts = np.linspace(0, 2 * math.pi * p, segments, endpoint=False)
    def rr(t):
        return radius * (2 + np.cos(q * t / p)) / 3.0

    # parametric (p,q) knot swept along a circle (stable, self-intersecting at high q)
    path = np.stack([rr(ts) * np.cos(ts), rr(ts) * np.sin(ts), radius * 0.4 * np.cos(q * ts / p)], axis=1)
    tang = np.gradient(path, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    nrm = np.cross(tang, np.tile(up, (segments, 1)))
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    bino = np.cross(tang, nrm)
    ang = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    ring = []
    for i in range(segments):
        off = (np.cos(ang)[:, None] * nrm[i] + np.sin(ang)[:, None] * bino[i]) * thickness
        ring.append(path[i] + off)
    verts = np.concatenate(ring).astype(np.float32)
    faces = [(i * sides + j, i * sides + (j + 1) % sides,
              ((i + 1) % segments) * sides + (j + 1) % sides,
              ((i + 1) % segments) * sides + j) for i in range(segments) for j in range(sides)]
    return _finish(verts, faces, name="torus_knot")


def capsule(radius: float = 0.5, depth: float = 2.0, segments: int = 24, rings: int = 8) -> MeshSpec:
    """A cylinder with hemispherical ends, built as a lathe profile (exact, smooth, watertight)."""
    radius = max(1e-4, float(radius))
    straight = max(0.0, float(depth) - 2 * radius)
    z0, z1 = -straight / 2.0, straight / 2.0
    prof: list[tuple[float, float]] = []
    for k in range(int(rings) + 1):                      # bottom hemisphere, -Z pole up to equator
        th = -math.pi / 2 + (math.pi / 2) * (k / max(1, rings))
        prof.append((radius * math.cos(th), z0 + radius * math.sin(th)))
    for k in range(1, int(rings) + 1):                    # top hemisphere, equator up to +Z pole
        th = (math.pi / 2) * (k / max(1, rings))
        prof.append((radius * math.cos(th), z1 + radius * math.sin(th)))
    return lathe(prof, segments=segments, close_top=False, close_bottom=False, name="capsule")


def grid(size: float = 10.0, x: int = 10, y: int = 10) -> MeshSpec:
    x, y = max(1, int(x)), max(1, int(y))
    gx = np.linspace(-size / 2, size / 2, x + 1)
    gy = np.linspace(-size / 2, size / 2, y + 1)
    X, Y = np.meshgrid(gx, gy)
    verts = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size, dtype=np.float32)], axis=1)
    w = x + 1
    faces = [(i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j)
             for i in range(y) for j in range(x)]
    return _finish(verts.astype(np.float32), faces, name="grid")


def stairs(steps: int = 8, width: float = 2.0, rise: float = 0.25, run: float = 0.28) -> MeshSpec:
    """A staircase built from box segments -- handy for architectural agent shots."""
    steps = max(1, int(steps))
    verts, faces = [], []
    patterns = ((0, 4, 7, 3), (1, 2, 6, 5), (2, 3, 7, 6), (0, 1, 5, 4), (3, 2, 1, 0), (4, 5, 6, 7))
    for i in range(steps):
        z0, z1 = i * rise, (i + 1) * rise
        y0, y1 = i * run, (i + 1) * run
        base = len(verts)
        verts += [
            (-width / 2, y0, z0), (width / 2, y0, z0), (width / 2, y1, z0), (-width / 2, y1, z0),
            (-width / 2, y0, z1), (width / 2, y0, z1), (width / 2, y1, z1), (-width / 2, y1, z1),
        ]
        for pattern in patterns:
            faces.append(tuple(base + k for k in pattern))
    return _finish(np.array(verts, np.float32), faces, smooth=False, name="stairs")


def disc(radius: float = 1.0, segments: int = 48) -> MeshSpec:
    segments = max(3, int(segments))
    a = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    ring = np.stack([np.cos(a) * radius, np.sin(a) * radius, np.zeros(segments)], axis=1)
    verts = np.vstack([np.array([[0, 0, 0]], np.float32), ring.astype(np.float32)])
    faces = [(0, i + 1, (i + 1) % segments + 1) for i in range(segments)]
    return _finish(verts, faces, name="disc")


def line_box(start=(0, 0, 0), end=(0, 0, 1), radius: float = 0.02, segments: int = 6) -> MeshSpec:
    """A cylinder stretched between two points (cabling, rigging, light bars)."""
    s, e = np.asarray(start, np.float32), np.asarray(end, np.float32)
    d = e - s
    length = float(np.linalg.norm(d)) or 1e-4
    c = cylinder(radius=radius, depth=length, segments=segments)
    quat = _track_quat(d / length)
    m = mathx.compose_matrix(quaternion=quat)
    c.verts = mathx.transform_points(c.verts, m)
    c.verts = (c.verts + (s + e) / 2).astype(np.float32)
    return _finish(c.verts, c.faces, name="line_box")


def _track_quat(direction) -> np.ndarray:
    """Quaternion rotating +Z onto *direction* (Blender's ``Vector.to_track_quat('Z','Y')``)."""
    d = mathx.safe_normalize(direction, fallback=(0, 0, 1))
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(z, d)
    c = float(np.dot(z, d))
    if c < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)  # 180 deg about Y
    s = math.sqrt(max(0.0, (1.0 + c) * 2.0))
    w = s * 0.5
    x, y, zz = v[0] / s, v[1] / s, v[2] / s
    return mathx.quat_norm(np.array([w, x, y, zz], dtype=np.float32))


def heightfield(path: Sequence[Sequence[float]]) -> MeshSpec:
    """Extrude a 2-D height array into a watertight-ish surface mesh."""
    h = np.asarray(path, dtype=np.float32)
    if h.ndim != 2:
        raise ValidationError("heightfield expects a 2-D array")
    ny, nx = h.shape
    xs, ys = np.meshgrid(np.arange(nx, dtype=np.float32), np.arange(ny, dtype=np.float32))
    verts = np.stack([xs.ravel(), ys.ravel(), h.ravel()], axis=1)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.append((a, a + 1, a + nx + 1, a + nx))
    return _finish(verts.astype(np.float32), faces, name="heightfield")


def terrain(size: float = 50.0, resolution: int = 96, height: float = 4.0, seed: int = 0,
           fn: Callable | None = None, water_level: float = 0.0) -> MeshSpec:
    """Noise-driven landscape with an optional custom elevation function."""
    from .procedural import fbm

    resolution = int(max(4, min(512, resolution)))
    g = np.linspace(-size / 2, size / 2, resolution)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X.ravel(), Y.ravel(), np.zeros(resolution * resolution, np.float32)], axis=1)
    if fn is not None:
        H = np.asarray(fn(X, Y), dtype=np.float32)
    else:
        H = (fbm(pts[:, :2] / (size / 6.0), octaves=6, seed=seed) * 0.5 + 0.5) ** 1.4
        H *= height
        H = np.maximum(H, water_level).astype(np.float32)
    verts = np.stack([X.ravel(), Y.ravel(), H.ravel()], axis=1).astype(np.float32)
    w = resolution
    faces = [(i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j)
             for i in range(resolution - 1) for j in range(resolution - 1)]
    return _finish(verts, faces, name="terrain")


def spiral_stairs(turns: float = 3.0, radius: float = 1.5, width: float = 0.9,
                  rise: float = 3.0, steps: int = 40) -> MeshSpec:
    steps = max(2, int(steps))
    verts, faces = [], []
    for i in range(steps):
        t0, t1 = i / steps, (i + 1) / steps
        a0, a1 = t0 * turns * 2 * math.pi, t1 * turns * 2 * math.pi
        z0, z1 = t0 * rise, t1 * rise
        quad = [
            (math.cos(a0) * radius, math.sin(a0) * radius, z0),
            (math.cos(a0) * (radius + width), math.sin(a0) * (radius + width), z0),
            (math.cos(a1) * (radius + width), math.sin(a1) * (radius + width), z1),
            (math.cos(a1) * radius, math.sin(a1) * radius, z1),
        ]
        verts += quad
        k = len(verts) - 4
        faces.append((k, k + 1, k + 2, k + 3))
    return _finish(np.array(verts, np.float32), faces, name="spiral_stairs")


def scatter(centers: np.ndarray, template: MeshSpec, scale: float | np.ndarray = 1.0,
            rotations: np.ndarray | None = None) -> MeshSpec:
    """Instance a template mesh at N positions (fast, no dependency on Blender dupli-groups)."""
    centers = np.asarray(centers, dtype=np.float32).reshape(-1, 3)
    n = len(centers)
    tv = np.asarray(template.verts, np.float32)
    tf = np.asarray(template.faces, np.int32)
    # A uniform scale must broadcast: ``np.isscalar(1.0)`` is true and the old branch then tried to
    # reshape the scalar itself into (3,), so scatter() raised on its own default argument and could
    # only ever be called with an explicit 3-vector.
    arr = np.asarray(scale, np.float32)
    if arr.ndim == 0:
        scales = np.tile(np.array([float(arr)] * 3, np.float32), (n, 1))
    elif arr.shape[-1] == 3 and arr.reshape(-1, 3).shape[0] == 1:
        scales = np.tile(arr.reshape(1, 3), (n, 1))
    elif arr.ndim == 1 and arr.size == n:
        scales = np.repeat(arr.reshape(n, 1), 3, axis=1)      # one uniform scale per instance
    else:
        scales = arr.reshape(n, 3)
    out_v = np.empty((n * len(tv), 3), np.float32)
    out_f = np.empty((n * len(tf), tf.shape[1]), np.int32)
    for i in range(n):
        v = tv * scales[i]
        if rotations is not None:
            m = mathx.compose_matrix(quaternion=rotations[i])
            v = mathx.transform_points(v, m)
        out_v[i * len(tv):(i + 1) * len(tv)] = v + centers[i]
        out_f[i * len(tf):(i + 1) * len(tf)] = tf + i * len(tv)
    return _finish(out_v, out_f, name="scatter")


PRIMITIVES: dict[str, Callable] = {
    "plane": plane, "cube": cube, "sphere": uv_sphere, "uv_sphere": uv_sphere,
    "ico_sphere": ico_sphere, "cylinder": cylinder, "cone": cone, "torus": torus,
    "torus_knot": torus_knot, "capsule": capsule, "grid": grid, "stairs": stairs,
    "disc": disc, "line_box": line_box, "spiral_stairs": spiral_stairs, "lathe": lathe,
}


def _lathe_default_profile() -> list:
    """The profile lathe() uses when none is given -- kept in one place so the estimate matches."""
    import inspect

    fn = PRIMITIVES.get("lathe")
    src = inspect.getsource(fn) if fn is not None else ""
    # lathe(profile=None) builds a default vase-like curve internally; read its row count once.
    try:
        mesh = fn(profile=None, segments=3)
        v = np.asarray(mesh.verts, np.float32)
        return [0] * (len(v) // 3 + 1)
    except Exception:  # noqa: BLE001 - the fallback only has to be the right order of magnitude
        return [0] * 8


_DEFAULT_CACHE: dict[str, dict] = {}


def _primitive_defaults(kind: str) -> dict:
    """The builder's own default argument values, so estimates cannot drift from the geometry."""
    cached = _DEFAULT_CACHE.get(kind)
    if cached is not None:
        return cached
    import inspect

    fn = PRIMITIVES.get(kind)
    out: dict = {}
    if fn is not None:
        for name, param in inspect.signature(fn).parameters.items():
            if param.default is not inspect._empty and isinstance(param.default, (int, float, bool, str)):
                out[name] = param.default
    _DEFAULT_CACHE[kind] = out
    return out


def estimate_tris(primitive: str, params: dict | None = None) -> int:
    """Cheap triangle-count prediction so the pipeline can clamp detail before building.

    The defaults come from the builder's own signature rather than a hand-copied table: ``torus`` used
    to be scored as ``32*16=512`` triangles when its real mesh is ``48*16`` quads = 1536 triangles, and
    a 3x undercount is enough to talk the memory budget into approving geometry it cannot hold.
    """
    p = dict(params or {})
    prim = (primitive or "cube").lower()
    defaults = _primitive_defaults(prim)
    resolved = {**defaults, **_resolve_params(prim, PRIMITIVES[prim], p)} if prim in PRIMITIVES else defaults
    resolved.update({k: v for k, v in p.items() if k in defaults})

    def num(key: str, fallback: int = 1) -> int:
        try:
            return int(resolved.get(key, fallback))
        except (TypeError, ValueError):
            return fallback

    seg = num("segments", num("major_segments", 32))
    rings = num("rings", num("minor_segments", 16))
    if prim in ("plane", "grid"):
        if prim == "grid":
            return max(1, num("x", 10)) * max(1, num("y", 10)) * 2
        return max(1, num("subdivisions", 0) + 1) ** 2 * 2
    if prim == "cube":
        sub = max(0, num("subdivisions", 0))
        return 12 * (4 ** sub) if sub else 12
    if prim in ("sphere", "uv_sphere"):
        return max(1, seg) * max(1, rings) * 2
    if prim == "ico_sphere":
        return 20 * (4 ** max(0, min(5, num("subdivisions", 2))))
    if prim == "disc":
        return max(3, seg)
    if prim == "cylinder":
        return seg * (4 if resolved.get("cap", True) else 2)
    if prim == "cone":
        return seg * (2 if resolved.get("cap", True) else 1)
    if prim in ("torus",):
        return num("major_segments", 48) * num("minor_segments", 16) * 2
    if prim == "torus_knot":
        return num("segments", 128) * num("sides", 12) * 2
    if prim == "capsule":
        return seg * max(2, rings) * 2
    if prim == "lathe":
        prof = resolved.get("profile") or _lathe_default_profile()
        rows = len(prof) if isinstance(prof, (list, tuple, np.ndarray)) else 8
        return max(1, num("segments", 32)) * max(1, rows - 1) * 2
    if prim in ("line_box",):
        return max(3, num("segments", 6)) * 4
    if prim in ("stairs",):
        return max(1, num("steps", 8)) * 12
    if prim == "spiral_stairs":
        return max(1, num("steps", 40)) * 2
    if prim in ("terrain", "heightfield"):
        return max(1, num("resolution", num("divisions", 96))) ** 2 * 2
    if prim == "scatter":
        return max(1, int(resolved.get("count", 1))) * 12
    return seg * max(rings, 8) * 2


#: Synonyms agents reach for, per primitive: ``alias -> ((target, scale), ...)``.
#:
#: A generated scene will say ``{"primitive": "grid", "params": {"divisions": 48}}`` or
#: ``{"primitive": "cylinder", "params": {"height": 3}}``. Both are unambiguous, and silently dropping
#: them produced a 10x10 grid at "48 divisions" with no error anywhere -- the worst possible failure
#: mode for a system whose only operator is a language model. So: translate the common synonyms, and
#: raise with the legal names for everything else.
_PARAM_ALIASES: dict[str, dict[str, tuple[tuple[str, float], ...]]] = {
    "*": {
        "diameter": (("radius", 0.5),),
        "r": (("radius", 1.0),),
        "height": (("depth", 1.0),),
        "length": (("depth", 1.0),),
        "thickness": (("depth", 1.0),),
        "tube_radius": (("minor_radius", 1.0),),
        "ring_radius": (("major_radius", 1.0),),
        "smooth": (("subdivisions", 1.0),),
    },
    "grid": {"divisions": (("x", 1.0), ("y", 1.0)), "res": (("x", 1.0), ("y", 1.0)),
             "rows": (("y", 1.0),), "cols": (("x", 1.0),), "subdivisions": (("x", 1.0), ("y", 1.0))},
    "plane": {"divisions": (("subdivisions", 1.0),), "res": (("subdivisions", 1.0),)},
    "cube": {"divisions": (("subdivisions", 1.0),), "edge": (("size", 1.0),),
             "dims": (("size", 1.0),), "extent": (("size", 1.0),)},
    "uv_sphere": {"divisions": (("segments", 1.0), ("rings", 1.0)), "subdivisions": (("segments", 1.0),),
                  "lat": (("rings", 1.0),), "lon": (("segments", 1.0),)},
    "sphere": {"divisions": (("segments", 1.0), ("rings", 1.0)), "subdivisions": (("segments", 1.0),),
               "lat": (("rings", 1.0),), "lon": (("segments", 1.0),)},
    "ico_sphere": {"detail": (("subdivisions", 1.0),), "subdiv": (("subdivisions", 1.0))},
    "cylinder": {"sides": (("segments", 1.0),), "radius_top": (("radius", 1.0),),
                 "divisions": (("segments", 1.0),)},
    "cone": {"sides": (("segments", 1.0),), "base_radius": (("radius", 1.0),),
             "divisions": (("segments", 1.0),)},
    "capsule": {"sides": (("segments", 1.0),), "divisions": (("segments", 1.0),)},
    "disc": {"sides": (("segments", 1.0),), "divisions": (("segments", 1.0),)},
    "torus": {"segments": (("major_segments", 1.0),), "sides": (("minor_segments", 1.0),),
              "subdivisions": (("major_segments", 1.0), ("minor_segments", 1.0)),
              "size": (("major_radius", 1.0),)},
    "lathe": {"points": (("profile", 1.0),), "profile_points": (("profile", 1.0),),
              "steps": (("segments", 1.0),), "sides": (("segments", 1.0),)},
    "stairs": {"count": (("steps", 1.0),), "step_height": (("rise", 1.0),), "step_depth": (("run", 1.0),)},
    "spiral_stairs": {"count": (("steps", 1.0),), "height": (("rise", 1.0),)},
    "torus_knot": {"tube": (("thickness", 1.0),), "sides": (("segments", 1.0),)},
}


def _resolve_params(kind: str, fn, params: dict) -> dict:
    """Map agent-parameter names onto the builder's real arguments; refuse the rest."""
    legal = _sig_keys(fn)
    table = {**_PARAM_ALIASES.get("*", {}), **_PARAM_ALIASES.get(kind, {})}
    out: dict[str, Any] = {}
    unknown = []
    for key, value in (params or {}).items():
        clean = str(key).strip().replace("-", "_").lower()
        if clean in legal:
            out[clean] = value
            continue
        targets = table.get(clean)
        if targets is None:
            unknown.append(clean)
            continue
        for target, scale in targets:
            if target not in legal:
                continue
            if scale == 1.0:
                out[target] = value
            else:
                try:
                    out[target] = type(value)(value * scale) if isinstance(value, (int, float)) \
                        else value * scale
                except TypeError:
                    out[target] = value * scale
    if unknown:
        raise ValidationError(f"unknown parameter(s) for primitive {kind!r}: {', '.join(unknown)}",
                              detail={"legal": sorted(legal), "aliases": sorted(table),
                                      "unknown": unknown})
    return out


def make_primitive(kind: str, params: dict | None = None) -> MeshSpec:
    """Instantiate a named primitive with kwargs (this is what ``primitive`` in a scene means).

    Unknown parameter names raise instead of being ignored -- see :func:`_resolve_params`.
    """
    kind = (kind or "cube").lower().replace("-", "_")
    p = dict(params or {})
    if kind in ("terrain",):
        return terrain(**_resolve_params(kind, terrain, p))
    if kind in ("heightfield",):
        return heightfield(p.get("values", p.get("data", p.get("path", [[0]]))))
    if kind == "scatter":
        c = np.asarray(p.get("centers", []), np.float32)
        t = make_primitive(p.get("template", "cube"), p.get("template_params"))
        return scatter(c, t, p.get("scale", 1.0), np.asarray(p["rotations"], np.float32) if p.get("rotations") else None)
    if kind == "mesh":  # explicit verts/faces
        return MeshSpec.from_dict(p)
    fn = PRIMITIVES.get(kind)
    if fn is None:
        raise ValidationError(f"unknown primitive {kind!r}",
                              detail={"known": sorted(set(PRIMITIVES) | {"terrain", "heightfield", "scatter", "mesh"})})
    return _prune_orphans(fn(**_resolve_params(kind, fn, p)))


def _prune_orphans(mesh: MeshSpec) -> MeshSpec:
    """Drop vertices no face references.

    ``uv_sphere`` allocates a pole vertex per cap triangle for the UV seam and leaves one spare behind.
    Carrying it costs memory in every backend and, worse, yields a zero-length vertex normal that
    shades as a black spot in the preview rasteriser.
    """
    try:
        verts = np.asarray(mesh.verts, np.float32)
        faces = np.asarray(mesh.faces, np.int32)
    except (AttributeError, ValueError, TypeError):
        return mesh
    if verts.ndim != 2 or faces.ndim != 2 or not len(faces):
        return mesh
    keep = np.zeros(len(verts), bool)
    live = faces[faces >= 0]
    if not len(live):
        return mesh
    keep[live] = True
    if keep.all():
        return mesh
    remap = np.full(len(verts), -1, np.int64)
    remap[keep] = np.arange(int(keep.sum()))
    mesh.verts = verts[keep]
    shifted = remap[faces]
    mesh.faces = np.where(faces >= 0, shifted, -1).astype(np.int32)
    if getattr(mesh, "uvs", None) is not None:
        uvs = np.asarray(mesh.uvs, np.float32)
        if uvs.ndim == 2 and len(uvs) == len(keep):
            mesh.uvs = uvs[keep]
    return mesh


def _sig_keys(fn) -> set[str]:
    import inspect

    return set(inspect.signature(fn).parameters)


# --------------------------------------------------------------------------- mesh analysis

def bounds(mesh: MeshSpec) -> tuple[np.ndarray, np.ndarray]:
    mn, mx = mesh.bounds
    if mn is None:
        return np.zeros(3, np.float32), np.zeros(3, np.float32)
    return mn.astype(np.float32), mx.astype(np.float32)


def mesh_normals(mesh: MeshSpec) -> np.ndarray:
    """Per-face normals for the triangulated form, (T,3)."""
    tris = mesh.triangles()
    if len(tris) == 0:
        return np.zeros((0, 3), np.float32)
    v = mesh.verts
    a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
    n = np.cross(b - a, c - a)
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def vertex_normals(mesh: MeshSpec, area_weighted: bool = True) -> np.ndarray:
    """Area-weighted smooth vertex normals (equivalent to Blender's auto-smooth base)."""
    tris = mesh.triangles()
    n = np.zeros_like(mesh.verts, dtype=np.float64)
    if len(tris) == 0:
        return n.astype(np.float32)
    v = mesh.verts
    a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    if not area_weighted:
        fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    np.add.at(n, tris[:, 0], fn)
    np.add.at(n, tris[:, 1], fn)
    np.add.at(n, tris[:, 2], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    out = n / np.maximum(ln, 1e-12)
    # A vertex touched by no face (or by exactly-cancelled faces) accumulates a zero normal, and a
    # zero normal dot N dot L == 0 shades as a black pixel. Fall back to the outward direction from the
    # centroid, which is right for every blobby primitive, then to +Z for a flat/degenerate mesh.
    dead = (ln[:, 0] < 1e-12) | ~np.isfinite(out).all(axis=1)
    if dead.any():
        c = np.asarray(mesh.verts, np.float64).mean(axis=0)
        alt = np.asarray(mesh.verts, np.float64) - c
        al = np.linalg.norm(alt, axis=1, keepdims=True)
        alt = np.where(al > 1e-12, alt / np.maximum(al, 1e-12), np.array([0.0, 0.0, 1.0]))
        out = np.where(dead[:, None], alt, out)
    return np.asarray(out, np.float32)


def recalc_face_normals(mesh: MeshSpec, consistent_winding: bool = True) -> MeshSpec:
    """Flip faces whose winding disagrees with the majority / outward direction."""
    if mesh.faces is None or len(mesh.faces) == 0:
        return mesh
    faces = np.asarray(mesh.faces, dtype=np.int32).copy()
    c = mesh.verts.mean(axis=0)
    changed = 0
    for i, face in enumerate(faces):
        idx = [k for k in face if k >= 0]
        if len(idx) < 3:
            continue
        p = mesh.verts[idx]
        fn = np.cross(p[1] - p[0], p[2] - p[0])
        ctr = p.mean(axis=0) - c
        if float(np.dot(fn, ctr)) < 0:
            faces[i] = np.roll(face[::-1], 1)
            changed += 1
    mesh.faces = faces
    return mesh


def weld_mesh(mesh: MeshSpec, epsilon: float = 1e-5) -> MeshSpec:
    return merge_by_distance(mesh, epsilon)


def merge_by_distance(mesh: MeshSpec, epsilon: float = 1e-5) -> MeshSpec:
    """Remove duplicate vertices (Blender's *Merge by Distance*)."""
    v = np.asarray(mesh.verts, np.float32)
    q = np.round(v / max(epsilon, 1e-9)).astype(np.int64)
    _, first_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    # Survivors keep their order of first appearance so hashes stay stable across runs.
    order = np.sort(first_idx)
    position = {int(orig): rank for rank, orig in enumerate(order)}
    remap = np.fromiter((position[int(first_idx[k])] for k in inv), dtype=np.int64, count=len(inv))
    new_v = v[order]
    new_f = remap[np.asarray(mesh.faces, np.int32).clip(min=0)].astype(np.int32)
    keep = np.ones(len(new_f), bool)
    for k in range(1, new_f.shape[1]):
        keep &= (new_f[:, k] != new_f[:, k - 1])
    keep &= (new_f[:, 0] != new_f[:, new_f.shape[1] - 1])
    mesh.verts = new_v.astype(np.float32)
    mesh.faces = new_f[keep]
    if mesh.uvs is not None and len(mesh.uvs) == len(v):
        mesh.uvs = np.asarray(mesh.uvs, np.float32)[np.sort(first_idx)]
    return mesh


def subdivide(mesh: MeshSpec, level: int = 1, smooth_only: bool = False) -> MeshSpec:
    """Simple/linear subdivision with optional midpoint projection (Catmull-Clark-lite)."""
    for _ in range(max(0, int(level))):
        tris = mesh.triangles()
        if len(tris) == 0:
            break
        edges: dict[tuple[int, int], int] = {}
        v = mesh.verts
        new_f: list[tuple[int, int, int]] = []
        base = len(v)
        counter = [base]

        def mid2(i, j):
            key = (i, j) if i < j else (j, i)
            if key in edges:
                return edges[key]
            edges[key] = counter[0]
            counter[0] += 1
            return edges[key]

        for i, j, k in tris.tolist():
            a, b, c = mid2(i, j), mid2(j, k), mid2(k, i)
            new_f += [(i, a, c), (j, b, a), (k, c, b), (a, b, c)]
        extra = np.array(list(edges.keys()), np.int64)
        pts = (v[extra[:, 0]] + v[extra[:, 1]]) * 0.5 if len(extra) else np.zeros((0, 3), np.float32)
        verts = np.concatenate([v, pts.astype(np.float32)])
        faces = np.array(new_f, np.int32)
        if smooth_only:
            lap = np.zeros_like(verts, np.float64)
            for tri in faces:
                for s in range(3):
                    lap[tri[s]] += (verts[tri[(s + 1) % 3]] + verts[tri[(s + 2) % 3]] - 2 * verts[tri[s]]) / 6.0
            verts = (verts + lap).astype(np.float32)
        mesh = MeshSpec(verts=verts, faces=np.column_stack([faces, np.full(len(faces), -1, np.int32)]),
                        smooth=mesh.smooth, name=mesh.name)
    return mesh


def bevel_edges(mesh: MeshSpec, width: float = 0.05, segments: int = 1) -> MeshSpec:
    """Chamfer-style bevel: insets each face and connects the rims with quads.

    A true rounding bevel is available by rendering through Blender (``bevel`` modifier is
    emitted by the Blender backend instead); this version keeps the *built-in* preview
    renderer working on bevelled hard-surface shapes without a dependency on the engine.
    """
    faces = np.asarray(mesh.faces, np.int32)
    v = np.asarray(mesh.verts, np.float32)
    centre = v.mean(axis=0)
    out_v, out_f = list(v), []
    for face in faces:
        idx = [int(i) for i in face if i >= 0]
        if len(idx) < 3:
            continue
        fc = v[idx].mean(axis=0)
        inward = mathx.safe_normalize(centre - fc, fallback=(0, 0, 1))
        ring = []
        for i in idx:
            n = vertex_normals_at(v, idx, i, inward)
            p = v[i] + n * width
            ring.append(len(out_v))
            out_v.append(p)
        for k in range(len(idx)):
            a, b = ring[k], ring[(k + 1) % len(idx)]
            out_f.append((idx[k], idx[(k + 1) % len(idx)], b, a))
        out_f.append(tuple(reversed(ring)))
    nv = np.array(out_v, np.float32)
    nf = pad_faces(out_f)
    return MeshSpec(verts=nv, faces=nf, smooth=mesh.smooth, name=mesh.name)


def vertex_normals_at(v, idx, i, fallback) -> np.ndarray:
    p = v[i]
    best = None
    for j in idx:
        if j == i:
            continue
        d = v[j] - p
        n = np.linalg.norm(d)
        if n > 1e-9 and (best is None or n < best[0]):
            best = (n, d / n)
    return -best[1] if best else fallback


def solidify(mesh: MeshSpec, thickness: float = 0.05, offset: float = 0.0) -> MeshSpec:
    """Give a surface shell a wall (open meshes such as planes become real geometry)."""
    tris = mesh.triangles()
    v = np.asarray(mesh.verts, np.float32)
    n = vertex_normals(mesh)
    shift = n * thickness
    top = v + shift * (0.5 + offset)
    bot = v - shift * (0.5 - offset)
    faces = []
    for t in tris:
        faces.append((t[0], t[2], t[1]))
        faces.append((t[0] + len(v), t[1] + len(v), t[2] + len(v)))
    seen: set[tuple[int, int]] = set()
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(a, b), max(a, b))
            if key in seen:
                continue
            seen.add(key)
            faces.append((a, b, b + len(v), a + len(v)))
    fa = pad_faces(faces)
    return MeshSpec(verts=np.concatenate([top, bot]).astype(np.float32), faces=fa,
                    smooth=mesh.smooth, name=mesh.name)


def mirror(mesh: MeshSpec, axis: int = 0, weld: bool = True) -> MeshSpec:
    v = np.asarray(mesh.verts, np.float32).copy()
    f = np.asarray(mesh.faces, np.int32)
    v[:, axis] *= -1
    fm = np.column_stack([f[:, ::-1]])
    nv = np.concatenate([np.asarray(mesh.verts, np.float32), v])
    nf = np.concatenate([f, fm + len(mesh.verts)])
    out = MeshSpec(verts=nv, faces=nf.astype(np.int32), smooth=mesh.smooth, name=mesh.name)
    return merge_by_distance(out, 1e-5) if weld else out


def array_transform(mesh: MeshSpec, count: int = 2, offset=(1.0, 0.0, 0.0)) -> MeshSpec:
    out_v, out_f, base = [], [], 0
    off = np.asarray(offset, np.float32)
    for i in range(max(1, int(count))):
        out_v.append(np.asarray(mesh.verts, np.float32) + off * i)
        out_f.append(np.asarray(mesh.faces, np.int32) + base)
        base += len(mesh.verts)
    return MeshSpec(verts=np.concatenate(out_v), faces=np.concatenate(out_f).astype(np.int32),
                    smooth=mesh.smooth, name=mesh.name)


def displace(mesh: MeshSpec, field: np.ndarray | Callable, strength: float = 0.5,
             pivot: np.ndarray | None = None) -> MeshSpec:
    """Push vertices along their normals by a scalar field (terrain, cloth wrinkles, audio)."""
    v = np.asarray(mesh.verts, np.float32)
    n = vertex_normals(mesh)
    if callable(field):
        d = np.asarray(field(v), np.float32)
    else:
        d = np.asarray(field, np.float32).reshape(-1)
        if len(d) == len(v):
            pass
        else:
            raise ValidationError("displace field length must match vertex count")
    mesh.verts = (v + n * (d * strength).reshape(-1, 1)).astype(np.float32)
    return mesh


def smooth_laplacian(mesh: MeshSpec, iterations: int = 3, factor: float = 0.5) -> MeshSpec:
    v = np.asarray(mesh.verts, np.float32).copy()
    tris = mesh.triangles()
    nbr: dict[int, set[int]] = {}
    for a, b, c in tris.tolist():
        for x, y in ((a, b), (b, c), (c, a)):
            nbr.setdefault(x, set()).add(y)
        nbr.setdefault(a, {b, c}).update((b, c))
    for _ in range(max(0, int(iterations))):
        nv = v.copy()
        for i, ns in nbr.items():
            if not ns:
                continue
            avg = v[list(ns)].mean(axis=0)
            nv[i] = v[i] + (avg - v[i]) * factor
        v = nv
    mesh.verts = v.astype(np.float32)
    return mesh


def decimate_cluster(mesh: MeshSpec, ratio: float = 0.5, seed: int = 0) -> MeshSpec:
    """Deterministic vertex-cluster decimation (the LOD/streaming workhorse)."""
    ratio = max(0.01, min(1.0, float(ratio)))
    v = np.asarray(mesh.verts, np.float32)
    tris = mesh.triangles()
    mn, mx = v.min(0), v.max(0)
    span = np.maximum(mx - mn, 1e-6)
    target = max(4, int(len(v) * ratio))
    cells = max(2, int(round(target ** (1.0 / 3.0))))
    key = np.floor((v - mn) / span * (cells - 1)).astype(np.int64)
    packed = (key[:, 0] * cells + key[:, 1]) * cells + key[:, 2]
    uniq, inv = np.unique(packed, return_inverse=True)
    acc = np.zeros((len(uniq), 3), np.float64)
    cnt = np.zeros(len(uniq), np.int64)
    np.add.at(acc, inv, v)
    np.add.at(cnt, inv, 1)
    new_v = (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32)
    new_f = inv[tris].astype(np.int32)
    keep = (new_f[:, 0] != new_f[:, 1]) & (new_f[:, 1] != new_f[:, 2]) & (new_f[:, 2] != new_f[:, 0])
    return MeshSpec(verts=new_v, faces=np.column_stack([new_f[keep], np.full(int(keep.sum()), -1, np.int32)]),
                    smooth=mesh.smooth, name=mesh.name + "_lod")


def triangulate(mesh: MeshSpec) -> MeshSpec:
    tris = mesh.triangles()
    mesh.faces = np.column_stack([tris, np.full(len(tris), -1, np.int32)])
    return mesh


def uv_from_bounds(mesh: MeshSpec) -> np.ndarray:
    v = np.asarray(mesh.verts, np.float32)
    mn, mx = v.min(0), v.max(0)
    span = np.maximum(mx - mn, 1e-6)
    return ((v[:, :2] - mn[:2]) / span[:2]).astype(np.float32)


def uv_box_project(mesh: MeshSpec, scale: float = 1.0) -> np.ndarray:
    """Planar projection chosen per-face by dominant normal -- triplanar-friendly UVs."""
    n = mesh_normals(mesh)
    v = np.asarray(mesh.verts, np.float32)
    tris = mesh.triangles()
    axis = np.argmax(np.abs(n), axis=1)
    uv = np.zeros((len(v), 2), np.float32)
    acc = np.zeros((len(v), 2), np.float64)
    cnt = np.zeros(len(v), np.float64)
    for k, tri in enumerate(tris):
        a = axis[k]
        u, w = (0, 1) if a == 2 else ((1, 2) if a == 0 else (0, 2))
        for ci in tri:
            acc[ci] += v[ci, [u, w]]
            cnt[ci] += 1
    uv = (acc / np.maximum(cnt, 1)[:, None] * scale).astype(np.float32)
    mn = uv.min(0)
    return (uv - mn).astype(np.float32)


def fit_to_box(mesh: MeshSpec, size=(1.0, 1.0, 1.0), center: bool = True,
               uniform: bool = False) -> MeshSpec:
    """Scale a mesh so it occupies ``size`` (metres) along each axis.

    Per-axis by default: "fit this statue into a 2x4x6 alcove" means fill the alcove, and the old
    single-factor version used ``min(want/span)`` for all three axes, so the same call produced
    2x2x0.5 and silently ignored two of the numbers the agent passed. Pass ``uniform=True`` for
    aspect-preserving fit-inside behaviour.
    """
    mn, mx = bounds(mesh)
    span = np.maximum(mx - mn, 1e-6)
    want = np.asarray(size, np.float32).reshape(-1)
    if want.size == 1:
        want = np.repeat(want, 3)
    f = want / span
    factor = np.repeat(float(np.min(f)), 3) if uniform else f
    v = np.asarray(mesh.verts, np.float32)
    v = (v - (mn + mx) / 2) * factor if center else (v - mn) * factor
    mesh.verts = v.astype(np.float32)
    return mesh


def center_mesh(mesh: MeshSpec) -> MeshSpec:
    mn, mx = bounds(mesh)
    mesh.verts = (np.asarray(mesh.verts, np.float32) - (mn + mx) / 2).astype(np.float32)
    return mesh


def mesh_hash(mesh: MeshSpec) -> str:
    """Stable short digest for change detection / cache keys."""
    import hashlib

    h = hashlib.sha1()
    if mesh.verts is not None:
        h.update(np.ascontiguousarray(mesh.verts, np.float32).tobytes())
    if mesh.faces is not None:
        h.update(np.ascontiguousarray(mesh.faces, np.int32).tobytes())
    return h.hexdigest()[:12]


# --------------------------------------------------------------------------- BVH

class RayHit(tuple):
    """``(t, tri_index)`` that compares false on a miss.

    A plain tuple is always truthy, so ``if bvh.ray(o, d):`` -- the natural thing for a caller to
    write -- reported a hit for every ray. Subclassing tuple keeps every existing use
    (``t, i = bvh.ray(...)``, ``hit[0]``) working unchanged.
    """

    __slots__ = ()

    def __new__(cls, t: float, tri: int) -> "RayHit":
        return tuple.__new__(cls, (float(t), int(tri)))

    def __bool__(self) -> bool:
        return self[1] >= 0

    @property
    def t(self) -> float:
        return self[0]

    @property
    def tri(self) -> int:
        return self[1]

    @property
    def hit(self) -> bool:
        return self[1] >= 0


class BVH:
    """Medium-sized SAH-free binary BVH over triangles for the built-in preview raytracer.

    Blender/Cycles owns ray tracing for final frames; this structure only needs to be good
    enough for instant previews, occlusion queries and shadow tests, at ~0 cost in memory.
    """

    __slots__ = ("tri", "left", "right", "bmin", "bmax", "root", "leaf_start", "leaf_count",
                 "_v", "_nodes", "_ordered", "_cursor")

    def __init__(self, verts: np.ndarray, faces: np.ndarray, leaf_size: int = 8):
        tris = np.asarray(faces, np.int32)
        if tris.ndim == 2 and tris.shape[1] == 4:
            t = tris
            keep = t[:, 3] >= 0
            tri = np.vstack([t[keep][:, [0, 1, 2]], t[keep][:, [0, 2, 3]]]) if keep.any() else t[:, :3]
        else:
            tri = tris[:, :3]
        self.tri = np.ascontiguousarray(tri, np.int32)
        v = np.ascontiguousarray(verts, np.float32)
        self._ordered = np.zeros(len(self.tri), np.int32)
        self._cursor = 0
        self._nodes = 0
        if len(self.tri) == 0:
            self.root, self.bmin, self.bmax = -1, np.zeros(3, np.float32), np.zeros(3, np.float32)
            self.left = self.right = np.zeros(0, np.int32)
            self.leaf_start = self.leaf_count = np.zeros(0, np.int32)
            self._v = v
            return
        self._v = v
        tc = v[self.tri].mean(axis=1).astype(np.float32)
        n = len(self.tri)
        self.left = np.zeros(n * 2, np.int32)
        self.right = np.zeros(n * 2, np.int32)
        self.bmin = np.zeros((n * 2, 3), np.float32)
        self.bmax = np.zeros((n * 2, 3), np.float32)
        self.leaf_start = np.zeros(n * 2, np.int32)
        self.leaf_count = np.zeros(n * 2, np.int32)
        self._nodes = 0
        self.root = self._build(np.arange(n, dtype=np.int32), leaf_size)

    def _build(self, idx: np.ndarray, leaf: int) -> int:
        node = self._nodes
        self._nodes += 1
        v = self._v
        t = self.tri[idx]
        lo = v[t].min(axis=(0, 1)).astype(np.float32)
        hi = v[t].max(axis=(0, 1)).astype(np.float32)
        self.bmin[node], self.bmax[node] = lo, hi
        if len(idx) <= leaf:
            self.leaf_start[node] = self._cursor
            self.leaf_count[node] = len(idx)
            self._ordered[self._cursor:self._cursor + len(idx)] = idx
            self._cursor += len(idx)
            self.left[node] = self.right[node] = -1
            return node
        cen = v[self.tri[idx]].mean(axis=1)
        ext = hi - lo
        axis = int(np.argmax(ext)) if ext.max() > 0 else 0
        order = np.argsort(cen[:, axis], kind="stable")
        idx = idx[order]
        mid = len(idx) // 2
        self.left[node] = self._build(idx[:mid], leaf)
        self.right[node] = self._build(idx[mid:], leaf)
        return node

    def ray(self, o: np.ndarray, d: np.ndarray, tmax: float = 1e30, any_hit: bool = False) -> "RayHit":
        """Return a ``RayHit(t, tri)``; ``any_hit`` short-circuits for shadow rays.

        ``RayHit`` is a 2-tuple that is **false when it missed**. Returning a bare tuple made
        ``if bvh.ray(o, d):`` always true -- a miss looked like a hit to every caller except
        :meth:`occluded`, which unpacks the index. Shadow tests are exactly where an agent writes the
        naive form, so the type itself carries the correct truthiness.
        """
        if self.root < 0:
            return RayHit(-1.0, -1)
        o = np.asarray(o, np.float32)
        d = np.asarray(d, np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(np.abs(d) < 1e-9, 1e9, 1.0 / np.where(d == 0, 1.0, d))
        stack = [self.root]
        best_t, best_i = tmax, -1
        while stack:
            node = stack.pop()
            if node < 0:
                continue
            lo, hi = self.bmin[node], self.bmax[node]
            t1 = (lo - o) * inv
            t2 = (hi - o) * inv
            tmin = float(np.maximum(np.minimum(t1, t2).max(), 0.0))
            tmaxn = float(np.maximum(t1, t2).min())
            if tmin > tmaxn or tmin > best_t:
                continue
            if self.leaf_count[node]:
                s, c = int(self.leaf_start[node]), int(self.leaf_count[node])
                for k in range(s, s + c):
                    hit = _ray_tri(o, d, self._v, self.tri[int(self._ordered[k])])
                    if hit is not None and hit < best_t:
                        best_t, best_i = hit, int(self._ordered[k])
                        if any_hit:
                            return RayHit(best_t, best_i)
            else:
                stack.append(int(self.left[node]))
                stack.append(int(self.right[node]))
        return RayHit(best_t, best_i) if best_i >= 0 else RayHit(-1.0, -1)

    def occluded(self, p: np.ndarray, light: np.ndarray, eps: float = 1e-4) -> bool:
        d = light - p
        dist = float(np.linalg.norm(d))
        if dist <= eps:
            return False
        t, i = self.ray(p, d / dist, dist - eps, any_hit=True)
        return i >= 0


def _ray_tri(o, d, v, tri):
    p0, p1, p2 = v[tri[0]], v[tri[1]], v[tri[2]]
    e1, e2 = p1 - p0, p2 - p0
    pv = np.cross(d, e2)
    det = float(np.dot(e1, pv))
    if abs(det) < 1e-12:
        return None
    inv = 1.0 / det
    tv = o - p0
    u = float(np.dot(tv, pv)) * inv
    if u < 0 or u > 1:
        return None
    qv = np.cross(tv, e1)
    vv = float(np.dot(d, qv)) * inv
    if vv < 0 or u + vv > 1:
        return None
    t = float(np.dot(e2, qv)) * inv
    return t if t > 1e-6 else None


def loft(sections, closed: bool = True, smooth: bool = True, name: str = "loft",
         caps: bool = True, uv: bool = False):
    """Sweep closed cross-sections into a shell.

    ``sections`` is a sequence of point rings; every ring must have the same number
    of vertices, and the ring plane is whatever the points describe (so an author
    can loft along x, y or z).  Quad faces only -- which means the result subdivides
    cleanly, the reason vehicles and aircraft bodies are built this way.
    """
    rings = [np.asarray(r, dtype=np.float64).reshape(-1, 3) for r in sections]
    if len(rings) < 2:
        raise ValueError("loft needs at least two sections")
    n = len(rings[0])
    if any(len(r) != n for r in rings):
        raise ValueError("loft sections must share a vertex count")
    verts: list[Vert] = []
    faces: list[Face] = []
    for r in rings:
        verts.extend(tuple(v) for v in r)
    for i in range(len(rings) - 1):
        a, b = i * n, (i + 1) * n
        for j in range(n if closed else n - 1):
            j2 = (j + 1) % n
            faces.append((a + j, a + j2, b + j2, b + j))
    if caps and closed:
        for i, flip in ((0, True), (len(rings) - 1, False)):
            base = i * n
            c = float(np.mean([verts[base + k][0] for k in range(n)])), \
                float(np.mean([verts[base + k][1] for k in range(n)])), \
                float(np.mean([verts[base + k][2] for k in range(n)]))
            ci = len(verts)
            verts.append(c)
            for j in range(n):
                j2 = (j + 1) % n
                faces.append((ci, base + j2, base + j, ci) if flip else (ci, base + j, base + j2, ci))
    out = MeshSpec(verts=np.asarray(verts, dtype=np.float32), faces=pad_faces(faces),
                   smooth=bool(smooth), name=str(name), auto_normals=True)
    if uv:
        uv_box_project(out)
    return out
