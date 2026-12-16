# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""The built-in software renderer (``engine="preview"``).

Why this exists
---------------
Cycles is the production renderer, but it pays ~0.5-2 s of sync/startup per frame even for a
tiny image. When an agent is *deciding* -- is the camera aimed right, is that key light too hot,
did the boolean work -- it needs an answer in tens of milliseconds. This backend supplies that:
a vectorised software rasteriser over the same scene document, with the same PBR parameters, a
real shadow-mapped key light, depth-of-field, motion blur and the standard post chain.

It is explicitly **not** a global-illumination renderer and never claims to be: capabilities
report ``photoreal=False``, and the pipeline only uses it for previews, thumbnails, LOD and as
the fallback when Blender is unavailable.

Structure
---------
``compile_preview``  scene document -> world-space triangle batches (+ LOD clamp)
``raster``           z-buffer rasterisation, perspective-correct attribute interpolation
``shadow_maps``      depth-only pass from each sun, 16/24-bit biased
``shade``            GGX direct lighting + emission + sky/ambient, vectorised over pixels
``PreviewBackend``   the Backend implementation tying it together
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from .. import geometry as G
from .. import mathx
from .. import materials as M
from .. import post as POST
from ..animation import evaluate_scene_values, evaluate_transforms
from ..camera import CameraRig
from ..errors import ValidationError
from ..lights import light_matrix
from ..memory import rss_mb
from .base import Backend, FrameRequest, FrameResult

__all__ = ["PreviewBackend", "RasterScene", "RasterItem", "compile_preview", "raster", "shade"]

NEAR = 1e-3

# Guard rails: a preview must stay interactive, so pixels and triangles are capped and the
# excess is bought back with LOD rather than waiting.
MAX_PREVIEW_PIXELS = 1_500_000


@dataclass
class RasterItem:
    """One drawable: world-space triangles plus a material index."""

    verts: np.ndarray        # (N,3) float32 world space
    tris: np.ndarray         # (M,3) int32
    nrm: np.ndarray          # (M,3) float32 face normals
    mat_id: np.ndarray       # (M,) int32
    name: str = ""
    smooth_normals: np.ndarray | None = None   # (N,3) if available


@dataclass
class RasterScene:
    items: list[RasterItem] = field(default_factory=list)
    materials: list = field(default_factory=list)
    lights: dict = field(default_factory=dict)
    world_color: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    world_strength: float = 1.0
    world_sky: dict | None = None
    triangles: int = 0
    emissive: list = field(default_factory=list)

    def stats(self) -> dict:
        return {"items": len(self.items), "triangles": self.triangles,
                "materials": len(self.materials), "lights": int(self.lights.get("count", 0))}


@dataclass
class Surface:
    """Rasterisation output: everything shading needs."""

    id: np.ndarray        # (H,W) int32 global triangle id, -1 where sky
    mat: np.ndarray       # (H,W) int32 material index
    pos: np.ndarray       # (H,W,3) float32 world position
    nrm: np.ndarray       # (H,W,3) float32 shading normal
    view_z: np.ndarray    # (H,W) float32 distance from camera plane
    covered: np.ndarray   # (H,W) bool
    item_of_tri: np.ndarray | None = None


# --------------------------------------------------------------------------- compile

def _default_material():
    from ..scene import MaterialSpec

    return MaterialSpec(name="__default__", base_color=[0.72, 0.72, 0.74], roughness=0.6)


def compile_preview(scene, frame: float = 1.0, *, tri_budget: int = 90_000,
                    decimate: bool = True) -> RasterScene:
    """Scene document -> flat world-space batches, clamped to ``tri_budget`` triangles.

    Oversized documents are cluster-decimated in proportion to their size (a genuine LOD step)
    so a preview stays cheap whatever the final render will cost.
    """
    from ..scene import MeshSpec, SceneSpec

    if not isinstance(scene, SceneSpec):
        raise ValidationError("compile_preview() expects a SceneSpec")
    transforms = evaluate_transforms(scene, frame)
    values = evaluate_scene_values(scene, frame)
    rs = RasterScene()
    mat_names: list[str] = []
    mat_ids: dict[str, int] = {}

    def mat_index(name: str | None) -> int:
        key = name or "__default__"
        if key not in mat_ids:
            mat_ids[key] = len(rs.materials)
            mat_names.append(key)
            rs.materials.append(scene.materials.get(key) or _default_material())
        return mat_ids[key]

    total = 0
    for ob in scene.objects:
        if ob.kind != "mesh" or ob.hide_render or not ob.visible:
            continue
        if ob.mesh is not None and ob.mesh.verts is not None:
            total += ob.mesh.tri_count
        else:
            total += G.estimate_tris(ob.primitive or "cube", ob.params)
    scale = max(0.05, min(1.0, tri_budget / max(1, total))) if decimate else 1.0

    for ob in scene.objects:
        if ob.kind != "mesh" or ob.hide_render or not ob.visible:
            continue
        mesh: MeshSpec | None = ob.mesh
        m = transforms.get(ob.name, ob.matrix_basis)
        if mesh is None or mesh.verts is None:
            try:
                params = dict(ob.params)
                if scale < 1.0:
                    ds = max(0.35, scale ** 0.5)
                    for key in ("segments", "rings", "major_segments", "minor_segments"):
                        if key in params:
                            params[key] = max(4, int(int(params[key]) * ds))
                    if "subdivisions" in params:
                        params["subdivisions"] = max(1, int(params["subdivisions"] * ds))
                mesh = G.make_primitive(ob.primitive or "cube", params)
            except ValidationError:
                continue
        if mesh.verts is None or len(mesh.verts) == 0:
            continue
        if scale < 1.0 and mesh.tri_count > 1200:
            mesh = G.decimate_cluster(mesh, ratio=max(0.08, scale))
        tris = mesh.triangles()
        if len(tris) == 0:
            continue
        # bake the world transform in, unless animated scale requires per-frame rebuild
        verts = mathx.transform_points(mesh.verts, m).astype(np.float32)
        fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
        fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)
        midx = np.full(len(tris), mat_index(ob.material or (ob.materials[0] if ob.materials else None)),
                       dtype=np.int32)
        smooth = None
        if mesh.smooth:
            sv = mesh.verts
            sn = np.zeros((len(sv), 3), np.float64)
            area = fn * 1.0
            np.add.at(sn, tris[:, 0], area)
            np.add.at(sn, tris[:, 1], area)
            np.add.at(sn, tris[:, 2], area)
            smooth = (sn / np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)).astype(np.float32)
            smooth = mathx.transform_normals(smooth, m)
        rs.items.append(RasterItem(verts=verts, tris=tris.astype(np.int32), nrm=fn.astype(np.float32),
                                   mat_id=midx, name=ob.name, smooth_normals=smooth))
        rs.triangles += len(tris)

    rs.lights = light_matrix([o for o in scene.objects if o.kind == "light" and o.visible], transforms)
    for ob in scene.objects:  # animated light energy
        v = values.get(ob.name, {})
        if ob.kind == "light" and "light.energy" in v:
            ratio = float(v["light.energy"]) / max(float(ob.light.get("energy", 100.0)), 1e-6)
            rs.lights["sun_color"] = rs.lights["sun_color"] * ratio
            rs.lights["point_color"] = rs.lights["point_color"] * ratio
    rs.world_color = np.asarray(scene.world.color, np.float32) * float(scene.world.strength)
    rs.world_strength = float(scene.world.strength)
    rs.world_sky = scene.world.sky
    for i, mat in enumerate(rs.materials):
        if mat.emission_strength > 0:
            rs.emissive.append((i, np.asarray(mat.emission_color, np.float32) * mat.emission_strength))
    return rs


# --------------------------------------------------------------------------- rasterise

def _to_screen(verts, view, proj, w, h):
    """World -> screen. Returns (x, y, view_depth, ndc_z).

    ``view_depth`` is the distance in front of the eye plane (-z_view). For a perspective
    matrix it equals clip.w, so it is also the correct divisor for perspective-correct
    barycentrics; unlike clip.w it stays meaningful for an *orthographic* matrix, which the
    shadow-map pass needs (clip.w is identically 1 there, which made every shadow depth equal).
    """
    vh = np.concatenate([verts, np.ones((len(verts), 1), np.float32)], axis=1)
    vv = vh @ view.T
    clip = vv @ proj.T
    wc = clip[:, 3]
    safe = np.where(np.abs(wc) < 1e-9, 1e-9, wc)
    ndc = clip[:, :3] / safe[:, None]
    sx = (ndc[:, 0] * 0.5 + 0.5) * w
    sy = (0.5 - ndc[:, 1] * 0.5) * h
    depth = (-vv[:, 2]).astype(np.float32)
    return sx.astype(np.float32), sy.astype(np.float32), depth, ndc[:, 2].astype(np.float32)


def raster(rs: RasterScene, view: np.ndarray, proj: np.ndarray, w: int, h: int, *,
           attributes: bool = True, backface_cull: bool = False,
           item_filter: np.ndarray | None = None) -> Surface:
    """Z-buffer rasteriser. Interpolation is perspective-correct for position/normal.

    ``attributes=False`` gives a depth-only pass (shadow maps), which skips the two
    (H,W,3) writes per triangle and is ~2x faster.
    """
    W, H = int(w), int(h)
    surf = Surface(
        id=np.full((H, W), -1, np.int32),
        mat=np.zeros((H, W), np.int32),
        pos=np.zeros((H, W, 3), np.float32),
        nrm=np.zeros((H, W, 3), np.float32),
        view_z=np.full((H, W), np.float32(np.inf), np.float32),
        covered=np.zeros((H, W), bool),
    )
    if not rs.items:
        return surf
    tri_base = 0
    owner_of_tri: list[int] = []
    for ii, item in enumerate(rs.items):
        if item_filter is not None and ii not in item_filter:
            tri_base += len(item.tris)
            continue
        sx, sy, wc, _cz = _to_screen(item.verts, view, proj, W, H)
        t = item.tris
        a0, a1, a2 = t[:, 0], t[:, 1], t[:, 2]
        x0, y0, z0 = sx[a0], sy[a0], wc[a0]
        x1, y1, z1 = sx[a1], sy[a1], wc[a1]
        x2, y2, z2 = sx[a2], sy[a2], wc[a2]
        # face cull in screen space (signed area); negative-area faces are flipped below
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        valid = (np.abs(area) > 1e-7)
        if backface_cull:
            valid &= area > 0
        # all vertices must be in front of the near plane (no clipping in the preview path)
        valid &= (z0 > NEAR) & (z1 > NEAR) & (z2 > NEAR)
        # trivially off-screen reject
        minx = np.minimum(np.minimum(x0, x1), x2)
        maxx = np.maximum(np.maximum(x0, x1), x2)
        miny = np.minimum(np.minimum(y0, y1), y2)
        maxy = np.maximum(np.maximum(y0, y1), y2)
        valid &= (maxx >= 0) & (minx < W) & (maxy >= 0) & (miny < H)
        idx = np.nonzero(valid)[0]
        inv_area = np.where(area[idx] == 0, 0.0, 1.0 / area[idx]).astype(np.float32)
        for k_pos, tri_k in enumerate(idx.tolist()):
            ia = inv_area[k_pos] * (1.0 if area[tri_k] > 0 else -1.0)
            sgn = 1.0 if area[tri_k] > 0 else -1.0
            X0, Y0, Z0 = x0[tri_k], y0[tri_k], z0[tri_k]
            X1, Y1, Z1 = x1[tri_k], y1[tri_k], z1[tri_k]
            X2, Y2, Z2 = x2[tri_k], y2[tri_k], z2[tri_k]
            x0f, x1f = (min(min(X0, X1), X2), max(max(X0, X1), X2))
            y0f, y1f = (min(min(Y0, Y1), Y2), max(max(Y0, Y1), Y2))
            if x0f < 0:
                x0f = 0.0
            if y0f < 0:
                y0f = 0.0
            if x1f > W - 1:
                x1f = W - 1.0
            if y1f > H - 1:
                y1f = H - 1.0
            ix0, ix1 = int(math.floor(x0f)), int(math.ceil(x1f))
            iy0, iy1 = int(math.floor(y0f)), int(math.ceil(y1f))
            if ix1 < ix0 or iy1 < iy0:
                continue
            if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 1_400_000:  # pathological giant triangle
                continue
            gxs = np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5
            gys = np.arange(iy0, iy1 + 1, dtype=np.float32) + 0.5
            gx, gy = np.meshgrid(gxs, gys)
            b0 = (((X1 - X0) * (gy - Y0) - (Y1 - Y0) * (gx - X0)) * ia) * sgn
            b1 = (((X2 - X1) * (gy - Y1) - (Y2 - Y1) * (gx - X1)) * ia) * sgn
            b2 = 1.0 - b0 - b1
            inside = (b0 >= 0) & (b1 >= 0) & (b2 >= 0)
            if not inside.any():
                continue
            iz = b0 * Z0 + b1 * Z1 + b2 * Z2
            sub = surf.view_z[iy0:iy1 + 1, ix0:ix1 + 1]
            win = inside & (iz < sub) & (iz > NEAR)
            if not win.any():
                continue
            tri_id = np.int32(tri_base + tri_k)
            surf.id[iy0:iy1 + 1, ix0:ix1 + 1] = np.where(win, tri_id, surf.id[iy0:iy1 + 1, ix0:ix1 + 1])
            surf.view_z[iy0:iy1 + 1, ix0:ix1 + 1] = np.where(win, iz, sub)
            surf.covered[iy0:iy1 + 1, ix0:ix1 + 1] |= win
            if attributes:
                # perspective-correct barycentrics
                iw0 = b0 / Z0
                iw1 = b1 / Z1
                iw2 = b2 / Z2
                isum = iw0 + iw1 + iw2
                isum = np.where(np.abs(isum) < 1e-12, 1.0, isum)
                cw0 = (iw0 / isum).astype(np.float32)
                cw1 = (iw1 / isum).astype(np.float32)
                cw2 = (iw2 / isum).astype(np.float32)
                va, vb, vc = item.tris[tri_k]
                p = (item.verts[va] * cw0[..., None] + item.verts[vb] * cw1[..., None]
                     + item.verts[vc] * cw2[..., None])
                if item.smooth_normals is not None:
                    nn = (item.smooth_normals[va] * cw0[..., None] + item.smooth_normals[vb] * cw1[..., None]
                          + item.smooth_normals[vc] * cw2[..., None])
                else:
                    nn = np.broadcast_to(item.nrm[tri_k], cw0.shape + (3,))
                surf.pos[iy0:iy1 + 1, ix0:ix1 + 1] = np.where(win[..., None], p, surf.pos[iy0:iy1 + 1, ix0:ix1 + 1])
                surf.nrm[iy0:iy1 + 1, ix0:ix1 + 1] = np.where(win[..., None], nn, surf.nrm[iy0:iy1 + 1, ix0:ix1 + 1])
                surf.mat[iy0:iy1 + 1, ix0:ix1 + 1] = np.where(win, item.mat_id[tri_k],
                                                             surf.mat[iy0:iy1 + 1, ix0:ix1 + 1])
        tri_base += len(item.tris)
    return surf


def _tri_lookup(rs: RasterScene):
    """Flat arrays of per-triangle normal/material plus the (item, tri) owner map."""
    normals, mats, verts = [], [], []
    offsets = []
    pos = 0
    for item in rs.items:
        normals.append(item.nrm)
        mats.append(item.mat_id)
        offsets.append(pos)
        pos += len(item.tris)
    return np.concatenate(normals) if normals else np.zeros((0, 3), np.float32), \
        np.concatenate(mats) if mats else np.zeros(0, np.int32), offsets


# --------------------------------------------------------------------------- shading

def sky_color(rig: CameraRig, rs: RasterScene, w: int, h: int) -> np.ndarray:
    """Analytic background: world colour tinted by view elevation (cheap IBL stand-in)."""
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    tf = math.tan(rig.fov_x / 2.0)
    aspect = w / max(h, 1)
    local = np.stack([(uu - 0.5) * 2 * tf, (0.5 - vv) * 2 * tf / aspect,
                      -np.ones_like(uu)], axis=-1).astype(np.float32)
    m = rig.matrix.astype(np.float32)
    d = local @ m[:3, :3].T
    d /= np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-9)
    up = np.clip(d[..., 2], -1, 1)
    base = rs.world_color[None, None, :]
    horizon = base * 0.55 + np.array([0.03, 0.05, 0.09], np.float32)
    zenith = base * 1.25 + np.array([0.05, 0.08, 0.16], np.float32)
    t = (up * 0.5 + 0.5)[..., None]
    return (horizon * (1 - t) + zenith * t).astype(np.float32)


def _ortho(left, right, bottom, top, near, far) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


def shadow_maps(rs: RasterScene, sun_dirs: np.ndarray, res: int = 512, extent: float = 24.0,
                center=(0.0, 0.0, 0.0), focus: np.ndarray | None = None):
    """Depth-only ortho pass per sun.

    Returns ``[(depth_map, light_view, light_proj, extent), ...]`` where ``depth_map[y, x]`` is
    the distance from the light plane to the first surface seen. ``focus`` (the camera position)
    recentres the volume on what is actually being looked at, which is what keeps a 512 map sharp
    enough to matter at preview resolutions.
    """
    center = np.asarray(focus if focus is not None else center, np.float32)
    maps = []
    for d in sun_dirs:
        d = np.asarray(d, np.float32)
        # sit well outside the volume so nothing in view is behind the light
        light_pos = center - d * (extent * 1.25)
        up = (0, 0, 1.0) if abs(float(d[2])) < 0.98 else (1, 0, 0)
        m_world = mathx.mat4_look_at(light_pos, center, up)
        view = np.linalg.inv(m_world.astype(np.float64)).astype(np.float32)
        proj = _ortho(-extent, extent, -extent, extent, 0.0, extent * 3.0)
        surf = raster(rs, view, proj, res, res, attributes=False)
        maps.append((surf.view_z, view, proj, extent))
    return maps


def shade(rs: RasterScene, surf: Surface, rig: CameraRig, w: int, h: int, *,
          use_shadows: bool = True, shadow_res: int = 512, ao_strength: float = 0.35,
          exposure: float = 0.0, background: np.ndarray | None = None) -> np.ndarray:
    """Direct lighting over all covered pixels -> linear float32 (H,W,3)."""
    W, H = int(w), int(h)
    img = np.zeros((H, W, 3), np.float32) if background is None else background.copy()
    if not surf.covered.any():
        return img
    ys, xs = np.nonzero(surf.covered)
    P = surf.pos[ys, xs]
    N = surf.nrm[ys, xs]
    nl = np.linalg.norm(N, axis=1)
    ok = nl > 1e-6
    N = np.where(ok[:, None], N / np.maximum(nl, 1e-9)[:, None], np.array([0, 0, 1], np.float32))
    V = rig.position[None, :] - P
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    # Two-sided shading: flip the normal toward the viewer. Backdrops, foliage and any single-sided
    # plane are authored without a consistent winding, and a rasteriser that trusts the winding renders
    # the inside of a studio sweep black. Cycles does the same thing for backfaces.
    facing = np.einsum("ij,ij->i", N, V)
    N = np.where(facing[:, None] < 0.0, -N, N)
    mat_ids = surf.mat[ys, xs]

    acc = np.zeros((len(P), 3), np.float32)
    L = rs.lights
    sun_dirs = L.get("sun_dirs", np.zeros((0, 3), np.float32))
    sun_cols = L.get("sun_color", np.zeros((0, 3), np.float32))

    maps = (shadow_maps(rs, sun_dirs, res=shadow_res, focus=rig.position)
           if (use_shadows and len(sun_dirs)) else [])
    for si, d in enumerate(sun_dirs):
        col = sun_cols[si]
        Ld = -np.asarray(d, np.float32)
        ndl = np.clip(N @ Ld, 0, 1)
        shadow = np.ones(len(P), np.float32)
        if si < len(maps):
            depth_map, light_view, light_proj, ext = maps[si]
            vh = np.concatenate([P, np.ones((len(P), 1), np.float32)], axis=1)
            vv = vh @ light_view.T
            clip = vv @ light_proj.T
            safe = np.where(np.abs(clip[:, 3]) < 1e-9, 1e-9, clip[:, 3])
            ndc = clip[:, :3] / safe[:, None]
            inside_vol = (np.abs(ndc[:, 0]) <= 1) & (np.abs(ndc[:, 1]) <= 1) & (-vv[:, 2] > 0)
            u = np.clip(((ndc[:, 0] * 0.5 + 0.5) * shadow_res).astype(np.int32), 0, shadow_res - 1)
            v = np.clip(((0.5 - ndc[:, 1] * 0.5) * shadow_res).astype(np.int32), 0, shadow_res - 1)
            lz = -vv[:, 2]
            stored = depth_map[v, u]
            # slope-scaled bias: enough to kill acne on grazing surfaces, small on flat ones
            bias = ext * (0.0008 + 0.0025 * (1.0 - ndl))
            lit = stored >= (lz - bias)
            shadow = np.where(inside_vol, np.where(lit, 1.0, 0.18), 1.0).astype(np.float32)
        acc += _brdf(P, N, V, np.tile(Ld, (len(P), 1), ),
                     np.asarray(col, np.float32)[None, :] * shadow[:, None], mat_ids, rs)

    pp = L.get("point_pos", np.zeros((0, 3), np.float32))
    pc = L.get("point_color", np.zeros((0, 3), np.float32))
    sd = L.get("spot_dir", np.zeros((0, 3), np.float32))
    sa = L.get("spot_angle", np.zeros(0, np.float32))
    for li in range(len(pp)):
        Lv = pp[li][None, :] - P
        dist2 = np.maximum(np.einsum("ij,ij->i", Lv, Lv), 1e-4)
        Lv /= np.maximum(np.linalg.norm(Lv, axis=1, keepdims=True), 1e-9)
        ndl = np.clip(np.einsum("ij,ij->i", N, Lv), 0, 1)
        atten = 1.0 / dist2                      # point_col is candela (W/sr), so E = I/d^2
        rad = np.asarray(pc[li], np.float32)[None, :] * atten[:, None]
        if li < len(sd):                        # spot: cone falloff around the aim direction
            cos_t = np.einsum("ij,j->i", -Lv, np.asarray(sd[li], np.float32))
            outer = float(sa[li]) if li < len(sa) else 0.7854
            inner = outer * 0.8
            cone = np.clip((cos_t - math.cos(outer)) / max(1e-4, math.cos(inner) - math.cos(outer)), 0, 1)
            rad = rad * cone[:, None]
        acc += _brdf(P, N, V, Lv, rad, mat_ids, rs)

    # ambient from the environment, with a cheap hemisphere term
    amb = rs.world_color * (0.35 + 0.65 * np.clip(N[:, 2], 0, 1))[:, None] * rs.world_strength
    ao = 1.0 - ao_strength * (1.0 - np.clip(0.5 + 0.5 * N[:, 2], 0, 1))
    for i, mat in enumerate(rs.materials):
        sel = mat_ids == i
        if not sel.any():
            continue
        base = np.asarray(mat.base_color, np.float32)
        acc[sel] += amb[sel] * base[None, :] * ao[sel][:, None] * (1.0 - mat.metallic)
        if mat.emission_strength > 0:
            acc[sel] += np.asarray(mat.emission_color, np.float32) * mat.emission_strength
    img[ys, xs] = acc
    return np.clip(img, 0.0, 1e6).astype(np.float32)


def _brdf(P, N, V, L, radiance, mat_ids, rs: RasterScene) -> np.ndarray:
    """GGX direct term per shading point, evaluated material-by-material."""
    out = np.zeros((len(P), 3), np.float32)
    for i, mat in enumerate(rs.materials):
        sel = mat_ids == i
        if not sel.any():
            continue
        base = np.asarray(mat.base_color, np.float32)[None, :]
        rough = np.full((int(sel.sum()),), max(mat.roughness, 0.03), np.float32)
        metal = np.full((int(sel.sum()),), mat.metallic, np.float32)
        tex = M.resolve_textures(mat, P[sel], N[sel], None, mode="colour")
        if "base_color" in tex:
            base = base * tex["base_color"]
        if "roughness" in tex:
            rough = np.clip(rough * (0.3 + tex["roughness"].mean(axis=1) * 1.4), 0.02, 1.0)
        n = N[sel]
        v = V[sel]
        l = L[sel] if L.ndim == 2 and len(L) == len(P) else np.broadcast_to(L, (int(sel.sum()), 3))
        rad = radiance[sel] if getattr(radiance, "ndim", 1) == 2 and len(radiance) == len(P) else np.broadcast_to(radiance, (int(sel.sum()), 3))
        ndl = np.clip(np.einsum("ij,ij->i", n, l), 0, 1)
        ndv = np.clip(np.einsum("ij,ij->i", n, v), 1e-4, 1)
        H = l + v
        H /= np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-9)
        ndh = np.clip(np.einsum("ij,ij->i", n, H), 0, 1)
        vdh = np.clip(np.einsum("ij,ij->i", v, H), 0, 1)
        a = rough * rough
        a2 = a * a
        den = ndh * ndh * (a2 - 1.0) + 1.0
        D = a2 / np.maximum(math.pi * den * den, 1e-7)
        k = (a + 1.0) ** 2 / 8.0
        G = (ndv / (ndv * (1 - k) + k)) * (ndl / (ndl * (1 - k) + k))
        f0 = np.where(metal[:, None] > 0.5, base, np.full((len(ndl), 3), 0.04, np.float32))
        F = f0 + (1.0 - f0) * np.power(1.0 - vdh, 5)[:, None]
        spec = D[:, None] * G[:, None] * F / np.maximum(4.0 * ndv[:, None] * ndl[:, None], 1e-5)
        diff = base * (1.0 - F) * (1.0 - metal[:, None]) / math.pi
        out[sel] += (diff + spec) * rad * ndl[:, None]
    return out.astype(np.float32)


def depth_of_field(img: np.ndarray, surf: Surface, rig: CameraRig, strength: float = 1.0) -> np.ndarray:
    """Depth-driven variable-radius blur (a real CoC approximation for previews)."""
    if not rig.dof or rig.focus_distance <= 0:
        return img
    H, W = img.shape[:2]
    f = float(rig.focus_distance)
    coc = np.clip(np.abs(surf.view_z - f) / max(f, 1e-3), 0, 4.0) * (W / 900.0) * strength
    max_r = int(np.clip(coc.max(), 0, max(2, W // 60)))
    if max_r < 1:
        return img
    r = max(1, min(max_r, 12))
    blur = POST._box_blur(np.pad(img, ((0, 0), (0, 0), (0, 0))) if False else img, r)
    blur2 = POST._box_blur(blur, max(1, r // 2))
    t = np.clip(coc / max(r, 1) * 2.0, 0, 1)[..., None]
    return (img * (1 - t) + blur2 * t).astype(np.float32)


# --------------------------------------------------------------------------- backend

class PreviewBackend(Backend):
    """Fast, deterministic, dependency-light rendering for interactive agent loops."""

    name = "preview"
    photoreal = False
    needs_engine = False
    supports_passes = ("rgb", "depth", "normal", "mask")
    supports_animation = True

    def __init__(self, opts: dict | None = None):
        super().__init__(opts)
        opts = self.opts
        self.shadow_res = int(opts.get("shadow_res", 512))
        self.use_shadows = bool(opts.get("shadows", True))
        self.tri_budget = int(opts.get("tri_budget", 90_000))
        self.motion_samples = int(opts.get("motion_samples", 1))

    def available(self) -> tuple[bool, str]:
        return True, ""

    def build(self, scene, frame: float = 1.0) -> RasterScene:
        return compile_preview(scene, frame, tri_budget=self.tri_budget)

    def render_still(self, req: FrameRequest) -> FrameResult:
        t0 = time.perf_counter()
        scene = req.scene
        w, h = int(req.width), int(req.height)
        if w * h > MAX_PREVIEW_PIXELS:
            f = math.sqrt(MAX_PREVIEW_PIXELS / (w * h))
            w, h = max(8, int(w * f)), max(8, int(h * f))
        cam_obj = None
        if req.camera:
            try:
                cam_obj = scene.object(req.camera)
            except ValidationError:
                cam_obj = None
        if cam_obj is None:
            cam_obj = scene.active_camera()
        if cam_obj is None:
            raise ValidationError("preview render needs at least one camera in the scene")
        samples = max(1, self.motion_samples)
        accum = np.zeros((h, w, 3), np.float32)
        rs = None
        for si in range(samples):
            offset = 0.0 if samples == 1 else (si - (samples - 1) / 2.0) / max(samples, 1)
            frame = float(req.frame) + offset * float(scene.render.shutter or 0.5) * 0.5
            rs = compile_preview(scene, frame, tri_budget=self.tri_budget)
            rig = CameraRig.from_object(cam_obj, (w, h))
            vals = evaluate_scene_values(scene, frame)
            lens = vals.get(cam_obj.name, {}).get("lens")
            if lens:
                rig.lens = float(lens)
            cam = cam_obj.camera or {}
            if not rig.focus_distance:
                rig.focus_distance = float(cam.get("focus_distance") or _auto_focus(scene, rig))
            surf = raster(rs, rig.view_matrix, rig.clip_matrix, w, h, backface_cull=False)
            bg = sky_color(rig, rs, w, h)
            lin = shade(rs, surf, rig, w, h, use_shadows=self.use_shadows, shadow_res=self.shadow_res,
                        background=bg)
            if rig.dof:
                lin = depth_of_field(lin, surf, rig)
            accum += lin
        lin = accum / samples
        spec = dict(scene.pipeline.post or {})
        disp = POST.linear_to_display(lin, view=scene.render.color_management,
                                       exposure=float(scene.render.exposure))
        if spec or scene.render.bloom:
            disp = POST.process(disp, {**spec, "bloom": spec.get("bloom", scene.render.bloom.get("intensity", 0.0))})
        else:
            disp = POST.process(disp, {"sharpen": 0.25})
        seconds = time.perf_counter() - t0
        out = None
        if req.out_path:
            out = self._save(disp, req.out_path)
        res = FrameResult(frame=int(req.frame), path=out, width=w, height=h, seconds=seconds,
                          backend=self.name, engine="preview", samples=req.samples,
                          image=lin.astype(np.float32) if req.keep_image else None,
                          peak_rss_mb=round(rss_mb(), 1))
        res.passes = {"depth": surf.view_z, "mask": surf.covered} if req.passes else {}
        return res

    @staticmethod
    def _save(disp8: np.ndarray, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        arr = (np.clip(disp8, 0, 1) * 255.0 + 0.5).astype(np.uint8)
        try:
            from PIL import Image

            Image.fromarray(arr, "RGB").save(path)
        except Exception:
            _write_png_manual(path, arr)
        return path

    def cleanup(self) -> None:
        return None


def _auto_focus(scene, rig: CameraRig) -> float:
    """Focus on the nearest sizeable object when the agent did not specify one."""
    best = 8.0
    d0 = rig.position
    for ob in scene.objects:
        if ob.kind != "mesh":
            continue
        p = np.asarray(ob.location, np.float32)
        d = float(np.linalg.norm(p - d0))
        if d > 0.2:
            best = min(best, d)
            return best
    return best


def _write_png_manual(path: str, arr: np.ndarray) -> None:
    """Minimal zlib PNG writer used only if Pillow is unavailable."""
    import struct
    import zlib

    h, w, c = arr.shape
    channels = {1: 0, 3: 2, 4: 6}[c]
    raw = b"".join(b"\x00" + arr[i].tobytes() for i in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, channels, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(png)
