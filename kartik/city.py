"""KARTIK AI STUDIO -- the night city for BILLIONAIRE'S LAST LAP.

Design goals, in order: (1) a race route with real geometry -- straights, banked
arc, tunnel, suspension bridge -- so car and camera motion is driven by arc
length, not by hand-placed keys; (2) a dense metropolis that costs almost
nothing to render.

Why it is cheap
---------------
Hundreds of buildings become *three* meshes: `geometry.scatter()` bakes
per-instance scale and rotation into one vertex buffer, and the lit-window grid
comes from a brick texture in **object coordinates** on the merged mesh, which
keeps floor heights uniform across the whole city.  Real light objects are used
only where the action is; everywhere else an emissive surface gives the highlight
and the wet-asphalt reflection that reads as a streetlight.  That is the standard
trick for night work on a CPU renderer and it is written into the technical
report rather than hidden.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .geometry import MeshSpec, cube, cylinder, line_box, pad_faces
from .mathx import quat_from_euler
from .scene import ObjectSpec, SceneSpec
from .vehicles import _mat

VERT = Tuple[float, float, float]


# --------------------------------------------------------------------------- route
@dataclass
class RouteStation:
    s: float
    x: float
    y: float
    z: float
    heading: float          # radians, +X is 0
    curvature: float        # 1/radius, signed (+ = left turn)
    bank: float             # radians of cross fall
    lanes: int
    width: float


class Route:
    """A race route sampled every ``ds`` metres, addressed by arc length."""

    def __init__(self, segments: Sequence[tuple], ds: float = 4.0, grade: float = 0.0):
        self.ds = ds
        rows: list[RouteStation] = []
        s = 0.0
        x, y, z = 0.0, 0.0, 0.0
        psi = 0.0
        bank = 0.0
        for seg in segments:
            kind = seg[0]
            if kind == "line":
                length, lanes, width, z_slope = seg[1], seg[2] if len(seg) > 2 else 4, \
                    seg[3] if len(seg) > 3 else 15.0, seg[4] if len(seg) > 4 else 0.0
                n = max(2, int(round(length / self.ds)))
                for i in range(n):
                    u = i / n
                    rows.append(RouteStation(s + u * length, x + math.cos(psi) * u * length,
                                             y + math.sin(psi) * u * length,
                                             z + z_slope * u * length, psi, 0.0, bank, lanes, width))
                s += length
                x += math.cos(psi) * length
                y += math.sin(psi) * length
                z += z_slope * length
            elif kind == "arc":
                radius, angle_deg, lanes, width, bank_in = seg[1], seg[2], \
                    seg[3] if len(seg) > 3 else 4, seg[4] if len(seg) > 4 else 15.0, \
                    seg[5] if len(seg) > 5 else 0.0
                arc = abs(math.radians(angle_deg)) * radius
                n = max(3, int(round(arc / self.ds)))
                dpsi = math.radians(angle_deg)
                for i in range(n):
                    u = i / n
                    th = dpsi * u
                    # integrate the arc from its tangent frame
                    # Local arc: P = (R|sin th|, R sign(th) (1 - cos th)) relative to the
                    # entry tangent.  The advance along the tangent is always positive --
                    # negating it (as an earlier revision did) folds the corner backwards.
                    if abs(dpsi) < 1e-6:
                        sx, sy = radius * u, 0.0
                    else:
                        sgn = 1.0 if dpsi > 0 else -1.0
                        sx = radius * math.sin(abs(th))
                        sy = radius * (1.0 - math.cos(abs(th))) * sgn
                    c, si = math.cos(psi), math.sin(psi)
                    rows.append(RouteStation(s + u * arc, x + c * sx - si * sy, y + si * sx + c * sy,
                                             z, psi + th, (1.0 / radius) * (1.0 if dpsi > 0 else -1.0),
                                             bank_in * math.sin(math.pi * u), lanes, width))
                thf = dpsi
                sgn = 1.0 if dpsi > 0 else -1.0
                xf = radius * math.sin(abs(thf))
                yf = radius * (1.0 - math.cos(abs(thf))) * sgn
                c, si = math.cos(psi), math.sin(psi)
                x, y = x + c * xf - si * yf, y + si * xf + c * yf
                psi += thf
                s += arc
                bank = bank_in
            else:
                raise ValueError(f"unknown route segment {kind!r}")
        rows.append(RouteStation(s, x, y, z, psi, 0.0, bank, 4, 15.0))
        self.stations = rows
        self.length = s
        self._s = np.array([r.s for r in rows], float)
        self._pos = np.array([[r.x, r.y, r.z] for r in rows], float)
        self._hd = np.array([r.heading for r in rows], float)
        self._cv = np.array([r.curvature for r in rows], float)
        self._bn = np.array([r.bank for r in rows], float)
        self._wd = np.array([r.width for r in rows], float)

    def station_at(self, s: float) -> RouteStation:
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.searchsorted(self._s, s, side="right")) - 1
        i = max(0, min(len(self.stations) - 2, i))
        a, b = self.stations[i], self.stations[i + 1]
        u = (s - a.s) / max(1e-9, b.s - a.s)
        return RouteStation(s, a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, a.z + (b.z - a.z) * u,
                            a.heading + (b.heading - a.heading) * u, a.curvature + (b.curvature - a.curvature) * u,
                            a.bank + (b.bank - a.bank) * u, b.lanes, a.width + (b.width - a.width) * u)

    def position(self, s: float, lateral: float = 0.0, up: float = 0.0) -> tuple[float, float, float]:
        """World position at arc length ``s``, ``lateral`` metres left of centre."""
        st = self.station_at(s)
        c, sn = math.cos(st.heading), math.sin(st.heading)
        return (st.x - sn * lateral, st.y + c * lateral, st.z + up)

    def heading_at(self, s: float) -> float:
        return self.station_at(s).heading

    def look_euler(self, s: float, lat: float = 0.0, up: float = 0.0,
                   target_s: float | None = None, target_lat: float = 0.0,
                   target_up: float = 0.0) -> tuple[float, float, float]:
        from .camera import aim_euler
        eye = self.position(s, lat, up)
        tgt = self.position(target_s if target_s is not None else s + 20.0, target_lat, target_up)
        return aim_euler(eye, tgt)

    def lane_offset(self, lane: int, lanes: int = 4, width: float = 15.0) -> float:
        """Lateral centre of lane ``lane`` (0 = leftmost), sign convention: + is left."""
        w = width / max(1, lanes)
        return width * 0.5 - w * (lane + 0.5)

    def speed_limit(self, s: float) -> float:
        """Corner speed in m/s from a friction budget -- used by the dynamics pass."""
        k = abs(self.station_at(s).curvature)
        if k <= 1e-6:
            return 96.0                       # ~345 km/h on the long straights
        mu = 0.62                             # wet asphalt, semi-slick at temperature
        return min(96.0, math.sqrt(mu * 9.81 / k))


# --------------------------------------------------------------------------- meshes
def _add_box(verts: list, faces: list, center, size, rot_z: float = 0.0,
             rot_x: float = 0.0, shear: float = 0.0) -> None:
    """Append an oriented box; ``shear`` leans the top edge (tapered towers)."""
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    local = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
             (-hx * (1 - shear), -hy * (1 - shear), hz), (hx * (1 - shear), -hy * (1 - shear), hz),
             (hx * (1 - shear), hy * (1 - shear), hz), (-hx * (1 - shear), hy * (1 - shear), hz)]
    if rot_x:
        cc, ss = math.cos(rot_x), math.sin(rot_x)
        local = [(x, y * cc - z * ss, y * ss + z * cc) for (x, y, z) in local]
    if rot_z:
        cc, ss = math.cos(rot_z), math.sin(rot_z)
        local = [(x * cc - y * ss, x * ss + y * cc, z) for (x, y, z) in local]
    off = len(verts)
    verts.extend([(cx + x, cy + y, cz + z) for (x, y, z) in local])
    for (a, b, c, d) in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
        faces.append((off + a, off + b, off + c, off + d))


def road_mesh(route: Route, ds: float | None = None, crown: float = 0.055) -> MeshSpec:
    """Road ribbon following the route: crown, cross-fall, shoulders."""
    ds = ds or route.ds
    verts: list[VERT] = []
    faces: list[tuple[int, ...]] = []
    cols = 9
    us = np.linspace(-1.0, 1.0, cols)
    s = 0.0
    prev = None
    while s <= route.length + 1e-6:
        st = route.station_at(min(s, route.length))
        hw = st.width * 0.5
        c, sn = math.cos(st.heading), math.sin(st.heading)
        for u in us:
            lat = u * hw * 1.18
            zc = st.z + crown * (1.0 - u * u) * (1.0 if abs(u) < 0.92 else 0.0)
            zc += -st.bank * abs(lat) * 0.9
            if abs(u) > 0.92:                             # shoulder drops to kerb level
                zc -= 0.10
            verts.append((st.x - sn * lat, st.y + c * lat, zc))
        s += ds
    nrow = int((min(s, route.length) ) / ds)
    for i in range(len(verts) // cols - 1):
        for j in range(cols - 1):
            a = i * cols + j
            faces.append((a, a + 1, a + 1 + cols, a + cols))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=True, name="road", auto_normals=True)


def markings_mesh(route: Route, ds: float = 10.0) -> MeshSpec:
    """Lane lines, edge lines and a solid double yellow -- painted 3 mm proud."""
    verts: list[VERT] = []
    faces: list[tuple[int, ...]] = []
    s = 0.0
    while s <= route.length:
        st = route.station_at(s)
        hw = st.width * 0.5
        w = st.width / st.lanes
        for k in range(1, st.lanes):
            lat = hw - k * w
            dashed = (k != st.lanes // 2) or (int(s // 12) % 2 == 0)
            if not dashed:
                continue
            half = 0.09 if k != st.lanes // 2 else 0.14
            _quad_strip(verts, faces, route, s, s + min(ds, route.length - s), lat - half, lat + half, 0.004)
        for side in (-1, 1):
            _quad_strip(verts, faces, route, s, s + min(ds, route.length - s),
                        side * (hw - 0.35) - 0.11, side * (hw - 0.35) + 0.11, 0.004)
        s += ds
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=False, name="markings")


def _quad_strip(verts, faces, route: Route, s0: float, s1: float, lat0: float, lat1: float, up: float) -> None:
    a = route.position(s0, lat0, up)
    b = route.position(s0, lat1, up)
    c = route.position(s1, lat1, up)
    d = route.position(s1, lat0, up)
    off = len(verts)
    verts.extend([a, b, c, d])
    faces.append((off, off + 1, off + 2, off + 3))


def barrier_mesh(route: Route, s0: float, s1: float, sides: Sequence[int] = (-1, 1)) -> MeshSpec:
    """Jersey barrier + steel guardrail: the thing the hero car hits."""
    verts: list[VERT] = []
    faces: list[tuple[int, ...]] = []
    ds = 6.0
    s = s0
    while s < s1:
        st = route.station_at(s)
        hw = st.width * 0.5 + 0.4
        for side in sides:
            lat = side * hw
            # jersey profile: base, kick-up, sloped face, top
            prof = [(lat - 0.30, 0.0), (lat + 0.30, 0.0), (lat + 0.26, 0.16), (lat + 0.10, 0.52),
                    (lat - 0.10, 0.56), (lat - 0.26, 0.20)]
            a0 = route.position(s, 0.0, 0.0)
            a1 = route.position(min(s + ds, s1), 0.0, 0.0)
            off = len(verts)
            for (p, base) in ((s, a0), (min(s + ds, s1), a1)):
                for (ly, lz) in prof:
                    verts.append(route.position(p, ly, lz + 0.005))
            n = len(prof)
            for k in range(n - 1):
                faces.append((off + k, off + k + 1, off + n + k + 1, off + n + k))
            faces.append((off + n - 1, off + n - 1, off + 2 * n - 1, off + 2 * n - 1))
            # guardrail on top of the concrete
            g0, g1 = route.position(s, lat - side * 0.02, 0.66), route.position(min(s + ds, s1), lat - side * 0.02, 0.66)
            goff = len(verts)
            for pt in (g0, g1):
                verts.append((pt[0], pt[1], pt[2]))
                verts.append((pt[0], pt[1], pt[2] + 0.11))
            faces.append((goff, goff + 1, goff + 3, goff + 2))
        s += ds
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=False, name="barrier")


def tunnel_mesh(route: Route, s0: float, s1: float) -> MeshSpec:
    """Portal tube: a rounded box lofted along the route with a light strip inside."""
    verts: list[VERT] = []
    faces: list[tuple[int, ...]] = []
    prof = [(-9.6, 0.0), (-9.9, 2.4), (-9.4, 5.4), (-7.6, 6.9), (-4.0, 7.5), (0.0, 7.6),
            (4.0, 7.5), (7.6, 6.9), (9.4, 5.4), (9.9, 2.4), (9.6, 0.0)]
    ds = 8.0
    s = s0
    n = len(prof)
    base = 0
    while s <= s1 + 1e-6:
        for (ly, lz) in prof:
            verts.append(route.position(s, ly, lz))
        s += ds
    rows = len(verts) // n
    for i in range(rows - 1):
        for j in range(n - 1):
            a = base + i * n + j
            faces.append((a, a + n, a + n + 1, a + 1))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=True, name="tunnel")


def bridge_mesh(route: Route, s0: float, s1: float, tower_s: Sequence[float] = (),
                pylon_h: float = 88.0) -> tuple[MeshSpec, list[MeshSpec]]:
    """Suspension bridge: box girder deck, twin pylons, catenary cables, hangers.

    Returns (deck_mesh, [steel_meshes]) because the deck belongs to the concrete
    material and everything else to steel.
    """
    dv, df = [], []
    ring = ((-11.2, 0.03), (-11.2, -3.10), (11.2, -3.10), (11.2, 0.03))
    s = s0
    while s < s1 - 1e-6:
        s2 = min(s + 12.0, s1)
        off = len(dv)
        for p in (s, s2):
            for (lat, z) in ring:
                dv.append(route.position(p, lat, z))
        # 0..3 near ring, 4..7 far ring, same order: UL, LL, LR, UR
        df.append((off + 0, off + 4, off + 5, off + 1))      # left fascia
        df.append((off + 2, off + 6, off + 7, off + 3))      # right fascia
        df.append((off + 1, off + 5, off + 6, off + 2))      # soffit
        df.append((off + 0, off + 1, off + 2, off + 3))      # underside seal
        df.append((off + 7, off + 6, off + 5, off + 4))      # top
        s = s2
    deck = MeshSpec(verts=np.asarray(dv, np.float32), faces=pad_faces(df), smooth=False,
                    name="bridge_deck")

    pv, pf = [], []
    for ts in tower_s:
        heading = route.heading_at(ts)
        for side in (-1, 1):
            px, py, pz = route.position(ts, side * 10.4, -3.0)
            _add_box(pv, pf, (px, py, pz + pylon_h * 0.5), (2.8, 2.2, pylon_h), rot_z=heading, shear=0.22)
            _add_box(pv, pf, (px, py, pz + pylon_h * 0.70), (8.6, 1.8, 2.4), rot_z=heading)
            _add_box(pv, pf, (px, py, pz + pylon_h * 0.40), (7.4, 1.6, 1.8), rot_z=heading)
        # main cables: one span between adjacent towers, sagging under its own weight
        a = max(0.0, ts - 190.0)
        b = min(route.length, ts + 190.0)
        for side in (-1, 1):
            pts = []
            for u in np.linspace(0.0, 1.0, 17):
                ss = a + (b - a) * u
                ztop = route.station_at(ts).z + pylon_h - 2.0
                sag = 26.0 * 4.0 * u * (1.0 - u)
                pts.append(route.position(ss, side * 10.4, ztop - sag))
            for k in range(len(pts) - 1):
                seg = line_box(start=pts[k], end=pts[k + 1], radius=0.30, segments=6)
                off = len(pv)
                pv.extend(tuple(v) for v in np.asarray(seg.verts, float))
                pf.extend(tuple(int(i) + off for i in f if i >= 0)
                          for f in np.asarray(seg.faces, int))
            # hangers every ~24 m down to the deck girder
            for k in range(1, len(pts) - 1):
                hx, hy, hz = pts[k]
                ss = _s_near(route, hx, hy)
                dz = route.station_at(ss).z
                seg = line_box(start=(hx, hy, hz), end=(hx, hy, dz - 2.6), radius=0.055, segments=4)
                off = len(pv)
                pv.extend(tuple(v) for v in np.asarray(seg.verts, float))
                pf.extend(tuple(int(i) + off for i in f if i >= 0)
                          for f in np.asarray(seg.faces, int))
    steel = MeshSpec(verts=np.asarray(pv, np.float32), faces=pad_faces(pf), smooth=True,
                     name="bridge_steel") if pv else None
    return deck, ([steel] if steel is not None else [])


def _s_near(route: Route, x: float, y: float) -> float:
    d = (route._pos[:, 0] - x) ** 2 + (route._pos[:, 1] - y) ** 2
    return float(route._s[int(np.argmin(d))])


# --------------------------------------------------------------------------- materials
def _window_grid(pane: float = 2.2, floor_h: float = 3.2, duty: float = 0.16,
                 mullion: float = 0.22, seed: int = 0,
                 warm: str = "#ffe6bd", cool: str = "#bcd6ff") -> list:
    """An emissive mask that makes a tower read as a building instead of a glowing box.

    ``kind: "windows"`` is compiled by :mod:`kartik.backends.blender` into a normal-aware facade
    lattice: ``pane`` and ``floor_h`` are metres (pane pitch and storey height), ``mullion`` is
    the fraction of each cell left as dark structure, and ``duty`` is the fraction of windows
    that are lit -- real office towers sit near 10-20 % at night. Because the mask gates the
    material's Emission Strength, ``emission_strength`` means *the radiance of a lit pane* and the
    film's photometry table scales it. ``warm``/``cool`` alternate by storey so the skyline does
    not collapse into a single colour temperature.
    """
    return [{"slot": "emission", "kind": "windows", "pane": pane, "floor": floor_h,
             "duty": duty, "mullion": mullion, "seed": seed,
             "warm_color": warm, "cool_color": cool, "mortar_color": "#000000",
             "coords": "object"}]


def city_materials(spec: SceneSpec) -> dict[str, str]:
    """Every surface the film needs, tuned for wet night streets under AgX."""
    n = {}
    # A wet motorway is not a mirror. The water film is patchy, so the *roughness* varies over it
    # and only the puddles go specular; with the old bare defaults the roughness texture mapped the
    # whole carriageway down to ~0.05 and the road reflected the entire skyline as one pale sheet --
    # the single thing that most made the night frames read as blown-out milk. The map now runs
    # 0.16 (standing water) to 0.52 (damp aggregate), the base roughness sits mid-range, and the
    # specular level is held below 0.5 so grazing Fresnel cannot whiten the foreground.
    n["wet_asphalt"] = _mat(spec, "wet_asphalt", preset="asphalt", base_color="#0a0c10",
                            roughness=0.34, metallic=0.06, specular=0.38, ior=1.36,
                            bump_height=0.02,
                            textures=[{"slot": "bump", "kind": "perlin", "scale": 5.5, "detail": 4.0,
                                       "contrast": 1.2, "strength": 0.55, "distance": 0.012},
                                      {"slot": "roughness", "kind": "worley", "scale": 0.35,
                                       "detail": 2.0, "contrast": 1.6, "invert": True,
                                       "min": 0.16, "max": 0.52},
                                      {"slot": "normal", "kind": "noise", "scale": 22.0,
                                       "detail": 2.0}])
    n["marking"] = _mat(spec, "road_marking", base_color="#e8e6df", roughness=0.42,
                        metallic=0.0, specular=0.4, emission_color="#fff4de", emission_strength=62.0)
    n["paint_yellow"] = _mat(spec, "road_paint_yellow", base_color="#e8c445", roughness=0.45,
                             emission_color="#f0cf5a", emission_strength=78.0)
    # Wet night concrete is far darker than the daylight "concrete" preset, and this material owns
    # the foreground of every road-level shot: the kerb runs six metres from a static camera, so
    # its albedo sets the floor of the exposure. Measured, not guessed -- with the old #3a3d42 the
    # bottom half of X2_impact sat at 0.72 luminance and the frame read as blown-out milk.
    n["concrete"] = _mat(spec, "barrier_concrete", preset="concrete", base_color="#15181c",
                         roughness=0.62, bump_height=0.004,
                         textures=[{"slot": "bump", "kind": "perlin", "scale": 3.0, "detail": 3.0}])
    # Brushed steel at roughness 0.42 is a mirror at grazing incidence, and a road-level camera
    # sees the guardrail at nothing but grazing incidence -- it came back as a white bar slicing
    # the frame. Darker alloy, rougher, anisotropy along the rail so the highlight smears instead
    # of blooming.
    n["steel_rail"] = _mat(spec, "guardrail", preset="brushed_steel", base_color="#2c3238",
                           metallic=1.0, roughness=0.58, anisotropic=0.75)
    # Towers are the biggest light source in the frame by an order of magnitude -- 12 M m^2 of
    # facade against a 78-light rig -- so they have to behave like buildings, not like lamps.
    # Two rules, both learned the hard way from photometry: the glass must stay *dark and rough*
    # (mirror-bright curtain walls hoover up every streetlamp and neon sign and turn the whole
    # lower frame into white mush), and the emission must be *masked* to a window lattice. The
    # mask multiplies the material's Emission Strength, so `emission_strength` below is the
    # brightest pane and film/photometrics.py decides how much of the wall reaches it.
    n["glass_tower"] = _mat(spec, "tower_glass", base_color="#0a1016", metallic=0.10,
                            roughness=0.34, specular=0.4, ior=1.52, coat=0.25, coat_roughness=0.15,
                            emission_color="#ffd9a0", emission_strength=12.0,
                            textures=_window_grid(2.3, 3.4, duty=0.15, mullion=0.24) +
                                    [{"slot": "roughness", "kind": "perlin", "scale": 0.6,
                                      "detail": 2.0, "contrast": 0.8}])
    n["stone_tower"] = _mat(spec, "tower_stone", preset="concrete", base_color="#141821",
                            metallic=0.12, roughness=0.62, emission_color="#bcd6ff",
                            emission_strength=12.0,
                            textures=_window_grid(2.0, 3.1, duty=0.12, mullion=0.28, seed=11, warm="#ffd9a8") +
                                    [{"slot": "bump", "kind": "stucci", "scale": 2.4, "detail": 3.0}])
    n["dark_tower"] = _mat(spec, "tower_dark", base_color="#05070b", metallic=0.20, roughness=0.52,
                           emission_color="#a8c8ff", emission_strength=12.0,
                           textures=_window_grid(2.6, 3.6, duty=0.07, mullion=0.30, seed=23, cool="#9fc4ff"))
    n["lamp_head"] = _mat(spec, "streetlamp_head", base_color="#141518", metallic=0.7,
                          roughness=0.4, emission_color="#ffdca8", emission_strength=1500.0)
    n["lamp_pole"] = _mat(spec, "lamp_pole", preset="brushed_steel", base_color="#2b2e33",
                          metallic=0.9, roughness=0.42)
    n["neon_a"] = _mat(spec, "neon_cyan", base_color="#02181e", emission_color="#18e0ff",
                       emission_strength=6200.0, roughness=0.3)
    n["neon_b"] = _mat(spec, "neon_magenta", base_color="#1c0216", emission_color="#ff2a86",
                       emission_strength=4200.0, roughness=0.3)
    n["neon_c"] = _mat(spec, "neon_amber", base_color="#1c1102", emission_color="#ffb02a",
                       emission_strength=4000.0, roughness=0.3)
    n["beacon"] = _mat(spec, "rooftop_beacon", base_color="#2a0002", emission_color="#ff2222",
                       emission_strength=1400.0)
    n["sidewalk"] = _mat(spec, "sidewalk", preset="concrete", base_color="#1c1f24",
                         roughness=0.42, bump_height=0.004,
                         textures=[{"slot": "bump", "kind": "brick", "scale": 0.8, "mortar": 0.06,
                                    "coords": "object"}])
    n["ground"] = _mat(spec, "city_ground", base_color="#0b0d11", roughness=0.34, metallic=0.10,
                       specular=0.5,
                       textures=[{"slot": "bump", "kind": "perlin", "scale": 1.4, "detail": 3.0}])
    n["tunnel_wall"] = _mat(spec, "tunnel_wall", preset="concrete", base_color="#191c21",
                            roughness=0.52, bump_height=0.006,
                            textures=[{"slot": "bump", "kind": "brick", "scale": 0.9, "mortar": 0.10,
                                       "coords": "object"}])
    n["tunnel_strip"] = _mat(spec, "tunnel_strip", base_color="#101010", emission_color="#ffd2a0",
                             emission_strength=420.0)
    return n


# --------------------------------------------------------------------------- builders
def build_towers(spec: SceneSpec, route: Route, mats: dict, *, seed: int = 7,
                 inner: tuple[float, float] = (30.0, 150.0), outer: tuple[float, float] = (150.0, 900.0),
                 ds: float = 30.0, max_height: float = 300.0) -> dict:
    """Scatter a merged skyline along the route, tallest near the track."""
    rng = random.Random(seed)
    templates = {"glass": cube(1.0, subdivisions=0), "stone": cube(1.0, subdivisions=0),
                 "dark": cube(1.0, subdivisions=0)}
    groups: dict[str, tuple[list, list, list]] = {k: ([], [], []) for k in templates}
    roofs: list = []
    beacons: list = []
    s = 0.0
    while s <= route.length:
        st = route.station_at(s)
        for side in (-1, 1):
            if rng.random() < 0.30:
                s += 0.0
                continue
            # footprint first: a 58 m tower parked 30 m off the centreline has a corner
            # in the carriageway, and the camera renders nothing but wall.
            w0 = rng.uniform(22.0, 58.0)
            d0 = rng.uniform(22.0, 54.0)
            lat_floor = max(inner[0], 0.5 * math.hypot(w0, d0) + 20.0)
            lat = side * rng.uniform(lat_floor, lat_floor + (inner[1] - inner[0]))
            if rng.random() < 0.34:
                lat = side * rng.uniform(max(outer[0], lat_floor), min(outer[1], 520.0))
            # taller towers close in, and a couple of landmarks
            h = rng.uniform(38.0, 145.0)
            if abs(lat) < 70 and rng.random() < 0.22:
                h = rng.uniform(190.0, max_height)
            elif rng.random() < 0.10:
                h = rng.uniform(210.0, max_height * 0.92)
            w, d = w0, d0
            key = rng.choice(("glass", "glass", "stone", "dark"))
            pos = route.position(s, lat, h * 0.5 - 0.6)
            groups[key][0].append(pos)
            groups[key][1].append((w, d, h))
            groups[key][2].append(quat_from_euler((0.0, 0.0, st.heading + rng.uniform(-0.12, 0.12))))
            roofs.append((pos[0], pos[1], h - 0.6 + rng.uniform(0.4, 1.6)))
            if h > 180.0:
                beacons.append((pos[0], pos[1], h + 6.0 + rng.uniform(0.0, 8.0)))
        s += ds
    out = {}
    for key, (centers, scales, rots) in groups.items():
        if not centers:
            continue
        tpl = templates[key]
        # scatter() bakes scale, so build per-instance by pre-scaling the unit cube per tower
        verts: list[VERT] = []
        faces: list[tuple[int, ...]] = []
        tv = np.asarray(tpl.verts, float)
        tf = np.asarray(tpl.faces, int)
        for (cx, cy, cz), (w, d, h), q in zip(centers, scales, rots):
            off = len(verts)
            m = _quat_matrix(q)
            for (x, y, z) in tv:
                v = m @ np.array([x * w, y * d, z * h])
                verts.append((cx + float(v[0]), cy + float(v[1]), cz + float(v[2])))
            for f in tf:
                idx = [int(i) for i in f if i >= 0]
                if len(idx) == 4:
                    faces.append(tuple(off + i for i in idx))
        mat = {"glass": mats["glass_tower"], "stone": mats["stone_tower"], "dark": mats["dark_tower"]}[key]
        spec.add(ObjectSpec(name=f"towers_{key}", kind="mesh",
                            mesh=MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                                          smooth=False, name=f"towers_{key}"),
                            material=mat))
        out[key] = len(centers)
    # rooftop plant + beacons: two more merged meshes, hundreds of details, no extra objects
    rv, rf = [], []
    for (rx, ry, rz) in roofs:
        _add_box(rv, rf, (rx, ry, rz + 0.8), (6.0, 5.0, 1.6))
        _add_box(rv, rf, (rx + 2.0, ry - 1.5, rz + 2.2), (2.2, 2.2, 1.4))
    if rv:
        spec.add(ObjectSpec(name="rooftops", kind="mesh",
                            mesh=MeshSpec(verts=np.asarray(rv, np.float32), faces=pad_faces(rf),
                                          smooth=False, name="rooftops"),
                            material=mats["dark_tower"]))
    bv, bf = [], []
    for k, (bx, by, bz) in enumerate(beacons):
        m = cylinder(0.45, 1.1, segments=10)
        off = len(bv)
        bv.extend(tuple(v) for v in np.asarray(m.verts, float) + np.array([bx, by, bz]))
        bf.extend(tuple(int(i) + off for i in f if i >= 0) for f in np.asarray(m.faces, int))
    if bv:
        spec.add(ObjectSpec(name="beacons", kind="mesh",
                            mesh=MeshSpec(verts=np.asarray(bv, np.float32), faces=pad_faces(bf),
                                          smooth=True, name="beacons"),
                            material=mats["beacon"],
                            custom={"blink": True}))
    out["roofs"] = len(roofs)
    out["beacons"] = len(beacons)
    return out


def build_grid_city(spec: SceneSpec, route: Route, mats: dict, *, seed: int = 3,
                    blocks: int = 15, block: float = 118.0, gap: float = 22.0,
                    max_height: float = 240.0) -> int:
    """Fill the vista with a street grid: what makes an aerial read as a city.

    Buildings sit inside blocks separated by ``gap``-wide streets; anything whose
    centre falls on the race corridor is skipped, and height rises toward the
    core so the skyline has a shape instead of a uniform wall.
    """
    rng = random.Random(seed)
    cx = route.length * 0.5
    half = blocks * (block + gap) * 0.5
    groups: dict[str, list] = {"glass": [], "stone": [], "dark": []}
    roofs: list = []
    beacons: list = []
    for i in range(-blocks, blocks + 1):
        for j in range(-blocks, blocks + 1):
            bx = cx + i * (block + gap) + rng.uniform(-6.0, 6.0)
            by = j * (block + gap) + rng.uniform(-6.0, 6.0)
            # keep the race corridor clear. The test has to be against the *footprint*,
            # not the block centre: a 60 m tower parked with its centre 40 m off the
            # centreline still stands in the carriageway, and the camera then renders
            # wall for the whole frame.
            d = np.asarray(route._pos[:, :2], float) - np.array([bx, by])
            dist = float(np.min(np.hypot(d[:, 0], d[:, 1])))
            if dist < 34.0:
                continue
            keep = (bx, by, dist)
            fade = max(0.15, 1.0 - (max(abs(i), abs(j)) / (blocks + 2)) ** 1.6)
            hcore = rng.uniform(24.0, 96.0) + 250.0 * fade * rng.uniform(0.35, 1.0)
            h = min(max_height, hcore * (0.55 + 0.45 * fade))
            if dist < 90.0:
                h = min(max_height, max(h, rng.uniform(90.0, 190.0)))
            w = rng.uniform(block * 0.34, block * 0.72)
            dpt = rng.uniform(block * 0.34, block * 0.72)
            # a block is only built if its widest tower clears the corridor by 24 m
            if keep[2] - 0.5 * max(w, dpt) - 0.5 * block * 0.22 < 30.0:
                continue
            # a block often carries 2-3 towers
            for k in range(1 if rng.random() < 0.55 else 2):
                ox = rng.uniform(-block * 0.22, block * 0.22)
                oy = rng.uniform(-block * 0.22, block * 0.22)
                hh = h * rng.uniform(0.55, 1.0)
                key = rng.choice(("glass", "glass", "stone", "dark"))
                groups[key].append((bx + ox, by + oy, hh * 0.5 - 0.4, w * rng.uniform(0.5, 1.0),
                                    dpt * rng.uniform(0.5, 1.0), hh,
                                    rng.uniform(-0.5, 0.5), rng.uniform(0.0, 0.10)))
                roofs.append((bx + ox, by + oy, hh - 0.4))
                if hh > 150.0 and rng.random() < 0.55:
                    beacons.append((bx + ox, by + oy, hh + rng.uniform(4.0, 12.0)))
    tv = np.asarray(cube(1.0).verts, float)
    count = 0
    for key, rows in groups.items():
        if not rows:
            continue
        verts: list[VERT] = []
        faces: list[tuple[int, ...]] = []
        for (bx, by, bz, w, d, h, yaw, shear) in rows:
            m = _quat_matrix(quat_from_euler((0.0, 0.0, yaw)))
            off = len(verts)
            for (x, y, z) in tv:
                k = (1.0 - shear) if z > 0 else 1.0
                v = m @ np.array([x * w * k, y * d * k, z * h])
                verts.append((bx + float(v[0]), by + float(v[1]), bz + float(v[2])))
            for f in np.asarray(cube(1.0).faces, int):
                idx = [int(i) for i in f if i >= 0]
                if len(idx) == 4:
                    faces.append(tuple(off + i for i in idx))
            count += 1
        mat = {"glass": mats["glass_tower"], "stone": mats["stone_tower"],
               "dark": mats["dark_tower"]}[key]
        spec.add(ObjectSpec(name=f"grid_{key}", kind="mesh",
                            mesh=MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                                          smooth=False, name=f"grid_{key}"), material=mat))
    rv, rf = [], []
    for (rx, ry, rz) in roofs:
        if rng.random() < 0.42:
            _add_box(rv, rf, (rx, ry, rz + 1.0), (rng.uniform(3, 9), rng.uniform(3, 9), 2.0))
    if rv:
        spec.add(ObjectSpec(name="grid_roofs", kind="mesh",
                            mesh=MeshSpec(verts=np.asarray(rv, np.float32), faces=pad_faces(rf),
                                          smooth=False, name="grid_roofs"), material=mats["dark_tower"]))
    bv, bf = [], []
    for (bx, by, bz) in beacons:
        m = cylinder(0.5, 1.3, segments=8)
        off = len(bv)
        bv.extend(tuple(v) for v in np.asarray(m.verts, float) + np.array([bx, by, bz]))
        bf.extend(tuple(int(i) + off for i in f if i >= 0) for f in np.asarray(m.faces, int))
    if bv:
        spec.add(ObjectSpec(name="grid_beacons", kind="mesh",
                            mesh=MeshSpec(verts=np.asarray(bv, np.float32), faces=pad_faces(bf),
                                          smooth=True, name="grid_beacons"), material=mats["beacon"]))
    return count


def _quat_matrix(q) -> np.ndarray:
    """Quaternion (w, x, y, z) -> 3x3 rotation, matching Blender's convention."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]], float)


def build_streetlights(spec: SceneSpec, route: Route, mats: dict, *, spacing: float = 42.0,
                       real_light_every: float = 3.0, max_real: int = 26) -> dict:
    """Poles + emissive heads merged into one mesh; a few real lights for the action."""
    verts: list[VERT] = []
    faces: list[tuple[int, ...]] = []
    hverts: list[VERT] = []
    hfaces: list[tuple[int, ...]] = []
    real = []
    k = 0
    s = 12.0
    while s < route.length:
        st = route.station_at(s)
        side = -1 if (k % 2 == 0) else 1
        yb = st.width * 0.5 + 1.6
        base = route.position(s, side * yb, 0.0)
        h = 9.2
        m = line_box(start=base, end=(base[0], base[1], base[2] + h), radius=0.13, segments=6)
        off = len(verts)
        verts.extend(tuple(v) for v in np.asarray(m.verts, float))
        faces.extend(tuple(int(i) + off for i in f if i >= 0) for f in np.asarray(m.faces, int))
        # arm curving over the carriageway
        tip = route.position(s, side * (yb - 3.1), h + 0.10)
        mid = route.position(s, side * (yb - 1.4), h + 0.55)
        for a, b in ((base[:2] + (h,), mid), (mid, tip)):
            m2 = line_box(start=a, end=b, radius=0.085, segments=5)
            off2 = len(verts)
            verts.extend(tuple(v) for v in np.asarray(m2.verts, float))
            faces.extend(tuple(int(i) + off2 for i in f if i >= 0) for f in np.asarray(m2.faces, int))
        head = cube(1.0)
        hv = np.asarray(head.verts, float) * np.array([0.62, 0.30, 0.11]) + np.array(tip)
        off3 = len(hverts)
        hverts.extend(tuple(v) for v in hv)
        for f in np.asarray(head.faces, int):
            idx = [int(i) for i in f if i >= 0]
            if len(idx) == 4:
                hfaces.append(tuple(off3 + i for i in idx))
        if (k % int(real_light_every) == 0) and len(real) < max_real:
            real.append(tip)
        s += spacing
        k += 1
    spec.add(ObjectSpec(name="lamp_posts", kind="mesh",
                        mesh=MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                                      smooth=True, name="lamp_posts"), material=mats["lamp_pole"]))
    spec.add(ObjectSpec(name="lamp_heads", kind="mesh",
                        mesh=MeshSpec(verts=np.asarray(hverts, np.float32), faces=pad_faces(hfaces),
                                      smooth=False, name="lamp_heads"), material=mats["lamp_head"]))
    names = []
    for i, pos in enumerate(real):
        names.append(spec.add(ObjectSpec(
            name=f"lamp_light{i}", kind="light", location=(pos[0], pos[1], pos[2] - 0.06),
            rotation_euler=(0.0, 0.0, 0.0),
            light={"type": "area", "shape": "DISK", "size": 1.05, "energy": 1650.0,
                   "color": "#ffdca8", "spread": math.radians(96.0)})).name)
    return {"poles": k, "real_lights": names}


def build_neon(spec: SceneSpec, route: Route, mats: dict, *, seed: int = 11, count: int = 34) -> int:
    """Emissive signage on the towers that the wet road can reflect."""
    rng = random.Random(seed)
    mats_list = [mats["neon_a"], mats["neon_b"], mats["neon_c"]]
    per: dict[str, tuple[list, list]] = {}
    for i in range(count):
        s = rng.uniform(0.0, route.length)
        st = route.station_at(s)
        side = rng.choice((-1, 1))
        lat = side * rng.uniform(26.0, 120.0)
        z = rng.uniform(12.0, 95.0)
        w = rng.uniform(3.0, 14.0)
        h = rng.uniform(1.0, 6.0)
        pos = route.position(s, lat, z)
        key = mats_list[i % 3]
        verts, faces = per.setdefault(key, ([], []))
        _add_box(verts, faces, pos, (0.5, w, h), rot_z=st.heading + (math.pi / 2 if side > 0 else -math.pi / 2))
    total = 0
    for key, (verts, faces) in per.items():
        if not verts:
            continue
        spec.add(ObjectSpec(name=f"neon_{len(per)}_{abs(hash(key)) % 999}", kind="mesh",
                            mesh=MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                                          smooth=False, name="neon"),
                            material=key))
        total += len(faces) // 6
    return total


def build_traffic(spec: SceneSpec, route: Route, mats: dict, *, seed: int = 21, count: int = 26) -> int:
    """Distant traffic: headlight and tail-light quads, merged, no extra shaders."""
    rng = random.Random(seed)
    hv, hf, tv, tf = [], [], [], []
    for i in range(count):
        s = rng.uniform(0.0, route.length)
        st = route.station_at(s)
        side = 1 if rng.random() < 0.5 else -1
        lat = side * rng.uniform(1.5, st.width * 0.5 - 1.0)
        for dz in (0.55,):
            p0 = route.position(s, lat - 0.55, dz)
            p1 = route.position(s, lat + 0.55, dz)
            q = route.position(s + (1.9 if side > 0 else -1.9), lat, dz)
        for k in (-0.62, 0.62):
            pp = route.position(s, lat + k, 0.62)
            off = len(hv)
            for (dx, dy, dz) in ((-0.30, -0.20, -0.10), (0.30, -0.20, -0.10),
                                 (0.30, 0.20, 0.10), (-0.30, 0.20, 0.10)):
                hv.append((pp[0] + dx, pp[1] + dy, pp[2] + dz))
            hf.append((off, off + 1, off + 2, off + 3))
    spec.add(ObjectSpec(name="traffic_lights", kind="mesh",
                        mesh=MeshSpec(verts=np.asarray(hv, np.float32), faces=pad_faces(hf),
                                      smooth=False, name="traffic_lights"),
                        material=mats["lamp_head"]))
    return len(hf)


# --------------------------------------------------------------------------- assembly
def default_route() -> Route:
    """The lap: grid straight, the fast right-hand corner, tunnel, bridge, finish."""
    return Route([
        ("line", 520.0, 5, 18.0, 0.0),
        ("arc", 320.0, -58.0, 5, 18.0, math.radians(3.2)),
        ("line", 300.0, 5, 18.0, 0.0),
        ("line", 280.0, 4, 15.5, 0.0),          # tunnel
        ("line", 120.0, 4, 15.5, 0.025),
        ("line", 340.0, 4, 17.0, 0.0),          # bridge
        ("line", 210.0, 5, 18.0, -0.0143),      # settle back to grade zero
        ("line", 213.9, 5, 20.0, 0.0),          # run-off past the flag
    ], ds=4.0)


SECTION_TUNNEL = (1120.0, 1400.0)
SECTION_BRIDGE = (1520.0, 1860.0)
CRASH_S = 700.0
GRID_S = 26.0
FINISH_S = 2090.0        # on the level, with run-off either side


def build_city(spec: SceneSpec, route: Route | None = None, *, seed: int = 7,
               skyline: bool = True, lights: bool = True, detail: float = 1.0) -> dict:
    """Populate ``spec`` with the whole night city. Returns named anchors for shots."""
    route = route or default_route()
    mats = city_materials(spec)
    info: dict = {"route": route, "materials": mats}

    # ground: one big slab, wet-ish, receives the city glow
    spec.add(ObjectSpec(name="city_ground", kind="mesh", primitive="plane",
                        params={"size": 3600.0}, location=(route.length * 0.5, 0.0, -0.12),
                        material=mats["ground"]))
    info["road"] = spec.add(ObjectSpec(name="road", kind="mesh", mesh=road_mesh(route),
                                       material=mats["wet_asphalt"])).name
    info["markings"] = spec.add(ObjectSpec(name="markings", kind="mesh", mesh=markings_mesh(route),
                                           material=mats["marking"])).name
    # barriers line the run-up to and through the corner
    info["barrier"] = spec.add(ObjectSpec(
        name="barriers", kind="mesh",
        mesh=barrier_mesh(route, 400.0, 1120.0), material=mats["concrete"])).name
    # tunnel: tube, wall lining, ceiling light strip
    t0, t1 = SECTION_TUNNEL
    info["tunnel"] = spec.add(ObjectSpec(name="tunnel", kind="mesh",
                                         mesh=tunnel_mesh(route, t0, t1),
                                         material=mats["tunnel_wall"])).name
    sv, sf = [], []
    s = t0 + 8.0
    while s < t1 - 4.0:
        for side in (-1, 1):
            _add_box(sv, sf, route.position(s, side * 8.9, 5.9), (6.0, 0.35, 0.16),
                     rot_z=route.heading_at(s))
        s += 11.0
    spec.add(ObjectSpec(name="tunnel_strips", kind="mesh",
                        mesh=MeshSpec(verts=np.asarray(sv, np.float32), faces=pad_faces(sf),
                                      smooth=False, name="tunnel_strips"),
                        material=mats["tunnel_strip"]))
    # tunnel sodium lights (real) at portals and mid-tube
    if lights:
        for i, s in enumerate((t0 + 20.0, t0 + 110.0, t0 + 200.0, t1 - 20.0)):
            spec.add(ObjectSpec(name=f"tunnel_light{i}", kind="light",
                                location=route.position(s, 0.0, 7.0),
                                light={"type": "area", "shape": "RECTANGLE", "size": 9.0,
                                       "size_y": 1.2, "energy": 2400.0, "color": "#ffcf9a",
                                       "spread": math.radians(120.0)}))
    # bridge
    b0, b1 = SECTION_BRIDGE
    deck, extras = bridge_mesh(route, b0, b1, tower_s=(b0 + 150.0, b0 + 340.0))
    spec.add(ObjectSpec(name="bridge_deck", kind="mesh", mesh=deck, material=mats["concrete"]))
    for me in extras:
        spec.add(ObjectSpec(name=me.name, kind="mesh", mesh=me, material=mats["steel_rail"]))
    if skyline:
        info["towers"] = build_towers(spec, route, mats, seed=seed)
        info["grid"] = build_grid_city(spec, route, mats, seed=seed + 1,
                                       blocks=int(13 * detail), detail_scale=None) if False else \
            build_grid_city(spec, route, mats, seed=seed + 1, blocks=int(13 * max(0.5, detail)))
    if lights:
        info["streetlights"] = build_streetlights(spec, route, mats,
                                                 real_light_every=max(1, int(3 / max(0.2, detail))))
    info["neon"] = build_neon(spec, route, mats, seed=seed + 4)
    info["traffic"] = build_traffic(spec, route, mats, seed=seed + 9)

    # start / finish gantries: the money-shot anchors
    for tag, ss in (("grid", GRID_S), ("finish", FINISH_S)):
        st = route.station_at(ss)
        hw = st.width * 0.5
        gv, gf = [], []
        for side in (-1, 1):
            p = route.position(ss, side * (hw + 1.4), 0.0)
            _add_box(gv, gf, (p[0], p[1], 5.0), (0.9, 0.9, 10.0), rot_z=st.heading)
        _add_box(gv, gf, route.position(ss, 0.0, 10.2), (1.1, hw * 2.9, 0.85), rot_z=st.heading)
        for k in range(-2, 3):
            _add_box(gv, gf, route.position(ss, k * hw * 0.42, 9.55), (0.5, 1.3, 0.55), rot_z=st.heading)
        spec.add(ObjectSpec(name=f"gantry_{tag}", kind="mesh",
                            mesh=MeshSpec(verts=np.asarray(gv, np.float32), faces=pad_faces(gf),
                                          smooth=False, name=f"gantry_{tag}"),
                            material=mats["lamp_pole"]))
        sv, sf = [], []
        _add_box(sv, sf, route.position(ss, 0.0, 10.9), (0.18, hw * 2.5, 1.35), rot_z=st.heading)
        spec.add(ObjectSpec(name=f"gantry_screen_{tag}", kind="mesh",
                            mesh=MeshSpec(verts=np.asarray(sv, np.float32), faces=pad_faces(sf),
                                          smooth=False, name="gantry_screen"),
                            material=mats["neon_c"]))
        if lights:
            spec.add(ObjectSpec(name=f"gantry_light_{tag}", kind="light",
                                location=route.position(ss, 0.0, 9.7),
                                rotation_euler=(math.radians(-55.0), 0.0, st.heading),
                                light={"type": "area", "shape": "RECTANGLE", "size": hw * 2.4,
                                       "size_y": 0.9, "energy": 4800.0, "color": "#e8f0ff",
                                       "spread": math.radians(120.0)}))
    # World light. A Nishita sky at sun_elevation -8 still puts several hundred lux
    # of ambient into the scene, which is what turns a "night" render into a bright
    # grey afternoon; the practical lights are the picture here, so the sky is a
    # flat near-black with a faint horizon wash and the city glow comes from emissive
    # surfaces bouncing off the wet asphalt.
    spec.world.color = "#02040a"
    spec.world.strength = 0.16
    spec.world.sky = None
    try:
        spec.world.mist = None
    except Exception:
        pass
    spec.render.color_management = "AgX"
    spec.render.exposure = 0.35
    info["anchors"] = {"grid": GRID_S, "corner": CRASH_S, "tunnel": t0, "bridge": b0, "finish": FINISH_S}
    return info
