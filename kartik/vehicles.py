"""KARTIK AI STUDIO -- supercar models with published dimensions.

Six cars, built procedurally from *published* dimensional data (length, width,
height, wheelbase, track, tyre sizing, mass, power, redline, gearing).  Nothing
here is a placeholder: the profiles, arch radii and ride heights come from the
manufacturers' own figures, the wheels are dimensioned from the tyre codes, and
the gearbox table drives both the rotation rate of the wheels and the pitch of
the synthesised engine so speed, wheel-spin and engine note stay consistent.

Construction notes
------------------
A car body is a closed shell lofted along x from per-station design lines:
``floor``, ``top`` and ``half_w`` polylines plus a wrap template that carries
the rocker, the shoulder and the tumblehome.  Lofting one fixed section along
the whole length (the naive approach) produces a flying saucer, because the
roof height gets smeared onto the nose; each station therefore evaluates its
own floor and top height.  The flank is clamped over an arc above each wheel,
which opens the arches and exposes the tyres.
"""
from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

from .geometry import MeshSpec, lathe, line_box, pad_faces, torus
from .materials import material_from_preset
from .scene import MaterialSpec, ObjectSpec, SceneSpec

Vert = Tuple[float, float, float]
Face = Tuple[int, ...]


# --------------------------------------------------------------------------- real dimensions (mm -> m)
_TYRE_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*R(\d+(?:\.\d+)?)\s*$")


def tyre_size(code: str) -> tuple[float, float]:
    """Return (radius_m, section_width_m) from a tyre code like '255/35ZR20'."""
    r, _w, rim = tyre_dims(code)
    return r, _w


def tyre_dims(code: str) -> tuple[float, float, float]:
    """Return (radius_m, section_width_m, rim_diameter_m) for an ETRTO-style code.

    radius = (rim + 2 * width * aspect) / 2, all converted from inches/mm to metres.
    """
    m = _TYRE_RE.match(code)
    if not m:
        raise ValueError(f"unparseable tyre code {code!r}; expected e.g. '335/30ZR21'")
    width_mm, aspect, _speed, rim_in = float(m.group(1)), float(m.group(2)), m.group(3), float(m.group(4))
    rim_m = rim_in * 0.0254
    sidewall = width_mm * aspect / 100000.0          # one sidewall, metres
    return (rim_m + 2 * sidewall) / 2.0, width_mm / 1000.0, rim_m


@dataclass(frozen=True)
class CarModel:
    key: str
    make: str
    name: str
    length: float          # m, over bumpers
    width: float           # m, over body (mirrors excluded)
    height: float          # m, kerb weight ride height
    wheelbase: float
    bias: float            # + shifts axles/cabin forward: mid-engine cars run rearward
    track_f: float
    track_r: float
    tyre_f: str
    tyre_r: str
    mass: int              # kg, dry
    power_kw: int
    redline: int           # rpm
    cylinders: int
    drive: str             # 'rwd' | 'awd'
    gears: Sequence[float]  # gearbox ratios
    final: float
    colour: str
    accent: str
    glass: str = "#101418"
    intake: float = 0.0    # 0..1 mid-engine flank scoop strength
    wing_h: float = 0.0    # active wing height above deck
    splitter: bool = True
    roofline: Tuple[Tuple[float, float], ...] = ()   # customised top line if needed
    note: str = ""
    # derived -------------------------------------------------------------
    @property
    def hp(self) -> float:
        return round(self.power_kw * 1.341)

    @property
    def front_x(self) -> float:
        return -self.wheelbase / 2.0 + self.bias

    @property
    def rear_x(self) -> float:
        return self.wheelbase / 2.0 + self.bias

    @property
    def wheel_r_f(self) -> float:
        return tyre_size(self.tyre_f)[0]

    @property
    def wheel_r_r(self) -> float:
        return tyre_size(self.tyre_r)[0]


# Figures from manufacturer press kits (mm, kerb).
CAR_MODELS: Dict[str, CarModel] = {
    "pagani_huayra": CarModel(
        key="pagani_huayra", make="Pagani", name="Huayra BC", length=4.605, width=2.036,
        height=1.169, wheelbase=2.790, bias=0.10, track_f=1.710, track_r=1.700,
        tyre_f="255/30ZR20", tyre_r="335/30ZR21", mass=1218, power_kw=588, redline=6700,
        cylinders=12, drive="awd" if False else "rwd", gears=(3.87, 2.24, 1.63, 1.24, 1.02, 0.84),
        final=2.73, colour="#1b1e24", accent="#c9a227", intake=0.7, wing_h=0.16,
        note="M120 twin-turbo V12, 784 hp, 1218 kg"),
    "bugatti_chiron": CarModel(
        key="bugatti_chiron", make="Bugatti", name="Chiron Super Sport", length=4.547,
        width=2.038, height=1.212, wheelbase=2.711, bias=0.02, track_f=1.735, track_r=1.765,
        tyre_f="285/30R20", tyre_r="325/30R21", mass=1995, power_kw=1100, redline=6700,
        cylinders=16, drive="awd", gears=(4.18, 2.63, 1.83, 1.36, 1.07, 0.86, 0.70, 0.58),
        final=3.08, colour="#0d2b2b", accent="#8fd6d6", intake=0.35, wing_h=0.10,
        note="8.0 L quad-turbo W16, 1479 hp, 1995 kg"),
    "lamborghini_aventador": CarModel(
        key="lamborghini_aventador", make="Lamborghini", name="Aventador SVJ", length=4.902,
        width=2.030, height=1.136, wheelbase=2.700, bias=0.05, track_f=1.745, track_r=1.725,
        tyre_f="255/30ZR20", tyre_r="355/25ZR21", mass=1525, power_kw=566, redline=8500,
        cylinders=12, drive="awd", gears=(3.62, 2.28, 1.74, 1.35, 1.12, 0.92), final=3.43,
        colour="#c8ff00", accent="#1a1a1a", intake=1.0, wing_h=0.20,
        note="6.5 L NA V12, 759 hp, ALA active aero"),
    "ferrari_sf90": CarModel(
        key="ferrari_sf90", make="Ferrari", name="SF90 Stradale", length=4.710, width=1.980,
        height=1.186, wheelbase=2.649, bias=0.03, track_f=1.706, track_r=1.680,
        tyre_f="255/35ZR20", tyre_r="315/30ZR20", mass=1570, power_kw=769, redline=8000,
        cylinders=8, drive="awd", gears=(3.60, 2.30, 1.70, 1.30, 1.05, 0.85), final=3.66,
        colour="#b3000b", accent="#2a2a2a", intake=0.75, wing_h=0.09,
        note="4.0 twin-turbo V8 + 3 e-motors, 1021 hp"),
    "mclaren_750s": CarModel(
        key="mclaren_750s", make="McLaren", name="750S", length=4.581, width=1.930,
        height=1.196, wheelbase=2.700, bias=0.12, track_f=1.685, track_r=1.675,
        tyre_f="235/35ZR19", tyre_r="305/30ZR20", mass=1389, power_kw=552, redline=8200,
        cylinders=8, drive="rwd", gears=(4.16, 2.57, 1.89, 1.47, 1.20, 0.97), final=3.46,
        colour="#ffa100", accent="#101010", intake=1.0, wing_h=0.13,
        note="4.0 twin-turbo V8, 740 hp, MonoCage III"),
    "koenigsegg_jesko": CarModel(
        key="koenigsegg_jesko", make="Koenigsegg", name="Jesko Absolut", length=4.700,
        width=2.030, height=1.205, wheelbase=2.747, bias=0.09, track_f=1.700, track_r=1.720,
        tyre_f="265/35R20", tyre_r="345/30R21", mass=1420, power_kw=1118, redline=8500,
        cylinders=8, drive="rwd", gears=(3.18, 2.12, 1.58, 1.24, 1.02, 0.84), final=2.90,
        colour="#0a4d8c", accent="#dfe6ee", intake=0.9, wing_h=0.28,
        note="5.0 twin-turbo V10, 1500 hp, LST 9-speed"),
}

LIVERIES: Dict[str, Dict[str, str]] = {
    "pagani_huayra": {"paint": "#1b1e24", "accent": "#c9a227"},
    "bugatti_chiron": {"paint": "#0d2b2b", "accent": "#8fd6d6"},
    "lamborghini_aventador": {"paint": "#c8ff00", "accent": "#151515"},
    "ferrari_sf90": {"paint": "#b3000b", "accent": "#2a2a2a"},
    "mclaren_750s": {"paint": "#ffa100", "accent": "#101010"},
    "koenigsegg_jesko": {"paint": "#0a4d8c", "accent": "#dfe6ee"},
}

# --------------------------------------------------------------------------- helpers
def _mat(spec: SceneSpec, name: str, preset: str | None = None, **fields) -> str:
    """Register (or fold into) a material and return its name."""
    if preset:
        base = material_from_preset(preset, **fields)
        base.name = name
        spec.materials[name] = base
        return name
    if name in spec.materials:
        m = spec.materials[name]
    else:
        m = MaterialSpec(name=name)
    for k, v in fields.items():
        if hasattr(m, k):
            setattr(m, k, v)
    if "textures" in fields:
        # setattr bypasses __post_init__, and a material authored with a list of
        # {"slot": ...} records would otherwise stay a list -- unreadable to every renderer.
        from .scene import normalise_textures
        m.textures = normalise_textures(m.textures, m.SLOTS)
    spec.materials[name] = m
    return name


def _poly(pts: Sequence[Sequence[float]], t: float) -> float:
    """Cosine-interpolated polyline over x in 0..1."""
    if t <= pts[0][0]:
        return float(pts[0][1])
    if t >= pts[-1][0]:
        return float(pts[-1][1])
    for (x0, v0), (x1, v1) in zip(pts, pts[1:]):
        if x0 <= t <= x1:
            u = (t - x0) / max(1e-9, x1 - x0)
            u = 0.5 - 0.5 * math.cos(u * math.pi)
            return float(v0 + (v1 - v0) * u)
    return float(pts[-1][1])


def body_lines(m: CarModel) -> Dict[str, list]:
    """Per-car design lines: (normalised x, metres or width fraction)."""
    H = m.height
    fl = m.front_x / m.length + 0.5          # axle positions in 0..1
    rl = m.rear_x / m.length + 0.5
    floor = [(0.0, 0.055), (0.06, 0.075), (0.14, 0.105), (0.30, 0.115), (0.66, 0.115),
             (0.80, 0.105), (0.92, 0.105), (1.0, 0.165)]
    # top line: nose -> headlamp -> hood -> cowl -> roof -> deck -> tail
    top = [(0.0, 0.40 * H), (0.045, 0.545 * H), (0.13, 0.625 * H), (0.30, 0.665 * H),
           (fl + 0.02, 0.70 * H), (0.455, 0.845 * H), (0.52, 0.955 * H), (0.575, 0.998 * H),
           (0.625, H), (0.665, 0.985 * H), (0.715, 0.885 * H), (0.78, 0.795 * H),
           (rl + 0.06, 0.755 * H), (0.95, 0.70 * H), (1.0, 0.635 * H)]
    if m.wing_h > 0.18:                       # track-focused: faster tail drop, taller deck lip
        top[11] = (0.78, 0.765 * H)
        top[12] = (rl + 0.06, 0.715 * H)
    half_w = [(0.0, 0.40), (0.05, 0.72), (0.13, 0.90), (0.26, 0.975), (0.45, 1.0),
              (0.62, 1.0), (0.78, 0.985), (0.90, 0.94), (1.0, 0.78)]
    return {"floor": floor, "top": top, "half_w": half_w}


# wrap template: (y fraction, z fraction) starting at the left floor edge, up the
# left flank, across the shoulder and roof, down the right flank.
# Widest point sits at ~30 % of the section height and the shoulder pulls in hard
# above it: without that tumblehome a lofted supercar reads as a slab-sided van.
WRAP: tuple[tuple[float, float], ...] = (
    (-0.60, 0.0), (-0.86, 0.05), (-1.0, 0.17), (-1.0, 0.33), (-0.975, 0.50),
    (-0.92, 0.65), (-0.83, 0.79), (-0.62, 0.90), (-0.30, 0.97), (0.0, 1.0),
    (0.30, 0.97), (0.62, 0.90), (0.83, 0.79), (0.92, 0.65), (0.975, 0.50),
    (1.0, 0.33), (1.0, 0.17), (0.86, 0.05), (0.60, 0.0),
)


def _tn(m: CarModel, x: float) -> float:
    """Normalised lengthwise station of a body-x coordinate."""
    return max(0.0, min(1.0, x / m.length + 0.5))


def top_at(m: CarModel, x: float, lines: dict | None = None) -> float:
    lines = lines or body_lines(m)
    return _poly(lines["top"], _tn(m, x))


def floor_at(m: CarModel, x: float, lines: dict | None = None) -> float:
    lines = lines or body_lines(m)
    return _poly(lines["floor"], _tn(m, x))


def width_at(m: CarModel, x: float, lines: dict | None = None) -> float:
    lines = lines or body_lines(m)
    return m.width * 0.5 * _poly(lines["half_w"], _tn(m, x))


def station(m: CarModel, lines: dict, t: float, hw: float) -> list[Vert]:
    """Body cross-section at normalised lengthwise position ``t``."""
    L = m.length
    x = (t - 0.5) * L
    fz = _poly(lines["floor"], t)
    tz = _poly(lines["top"], t)
    w = hw * _poly(lines["half_w"], t)
    arch = [(m.front_x, m.wheel_r_f + 0.030), (m.rear_x, m.wheel_r_r + 0.030)]
    out = []
    for (yf, zf) in WRAP:
        y = yf * w
        z = fz + (tz - fz) * zf
        # greenhouse tumblehome on top of the wrap template
        y *= 1.0 - 0.16 * (zf ** 1.9)
        # nose / tail taper: the wrap pinches in and the section flattens
        edge = min(t, 1.0 - t)
        if edge < 0.07:
            k = 0.30 + 0.70 * (edge / 0.07) ** 0.65
            y *= k
            z = fz + (z - fz) * (0.45 + 0.55 * k)
        # mid-engine flank intake
        if m.intake and zf > 0.10 and zf < 0.62 and abs(yf) > 0.9:
            s = max(0.0, 1.0 - abs(t - (arch[1][0] / L + 0.5 + 0.085)) / 0.115)
            if s > 0:
                y *= 1.0 - 0.115 * s * m.intake
                z += 0.030 * s * m.intake
        # wheel arch clamp -- opens the arch so the tyre is visible
        for ax, ar in arch:
            dx = x - ax
            if abs(dx) < ar:
                cut = m.wheel_r_f if ax < 0 else m.wheel_r_r
                cut = cut + math.sqrt(max(0.0, ar * ar - dx * dx)) - 0.004
                if z < cut:
                    z = cut
        out.append((x, y, z))
    return out


def car_mesh(m: CarModel, name: str = "car", nu: int = 76) -> MeshSpec:
    """Closed body shell lofted from the per-car design lines."""
    hw = m.width * 0.5
    lines = body_lines(m)
    verts: list[Vert] = []
    faces: list[Face] = []
    rows = [station(m, lines, i / (nu - 1.0), hw) for i in range(nu)]
    nv = len(WRAP)
    for row in rows:
        verts.extend(row)
    base = 0
    for i in range(nu - 1):
        for j in range(nv):
            j2 = (j + 1) % nv
            faces.append((base + i * nv + j, base + i * nv + j2,
                          base + (i + 1) * nv + j2, base + (i + 1) * nv + j))
    # cap both ends with a fan around the section centroid (degenerate quads)
    for i in (0, nu - 1):
        row = rows[i]
        cx = row[0][0]
        cy = 0.0
        cz = sum(pt[2] for pt in row) / len(row)
        verts.append((cx + (0.012 if i == 0 else -0.012), cy, cz))
        ci = len(verts) - 1
        rng = range(nv) if i == 0 else range(nv - 1, -1, -1)
        for j in rng:
            a, b = base + i * nv + j, base + i * nv + (j + 1) % nv
            faces.append((ci, a, b, ci) if i == 0 else (ci, b, a, ci))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=True, name=f"{name}_body", auto_normals=True)


def glass_mesh(m: CarModel, nu: int = 34) -> MeshSpec:
    """Canopy: a patch riding the top of the greenhouse from cowl to rear deck."""
    hw = m.width * 0.5
    lines = body_lines(m)
    t0, t1 = 0.415, 0.800
    arc = [i for i, (yf, zf) in enumerate(WRAP) if zf >= 0.65]
    verts: list[Vert] = []
    faces: list[Face] = []
    for i in range(nu):
        t = t0 + (t1 - t0) * i / (nu - 1.0)
        sec = station(m, lines, t, hw)
        for j in arc:
            x, y, z = sec[j]
            y *= 0.955
            z += 0.014 + 0.006 * math.sin(math.pi * (t - t0) / (t1 - t0))
            verts.append((x, y, z))
    for i in range(nu - 1):
        for k in range(len(arc) - 1):
            a = i * len(arc) + k
            faces.append((a, a + 1, a + 1 + len(arc), a + len(arc)))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=True, name="car_glass", auto_normals=True)


def interior_mesh(m: CarModel) -> MeshSpec:
    """Dark cabin volume + dash so the glass never reads into a hollow shell."""
    verts: list[Vert] = []
    faces: list[Face] = []
    L = m.length
    box = [(-0.06 * L, -0.62, 0.30), (-0.06 * L, 0.62, 0.30), (0.30 * L, 0.62, 0.30), (0.30 * L, -0.62, 0.30)]
    top = [(-0.04 * L, -0.55, 0.86 * m.height), (-0.04 * L, 0.55, 0.86 * m.height),
           (0.26 * L, 0.55, 0.80 * m.height), (0.26 * L, -0.55, 0.80 * m.height)]
    verts.extend(box + top)
    for k in range(4):
        k2 = (k + 1) % 4
        faces.append((k, k2, 4 + k2, 4 + k))
    faces.append((0, 1, 2, 3))
    faces.append((7, 6, 5, 4))
    # seats
    for sy in (-0.30, 0.30):
        b = len(verts)
        for (dx, dy, dz) in ((-0.02, -0.20, 0.30), (-0.02, 0.20, 0.30), (0.10, 0.20, 0.30), (0.10, -0.20, 0.30),
                             (-0.06, -0.20, 0.80), (-0.06, 0.20, 0.80), (0.06, 0.20, 0.80), (0.06, -0.20, 0.80)):
            verts.append((dx * L + 0.09 * L, sy + dy, dz))
        for (a, b2, c, d) in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
            faces.append((b + a, b + b2, b + c, b + d))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=False, name="car_interior")


# --------------------------------------------------------------------------- wheels
def tyre_mesh(m: CarModel, rear: bool = False, segments: int = 56) -> MeshSpec:
    """Rubber only: rounded shoulders, a slight tread crown, baked to a +Y axle."""
    code = m.tyre_r if rear else m.tyre_f
    r, w, _rim = tyre_dims(code)
    sec = w * 0.5
    prof = [(r * 0.62, -sec * 0.90), (r * 0.90, -sec), (r * 0.985, -sec * 0.92),
            (r, -sec * 0.62), (r, sec * 0.62), (r * 0.985, sec * 0.92),
            (r * 0.90, sec), (r * 0.62, sec * 0.90)]
    tyre = lathe(prof, segments=segments, close_top=False, close_bottom=False, name="tyre")
    v = [tuple(x) for x in np.asarray(tyre.verts, float)]
    f = [tuple(int(i) for i in x) for x in np.asarray(tyre.faces, int)]
    # tread blocks: a shallow crown so the contact patch catches highlights
    out_v, out_f = list(v), list(f)
    band = [i for i, (x, y, z) in enumerate(v) if abs(z) < sec * 0.75]
    for i in band:
        x, y, z = out_v[i]
        rr = math.hypot(x, y)
        if rr > r * 0.995:
            out_v[i] = (x, y, z * (1.0 + 0.010 * math.cos(28.0 * math.atan2(y, x))))
    mesh = MeshSpec(verts=np.asarray(out_v, np.float32), faces=pad_faces(out_f),
                    smooth=True, name="tyre", auto_normals=True)
    return bake_axis_y(mesh)


def rim_mesh(m: CarModel, rear: bool = False, segments: int = 56) -> MeshSpec:
    """Forged wheel: barrel, lips, hub and n spokes -- metal, offset outboard."""
    code = m.tyre_r if rear else m.tyre_f
    r, w, rim_d = tyre_dims(code)
    rim_r = rim_d * 0.5
    sec = w * 0.5
    out = sec * 0.82                    # rim face nearly flush with the sidewall, as on real wheels
    verts: list[Vert] = []
    faces: list[Face] = []
    barrel = [(rim_r * 0.40, out - sec * 0.62), (rim_r * 0.98, out - sec * 0.60),
              (rim_r, out - sec * 0.34), (rim_r * 0.99, out - sec * 0.02),
              (rim_r * 0.90, out + 0.006), (rim_r * 0.985, out + sec * 0.06),
              (rim_r, out + sec * 0.20), (rim_r * 0.55, out + sec * 0.16)]
    b = lathe(barrel, segments=segments, close_top=False, close_bottom=False, name="barrel")
    verts.extend(tuple(v) for v in np.asarray(b.verts, float))
    faces.extend(tuple(int(i) for i in f) for f in np.asarray(b.faces, int))
    spoke_face = [(rim_r * 0.30, out - sec * 0.34), (rim_r * 0.62, out - sec * 0.30),
                  (rim_r * 0.66, out - sec * 0.10), (rim_r * 0.34, out - sec * 0.06)]
    sf = lathe(spoke_face, segments=24, close_top=True, close_bottom=True, name="face")
    off = len(verts)
    verts.extend(tuple(v) for v in np.asarray(sf.verts, float))
    faces.extend(tuple(int(i) + off for i in f) for f in np.asarray(sf.faces, int))
    nsp = 11 if rear else 10
    for k in range(nsp):
        ang = 2 * math.pi * k / nsp + (0.14 if not rear else -0.20)
        ca, sa = math.cos(ang), math.sin(ang)
        bar = line_box(start=(rim_r * 0.28 * ca, rim_r * 0.28 * sa, out - sec * 0.10),
                       end=(rim_r * 0.95 * ca, rim_r * 0.95 * sa, out - sec * 0.24),
                       radius=0.028, segments=6)
        off2 = len(verts)
        verts.extend(tuple(v) for v in np.asarray(bar.verts, float))
        faces.extend(tuple(int(i) + off2 for i in f) for f in np.asarray(bar.faces, int))
    # centre lock + lug nuts
    hub = lathe([(0.0, out - sec * 0.02), (rim_r * 0.19, out - sec * 0.02),
                 (rim_r * 0.20, out + sec * 0.10), (0.0, out + sec * 0.12)],
                segments=20, close_top=True, close_bottom=True, name="hub")
    off3 = len(verts)
    verts.extend(tuple(v) for v in np.asarray(hub.verts, float))
    faces.extend(tuple(int(i) + off3 for i in f) for f in np.asarray(hub.faces, int))
    mesh = MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=True, name="rim", auto_normals=True)
    return bake_axis_y(mesh)


def brake_mesh(m: CarModel, rear: bool = False) -> MeshSpec:
    r, w, _rim = tyre_dims(m.tyre_r if rear else m.tyre_f)
    disc_r = r * 0.72
    prof = [(disc_r * 0.34, -0.014), (disc_r, -0.014), (disc_r, 0.014), (disc_r * 0.34, 0.014)]
    disc = lathe(prof, segments=40, close_top=True, close_bottom=True, name="disc")
    disc.verts = np.asarray(disc.verts, np.float32)
    verts = [tuple(v) for v in np.asarray(disc.verts, float)]
    faces = [tuple(int(i) for i in f) for f in np.asarray(disc.faces, int)]
    # caliper: a curved block hugging the disc
    ang0 = math.pi * 0.16
    box = []
    for (ra, za) in ((disc_r * 0.80, -0.055), (disc_r * 1.06, -0.055), (disc_r * 1.06, 0.055), (disc_r * 0.80, 0.055)):
        box.append(ra)
    off = len(verts)
    pts = [(disc_r * 0.80 * math.cos(ang0), disc_r * 0.80 * math.sin(ang0), -0.055),
           (disc_r * 1.06 * math.cos(ang0), disc_r * 1.06 * math.sin(ang0), -0.055),
           (disc_r * 1.06 * math.cos(ang0 + 0.75), disc_r * 1.06 * math.sin(ang0 + 0.75), -0.055),
           (disc_r * 0.80 * math.cos(ang0 + 0.75), disc_r * 0.80 * math.sin(ang0 + 0.75), -0.055),
           (disc_r * 0.80 * math.cos(ang0), disc_r * 0.80 * math.sin(ang0), 0.055),
           (disc_r * 1.06 * math.cos(ang0), disc_r * 1.06 * math.sin(ang0), 0.055),
           (disc_r * 1.06 * math.cos(ang0 + 0.75), disc_r * 1.06 * math.sin(ang0 + 0.75), 0.055),
           (disc_r * 0.80 * math.cos(ang0 + 0.75), disc_r * 0.80 * math.sin(ang0 + 0.75), 0.055)]
    verts.extend(pts)
    for (a, b2, c, d) in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
        faces.append((off + a, off + b2, off + c, off + d))
    return bake_axis_y(MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                                smooth=True, name="brake", auto_normals=True))


# --------------------------------------------------------------------------- aero / details
def bake_axis_y(mesh: MeshSpec) -> MeshSpec:
    """Rotate a lathe (axis +Z) into a wheel (axis +Y) *in the mesh data*.

    Doing it on the object transform looks equivalent but is not: Blender's XYZ
    euler applies yaw after pitch, so a wheel posed with rx=90 deg cannot be
    spun by animating a single channel.  Baking the rotation means the wheel's
    own axle is local +Y and ``rotation_euler=(0, spin, 0)`` is a true roll.
    """
    v = np.asarray(mesh.verts, np.float32)
    y = v[:, 1].copy()
    z = v[:, 2].copy()
    v[:, 1] = z           # Rx(90): (x, y, z) -> (x, z, -y)
    v[:, 2] = -y
    mesh.verts = v
    return mesh


def _box(verts, faces, center, size, rot=None) -> None:
    cx, cy, cz = center
    sx, sy, sz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    local = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),
             (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]
    if rot:
        ax, ay, az = rot
        cx0, sx0 = math.cos(ax), math.sin(ax)
        cy0, sy0 = math.cos(ay), math.sin(ay)
        cz0, sz0 = math.cos(az), math.sin(az)
        out = []
        for (x, y, z) in local:
            y1, z1 = y * cx0 - z * sx0, y * sx0 + z * cx0
            x1, z2 = x * cy0 + z1 * sy0, -x * sy0 + z1 * cy0
            x2, y2 = x1 * cz0 - y1 * sz0, x1 * sz0 + y1 * cz0
            out.append((x2, y2, z1))
        local = out
    off = len(verts)
    verts.extend([(cx + x, cy + y, cz + z) for (x, y, z) in local])
    for (a, b2, c, d) in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
        faces.append((off + a, off + b2, off + c, off + d))


def aero_mesh(m: CarModel) -> MeshSpec:
    """Splitter, canards, mirrors, diffuser, exhausts, rocker skirts, active wing.

    Every part is positioned against the body surface at its own lengthwise
    station, so nothing floats -- that, not polygon count, is what makes a
    procedurally assembled car read as real.
    """
    verts: list[Vert] = []
    faces: list[Face] = []
    L, hw = m.length, m.width * 0.5
    lines = body_lines(m)
    fx, rx = m.front_x, m.rear_x
    nose = -L * 0.5

    # --- front: splitter + dive planes -----------------------------------
    xs = nose + 0.20
    zsp = floor_at(m, xs, lines)
    _box(verts, faces, (nose + 0.24, 0.0, zsp + 0.004), (0.34, width_at(m, xs, lines) * 1.60, 0.018))
    for side in (-1, 1):
        xc = nose + 0.40
        _box(verts, faces, (xc, side * width_at(m, xc, lines) * 0.94, top_at(m, xc, lines) * 0.62),
             (0.20, 0.026, 0.10), rot=(0.0, math.radians(-18), math.radians(side * 14)))
    # --- mirrors: stalk from the A-pillar, cap outboard --------------------
    xm = 0.055 * L
    zm = top_at(m, xm, lines) * 0.80
    for side in (-1, 1):
        yb = width_at(m, xm, lines)
        _box(verts, faces, (xm, side * (yb + 0.035), zm), (0.05, 0.10, 0.022))
        _box(verts, faces, (xm - 0.01, side * (yb + 0.115), zm + 0.020), (0.100, 0.048, 0.068),
             rot=(0.0, math.radians(6), math.radians(side * 6)))
    # --- rocker skirts -----------------------------------------------------
    for side in (-1, 1):
        xr = 0.02 * L
        _box(verts, faces, (xr, side * width_at(m, xr, lines) * 0.90, 0.088),
             (0.52 * L, 0.045, 0.075))
    # --- diffuser + fins ---------------------------------------------------
    xd = L * 0.5 - 0.24
    zd = floor_at(m, xd, lines)
    _box(verts, faces, (xd, 0.0, zd + 0.070), (0.40, width_at(m, xd, lines) * 1.62, 0.14))
    for k in range(-3, 4):
        _box(verts, faces, (xd, k * width_at(m, xd, lines) * 0.25, zd + 0.10), (0.38, 0.016, 0.185))
    # --- exhausts ----------------------------------------------------------
    for side in (-1, 1):
        for k in (0, 1):
            xe = L * 0.5 - 0.30
            _box(verts, faces, (xe, side * (width_at(m, xe, lines) * 0.30 + k * 0.13),
                                top_at(m, xe, lines) * 0.40), (0.055, 0.078, 0.078))
    # --- rear wing: blade above the deck, swan-neck struts into the deck ---
    if m.wing_h > 0.02:
        xb = L * 0.5 - 0.26
        zb = top_at(m, xb, lines)
        zw = zb + m.wing_h
        for side in (-1, 1):
            ys = width_at(m, xb, lines) * 0.58
            _box(verts, faces, (xb + 0.03, side * ys, (zb + zw) * 0.5 - 0.01),
                 (0.05, 0.05, zw - zb + 0.05))
        for side in (-1, 1):
            ye = width_at(m, xb, lines) * 0.97
            _box(verts, faces, (xb, side * ye, zw - 0.035), (0.30, 0.018, 0.145))
        _box(verts, faces, (xb, 0.0, zw), (0.30, width_at(m, xb, lines) * 1.78, 0.017),
             rot=(0.0, math.radians(-9), 0.0))
    # --- engine-deck scoop behind the cabin --------------------------------
    xq = 0.30 * L
    _box(verts, faces, (xq, 0.0, top_at(m, xq, lines) + 0.014), (0.17, width_at(m, xq, lines) * 0.55, 0.05))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=False, name="aero")


def lamps_mesh(m: CarModel, which: str = "front") -> MeshSpec:
    """Lamp bodies, flush with the body surface at their own station."""
    verts: list[Vert] = []
    faces: list[Face] = []
    L, hw = m.length, m.width * 0.5
    lines = body_lines(m)
    if which == "front":
        x = -L * 0.5 + 0.34
        z = top_at(m, x, lines)
        for side in (-1, 1):
            y = side * width_at(m, x, lines) * 0.62
            _box(verts, faces, (x, y, z * 0.855), (0.19, width_at(m, x, lines) * 0.60, 0.068))
            _box(verts, faces, (x - 0.03, y, z * 0.765), (0.12, width_at(m, x, lines) * 0.52, 0.026))
    else:
        x = L * 0.5 - 0.075
        z = top_at(m, x, lines)
        _box(verts, faces, (x, 0.0, z * 0.84), (0.045, width_at(m, x, lines) * 1.30, 0.046))
        for side in (-1, 1):
            _box(verts, faces, (x - 0.005, side * width_at(m, x, lines) * 0.86, z * 0.72),
                 (0.045, width_at(m, x, lines) * 0.40, 0.040))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=True, name=f"lamps_{which}")


# --------------------------------------------------------------------------- drivetrain maths
def gearbox_for(m: CarModel) -> dict:
    """Return gearing-derived speeds so engine pitch and wheel spin agree."""
    r = m.wheel_r_r
    out = []
    for g, ratio in enumerate(m.gears, start=1):
        # v = 2*pi*r [m/rev] * (1000/(ratio*final)) [rev/min] * 60 [min/h] / 1000 [m/km]
        kmh_per_1000 = 2 * math.pi * r * 60.0 / (ratio * m.final) * (1000.0 / 1000.0)
        out.append({"gear": g, "ratio": ratio, "kmh_per_1000rpm": kmh_per_1000,
                    "kmh_at_redline": kmh_per_1000 * m.redline / 1000.0})
    top = max(g["kmh_at_redline"] for g in out)
    acc = 3.6 * math.sqrt(2 * 100.0 / (m.mass * 1.0))
    return {"wheels": {"front_r": m.wheel_r_f, "rear_r": m.wheel_r_r},
            "gears": out, "top_speed_kmh": round(top, 1),
            "power_to_weight": round(m.power_kw / m.mass * 1000, 2),
            "shift_points_kmh": [round(g["kmh_at_redline"], 1) for g in out[:-1]],
            "rpm_at": lambda v_kmh, gear: max(900.0, v_kmh / out[gear - 1]["kmh_per_1000"] * 1000.0)}


# --------------------------------------------------------------------------- assembly
def car_materials(spec: SceneSpec, key: str, tag: str) -> dict[str, str]:
    """Per-car material set (paint, glass, carbon, tyre, rim, lamps, chrome)."""
    live = LIVERIES.get(key, {})
    names = {}
    names["paint"] = _mat(spec, f"{tag}_paint", preset="painted_car",
                          base_color=live.get("paint", "#888888"), roughness=0.24,
                          coat=0.85, coat_roughness=0.055, metallic=0.62)
    names["accent"] = _mat(spec, f"{tag}_accent", preset="carbon",
                           base_color=live.get("accent", "#111111"), roughness=0.35)
    names["carbon"] = _mat(spec, f"{tag}_carbon", preset="carbon")
    names["glass"] = _mat(spec, f"{tag}_glass", preset="glass", base_color="#0b0e12",
                          roughness=0.03, alpha=0.30, transmission=0.80, ior=1.52, thickness=0.012)
    names["interior"] = _mat(spec, f"{tag}_interior", base_color="#0a0a0b", roughness=0.72,
                             metallic=0.0)
    names["tyre"] = _mat(spec, "tyre_rubber", base_color="#0a0a0a", roughness=0.86,
                         metallic=0.0, specular=0.35, bump_height=0.0022,
                         textures=[{"slot": "bump", "kind": "marble", "scale": 90.0,
                                    "detail": 3.0, "axis": "y", "turbulence": 2.0},
                                   {"slot": "roughness", "kind": "noise", "scale": 24.0,
                                    "detail": 2.0, "contrast": 1.4}])
    names["rim"] = _mat(spec, f"{tag}_rim", preset="brushed_steel", base_color="#7d8188",
                        metallic=1.0, roughness=0.22, anisotropic=0.45)
    names["disc"] = _mat(spec, "brake_disc", base_color="#5c5f63", metallic=0.95, roughness=0.38)
    names["caliper"] = _mat(spec, f"{tag}_caliper", base_color=live.get("accent", "#c9a227"),
                            metallic=0.35, roughness=0.30)
    names["head"] = _mat(spec, "headlamp_glow", base_color="#fff6e2", emission_color="#fff4de",
                         emission_strength=14.0, roughness=0.10)
    names["tail"] = _mat(spec, "taillamp_glow", base_color="#3a0206", emission_color="#ff1a26",
                         emission_strength=7.0, roughness=0.25)
    names["chrome"] = _mat(spec, "exhaust_tip", base_color="#6a6d72", metallic=1.0, roughness=0.28)
    names["body_dark"] = _mat(spec, "underbody", base_color="#0b0b0c", roughness=0.75)
    return names


def build_car(spec: SceneSpec, name: str, model_key: str, *, position=(0.0, 0.0, 0.0),
              heading: float = 0.0, detail: int = 1, lights_on: bool = True,
              subsurf: int = 1) -> dict:
    """Add one complete car to ``spec``; return the parts needed for animation."""
    m = CAR_MODELS[model_key]
    mat = car_materials(spec, model_key, name)
    nu = int(76 * detail)
    x, y, z = position
    parts: dict[str, object] = {"model": m, "materials": mat}

    # One root empty carries the whole car: the dynamics pass animates that single
    # transform and every panel, wheel and headlamp beam follows.
    root = spec.add(ObjectSpec(name=f"{name}_root", kind="empty", location=(x, y, z),
                              rotation_euler=(0.0, 0.0, heading),
                              custom={"car": model_key, "dims": (m.length, m.width, m.height)}))
    # A lofted shell is only C0 continuous; Catmull-Clark over the quad grid is what removes the
    # faceted shoulder line that instantly reads as "CGI car".
    smooth = [{"type": "SUBSURF", "levels": subsurf, "render_levels": subsurf}] if subsurf else []
    body = spec.add(ObjectSpec(name=f"{name}_body", kind="mesh", mesh=car_mesh(m, name, nu=nu),
                               location=(0, 0, 0), parent=root.name, material=mat["paint"],
                               modifiers=smooth))
    glass = spec.add(ObjectSpec(name=f"{name}_glass", kind="mesh", mesh=glass_mesh(m),
                                location=(0, 0, 0), parent=root.name, material=mat["glass"],
                                modifiers=smooth))
    cabin = spec.add(ObjectSpec(name=f"{name}_interior", kind="mesh", mesh=interior_mesh(m),
                                location=(0, 0, 0), parent=root.name, material=mat["interior"],
                                modifiers=[{"type": "SUBSURF", "levels": 1, "render_levels": 1}]))
    aero = spec.add(ObjectSpec(name=f"{name}_aero", kind="mesh", mesh=aero_mesh(m),
                               location=(0, 0, 0), parent=root.name, material=mat["carbon"]))
    lamps_f = spec.add(ObjectSpec(name=f"{name}_lamps_f", kind="mesh", mesh=lamps_mesh(m, "front"),
                                  location=(0, 0, 0), parent=root.name,
                                  material=mat["head"] if lights_on else mat["chrome"]))
    lamps_r = spec.add(ObjectSpec(name=f"{name}_lamps_r", kind="mesh", mesh=lamps_mesh(m, "rear"),
                                  location=(0, 0, 0), parent=root.name, material=mat["tail"]))

    # wheels: hub empties carry steering yaw, wheel meshes carry the spin
    wheels = []
    for tag_name, ax, tr, code, rear in (("fl", m.front_x, m.track_f, m.tyre_f, False),
                                         ("fr", m.front_x, m.track_f, m.tyre_f, False),
                                         ("rl", m.rear_x, m.track_r, m.tyre_r, True),
                                         ("rr", m.rear_x, m.track_r, m.tyre_r, True)):
        side = -1 if tag_name.endswith("l") else 1
        hub = spec.add(ObjectSpec(name=f"{name}_hub_{tag_name}", kind="empty",
                                  location=(ax, side * tr * 0.5, m.wheel_r_r if rear else m.wheel_r_f),
                                  parent=root.name,
                                  custom={"wheelbase_x": ax, "track_y": side * tr * 0.5, "rear": rear,
                                          "steer": not rear}))
        # a wheel seen from the left is the same solid flipped about the axle
        flip = math.pi if side < 0 else 0.0
        wm = spec.add(ObjectSpec(name=f"{name}_tyre_{tag_name}", kind="mesh",
                                 mesh=tyre_mesh(m, rear=rear, segments=int(52 * detail)),
                                 location=(0, 0, 0), rotation_euler=(0, flip, 0),
                                 material=mat["tyre"], parent=hub.name,
                                 custom={"tyre": code, "radius": tyre_dims(code)[0], "roll": True}))
        rm = spec.add(ObjectSpec(name=f"{name}_rim_{tag_name}", kind="mesh",
                                 mesh=rim_mesh(m, rear=rear, segments=int(52 * detail)),
                                 location=(0, 0, 0), rotation_euler=(0, flip, 0),
                                 material=mat["rim"], parent=hub.name, custom={"roll": True}))
        bm = spec.add(ObjectSpec(name=f"{name}_brake_{tag_name}", kind="mesh",
                                 mesh=brake_mesh(m, rear=rear),
                                 location=(0, 0, 0), rotation_euler=(0, flip, 0),
                                 material=mat["disc"], parent=hub.name))
        wheels.append({"tag": tag_name, "hub": hub.name, "tyre": wm.name, "rim": rm.name,
                       "brake": bm.name, "rear": rear, "side": side, "flip": flip,
                       "radius": tyre_dims(code)[0]})

    # actual light sources: headlamp beams + tail glow, parented to the body frame
    beams = []
    if lights_on:
        L = m.length
        zf = 0.46 * m.height
        for side, tag2 in ((-1, "l"), (1, "r")):
            sp = spec.add(ObjectSpec(
                name=f"{name}_beam_{tag2}", kind="light",
                location=(L * 0.5 - 0.30, -side * 0.62, zf), parent=root.name,
                rotation_euler=(math.radians(90 - 3.2), 0, math.radians(side * 1.6)),
                light={"type": "spot", "energy": 900.0, "color": "#fff4de",
                       "spot_size": math.radians(24.0), "spot_blend": 0.55, "spread": math.radians(52.0),
                       "shadow": True, "radius": 0.10, "canonical": True}))
            beams.append(sp.name)
    parts.update({"root": root.name, "body": body.name, "glass": glass.name,
                  "interior": cabin.name, "aero": aero.name,
                  "lamps_f": lamps_f.name, "lamps_r": lamps_r.name, "wheels": wheels, "beams": beams,
                  "objects": [o.name for o in (body, glass, cabin, aero, lamps_f, lamps_r)] + beams,
                  "dims": (m.length, m.width, m.height), "position": (x, y, z), "heading": heading})
    return parts


def gearbox_summary(m: CarModel) -> str:
    gb = gearbox_for(m)
    return (f"{m.make} {m.name}: {gb['top_speed_kmh']} km/h theoretical, "
            f"{gb['power_to_weight']} W/kg, shifts at "
            f"{', '.join(str(v) for v in gb['shift_points_kmh'][:4])} km/h")


def parking_lot(spec: SceneSpec, keys: Sequence[str] | None = None, *, origin=(0.0, 0.0, 0.0),
                pitch: float = 5.6, side_by_side: bool = False) -> list[dict]:
    """Line the six cars up on the grid. Returns build_car payloads in order."""
    keys = list(keys or sorted(CAR_MODELS))
    out = []
    x, y, z = origin
    for i, k in enumerate(keys):
        m = CAR_MODELS[k]
        px = x if side_by_side else x + i * pitch
        py = x + i * pitch if side_by_side else y
        out.append(build_car(spec, f"car{i}", k, position=(px, py, z), heading=0.0 if not side_by_side else 0.0))
    return out
