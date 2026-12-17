"""KARTIK AI STUDIO -- full-size helicopters and cinema drones.

The brief treats helicopters as a hard visual requirement, so they are modelled at
published scale rather than as background props: an Airbus H125 is 12.94 m long with
a 10.69 m rotor and a 394 rpmdisc, and that is what is built here.  The rotor is a
separate object spinning at its real nominal speed, which is what makes Cycles'
shutter produce genuine rotor blur -- the single most recognisable cue that an
aerial shot was taken from a real camera ship.

Published dimensional data
--------------------------
Airbus H125 (AS350 B3)  len 12.94 m  rotor D 10.69 m  3 blades  h 3.14 m  394 rpm
Eurocopter EC145 (H145) len 13.60 m  rotor D 11.00 m  4 blades  h 3.96 m  359 rpm, fenestron
MD Helicopters MD500E   len  9.35 m  rotor D  8.13 m  5 blades  h 2.83 m  459 rpm
Robinson R44 Raven II   len 11.94 m  rotor D 10.05 m  2 blades  h 3.28 m  440 rpm
Freefly Alta X (drone)  span  1.22 m  props 0.56 m  8 rotors  ~5 kg
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .geometry import MeshSpec, cube, cylinder, lathe, line_box, loft, pad_faces, torus
from .scene import MaterialSpec, ObjectSpec, SceneSpec
from .vehicles import _mat

VERT = Tuple[float, float, float]


@dataclass(frozen=True)
class HeliModel:
    key: str
    make: str
    name: str
    length: float           # rotors turning
    rotor_d: float          # main rotor diameter
    blades: int
    chord: float            # main blade chord at 0.7R
    height: float
    cabin_w: float
    cabin_h: float
    tail_rotor_d: float
    tail_blades: int
    fenestron: bool
    rpm: float              # main rotor nominal, %N * 100
    tail_rpm: float
    mass_kg: int
    power_kw: int
    gear: str               # 'skid' | 'wheel'
    colour: str
    note: str


HELI_MODELS: Dict[str, HeliModel] = {
    "h125": HeliModel("h125", "Airbus Helicopters", "H125 Écureuil", 12.94, 10.69, 3, 0.46, 3.14,
                      1.62, 1.34, 1.62, 2, False, 394.0, 2130.0, 1126, 732, "skid", "#e8ebee",
                      "The workhorse camera ship: light, agile, huge field of view."),
    "ec145": HeliModel("ec145", "Eurocopter", "EC145 (H145)", 13.60, 11.00, 4, 0.44, 3.96,
                       1.72, 1.48, 1.00, 10, True, 359.0, 2600.0, 1790, 1076, "wheel", "#12314f",
                       "Twin-engine news ship with a shrouded fenestron tail rotor."),
    "md500": HeliModel("md500", "MD Helicopters", "MD500E Defender", 9.35, 8.13, 5, 0.30, 2.83,
                       1.30, 1.16, 1.55, 2, False, 459.0, 2350.0, 635, 317, "wheel", "#f4f5f7",
                       "Five-blade pursuit ship: the fastest small turbine airframe flying."),
    "r44": HeliModel("r44", "Robinson", "R44 Raven II", 11.94, 10.05, 2, 0.53, 3.28,
                     1.40, 1.24, 1.68, 2, False, 440.0, 2350.0, 633, 194, "skid", "#d64a2a",
                     "Two-blade piston ship used for the wide establishing passes."),
}


# --------------------------------------------------------------------------- meshes
def _ring(x: float, w: float, h: float, zc: float = 0.0, n: int = 12, squash: float = 0.72) -> list[VERT]:
    """A rounded-rectangle-ish ring in the YZ plane at station x."""
    pts = []
    for k in range(n):
        a = 2 * math.pi * k / n
        y = w * 0.5 * math.cos(a)
        z = zc + h * 0.5 * math.sin(a)
        # flatten the floor and widen the shoulder the way a cabin actually is
        if math.sin(a) < 0:
            z = zc - h * 0.5 * (abs(math.sin(a)) ** 0.7) * 0.92
            y = y * (1.0 + 0.10 * abs(math.sin(a)))
        else:
            y = y * squash ** (math.sin(a))
        pts.append((x, y, z))
    return pts


def fuselage_mesh(m: HeliModel, nu: int = 40) -> MeshSpec:
    """Nose bubble -> cabin -> taper → tail boom → tail cone, lofted along X."""
    L = m.length
    # station table: (x fraction, cabin width, cabin height, centreline height)
    table = [
        (0.000, 0.34, 0.30, 0.02),
        (0.045, 0.66, 0.62, 0.06),
        (0.110, 0.92, 0.90, 0.10),
        (0.180, 1.00, 1.00, 0.10),
        (0.300, 1.00, 0.98, 0.08),
        (0.400, 0.92, 0.86, 0.02),
        (0.500, 0.62, 0.58, -0.06),
        (0.600, 0.36, 0.34, -0.02),
        (0.760, 0.20, 0.20, 0.06),
        (0.900, 0.15, 0.15, 0.16),
        (1.000, 0.12, 0.13, 0.26),
    ]
    sections = []
    for (xf, wf, hf, zf) in table:
        x = (xf - 0.34) * L
        sections.append(_ring(x, m.cabin_w * wf, m.cabin_h * hf, zf * m.cabin_h, n=14))
    mesh = loft(sections, name=f"{m.key}_fuselage", smooth=True)
    v = np.asarray(mesh.verts, np.float32)
    faces = [tuple(int(i) for i in f if i >= 0) for f in np.asarray(mesh.faces, np.int32)]
    # vertical fin + horizontal stabiliser + tail cone cap
    verts = [tuple(p) for p in v]
    zf = m.cabin_h * 0.30
    xs = (1.0 - 0.34) * L
    fin = [(xs - 1.05, 0.05, zf + 0.10), (xs + 0.10, 0.05, zf + 0.10),
           (xs + 0.30, 0.04, zf + 1.24), (xs - 0.72, 0.04, zf + 1.16)]
    for poly in (fin,):
        off = len(verts)
        for (y, w, z) in poly:
            verts.append((y, w, z))
            verts.append((y, -w, z))
        nn = len(poly)
        for k in range(nn):
            k2 = (k + 1) % nn
            faces.append((off + 2 * k, off + 2 * k2, off + 2 * k2 + 1, off + 2 * k + 1))
    stab_z = zf + 0.86
    for sgn in (-1, 1):
        off = len(verts)
        for (y, w, z) in [(xs - 1.05, sgn * 0.72, stab_z - 0.04), (xs + 0.28, sgn * 0.62, stab_z + 0.02),
                          (xs + 0.28, sgn * 0.62, stab_z + 0.10), (xs - 1.05, sgn * 0.72, stab_z + 0.06)]:
            verts.append((y, w, z))
        faces.append((off, off + 1, off + 2, off + 3))
        faces.append((off + 3, off + 2, off + 1, off))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=True, name=f"{m.key}_fuselage", auto_normals=True)


def canopy_mesh(m: HeliModel) -> MeshSpec:
    """The bubble: front and side glass, offset outboard of the fuselage skin."""
    L = m.length
    sections = []
    for (xf, wf, hf, zf) in ((0.000, 0.355, 0.315, 0.025), (0.050, 0.69, 0.66, 0.07),
                             (0.115, 0.955, 0.945, 0.11), (0.190, 1.02, 1.02, 0.11),
                             (0.300, 1.02, 1.00, 0.09), (0.370, 0.95, 0.90, 0.04)):
        x = (xf - 0.34) * L
        sections.append(_ring(x, m.cabin_w * wf, m.cabin_h * hf, zf * m.cabin_h, n=14))
    rings = [r for r in sections]
    verts: list[VERT] = []
    faces: list[tuple[int, ...]] = []
    for r in rings:
        verts.extend(r)
    n = len(rings[0])
    for i in range(len(rings) - 1):
        for j in range(n):
            j2 = (j + 1) % n
            a, b = i * n + j, i * n + j2
            faces.append((a, b, b + n, a + n))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=True, name=f"{m.key}_canopy", auto_normals=True)


def blade_mesh(m: HeliModel, span: float, chord: float, thick: float, twist: float = -4.0,
               name: str = "blade", root_r: float = 0.55) -> MeshSpec:
    """A rotor blade: tapered, twisted, with a swept tip and a coning droop line."""
    stations = [(0.00, 0.62, 1.15), (0.06, 1.05, 1.00), (0.18, 1.16, 0.92), (0.42, 1.06, 0.80),
                (0.68, 0.92, 0.70), (0.86, 0.78, 0.62), (0.95, 0.62, 0.55), (1.00, 0.30, 0.40)]
    sections = []
    for (uf, cfrac, tfrac) in stations:
        x = root_r + uf * (span - root_r)
        c = chord * cfrac
        t = thick * tfrac
        ang = math.radians(twist * (0.25 + 0.75 * uf))
        cone = math.radians(2.6) * uf * uf           # blades cone upward under load
        z = math.tan(cone) * (x - root_r)
        ring = []
        n = 10
        for k in range(n):
            a = 2 * math.pi * k / n
            y0 = 0.5 * c * math.cos(a)
            z0 = 0.5 * t * math.sin(a) * (1.0 + 0.35 * math.cos(a))   # cambered underside
            y = y0 * math.cos(ang) - z0 * math.sin(ang)
            zz = y0 * math.sin(ang) + z0 * math.cos(ang)
            ring.append((x, y, z + zz))
        sections.append(ring)
    return loft(sections, name=name, smooth=True, caps=True)


def rotor_mesh(m: HeliModel) -> MeshSpec:
    """Hub, swashplate, pitch links and blade grips, built about +Z (spin axis)."""
    verts: list[VERT] = []
    faces: list[tuple[int, ...]] = []
    def add(mesh: MeshSpec, off3=(0.0, 0.0, 0.0)) -> None:
        base = len(verts)
        for v in np.asarray(mesh.verts, float):
            verts.append((float(v[0]) + off3[0], float(v[1]) + off3[1], float(v[2]) + off3[2]))
        for f in np.asarray(mesh.faces, np.int32):
            idx = [int(i) for i in f if i >= 0]
            if len(idx) >= 3:
                faces.append(tuple(base + i for i in idx) + (base + idx[0],) * (4 - len(idx)))
    add(cylinder(0.26, 0.30, segments=20), (0, 0, 0.16))          # rotor hub / spider
    add(cylinder(0.34, 0.10, segments=24), (0, 0, 0.02))          # stationary swashplate
    add(cylinder(0.27, 0.08, segments=24), (0, 0, -0.07))         # rotating swashplate
    add(cylinder(0.10, 0.55, segments=16), (0, 0, -0.30))         # mast
    add(lathe([(0.0, 0.34), (0.30, 0.30), (0.44, 0.16), (0.46, -0.02), (0.20, -0.10), (0.0, -0.12)],
              segments=20, name="fairing"), (0, 0, 0.0))          # rotor head fairing
    R = m.rotor_d * 0.5
    for k in range(m.blades):
        a = 2 * math.pi * k / m.blades
        ca, sa = math.cos(a), math.sin(a)
        # grip + pitch link, then the blade along local +X rotated into place
        bl = blade_mesh(m, R, m.chord, 0.085, twist=-4.0 if k % 2 == 0 else -3.4, name="main_blade")
        base = len(verts)
        for v in np.asarray(bl.verts, float):
            x, y, z = float(v[0]), float(v[1]), float(v[2])
            verts.append((x * ca - y * sa, x * sa + y * ca, z + 0.06))
        for f in np.asarray(bl.faces, np.int32):
            idx = [int(i) for i in f if i >= 0]
            if len(idx) == 4:
                faces.append(tuple(base + i for i in idx))
        link = line_box(start=(0.30 * ca, 0.30 * sa, -0.07), end=(0.78 * ca, 0.78 * sa, 0.10),
                        radius=0.020, segments=5)
        base2 = len(verts)
        verts.extend(tuple(float(x) for x in v) for v in np.asarray(link.verts, float))
        for f in np.asarray(link.faces, np.int32):
            idx = [int(i) for i in f if i >= 0]
            if len(idx) == 4:
                faces.append(tuple(base2 + i for i in idx))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=True, name=f"{m.key}_rotor", auto_normals=True)


def tail_rotor_mesh(m: HeliModel) -> MeshSpec:
    """Tail rotor about +X (it is mounted vertically on the fin)."""
    verts: list[VERT] = []
    faces: list[tuple[int, ...]] = []
    R = m.tail_rotor_d * 0.5
    if m.fenestron:
        ring = torus(R, 0.10, major_segments=40, minor_segments=10)
        base = len(verts)
        verts.extend(tuple(float(x) for x in v) for v in np.asarray(ring.verts, float))
        for f in np.asarray(ring.faces, np.int32):
            idx = [int(i) for i in f if i >= 0]
            if len(idx) == 4:
                faces.append(tuple(base + i for i in idx))
        n = 10
    else:
        n = m.tail_blades
    for k in range(n):
        a = 2 * math.pi * k / n
        ca, sa = math.cos(a), math.sin(a)
        bl = blade_mesh(m, R, 0.16, 0.045, twist=-6.0, name="tail_blade", root_r=0.12)
        base = len(verts)
        for v in np.asarray(bl.verts, float):
            x, y, z = float(v[0]), float(v[1]), float(v[2])       # blade along +X -> spin in YZ
            verts.append((x * 0.6, y * ca - z * sa, y * sa + z * ca))
        for f in np.asarray(bl.faces, np.int32):
            idx = [int(i) for i in f if i >= 0]
            if len(idx) == 4:
                faces.append(tuple(base + i for i in idx))
    hub = cylinder(0.11, 0.30, segments=14)
    base = len(verts)
    for v in np.asarray(hub.verts, float):
        verts.append((float(v[2]), float(v[0]), float(v[1])))
    for f in np.asarray(hub.faces, np.int32):
        idx = [int(i) for i in f if i >= 0]
        if len(idx) == 4:
            faces.append(tuple(base + i for i in idx))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=True, name=f"{m.key}_tail_rotor", auto_normals=True)


def gear_mesh(m: HeliModel) -> MeshSpec:
    verts: list[VERT] = []
    faces: list[tuple[int, ...]] = []

    def add(mesh: MeshSpec) -> None:
        base = len(verts)
        verts.extend(tuple(float(x) for x in v) for v in np.asarray(mesh.verts, float))
        for f in np.asarray(mesh.faces, np.int32):
            idx = [int(i) for i in f if i >= 0]
            if len(idx) == 4:
                faces.append(tuple(base + i for i in idx))

    L, w, h = m.length, m.cabin_w, m.cabin_h
    if m.gear == "skid":
        for side in (-1, 1):
            y = side * (w * 0.62)
            z = -h * 0.62 - 0.62
            add(line_box(start=(-L * 0.16, y, z), end=(L * 0.20, y, z), radius=0.048, segments=8))
            add(line_box(start=(-L * 0.22, y, z + 0.10), end=(-L * 0.16, y, z), radius=0.048, segments=8))
            add(line_box(start=(L * 0.26, y, z + 0.12), end=(L * 0.20, y, z), radius=0.048, segments=8))
            for xb in (-L * 0.10, L * 0.10):
                add(line_box(start=(xb, side * w * 0.36, -h * 0.30), end=(xb - 0.10, y, z),
                             radius=0.045, segments=8))
                add(line_box(start=(xb + 0.34, side * w * 0.34, -h * 0.32), end=(xb + 0.24, y, z),
                             radius=0.045, segments=8))
    else:
        for side in (-1, 1):
            for xb, lean in ((-L * 0.10, -0.10), (L * 0.10, 0.06)):
                top = (xb, side * w * 0.34, -h * 0.30)
                bot = (xb + lean, side * (w * 0.48), -h * 0.62 - 0.20)
                leg = line_box(start=top, end=bot, radius=0.05, segments=6)
                base = len(verts)
                verts.extend(tuple(float(x) for x in v) for v in np.asarray(leg.verts, float))
                for f in np.asarray(leg.faces, np.int32):
                    idx = [int(i) for i in f if i >= 0]
                    if len(idx) == 4:
                        faces.append(tuple(base + i for i in idx))
                wheel = cylinder(0.19, 0.12, segments=18)
                base = len(verts)
                for v in np.asarray(wheel.verts, float):
                    verts.append((bot[0] + float(v[2]), bot[1] + side * 0.06, bot[2] + float(v[0])))
                for f in np.asarray(wheel.faces, np.int32):
                    idx = [int(i) for i in f if i >= 0]
                    if len(idx) == 4:
                        faces.append(tuple(base + i for i in idx))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=True, name=f"{m.key}_gear", auto_normals=True)


def details_mesh(m: HeliModel) -> MeshSpec:
    """Engine cowl, exhausts, antenna, camera pod, steps and the tail-cone strakes."""
    verts: list[VERT] = []
    faces: list[tuple[int, ...]] = []

    def box(center, size, rot=0.0) -> None:
        cx, cy, cz = center
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        local = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                 (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
        if rot:
            cc, ss = math.cos(rot), math.sin(rot)
            local = [(x * cc - y * ss, x * ss + y * cc, z) for (x, y, z) in local]
        off = len(verts)
        verts.extend([(cx + x, cy + y, cz + z) for (x, y, z) in local])
        for (a, b, c, d) in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2),
                             (2, 6, 7, 3), (3, 7, 4, 0)):
            faces.append((off + a, off + b, off + c, off + d))

    L, w, h = m.length, m.cabin_w, m.cabin_h
    box((L * 0.10, 0.0, h * 0.28), (L * 0.20, w * 0.80, h * 0.44))          # engine deck
    box((L * 0.02, 0.0, h * 0.52), (L * 0.10, w * 0.30, 0.16))              # air intake
    for side in (-1, 1):
        box((L * 0.20, side * w * 0.30, h * 0.34), (0.30, 0.20, 0.16))      # exhausts
        box((-L * 0.20, side * w * 0.44, -h * 0.10), (0.10, 0.05, 0.42))    # step plate
    box((L * 0.06, 0.0, h * 0.62), (0.05, 0.05, 0.55))                      # HF antenna
    box((-L * 0.30, 0.0, -h * 0.30), (0.52, 0.46, 0.40))                    # camera gimbal pod
    box((-L * 0.30, 0.0, -h * 0.44), (0.30, 0.30, 0.10))                    # pod lens barrel
    if m.fenestron:
        pass
    else:
        for side in (-1, 1):
            box((L * 0.60, side * 0.10, h * 0.20), (0.30, 0.06, 0.20))      # tail cone strakes
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=False, name=f"{m.key}_details")


def blur_disc_mesh(radius: float, inner: float = 0.12, alpha: float = 0.055,
                   name: str = "disc") -> MeshSpec:
    """The ghost disc a spinning rotor leaves on film, for the frames where the
    shutter is long enough that individual blades stop reading."""
    prof = [(inner, -0.012), (radius, -0.020), (radius, 0.020), (inner, 0.012)]
    mesh = lathe(prof, segments=64, close_top=True, close_bottom=True, name=name)
    mesh.custom = {"disc_alpha": alpha}
    return mesh


# --------------------------------------------------------------------------- assembly
def aircraft_materials(spec: SceneSpec, tag: str, colour: str) -> dict[str, str]:
    n = {}
    n["skin"] = _mat(spec, f"{tag}_skin", base_color=colour, metallic=0.42, roughness=0.30,
                     coat=0.55, coat_roughness=0.10, specular=0.6)
    n["dark"] = _mat(spec, f"{tag}_dark", preset="carbon", base_color="#181a1d", roughness=0.42)
    n["glass"] = _mat(spec, f"{tag}_heli_glass", base_color="#0a1014", metallic=0.2,
                      roughness=0.04, alpha=0.24, transmission=0.86, ior=1.5, thickness=0.02,
                      coat=0.6, coat_roughness=0.03)
    n["blade"] = _mat(spec, f"{tag}_blade", base_color="#1b1d20", metallic=0.30, roughness=0.34,
                      coat=0.35, coat_roughness=0.14)
    n["metal"] = _mat(spec, f"{tag}_heli_metal", preset="brushed_steel", base_color="#8d9298",
                      metallic=1.0, roughness=0.28)
    n["nav_red"] = _mat(spec, "nav_red", base_color="#2a0002", emission_color="#ff1420",
                        emission_strength=6.5)
    n["nav_green"] = _mat(spec, "nav_green", base_color="#00280a", emission_color="#1bff5a",
                          emission_strength=6.5)
    n["strobe"] = _mat(spec, "strobe_white", base_color="#222222", emission_color="#ffffff",
                       emission_strength=30.0)
    n["search"] = _mat(spec, "searchlight_lens", base_color="#ffffff", emission_color="#fff8e8",
                       emission_strength=90.0)
    n["disc"] = _mat(spec, "rotor_disc", base_color="#0c0e10", metallic=0.1, roughness=0.5,
                     alpha=0.055, blend_mode="blend")
    return n


def build_heli(spec: SceneSpec, name: str, model_key: str = "h125", *,
               position=(0.0, 0.0, 0.0), heading: float = 0.0, pitch: float = 0.0,
               roll: float = 0.0, scale: float = 1.0, lights_on: bool = True,
               blur_disc: bool = True) -> dict:
    """Add one complete helicopter. Returns the parts the animation pass drives."""
    m = HELI_MODELS[model_key]
    mat = aircraft_materials(spec, name, m.colour)
    x, y, z = position
    body = spec.add(ObjectSpec(name=f"{name}_fuselage", kind="mesh", mesh=fuselage_mesh(m),
                               location=(x, y, z), rotation_euler=(roll, pitch, heading),
                               scale=(scale,) * 3, material=mat["skin"]))
    canopy = spec.add(ObjectSpec(name=f"{name}_canopy", kind="mesh", mesh=canopy_mesh(m),
                                 location=(x, y, z), rotation_euler=(roll, pitch, heading),
                                 scale=(scale,) * 3, material=mat["glass"]))
    gear = spec.add(ObjectSpec(name=f"{name}_gear", kind="mesh", mesh=gear_mesh(m),
                               location=(x, y, z), rotation_euler=(roll, pitch, heading),
                               scale=(scale,) * 3, material=mat["metal"]))
    det = spec.add(ObjectSpec(name=f"{name}_details", kind="mesh", mesh=details_mesh(m),
                              location=(x, y, z), rotation_euler=(roll, pitch, heading),
                              scale=(scale,) * 3, material=mat["dark"]))
    # rotor mast top, in world space
    hz = z + (m.cabin_h * 0.30 + 0.44) * scale
    rotor = spec.add(ObjectSpec(name=f"{name}_rotor", kind="mesh", mesh=rotor_mesh(m),
                                location=(x - 0.02 * m.length * scale * math.cos(heading),
                                          y - 0.02 * m.length * scale * math.sin(heading), hz),
                                rotation_euler=(0.0, 0.0, heading), scale=(scale,) * 3,
                                material=mat["blade"],
                                custom={"rpm": m.rpm, "spin_axis": "z", "blades": m.blades}))
    tail = spec.add(ObjectSpec(name=f"{name}_tail_rotor", kind="mesh", mesh=tail_rotor_mesh(m),
                               location=(x + (0.66 - 0.34) * m.length * scale * math.cos(heading),
                                         y + (0.66 - 0.34) * m.length * scale * math.sin(heading),
                                         z + (m.cabin_h * 0.30 + m.cabin_h * 0.30) * scale),
                               rotation_euler=(0.0, 0.0, heading), scale=(scale,) * 3,
                               material=mat["blade"], custom={"rpm": m.tail_rpm, "spin_axis": "x"}))
    parts = {"model": m, "body": body.name, "canopy": canopy.name, "gear": gear.name,
             "details": det.name, "rotor": rotor.name, "tail_rotor": tail.name,
             "objects": [body.name, canopy.name, gear.name, det.name, rotor.name, tail.name],
             "materials": mat, "position": (x, y, z), "heading": heading, "rpm": m.rpm,
             "discs": []}
    if blur_disc:
        for tag2, pos, rad, axis in (("main", (rotor.location[0], rotor.location[1], rotor.location[2] + 0.06 * scale),
                                      m.rotor_d * 0.5 * scale, "z"),
                                     ("tail", (tail.location[0], tail.location[1], tail.location[2]),
                                      m.tail_rotor_d * 0.5 * scale, "x")):
            d = blur_disc_mesh(rad)
            rot = (0.0, 0.0, heading) if axis == "z" else (0.0, math.pi / 2, heading)
            parts["discs"].append(spec.add(ObjectSpec(
                name=f"{name}_disc_{tag2}", kind="mesh", mesh=d, location=pos,
                rotation_euler=rot, material=mat["disc"], hide_render=False)).name)
    if lights_on:
        # nav lights at the wingtips of the cabin + a strobe on the fin + searchlight
        for side, mk in ((-1, "nav_red"), (1, "nav_green")):
            p = (x - 0.30 * m.length * scale * math.cos(heading) - side * 0.10 * math.sin(heading),
                 y - 0.30 * m.length * scale * math.sin(heading) + side * 0.10 * math.cos(heading),
                 z - 0.10 * m.cabin_h * scale)
            nmx = cylinder(0.055, 0.06, segments=10)
            spec.add(ObjectSpec(name=f"{name}_nav_{side}", kind="mesh", mesh=nmx, location=p,
                                rotation_euler=(math.pi / 2, 0, heading), material=mat[mk]))
        spec.add(ObjectSpec(name=f"{name}_strobe", kind="mesh",
                            mesh=cylinder(0.09, 0.07, segments=10),
                            location=(x + 0.62 * m.length * scale * math.cos(heading),
                                      y + 0.62 * m.length * scale * math.sin(heading),
                                      z + (m.cabin_h * 0.30 + 1.15) * scale),
                            rotation_euler=(0, 0, heading), material=mat["strobe"]))
        beam = spec.add(ObjectSpec(
            name=f"{name}_searchlight", kind="light",
            location=(x - 0.30 * m.length * scale * math.cos(heading),
                      y - 0.30 * m.length * scale * math.sin(heading), z - 0.42 * m.cabin_h * scale),
            rotation_euler=(math.radians(112.0), 0.0, heading),
            light={"type": "spot", "energy": 42000.0, "color": "#fff6e0",
                   "spot_size": math.radians(16.0), "spot_blend": 0.25,
                   "shadow": True, "radius": 0.16}))
        parts["searchlight"] = beam.name
    return parts


def build_drone(spec: SceneSpec, name: str, *, position=(0.0, 0.0, 0.0), heading: float = 0.0,
                scale: float = 1.0, props: int = 8) -> dict:
    """A Freefly-Alta-X-class multirotor camera platform (visible in a few shots)."""
    mat = aircraft_materials(spec, name, "#22262b")
    arms: list[VERT] = []
    faces: list[tuple[int, ...]] = []
    verts: list[VERT] = []

    def add(mesh: MeshSpec) -> None:
        base = len(verts)
        verts.extend(tuple(float(x) for x in v) for v in np.asarray(mesh.verts, float))
        for f in np.asarray(mesh.faces, np.int32):
            idx = [int(i) for i in f if i >= 0]
            if len(idx) == 4:
                faces.append(tuple(base + i for i in idx))

    add(lathe([(0.0, 0.10), (0.26, 0.09), (0.30, 0.02), (0.28, -0.06), (0.0, -0.08)],
              segments=24, name="drone_body"))
    add(cylinder(0.16, 0.10, segments=16, cap=True))
    R = 0.61
    for k in range(props):
        a = 2 * math.pi * k / props + math.pi / props
        cx, cy = R * math.cos(a), R * math.sin(a)
        add(line_box(start=(0, 0, 0), end=(cx * 0.92, cy * 0.92, 0.02), radius=0.028, segments=6))
        motor = cylinder(0.055, 0.10, segments=12)
        base = len(verts)
        verts.extend((float(v[0]) + cx, float(v[1]) + cy, float(v[2]) + 0.06)
                     for v in np.asarray(motor.verts, float))
        for f in np.asarray(motor.faces, np.int32):
            idx = [int(i) for i in f if i >= 0]
            if len(idx) == 4:
                faces.append(tuple(base + i for i in idx))
    body = spec.add(ObjectSpec(name=f"{name}_drone", kind="mesh",
                               mesh=MeshSpec(verts=np.asarray(verts, np.float32),
                                             faces=pad_faces(faces), smooth=True,
                                             name=f"{name}_drone", auto_normals=True),
                               location=position, rotation_euler=(0, 0, heading),
                               scale=(scale,) * 3, material=mat["dark"]))
    props_names = []
    for k in range(props):
        a = 2 * math.pi * k / props + math.pi / props
        cx, cy = 0.61 * scale * math.cos(a), 0.61 * scale * math.sin(a)
        bl = _prop_mesh(0.28)
        spec.add(ObjectSpec(name=f"{name}_prop{k}", kind="mesh", mesh=bl,
                            location=(position[0] + cx, position[1] + cy, position[2] + 0.11 * scale),
                            rotation_euler=(0, 0, heading), scale=(scale,) * 3,
                            material=mat["blade"], custom={"rpm": 9000.0, "spin_axis": "z"}))
        props_names.append(f"{name}_prop{k}")
    return {"body": body.name, "props": props_names, "objects": [body.name, *props_names],
            "materials": mat}


def _prop_mesh(radius: float) -> MeshSpec:
    verts: list[VERT] = []
    faces: list[tuple[int, ...]] = []
    for k in range(2):
        a = math.pi * k
        ca, sa = math.cos(a), math.sin(a)
        for uf in np.linspace(0.05, 1.0, 8):
            rr = radius * uf
            chord = 0.075 * (1.0 - 0.35 * uf)
            for (dy, dz) in ((-chord, -0.006), (chord, -0.006), (chord, 0.006), (-chord, 0.006)):
                verts.append((rr * ca - dy * sa, rr * sa + dy * ca, dz + 0.02 * uf))
        base = len(verts) - 32
        for j in range(7):
            for c in range(4):
                o = base + j * 4 + c
                faces.append((o, o + 1, o + 5, o + 4) if c < 3 else (o, o + 1, base + 4, base + 3))
    return MeshSpec(verts=np.asarray(verts, np.float32), faces=pad_faces(faces),
                    smooth=True, name="prop", auto_normals=True)
