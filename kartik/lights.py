# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Photometric light model, rig presets and the light-solver the preview renderer uses.

Blender/Cycles is the authoritative light solver for final frames; this module exists so that
(a) agents can speak in *photometric* units (lumens, Kelvin, EV) instead of raw watts, and
(b) the built-in preview renderer produces a visually close result without Cycles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import mathx
from .errors import ValidationError
from .mathx import CCT_SWATCHES, blackbody_to_rgb

__all__ = ["normalize_light", "LIGHT_TYPES", "lumens_to_watts", "watts_to_lumens",
           "light_color", "three_point", "studio_rig", "daylight_rig", "night_rig",
           "sun_and_sky", "light_matrix"]

LIGHT_TYPES = ("point", "sun", "spot", "area", "disk", "area_rect", "area_disk")

#: named rigs an agent can request by name through the ``lights`` op / ``kas.lights()``
RIG_NAMES = ("studio", "three_point", "daylight", "night", "sun_and_sky", "product", "dramatic")

# Blender treats light power in watts. These luminous-efficacy conversions let an agent say
# "1200 lm tungsten" and still get a physically sensible key light.
_EFFICACY = {"point": 12.0, "spot": 10.0, "area": 15.0, "sun": 93.0, "disk": 14.0}


def lumens_to_watts(lumens: float, kind: str = "point", kelvin: float = 5600.0) -> float:
    e = _EFFICACY.get(kind, 12.0)
    temp_adj = 1.0 + max(0.0, (kelvin - 5600.0)) / 22000.0
    return float(lumens) / (e * temp_adj)


def watts_to_lumens(watts: float, kind: str = "point", kelvin: float = 5600.0) -> float:
    e = _EFFICACY.get(kind, 12.0)
    temp_adj = 1.0 + max(0.0, (kelvin - 5600.0)) / 22000.0
    return float(watts) * e * temp_adj


def light_color(spec) -> np.ndarray:
    """Resolve a light colour from hex/RGB/temperature (Kelvin wins when given)."""
    if isinstance(spec, dict):
        if spec.get("temperature"):
            return blackbody_to_rgb(float(spec["temperature"]))
        if spec.get("color") is not None:
            return mathx.to_linear_rgb(spec["color"])
    return np.array([1.0, 1.0, 1.0], np.float32)


def normalize_light(d: dict | None) -> dict:
    """Validate/normalise a light description into the canonical dict stored on ObjectSpec.

    Accepts agent-friendly aliases: ``bulb``->point, ``directional``->sun, ``lumens``->watts,
    ``kelvin``->blackbody colour, ``size``->radius by shape.
    """
    d = dict(d or {})
    if d.get("canonical"):
        # Already normalised. ObjectSpec.from_dict normalises on load *and* the backend normalises
        # again at render time, so this function is genuinely called twice on the same dict -- without
        # this guard, colour was converted sRGB->linear twice and sun angles were radians-ified twice,
        # which darkened every round-tripped scene (scene.get -> edit -> scene.set).
        #
        # The shortcut must still coerce a colour that was *authored* as "#rrggbb" while the marker
        # was set: passing the string through made build_light raise, and because the scene builder
        # records per-object failures instead of aborting, the light simply vanished from the render.
        out = dict(d)
        col = out.get("color", out.get("tint"))
        if col is None:
            out["color"] = [1.0, 1.0, 1.0]
        elif isinstance(col, str):
            # a sequence already in the canonical dict is *linear light* -- converting it again is
            # exactly the double conversion this early return exists to prevent, so only the text
            # form (hex / named colour) needs parsing here.
            out["color"] = [float(c) for c in mathx.to_linear_rgb(col)[:3]]
        else:
            out["color"] = [float(c) for c in col[:3]]
        if out.get("energy") is not None:
            out["energy"] = float(out["energy"])
        return out
    kind = str(d.get("type", d.get("kind", d.get("light_type", "point")))).lower()
    aliases = {"directional": "sun", "bulb": "point", "lamp": "point", "rect": "area",
               "rectangle": "area", "panel": "area", "softbox": "area", "ring": "disk",
               "area_rectangle": "area", "area_square": "area", "area_disc": "disk"}
    kind = aliases.get(kind, kind)
    if kind not in LIGHT_TYPES:
        raise ValidationError(f"light.type={kind!r} not one of {list(LIGHT_TYPES)}")
    out: dict = {"type": kind}
    energy = d.get("energy", d.get("intensity", d.get("power", None)))
    if energy is None and d.get("lumens") is not None:
        energy = lumens_to_watts(float(d["lumens"]), kind, float(d.get("temperature", 5600)))
    # ``energy`` above already resolved lumens -> watts; it must be the fallback, not a flat 100,
    # or an agent that wrote lumens got an unrelated default brightness
    fallback = float(energy) if isinstance(energy, (int, float)) else 100.0
    out["energy"] = _number(d, ("energy", "intensity", "power"), "energy", fallback, minimum=0.0)
    if d.get("temperature") is not None:
        kelvin = _number(d, ("temperature", "kelvin"), "temperature", 5600.0,
                         minimum=1000.0, maximum=20000.0)
        out["color"] = blackbody_to_rgb(kelvin).tolist()
        out["temperature"] = kelvin
    elif d.get("color") is not None:
        out["color"] = mathx.to_linear_rgb(d["color"]).tolist()
    else:
        out["color"] = [1.0, 1.0, 1.0]
    size = d.get("size", d.get("radius", d.get("diameter", None)))
    if isinstance(size, (int, float)) and not (math.isfinite(float(size)) and float(size) >= 0.0):
        raise ValidationError(f"light.size must be a finite non-negative number, got {size!r}",
                              path="light.size")
    # authored angles are degrees by convention, but a document may already say radians; ignoring the
    # marker was half of a double conversion (see backends.blender.build_light for the other half)
    _units = str(d.get("angle_units", "deg")).lower()
    _to_rad = (lambda v: float(v)) if _units in ("rad", "radian", "radians") else math.radians
    if kind == "sun":
        out["angle"] = (math.radians(_number(d, ("angle_deg",), "angle_deg", 0.526, minimum=0.0,
                                             maximum=60.0))
                        if d.get("angle_deg") is not None else
                        _to_rad(_number(d, ("angle", "size"), "angle", 0.526, minimum=0.0,
                                        maximum=60.0 if _units not in ("rad", "radian", "radians")
                                        else math.radians(60.0))))
        out["radius"] = float(size) if isinstance(size, (int, float)) else 1.0
    elif kind in ("area",):
        out["size"] = float(size) if isinstance(size, (int, float)) else 0.5
        out["size_y"] = float(d.get("size_y", out["size"]))
        out["shape"] = d.get("shape", "SQUARE" if abs(out["size_y"] - out["size"]) < 1e-6 else "RECTANGLE")
    elif kind in ("disk", "spot"):
        out["size"] = float(size) if isinstance(size, (int, float)) else 0.1
        if d.get("angle_deg") is not None:
            out["spot_size"] = math.radians(_number(d, ("angle_deg",), "angle_deg", 60.0,
                                                    minimum=0.0, maximum=180.0))
        else:
            cone = _number(d, ("spot_size", "cone", "angle"), "spot_size", 60.0, minimum=0.0,
                           maximum=math.pi if _units in ("rad", "radian", "radians") else 180.0)
            out["spot_size"] = _to_rad(cone)
        out["spot_blend"] = float(min(1.0, max(0.0, d.get("spot_blend", d.get("blend", 0.15)))))
    else:
        out["size"] = float(size) if isinstance(size, (int, float)) else 0.25
    out["cutoff"] = math.radians(float(d.get("cutoff", 45.0))) if kind == "spot" else 0.0
    out["shadow_softness"] = float(d.get("shadow_softness", 0.0))
    out["use_shadow"] = bool(d.get("use_shadow", True))
    # The area falloff cone, in the document's own angle units (see _to_rad above): authored degrees,
    # canonical radians, exactly like spot_size. It defaults to 180 degrees because that is Blender's
    # "emit in every direction" lantern; the datablock itself only accepts [1 deg, 90 deg], which
    # backends.blender.build_light clamps to.
    _rad = _units in ("rad", "radian", "radians")
    out["spread"] = _to_rad(_number(d, ("spread",), "spread",
                                    math.pi if _rad else 180.0,
                                    minimum=0.0,
                                    maximum=math.pi if _rad else 180.0))
    out["max_distance"] = float(d.get("max_distance", 0.0))
    out["nodes"] = d.get("nodes", {})
    out["angle_units"] = "rad"
    # Everything above converts *authored* units (sRGB colour, degrees) into the canonical storage
    # units (linear, radians). Stamp the result so a second pass is a no-op instead of a double
    # conversion -- see the early return at the top of this function.
    out["canonical"] = True
    return out


def light_matrix(lights: list, transforms: dict[str, np.ndarray]) -> dict:
    """Flatten lights into world-space arrays for vectorised preview shading.

    Returns sun directions/energies, point/area positions and spot cones as numpy arrays --
    one allocation, so a 40-light scene costs nothing per shading pass.
    """
    sun_dirs, sun_col, point_pos, point_col, spot_dir, spot_angle = [], [], [], [], [], []
    for ob in lights:
        m = transforms.get(ob.name, np.eye(4, dtype=np.float32))
        pos = m[:3, 3].astype(np.float32)
        rot = m[:3, :3].astype(np.float32)
        col = light_color(ob.light) * float(ob.light.get("energy", 100.0))
        t = ob.light["type"]
        if t == "sun":
            d = rot @ np.array([0.0, 0.0, 1.0], np.float32)
            sun_dirs.append(-mathx.safe_normalize(d))
            # Blender's sun strength is already irradiance (W/m^2) on the receiver plane, so the
            # preview uses it unscaled -- an arbitrary factor here would decouple preview exposure
            # from Cycles exposure and make look-dev judgements meaningless.
            sun_col.append(col)
        elif t == "spot":
            d = -rot[2]
            spot_dir.append(mathx.safe_normalize(d))
            spot_angle.append(float(ob.light.get("spot_size", 1.0)))
            point_pos.append(pos)
            point_col.append(col)
        else:
            point_pos.append(pos)
            point_col.append(col)
    # point/area/spot strength is *power* (W); radiant intensity is P/(4*pi) cd, so the packed
    # colour is candela and the shader only has to divide by distance squared.
    point_col = [c / (4.0 * math.pi) for c in point_col]
    n = len(point_pos)
    return {
        "sun_dirs": np.array(sun_dirs, np.float32) if sun_dirs else np.zeros((0, 3), np.float32),
        "sun_color": np.array(sun_col, np.float32) if sun_col else np.zeros((0, 3), np.float32),
        "point_pos": np.array(point_pos, np.float32) if point_pos else np.zeros((0, 3), np.float32),
        "point_color": np.array(point_col, np.float32) if point_col else np.zeros((0, 3), np.float32),
        "spot_dir": np.array(spot_dir, np.float32) if spot_dir else np.zeros((0, 3), np.float32),
        "spot_angle": np.array(spot_angle, np.float32) if spot_angle else np.zeros(0, np.float32),
        "count": n + len(sun_dirs),
    }


# --------------------------------------------------------------------------- rigs

def three_point(intensity: float = 1.0, distance: float = 4.0, subject=(0, 0, 1.0),
                key_temperature: float = 5600.0, fill_temperature: float = 4800.0) -> list[dict]:
    """Classic three-point rig as scene-document object dicts (agent-callable)."""
    sx, sy, sz = subject
    return [
        {"name": "key", "kind": "light", "location": [sx + distance * 0.8, sy - distance * 0.8, sz + distance * 0.7],
         "material": None,
         "light": {"type": "area", "size": 1.2, "energy": 260 * intensity, "temperature": key_temperature},
         "camera_aim": list(subject)},
        {"name": "fill", "kind": "light", "location": [sx - distance * 0.9, sy - distance * 0.7, sz + distance * 0.35],
         "light": {"type": "area", "size": 2.0, "energy": 90 * intensity, "temperature": fill_temperature}},
        {"name": "back", "kind": "light", "location": [sx - distance * 0.2, sy + distance * 1.0, sz + distance * 0.9],
         "light": {"type": "spot", "size": 0.3, "energy": 320 * intensity, "temperature": 6500.0,
                   "spot_size": 55.0}},
    ]


def studio_rig(intensity: float = 1.0, subject=(0, 0, 1.0), cyclorama: bool = True) -> list[dict]:
    """Product/portrait studio: three-point plus soft top wrap and a backdrop if requested."""
    objs = three_point(intensity, subject=subject)
    objs.append({"name": "top_wrap", "kind": "light",
                 "location": [subject[0], subject[1], subject[2] + 3.6],
                 "light": {"type": "area", "size": 3.0, "energy": 55 * intensity, "temperature": 5200}})
    if cyclorama:
        objs.append({"name": "backdrop", "kind": "mesh", "primitive": "plane",
                     "params": {"size": 14.0}, "location": [subject[0], subject[1] + 3.2, subject[2] - 0.9],
                     "rotation_euler": [math.radians(89.5), 0, 0], "material": "plaster"})
    return objs


def daylight_rig(sun_elevation_deg: float = 42.0, sun_rotation_deg: float = 135.0,
                 intensity: float = 3.2, sky: bool = True) -> list[dict]:
    """Exterior sun + optional Nishita sky (mapped onto Blender's Sky Texture node)."""
    el, rot = math.radians(sun_elevation_deg), math.radians(sun_rotation_deg)
    d = np.array([math.cos(el) * math.cos(rot), math.cos(el) * math.sin(rot), math.sin(el)], np.float32)
    # d points *at* the sun, so the lamp belongs on that side of the scene and its beam (-Z, and the
    # direction light travels) is -d. Mirroring the position put the sun 11.8 m underground at 80 deg
    # elevation while the beam stayed correct -- shadows, DOF and any re-aiming then came from below.
    pos = d * 12.0
    objs = [{"name": "sun", "kind": "light", "location": pos.tolist(),
             "light": {"type": "sun", "energy": 4.5 * intensity, "angle": 0.526, "temperature": 5700.0},
             "rotation_euler": _dir_to_euler(-d)}]
    if sky:
        objs.append({"name": "sky_fill", "kind": "light", "location": [0, 0, 6.0],
                     "light": {"type": "area", "size": 10.0, "energy": 40 * intensity, "temperature": 9000.0}})
    return objs


def night_rig(intensity: float = 1.0, moon_elevation_deg: float = 35.0, practicals: int = 3) -> list[dict]:
    """Moon key + warm practical lights for cinematic night exteriors."""
    objs = daylight_rig(moon_elevation_deg, 220.0, intensity * 0.12, sky=False)
    objs[0]["name"] = "moon"
    objs[0]["light"]["temperature"] = 12000.0
    objs[0]["light"]["energy"] = 0.35 * intensity
    for i in range(max(0, practicals)):
        a = i / max(1, practicals) * 2 * math.pi
        objs.append({"name": f"practical_{i + 1}", "kind": "light",
                     "location": [math.cos(a) * 2.4, math.sin(a) * 2.4, 1.6],
                     "light": {"type": "point", "energy": 18 * intensity, "size": 0.08, "temperature": 2700.0}})
    return objs


def sun_and_sky(elevation_deg: float = 20.0, rotation_deg: float = 120.0) -> dict:
    """World document entry pairing a Nishita sky with a matching sun lamp."""
    return {
        "sky": {
            "kind": "nishita",
            "sun_elevation": elevation_deg,
            "sun_rotation": rotation_deg,
            "air_density": 1.0,
            "dust_density": 2.0,
            "ozone_density": 1.0,
            "sun_intensity": 0.2,
            "sun_disc": True,
        },
        "strength": 1.0,
    }


def _number(d: dict, keys: tuple[str, ...], label: str, default: float | None,
           *, minimum: float | None = None, maximum: float | None = None) -> float:
    """Read one numeric light field, naming it when it is wrong.

    Silently clamping ``energy: -5`` to zero turned a typo into a light that renders nothing and
    reports success -- the worst failure mode for an agent, which then has no error to act on. NaN and
    inf are rejected for the same reason: they survive into Cycles as garbage.
    """
    value = next((d[k] for k in keys if d.get(k) is not None), default)
    if value is None:
        raise ValidationError(f"light.{label} is required", path=f"light.{label}")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"light.{label}={value!r} is not a number", path=f"light.{label}",
                              detail=[str(k) for k in keys]) from None
    if not math.isfinite(out):
        raise ValidationError(f"light.{label}={out!r} is not finite", path=f"light.{label}")
    if minimum is not None and out < minimum:
        raise ValidationError(f"light.{label} must be >= {minimum}, got {out}", path=f"light.{label}")
    if maximum is not None and out > maximum:
        raise ValidationError(f"light.{label} must be <= {maximum}, got {out}", path=f"light.{label}")
    return out


def _dir_to_euler(d) -> list[float]:
    """Euler angles that orient an object's -Z along direction *d* (Blender camera convention).

    Negating the look-at target here inverted every rig that aims by direction: a sun at 80 degrees
    elevation ended up shining at the sky instead of at the ground. ``mathx.mat4_look_at`` already
    points -Z at its target (that is what ``ops.look_at`` and ``camera`` rely on), so the target is
    the direction itself.
    """
    d = np.asarray(d, np.float32)
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return [0.0, 0.0, 0.0]
    d = d / n
    # look-at degenerates when the aim is parallel to the up axis (a zenith sun, a straight-down spot)
    up = (0.0, 1.0, 0.0) if abs(float(d[2])) > 0.999 else (0.0, 0.0, 1.0)
    m = mathx.mat4_look_at(np.zeros(3, np.float32), d, up)
    _, _, e = mathx.decompose_matrix(m)
    return [float(x) for x in e]
