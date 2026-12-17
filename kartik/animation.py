# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Animation: keyframing, f-curve authoring, drivers, world-transform evaluation and the shot
sequencer.

The evaluator here is *the* source of truth for "where is everything at frame N". Both the
Blender backend (which bakes the same curves into real f-curves so Cycles motion blur works)
and the built-in preview renderer consume :func:`evaluate_transforms`, guaranteeing an agent
sees identical layout in a 240p preview and in the 4K final.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import mathx
from .errors import ValidationError
from .scene import FCurveSpec, KeyframeSpec, ObjectSpec, SceneSpec

__all__ = [
    "keyframe", "animate", "animate_property", "apply_move", "add_driver",
    "evaluate_transforms", "world_matrix", "evaluate_scene_values", "sequencer_at",
    "bake_action", "paths_from_scene", "TIME_PROPERTIES",
]

# Channels an agent can animate with a plain property path.
TIME_PROPERTIES = (
    "location", "location[0]", "location[1]", "location[2]",
    "rotation_euler", "rotation_euler[0]", "rotation_euler[1]", "rotation_euler[2]",
    "scale", "scale[0]", "scale[1]", "scale[2]",
    "lens", "visibility", "material.emission_strength", "light.energy",
    "custom.*",
)


def _obj(scene: SceneSpec, name: str) -> ObjectSpec:
    if not scene.has_object(name):
        raise ValidationError(f"no object named {name!r}", detail=scene.object_names()[:60])
    return scene.object(name)


def _curve(obj: ObjectSpec, path: str, create: bool = True) -> FCurveSpec | None:
    for f in obj.fcurves:
        if f.data_path == path:
            return f
    if not create:
        return None
    f = FCurveSpec(data_path=path)
    obj.fcurves.append(f)
    return f


def keyframe(scene: SceneSpec, object_name: str, frame: float, *, location=None,
             rotation=None, scale=None, lens=None, value: Any = None, path: str | None = None,
             interpolation: str = "bezier", easing: str = "linear") -> dict:
    """Insert keyframes on one or more channels at ``frame`` (the agent's primary tool)."""
    obj = _obj(scene, object_name)
    touched: list[str] = []
    pairs: list[tuple[str, Any]] = []
    if location is not None:
        for i, v in enumerate(mathx.vec3(location)):
            pairs.append((f"location[{i}]", float(v)))
    if rotation is not None:
        for i, v in enumerate(mathx.vec3(rotation)):
            pairs.append((f"rotation_euler[{i}]", float(v)))
    if scale is not None:
        for i, v in enumerate(mathx.vec3(scale, default=1.0)):
            pairs.append((f"scale[{i}]", float(v)))
    if lens is not None:
        pairs.append(("lens", float(lens)))
    if path is not None:
        pairs.append((path, value))
    if not pairs:  # no explicit payload -> key the object's current transform
        for i, v in enumerate(obj.location):
            pairs.append((f"location[{i}]", float(v)))
        for i, v in enumerate(obj.rotation_euler):
            pairs.append((f"rotation_euler[{i}]", float(v)))
        for i, v in enumerate(obj.scale):
            pairs.append((f"scale[{i}]", float(v)))
    for p, v in pairs:
        cur = _curve(obj, p)
        for k in cur.keys:  # replace-at-frame keeps repeated agent edits idempotent
            if abs(k.frame - float(frame)) < 1e-6:
                k.value, k.interpolation, k.easing = v, interpolation, easing
                break
        else:
            cur.keys.append(KeyframeSpec(frame=float(frame), value=v,
                                        interpolation=interpolation, easing=easing))
        cur.keys.sort(key=lambda k: k.frame)
        touched.append(p)
    return {"object": object_name, "frame": float(frame), "channels": touched}


def animate(scene: SceneSpec, object_name: str, path: str, frames: list[float] | range,
            values: list[Any] | np.ndarray, interpolation: str = "bezier",
            extrapolation: str = "hold") -> dict:
    """Bulk author a channel: ``animate(scene,'cube','location[2]',[1,24],[0,3])``."""
    obj = _obj(scene, object_name)
    frames = list(frames)
    values = list(values)
    if len(frames) != len(values):
        raise ValidationError(f"animate: {len(frames)} frames vs {len(values)} values")
    if not frames:
        raise ValidationError("animate: no frames given")
    cur = _curve(obj, path)
    cur.keys = [KeyframeSpec(frame=f, value=v, interpolation=interpolation)
                for f, v in zip(frames, values)]
    cur.extrapolation = extrapolation
    return {"object": object_name, "path": path, "keys": len(frames)}


def animate_property(scene: SceneSpec, object_name: str, path: str, keys: list[dict]) -> dict:
    """``keys`` is ``[{"frame": 1, "value": 0.0, "interpolation": "linear"}, ...]``."""
    obj = _obj(scene, object_name)
    frames, values, interp = [], [], []
    for k in keys:
        frames.append(float(k.get("frame", 0)))
        values.append(k.get("value"))
        interp.append(str(k.get("interpolation", k.get("easing", "bezier"))))
    if any(v is None for v in values):
        raise ValidationError("animate_property: every key needs a 'value'")
    cur = _curve(obj, path)
    cur.keys = [KeyframeSpec(frame=f, value=v, interpolation=i) for f, v, i in zip(frames, values, interp)]
    return {"object": object_name, "path": path, "keys": len(keys)}


def apply_move(scene: SceneSpec, object_name: str, keys: list[dict]) -> dict:
    """Turn :func:`kartik.camera.camera_move` output into f-curves on the camera object."""
    if not keys:
        raise ValidationError("apply_move produced no keyframes")
    obj = _obj(scene, object_name)
    for i in range(3):
        _curve(obj, f"location[{i}]").keys = [
            KeyframeSpec(frame=k["frame"], value=k["location"][i], interpolation="bezier") for k in keys
        ]
        _curve(obj, f"rotation_euler[{i}]").keys = [
            KeyframeSpec(frame=k["frame"], value=k["rotation_euler"][i], interpolation="bezier") for k in keys
        ]
    if any("lens" in k for k in keys):
        _curve(obj, "lens").keys = [KeyframeSpec(frame=k["frame"], value=float(k.get("lens", obj.camera.get("lens", 50.0)))) for k in keys]
    return {"object": object_name, "frames": len(keys),
            "start": keys[0]["frame"], "end": keys[-1]["frame"]}


def add_driver(scene: SceneSpec, object_name: str, path: str, expression: str) -> dict:
    """Attach a procedural driver (a small safe expression over ``t``/``frame``/``self.x``).

    Drivers give the agent audio-reactive / parametric motion without keyframe spam:
    ``location[2] = 0.5 + 0.4 * sin(frame / 12)``.
    """
    from .ai.dsl import compile_expression

    fn = compile_expression(expression)
    obj = _obj(scene, object_name)
    cur = _curve(obj, f"driver:{path}")
    cur.extrapolation = "hold"
    cur.keys = [KeyframeSpec(frame=0.0, value=0.0, interpolation="linear")]
    obj.custom.setdefault("_drivers", {})[path] = expression
    return {"object": object_name, "path": path, "expression": expression}


# --------------------------------------------------------------------------- evaluation

def _base_value(obj: ObjectSpec, path: str, scene=None) -> float:
    if path.startswith("location"):
        i = _index(path, 0)
        return float(obj.location[i])
    if path.startswith("rotation_quaternion"):
        i = _index(path, 0)
        q = obj.quaternion or [1.0, 0.0, 0.0, 0.0]      # Blender order: (w, x, y, z)
        return float(q[i]) if i < len(q) else (1.0 if i == 0 else 0.0)
    if path.startswith("rotation"):
        i = _index(path, 0)
        return float(obj.rotation_euler[i % 3])
    if path.startswith("scale"):
        i = _index(path, 0)
        return float(obj.scale[i % 3])
    if path == "lens":
        return float(obj.camera.get("lens", 50.0))
    if path == "visibility":
        return 1.0 if obj.visible and not obj.hide_render else 0.0
    if path.startswith("light.energy"):
        return float(obj.light.get("energy", 100.0))
    if path.startswith("material."):
        return float(scene_material_value(obj, path.split(".", 1)[1], scene=scene))
    if path.startswith("custom."):
        key = path.split(".", 1)[1]
        return float(obj.custom.get(key, 0.0))
    raise ValidationError(f"cannot animate channel {path!r}", detail=list(TIME_PROPERTIES))


def scene_material_value(obj: ObjectSpec, attr: str, default: float = 0.0, scene=None) -> float:
    """Current value of an animatable material field for ``obj``'s first material slot.

    ``attr`` accepts ``roughness``, ``metallic``, ``emission_strength``, ``ior``, ``alpha``,
    ``transmission``, ``base_color[0..2]``. Without a scene to resolve names against we fall back to
    the default, which is what the standalone channel evaluator does.
    """
    if scene is None or not getattr(obj, "material", None) and not obj.materials:
        return default
    materials = getattr(scene, "materials", {}) or {}
    name = obj.material or (obj.materials[0] if obj.materials else None)
    mat = materials.get(name)
    if mat is None:
        return default
    if attr.startswith("base_color"):
        i = _index(attr, 0)
        return float(mat.base_color[i]) if i < len(mat.base_color) else default
    head = attr.split("[", 1)[0]
    value = getattr(mat, head, None)
    if value is None:
        return default
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _index(path: str, default: int) -> int:
    if "[" in path:
        try:
            return int(path.split("[", 1)[1].rstrip("]"))
        except ValueError:
            return default
    return default


def evaluate_object_channel(obj: ObjectSpec, path: str, frame: float, scene=None) -> float:
    """Evaluate one animated channel for an object at ``frame``."""
    drivers = obj.custom.get("_drivers", {}) if isinstance(obj.custom, dict) else {}
    base = _base_value(obj, path, scene)
    total = base
    animated = False
    for cur in obj.fcurves:
        if cur.data_path == path:
            total = float(cur.evaluate(frame))
            animated = True
        elif cur.data_path == f"driver:{path}" and path in drivers:
            from .ai.dsl import compile_expression, eval_env

            env = eval_env(frame=frame, t=frame / max(1.0, float(getattr(obj, "_fps", 24.0) or 24.0)),
                           base=base, x=base)
            total = total + float(compile_expression(drivers[path])(env))
            animated = True
    for cur in obj.fcurves:
        if cur.data_path.endswith("_add") and cur.data_path[:-4] == path:
            total += float(cur.evaluate(frame))
    return total


def evaluate_transforms(scene: SceneSpec, frame: float, fps: float | None = None) -> dict[str, np.ndarray]:
    """World-space 4x4 matrices for every object at ``frame`` (parents applied)."""
    fps = fps or scene.fps or 24.0
    local: dict[str, np.ndarray] = {}
    animated_lens: dict[str, float] = {}
    for obj in scene.objects:
        obj._fps = fps  # type: ignore[attr-defined]  # drivers use t = frame/fps
        loc = [evaluate_object_channel(obj, f"location[{i}]", frame) for i in range(3)]
        rot = [evaluate_object_channel(obj, f"rotation_euler[{i}]", frame) for i in range(3)]
        scl = [evaluate_object_channel(obj, f"scale[{i}]", frame) for i in range(3)]
        # Quaternion channels win over Euler ones: the physics baker writes quaternions because they
        # interpolate without gimbal lock, and mixing the two would flip an object mid-tumble.
        has_quat_keys = any(c.data_path.startswith("rotation_quaternion") for c in obj.fcurves)
        quat = None
        if has_quat_keys:
            quat = [evaluate_object_channel(obj, f"rotation_quaternion[{i}]", frame) for i in range(4)]
        elif obj.quaternion is not None:
            quat = list(obj.quaternion)
        m = mathx.compose_matrix(loc, rot, scl, quat)
        local[obj.name] = m
        if any(c.data_path == "lens" for c in obj.fcurves):
            animated_lens[obj.name] = evaluate_object_channel(obj, "lens", frame, scene)
    world: dict[str, np.ndarray] = {}

    def resolve(name: str, depth: int = 0) -> np.ndarray:
        if name in world:
            return world[name]
        if depth > 32:
            raise ValidationError(f"parent cycle detected at {name!r}")
        obj = scene.object(name)
        base = local[name]
        if obj.parent:
            base = resolve(obj.parent, depth + 1) @ base
        world[name] = base
        return base

    for obj in scene.objects:
        resolve(obj.name)
    if animated_lens:
        scene.globals.setdefault("_animated_lens", {})[str(int(frame))] = animated_lens
    return world


def world_matrix(scene: SceneSpec, name: str, frame: float) -> np.ndarray:
    return evaluate_transforms(scene, frame)[name]


def evaluate_scene_values(scene: SceneSpec, frame: float) -> dict[str, dict]:
    """Non-transform animated values (lens, energy, visibility) keyed by object name."""
    out: dict[str, dict] = {}
    for obj in scene.objects:
        vals: dict[str, Any] = {}
        for cur in obj.fcurves:
            p = cur.data_path
            if "[" in p and p.split("[")[0] in ("location", "rotation_euler", "scale",
                                                "rotation_quaternion"):
                continue
            if p.startswith("driver:"):
                continue
            vals[p] = evaluate_object_channel(obj, p, frame, scene)
        if vals:
            out[obj.name] = vals
    return out


# --------------------------------------------------------------------------- sequencer

@dataclass
class SequencerState:
    """Which shot is playing at a global frame, with the local in-shot frame for cameras."""

    shot: str | None
    shot_index: int
    local_frame: float
    global_frame: float
    blend: tuple[str, float] | None = None


def sequencer_at(scene: SceneSpec, frame: float) -> SequencerState:
    shots = scene.pipeline.shots
    if not shots:
        return SequencerState(None, -1, float(frame), float(frame))
    cursor = float(scene.frame_start)
    for i, s in enumerate(shots):
        length = max(1, s.frame_end - s.frame_start + 1)
        if cursor <= frame < cursor + length or (i == len(shots) - 1 and frame >= cursor):
            return SequencerState(s.name, i, float(s.frame_start + (frame - cursor)), float(frame))
        cursor += length
    return SequencerState(shots[0].name, 0, float(shots[0].frame_start), float(frame))


def bake_action(scene: SceneSpec, object_name: str, frame_start: int, frame_end: int,
                step: int = 1) -> dict[str, list[tuple[float, float]]]:
    """Sample every animated channel of an object into dense (frame, value) lists.

    Used to (a) verify animation numerically in tests, and (b) feed deterministic transforms to
    the preview renderer and to non-Blender consumers.
    """
    obj = _obj(scene, object_name)
    paths = sorted({c.data_path for c in obj.fcurves})
    out: dict[str, list[tuple[float, float]]] = {}
    for p in paths:
        out[p] = [(float(f), evaluate_object_channel(obj, p, float(f)))
                  for f in range(int(frame_start), int(frame_end) + 1, max(1, int(step)))]
    return out


def paths_from_scene(scene: SceneSpec) -> dict[str, dict[str, list[float]]]:
    """Compact animation summary (per object -> channel -> key frames) for the UI/API."""
    out: dict[str, dict[str, list[float]]] = {}
    for obj in scene.objects:
        if not obj.fcurves:
            continue
        out[obj.name] = {c.data_path: [k.frame for k in c.keys] for c in obj.fcurves}
    return out
