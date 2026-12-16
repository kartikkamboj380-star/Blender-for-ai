# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""The structured operation log.

``SceneSpec.apply_ops([...])`` runs a list of small, named mutations. This is what the command
API actually executes, and it buys three things:

* **Patch transport** -- an agent can move a scene by sending 6 ops instead of a 40 MB document.
* **Undo/redo** -- every op records an inverse in :mod:`kartik.ai.session`.
* **Auditability** -- the whole production history of a scene is a replayable list.

Format: ``{"op": "<name>", ...fields}`` or the shorthand ``["<name>", {...}]``.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from . import geometry as G
from . import mathx
from .errors import ValidationError
from .scene import MaterialSpec, MeshSpec, ObjectSpec, SceneSpec, TextureSpec

__all__ = ["apply_op", "OP_NAMES", "describe"]

OP_NAMES = (
    "add_object", "remove_object", "rename", "set", "move", "rotate", "scale", "look_at",
    "set_material", "add_material", "set_texture", "add_primitive", "duplicate",
    "hide", "set_visible", "parent", "collection_add", "keyframe", "set_world", "set_render",
    "set_memory", "set_pipeline", "clear", "lights", "camera_add", "bake_geometry",
)


def apply_op(scene: SceneSpec, op: dict | list | tuple) -> Any:
    """Execute one operation -- or a batch of them -- and return a small result payload.

    Three accepted shapes, because agents write all three: ``{"op": ..., ...}``, the compact
    ``("move", {"object": "a", "to": [1,2,3]})`` pair, and a plain list of op dicts. The list form
    used to fall into the pair branch, where spreading the second element overwrote ``"op"`` and the
    batch silently applied only the last operation under the first one's name.
    """
    if isinstance(op, (list, tuple)):
        if not len(op):
            raise ValidationError("empty operation", detail=list(OP_NAMES))
        if isinstance(op[0], str):
            op = {"op": op[0], **(op[1] if len(op) > 1 else {})}
        elif all(isinstance(step, (dict, list, tuple)) for step in op):
            return [apply_op(scene, step) for step in op]
        else:
            raise ValidationError("operation must be a dict, an (name, args) pair, or a list of those",
                                  detail=list(OP_NAMES))
    if isinstance(op, str):
        op = {"op": op}
    name = op.get("op") or op.get("action")
    if not name:
        raise ValidationError("operation needs an 'op' field", detail=list(OP_NAMES))
    fn = OPS.get(str(name))
    if fn is None:
        raise ValidationError(f"unknown operation {name!r}", detail=list(OP_NAMES))
    return fn(scene, op)


def _require(scene: SceneSpec, name: str) -> ObjectSpec:
    if not name:
        raise ValidationError("operation needs an 'object' name")
    return scene.object(name)


def _set_path(obj: ObjectSpec, path: str, value: Any) -> None:
    """Set a dotted/indexed property on an object (``location[1]``, ``light.energy``...)."""
    parts = path.replace("]", "").split(".")
    target: Any = obj
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        if "[" in part:
            key, idx = part.split("[", 1)
            idx = int(idx)
            seq = getattr(target, key, None)
            if seq is None:
                raise ValidationError(f"no attribute {key!r} on object")
            if last:
                seq[idx] = float(value)
                return
            target = seq[idx]
            continue
        if hasattr(target, part):
            if last:
                if isinstance(value, (list, tuple)) and hasattr(getattr(target, part), "__len__"):
                    setattr(target, part, [float(x) for x in value])
                else:
                    setattr(target, part, value)
                return
            target = getattr(target, part)
        elif isinstance(target, dict):
            if last:
                target[part] = value
                return
            target = target.setdefault(part, {})
        else:
            raise ValidationError(f"cannot set {path!r} at segment {part!r}")


# --------------------------------------------------------------------------- operations

def op_add_object(scene: SceneSpec, a: dict) -> dict:
    data = a.get("object") or {k: v for k, v in a.items() if k not in ("op",)}
    prim = data.get("primitive")
    if prim:
        # A misspelt shape used to create an object that existed, reported success, and rendered as
        # nothing -- the geometry is only built at render time, so the agent got no correction at the
        # moment it could still act on it.
        from .geometry import PRIMITIVES
        from .procedural import GENERATORS

        legal = set(PRIMITIVES) | set(GENERATORS) | {"mesh"}
        if str(prim) not in legal:
            raise ValidationError(
                f"unknown primitive {str(prim)!r}",
                detail={"primitives": sorted(set(PRIMITIVES)), "generators": sorted(set(GENERATORS))},
            )
    ob = ObjectSpec.from_dict(data)
    scene.add(ob)
    inline = ob.custom.pop("_inline_material", None)
    if inline:
        scene.add_material(MaterialSpec.from_dict(inline))
    return {"name": ob.name, "kind": ob.kind}


def op_remove_object(scene: SceneSpec, a: dict) -> dict:
    name = a.get("object") or a.get("name")
    return {"removed": scene.remove_object(str(name))}


def op_rename(scene: SceneSpec, a: dict) -> dict:
    ob = _require(scene, a.get("object"))
    old = ob.name
    new = str(a.get("to") or a.get("name"))
    if scene.has_object(new):
        raise ValidationError(f"object {new!r} already exists")
    ob.name = new
    for names in scene.collections.values():
        if old in names:
            names[names.index(old)] = new
    for other in scene.objects:
        if other.parent == old:
            other.parent = new
    if scene.camera == old:
        scene.camera = new
    for shot in scene.pipeline.shots:
        if shot.camera == old:
            shot.camera = new
    return {"renamed": [old, new]}


def op_set(scene: SceneSpec, a: dict) -> dict:
    """Set any object property, or a scene-level path when 'object' is omitted."""
    if a.get("object"):
        ob = _require(scene, a["object"])
        if "path" in a:
            _set_path(ob, str(a["path"]), a.get("value"))
            return {"object": ob.name, "path": a["path"], "value": a.get("value")}
        for k, v in (a.get("properties") or {}).items():
            _set_path(ob, k, v)
        leftovers = []
        for k, v in a.items():
            if k in ("op", "object", "path", "value", "properties"):
                continue
            if hasattr(ob, k):
                setattr(ob, k, v)
            else:
                leftovers.append(k)
        if leftovers:
            # ``object.set box material.roughness=0.2`` used to be a no-op that returned success: the
            # key is not an attribute, and the agent had no way to learn the value never landed.
            raise ValidationError(
                f"object.set: {leftovers[0]!r} is not a property of object {ob.name!r}",
                detail={"properties": sorted(f for f in ObjectSpec.__dataclass_fields__),
                        "hint": ("use material.set / set_texture for material values, "
                                 "or path= with a dotted path")},
            )
        return {"object": ob.name, "set": True}
    target: Any = scene
    path = str(a.get("path") or "")
    if not path:
        raise ValidationError("scene-level 'set' needs a path")
    parts = path.split(".")
    for p in parts[:-1]:
        target = target[int(p)] if p.isdigit() else getattr(target, p, None) or target[p]
    key = parts[-1]
    value = a.get("value")
    if hasattr(target, key):
        setattr(target, key, value)
    elif isinstance(target, dict):
        target[key] = value
    else:
        raise ValidationError(f"cannot set scene path {path!r}")
    return {"path": path, "value": value}


def op_move(scene: SceneSpec, a: dict) -> dict:
    ob = _require(scene, a.get("object"))
    if "to" in a or "location" in a:
        ob.location = [float(x) for x in mathx.vec3(a.get("to", a.get("location")))]
    else:
        delta = mathx.vec3(a.get("delta", a.get("by", [0, 0, 0])))
        ob.location = (np.asarray(ob.location, np.float32) + delta).tolist()
    return {"object": ob.name, "location": ob.location}


def op_rotate(scene: SceneSpec, a: dict) -> dict:
    ob = _require(scene, a.get("object"))
    value = a.get("euler", a.get("to", a.get("rotation")))
    if value is not None:
        v = mathx.vec3(value)
        if a.get("degrees", True):
            v = v * np.float32(math.pi / 180.0)
        ob.rotation_euler = [float(x) for x in v]
    else:
        axis = a.get("axis", [0, 0, 1])
        ang = float(a.get("angle", a.get("by", 0.0)))
        if a.get("degrees", True):
            ang = math.radians(ang)
        m = mathx.compose_matrix(ob.location, ob.rotation_euler, ob.scale)
        m = m @ mathx.mat4_rotate_axis(axis, ang)
        _, _, e = mathx.decompose_matrix(m)
        ob.rotation_euler = [float(x) for x in e]
    return {"object": ob.name, "rotation_euler": [round(math.degrees(x), 3) for x in ob.rotation_euler]}


def op_scale(scene: SceneSpec, a: dict) -> dict:
    ob = _require(scene, a.get("object"))
    v = a.get("to", a.get("scale", a.get("factor", [1, 1, 1])))
    vec = mathx.vec3(v, default=1.0)
    if a.get("uniform") or isinstance(v, (int, float)):
        cur = float(np.mean(ob.scale)) if a.get("relative") else 1.0
        vec = np.full(3, float(v) * (cur or 1.0), np.float32)
    ob.scale = [float(x) for x in vec]
    return {"object": ob.name, "scale": ob.scale}


def op_look_at(scene: SceneSpec, a: dict) -> dict:
    ob = _require(scene, a.get("object"))
    target = a.get("target")
    if isinstance(target, str):
        target = _require(scene, target).location
    m = mathx.mat4_look_at(ob.location, target, a.get("up", [0, 0, 1]))
    _, _, e = mathx.decompose_matrix(m)
    ob.rotation_euler = [float(x) for x in e]
    return {"object": ob.name, "aimed_at": list(target)}


def op_set_material(scene: SceneSpec, a: dict) -> dict:
    ob = _require(scene, a.get("object"))
    mat = a.get("material")
    if isinstance(mat, dict):
        spec = MaterialSpec.from_dict(mat)
        scene.add_material(spec)
        mat = spec.name
    elif isinstance(mat, str) and mat not in scene.materials:
        from .presets import material_preset

        try:
            scene.add_material(material_preset(mat))
        except ValidationError:
            scene.add_material(MaterialSpec(name=mat))
    ob.material = mat
    if a.get("slot") is not None:
        idx = int(a["slot"])
        while len(ob.materials) <= idx:
            ob.materials.append(ob.material or "")
        ob.materials[idx] = mat
    return {"object": ob.name, "material": mat}


def op_add_material(scene: SceneSpec, a: dict) -> dict:
    spec = MaterialSpec.from_dict(a.get("material") or {k: v for k, v in a.items() if k != "op"})
    scene.add_material(spec)
    return {"material": spec.name}


def op_set_texture(scene: SceneSpec, a: dict) -> dict:
    name = a.get("material")
    if not name:
        raise ValidationError("set_texture needs a 'material' name", detail=sorted(scene.materials))
    # ``scene.material()`` auto-creates, which turned a typo into a phantom material that nothing
    # references: the agent believed it had textured an object and the render stayed flat.
    if not scene.has_material(str(name)):
        raise ValidationError(f"no material named {str(name)!r} in this scene",
                              detail={"materials": sorted(scene.materials),
                                      "hint": "add it first with op 'add_material'"})
    mat = scene.material(name)
    slot = str(a.get("slot", "base_color"))
    spec = TextureSpec.from_dict(a.get("texture") or {k: v for k, v in a.items()
                                                     if k not in ("op", "material", "slot")})
    mat.textures[slot] = spec
    return {"material": mat.name, "slot": slot, "kind": spec.kind}


def op_add_primitive(scene: SceneSpec, a: dict) -> dict:
    kind = a.get("primitive") or a.get("kind") or "cube"
    ob = ObjectSpec(name=a.get("name") or f"{kind}_1", kind="mesh", primitive=str(kind),
                    params=dict(a.get("params") or {}), location=a.get("location"),
                    rotation_euler=a.get("rotation_euler"), scale=a.get("scale"))
    if a.get("material"):
        op_set_material(scene, {"object": ob.name, "material": a["material"]}) if scene.has_object(ob.name) else None
        ob.material = str(a["material"])
    if a.get("modifiers"):
        ob.modifiers = list(a["modifiers"])
    scene.add(ob)
    return {"name": ob.name, "primitive": kind, "estimate_tris": G.estimate_tris(kind, ob.params)}


def op_duplicate(scene: SceneSpec, a: dict) -> dict:
    src = _require(scene, a.get("object"))
    count = int(a.get("count", 1))
    created = []
    for i in range(count):
        clone = copy.deepcopy(src)
        base = a.get("name") or f"{src.name}"
        n = 1
        while scene.has_object(f"{base}.{n:03d}"):
            n += 1
        clone.name = f"{base}.{n:03d}"
        off = mathx.vec3(a.get("offset", [1, 0, 0])) * (i + 1)
        clone.location = (np.asarray(src.location, np.float32) + off).tolist()
        scene.add(clone)
        created.append(clone.name)
    return {"created": created}


def op_hide(scene: SceneSpec, a: dict) -> dict:
    ob = _require(scene, a.get("object"))
    ob.hide_render = bool(a.get("value", a.get("hide", True)))
    return {"object": ob.name, "hide_render": ob.hide_render}


def op_set_visible(scene: SceneSpec, a: dict) -> dict:
    ob = _require(scene, a.get("object"))
    ob.visible = bool(a.get("value", True))
    ob.hide_render = not ob.visible
    return {"object": ob.name, "visible": ob.visible}


def op_parent(scene: SceneSpec, a: dict) -> dict:
    ob = _require(scene, a.get("object"))
    parent = a.get("parent")
    if parent and not scene.has_object(parent):
        raise ValidationError(f"unknown parent {parent!r}")
    ob.parent = parent or None
    return {"object": ob.name, "parent": ob.parent}


def op_collection_add(scene: SceneSpec, a: dict) -> dict:
    ob = _require(scene, a.get("object"))
    name = str(a.get("collection", "Scene Collection"))
    ob.collection = name
    lst = scene.collections.setdefault(name, [])
    if ob.name not in lst:
        lst.append(ob.name)
    return {"object": ob.name, "collection": name}


def op_keyframe(scene: SceneSpec, a: dict) -> dict:
    from .animation import keyframe

    return keyframe(scene, a["object"], float(a.get("frame", scene.frame_start)),
                    location=a.get("location"), rotation=a.get("rotation"),
                    scale=a.get("scale"), lens=a.get("lens"), value=a.get("value"),
                    path=a.get("path"), interpolation=a.get("interpolation", "bezier"),
                    easing=a.get("easing", "linear"))


def op_set_world(scene: SceneSpec, a: dict) -> dict:
    from .presets import apply_world

    if a.get("preset"):
        return apply_world(scene, a["preset"], **{k: v for k, v in a.items() if k != "preset"})
    w = a.get("world") or {k: v for k, v in a.items() if k != "op"}
    from .scene import WorldSpec

    scene.world = WorldSpec(**{**scene.world.__dict__, **w})
    return {"world": {k: v for k, v in w.items()}}


def op_set_render(scene: SceneSpec, a: dict) -> dict:
    payload = a.get("render") or {k: v for k, v in a.items() if k != "op"}
    for k, v in payload.items():
        if not hasattr(scene.render, k):
            raise ValidationError(f"unknown render setting {k!r}")
        setattr(scene.render, k, v)
    return {"render": {k: getattr(scene.render, k) for k in payload}}


def op_set_memory(scene: SceneSpec, a: dict) -> dict:
    payload = a.get("memory") or {k: v for k, v in a.items() if k != "op"}
    for k, v in payload.items():
        if not hasattr(scene.memory, k):
            raise ValidationError(f"unknown memory setting {k!r}")
        setattr(scene.memory, k, v)
    return {"memory": dict(payload)}


def op_set_pipeline(scene: SceneSpec, a: dict) -> dict:
    payload = a.get("pipeline") or {k: v for k, v in a.items() if k != "op"}
    for k, v in payload.items():
        if not hasattr(scene.pipeline, k):
            raise ValidationError(f"unknown pipeline setting {k!r}")
        setattr(scene.pipeline, k, v)
    return {"pipeline": dict(payload)}


def op_clear(scene: SceneSpec, a: dict) -> dict:
    kind = a.get("what", "objects")
    if kind == "objects":
        n = len(scene.objects)
        scene.objects = []
        scene.collections = {}
        return {"cleared": n}
    if kind == "materials":
        n = len(scene.materials)
        scene.materials = {}
        return {"cleared": n}
    if kind == "everything":
        scene.objects, scene.materials, scene.collections = [], {}, {}
        return {"cleared": "everything"}
    raise ValidationError(f"cannot clear {kind!r}")


def op_lights(scene: SceneSpec, a: dict) -> dict:
    """Rig helper: instantiate a named lighting preset."""
    from . import lights as L

    fn = {"three_point": L.three_point, "studio": L.studio_rig, "daylight": L.daylight_rig,
          "night": L.night_rig}.get(str(a.get("rig", "three_point")))
    if fn is None:
        raise ValidationError("rig must be three_point|studio|daylight|night")
    objs = fn(**{k: v for k, v in a.items() if k not in ("op", "rig")})
    names = [op_add_object(scene, {"object": o})["name"] for o in objs]
    return {"rig": a.get("rig"), "created": names}


def op_camera_add(scene: SceneSpec, a: dict) -> dict:
    from .camera import framing_for

    name = a.get("name", "camera")
    params = dict(a.get("camera") or {})
    for k in ("lens", "aperture_fstop", "clip_end", "clip_start", "move", "orthographic"):
        if k in a:
            params[k] = a[k]
    target = a.get("aim") or a.get("target")
    if isinstance(target, str):
        target = _require(scene, target).location
    loc = a.get("location")
    rot = a.get("rotation_euler")
    if loc is None and target is not None:
        fr = framing_for(scene, points=[target], lens=params.get("lens", 50.0),
                         resolution=tuple(scene.render.resolution))
        loc, rot = fr["location"], fr["rotation_euler"]
    ob = ObjectSpec(name=name, kind="camera", location=loc or [7.36, -7.36, 4.96],
                    rotation_euler=rot or [1.0, 0.0, 0.64], camera=params)
    scene.add(ob)
    if a.get("active", True) or len(scene.cameras()) == 1:
        scene.camera = ob.name
    if target is not None:
        op_look_at(scene, {"object": ob.name, "target": target})
    return {"name": ob.name, "active": scene.camera == ob.name, "lens": params.get("lens", 50.0)}


def op_add_primitive_geometry(scene: SceneSpec, a: dict) -> dict:
    """Materialise a primitive into an explicit mesh (used when baking/LOD is requested)."""
    ob = _require(scene, a.get("object"))
    mesh = G.make_primitive(ob.primitive or "cube", ob.params)
    ob.mesh = mesh
    ob.primitive = None
    return {"object": ob.name, "verts": mesh.vert_count, "tris": mesh.tri_count}


OPS: dict[str, Any] = {
    "add_object": op_add_object, "object_add": op_add_object,
    "remove_object": op_remove_object, "object_remove": op_remove_object,
    "rename": op_rename, "set": op_set, "move": op_move, "rotate": op_rotate,
    "scale": op_scale, "look_at": op_look_at, "set_material": op_set_material,
    "add_material": op_add_material, "material_add": op_add_material,
    "set_texture": op_set_texture, "add_primitive": op_add_primitive,
    "duplicate": op_duplicate, "hide": op_hide, "set_visible": op_set_visible,
    "parent": op_parent, "collection_add": op_collection_add, "keyframe": op_keyframe,
    "set_world": op_set_world, "world_set": op_set_world, "set_render": op_set_render,
    "render_set": op_set_render, "set_memory": op_set_memory, "set_pipeline": op_set_pipeline,
    "clear": op_clear, "lights": op_lights, "camera_add": op_camera_add,
    "bake_geometry": op_add_primitive_geometry,
}


def describe() -> list[dict]:
    """Machine-readable op catalogue (consumed by ``kas.capabilities()``).

    The argument list is read out of each handler's source rather than declared separately, so the
    catalogue an agent grounds on cannot claim a field the implementation ignores.
    """
    import inspect
    import re as _re

    out, seen = [], {}
    for name in sorted(OPS):
        fn = OPS[name]
        if fn in seen:
            out.append({"op": name, "summary": f"alias of {seen[fn]}", "params": ["alias"],
                        "fields": OP_FIELDS.get(name, [])})
            continue
        doc = (fn.__doc__ or "").strip().splitlines()
        try:
            src = inspect.getsource(fn)
        except (OSError, TypeError):
            src = ""
        fields = sorted(set(_re.findall(r"""a\.get\(\s*["']([\w_]+)["']""", src))
                        | set(_re.findall(r"""a\[\s*["']([\w_]+)["']""", src)))
        fields = [f for f in fields if f not in ("op", "action")]
        OP_FIELDS[name] = fields
        seen[fn] = name
        out.append({"op": name, "summary": doc[0] if doc else "",
                    "params": ["object|name", "scene"], "fields": fields})
    return out


OP_FIELDS: dict[str, list] = {}
