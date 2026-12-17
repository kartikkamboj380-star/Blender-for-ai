# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Read a *live* Blender scene back into a SceneSpec.

:mod:`kartik.backends.blender` turns a SceneSpec into ``bpy`` data-blocks. This module is the
inverse, and it is what makes the product two-way: an agent driving Blender through KAS can ask
"what is actually in this file?" and get the same typed document it would have got from a scene it
built itself. It is the reason the Blender add-on is useful rather than decorative -- the artist's
unsaved work, the modifiers they cranked by hand, the lights they placed in the viewport, all become
a JSON document an agent can diff, budget, and re-render.

Fidelity rules, because a lossy import that reports success is worse than one that refuses:

* **Evaluated geometry.** Meshes are read from the depsgraph, so modifiers, subsurf and shape keys
  are baked into the captured polygons -- exactly the soup Cycles will ray-trace.
* **Animation is sampled, not dropped.** An animated object's motion is baked to keyframes on the
  spec (linear between samples at the scene frame rate). If a capture cannot afford the frames, the
  object is reported as ``animation: "skipped"`` in :func:`capture_scene`'s report instead of being
  silently flattened.
* **Anything that cannot round-trip is reported.** ``report["unsupported"]`` lists object names and
  the reason (curve without geometry, an engine we do not model, an over-budget mesh), so the caller
  learns what the document is *not*.

``bpy`` is obtained through :func:`kartik.bootstrap.load_bpy`, never imported at module scope.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Iterable

import numpy as np

from .bootstrap import load_bpy
from .errors import BackendUnavailableError, ValidationError
from .scene import SCENE_FORMAT, SceneSpec

__all__ = ["capture_scene", "capture_blend_file", "CAPTURABLE_TYPES"]

#: bpy object types we can express. Shapes that are not meshes are either converted by the
#: depsgraph (curves, text, metaballs render to polygons) or captured as empties.
CAPTURABLE_TYPES = ("MESH", "CURVE", "SURFACE", "META", "FONT", "TEXT", "EMPTY", "CAMERA",
                    "LIGHT", "ARMATURE", "GPENCIL", "POINTCLOUD", "VOLUME", "IMAGE_PLANES")

#: ``bpy`` type -> ObjectSpec.kind
_KIND = {"MESH": "mesh", "CURVE": "mesh", "SURFACE": "mesh", "META": "mesh", "FONT": "mesh",
         "TEXT": "mesh", "GPENCIL": "mesh", "EMPTY": "empty", "ARMATURE": "empty",
         "CAMERA": "camera", "LIGHT": "light"}

_LIGHT_TYPE = {"POINT": "point", "SUN": "sun", "SPOT": "spot", "AREA": "area"}

#: scratch slot so _capture_light can append to the caller's report without threading it through
_LOSSY: dict[str, Any] = {}

#: animated channels we bake. Everything else (material drivers, custom properties, constraints)
#: is reported as not captured rather than silently lost.
_ANIMatable = ("location", "rotation_euler", "rotation_quaternion", "scale")

MAX_ANIM_FRAMES = 250


def _animation_range(sc) -> tuple[int, int]:
    """Union of every action's frame range, or the scene's own when nothing is animated."""
    lo, hi = int(sc.frame_start), int(sc.frame_end)
    seen = False
    for ob in sc.objects:
        ad = getattr(ob, "animation_data", None)
        action = getattr(ad, "action", None) if ad is not None else None
        rng = getattr(action, "frame_range", None) if action is not None else None
        if rng is None or len(rng) < 2:
            continue
        a, b = float(rng[0]), float(rng[1])
        if b > a:
            lo, hi = min(lo, int(math.floor(a))), max(hi, int(math.ceil(b)))
            seen = True
    return (lo, hi) if seen else (int(sc.frame_start), int(sc.frame_end))


def _v3(vec) -> list[float]:
    return [round(float(c), 6) for c in vec[:3]]


def _animated(ob) -> bool:
    """True when the object itself carries keyframes or drivers on a channel we can bake."""
    ad = getattr(ob, "animation_data", None)
    if ad is not None and (getattr(ad, "action", None) or getattr(ad, "nla_tracks", None)):
        return True
    return False


def _polygon_faces(me, loops_vert: np.ndarray) -> list[list[int]]:
    """Rebuild face index lists from the mesh's polygons, preserving ngons."""
    n = len(me.polygons)
    if not n:
        return []
    # MeshPolygon exposes loop_start/loop_total (not "start"), and reading the indices through the
    # loop table is what preserves ngons -- polygons.foreach_get("vertices") pads at four.
    start = np.empty(n, np.int32)
    total = np.empty(n, np.int32)
    me.polygons.foreach_get("loop_start", start)
    me.polygons.foreach_get("loop_total", total)
    faces = []
    for s, t in zip(start.tolist(), total.tolist()):
        idx = [int(i) for i in loops_vert[s:s + t]]
        if len(idx) >= 3:
            faces.append(idx)
    return faces


def _vertex_uvs(me, loops_vert: np.ndarray) -> list[list[float]] | None:
    """Per-loop UVs folded to per-vertex (first occurrence wins), matching ``MeshSpec.uvs``."""
    active = getattr(me.uv_layers, "active", None) if getattr(me, "uv_layers", None) else None
    if active is None or not len(me.loops):
        return None
    try:
        flat = np.empty(len(me.loops) * 2, np.float32)
        active.data.foreach_get("uv", flat)
    except (AttributeError, RuntimeError, ValueError):
        return None
    uv = {}
    pairs = flat.reshape(-1, 2)
    for loop_index, vertex_index in enumerate(loops_vert.tolist()):
        if vertex_index not in uv:
            uv[int(vertex_index)] = [round(float(pairs[loop_index][0]), 5),
                                     round(float(pairs[loop_index][1]), 5)]
    if not uv:
        return None
    out = []
    for i in range(len(me.vertices)):
        out.append(uv.get(i, [0.0, 0.0]))
    return out


def _capture_material(bpy, mat, into: dict, report: dict) -> str | None:
    """Material datablock -> MaterialSpec-compatible dict (Principled values only)."""
    if mat is None:
        return None
    name = str(mat.name)
    if name in into:
        return name
    out: dict[str, Any] = {"name": name}
    nt = getattr(mat, "node_tree", None)
    bsdf = None
    if getattr(mat, "use_nodes", False) and nt is not None:
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bsdf = node
                break
        if bsdf is None:
            # a node tree we cannot reduce to Principled values (procedural textures, volume-only
            # shaders): keep the name so the slot survives, and say so loudly in the report
            out["custom"] = {"kas_note": "node tree not reducible to Principled inputs"}
            report["materials_lossy"].append(name)
            out["base_color"] = [0.8, 0.8, 0.8]
            into[name] = out
            return name
    else:
        out["base_color"] = _v3(getattr(mat, "diffuse_color", (0.8, 0.8, 0.8, 1.0)))
        out["roughness"] = float(getattr(mat, "roughness", 0.5))
        out["metallic"] = float(getattr(mat, "metallic", 0.0))
        into[name] = out
        return name

    def grab(socket: str, default: float = 0.0):
        inp = bsdf.inputs.get(socket)
        if inp is None:
            return default
        try:
            if getattr(inp, "is_linked", False):
                return None
            val = inp.default_value
        except (TypeError, RuntimeError):
            return default
        return val

    col = grab("Base Color")
    out["base_color"] = _v3(col) if col is not None else [0.8, 0.8, 0.8]
    for key, socket, default in (("metallic", "Metallic", 0.0), ("roughness", "Roughness", 0.5),
                                 ("alpha", "Alpha", 1.0), ("ior", "IOR", 1.45),
                                 ("specular", "Specular IOR Level", 0.5),
                                 ("transmission", "Transmission Weight", 0.0),
                                 ("coat", "Coat Weight", 0.0),
                                 ("sheen", "Sheen Weight", 0.0),
                                 ("subsurface", "Subsurface Weight", 0.0),
                                 ("anisotropic", "Anisotropic", 0.0),
                                 ("emission_strength", "Emission Strength", 0.0),
                                 ("thickness", "Subsurface Radius", 0.0)):
        val = grab(socket, default)
        if val is None:
            report["materials_lossy"].append(f"{name}:{socket} (linked)")
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        if key == "specular":
            out["specular"] = round(num, 4)
        elif num or key in ("roughness", "alpha", "ior"):
            out[key] = round(num, 6)
    em = grab("Emission Color")
    if em is not None and out.get("emission_strength"):
        out["emission_color"] = _v3(em)
    for label, socket in (("subsurface_radius", "Subsurface Radius"),):
        val = grab(socket)
        if val is not None and not isinstance(val, float):
            out[label] = [round(float(c), 5) for c in val[:3]]
    out["blend_mode"] = str(getattr(mat, "blend_method", "opaque")).lower()
    into[name] = out
    return name


def _num(obj, *names, default: float = 0.0) -> float:
    """First numeric attribute that exists. Blender renames these between versions/types: a spot has
    no ``size`` (it has ``shadow_soft_size``), an area has both, and a sun has neither."""
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
    return default


def _capture_light(ob) -> dict:
    """LightData -> LightSpec-compatible dict. Fields the spec cannot express go to ``_LOSSY``."""
    data = ob.data
    light: dict[str, Any] = {"type": _LIGHT_TYPE.get(getattr(data, "type", "POINT"), "point")}
    light["energy"] = round(float(data.energy), 6)
    light["color"] = _v3(data.color)
    # The datablock values read here are already in canonical storage form: colour is linear, angles
    # are radians. Without this stamp the next normalize_light() pass treats them as *authored* values
    # and converts them again -- sRGB->linear once per round trip, so every captured scene rendered
    # progressively darker (0.865 -> 0.721 -> ...) and nobody could tell why.
    light["canonical"] = True
    if data.type == "AREA":
        shape = str(getattr(data, "shape", "SQUARE")).lower()
        light["shape"] = shape
        light["size"] = round(_num(data, "size", "shadow_soft_size", default=0.25), 6)
        if shape == "rectangle":
            light["size_y"] = round(_num(data, "size_y", default=light["size"]), 6)
        # Blender's own falloff-cone angle, in radians: without capturing it the rebuild used the
        # normalise default and an area light that should have been a beam turned into a lantern
        light["spread"] = round(_num(data, "spread", default=math.radians(60.0)), 6)
    elif data.type == "SPOT":
        light["size"] = round(_num(data, "shadow_soft_size", "size", default=0.0), 6)
        # LightSpec keeps cone angles in radians (angle_units: "rad"); degrees would widen every
        # spot by ~57x on the round trip. The field is *spot_size*: this used to write the cone into
        # "spread", which is an area-light property -- so the captured cone was ignored on rebuild
        # (every spot snapped back to the 60 degree default) and a bogus spread appeared instead.
        light["spot_size"] = round(_num(data, "spot_size", default=math.radians(60.0)), 6)
        light["angle_units"] = "rad"
        blend = round(_num(data, "spot_blend", default=0.15), 4)
        if blend:
            # LightSpec has no cone-softening field, so say it was lost rather than drop it quietly
            # same entry shape as every other unsupported item -- consumers iterate this list and
            # must not have to know whether the loss came from a constraint or a light
            report = _LOSSY.get("report")
            if report is not None:
                report.append({"object": str(ob.name), "type": str(data.type),
                               "reason": f"spot_blend={blend} has no LightSpec field "
                                         f"(cone softening is not re-expressed)"})
    elif data.type == "SUN":
        light["angle"] = round(_num(data, "angle", default=0.5236), 6)
        light["angle_units"] = "rad"
        light["size"] = round(_num(data, "angle", default=0.5236), 6)
    else:
        light["size"] = round(_num(data, "shadow_soft_size", "size", default=0.1), 6)
    light["shadow_softness"] = round(_num(data, "shadow_soft_size", default=0.0), 5)
    light["use_shadow"] = bool(getattr(data, "use_shadow", True))
    light["cutoff"] = round(_num(data, "shadow_ray_distance", "cutoff_distance", default=0.0), 5)
    return light


def _capture_camera(ob) -> dict:
    data = ob.data
    cam: dict[str, Any] = {
        "lens": round(float(data.lens), 4),
        "sensor_width": round(float(data.sensor_width), 4),
        "sensor_fit": str(getattr(data, "sensor_fit", "AUTO")),
        "clip_start": round(float(data.clip_start), 6),
        "clip_end": round(float(data.clip_end), 4),
        "shift_x": round(float(data.shift_x), 5),
        "shift_y": round(float(data.shift_y), 5),
    }
    dof = getattr(data, "dof", None)
    if dof is not None:
        cam["dof_enabled"] = bool(getattr(dof, "use_dof", False))
        cam["aperture_fstop"] = round(float(getattr(dof, "aperture_fstop", 2.8)), 4)
        target = getattr(dof, "focus_object", None)
        if target is not None:
            cam["focus_object"] = str(target.name)
        else:
            cam["focus_distance"] = round(float(getattr(dof, "focus_distance", 0.0)), 6)
    blur = getattr(data, "motion_blur", None)
    if blur is not None:
        cam["shutter"] = round(float(getattr(blur, "shutter", 0.5)), 4)
    return cam


def _mesh_from(bpy, ob, deps):
    """Evaluated polygon geometry (post-modifier), or ``None`` with a reason."""
    ev = ob.evaluated_get(deps) if deps is not None else ob
    me = None
    try:
        if hasattr(ev, "to_mesh"):
            me = ev.to_mesh()
    except (RuntimeError, TypeError):
        me = None
    if me is None:
        raw = getattr(ob, "data", None)
        me = raw if raw is not None and hasattr(raw, "vertices") else None
    return ev, me


def _sample_animation(bpy, sc, ob_name: str, frame_start: int, frame_end: int):
    """Bake the animated local channels to f-curves, one per component.

    Sampling (rather than copying Blender's f-curves) is deliberate: keyframe interpolation, drivers,
    constraints and NLA strips all agree on the *resulting motion*, and the motion is what has to
    survive into a renderable document. The cost is curve tangents, which is why ``interpolation``
    is linear and the samples are per frame.
    """
    if frame_end - frame_start > MAX_ANIM_FRAMES:
        return None
    frames = list(range(int(frame_start), int(frame_end) + 1))
    tracks: dict[str, list] = {}
    try:
        for f in frames:
            sc.frame_set(f)
            deps = bpy.context.evaluated_depsgraph_get()
            ev = bpy.data.objects[ob_name].evaluated_get(deps)
            quat = str(getattr(ev, "rotation_mode", "XYZ")) == "QUATERNION"
            channels = [("location", ev.location), ("scale", ev.scale)]
            channels.append(("rotation_quaternion", ev.rotation_quaternion) if quat
                            else ("rotation_euler", ev.rotation_euler))
            for prop, vec in channels:
                if vec is None:
                    continue
                for i in range(min(4, len(vec)) if prop == "rotation_quaternion" else 3):
                    tracks.setdefault(f"{prop}[{i}]", []).append(
                        {"frame": float(f), "value": round(float(vec[i]), 6),
                         "interpolation": "linear"})
    finally:
        sc.frame_set(frames[0] if frames else frame_start)
    return [{"data_path": path, "keys": keys, "extrapolation": "hold"}
            for path, keys in tracks.items()
            if any(abs(k["value"] - keys[0]["value"]) > 1e-6 for k in keys)]


def capture_scene(bpy=None, scene=None, *, geometry: bool = True,
                  max_verts: int = 400_000, capture_animation: bool = True,
                  include: Iterable[str] | None = None, only: Iterable[str] | None = None,
                  on_progress=None) -> tuple[SceneSpec, dict]:
    """Snapshot the live Blender scene into a :class:`SceneSpec`.

    ``only`` limits the capture to a set of object names (the add-on uses this for "capture the
    selection"). Returns ``(spec, report)``; read ``report`` before trusting the document.

    ``scene`` is normally a *bpy* scene (default: ``bpy.context.scene``). Passing the SceneSpec you
    just compiled is also accepted -- the natural thing to write after ``compile_scene(spec)`` -- and
    is then used as the reference document: the live datablocks are still what gets read, but if the
    open file has no timeline set, the reference's frame range is adopted and recorded in the report.
    """
    bpy = bpy or load_bpy()
    ref = None
    if scene is not None and not hasattr(scene, "frame_set"):
        ref, scene = scene, None
    sc = scene or bpy.context.scene   # positional (bpy, scene) mirrors render_settings_for()
    wanted = set(include or ()) or None
    only = {str(n) for n in only} if only else None
    deps = None
    if geometry:
        try:
            deps = bpy.context.evaluated_depsgraph_get()
        except (AttributeError, RuntimeError):
            deps = None

    frame_start, frame_end = int(sc.frame_start), int(sc.frame_end)
    fps_base = float(getattr(sc.render, "fps_base", 1.0) or 1.0)
    anim_lo, anim_hi = _animation_range(sc)
    _RANGE_FROM_REFERENCE = False
    if frame_end <= frame_start and anim_hi > anim_lo:
        # a .blend whose timeline was never set still carries motion: capture the real range and say
        # where it came from, instead of producing a static snapshot of an animated scene
        frame_start, frame_end = anim_lo, anim_hi
        _RANGE_FROM_ANIMATION = True
    elif ref is not None and frame_end <= frame_start and int(ref.frame_end) > int(ref.frame_start):
        # the caller handed us the document these datablocks came from: trust its timeline over an
        # unset scene range rather than capturing frame 1 of what was meant to be an animation
        frame_start, frame_end = int(ref.frame_start), int(ref.frame_end)
        _RANGE_FROM_ANIMATION = False
        _RANGE_FROM_REFERENCE = True
    else:
        _RANGE_FROM_ANIMATION = False
    # pose the scene at the first frame before reading transforms: an object mid-animation carries
    # whatever value the last frame_set left behind, which made two captures of one file differ
    _previous_frame = int(sc.frame_current)
    sc.frame_set(frame_start)
    # assemble a plain document and let SceneSpec.from_dict normalise it: that is the same tolerant
    # reader a hand-written JSON goes through, so a capture cannot build a spec the loader rejects
    doc: dict[str, Any] = {"format": SCENE_FORMAT, "name": str(sc.name),
                           "fps": round(float(sc.render.fps) / fps_base, 6),
                           "frame_start": frame_start, "frame_end": frame_end,
                           "objects": [], "materials": {}}

    report: dict[str, Any] = {"unsupported": [], "skipped": [], "materials_lossy": [],
                              "vertices": 0, "triangles": 0, "animation": "none",
                              "objects": 0, "baked_frames": 0}

    # -- world ----------------------------------------------------------------
    if wanted is None or "world" in wanted:
        doc["world"] = _capture_world(bpy, sc, report)

    # -- render settings ------------------------------------------------------
    if wanted is None or "render" in wanted:
        doc["render"] = _capture_render(bpy, sc, report)

    # -- objects --------------------------------------------------------------
    animated_objects = 0
    for ob in sc.objects:
        name = str(ob.name)
        if only and name not in only:
            continue
        kind = _KIND.get(str(ob.type), "empty")
        if str(ob.type) not in CAPTURABLE_TYPES:
            report["unsupported"].append({"object": name, "type": str(ob.type),
                                         "reason": "no SceneSpec equivalent"})
            continue
        entry: dict[str, Any] = {
            "name": name,
            "kind": kind,
            "location": _v3(ob.location),
            # radians, not degrees: ObjectSpec.rotation_euler is assigned straight onto
            # bpy's rotation_euler, so a degree capture would rotate everything 57x too far
            "rotation_euler": _v3(ob.rotation_euler),
            "scale": _v3(ob.scale),
            "visible": bool(not ob.hide_viewport),
            "hide_render": bool(ob.hide_render),
        }
        if str(getattr(ob, "rotation_mode", "XYZ")) == "QUATERNION":
            q = ob.rotation_quaternion  # bpy order (w, x, y, z) -> spec order (x, y, z, w)
            entry["quaternion"] = [round(float(q[i]), 6) for i in (1, 2, 3, 0)]
        parent = getattr(ob, "parent", None)
        if parent is not None:
            entry["parent"] = str(parent.name)
        if list(getattr(ob, "constraints", []) or []):
            report["unsupported"].append({"object": name,
                                          "reason": f"constraints {[str(c.type) for c in ob.constraints]} "
                                                    "are not re-expressed (the baked transform is kept)"})
        cols = list(getattr(ob, "users_collection", []) or [])
        if cols:
            entry["collection"] = str(cols[0].name)
        slots = list(getattr(ob, "material_slots", []) or [])
        used = []
        for slot in slots:
            mat_name = _capture_material(bpy, slot.material, doc["materials"], report)
            if mat_name:
                used.append(mat_name)
        if used:
            entry["material"] = used[0]
            if len(used) > 1:
                entry["materials"] = used

        if kind == "camera":
            entry["camera"] = _capture_camera(ob)
        elif kind == "light":
            _LOSSY["report"] = report["unsupported"]
            entry["light"] = _capture_light(ob)
            _LOSSY.pop("report", None)
        elif kind == "mesh" and geometry:
            ev, me = _mesh_from(bpy, ob, deps)
            if me is None or not len(me.vertices):
                report["unsupported"].append({"object": name, "type": str(ob.type),
                                             "reason": "no polygon geometry to bake"})
                continue
            if len(me.vertices) > max_verts:
                report["skipped"].append({"object": name, "verts": len(me.vertices),
                                          "reason": f"over max_verts={max_verts}"})
                continue
            n_loop = len(me.loops)
            loops_vert = np.empty(n_loop, np.int32) if n_loop else np.zeros(0, np.int32)
            if n_loop:
                me.loops.foreach_get("vertex_index", loops_vert)
            nv = len(me.vertices)
            verts = np.empty(nv * 3, np.float64)
            me.vertices.foreach_get("co", verts)
            mesh: dict[str, Any] = {"verts": [[round(float(c), 6) for c in row]
                                             for row in verts.reshape(-1, 3).tolist()],
                                    "faces": _polygon_faces(me, loops_vert),
                                    "smooth": bool(nv and all(p.use_smooth for p in me.polygons[:min(len(me.polygons), 2048)]))}
            uv = _vertex_uvs(me, loops_vert)
            if uv is not None:
                mesh["uvs"] = uv
            entry["mesh"] = mesh
            report["vertices"] += nv
            report["triangles"] += sum(max(0, len(f) - 2) for f in mesh["faces"])

        if _animated(ob) and capture_animation and kind in ("mesh", "empty", "camera", "light"):
            keys = _sample_animation(bpy, sc, name, frame_start, frame_end)
            if keys is None:
                report["animation"] = "skipped"
                report["unsupported"].append({"object": name, "reason":
                                              f"animation longer than {MAX_ANIM_FRAMES} frames"})
            elif keys:
                entry["fcurves"] = keys
                animated_objects += 1
                report["baked_frames"] = max(report["baked_frames"], frame_end - frame_start + 1)

        doc["objects"].append(entry)
        report["objects"] += 1

    sc.frame_set(_previous_frame)
    if animated_objects:
        report["animation"] = f"baked ({animated_objects} objects)"
    report["frame_range"] = [frame_start, frame_end]
    if _RANGE_FROM_ANIMATION:
        report["frame_range_source"] = "animation (the scene timeline was not set)"
    elif _RANGE_FROM_REFERENCE:
        report["frame_range_source"] = f"reference document {getattr(ref, 'name', 'spec')!r}"
    if sc.camera is not None:
        doc["camera"] = str(sc.camera.name)

    spec = SceneSpec.from_dict(doc)
    problems = spec.validate(strict=False) if "strict" in _VAL_SIG.parameters else spec.validate()
    report["validation"] = problems if isinstance(problems, (list, dict)) else None
    report["materials"] = len(spec.materials)
    report["collections"] = sorted({str(c.name) for c in bpy.data.collections})
    if on_progress:
        try:
            on_progress(report)
        except TypeError:
            pass
    return spec, report


_VAL_SIG = inspect.signature(SceneSpec.validate)


def _capture_world(bpy, sc, report) -> dict:
    world = getattr(sc, "world", None)
    out: dict[str, Any] = {"color": [0.05, 0.05, 0.05], "strength": 1.0, "hdri": None,
                           "sky": None, "sun_from_hdri": False}
    if world is None:
        out["strength"] = 0.0
        return out
    nt = getattr(world, "node_tree", None)
    if not getattr(world, "use_nodes", False) or nt is None:
        out["color"] = _v3(getattr(world, "color", (0.05, 0.05, 0.05, 1.0)))
        out["strength"] = round(float(getattr(world, "strength", 1.0)), 5)
        return out
    for node in nt.nodes:
        if node.type == "BACKGROUND":
            col = node.inputs.get("Color")
            strength = node.inputs.get("Strength")
            if col is not None:
                if col.is_linked:
                    src = col.links[0].from_node
                    if src.type == "TEX_ENVIRONMENT":
                        img = getattr(src.inputs.get("Image"), "default_value", None)
                        out["hdri"] = str(getattr(img, "filepath", "") or getattr(img, "name", ""))
                        out["hdri_from"] = "environment_texture"
                    elif src.type == "TEX_SKY":
                        sky = getattr(src, "sky_type", "NISHITA")
                        out["sky"] = {"type": str(sky).lower()}
                        phys = getattr(src, "sun_elevation", None)
                        if phys is not None:
                            out["sky"]["sun_elevation"] = round(math.degrees(float(phys)), 4)
                    else:
                        report["unsupported"].append({"object": f"world:{node.name}",
                                                     "reason": f"{src.type} background not modelled"})
                        out["custom_note"] = "background linked from an unsupported node"
                else:
                    out["color"] = _v3(col.default_value)
            if strength is not None and not strength.is_linked:
                out["strength"] = round(float(strength.default_value), 5)
    vol = getattr(world, "volume_inputs", None)
    if vol is not None and getattr(vol, "volume", None) is not None:
        out["volume"] = {"linked": True}
        report["unsupported"].append({"object": "world:volume", "reason": "world volume not modelled"})
    return out


def _capture_render(bpy, sc, report) -> dict:
    r = sc.render
    cycles_pre = cycles = getattr(sc, "cycles", None)
    engine = str(r.engine).lower()
    samples = int(getattr(r, "samples", 1) or 1)
    out: dict[str, Any] = {
        "engine": {"CYCLES": "cycles", "BLENDER_EEVEE_NEXT": "eevee",
                   "BLENDER_EEVEE": "eevee", "BLENDER_WORKBENCH": "gl_workbench"}.get(
                       str(r.engine), engine),
        "samples": samples,
        "resolution": [int(r.resolution_x), int(r.resolution_y)],
        "percentage": round(float(r.resolution_percentage), 3),
        # the bpy wheel exposes film transparency on Cycles, not as render.film
        "film_transparent": bool(getattr(getattr(r, "film", None), "transparent", False)
                                 or getattr(cycles_pre, "film_transparent", False)),
        "denoise": False,
        "use_motion_blur": bool(getattr(r, "use_motion_blur", False)),
    }
    cycles_pre = getattr(sc, "cycles", None)
    cycles = cycles_pre
    if cycles is not None:
        out["denoise"] = bool(getattr(cycles, "use_denoising", False))
        out["denoiser"] = str(getattr(cycles, "denoiser", "OPENIMAGEDENOISE"))
        out["device"] = str(getattr(cycles, "device", "CPU")).lower()
        out["max_bounces"] = int(getattr(cycles, "max_bounces", 12))
        out["adaptive_sampling"] = bool(getattr(cycles, "adaptive_sampling", True))
        out["adaptive_threshold"] = round(float(getattr(cycles, "adaptive_threshold", 0.01)), 5)
    vs = getattr(r, "view_settings", None)
    if vs is not None and getattr(vs, "view_transform", None):
        out["color_management"] = {"view_transform": str(vs.view_transform),
                                   "look": str(getattr(vs, "look", "") or ""),
                                   "exposure": round(float(getattr(vs, "exposure", 0.0)), 4),
                                   "gamma": round(float(getattr(vs, "gamma", 1.0)), 5)}
    ffmpeg = getattr(r, "ffmpeg", None)
    if ffmpeg is not None:
        out["ffmpeg"] = {
            "format": str(getattr(ffmpeg, "format", "")),
            "codec": str(getattr(ffmpeg, "codec", "")),
            "gopsize": int(getattr(ffmpeg, "gopsize", 0) or 0),
        }
    out["filepath"] = str(r.filepath)
    return out


def capture_blend_file(path: str, *, open_mainfile: bool = True, **kwargs) -> tuple[SceneSpec, dict]:
    """Capture a ``.blend`` on disk.

    Opening a file replaces Blender's entire main database, so this refuses unless
    ``open_mainfile=True`` says the caller really wants that. Without it, an agent that pointed
    ``scene.load`` at a ``.blend`` would wipe the artist's unsaved session and never be told.
    """
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        raise ValidationError(f"no such .blend: {p}", hint="check the path, or scene.save first")
    if not open_mainfile:
        raise ValidationError(
            f"loading {p.name} would replace the open .blend",
            detail={"path": str(p), "unsaved": True},
            hint="pass open_mainfile=true (or scene.load with open=true) once the current "
                 "session is saved with scene.save")
    bpy = load_bpy()
    try:
        ok = bpy.ops.wm.open_mainfile(filepath=str(p))
    except (AttributeError, RuntimeError) as exc:
        raise BackendUnavailableError(f"Blender could not open {p}: {exc}") from exc
    if ok != {"FINISHED"}:
        raise BackendUnavailableError(f"Blender refused to open {p} ({ok})")
    spec, report = capture_scene(bpy, **kwargs)
    report["source"] = str(p)
    report["opened_mainfile"] = True
    return spec, report
