# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""The command protocol: one JSON object in, one JSON object out.

This is the surface an AI agent drives the whole studio through — no mouse, no keyboard, no Blender
UI. Three transports share it: :mod:`kartik.ai.server` (HTTP/JSON-RPC and stdio JSON lines),
:class:`kartik.studio.Studio` (in-process Python), and the ``kas`` CLI.

Request shapes accepted by :func:`execute`::

    {"cmd": "object.add", "args": {...}, "id": 3}
    {"cmd": "scene.apply", "args": {"ops": [ {"op":"move", ...}, {"op":"keyframe", ...} ]}}
    {"script": "add cube gold at 0 0 1 ; render still profile draft"}      # DSL batch
    {"batch": [ {"cmd": ...}, {"cmd": ...} ]}                              # atomic-ish sequence

Response shape is always::

    {"ok": true,  "id": 3, "result": {...}}
    {"ok": false, "id": 3, "error": {"code": "...", "message": "...", "detail": ...}}

Every error carries a machine-readable code plus the *legal values* in ``detail``, because the fastest
way for a language model to correct itself is to be told exactly what was acceptable — a bare
"invalid input" produces a retry loop, an enum list produces a fix.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
from pathlib import Path
from typing import Any, Callable

from . import dsl as _dsl
from ..errors import KartikError, ValidationError
from ..scene import MaterialSpec, ObjectSpec, SceneSpec

__all__ = ["COMMANDS", "COMMAND_HELP", "execute", "capabilities", "respond_ok", "respond_err"]

COMMANDS: dict[str, Callable] = {}
COMMAND_HELP: dict[str, dict] = {}

#: top-level request keys that are transport metadata, never command arguments
# Keys that belong to the *protocol*, not to the command. ``session_id`` was missing here, so a
# client that pinned its session on each request (which the dashboard and every HTTP caller do) had
# its session id merged into the command's args -- invisible until a command validated its own options
# and rejected a key the caller never intended to send.
_REQUEST_KEYS = frozenset({"cmd", "command", "action", "args", "id", "session", "session_id",
                           "method", "params", "token", "source", "batch", "script", "ops",
                           "stop_on_error", "reply_to", "revision", "pretty"})


def command(name: str, help: dict | None = None) -> Callable:  # noqa: A002 - 'help' matches the schema key
    """Register a command handler and the argument description an agent sees."""
    def deco(fn):
        COMMANDS[name] = fn
        if help:
            COMMAND_HELP[name] = help
        return fn
    return deco


# --------------------------------------------------------------------------- plumbing


def respond_ok(payload: Any, rid: Any = None) -> dict:
    return {"ok": True, "id": rid, "result": payload}


def respond_err(exc: BaseException, rid: Any = None) -> dict:
    code = getattr(exc, "code", type(exc).__name__)
    detail = getattr(exc, "detail", None)
    hint = getattr(exc, "hint", None)
    # ``str(exc)`` already carries the "[code] " prefix, so using it here made every consumer that
    # prints "code: message" read the code twice.  The bare message belongs in the message field.
    message = getattr(exc, "message", None) or str(exc)
    out = {"ok": False, "id": rid,
          "error": {"code": code, "message": str(message)[:800]}}
    if detail is not None:
        out["error"]["detail"] = detail if _jsonable(detail) else str(detail)
    if hint:
        out["error"]["hint"] = str(hint)
    return out


def _jsonable(value) -> bool:
    try:
        json.dumps(value, default=str)
        return True
    except (TypeError, ValueError):
        return False


def execute(session, request: dict | str | list) -> dict:
    """Run one request (or a batch/script) against ``session`` and return the response dict."""
    if isinstance(request, str):
        request = {"script": request}
    if isinstance(request, list):
        request = {"batch": request}
    if not isinstance(request, dict):
        return respond_err(ValidationError("request must be a JSON object"))
    rid = request.get("id")
    if session is None:
        # ``execute`` is the documented in-process entry point, so calling it without a session has
        # to work: an agent scripting from a REPL gets a private throwaway session instead of an
        # AttributeError on the first line.
        from .session import SessionStore

        session = SessionStore().get(None)
    session.telemetry["commands"] += 1
    try:
        if "script" in request:
            result = _jsonify(_cmd_script(session, {"text": request["script"]}))
            if isinstance(result, dict):
                result["session_id"] = session.id
                result["revision"] = session.revision
            return respond_ok(result, rid)
        if "batch" in request:
            return respond_ok(_run_batch(session, request["batch"], rid), rid)
        if "ops" in request and "cmd" not in request:
            return respond_ok({"applied": session.apply(request["ops"])}, rid)
        name = request.get("cmd") or request.get("command") or request.get("action")
        if not name:
            raise ValidationError("request needs 'cmd', 'batch', 'ops' or 'script'",
                                 detail=sorted(COMMANDS))
        name = canonical(str(name))
        fn = COMMANDS.get(name)
        if fn is None:
            near = _closest(str(name), [*COMMANDS, *ALIASES])
            raise ValidationError(f"unknown command {request.get('cmd')!r}",
                                 detail={"did_you_mean": near,
                                         "commands": sorted(COMMANDS)})
        args = dict(request.get("args") or {})
        # top-level extra keys are folded into args so {"cmd":"object.move","object":"a","to":[1,2,3]}
        # works as well as the nested form -- agents use both.
        for key, value in request.items():
            if key not in _REQUEST_KEYS:
                args.setdefault(key, value)
        result = fn(session, args)
        result = _jsonify(result)
        # every reply is addressable: a client that never sent a session id can learn the one it
        # is actually talking to and pin it on the next request (the dashboard relies on this).
        if isinstance(result, dict) and "session_id" not in result:
            result["session_id"] = session.id
            result.setdefault("revision", session.revision)
        return respond_ok(result, rid)
    except KartikError as exc:
        session.telemetry["errors"] += 1
        return respond_err(exc, rid)
    except Exception as exc:  # noqa: BLE001 - the protocol must always answer
        session.telemetry["errors"] += 1
        return respond_err(exc, rid)


def _run_batch(session, items, rid) -> dict:
    results, failures = [], []
    for index, item in enumerate(items):
        if isinstance(item, dict) and "cmd" in item:
            resp = execute(session, {**item, "id": f"{rid}:{index}"})
        else:
            resp = execute(session, {"cmd": "scene.apply", "args": {"ops": item}})
        results.append(resp)
        if not resp.get("ok"):
            failures.append((index, resp["error"]["code"]))
            if isinstance(item, dict) and item.get("stop_on_error", True):
                break
    return {"count": len(results), "failures": failures, "responses": results}


def _closest(name: str, options) -> list[str]:
    """Best guesses for a mistyped command, scored the way an agent actually types them.

    ``difflib`` alone returned an empty list for ``build`` against ``scene.recipe`` -- the dotted
    namespace stretches the strings apart enough that every ratio fell under the cutoff, so the error
    that exists to teach the caller the right name taught them nothing. Leaf-segment equality and
    substring hits are scored explicitly here.
    """
    import difflib

    opts = list(options)
    want = str(name).lower()
    scored = {o: difflib.SequenceMatcher(None, want, o.lower()).ratio() for o in opts}
    leaf = want.rsplit(".", 1)[-1]
    for o in opts:
        low = o.lower()
        if leaf and len(leaf) > 2 and leaf in low:
            scored[o] = max(scored[o], 0.70)
        if low.rsplit(".", 1)[-1] == leaf:
            scored[o] = max(scored[o], 0.82)
    return [o for o, ratio in sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
            if ratio >= 0.45]


def _jsonify(value):
    """Coerce dataclasses/numpy/paths into something json.dumps can handle."""
    import numpy as np

    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, SceneSpec):
        return value.stats()
    if hasattr(value, "to_dict") and not isinstance(value, type):
        try:
            return _jsonify(value.to_dict())
        except Exception:  # noqa: BLE001
            return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


# --------------------------------------------------------------------------- system


@command("system.ping", {"echo": "any value to round-trip"})
def _cmd_ping(session, args):
    return {"pong": time.time(), "session": session.id, "echo": args.get("echo"),
            "revision": session.revision}


@command("system.capabilities", {"schema": "include the full scene schema (bool)",
                                "live": "include measured machine facts (bool)"})
def _cmd_capabilities(session, args):
    from .schema import capabilities as cap

    return cap(include_schema=bool(args.get("schema")), live=bool(args.get("live", True)))


@command("system.doctor", {})
def _cmd_doctor(session, args):
    from ..pipeline import doctor

    return doctor(session.opts.get("pipeline", {}))


@command("system.schema", {})
def _cmd_schema(session, args):
    from .schema import command_schema, scene_schema

    return {"scene": scene_schema(), "commands": command_schema()}


@command("system.machine", {})
def _cmd_machine(session, args):
    from ..memory import detect_machine

    m = detect_machine()
    return m.to_dict()


@command("system.sessions", {})
def _cmd_sessions(session, args):
    store = getattr(session, "_store", None)
    return {"count": len(store.list()) if store else 1,
            "sessions": store.list() if store else [session.to_dict()]}


# --------------------------------------------------------------------------- scene


@command("scene.new", {"name": "scene name", "recipe": "optional recipe to build from",
                       "profile": "render profile", "recipe_args": "kwargs for the recipe"})
def _cmd_scene_new(session, args):
    name = str(args.get("name", "kartik"))
    recipe = args.get("recipe")
    if recipe:
        from ..presets import scene_recipe

        spec = scene_recipe(str(recipe), **(args.get("recipe_args") or {}))
        spec.name = name
    else:
        from ..scene import new_scene

        spec = new_scene(name)
    if args.get("profile"):
        from ..presets import apply_profile

        apply_profile(spec, str(args["profile"]))
    return session.set_scene(spec, tag="scene.new")


@command("scene.recipe", {"recipe": "recipe name", "name": "scene name (defaults to the recipe's)",
                         "profile": "render profile"})
def _cmd_recipe(session, args):
    from ..presets import RECIPES, apply_profile, scene_recipe

    # "name" is ambiguous in agent speech (scene name vs recipe name) -- accept both, prefer
    # the explicit "recipe" key, and label the scene with "name".
    recipe = str(args.get("recipe") or args.get("name") or "")
    if recipe not in RECIPES:
        raise ValidationError(f"unknown recipe {recipe!r}", detail=sorted(RECIPES))
    kwargs = {k: v for k, v in args.items() if k not in ("name", "recipe", "profile")}
    spec = scene_recipe(recipe, **kwargs)
    if args.get("name") and str(args["name"]) != recipe:
        spec.name = str(args["name"])
    if args.get("profile"):
        apply_profile(spec, str(args["profile"]))
    return session.set_scene(spec, tag=f"recipe:{recipe}")


@command("scene.get", {"embed_geometry": "include vertex blobs (bool)", "compact": "minify (bool)"})
def _cmd_scene_get(session, args):
    doc = session.scene.to_dict(embed_geometry=bool(args.get("embed_geometry", True)),
                               compact=bool(args.get("compact", False)))
    return doc


@command("scene.set", {"scene": "a complete SceneSpec document"},)
def _cmd_scene_set(session, args):
    doc = args.get("scene") or args.get("document")
    if not isinstance(doc, dict):
        raise ValidationError("scene.set needs a scene document object")
    return session.set_scene(SceneSpec.from_dict(doc), tag="scene.set")


@command("scene.apply", {"ops": "list of operations", "stop_on_error": "abort batch on first error"})
def _cmd_apply(session, args):
    ops = args.get("ops") or args.get("operations")
    if not ops:
        raise ValidationError("scene.apply needs 'ops'", detail={"example": [
            {"op": "add_primitive", "primitive": "cube", "material": "gold", "name": "cube"}]})
    results = session.apply(ops)
    return {"applied": len(results), "results": _jsonify(results),
            "revision": session.revision, "stats": session.scene.stats()}


@command("scene.stats", {})
def _cmd_stats(session, args):
    return {"stats": session.scene.stats(), "session": session.stats()}


@command("scene.validate", {"strict": "raise instead of returning problems"})
def _cmd_validate(session, args):
    problems = session.scene.validate(strict=bool(args.get("strict", False)))
    return {"ok": not problems, "problems": problems,
            "duplicates": session.scene.duplicate_names()}


@command("scene.save", {"path": "file path", "format": "json|ksn1|blend"})
def _cmd_save(session, args):
    path = args.get("path") or f"out/{session.scene.name}"
    return {"path": str(session.save(path, fmt=str(args.get("format", "auto"))))}


@command("scene.load", {"path": "file path (.json/.ksn1/.blend)",
                       "open": "bool: actually open a .blend in Blender (replaces the open file)"})
def _cmd_load(session, args):
    path = args.get("path")
    if not path:
        raise ValidationError("scene.load needs 'path'")
    p = Path(path)
    if p.suffix.lower() == ".blend":
        # reading a .blend means bpy.wm.open_mainfile, which discards whatever is currently open.
        # An agent must ask for that explicitly instead of discovering it lost an artist's session.
        if not args.get("open"):
            raise ValidationError(
                f"scene.load of {p.name} would replace the open .blend",
                detail={"path": str(p), "destructive": True},
                hint="pass open=true once the current scene is saved (scene.save), or use "
                     "scene.capture to read the live scene instead")
        from ..capture import capture_blend_file

        spec, report = capture_blend_file(p, open_mainfile=True,
                                          geometry=bool(args.get("geometry", True)))
        out = session.set_scene(spec, tag=f"load:{p.name}")
        out["report"] = report
        return out
    return session.load(p)


@command("scene.capture", {"geometry": "bool: bake evaluated meshes (default true)",
                           "animation": "bool: bake motion to f-curves (default true)",
                           "max_verts": "skip meshes larger than this many vertices",
                           "only": "object names to capture (e.g. the Blender selection)",
                           "save": "also write the captured document to this path"})
def _cmd_capture(session, args):
    """Read the *live* Blender scene back into the session document.

    This is the only way an agent gets at what a human made by hand: the .blend on screen, its
    modifiers, its lights. The capture replaces the session scene (undoable) and reports everything
    it could not represent, so a lossy import never looks like a clean one.
    """
    from ..capture import capture_scene

    only = args.get("only") or args.get("objects") or args.get("selection")
    if only is True:
        only = _live_selection_names()
    spec, report = capture_scene(
        scene=None, geometry=bool(args.get("geometry", True)),
        capture_animation=bool(args.get("animation", True)),
        max_verts=int(args.get("max_verts", 400_000)),
        only=list(only) if only else None)
    result = session.set_scene(spec, tag="capture:blend")
    result["capture"] = report
    result["warnings"] = report["unsupported"][:20]
    if args.get("save"):
        result["saved"] = str(session.save(args["save"]))
    return result


def _live_selection_names() -> list[str]:
    try:
        from ..bootstrap import load_bpy

        ctx = load_bpy().context
        return [str(ob.name) for ob in (ctx.selected_objects or [])]
    except Exception:  # noqa: BLE001 - no view layer means no selection, not an error
        return []


@command("scene.import", {"source": "scene document (dict, JSON text, or path)",
                          "mode": "replace (default) or merge into the current scene"})
def _cmd_import(session, args):
    """Bring an external scene document in -- whole, or merged object-by-object."""
    from ..scene import SceneSpec

    # explicit None checks: ``args.get("source") or args.get("scene")`` rejected an empty dict as
    # missing, and the error named the wrong argument
    src = next((args[k] for k in ("source", "scene", "data") if args.get(k) is not None), None)
    if src is None:
        raise ValidationError("scene.import needs 'source' (a dict, JSON text, or path)",
                              detail=["source", "mode"])
    mode = str(args.get("mode", "replace")).lower()
    if mode not in ("replace", "merge"):
        raise ValidationError(f"scene.import mode must be replace or merge, got {mode!r}",
                              detail=["replace", "merge"])
    if isinstance(src, (dict, list)) or isinstance(src, str) and src.lstrip()[:1] in ("{", "["):
        spec = SceneSpec.from_dict(src) if isinstance(src, dict) else SceneSpec.from_json(src)
    elif isinstance(src, SceneSpec):
        spec = src
    else:
        p = Path(str(src))
        raw = p.read_bytes()
        spec = SceneSpec.from_bytes(raw) if p.suffix.lower() in (".ksn1", ".zip") else \
            SceneSpec.from_json(raw.decode("utf-8"))
    if mode == "replace":
        out = session.set_scene(spec, tag="import:replace")
        out["imported"] = {"mode": "replace", "objects": len(spec.objects)}
        return out
    merged, conflicts, added = _merge_into(session.scene, spec)
    before = len(session.scene.objects)
    out = session.set_scene(merged, tag="import:merge")
    out["imported"] = {"mode": "merge", "objects": len(spec.objects),
                       "added": added, "total": before + added, "renamed": conflicts}
    return out


def _merge_into(target, incoming) -> tuple:
    """Copy incoming objects/materials into a *copy* of target, keeping names unique."""
    out = target.copy()
    renamed = []
    incoming_materials = dict(getattr(incoming, "materials", {}) or {})
    for name, mat in incoming_materials.items():
        if name not in out.materials:
            out.materials[name] = mat
    added = 0
    for ob in incoming.objects:
        src = ob.to_dict() if hasattr(ob, "to_dict") else dict(ob)
        wanted = str(src.get("name") or "object")
        final = out.unique_name(wanted) if out.has_object(wanted) else wanted
        if final != wanted:
            renamed.append({"from": wanted, "to": final})
        src["name"] = final
        out.objects.append(type(ob)(**src) if hasattr(ob, "__dataclass_fields__") else src)
        added += 1
    return out, renamed, added


@command("scene.export_blend", {"path": "destination .blend"})
def _cmd_export_blend(session, args):
    from ..backends.blender import write_blend

    path = args.get("path") or f"out/{session.scene.name}.blend"
    out = write_blend(session.scene, path)
    return {"path": str(out), "bytes": os.path.getsize(out)}


@command("session.undo", {})
def _cmd_undo(session, args):
    return session.undo()


@command("session.redo", {})
def _cmd_redo(session, args):
    return session.redo()


@command("session.history", {"limit": "max events"})
def _cmd_history(session, args):
    return {"events": session.history(int(args.get("limit", 40)))}


# --------------------------------------------------------------------------- objects


@command("object.add", {"name": "object name", "kind": "mesh|light|camera|empty",
                       "primitive": "primitive name", "params": "primitive kwargs",
                       "location": "[x,y,z]", "rotation_euler": "[rx,ry,rz] radians",
                       "scale": "[sx,sy,sz]", "material": "material name",
                       "mesh": "inline {verts, faces} document", "physics": "physics dict"})
def _cmd_object_add(session, args):
    return session.apply([{"op": "add_object", **args}])[0]


@command("object.primitive", {"name": "object name", "primitive": "shape", "params": "kwargs"})
def _cmd_object_primitive(session, args):
    from ..geometry import PRIMITIVES

    prim = str(args.get("primitive", ""))
    if prim not in PRIMITIVES:
        raise ValidationError(f"unknown primitive {prim!r}", detail=sorted(PRIMITIVES))
    return session.apply([{"op": "add_primitive", **args}])[0]


@command("object.remove", {"name": "object name", "cascade": "also delete children (bool)"})
def _cmd_object_remove(session, args):
    name = args.get("name") or args.get("object")
    if not name:
        raise ValidationError("object.remove needs 'name'")
    return session.apply([{"op": "remove_object", "object": name,
                          "cascade": bool(args.get("cascade"))}])[0]


@command("object.set", {"object": "name", "path": "property path", "value": "new value"})
def _cmd_object_set(session, args):
    payload = {"op": "set", "object": args.get("object") or args.get("name")}
    if "path" in args:
        payload["path"] = args["path"]
        payload["value"] = args["value"]
    else:
        payload.update({k: v for k, v in args.items() if k not in ("object", "name")})
    return session.apply([payload])[0]


@command("object.move", {"object": "name", "to": "[x,y,z]", "by": "[dx,dy,dz]",
                        "frames": "interpolate over N frames"})
def _cmd_object_move(session, args):
    return session.apply([{"op": "move", **args}])[0]


@command("object.look_at", {"object": "name", "target": "object name or [x,y,z]", "up": "[0,0,1]"})
def _cmd_look_at(session, args):
    return session.apply([{"op": "look_at", **args}])[0]


@command("object.list", {"kind": "filter by kind"})
def _cmd_object_list(session, args):
    out = []
    for ob in session.scene.objects:
        if args.get("kind") and ob.kind != args["kind"]:
            continue
        out.append({"name": ob.name, "kind": ob.kind, "material": ob.material,
                    "location": [round(float(x), 4) for x in ob.location],
                    "primitive": ob.primitive, "visible": ob.visible,
                    "parent": ob.parent, "fcurves": len(ob.fcurves),
                    "physics": bool(ob.physics)})
    return {"count": len(out), "objects": out}


@command("object.get", {"name": "object name"})
def _cmd_object_get(session, args):
    name = args.get("name") or args.get("object")
    return session.scene.object(str(name)).to_dict()


@command("object.find", {"query": "substring match on name/material/primitive"})
def _cmd_object_find(session, args):
    q = str(args.get("query", "")).lower()
    hits = [o.name for o in session.scene.objects
            if q in o.name.lower() or q in str(o.material or "").lower()
            or q in str(o.primitive or "").lower()]
    return {"query": q, "matches": hits}


@command("object.duplicate", {"object": "source", "name": "new name", "offset": "[dx,dy,dz]",
                              "count": "instances"})
def _cmd_duplicate(session, args):
    return session.apply([{"op": "duplicate", **args}])[0]


@command("object.parent", {"object": "child", "parent": "parent name"})
def _cmd_parent(session, args):
    return session.apply([{"op": "parent", "object": args.get("object"),
                          "parent": args.get("parent")}])[0]


@command("object.hide", {"object": "name", "hidden": "bool", "render_only": "bool"})
def _cmd_hide(session, args):
    return session.apply([{"op": "hide", "object": args.get("object") or args.get("name"),
                          "hide": bool(args.get("hidden", True)),
                          "render_only": bool(args.get("render_only"))}])[0]


# --------------------------------------------------------------------------- materials


@command("material.list", {"detail": "include full specs (bool)"})
def _cmd_material_list(session, args):
    from dataclasses import asdict

    from ..presets import list_presets

    presets = list_presets()["material"]
    local = {k: _jsonify(asdict(v)) for k, v in session.scene.materials.items()}
    if args.get("detail"):
        return {"presets": presets, "scene_materials": local}
    return {"presets": presets, "scene_materials": sorted(local),
            "slots": list(session.scene.MaterialSpec.SLOTS) if hasattr(session.scene, "MaterialSpec") else []}


@command("material.add", {"name": "material name", "preset": "base preset",
                         "base_color": "#rrggbb or [r,g,b]", "roughness": "0..1",
                         "metallic": "0..1", "emission_strength": "watts", "textures": "slot dicts"})
def _cmd_material_add(session, args):
    if args.get("preset") or args.get("preset_name"):
        from dataclasses import asdict

        from ..presets import material_preset

        preset = str(args.get("preset") or args.get("preset_name"))
        overrides = {k: v for k, v in args.items() if k not in ("preset", "preset_name", "op")}
        spec = material_preset(preset, **overrides)
        session.scene.add_material(spec)
        session._push_history()
        return {"material": spec.name, "preset": preset, "spec": _jsonify(asdict(spec))}
    return session.apply([{"op": "add_material", **args}])[0]


@command("material.set", {"object": "name", "material": "material name"})
def _cmd_material_set(session, args):
    return session.apply([{"op": "set_material", "object": args.get("object"),
                          "material": args.get("material")}])[0]


@command("material.texture", {"material": "name", "slot": "base_color|roughness|bump|...",
                             "texture": "procedural texture document"})
def _cmd_texture(session, args):
    return session.apply([{"op": "set_texture", **args}])[0]


# --------------------------------------------------------------------------- camera / lights


@command("camera.add", {"name": "camera name", "lens": "mm or preset name",
                       "location": "[x,y,z]", "look_at": "object or point",
                       "dof": "bool", "aperture_fstop": "number"})
def _cmd_camera_add(session, args):
    return session.apply([{"op": "camera_add", **args}])[0]


@command("camera.list", {})
def _cmd_camera_list(session, args):
    return {"cameras": [c.name for c in session.scene.cameras()],
            "active": session.scene.camera}


@command("camera.set", {"camera": "name", "active": "make it the render camera (bool)",
                       "lens": "mm", "dof": "bool", "aperture_fstop": "number"})
def _cmd_camera_set(session, args):
    ops = []
    if args.get("active"):
        session.scene.camera = str(args.get("camera") or session.scene.camera)
    if "lens" in args:
        ops.append({"op": "set", "object": args["camera"], "path": "camera.lens",
                    "value": float(args["lens"])})
    for key in ("dof", "aperture_fstop"):
        if key in args:
            ops.append({"op": "set", "object": args["camera"], "path": f"camera.{key}",
                        "value": args[key]})
    return {"active": session.scene.camera, "applied": session.apply(ops) if ops else []}


@command("camera.frame", {"object": "target object(s)", "lens": "mm", "margin": "framing margin",
                         "resolution": "[w,h]"})
def _cmd_camera_frame(session, args):
    from ..camera import framing_for

    names = args.get("object") or args.get("objects") or []
    names = [names] if isinstance(names, str) else list(names)
    if not names:
        names = [o.name for o in session.scene.objects if o.kind == "mesh"]
    chunks = _world_points(session.scene, names)
    # camera framing must work on a scene with no camera yet -- create one on demand, because
    # "frame the subject" is the single most common agent request and it must never dead-end.
    cam = str(args.get("camera") or session.scene.camera or f"{session.scene.name}_camera")
    if not session.scene.has_object(cam):
        session.apply([{"op": "camera_add", "name": cam, "lens": float(args.get("lens", 50.0))}])
    result = framing_for(session.scene, points=_concat(chunks) if chunks else None,
                        lens=args.get("lens"), margin=float(args.get("margin", 1.25)),
                        resolution=tuple(args.get("resolution") or session.scene.render.resolution))
    ops = [{"op": "set", "object": cam, "path": path, "value": result[path]}
           for path in ("location", "rotation_euler") if path in result]
    if result.get("lens"):
        ops.append({"op": "set", "object": cam, "path": "camera.lens", "value": result["lens"]})
    if ops:
        session.apply(ops)
    session.scene.camera = cam
    return {"camera": cam, "framing": _jsonify(result),
            "point_count": int(sum(len(c) for c in chunks)) if chunks else 0}


@command("camera.move", {"camera": "name", "move": "push_in|orbit|crane_up|...",
                        "seconds": "duration", "target": "look-at object"})
def _cmd_camera_move(session, args):
    from ..animation import apply_move
    from ..camera import MOVE_PRESETS, camera_move

    move = str(args.get("move") or args.get("path") or args.get("preset") or "")
    legal = sorted(MOVE_PRESETS)
    if move not in legal:
        raise ValidationError(f"unknown camera move {move!r}", detail=legal)
    cam_name = str(args.get("camera") or args.get("object") or session.scene.camera or "")
    span = args.get("frames")
    if isinstance(span, (list, tuple)) and len(span) == 2:
        start, end = int(span[0]), int(span[1])
    else:
        start = int(args.get("frame", session.scene.frame_start))
        end = int(args.get("end", session.scene.frame_end))
    target = args.get("target") or args.get("subject") or args.get("aim")
    subject = target if isinstance(target, (list, tuple)) else \
        [float(x) for x in session.scene.object(str(target)).location] if target else [0.0, 0.0, 1.0]
    skip = ("camera", "object", "move", "path", "preset", "frames", "frame", "end", "target", "subject", "aim")
    keys = camera_move(move, frames=range(start, end + 1), subject=subject,
                      **{k: v for k, v in args.items() if k not in skip})
    report = apply_move(session.scene, cam_name, keys)
    session._push_history()
    return {"camera": cam_name, "move": move, "legal_moves": legal, "report": _jsonify(report)}


@command("light.add", {"name": "light name", "type": "sun|point|spot|area", "energy": "watts",
                      "color": "#rrggbb", "location": "[x,y,z]", "size": "area size"})
def _cmd_light_add(session, args):
    if args.get("rig"):
        return session.apply([{"op": "lights", "rig": args["rig"],
                              **{k: v for k, v in args.items() if k in ("intensity", "distance", "color")}}])[0]
    payload = {"op": "add_object", "kind": "light", **args}
    payload.setdefault("light", {"type": args.get("type", "point"),
                                "energy": args.get("energy", 1000.0),
                                "color": args.get("color", "#ffffff"),
                                "size": args.get("size", 0.3)})
    return session.apply([payload])[0]


@command("light.rig", {"rig": "studio|three_point|daylight|night|sun_and_sky",
                      "intensity": "multiplier", "distance": "metres"})
def _cmd_light_rig(session, args):
    return session.apply([{"op": "lights", **args}])[0]


@command("light.list", {})
def _cmd_light_list(session, args):
    return {"lights": [{"name": o.name, **o.light} for o in session.scene.lights()]}


# --------------------------------------------------------------------------- animation


@command("keyframe.set", {"object": "name", "path": "channel e.g. location[0]", "frame": "int",
                         "value": "number", "interpolation": "bezier|linear|ease|..."})
def _cmd_keyframe(session, args):
    return session.apply([{"op": "keyframe", **args}])[0]


@command("animation.driver", {"object": "name", "path": "channel", "expression": "math expression",
                             "frame": "optional frame for an immediate value"})
def _cmd_driver(session, args):
    from ..animation import add_driver

    return _jsonify(add_driver(session.scene, str(args["object"]), str(args["path"]),
                              str(args["expression"])))


@command("animation.list", {})
def _cmd_anim_list(session, args):
    out = {}
    for ob in session.scene.objects:
        if ob.fcurves:
            out[ob.name] = [{"path": c.data_path, "keys": len(c.keys),
                            "extrapolation": c.extrapolation} for c in ob.fcurves]
    return {"animated_objects": len(out), "channels": out}


@command("animation.sample", {"frame": "float", "objects": "optional name filter"})
def _cmd_anim_sample(session, args):
    from ..animation import evaluate_scene_values, evaluate_transforms

    frame = float(args.get("frame", session.scene.frame_start))
    mats = evaluate_transforms(session.scene, frame)
    wanted = args.get("objects")
    if wanted:
        wanted = [wanted] if isinstance(wanted, str) else list(wanted)
        mats = {k: v for k, v in mats.items() if k in wanted}
    values = evaluate_scene_values(session.scene, frame)
    return {"frame": frame, "transforms": {k: _jsonify(v.tolist()) for k, v in mats.items()},
            "values": _jsonify(values)}


# --------------------------------------------------------------------------- physics


@command("physics.simulate", {"frames": "frame list or 'all'", "substeps": "solver substeps",
                             "gravity": "m/s^2", "apply": "write f-curves into the scene (bool)",
                             "seed": "rng seed"})
def _cmd_physics(session, args):
    from .. import physics as PH

    frames = args.get("frames")
    frames = (list(range(int(session.scene.frame_start), int(session.scene.frame_end) + 1))
              if frames in (None, "all") else list(frames))
    cfg = {k: v for k, v in args.items() if k in ("gravity", "substeps", "friction", "bounce",
                                                 "floor", "air_drag", "self_collide", "seed",
                                                 "tolerance")}
    cfg.setdefault("fps", float(session.scene.fps or 24))
    t = time.time()
    sim = PH.simulate(session.scene, frames=frames, config=cfg)
    report = {"seconds": round(time.time() - t, 4), "summary": sim.summary(),
             "settled_frame": sim.settled_frame()}
    if args.get("apply", True):
        report["bake"] = PH.bake_simulation(session.scene, sim)
        session._push_history()
    return report


@command("physics.particles", {"emitter": "object", "count": "int", "lifetime": "frames",
                              "velocity": "[vx,vz,vz]", "spread": "number"})
def _cmd_particles(session, args):
    from .. import physics as PH

    spec = {k: v for k, v in args.items()
            if k in ("count", "frame_start", "lifetime", "velocity", "spread", "gravity", "seed", "drag")}
    out = PH.particles(session.scene, str(args.get("emitter") or args.get("object")), **spec)
    return {"count": out["count"], "frames": len(out["frames"]),
            "alive_last_frame": int(out["alive"][-1].sum())}


# --------------------------------------------------------------------------- render


@command("render.still", {"frame": "int", "profile": "preview|draft|balanced|high|cinema",
                         "backend": "blender|preview", "out": "path", "width": "px",
                         "height": "px", "samples": "int", "camera": "name",
                         "wait": "block until done (bool)"})
def _cmd_render_still(session, args):
    job = _render_job(session, args, mode="still")
    want = args.get("out")
    if args.get("wait", True):
        return _rename_outputs(session.pipeline.run(job).to_dict(), want, "still")
    return session.start_job("render.still",
                            lambda report: _rename_outputs(session.pipeline.run(job).to_dict(),
                                                           want, "still"), frames_total=1)


@command("render.animation", {"frames": "list or 'all'", "profile": "render profile",
                             "codec": "mp4|webm|mkv|png_seq", "out_dir": "directory",
                             "encode": "produce a video (bool)", "wait": "bool",
                             "fps": "number"})
def _cmd_render_animation(session, args):
    job = _render_job(session, args, mode="animation")
    want = args.get("out")
    total = len(job.frames or [])
    if args.get("wait", True):
        return _rename_outputs(session.pipeline.run(job).to_dict(), want, "animation")
    return session.start_job("render.animation",
                            lambda report: _rename_outputs(session.pipeline.run(job).to_dict(),
                                                           want, "animation"), frames_total=total)


@command("render.preview", {"frame": "int", "width": "px", "height": "px",
                           "backend": "backend name (default: preview -- fast, CPU-only)"})
def _cmd_render_preview(session, args):
    args = dict(args)
    args.setdefault("width", 640)
    args.setdefault("height", 360)
    args.setdefault("backend", "preview")
    args.setdefault("profile", "preview")
    args.setdefault("samples", 4)
    return _cmd_render_still(session, args)


@command("render.thumbnail", {"frame": "int", "size": "[w,h]", "out": "path"})
def _cmd_thumbnail(session, args):
    size = args.get("size") or [320, 180]
    merged = {**args, "width": int(size[0]), "height": int(size[1])}
    job = _render_job(session, merged, mode="thumbnail")
    return _rename_outputs(session.pipeline.run(job).to_dict(), args.get("out"), "thumbnail")


def _default_out(session, *parts) -> str:
    """Where a render belongs when the caller did not say.

    ``session.opts["out"]`` is the per-session working directory (``kas serve --out``, the studio
    facade, the dashboard), and it used to be collected and then ignored: outputs always landed in
    ``./out`` relative to the process cwd, so two sessions writing the same scene name overwrote each
    other outside the directory the caller had asked for.
    """
    root = str(session.opts.get("out") or "out")
    return os.path.join(root, *[str(x) for x in parts])


def _render_job(session, args, mode: str):
    """Build a :class:`~kartik.pipeline.RenderJob` from command args (out-dir + frame normalisation)."""
    from ..pipeline import RenderJob

    frames = args.get("frames")
    if mode == "animation":
        if frames in (None, "all"):
            frames = list(range(int(session.scene.frame_start), int(session.scene.frame_end) + 1))
        elif isinstance(frames, (int, float)):
            first = int(session.scene.frame_start)
            frames = list(range(first, first + int(frames)))
        frames = [int(f) for f in frames]
    else:
        frames = [int(args.get("frame", session.scene.frame_start))]
    resolution = args.get("resolution")
    if resolution is None and "width" in args:
        resolution = [int(args["width"]), int(args.get("height", args["width"]))]
    if resolution is None and "size" in args:
        resolution = [int(x) for x in args["size"]]
    out_dir = str(args.get("out_dir") or _default_out(session, session.scene.name))
    # ``camera`` is documented on render.still but was never read, so asking for a different
    # camera silently rendered whatever spec.camera happened to hold.
    job = RenderJob(spec=session.scene, mode=mode, frames=frames, camera=args.get("camera"),
                    profile=args.get("profile"), backend=args.get("backend"),
                    resolution=list(resolution) if resolution else None,
                    samples=args.get("samples"), out_dir=out_dir,
                    codec=str(args.get("codec", "mp4")), fps=args.get("fps"),
                    overwrite=bool(args.get("overwrite", True)),
                    encode=bool(args.get("encode", mode == "animation")),
                    budget=args.get("budget"), progress=session.emit,
                    cancel=args.get("cancel") or session.opts.get("cancel"))
    return job


def _rename_outputs(report: dict, want: str | None, mode: str) -> dict:
    """Honour an explicit ``out`` file name by renaming whatever the pipeline produced."""
    if not want:
        return report
    dst = Path(want)
    dst.parent.mkdir(parents=True, exist_ok=True)
    moved = []
    if mode == "animation":
        video = (report.get("video") or {})
        src = video.get("path")
        if src and Path(src).exists() and Path(src) != dst:
            Path(src).replace(dst)
            _move_sidecar(src, dst)
            video["path"] = str(dst)
            moved.append(str(dst))
    else:
        still = report.get("still")
        if isinstance(still, dict):
            src = still.get("path")
        elif isinstance(still, str):
            src = still
        else:
            src = report.get("paths", [None])[-1]
        if src and Path(src).exists() and Path(src) != dst:
            Path(src).replace(dst)
            if isinstance(still, dict):
                still["path"] = str(dst)
                still["url"] = f"/file?path={dst}"
            else:
                report["still"] = str(dst)
            report["paths"] = [str(dst) if x == src else x for x in report.get("paths", [])]
            for frame in report.get("frame_detail") or []:
                if frame.get("path") == src:
                    frame["path"] = str(dst)
            moved.append(str(dst))
    if moved:
        report["renamed_to"] = moved
    return report


# --------------------------------------------------------------------------- video / post


@command("video.encode", {"frames": "directory or file list", "out": "output path",
                         "codec": "mp4|webm|mkv|mov|avi|png_seq", "fps": "number",
                         "audio": "optional audio file", "resolution": "[w,h]"})
def _cmd_video_encode(session, args):
    from .. import video as VIDEO

    source = args.get("frames") or args.get("source") or _default_out(session, session.scene.name)
    out = args.get("out") or _default_out(session, f"{session.scene.name}.{args.get('codec', 'mp4')}")
    paths = [str(p) for p in source] if isinstance(source, (list, tuple)) else VIDEO.collect_frames(source)
    result = VIDEO.encode_sequence(paths, out, fps=float(args.get("fps", session.scene.fps or 24)),
                                  codec=str(args.get("codec", "mp4")),
                                  resolution=args.get("resolution"),
                                  audio=args.get("audio"))
    return result.to_dict()


@command("video.info", {"path": "clip or frame directory"})
def _cmd_video_info(session, args):
    from .. import video as VIDEO

    path = args.get("path")
    if not path:
        raise ValidationError("video.info needs 'path'")
    return VIDEO.video_info(path)


@command("video.probe", {})
def _cmd_video_probe(session, args):
    from .. import video as VIDEO

    return VIDEO.probe()


@command("post.process", {"path": "input image", "out": "output path",
                         "stages": "post stage list or dict", "view": "view transform"})
def _cmd_post_process(session, args):
    from .. import post as POST

    src = args.get("path")
    if not src or not os.path.exists(src):
        raise ValidationError(f"input image not found: {src!r}")
    img = np.asarray(_load_rgb(src), np.float32)
    spec = args.get("stages") or args.get("spec") or {}
    if isinstance(spec, list):
        spec = {"stages": spec}
    out = POST.process(img, spec, is_linear=bool(args.get("linear")))
    dst = args.get("out") or str(Path(src).with_name(Path(src).stem + "_post.png"))
    _save_rgb(out, dst)
    return {"input": src, "output": dst, "spec": spec, "stages": len(spec.get("stages", []))}


# --------------------------------------------------------------------------- streaming / jobs


@command("stream.plan", {"profile": "preview|draft|balanced|high|cinema", "samples": "int",
                        "pixels": "override pixel count"})
def _cmd_stream_plan(session, args):
    from ..memory import Budget, plan

    budget = Budget(**{k: v for k, v in (session.opts.get('budget') or {}).items()
                          if k in ('ram_mb', 'vram_mb', 'margin')})
    pl = plan(session.scene, budget, pixels_override=args.get("pixels"))
    return _jsonify(pl)


@command("stream.stats", {})
def _cmd_stream_stats(session, args):
    from ..streaming import AssetStream

    stream = getattr(session, "stream", None) or AssetStream()
    return _jsonify(stream.stats())


@command("job.list", {})
def _cmd_job_list(session, args):
    return {"jobs": session.jobs.list()}


@command("job.status", {"id": "job id"})
def _cmd_job_status(session, args):
    job = session.jobs.jobs.get(str(args.get("id")))
    if job is None:
        raise ValidationError(f"no such job {args.get('id')!r}", detail=list(session.jobs.jobs))
    return job.to_dict()


@command("job.wait", {"id": "job id", "timeout": "seconds"})
def _cmd_job_wait(session, args):
    job = session.jobs.wait(str(args["id"]), timeout=float(args.get("timeout", 600)))
    return job.to_dict()


@command("job.cancel", {"id": "job id"})
def _cmd_job_cancel(session, args):
    return session.jobs.cancel(str(args["id"])).to_dict()


# --------------------------------------------------------------------------- script (DSL)


@command("script.run", {"text": "command script", "stop_on_error": "bool"})
def _cmd_script(session, args):
    text = args.get("text") or args.get("script") or ""
    rows = _dsl.run_script(text, _Router(session), stop_on_error=bool(args.get("stop_on_error", True)))
    out = _jsonify(rows)
    return {"statements": len(out), "ok": all(r.get("ok") for r in out), "results": out}


# --------------------------------------------------------------------------- helpers


def np_array_point(loc) -> "Any":
    import numpy as np

    return np.asarray([float(x) for x in loc], np.float32).reshape(1, 3)


def _move_sidecar(src: str | Path, dst: Path) -> None:
    """Keep the encoder's ``<file>.mp4.json`` metadata beside the renamed clip."""
    old = Path(str(src) + ".json")
    if not old.exists():
        return
    try:
        doc = json.loads(old.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        doc = {}
    doc["path"] = str(dst)
    try:
        dst.with_suffix(dst.suffix + ".json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        old.unlink()
    except OSError:
        pass


def _world_points(scene, names) -> list:
    """Corner-ish point clouds for named objects, in world space.

    Primitives are stored declaratively (``primitive`` + ``params``) with no baked mesh, so framing
    has to build the geometry it needs. A cube costs microseconds; for a heavy generator the caller
    can pass an explicit ``points`` list instead of names.
    """
    import numpy as np

    from .. import geometry as GEO
    from .. import mathx

    chunks = []
    for name in names:
        ob = scene.object(name)
        verts = None
        if ob.mesh is not None and getattr(ob.mesh, "verts", None) is not None and len(ob.mesh.verts):
            verts = np.asarray(ob.mesh.verts, np.float32).reshape(-1, 3)
        elif ob.primitive:
            try:
                built = GEO.make_primitive(ob.primitive, ob.params or {})
                verts = np.asarray(built.verts, np.float32).reshape(-1, 3)
            except Exception:  # noqa: BLE001 - unknown/degenerate params must not break framing
                verts = None
        if verts is None or not len(verts):
            chunks.append(np_array_point(ob.location))
            continue
        M = mathx.compose_matrix(location=ob.location, rotation_euler=ob.rotation_euler,
                                scale=ob.scale, quaternion=ob.quaternion)
        chunks.append(np.asarray(mathx.transform_points(verts, M), np.float32))
    return chunks


def _concat(chunks):
    import numpy as np

    return np.concatenate([np.asarray(c, np.float32).reshape(-1, 3) for c in chunks])


def _load_rgb(path: str):
    try:
        from PIL import Image

        return np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0
    except Exception as exc:  # noqa: BLE001
        raise ValidationError(f"could not read image {path!r}: {exc}") from exc


def _save_rgb(img, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8)).save(path)
    except Exception:
        from ..backends.preview import _write_png_manual

        _write_png_manual(path, np.clip(img * 255.0, 0, 255).astype("uint8"))


def capabilities(**kwargs) -> dict:
    """Top-level capability document (also exposed as ``kartik.capabilities()``)."""
    from .schema import capabilities as cap

    return cap(**kwargs)


# --------------------------------------------------------------------------- aliasing


#: Natural-language names agents reach for, mapped onto the canonical command. The server answers a
#: wrong name with the closest legal ones, but the common synonyms are cheaper to accept outright than
#: to round-trip an error -- and an agent that gets "unknown command" twice starts improvising.
ALIASES: dict[str, str] = {
    "scene.create": "scene.new", "scene.build": "scene.recipe", "scene.recipe.build": "scene.recipe",
    "scene.doc": "scene.get", "scene.document": "scene.get", "scene.replace": "scene.set",
    "scene.open": "scene.load", "scene.blend": "scene.export_blend",
    "scene.sync": "scene.capture", "scene.grab": "scene.capture", "scene.read_blend": "scene.capture",
    "scene.blend_import": "scene.load", "scene.merge": "scene.import", "scene.append": "scene.import",
    "scene.summary": "scene.stats", "scene.info": "scene.stats", "scene.check": "scene.validate",
    "object.create": "object.add", "object.primitive.add": "object.primitive",
    "object.delete": "object.remove", "object.rename": "scene.apply", "object.transform": "object.move",
    "object.set_material": "material.set", "object.assign_material": "material.set",
    "mesh.primitive": "object.primitive",
    "material.create": "material.add", "material.preset": "material.add",
    "material.assign": "material.set", "material.use": "material.set",
    "camera.create": "camera.add", "camera.set_active": "camera.set", "camera.pick": "camera.set",
    "camera.frame_object": "camera.frame", "camera.autoframe": "camera.frame",
    "camera.animate": "camera.move", "camera.animate_move": "camera.move",
    "light.create": "light.add", "lights.add": "light.add", "lights.rig": "light.rig",
    "light.preset": "light.rig", "lights.preset": "light.rig", "light.rig.apply": "light.rig",
    "keyframe.add": "keyframe.set", "keyframe.create": "keyframe.set", "animate.keyframe": "keyframe.set",
    "animation.key": "keyframe.set",
    "render.image": "render.still", "render.frame": "render.still", "render.png": "render.still",
    "render.animation": "render.animation", "render.mp4": "render.animation",
    "render.run": "render.still", "render.quick": "render.preview", "render.viewport": "render.preview",
    "render.lowres": "render.thumbnail", "profile.set": "render.still",
    "physics.run": "physics.simulate", "physics.bake": "physics.simulate", "physics.rigid": "physics.simulate",
    "video.export": "video.encode", "video.render": "video.encode", "encode.video": "video.encode",
    "video.meta": "video.info", "post.apply": "post.process", "post.process_image": "post.process",
    "memory.plan": "stream.plan", "budget.plan": "stream.plan",
    # bare verbs so a KARTIK script reads like English (the DSL splits on the first token). No
    # "render": the documented shorthand is ``render still ...`` -> render.still, and a bare alias
    # would resolve first and hide the subcommand form. No "serve" either: the API server is started
    # by the CLI, not by a scene script.
    "build": "scene.recipe", "capture": "scene.capture", "animate": "render.animation",
    "encode": "video.encode",
    "jobs.list": "job.list", "job.status.get": "job.status", "task.list": "job.list",
    "undo": "session.undo", "redo": "session.redo", "history": "session.history",
    "script": "script.run", "run_script": "script.run", "batch": "scene.apply",
    "ping": "system.ping", "capabilities": "system.capabilities", "schema": "system.schema",
    "doctor": "system.doctor", "machine": "system.machine",
}


def canonical(name: str) -> str:
    """Resolve a command name through the synonym table."""
    seen = set()
    out = name
    while out in ALIASES and out not in seen:
        seen.add(out)
        out = ALIASES[out]
    return out


class _Router:
    """Adapts a :class:`~kartik.ai.session.Session` to the ``studio.call`` interface the DSL wants."""

    def __init__(self, session):
        self.session = session

    def call(self, cmd: str, args: dict | None = None, *, source: str = "script"):
        name = canonical(str(cmd))
        fn = COMMANDS.get(name)
        if fn is None:
            raise ValidationError(f"unknown command {cmd!r}",
                                 detail={"did_you_mean": _closest(name, [*COMMANDS, *ALIASES]),
                                         "hint": "run system.capabilities for the full command list"})
        out = fn(self.session, dict(args or {}))
        if isinstance(out, dict) and out.get("ok") is False:
            raise ValidationError(str(out.get("error", out)))
        return _jsonify(out)
