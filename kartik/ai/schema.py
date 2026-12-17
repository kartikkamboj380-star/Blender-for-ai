# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Machine-readable description of everything KAS accepts.

An LLM agent is the primary user of this software, so the schema is a first-class deliverable rather
than documentation: :func:`capabilities` returns one JSON document that tells an agent which commands
exist, what arguments they take, which enum values are legal, and what the machine it is talking to can
actually afford. Good answers come from grounding; this is the grounding.

Nothing here is generated at request time from scratch -- the expensive parts (scene schema, op
catalogue) are cached, and ``capabilities()`` is safe to call on every turn.
"""

from __future__ import annotations

import inspect
from typing import Any

__all__ = ["scene_schema", "command_schema", "capabilities", "CATALOG", "SCENE_VERSION"]

SCENE_VERSION = 3
_CACHE: dict[str, Any] = {}


def scene_schema() -> dict:
    """JSON-schema-ish description of the SceneSpec document, derived from the dataclasses.

    Derived rather than hand-written so it cannot drift from ``kartik.scene`` -- the fields, defaults
    and enums an agent sees are exactly what the validator will enforce.
    """
    if "scene" in _CACHE:
        return _CACHE["scene"]
    from dataclasses import fields, is_dataclass

    from .. import scene as S

    def describe(dc, depth: int = 0) -> dict:
        out: dict[str, Any] = {}
        for f in fields(dc):
            default = f.default if f.default is not inspect._empty else (
                f.default_factory() if f.default_factory is not inspect._empty else None)  # type: ignore[misc]
            if callable(default):
                default = None
            kind = f.name
            if is_dataclass(default.__class__ if default is not None else type(None)) and depth < 2:
                out[kind] = {"type": "object", "fields": describe(type(default), depth + 1)}
                continue
            hint = str(f.type)
            if "list" in hint or "Sequence" in hint:
                out[kind] = {"type": "array", "default": default}
            elif "dict" in hint:
                out[kind] = {"type": "object", "default": default}
            elif "float" in hint:
                out[kind] = {"type": "number", "default": default}
            elif "int" in hint:
                out[kind] = {"type": "integer", "default": default}
            elif "bool" in hint:
                out[kind] = {"type": "boolean", "default": default}
            else:
                out[kind] = {"type": "any", "default": default}
        return out

    schema = {
        "format": "kas.scene",
        "version": SCENE_VERSION,
        "encoding": ["json", "ksn1 (zlib+base64 of the same json)"],
        "root": {
            "name": "string",
            "objects": "[ObjectSpec]",
            "materials": "{name: MaterialSpec}",
            "world": "WorldSpec",
            "render": "RenderSettings",
            "memory": "MemoryPolicy",
            "pipeline": "PipelineSpec",
            "camera": "name of the active camera object",
            "frame_start": "int",
            "frame_end": "int",
            "fps": "int",
        },
        "ObjectSpec": {f.name: (str(f.type).replace("typing.", "") or "any")
                       for f in fields(S.ObjectSpec)},
        "MaterialSpec": {f.name: (str(f.type).replace("typing.", "") or "any")
                         for f in fields(S.MaterialSpec)},
        "WorldSpec": {f.name: (str(f.type).replace("typing.", "") or "any") for f in fields(S.WorldSpec)},
        "RenderSettings": {f.name: (str(f.type).replace("typing.", "") or "any")
                           for f in fields(S.RenderSettings)},
        "PipelineSpec": {f.name: (str(f.type).replace("typing.", "") or "any")
                         for f in fields(S.PipelineSpec)},
        "MemoryPolicy": {f.name: (str(f.type).replace("typing.", "") or "any")
                         for f in fields(S.MemoryPolicy)},
        "enums": {
            "object.kind": list(S.ObjectSpec.KINDS),
            "render.engine": list(S.RenderSettings.ENGINES),
            "render.device": ["auto", "cpu", "gpu", "cuda", "optix", "hip", "metal", "oneapi"],
            "render.format": list(S.RenderSettings.FORMATS),
            "render.color_management": ["AgX", "Filmic", "Standard", "Khronos PBR Neutral",
                                       "Khronos PBR to Rec.709 (Movie)"],
            "pipeline.profile": list(S.PipelineSpec.PROFILES),
            "keyframe.interpolation": ["bezier", "linear", "constant", "ease", "back", "bounce",
                                      "elastic", "expo"],
            "fcurve.extrapolation": ["hold", "cycle", "cycle_relative", "mirror"],
            "light.type": ["sun", "point", "spot", "area", "area_disk", "area_rect"],
        },
        "units": {"length": "metres", "rotation": "radians", "lens": "mm",
                 "light_energy": "watts (sun: W/m^2 irradiance)", "color": "linear 0..1 or '#rrggbb'"},
        "example": _example_scene(),
    }
    _CACHE["scene"] = schema
    return schema


def _example_scene() -> dict:
    return {
        "name": "example",
        "frame_start": 1, "frame_end": 48, "fps": 24, "camera": "cam",
        "objects": [
            {"name": "floor", "kind": "mesh", "primitive": "plane", "params": {"size": 20},
             "material": "marble"},
            {"name": "vase", "kind": "mesh", "primitive": "lathe", "params": {"segments": 48},
             "location": [0, 0, 0], "material": "brass",
             "fcurves": [{"data_path": "rotation_euler[2]",
                         "keys": [{"frame": 1, "value": 0.0},
                                  {"frame": 48, "value": 6.283, "interpolation": "linear"}]}]},
            {"name": "key", "kind": "light", "light": {"type": "area", "energy": 320,
                                                       "color": "#fff1dd"},
             "location": [3, -3, 4], "rotation_euler": [0.6, 0.1, 0.7]},
            {"name": "cam", "kind": "camera", "location": [5.5, -5.5, 2.6],
             "rotation_euler": [1.3, 0.0, 0.75],
             "camera": {"lens": 50, "dof": True, "aperture_fstop": 2.8, "focus_object": "vase"}},
        ],
        "materials": {"marble": {"base_color": "#f2f2f4", "roughness": 0.12},
                     "brass": {"base_color": "#b5812b", "metallic": 1.0, "roughness": 0.22}},
        "world": {"color": "#0b0c10", "strength": 0.6},
        "render": {"engine": "cycles", "samples": 96, "resolution": [1920, 1080], "denoise": True},
    }


def command_schema() -> dict:
    """Every command, its arguments, and a one-line description, for agent grounding."""
    if "commands" in _CACHE:
        return _CACHE["commands"]
    from .commands import COMMANDS, COMMAND_HELP

    out = {}
    for name in sorted(COMMANDS):
        fn = COMMANDS[name]
        doc = (getattr(fn, "__doc__", "") or "").strip()
        out[name] = {"summary": doc.splitlines()[0] if doc else "",
                    "args": COMMAND_HELP.get(name, {})}
    _CACHE["commands"] = out
    return out


def CATALOG() -> dict:
    """Everything the agent can name: presets, primitives, ops, engines, codecs."""
    if "catalog" in _CACHE:
        return _CACHE["catalog"]
    from .. import geometry as GEO
    from .. import materials as MAT
    from ..camera import LENS_PRESETS, MOVE_PRESETS
    from ..lights import RIG_NAMES
    from .. pipeline import BACKEND_ORDER
    from .. post import STAGES
    from .. presets import PROFILES, RECIPES, WORLD_PRESETS
    from .. procedural import GENERATORS
    from .. video import CODECS
    from ..ops import OP_NAMES

    catalog = {
        "primitives": sorted(GEO.PRIMITIVES),
        "materials": sorted(MAT.MATERIAL_PRESETS),
        "lenses": dict(LENS_PRESETS),
        "camera_moves": sorted(MOVE_PRESETS),
        "light_rigs": sorted(RIG_NAMES),
        "render_profiles": sorted(PROFILES),
        "scene_recipes": sorted(RECIPES),
        "world_presets": sorted(WORLD_PRESETS),
        "procedural_generators": sorted(GENERATORS),
        "post_stages": sorted(STAGES),
        "video_codecs": sorted(CODECS),
        "backends": list(BACKEND_ORDER),
        "ops": list(OP_NAMES),
    }
    _CACHE["catalog"] = catalog
    return catalog


def capabilities(*, include_schema: bool = False, live: bool = True) -> dict:
    """The full capability document. ``live=False`` skips the machine/render probes."""
    from .. import __version__ as version
    from ..bootstrap import blender_version, have_blender, stub_status
    from ..native_bridge import info as native_info
    from . import dsl
    from .commands import ALIASES

    out = {
        "product": "KARTIK AI STUDIO",
        "version": version,
        "protocol": {"kind": "kas.command", "batch": True, "idl": "kas.session",
                    "transports": ["json-rpc over http", "json lines over stdio", "python api"],
                    "script_language": {"statements": list(dsl.STATEMENTS),
                                        "expressions": "restricted-AST math/logic",
                                        "safe_functions": sorted(dsl._SAFE_FUNCS)}},
        "blender": {"installed": have_blender(), "version": blender_version() if have_blender() else None,
                    "stub": stub_status()},
        "native": native_info(),
        "catalog": CATALOG(),
        "commands": command_schema(),
        "ops": _ops_fields(),
        # aliases belong in the discovery document: an agent that tries object.create must be able to
        # see that the spelling is supported (and what it resolves to) instead of guessing
        "aliases": dict(sorted(ALIASES.items())),
        "op_aliases": _op_aliases(),
        "counts": {**{k: len(v) for k, v in CATALOG().items()}, "aliases": len(ALIASES)},
    }
    # "ops" in the catalogue above is the *callable* surface (25 canonical names plus the underscore
    # spellings that dispatch to them), while counts.ops is the canonical list -- reporting only one
    # number made the two disagree, and an agent could not tell whether object_add was legal.
    out["counts"]["op_aliases"] = len(out["op_aliases"])
    out["counts"]["ops_callable"] = len(out["ops"])
    if include_schema:
        out["scene_schema"] = scene_schema()
    if live:
        try:
            from ..pipeline import quick_facts

            out["machine"] = quick_facts()
        except Exception as exc:  # noqa: BLE001 - capability discovery must never be the failing step
            out["machine"] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def _op_aliases() -> dict[str, str]:
    """``{alias: canonical}`` for the scene-op spellings that are not canonical names.

    Read back out of ``ops.describe()``, which already labels alias entries (``params == ["alias"]``,
    summary ``"alias of set"``), so this cannot fall out of step with the dispatcher.
    """
    from ..ops import OP_NAMES, OPS

    canonical = {OPS[name]: name for name in OP_NAMES if name in OPS}
    return {name: canonical[fn] for name, fn in sorted(OPS.items())
            if name not in OP_NAMES and fn in canonical}


def _ops_fields() -> list[dict]:
    """Op catalogue with the argument names each handler actually reads."""
    from ..ops import describe

    return describe()
