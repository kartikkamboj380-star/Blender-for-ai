# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Preset library: material recipes, world looks, render profiles and scene recipes.

Presets are *data*, not code paths -- an agent can read the whole catalogue via
``kas.presets(kind="material")`` and compose them, and can override any field
(``material_preset("brushed_steel", roughness=0.6)``).
"""

from __future__ import annotations

import copy
from typing import Any

from .errors import ValidationError
from .scene import MaterialSpec, SceneSpec, TextureSpec, new_scene

__all__ = ["material_preset", "list_presets", "world_preset", "profile_preset",
           "PROFILES", "WORLD_PRESETS", "scene_recipe", "list_recipes", "apply_profile", "register_preset"]

_EXTRA_MATERIALS: dict[str, dict] = {}

# Render/quality profiles: everything the pipeline needs to trade cost against fidelity.
PROFILES: dict[str, dict[str, Any]] = {
    "preview": {
        "engine": "preview", "resolution": [640, 360], "samples": 16, "denoise": True,
        "percentage": 100, "adaptive_threshold": 0.05, "description":
            "Built-in software renderer; instant feedback loops for the agent, no GPU/engine cost.",
    },
    "draft": {
        "engine": "cycles", "resolution": [1280, 720], "samples": 32, "denoise": True,
        "adaptive_threshold": 0.05, "persistent_data": True, "description":
            "Fast Cycles pass for blocking/continuity review.",
    },
    "balanced": {
        "engine": "cycles", "resolution": [1920, 1080], "samples": 96, "denoise": True,
        "adaptive_threshold": 0.02, "persistent_data": True, "description":
            "Default production look: clean, denoised, ~seconds per frame on CPU.",
    },
    "high": {
        "engine": "cycles", "resolution": [2560, 1440], "samples": 256, "denoise": True,
        "adaptive_threshold": 0.01, "max_bounces": 10, "description":
            "Hero stills / short clips with reflections and global illumination.",
    },
    "cinema": {
        "engine": "cycles", "resolution": [3840, 2160], "samples": 512, "denoise": True,
        "adaptive_threshold": 0.005, "max_bounces": 12, "format": "PNG",
        "description": "4K UHD delivery, full GI, ACES/AgX grading, FFmpeg H.264 encode.",
    },
}

WORLD_PRESETS: dict[str, dict] = {
    "studio_void": {"color": "#050505", "strength": 0.35},
    "studio_soft": {"color": "#c9ccd2", "strength": 0.8},
    "overcast": {"color": "#b8c2cc", "strength": 1.15},
    "golden_hour": {"sky": {"kind": "nishita", "sun_elevation": 8.0, "sun_rotation": 120.0,
                            "dust_density": 3.5, "air_density": 1.2}},
    "blue_hour": {"sky": {"kind": "nishita", "sun_elevation": -4.0, "sun_rotation": 200.0,
                          "dust_density": 6.0}},
    "midday": {"sky": {"kind": "nishita", "sun_elevation": 62.0, "sun_rotation": 175.0,
                       "dust_density": 1.0}},
    "night_moon": {"color": "#0a1020", "strength": 0.12},
    "gradient_dusk": {
        "color": "#161a2b", "strength": 1.0,
        "world_texture": {"kind": "gradient", "scale": 1.0, "axis": "z", "coords": "normal",
                          "ramp": [[0.0, 0.02, 0.02, 0.05], [0.55, 0.12, 0.09, 0.18],
                                   [0.75, 0.55, 0.28, 0.18], [1.0, 0.95, 0.72, 0.45]]},
    },
    "cyberpunk": {
        "color": "#0a0714", "strength": 0.5,
        "volume": {"density": 0.035, "anisotropy": 0.55, "color": [0.35, 0.5, 0.9]},
    },
    "fog_morning": {
        "color": "#9fb0bd", "strength": 1.0,
        "volume": {"density": 0.06, "anisotropy": 0.3, "color": [0.85, 0.9, 0.95]},
    },
}


def list_presets() -> dict[str, list[str]]:
    from .materials import MATERIAL_PRESETS

    return {
        "material": sorted(set(MATERIAL_PRESETS) | set(_EXTRA_MATERIALS)),
        "world": sorted(WORLD_PRESETS),
        "profile": sorted(PROFILES),
        "recipe": sorted(RECIPES),
    }


def material_preset(preset: str, /, **overrides) -> MaterialSpec:
    """Instantiate a material by preset name with optional field overrides.

    ``preset`` is positional-only so ``name=`` can rename the instance -- agents use
    ``material_preset("default", name="concrete_floor", ...)`` to derive variants.
    """
    from .materials import MATERIAL_PRESETS

    registry = {**MATERIAL_PRESETS, **_EXTRA_MATERIALS}
    if preset not in registry:
        raise ValidationError(f"unknown material preset {preset!r}", detail=sorted(registry))
    spec = copy.deepcopy(registry[preset])
    spec.setdefault("name", preset)        # a preset must carry its identity, not "material"
    spec.update(overrides or {})
    if "textures" in spec and isinstance(spec["textures"], dict):
        spec["textures"] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in spec["textures"].items()}
    return MaterialSpec.from_dict(spec)


def register_preset(kind: str, name: str, payload: dict) -> None:
    """Let an agent persist a look it discovered, so later calls can reuse it by name."""
    if kind != "material":
        raise ValidationError("register_preset currently supports kind='material'")
    _EXTRA_MATERIALS[name] = payload


def apply_world(scene: SceneSpec, name: str, **overrides) -> dict:
    from .scene import WorldSpec

    if name not in WORLD_PRESETS:
        raise ValidationError(f"unknown world preset {name!r}", detail=sorted(WORLD_PRESETS))
    data = {**copy.deepcopy(WORLD_PRESETS[name]), **overrides}
    tex = data.pop("world_texture", None)
    scene.world = WorldSpec(**{k: v for k, v in data.items() if k in {f.name for f in _wf()}})
    if tex:
        m = scene.material("__world_emission__", create=True)
        m.textures["emission"] = TextureSpec.from_dict(tex)
        m.emission_strength = 1.0
        scene.world.strength = 0.0
    return {"world": name, "strength": scene.world.strength, "hdri": scene.world.hdri}


def _wf():
    from .scene import WorldSpec

    return WorldSpec.__dataclass_fields__.values()


def profile_preset(scene: SceneSpec, name: str, **overrides) -> dict:
    """Apply a quality/cost profile to a scene document."""
    if name not in PROFILES:
        raise ValidationError(f"unknown profile {name!r}", detail=sorted(PROFILES))
    p = {**PROFILES[name], **overrides}
    r = scene.render
    r.engine = p.get("engine", r.engine)
    r.samples = int(p.get("samples", r.samples))
    r.denoise = bool(p.get("denoise", r.denoise))
    r.adaptive_threshold = float(p.get("adaptive_threshold", r.adaptive_threshold))
    if "resolution" in p:
        r.resolution = [int(x) for x in p["resolution"]]
    if "percentage" in p:
        r.percentage = int(p["percentage"])
    if "max_bounces" in p:
        r.max_bounces = int(p["max_bounces"])
    if "format" in p:
        r.format = p["format"]
    r.persistent_data = bool(p.get("persistent_data", r.persistent_data))
    scene.pipeline.profile = name
    return {"profile": name, "engine": r.engine, "resolution": list(r.resolution),
            "samples": r.samples, "description": p.get("description", "")}


# --------------------------------------------------------------------------- scene recipes

RECIPES: dict[str, dict] = {
    "product_turntable": {
        "description": "Studio product shot: object on a cyclorama with a three-point rig, "
                       "orbiting camera -- the classic AI-generated hero clip.",
        "build": "product_turntable",
    },
    "sci_corridor": {
        "description": "Corridor of emissive panels with volumetric fog and a dolly shot.",
        "build": "sci_corridor",
    },
    "terrain_flyover": {
        "description": "Procedural terrain with a camera fly-through (LOD + streaming demo).",
        "build": "terrain_flyover",
    },
    "physics_drop": {
        "description": "Rigid-body drop test: 40 instanced shapes, deterministic simulation.",
        "build": "physics_drop",
    },
    "material_study": {
        "description": "Grid of spheres showing every material preset under one HDRI-like rig.",
        "build": "material_study",
    },
}


def list_recipes() -> list[str]:
    return sorted(RECIPES)


def apply_profile(spec, profile: str, *, override_keys: tuple[str, ...] | None = None) -> SceneSpec:
    """Push a named quality profile onto a scene's render block (in place).

    Agents call this instead of hand-setting samples/resolution, so "make it a draft pass" is one
    operation and the cost knobs stay internally consistent (e.g. a lower adaptive threshold is
    pointless if the sample count was not raised to match).
    """
    if profile not in PROFILES:
        raise ValidationError(f"unknown profile {profile!r}", detail=sorted(PROFILES))
    cfg = PROFILES[profile]
    r = spec.render
    keys = override_keys or tuple(k for k in cfg if k != "description")
    for key in keys:
        value = cfg[key]
        if key == "resolution":
            r.resolution = list(value)
        elif key == "adaptive":
            r.adaptive_sampling = bool(value)
        elif hasattr(r, key):
            setattr(r, key, value)
    r.custom["profile"] = profile
    spec.pipeline.profile = profile
    return spec


def scene_recipe(name: str, **kwargs) -> SceneSpec:
    """Build a complete, render-ready scene document from a named recipe.

    Options are validated against the recipe's own signature. The builders end in ``**kwargs`` for
    forward compatibility, which meant a misspelt option (``lenght=40``) was quietly dropped and the
    agent received a plausible-looking scene of the default size -- the worst possible failure for a
    caller that cannot see the render.
    """
    import inspect

    if name not in RECIPES:
        raise ValidationError(f"unknown recipe {name!r}", detail=list_recipes())
    from . import recipes

    fn = getattr(recipes, RECIPES[name]["build"])
    sig = inspect.signature(fn)
    legal = {k for k, v in sig.parameters.items()
             if v.kind in (v.POSITIONAL_OR_KEYWORD, v.KEYWORD_ONLY)}
    unknown = sorted(set(kwargs) - legal)
    if unknown:
        raise ValidationError(
            f"unknown option(s) for recipe {name!r}: {', '.join(unknown)}",
            detail={"legal": sorted(legal),
                    "defaults": {k: sig.parameters[k].default for k in sorted(legal)}},
        )
    return fn(**kwargs)
