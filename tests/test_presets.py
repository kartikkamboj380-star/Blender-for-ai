"""Curated presets and recipes: they are what an agent reaches for first, so they must build."""
from __future__ import annotations

import pytest

from kartik.errors import ValidationError
from kartik.presets import (RECIPES, apply_profile, apply_world, list_presets, list_recipes,
                           material_preset, profile_preset, register_preset, scene_recipe)
from kartik.scene import SceneSpec, new_scene


def test_catalogues_are_discoverable():
    catalog = list_presets()
    assert set(catalog) >= {"material", "world", "profile", "recipe"}
    assert catalog["recipe"] == list_recipes()
    for name in ("brass", "glass", "skin"):
        assert name in catalog["material"], f"{name} missing from the material catalogue"


def test_every_material_preset_builds_a_valid_spec():
    for name in sorted(list_presets()["material"]):
        mat = material_preset(name)
        assert mat.name, name
        assert 0.0 <= float(mat.roughness) <= 1.0, f"{name} roughness out of range"
        assert 0.0 <= float(mat.metallic) <= 1.0, f"{name} metallic out of range"


def test_material_preset_overrides_are_applied():
    mat = material_preset("brass", roughness=0.05, base_color=(0.1, 0.9, 0.2))
    assert mat.roughness == pytest.approx(0.05)
    assert tuple(round(c, 3) for c in mat.base_color) == (0.1, 0.9, 0.2)
    with pytest.raises(ValidationError):
        material_preset("not_a_material")


def test_every_world_preset_applies():
    for name in sorted(list_presets()["world"]):
        spec = new_scene(f"world_{name}")
        apply_world(spec, name)
        assert spec.world.strength >= 0.0
        payload = SceneSpec.from_json(spec.to_json()).world
        assert payload.strength == pytest.approx(float(spec.world.strength))


def test_render_profiles_are_ordered_and_applied():
    order = sorted(list_presets()["profile"])
    spans = {}
    for name in order:
        spec = new_scene(f"profile_{name}")
        profile_preset(spec, name)
        spans[name] = (int(spec.render.samples), list(spec.render.resolution))
    ladder = [spans[n][0] for n, _ in sorted(spans.items(), key=lambda kv: kv[1][0])]
    assert ladder == sorted(ladder), "profiles must form a quality ladder"
    pixels = {n: sp[1][0] * sp[1][1] for n, sp in spans.items()}
    assert pixels["preview"] < pixels["cinema"], "preview must be cheaper than cinema end to end"
    spec = scene_recipe("product_turntable")
    apply_profile(spec, "preview")
    assert spec.render.samples < 96
    apply_profile(spec, "cinema", override_keys=("samples",))
    assert spec.render.samples > 96


def test_unknown_preset_names_raise_with_the_legal_list():
    for fn, args in ((scene_recipe, ("no_such_recipe",)), (apply_world, (new_scene("w"), "no_world")),
                     (profile_preset, (new_scene("p"), "no_profile")),
                     (material_preset, ("no_material",))):
        with pytest.raises(ValidationError) as exc:
            fn(*args)
        assert exc.value.code == "validation_error"
        assert exc.value.detail, "an unknown preset must list the legal names"


def test_recipes_build_renderable_scenes():
    for name in sorted(RECIPES):
        spec = scene_recipe(name)
        assert isinstance(spec, SceneSpec) and len(spec.objects) >= 5, name
        assert spec.cameras(), f"{name} has no camera"
        lit = bool(spec.lights()) or spec.world.strength > 0.01 or any(
            getattr(m, "emission_strength", 0) > 0 for m in spec.materials.values())
        assert lit, f"{name} has no lights, no emissive material and a dark world"
        spec.validate(strict=True)                 # must be renderable as authored
        for o in spec.objects:                     # every material slot must resolve
            if o.material:
                assert o.material in spec.materials, f"{name}: {o.name} -> {o.material}"


def test_register_preset_is_honoured():
    register_preset("material", "kartik_test_alloy", {"base_color": (0.3, 0.35, 0.9),
                                                      "metallic": 1.0, "roughness": 0.15})
    assert "kartik_test_alloy" in list_presets()["material"]
    mat = material_preset("kartik_test_alloy")
    assert mat.metallic == pytest.approx(1.0)


def test_recipe_kwargs_reach_the_scene():
    spec = scene_recipe("product_turntable", seconds=2.0, fps=12)
    assert spec.frame_end == pytest.approx(24, abs=1)
    assert spec.fps == 12
    big = scene_recipe("sci_corridor", length=40.0)
    short = scene_recipe("sci_corridor", length=10.0)
    far = lambda sp: max(abs(float(o.location[1])) for o in sp.objects)
    assert far(big) > far(short) * 1.5, "corridor length must change the geometry"


def test_misspelt_recipe_option_is_an_error_not_a_silent_default():
    """The builders end in **kwargs, so a typo used to be dropped on the floor: the agent got a
    plausible scene at the default size and no way to know its instruction was ignored."""
    with pytest.raises(ValidationError) as exc:
        scene_recipe("sci_corridor", lenght=40)
    assert "lenght" in str(exc.value)
    assert "length" in exc.value.detail["legal"]
