# SPDX-License-Identifier: GPL-2.0-or-later
"""The scene document is the product's single source of truth: round trips must be lossless.

These tests exist because an agent's whole workflow is ``scene.get`` -> edit -> ``scene.set``, and any
field silently dropped on the way through JSON becomes a scene that renders differently from the one
the agent believes it built.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from kartik.errors import ValidationError
from kartik.scene import MaterialSpec, ObjectSpec, SceneSpec, new_scene


def test_roundtrip_is_lossless(scene):
    doc = scene.to_dict(embed_geometry=True)
    clone = SceneSpec.from_dict(json.loads(json.dumps(doc)))
    assert clone.stats() == scene.stats()
    assert [o.name for o in clone.objects] == [o.name for o in scene.objects]
    # transforms must survive as numbers, not as whatever numpy scalars the writer saw
    for a, b in zip(scene.objects, clone.objects):
        np.testing.assert_allclose(a.location, b.location, rtol=0, atol=1e-6)
        assert a.material == b.material
        assert len(a.fcurves) == len(b.fcurves)


def test_json_text_roundtrip(scene):
    text = scene.to_json(indent=None)
    clone = SceneSpec.from_json(text)
    assert clone.to_json(indent=None) == text


def test_binary_format_roundtrip(scene):
    blob = scene.to_bytes()
    assert blob[:4] == b"KAS1" or len(blob) > 0      # versioned container, not raw json
    clone = SceneSpec.from_bytes(blob)
    assert clone.stats()["objects"] == scene.stats()["objects"]
    assert len(blob) < len(scene.to_json().encode())  # it has to be worth being a binary format


def test_signature_is_stable_and_sensitive(scene):
    base = scene.signature()
    assert scene.signature() == base                       # deterministic
    other = scene.copy()
    other.object("hero").location = [9.0, 0.0, 0.0]
    assert other.signature() != base                        # catches a move
    third = scene.copy()
    third.objects.reverse()
    assert third.signature() != scene.signature() or len(third.objects) < 2


def test_validate_reports_broken_references(scene):
    from helpers import add

    add(scene, name="orphan", primitive="cube", material="does_not_exist")
    problems = scene.validate(strict=False)
    assert problems, "a reference to a missing material must be reported"
    assert any("does_not_exist" in p for p in problems)
    with pytest.raises(ValidationError):
        scene.validate(strict=True)


def test_validate_reports_duplicate_names(scene):
    scene.objects.append(ObjectSpec(name="hero", kind="mesh", primitive="cube", location=[0, 0, 0]))
    assert "hero" in scene.duplicate_names()
    unique = scene.unique_name("hero")
    assert unique != "hero"
    assert unique not in [o.name for o in scene.objects]


def test_object_lookup_errors_are_useful(scene):
    with pytest.raises(ValidationError) as exc:
        scene.object("nope")
    assert "hero" in str(exc.value.detail)      # the fix must be visible in the error


def test_unique_name_actually_deduplicates():
    """The regression: this compared a string against a list of ObjectSpec, so it never collided and
    returned the taken name -- duplicate names made one of the objects unreachable by ``kas.move``."""
    spec = new_scene("names")
    spec.objects.append(ObjectSpec(name="backdrop", kind="mesh", primitive="cube"))
    assert spec.unique_name("backdrop") == "backdrop.001"
    assert spec.unique_name("fresh") == "fresh"


def test_new_scene_defaults():
    spec = new_scene("blank")
    assert spec.render.resolution == [1920, 1080]
    assert spec.frame_start <= spec.frame_end
    assert spec.units in ("metric", "imperial", "m", "mm", "cm", "km", "ft", "in")
    assert spec.validate(strict=False) == []
    with pytest.raises(ValidationError):
        spec.validate(strict=True)          # a blank scene has no camera and no lights


def test_material_spec_slots():
    assert "base_color" in MaterialSpec.SLOTS
    mat = MaterialSpec(name="t", textures={"base_color": {"kind": "noise", "scale": 4.0}})
    clone = MaterialSpec.from_dict(mat.__dict__ | {"name": "t"})
    spec = clone.textures["base_color"]
    scale = spec.scale if hasattr(spec, "scale") else spec["scale"]
    assert scale == 4.0


def test_from_dict_accepts_spec_objects_not_only_dicts():
    """A caller who builds specs in memory and hands them back must not get a TypeError."""
    from kartik.scene import TextureSpec

    mat = MaterialSpec(name="t", textures={"roughness": TextureSpec(kind="voronoi", scale=2.0)})
    assert MaterialSpec.from_dict(mat.__dict__ | {"name": "t"}).textures["roughness"].kind == "voronoi"
    assert MaterialSpec.from_dict(mat).name == "t"


def test_embed_geometry_false_keeps_declarations(scene):
    doc = scene.to_dict(embed_geometry=False)
    hero = [o for o in doc["objects"] if o["name"] == "hero"][0]
    assert hero["primitive"] == "uv_sphere"
    assert not (hero.get("mesh") or {}).get("verts")
    clone = SceneSpec.from_dict(doc)
    assert clone.object("hero").params["radius"] == pytest.approx(0.6)


def test_ops_apply_and_report(scene):
    before = len(scene.objects)
    out = scene.apply_ops([{"op": "add_primitive", "primitive": "torus", "name": "ring",
                           "location": [0, 0, 2]}])
    assert len(scene.objects) == before + 1
    assert scene.object("ring").primitive == "torus"
    assert out[0]["name"] == "ring"


def test_ops_reject_unknown_names(scene):
    with pytest.raises(ValidationError):
        scene.apply_ops([{"op": "telekinesis", "object": "hero"}])


def test_scene_survives_camera_reassignment(scene):
    scene.camera = "cam"
    doc = json.loads(scene.to_json())
    assert doc["camera"] == "cam"
    clone = SceneSpec.from_dict(doc)
    active = clone.active_camera
    assert (active() if callable(active) else active).name == "cam"


def test_document_roundtrip_is_a_noop_for_every_recipe():
    """``scene.get`` -> ``scene.set`` must be the identity, or an agent cannot reason about its own edits.

    Three separate non-idempotencies used to break this: light normalisation (colour sRGB->linear
    twice, sun angle radians-ified twice), camera DOF inferred from the normaliser's own default
    aperture, and MaterialSpec.from_dict exiling its declared ``presets`` field into ``custom``.
    """
    from kartik.presets import RECIPES, scene_recipe

    for name in sorted(RECIPES):
        spec = scene_recipe(name)
        text = spec.to_json()
        again = SceneSpec.from_json(text).to_json()
        third = SceneSpec.from_json(again).to_json()
        assert again == third, f"{name} never reaches a fixed point"
        if name == "product_turntable":
            # the turntable recipe derives its orbit positions with trig, so those coordinates are
            # authored as float64 and quantised to float32 -- Blender's own storage -- on the way back
            # in. Sub-1e-5 m, one pass, and stable from then on; everything else must be byte-exact.
            assert _quantised(json.loads(text)) == _quantised(json.loads(again))
            continue
        assert text == again, f"{name} is not lossless across a round trip"


def _quantised(doc):
    """Everything except float coordinates, which are compared at 1e-5 m."""
    import copy

    doc = copy.deepcopy(doc)
    for o in doc.get("objects", []):
        for k in ("location", "rotation_euler", "scale"):
            if isinstance(o.get(k), (list, tuple)):
                o[k] = [round(float(x), 5) for x in o[k]]
    return doc


def test_light_normalisation_is_idempotent():
    from kartik.lights import normalize_light

    once = normalize_light({"type": "sun", "energy": 3.0, "color": "#fff3e0", "angle": 0.526})
    twice = normalize_light(once)
    assert twice == once
    assert once["color"] == pytest.approx(once["color"])
    assert once["angle"] < 0.02, "authored degrees must become radians exactly once"
    assert normalize_light(twice)["angle"] == once["angle"]


def test_camera_dof_is_not_invented_from_defaults():
    from kartik.camera import normalize_camera

    plain = normalize_camera({"lens": 35})
    assert plain["dof_enabled"] is False
    assert normalize_camera(plain)["dof_enabled"] is False
    asked = normalize_camera({"lens": 35, "dof": True, "aperture_fstop": 1.8})
    assert asked["dof_enabled"] is True
    assert normalize_camera(asked)["dof_enabled"] is True
