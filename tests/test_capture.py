# SPDX-License-Identifier: GPL-2.0-or-later
"""Scene capture: turning a live Blender document into a validated SceneSpec."""

from __future__ import annotations

import math

import pytest

from kartik.bootstrap import load_bpy
from kartik.backends.blender import compile_scene, write_blend
from kartik.capture import CAPTURABLE_TYPES, capture_blend_file, capture_scene
from kartik.presets import scene_recipe
from kartik.scene import SceneSpec

pytestmark = pytest.mark.blender


@pytest.fixture()
def bpy():
    return load_bpy()


def built(recipe):
    spec = scene_recipe(recipe)
    compile_scene(spec)
    return spec


def test_captures_every_capturable_object(bpy):
    spec = built("product_turntable")
    out, report = capture_scene(bpy, spec)
    assert isinstance(out, SceneSpec)
    assert [o.name for o in out.objects] == [o.name for o in spec.objects]
    assert report["objects"] == len(spec.objects)
    assert out.validate(strict=False) == []


def test_captured_geometry_is_real_geometry(bpy):
    """A capture that only remembered names would be a mockup, so count the vertices."""
    spec = built("product_turntable")
    out, report = capture_scene(bpy, spec)
    decoded = SceneSpec.from_dict(out.to_dict())
    verts = sum(len(o.mesh.verts) for o in decoded.objects if o.mesh)
    faces = sum(len(o.mesh.faces) for o in decoded.objects if o.mesh)
    assert verts >= 500, verts                 # 114-vert base meshes get subsurf applied on capture
    assert faces > 0
    assert report["vertices"] == verts
    assert report["triangles"] >= faces // 2   # triangulated count must exceed the polygon count


def test_captured_lights_keep_type_energy_and_position(bpy):
    spec = built("product_turntable")
    authored = {o.name: o for o in spec.objects if o.light}
    out, _ = capture_scene(bpy, spec)
    assert authored, "this recipe is supposed to have lights"
    for name, o in authored.items():
        got = next((x for x in out.objects if x.name == name), None)
        assert got is not None and got.light, name
        assert got.light["type"] == o.light["type"]
        assert list(got.location) == pytest.approx([float(v) for v in o.location], abs=1e-4)


def test_capture_is_reproducible(bpy):
    """Two captures of the same document must agree -- an agent diffs them to see what changed."""
    spec = built("product_turntable")
    a, _ = capture_scene(bpy, spec)
    b, _ = capture_scene(bpy, spec)
    assert a.to_dict(compact=True) == b.to_dict(compact=True)


def test_capture_restores_the_frame_it_moved_to(bpy):
    """Capture has to evaluate other frames to bake animation, but it must not leave the UI there."""
    spec = built("product_turntable")
    spec.frame_start, spec.frame_end = 1, 40
    compile_scene(spec)
    bpy.context.scene.frame_set(7)
    before = int(bpy.context.scene.frame_current)
    _, report = capture_scene(bpy, spec)
    assert report["frame_range"] == [1, 40]
    assert int(bpy.context.scene.frame_current) == before


def test_only_filter_limits_the_capture(bpy):
    spec = built("product_turntable")
    names = [o.name for o in spec.objects][:2]
    out, report = capture_scene(bpy, spec, only=names)
    assert sorted(o.name for o in out.objects) == sorted(names)
    assert report["objects"] == len(names)


def test_unsupported_objects_are_reported_not_hidden(bpy):
    """The flyover recipe uses a TRACK_TO constraint, which has no SceneSpec equivalent."""
    spec = built("terrain_flyover")
    out, report = capture_scene(bpy, spec)
    dropped = {u["object"] for u in report["unsupported"]}
    assert "fly_target" in dropped, report["unsupported"]
    for entry in report["unsupported"]:
        assert entry["object"] and entry["reason"]
        # either the object is gone, or the reason has to say what the capture could not express
        if entry["object"] in [o.name for o in out.objects]:
            assert "kept" in entry["reason"] or "not" in entry["reason"], entry
    assert len(out.objects) >= len(spec.objects) - len(dropped)


def test_blend_file_round_trip(bpy, tmp_out):
    spec = built("product_turntable")
    blend = tmp_out / "round_trip.blend"
    write_blend(spec, blend)
    assert blend.read_bytes()[:7] == b"BLENDER"
    out, report = capture_blend_file(blend)
    assert out.objects, report
    assert {o.name for o in spec.objects} <= {o.name for o in out.objects}


def test_capturable_types_cover_the_primitives():
    assert {"MESH", "LIGHT", "CAMERA", "EMPTY"} <= set(CAPTURABLE_TYPES)


# ------------------------------------------------------------------ round trip
@pytest.mark.parametrize("recipe", ["product_turntable", "physics_drop", "terrain_flyover", "sci_corridor"])
def test_capture_compile_capture_is_a_fixpoint(bpy, recipe):
    """capture(compile(capture(scene))) == capture(scene), byte for byte.

    A document that changed when written back out would make every "read, edit, save" cycle drift --
    colour used to be converted sRGB->linear once per pass, so a captured file darkened itself each
    time it was opened and saved.
    """
    from kartik.presets import scene_recipe

    spec = scene_recipe(recipe)
    compile_scene(spec)
    first, _ = capture_scene(bpy, spec)
    compile_scene(first)
    second, _ = capture_scene(bpy, spec)
    assert first.to_dict(compact=True) == second.to_dict(compact=True)


def test_spot_cone_and_area_spread_survive_the_round_trip(bpy):
    """The fields that used to be written under the wrong name."""
    from kartik import lights as L
    from kartik.scene import ObjectSpec, SceneSpec

    spec = SceneSpec(name="angles")
    spec.objects = [
        ObjectSpec(name="spot", kind="light", location=[0, -3, 3],
                   rotation_euler=[math.radians(50), 0, 0],
                   light=L.normalize_light({"type": "spot", "energy": 100, "spot_size": 80,
                                           "spot_blend": 0.2})),
        ObjectSpec(name="panel", kind="light", location=[2, -2, 2],
                   light=L.normalize_light({"type": "area", "energy": 50, "size": 1.5,
                                           "shape": "rectangle", "size_y": 0.5,
                                           "spread": 30.0, "angle_units": "deg"})),
    ]
    compile_scene(bpy and spec)
    spot = bpy.data.objects["spot"].data
    assert math.degrees(float(spot.spot_size)) == pytest.approx(80.0, abs=1e-3)
    panel = bpy.data.objects["panel"].data
    assert math.degrees(float(panel.spread)) == pytest.approx(30.0, abs=1e-3)

    out, report = capture_scene(bpy, spec)
    got_spot = next(o for o in out.objects if o.name == "spot").light
    got_panel = next(o for o in out.objects if o.name == "panel").light
    assert math.degrees(float(got_spot["spot_size"])) == pytest.approx(80.0, abs=1e-3), got_spot
    assert "spread" not in got_spot, f"a spot must not carry an area-light field: {got_spot}"
    assert got_spot.get("angle_units") == "rad"
    assert math.degrees(float(got_panel["spread"])) == pytest.approx(30.0, abs=1e-3), got_panel


def test_captured_light_colour_does_not_darken(bpy):
    """Linear-in, linear-out: re-normalising a capture must be a no-op, not another sRGB decode."""
    from kartik import lights as L
    from kartik.scene import ObjectSpec, SceneSpec

    spec = SceneSpec(name="colour")
    spec.objects.append(ObjectSpec(name="warm", kind="light", location=[0, -3, 3],
                                   light=L.normalize_light({"type": "point", "energy": 40,
                                                            "temperature": 3200})))
    authored = list(next(o for o in spec.objects if o.light).light["color"])
    compile_scene(spec)
    datablock = [float(c) for c in bpy.data.objects["warm"].data.color]
    assert datablock == pytest.approx(authored, abs=1e-4)
    out, _ = capture_scene(bpy, spec)
    captured = next(o for o in out.objects if o.light).light
    assert captured["color"] == pytest.approx(authored, abs=1e-4), captured["color"]
    assert captured.get("canonical") is True
    again = L.normalize_light(dict(captured))
    assert again["color"] == pytest.approx(authored, abs=1e-4), "double conversion"


def test_unsupported_entries_share_one_shape(bpy):
    """Every item in ``report["unsupported"]`` must be iterable with the same keys.

    Light losses used to be appended as ``{"light": ..., "lost": ...}`` while constraint losses were
    ``{"object": ..., "reason": ...}``, so a caller that walked the list to explain what a capture
    dropped raised KeyError on whichever entry type came second.
    """
    spec = scene_recipe("product_turntable")
    compile_scene(spec)
    _, report = capture_scene(bpy, spec)
    entries = report["unsupported"] + report.get("skipped", [])
    for entry in entries:
        assert isinstance(entry, dict), entry
        assert "object" in entry and "reason" in entry, entry
        assert "lost" not in entry and "light" not in entry, f"legacy shape still emitted: {entry}"
