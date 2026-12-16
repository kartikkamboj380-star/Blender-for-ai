"""Structured ops: the mutation verbs an agent calls. Every op must apply, report, and be undoable."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from kartik import mathx
from kartik import ops as O
from kartik.errors import ValidationError
from kartik.scene import SceneSpec, new_scene

BOX = {"op": "add_object", "kind": "mesh", "name": "box", "primitive": "cube"}


def test_op_table_is_discoverable():
    assert len(O.OPS) >= 20
    assert set(O.OP_NAMES) <= set(O.OPS), "every canonical name must be dispatchable"
    assert set(O.OPS) - set(O.OP_NAMES), "aliases are part of the contract (object_add, ...)"
    for name in ("add_object", "remove_object", "rename", "set", "move", "rotate", "scale",
                 "look_at", "set_material", "add_material", "set_texture"):
        assert name in O.OPS, f"{name} is missing from the op table"


def test_unknown_op_names_the_op_and_lists_the_alternatives():
    scene = new_scene("ops")
    with pytest.raises(ValidationError) as exc:
        O.apply_op(scene, {"op": "mov"})
    assert "mov" in str(exc.value)
    assert "move" in str(exc.value.detail), "a near-miss op name must suggest the real one"


def test_add_remove_and_rename_round_trip():
    scene = new_scene("ops")
    O.apply_op(scene, {"op": "add_object", "kind": "mesh", "name": "hero", "primitive": "cube",
                       "params": {"size": 2.0}, "location": [0, 0, 1]})
    assert [o.name for o in scene.objects] == ["hero"]
    O.apply_op(scene, {"op": "rename", "object": "hero", "to": "subject"})
    assert [o.name for o in scene.objects] == ["subject"]
    # every reference must follow the rename, or the scene points at a ghost
    O.apply_op(scene, {"op": "add_object", "kind": "mesh", "name": "child", "primitive": "cube",
                       "parent": "subject"})
    scene.camera = "subject"
    O.apply_op(scene, {"op": "rename", "object": "subject", "to": "root"})
    assert scene.objects[1].parent == "root", "parent links must follow the rename"
    assert scene.camera == "root", "the active camera must follow the rename"
    O.apply_op(scene, {"op": "remove_object", "object": "child"})
    assert [o.name for o in scene.objects] == ["root"]
    with pytest.raises(ValidationError):
        O.apply_op(scene, {"op": "rename", "object": "root", "to": "root"})


def test_transform_ops_write_back_to_the_object():
    scene = new_scene("ops")
    O.apply_op(scene, copy.deepcopy(BOX))
    out = O.apply_op(scene, {"op": "move", "object": "box", "to": [1.0, 2.0, 3.0]})
    assert np.allclose(scene.objects[0].location, [1, 2, 3])
    assert out["location"] == scene.objects[0].location
    O.apply_op(scene, {"op": "move", "object": "box", "delta": [1, 0, 0]})
    assert scene.objects[0].location[0] == pytest.approx(2.0)
    O.apply_op(scene, {"op": "scale", "object": "box", "scale": 2.0, "uniform": True})
    assert np.allclose(scene.objects[0].scale, [2, 2, 2])
    O.apply_op(scene, {"op": "rotate", "object": "box", "euler": [0, 0, 90], "degrees": True})
    assert abs(float(scene.objects[0].rotation_euler[2])) == pytest.approx(np.pi / 2, abs=1e-3)
    O.apply_op(scene, {"op": "rotate", "object": "box", "axis": [0, 0, 1], "angle": 90})
    assert abs(float(scene.objects[0].rotation_euler[2])) == pytest.approx(np.pi, abs=1e-2)


def test_look_at_points_minus_z_at_the_target():
    scene = new_scene("ops")
    O.apply_op(scene, copy.deepcopy(BOX))
    O.apply_op(scene, {"op": "move", "object": "box", "to": [5.0, 0.0, 0.0]})
    O.apply_op(scene, {"op": "add_object", "kind": "camera", "name": "cam",
                       "camera": {"lens": 35}, "location": [0, 0, 0]})
    O.apply_op(scene, {"op": "look_at", "object": "cam", "target": "box"})
    m = np.asarray(mathx.compose_matrix(location=(0, 0, 0),
                                        rotation_euler=scene.objects[1].rotation_euler), np.float64)
    local_z = m[:3, 2]
    assert local_z @ np.array([1.0, 0.0, 0.0]) < -0.99, f"camera +Z points {local_z}, expected -X"


def test_set_walks_dotted_paths_and_rejects_nonsense():
    scene = new_scene("ops")
    O.apply_op(scene, copy.deepcopy(BOX))
    O.apply_op(scene, {"op": "set", "object": "box", "path": "visible", "value": False})
    assert scene.objects[0].visible is False
    O.apply_op(scene, {"op": "set", "object": "box", "path": "location[1]", "value": 4.5})
    assert scene.objects[0].location[1] == pytest.approx(4.5)
    O.apply_op(scene, {"op": "set", "object": "box", "properties": {"hide_render": True}})
    assert scene.objects[0].hide_render is True
    with pytest.raises(ValidationError):
        O.apply_op(scene, {"op": "set", "object": "box", "path": "not.a.field", "value": 1})
    with pytest.raises(ValidationError):
        O.apply_op(scene, {"op": "set", "object": "ghost", "path": "visible", "value": 1})
    # scene-level set (no object) reaches the render settings
    O.apply_op(scene, {"op": "set", "path": "render.samples", "value": 7})
    assert scene.render.samples == 7


def test_material_ops_register_and_bind():
    scene = new_scene("ops")
    O.apply_op(scene, copy.deepcopy(BOX))
    O.apply_op(scene, {"op": "add_material", "name": "red", "base_color": [0.9, 0.05, 0.05],
                       "roughness": 0.4})
    assert "red" in scene.materials
    out = O.apply_op(scene, {"op": "set_material", "object": "box", "material": "red"})
    assert scene.objects[0].material == "red" and out["material"] == "red"
    # an unknown preset name is created as an empty material rather than dropped
    O.apply_op(scene, {"op": "set_material", "object": "box", "material": "brass"})
    assert "brass" in scene.materials
    O.apply_op(scene, {"op": "set_texture", "material": "red", "slot": "roughness",
                       "texture": {"kind": "noise", "scale": 6.0}})
    tex = scene.materials["red"].textures["roughness"]
    assert tex.kind == "noise" and tex.scale == pytest.approx(6.0)
    with pytest.raises(ValidationError):
        O.apply_op(scene, {"op": "set_texture", "material": "nope", "slot": "roughness",
                           "texture": {"kind": "noise"}})


def test_ops_are_serialisable_and_replayable():
    """Ops are the diff format: record them, ship them, replay them onto a fresh scene."""
    scene = new_scene("ops")
    ops_log = [
        {"op": "add_object", "kind": "mesh", "name": "a", "primitive": "cube", "location": [0, 0, 1]},
        {"op": "add_object", "kind": "light", "name": "sun", "light": {"type": "sun", "energy": 4}},
        {"op": "add_object", "kind": "camera", "name": "cam", "camera": {"lens": 50},
         "location": [0, -6, 2]},
        {"op": "look_at", "object": "cam", "target": "a"},
    ]
    for step in ops_log:
        O.apply_op(scene, copy.deepcopy(step))
    text = scene.to_json()
    clone = SceneSpec.from_json(text)
    fresh = new_scene("replay")
    for step in ops_log:
        O.apply_op(fresh, copy.deepcopy(step))
    assert [o.name for o in clone.objects] == [o.name for o in fresh.objects]
    assert clone.to_json() == text


def test_describe_documents_the_protocol():
    text = str(O.describe()) if callable(getattr(O, "describe", None)) else str(O.describe)
    for name in ("add_object", "move", "set"):
        assert name in text


def test_apply_op_accepts_a_list_and_returns_results():
    scene = new_scene("ops")
    out = O.apply_op(scene, [{"op": "add_object", "kind": "mesh", "name": "a", "primitive": "cube"},
                             {"op": "add_object", "kind": "mesh", "name": "b", "primitive": "cube"}])
    assert len(scene.objects) == 2 and len(out) == 2
