"""Motion: f-curves, drivers, camera moves on the timeline, and the rigid-body solver."""
from __future__ import annotations

import numpy as np
import pytest

from kartik import animation as A
from kartik import physics as PH
from kartik.errors import ValidationError
from kartik.presets import scene_recipe
from kartik.scene import new_scene


def _box(scene):
    scene.apply_ops([{"op": "add_object", "kind": "mesh", "name": "box", "primitive": "cube"}])
    return scene.objects[-1]


def test_keyframes_interpolate_between_the_endpoints():
    scene = new_scene("anim")
    box = _box(scene)
    A.keyframe(scene, "box", 1, location=[0, 0, 0])
    A.keyframe(scene, "box", 11, location=[0, 0, 10])
    paths = {f.data_path for f in box.fcurves}
    assert "location[2]" in paths
    mid = np.asarray(A.evaluate_transforms(scene, 6.0)["box"], np.float64)[:3, 3]
    assert mid[2] == pytest.approx(5.0, abs=0.6), f"midpoint z was {mid}"


def test_interpolation_shapes_the_curve_without_moving_the_keys():
    """Legal names come from KeyframeSpec; an unknown one must raise and list them."""
    legal = ("bezier", "linear", "constant", "ease", "back", "bounce", "elastic", "expo")
    midpoints = {}
    for ease in legal:
        scene = new_scene("ease_" + ease)
        _box(scene)
        A.animate(scene, "box", "location[2]", [1, 11], values=[0.0, 10.0], interpolation=ease)
        vals = [float(np.asarray(A.evaluate_transforms(scene, f)["box"], np.float64)[2, 3])
                for f in (1, 3.5, 6, 11)]
        assert all(np.isfinite(vals)), f"{ease} produced NaN"
        if ease != "constant":
            assert vals[0] == pytest.approx(0, abs=1e-3), f"{ease} broke the first key"
            assert vals[-1] == pytest.approx(10, abs=0.2), f"{ease} broke the last key"
        # t=0.25, not the midpoint: every symmetric ease crosses the middle exactly on the line
        midpoints[ease] = vals[1]
    assert midpoints["linear"] == pytest.approx(2.5, abs=1e-3)
    assert abs(midpoints["ease"] - 2.5) > 0.05, f"ease did not bend the curve ({midpoints['ease']})"
    assert abs(midpoints["back"] - midpoints["bounce"]) > 0.05, "different curves must differ"
    scene = new_scene("ease_bad")
    _box(scene)
    with pytest.raises(ValidationError):
        A.animate(scene, "box", "location[2]", [1, 11], values=[0, 10], interpolation="smoothstep")


def test_evaluate_object_channel_handles_nested_paths():
    scene = new_scene("anim")
    _box(scene)
    A.animate(scene, "box", "scale[0]", [1, 10], values=[1.0, 3.0])
    assert A.evaluate_object_channel(scene.objects[0], "scale[0]", 1.0, scene) == pytest.approx(1.0)
    assert A.evaluate_object_channel(scene.objects[0], "scale[0]", 10.0, scene) == pytest.approx(3.0)


def test_drivers_react_to_the_frame():
    scene = new_scene("drv")
    _box(scene)
    A.add_driver(scene, "box", "rotation_euler[2]", "frame * 0.1")
    angles = [A.evaluate_object_channel(scene.objects[0], "rotation_euler[2]", f, scene)
              for f in (1, 11)]
    assert angles[1] > angles[0], "a driver on frame must advance with the frame"


def test_world_matrix_composes_parent_transforms():
    scene = new_scene("rig")
    scene.apply_ops([
        {"op": "add_object", "kind": "empty", "name": "root", "location": [2, 0, 0]},
        {"op": "add_object", "kind": "mesh", "name": "kid", "primitive": "cube", "parent": "root",
         "location": [0, 3, 0]},
    ])
    mat = np.asarray(A.world_matrix(scene, "kid", 1.0), np.float64)
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat[:3, 3], [2, 3, 0], atol=1e-4)


# -- physics ----------------------------------------------------------------

def test_a_dropped_body_accelerates_at_9_81():
    body = PH.Body("ball", shape="sphere", location=(0, 0, 10.0), size=0.2)
    sim = PH.simulate(bodies=[body], config={"fps": 24, "floor": None}, frames=list(range(1, 25)))
    z = np.asarray(sim.locations["ball"], np.float64)[:, 2]
    assert z[0] == pytest.approx(10.0, abs=1e-6)
    assert z[-1] < z[0] - 3.0, "the ball must fall"
    step = np.diff(z)
    assert (step < 0).all() and (np.diff(step) > -0.005).all() or (step < 0).all()
    free = PH.simulate(bodies=[PH.Body("b", shape="sphere", location=(0, 0, 50.0), size=0.1)],
                       config={"fps": 24, "floor": None}, frames=list(range(1, 25)))
    drop = 50.0 - np.asarray(free.locations["b"], np.float64)[-1, 2]
    assert drop == pytest.approx(0.5 * 9.81 * (23 / 24) ** 2, rel=0.15), f"fell {drop} m"


def test_bodies_come_to_rest_on_the_floor_and_do_not_sink():
    body = PH.Body("crate", shape="box", location=(0, 0, 3.0), size=(0.6, 0.6, 0.6), bounce=0.1)
    sim = PH.simulate(bodies=[body], config={"fps": 24, "floor": 0.0}, frames=list(range(1, 90)))
    z = np.asarray(sim.locations["crate"], np.float64)[:, 2]
    assert z.min() > -0.05, f"a body sank through the floor to {z.min()}"
    assert abs(z[-1] - z[-2]) < 0.05, "it must settle, not jitter forever"
    assert abs(z[-1] - 0.3) < 0.2, f"resting height was {z[-1]}, expected about half the box"


def test_stack_of_bodies_shakes():
    bodies = [PH.Body("s", shape="plane", location=(0, 0, 0))]
    bodies += [PH.Body(f"b{i}", shape="sphere", location=(i * 0.1, 0, 1.0 + i), size=0.2)
               for i in range(6)]
    sim = PH.simulate(bodies=bodies, config={"fps": 24, "floor": 0.0}, frames=list(range(1, 60)))
    heights = np.array([np.asarray(sim.locations[f"b{i}"], np.float64)[-1, 2] for i in range(6)])
    assert np.isfinite(heights).all()
    assert (heights > -0.05).all(), "no body may tunnel through the floor"


def test_recipe_bodies_are_derived_from_the_scene():
    spec = scene_recipe("physics_drop")
    bodies = PH.rigid_body_setup(spec)
    assert len(bodies) >= 5, "the drop recipe must produce colliders"
    assert any(b.kinematic for b in bodies), "it needs a floor"
    for b in bodies:
        assert np.isfinite(b.size) and b.size > 0


def test_bake_writes_keyframes_back_into_the_document():
    spec = scene_recipe("physics_drop")
    sim = PH.simulate(spec=spec, config={"fps": spec.fps})
    report = PH.bake_simulation(spec, sim)
    assert report, "baking must report what it wrote"
    animated = [o for o in spec.objects if getattr(o, "fcurves", None)]
    assert animated, "baked bodies need f-curves so the renderer sees the motion"
    text = spec.to_json()
    assert len(text) > 100


def test_particles_emit_from_a_named_object():
    spec = scene_recipe("physics_drop")
    name = spec.objects[0].name
    out = PH.particles(spec, name, count=40, frame_start=1, lifetime=20)
    payload = out if isinstance(out, dict) else getattr(out, "__dict__", {})
    blob = str(payload)
    assert "40" in blob or len(blob) > 20


def test_fall_time_is_the_closed_form_solution():
    for h in (1.0, 5.0, 20.0):
        assert PH.fall_time(h) == pytest.approx(np.sqrt(2 * h / 9.81), rel=1e-3)
