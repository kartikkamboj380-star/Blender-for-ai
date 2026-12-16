# SPDX-License-Identifier: GPL-3.0-or-later
"""Photometric light unit contract: angles, colours, energies and rigs.

These exist because ``normalize_light`` converts *authored* units (degrees, sRGB colour, lumens) into
canonical storage units (radians, linear colour, watts) and every consumer -- the Cycles backend, the
preview rasteriser, the .blend writer -- has to agree on which is which. A double conversion here is
invisible in a thumbnail and obvious in a render, so it is pinned numerically.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from kartik.errors import ValidationError
from kartik import lights as L, mathx


def test_authored_degrees_become_canonical_radians():
    sun = L.normalize_light({"type": "sun", "energy": 3.0, "angle": 0.526})
    assert sun["angle_units"] == "rad"
    assert sun["angle"] == pytest.approx(math.radians(0.526), abs=1e-9)

    spot = L.normalize_light({"type": "spot", "energy": 100, "spot_size": 80.0})
    assert spot["spot_size"] == pytest.approx(math.radians(80.0), abs=1e-9)


def test_explicit_radians_are_not_reconverted():
    """An author may already write radians; saying so must be believed."""
    sun = L.normalize_light({"type": "sun", "angle": 0.00918, "angle_units": "rad"})
    assert sun["angle"] == pytest.approx(0.00918, abs=1e-9)
    spot = L.normalize_light({"type": "spot", "spot_size": 1.4, "angle_units": "rad"})
    assert spot["spot_size"] == pytest.approx(1.4, abs=1e-9)


def test_normalize_is_idempotent():
    """Canonical output feeding back in must not shift a value by another factor of 57.3."""
    for authored in ({"type": "sun", "energy": 4.0, "angle": 0.526, "temperature": 5700.0},
                     {"type": "spot", "energy": 320, "size": 0.3, "spot_size": 55.0},
                     {"type": "area", "energy": 260, "size": 1.2, "color": "#ffd9b0"},
                     {"type": "point", "energy": 18, "size": 0.08, "temperature": 2700.0}):
        once = L.normalize_light(authored)
        twice = L.normalize_light(json.loads(json.dumps(once)))
        assert once == twice, f"not idempotent: {once} != {twice}"


def test_angles_survive_json_round_trip():
    once = L.normalize_light({"type": "spot", "energy": 100, "spot_size": 80.0})
    back = L.normalize_light(json.loads(json.dumps(once)))
    assert back["spot_size"] == pytest.approx(math.radians(80.0), abs=1e-9)


def test_kelvin_wins_over_colour_and_matches_blackbody():
    spec = L.normalize_light({"type": "point", "energy": 10, "temperature": 3200.0,
                              "color": [0.2, 0.9, 0.2]})
    assert spec["color"] == pytest.approx(list(mathx.blackbody_to_rgb(3200.0)), abs=1e-6)
    assert spec["temperature"] == 3200.0
    plain = L.normalize_light({"type": "point", "energy": 10, "color": "#8080ff"})
    assert plain["color"] == pytest.approx(list(mathx.to_linear_rgb("#8080ff")), abs=1e-4)


def test_colours_are_stored_linear_not_srgb():
    """A hex colour is authored in sRGB; Blender's light colour input is scene-linear."""
    spec = L.normalize_light({"type": "point", "energy": 1, "color": "#ffffff"})
    assert spec["color"] == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)
    mid = L.normalize_light({"type": "point", "energy": 1, "color": "#808080"})
    assert 0.18 < mid["color"][0] < 0.25, mid["color"]      # sRGB 0.5 -> ~0.21 linear


def test_lumens_are_converted_to_watts_per_light_type():
    """An agent writes lumens (a photometric unit people know); Cycles wants watts."""
    point = L.normalize_light({"type": "point", "lumens": 800})
    sun = L.normalize_light({"type": "sun", "lumens": 800})
    assert point["energy"] == pytest.approx(L.lumens_to_watts(800.0, "point")), \
        "an author who wrote lumens must not get the default wattage instead"
    assert sun["energy"] == pytest.approx(L.lumens_to_watts(800.0, "sun"))
    assert point["energy"] != sun["energy"], "lumens mean different watts for different emitters"


def test_area_shape_and_size_agree():
    square = L.normalize_light({"type": "area", "energy": 5, "size": 2.0})
    assert square["shape"] == "SQUARE" and square["size_y"] == pytest.approx(2.0)
    rect = L.normalize_light({"type": "area", "energy": 5, "size": 2.0, "size_y": 0.5})
    assert rect["shape"] == "RECTANGLE" and rect["size_y"] == pytest.approx(0.5)
    disk = L.normalize_light({"type": "disk", "energy": 5, "size": 1.0})
    assert disk["type"] in ("disk", "spot") and disk["size"] == pytest.approx(1.0)


def test_bad_numbers_are_rejected_rather_than_clamped():
    """Silently clamping energy=-5 to 0 produced a light that rendered nothing and reported success."""
    with pytest.raises(ValidationError):
        L.normalize_light({"type": "flashlight", "energy": 5})
    for bad in ({"type": "point", "energy": -5}, {"type": "spot", "energy": 1, "spot_size": -20},
                {"type": "area", "energy": 1, "size": -3}, {"type": "point", "energy": float("nan")},
                {"type": "point", "energy": "wat"}, {"type": "spot", "energy": 1, "spot_size": 300},
                {"type": "point", "energy": 1, "temperature": -100}):
        with pytest.raises(ValidationError) as exc:
            L.normalize_light(bad)
        assert "light." in str(exc.value), f"the error must name the field: {exc.value}"
    assert L.normalize_light({"type": "point", "energy": 0})["energy"] == 0.0


def test_three_point_rig_is_a_real_lighting_setup():
    ops = L.three_point(intensity=1.0, subject=(0.0, 0.0, 1.0))
    assert len(ops) >= 3
    names = [op["name"] for op in ops]
    assert len(set(names)) == len(names), f"rig object names collide: {names}"
    assert {"key", "fill"} <= set(names)
    kinds = {op["light"]["type"] for op in ops}
    assert "area" in kinds
    key = next(op for op in ops if op["name"] == "key")
    fill = next(op for op in ops if op["name"] == "fill")
    assert float(key["light"]["energy"]) > float(fill["light"]["energy"]), \
        "the key must be brighter than the fill"
    for op in ops:
        spec = L.normalize_light(op["light"])
        assert spec["energy"] > 0 and len(op["location"]) == 3
        assert all(math.isfinite(float(v)) for v in op["location"])


def test_rig_intensity_scales_without_breaking_the_ratio():
    quiet = {op["name"]: float(op["light"]["energy"]) for op in L.three_point(intensity=0.5)}
    loud = {op["name"]: float(op["light"]["energy"]) for op in L.three_point(intensity=2.0)}
    assert set(quiet) == set(loud)
    for name in quiet:
        assert loud[name] == pytest.approx(quiet[name] * 4.0), name


def test_rig_lights_aim_at_the_subject():
    """``camera_aim`` is the *target point*; the beam it implies must reach the subject."""
    subject = np.array([2.0, -1.0, 0.5])
    aimed = 0
    for op in L.studio_rig(subject=tuple(subject)):
        if "camera_aim" not in op:
            continue
        aimed += 1
        assert np.allclose(np.asarray(op["camera_aim"], float), subject, atol=1e-6), op["name"]
        origin = np.asarray(op["location"], float)
        travel = subject - origin
        assert float(np.linalg.norm(travel)) > 0.5, f"{op['name']} sits on top of the subject"
    assert aimed, "studio_rig lost its aim targets"


def test_dir_to_euler_aims_the_beam_where_it_says():
    """``_dir_to_euler`` used to orient -Z *away* from its argument, which made the daylight sun
    shine up at the sky: an 80 degree sun had beam_z = +0.985."""
    for want in ((0, 0, -1), (0, -1, 0), (0.577, -0.577, -0.577), (0, 0, 1), (1, 0, 0)):
        w = np.array(want, float); w /= np.linalg.norm(w)
        m = mathx.compose_matrix(location=(0, 0, 0), rotation_euler=L._dir_to_euler(w))
        beam = -np.asarray(m)[:3, 2]
        assert float(np.dot(beam, w)) > 0.999, f"aim {w} produced beam {np.round(beam, 3)}"


def test_daylight_sun_shines_downward():
    for el in (5.0, 42.0, 80.0):
        sun = next(o for o in L.daylight_rig(sun_elevation_deg=el) if o["light"]["type"] == "sun")
        m = mathx.compose_matrix(location=sun["location"], rotation_euler=sun["rotation_euler"])
        beam_z = float(-np.asarray(m)[2, 2])
        assert beam_z < 0, f"a {el} deg sun beams upward (beam_z={beam_z:+.3f})"
        assert beam_z == pytest.approx(-math.sin(math.radians(el)), abs=1e-3), el
    below = next(o for o in L.daylight_rig(sun_elevation_deg=-12.0) if o["light"]["type"] == "sun")
    m = mathx.compose_matrix(location=below["location"], rotation_euler=below["rotation_euler"])
    assert float(-np.asarray(m)[2, 2]) > 0, "a sun below the horizon should not light the ground"


def test_daylight_and_night_rigs_are_consistent():
    for rig, kwargs in ((L.daylight_rig, {"sun_elevation_deg": 30.0}),
                        (L.night_rig, {"practicals": 2})):
        ops = rig(**kwargs)
        assert ops, f"{rig.__name__} produced nothing"
        sun = [op for op in ops if op["light"]["type"] == "sun"]
        assert sun or rig is L.night_rig, "a daylight rig needs a sun"
        for op in ops:
            L.normalize_light(op["light"])          # must be accepted without raising
            assert not math.isnan(float(op["light"].get("energy", 1.0)))
            assert np.linalg.norm(np.asarray(op["location"], float)) < 1e4


def test_daylight_rig_carries_a_sky_and_a_matching_sun():
    ops = L.daylight_rig(sun_elevation_deg=30.0, sky=True)
    assert any(o["light"]["type"] == "sun" for o in ops)
    assert any(o["light"]["type"] == "area" for o in ops), "the sky fill panel is missing"
    without = L.daylight_rig(sky=False)
    assert len(without) == 1


def test_colour_temperature_helpers_are_monotonic_and_invertible():
    cool = mathx.blackbody_to_rgb(12000.0)
    warm = mathx.blackbody_to_rgb(2700.0)
    assert cool[2] > warm[2], "a 12000K light must be bluer than a 2700K one"
    assert warm[0] > cool[0], "and a 2700K light must be redder"
    watts = L.lumens_to_watts(800.0, "point")
    assert watts == pytest.approx(800.0 / 12.0, rel=1e-6)
    assert L.watts_to_lumens(watts, "point") == pytest.approx(800.0, rel=1e-3)
    assert L.lumens_to_watts(800.0, "sun") != watts, "lumens mean different watts per emitter type"


def test_light_matrix_flattens_lights_into_world_space_arrays():
    """The preview shades from one flat set of arrays, so a 40-light scene costs no allocations."""
    from kartik.scene import ObjectSpec, SceneSpec

    spec = SceneSpec(name="rig")
    ops = L.three_point() + L.daylight_rig(sun_elevation_deg=35.0, sky=False)
    for i, op in enumerate(ops):
        name = op["name"] if i < 3 else f"sun_{op['name']}"
        spec.add(ObjectSpec(name=name, kind="light", location=op["location"],
                            rotation_euler=op.get("rotation_euler"),
                            light=L.normalize_light(op["light"])))
    mats = {ob.name: np.asarray(mathx.compose_matrix(location=ob.location,
                                                     rotation_euler=ob.rotation_euler or (0, 0, 0)),
                                np.float32) for ob in spec.objects}
    flat = L.light_matrix(spec.objects, mats)
    assert set(flat) >= {"sun_dirs", "point_pos", "spot_dir", "spot_angle", "count"}
    assert flat["count"] == len(spec.objects)
    for key in ("sun_dirs", "point_pos", "spot_dir"):
        arr = np.asarray(flat[key], np.float32)
        assert arr.shape[-1] == 3 and np.isfinite(arr).all(), key
    sun = np.asarray(flat["sun_dirs"], np.float64)
    assert len(sun) == 1, "the daylight rig's sun must show up as a sun"
    assert sun[0][2] < 0, f"the sun direction must point down, got {np.round(sun[0], 3)}"
    # spot cones arrive in radians and must stay within Blender's legal range
    for angle in np.asarray(flat["spot_angle"], np.float64):
        assert 0.0 < angle <= math.pi + 1e-6, angle


def test_srgb_and_linear_conversions_are_inverses():
    for value in (0.0, 0.0031, 0.04045, 0.18, 0.5, 1.0):
        assert mathx.srgb_to_linear(mathx.linear_to_srgb(value)) == pytest.approx(value, abs=1e-6)
