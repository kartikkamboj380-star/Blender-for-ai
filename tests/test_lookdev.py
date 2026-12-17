"""Look-dev: materials evaluate, the camera maths is right, and light rigs place real lamps."""
from __future__ import annotations

import json

import numpy as np
import pytest

from kartik import camera as CAM
from kartik import lights as L
from kartik import materials as MAT
from kartik.errors import ValidationError
from kartik.presets import list_presets, material_preset
from kartik.scene import MaterialSpec, new_scene


# -- BRDF -------------------------------------------------------------------

def test_fresnel_matches_the_physical_limits():
    assert float(np.asarray(MAT.fresnel(0.04, 1.0)).reshape(-1)[0]) == pytest.approx(0.04, abs=1e-6)
    edge = float(np.asarray(MAT.fresnel(0.04, 1e-4)).reshape(-1)[0])
    assert edge > 0.9, "grazing incidence must go to total reflection"
    assert float(np.asarray(MAT.fresnel(1.0, 0.5)).reshape(-1)[0]) == pytest.approx(1.0)


def test_ggx_lobe_sharpens_with_lower_roughness():
    d = np.linspace(0.05, 1.0, 40)
    sharp = np.asarray(MAT.ggx(d, 0.02 ** 2), np.float64)
    rough = np.asarray(MAT.ggx(d, 0.6 ** 2), np.float64)
    assert sharp.max() > rough.max() * 100, "the peak must scale as 1/alpha^2"
    assert sharp[0] < rough[0], "and the tails must fall away faster"
    assert (sharp >= 0).all() and (rough >= 0).all()


def test_the_ndf_is_energy_normalised():
    """Integrating D over the hemisphere must give 1. This is the assertion that catches a bad
    epsilon: the old denominator clamp capped sharp lobes at 1.6 and quietly made chrome matte."""
    alpha = np.float32(0.5)      # roughness; squared inside ggx()
    n = 256
    idx, idy = np.mgrid[0:n, 0:n]
    phi = (idx + 0.5) / n * 2 * np.pi
    cos_t = 1.0 - (idy + 0.5) / n
    sin_t = np.sqrt(np.maximum(0.0, 1 - cos_t ** 2))
    h_z = sin_t * 0 + cos_t
    d = np.asarray(MAT.ggx(h_z, alpha), np.float64)
    integral = float(np.sum(d * cos_t * (2 * np.pi / n) * (1.0 / n)))
    assert 0.8 < integral < 1.2, f"hemispherical integral of the lobe was {integral}"


def test_smith_g_stays_a_visibility_term():
    d = np.linspace(0.02, 1.0, 40)
    g = np.asarray(MAT.smith_g(d, d, np.full_like(d, 0.1)), np.float64)
    assert (g >= 0).all() and (g <= 1.0 + 1e-6).all(), "G must stay in [0,1]"
    assert g[0] < g[-1], "grazing view angles are more self-occluded"


def test_evaluate_surface_returns_rgb_diffuse_and_specular():
    n = 64
    pts = np.stack([np.linspace(-1, 1, n), np.zeros(n), np.ones(n)], 1).astype(np.float32)
    nrm = np.tile(np.array([0, 0, 1], np.float32), (n, 1))
    # both are "toward" vectors -- the BRDF builds its half vector as H = L + V
    view = np.tile(np.array([0, 0, 1], np.float32), (n, 1))
    light = np.tile(np.array([0.2, 0.0, 1.0], np.float32), (n, 1))
    rgb, diffuse, specular = MAT.evaluate_surface(pts, nrm, view, light, material_preset("plastic_matte"))
    for name, arr in (("rgb", rgb), ("diffuse", diffuse), ("specular", specular)):
        arr = np.asarray(arr, np.float64)
        assert arr.shape == (n, 3), f"{name} shape {arr.shape}"
        assert np.isfinite(arr).all(), f"{name} is not finite"
        assert (arr >= -1e-6).all(), f"{name} went negative"
    assert np.asarray(diffuse, np.float64).max() > 0, "a dielectric must receive diffuse light"


def test_the_metal_dielectric_split_is_respected():
    """Brass must have no diffuse term at all and a coloured specular one; plastic the opposite.
    Getting this wrong is the single most common reason a render looks like grey clay."""
    n = 16
    pts = np.zeros((n, 3), np.float32)
    nrm = np.tile(np.array([0, 0, 1], np.float32), (n, 1))
    view = np.tile(np.array([0, 0, 1], np.float32), (n, 1))
    light = np.tile(np.array([0.1, 0.0, 1.0], np.float32), (n, 1))
    for name, want_diffuse in (("brass", False), ("plastic_matte", True)):
        rgb, diffuse, specular = MAT.evaluate_surface(pts, nrm, view, light, material_preset(name))
        dmax = float(np.asarray(diffuse, np.float64).max())
        smax = float(np.asarray(specular, np.float64).max())
        if want_diffuse:
            assert dmax > 0, f"{name} lost its diffuse term"
        else:
            assert dmax == pytest.approx(0.0, abs=1e-6), f"{name} must not scatter diffusely"
            assert smax > 0, f"{name} must still mirror-light"
        assert float(np.asarray(rgb, np.float64).max()) > 0, f"{name} rendered black"


def test_backfacing_light_does_not_leak_through():
    n = 8
    pts = np.zeros((n, 3), np.float32)
    nrm = np.tile(np.array([0, 0, 1], np.float32), (n, 1))
    view = np.tile(np.array([0, 0, -1], np.float32), (n, 1))
    above = MAT.evaluate_surface(pts, nrm, view, np.tile(np.array([0, 0, 1], np.float32), (n, 1)),
                                 material_preset("plastic_matte"))[0]
    below = MAT.evaluate_surface(pts, nrm, view, np.tile(np.array([0, 0, -1], np.float32), (n, 1)),
                                 material_preset("plastic_matte"))[0]
    assert np.asarray(below, np.float64).sum() < np.asarray(above, np.float64).sum() * 0.5 + 1e-6


def test_texture_slots_resolve_over_a_grid():
    mat = MaterialSpec(name="tex", base_color=(0.5, 0.5, 0.5),
                       textures={"base_color": {"kind": "checker", "scale": 4.0},
                                 "roughness": {"kind": "noise", "scale": 2.0}})
    pts = np.random.default_rng(2).uniform(-2, 2, (200, 3)).astype(np.float32)
    tex = MAT.resolve_textures(mat, pts)
    assert "base_color" in tex and "roughness" in tex
    bc = np.asarray(tex["base_color"], np.float64)
    assert bc.shape[0] == 200 and bc.shape[-1] == 3, f"base_color shape {bc.shape}"
    assert len(np.unique(np.round(bc[..., 0], 3))) >= 2, "a checker must actually vary"
    r = np.asarray(tex["roughness"], np.float64).reshape(200, -1)
    assert r.min() >= -1e-6 and r.max() <= 1.0 + 1e-6


# -- camera -----------------------------------------------------------------

def test_aperture_radius_is_the_lens_divided_by_twice_the_fstop():
    # 50 mm at f/2 -> 25 mm diameter -> 12.5 mm radius, reported in scene units (metres)
    assert CAM.aperture_fstop_to_radius(2.0, 50.0) == pytest.approx(0.0125, rel=1e-6)
    assert CAM.aperture_fstop_to_radius(1.4, 50.0) > CAM.aperture_fstop_to_radius(16.0, 50.0)


def test_rig_field_of_view_reduces_with_focal_length():
    wide, tele = CAM.CameraRig(lens=20.0), CAM.CameraRig(lens=100.0)
    assert wide.fov_x > tele.fov_x
    assert wide.fov_x == pytest.approx(2 * np.arctan(18.0 / 20.0), rel=1e-3)


def test_framing_for_pulls_the_camera_back():
    from kartik.presets import scene_recipe

    shot = CAM.framing_for(scene_recipe("product_turntable"))
    loc = np.asarray(shot["location"], np.float64)
    assert np.isfinite(loc).all() and np.linalg.norm(loc) > 1.0


@pytest.mark.parametrize("move", ["orbit_left", "push_in", "crane_up", "tracking", "static"])
def test_camera_moves_produce_keyframes(move):
    keys = CAM.camera_move(move, range(1, 13), subject=(0, 0, 1.0), radius=6.0)
    assert len(keys) == 12
    for k in keys:
        assert "frame" in k and "location" in k
        assert np.all(np.isfinite(np.asarray(k["location"], np.float64)))
    if move == "static":
        locs = [np.asarray(k["location"], np.float64) for k in keys]
        assert np.allclose(locs[0], locs[-1], atol=1e-4)
    if move == "orbit_left":
        import math as _m

        az = [_m.atan2(*np.asarray(k["location"], np.float64)[:2][::-1]) for k in keys]
        assert max(az) - min(az) > 0.3, "an orbit must actually travel"


def test_project_points_honours_the_camera_transform():
    """matrix_world was accepted and then ignored, so every overlay was computed for a camera parked
    at the world origin instead of the one the scene actually uses."""
    import math as _m

    from kartik import mathx

    rig = CAM.CameraRig(lens=50.0)
    # a Blender camera looks down its own -Z: at (0,-5,0) pitched 90 deg about X it faces +Y,
    # which puts the world origin five metres in front of the lens
    pose = np.asarray(mathx.compose_matrix(location=(0, -5, 0),
                                           rotation_euler=(np.pi / 2, 0, 0)), np.float64)
    uv, depth, vis = CAM.project_points(np.zeros((1, 3), np.float64), pose, rig)
    np.testing.assert_allclose(np.asarray(uv, np.float64)[0], [0.5, 0.5], atol=1e-3)
    assert float(np.asarray(depth)[0]) == pytest.approx(5.0, rel=1e-3)
    assert bool(np.asarray(vis)[0]) is True
    uv2, _, _ = CAM.project_points(np.array([[3.0, 0.0, 0.0]], np.float64), pose, rig)
    assert float(np.asarray(uv2)[0, 0]) > 0.5, "a point to +X must land right of centre"
    behind, _, visible = CAM.project_points(np.array([[0.0, -10.0, 0.0]], np.float64), pose, rig)
    assert not bool(np.asarray(visible)[0]), "a point behind the camera is not visible"
    above, _, vis_above = CAM.project_points(np.array([[0.0, 0.0, 3.0]], np.float64), pose, rig)
    assert float(np.asarray(above)[0, 1]) > 0.5, "a point above the axis must sit above centre"
    # the rig's intrinsics still apply when the caller supplies the transform
    wide = CAM.project_points(np.array([[3.0, 0.0, 0.0]], np.float64), pose, CAM.CameraRig(lens=20.0))[0]
    narrow = CAM.project_points(np.array([[3.0, 0.0, 0.0]], np.float64), pose, CAM.CameraRig(lens=100.0))[0]
    # a wider lens spreads the *scene* across the frame, so the same point sits nearer the centre
    assert float(np.asarray(wide)[0, 0]) < float(np.asarray(narrow)[0, 0])


# -- lights -----------------------------------------------------------------

def test_light_rigs_place_working_lamps():
    rigs = {"three_point": L.three_point, "studio": L.studio_rig,
            "daylight": L.daylight_rig, "night": L.night_rig}
    for label, fn in rigs.items():
        docs = fn()
        assert len(docs) >= 2, f"{label} produced {len(docs)} lamps"
        spec = new_scene("rig_" + label)
        for doc in docs:
            spec.apply_ops([dict(doc, op="add_object")])
        wanted = [d for d in docs if d.get("kind") == "light"]
        lamps = spec.lights()
        assert len(lamps) == len(wanted), f"{label}: {len(lamps)} of {len(wanted)} lamps landed"
        for o in lamps:
            assert o.light["type"] in ("sun", "point", "spot", "area"), o.name
            assert np.isfinite(float(o.light["energy"])) and float(o.light["energy"]) > 0, o.name
            assert np.all(np.isfinite(np.asarray(o.location, np.float64))), o.name


def test_sun_and_sky_names_a_sun_and_a_world():
    out = L.sun_and_sky(elevation_deg=25.0)
    blob = json.dumps(out, default=str)
    assert "sun" in blob.lower() and "sky" in blob.lower()


def test_light_authoring_aliases_and_clamping():
    sun = L.normalize_light({"type": "directional", "energy": 3.0})
    assert sun["type"] == "sun" and float(sun["energy"]) == pytest.approx(3.0)
    bulb = L.normalize_light({"kind": "bulb", "lumens": 800.0})
    assert bulb["type"] == "point" and float(bulb["energy"]) > 0
    assert float(bulb["energy"]) != 800.0, "lumens must be converted, not copied across"
    # negative energy used to clamp to 0.0, which reported success for a light that renders nothing;
    # it is rejected now, so the agent gets an error naming the field instead of a black frame
    with pytest.raises(ValidationError):
        L.normalize_light({"type": "point", "energy": -5.0})
    assert float(L.normalize_light({"type": "point", "lumens": 800.0})["energy"]) == pytest.approx(
        L.lumens_to_watts(800.0, "point"))
    rect = L.normalize_light({"type": "rect", "energy": 40.0, "size": 2.0})
    assert rect["type"] == "area" and float(rect["size"]) > 0


def test_colour_authoring_accepts_hex_names_and_vectors():
    from kartik import mathx

    for value in ("#b0764f", "white", (0.2, 0.4, 0.6), np.float32([0.1, 0.2, 0.3])):
        rgb = np.asarray(mathx.to_rgb(value), np.float64)
        assert rgb.size >= 3 and np.isfinite(rgb).all(), value
    assert tuple(round(float(c), 3) for c in mathx.to_rgb("#ffffff")) == (1.0, 1.0, 1.0)
    assert float(np.asarray(mathx.to_rgb("black"), np.float64).max()) < 0.01
    # to_rgb parses, it does not gamma-decode -- that is to_linear_rgb's job, and conflating the two
    # is how a look-dev pass ends up 2x too bright
    assert float(np.asarray(mathx.to_rgb("#808080"), np.float64)[0]) == pytest.approx(0.502, abs=1e-3)
    if hasattr(mathx, "to_linear_rgb"):
        mid = float(np.asarray(mathx.to_linear_rgb(mathx.to_rgb("#808080")), np.float64).reshape(-1)[0])
        assert 0.19 < mid < 0.24, f"#808080 linearised to {mid}"
    assert float(np.asarray(mathx.to_rgb("#ff8800"), np.float64)[1]) == pytest.approx(0.533, abs=1e-3)


def test_material_catalogue_covers_the_obvious_substrates():
    names = set(list_presets()["material"])
    for want in ("brass", "copper", "glass", "concrete", "skin", "plastic_matte", "gold",
                 "chrome", "water", "wood_oak"):
        assert want in names
