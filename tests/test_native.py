"""The compiled C kernels: they must be present, honest about being absent, and bit-close to Python."""
from __future__ import annotations

import numpy as np
import pytest

from kartik import native_bridge as N
from kartik import procedural as P
from kartik.errors import ValidationError

pytestmark = pytest.mark.skipif(not N.available(), reason="libkartik_native.so not built")

POINTS = np.random.default_rng(7).uniform(-4, 4, (512, 3)).astype(np.float32)


def test_bridge_reports_its_identity():
    info = N.info()
    assert info["native"] is True
    assert info["abi"] > 0
    for kernel in ("fbm", "worley", "value", "aces", "ggx", "boxblur", "bilateral", "openmp"):
        assert kernel in info["features"], f"{kernel} not advertised"
    assert info["openmp_threads"] >= 1
    assert info["path"].endswith(".so")


def test_get_answers_an_unknown_kernel_with_the_legal_list():
    assert callable(N.get("value_noise"))
    with pytest.raises(ValidationError) as exc:
        N.get("does_not_exist")
    assert "value_noise" in str(exc.value.detail)


@pytest.mark.parametrize("name", ["fbm", "worley", "value_noise"])
def test_noise_kernels_match_the_python_reference(name):
    """The C path is what the preview renderer ships. If it drifts from the reference, every
    procedural texture the agent authored is quietly a different pattern."""
    native, python = getattr(N, name), getattr(P, name)
    kwargs = {"scale": 1.4, "seed": 5}
    if name == "fbm":
        kwargs["octaves"] = 3
    a = np.asarray(native(POINTS, **kwargs), np.float64)
    b = np.asarray(python(POINTS, **kwargs), np.float64)
    assert a.shape == b.shape, f"{name}: shape {a.shape} vs {b.shape}"
    assert np.isfinite(a).all()
    assert np.abs(a - b).max() < 2e-5, f"{name}: max deviation {np.abs(a - b).max()}"
    assert a.min() >= -1e-6 and a.max() <= 1.0 + 1e-6, f"{name} must stay in [0,1]"


def test_positional_calls_cannot_misbind():
    """native.fbm used to take seed third while procedural.fbm took lacunarity third: two functions,
    one name, positional call, different fields -- and the disagreement looked like noise, not a bug.
    The native wrapper is now keyword-only past scale, so the old call is a hard TypeError."""
    import inspect

    kinds = {k: v.kind for k, v in inspect.signature(N.fbm).parameters.items()}
    assert kinds["seed"] is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError):
        N.fbm(POINTS, 3, 1.4, 5)
    assert np.allclose(np.asarray(N.fbm(POINTS, 3, 1.4, seed=5), np.float64),
                       np.asarray(P.fbm(POINTS, 3, 1.4, seed=5), np.float64), atol=2e-5)


@pytest.mark.parametrize("shape", [(1, 768, 3), (768, 1, 3), (1, 1, 3), (3, 1, 1), (2, 2, 3)])
def test_thin_images_stay_in_bounds(shape):
    """The mirror clamp folded once, so a 1-pixel axis turned `radius` into a negative row index and
    the kernel read outside the buffer: NaN pixels at best, a heap overread at worst."""
    rng = np.random.default_rng(11)
    img = rng.uniform(0.0, 1.0, shape).astype(np.float32)
    for radius in (1, 2, 4):
        b = np.asarray(N.bilateral(img, radius), np.float64)
        x = np.asarray(N.box_blur(img.reshape(-1), shape[1], shape[0], shape[2], radius), np.float64)
        assert b.shape == shape and x.reshape(shape).shape == shape, f"{shape} r={radius}"
        assert np.isfinite(b).all(), f"bilateral {shape} r={radius} produced non-finite pixels"
        assert np.isfinite(x).all(), f"box_blur {shape} r={radius} produced non-finite pixels"
        assert b.min() >= -1e-6 and b.max() <= 1.0 + 1e-6, "a mean of samples in [0,1] stays in [0,1]"


def test_defaults_match_the_numpy_reference():
    """post.bilateral is the reference; the kernel used to carry different defaults (radius 3 /
    sigma_color 0.1), so the same frame denoised either way disagreed by 0.028."""
    from kartik import post

    img = np.random.default_rng(5).uniform(0, 1, (16, 20, 3)).astype(np.float32)
    a = np.asarray(N.bilateral(img), np.float64)
    b = np.asarray(post.bilateral(img), np.float64)
    assert np.abs(a - b).max() < 2e-5, f"bilateral defaults disagree by {np.abs(a - b).max()}"
    c = np.asarray(N.box_blur(img.reshape(-1), 20, 16, 3, 2), np.float64).reshape(16, 20, 3)
    d = np.asarray(post._box_blur(img, 2), np.float64)
    assert np.abs(c - d).max() < 2e-5


def test_kernels_are_deterministic_and_seed_sensitive():
    a = np.asarray(N.value_noise(POINTS, 2.0, 3))
    b = np.asarray(N.value_noise(POINTS, 2.0, 3))
    c = np.asarray(N.value_noise(POINTS, 2.0, 4))
    assert np.array_equal(a, b), "noise must be reproducible for a given seed"
    assert not np.allclose(a, c), "changing the seed must change the field"


def test_tonemap_is_monotonic_and_bounded():
    rgb = np.linspace(0.0, 8.0, 256, dtype=np.float32)[:, None].repeat(3, axis=1)
    out = np.asarray(N.tonemap_aces(rgb), np.float64)
    assert out.shape == rgb.shape
    assert out.min() >= -1e-6 and out.max() <= 1.0 + 1e-6
    assert (np.diff(out[:, 0]) >= -1e-6).all(), "tonemap must be monotonic in exposure"
    assert out[-1, 0] > 0.9, "a bright white must still land near white"
    assert out[0, 0] == pytest.approx(0.0, abs=1e-3)


def test_blurs_preserve_shape_and_flat_fields():
    w, h = 32, 24
    flat = np.full(w * h * 3, 0.5, np.float32)
    assert np.allclose(np.asarray(N.box_blur(flat, w, h, 3, 2)), 0.5, atol=1e-4)
    img = np.full((h, w, 3), 0.5, np.float32)
    out = np.asarray(N.bilateral(img, 3), np.float64)
    assert out.shape == img.shape
    assert np.allclose(out, 0.5, atol=1e-3), "a flat field must survive a bilateral pass"
    ramp = np.repeat(np.linspace(0, 1, w, dtype=np.float32)[None, :, None], h, axis=1)
    ramp = np.concatenate([ramp] * 3, axis=2)
    blurred = np.asarray(N.bilateral(ramp, 2), np.float64)
    assert blurred.shape == ramp.shape and np.isfinite(blurred).all()
    with pytest.raises(ValidationError):
        N.bilateral(flat, 3)          # ambiguous without a width, and it must say so


def test_ggx_direct_is_physical():
    pos = np.array([[0, 0, 0]], np.float32)
    nor = np.array([[0, 0, 1]], np.float32)
    view = np.array([[0, 0, 1]], np.float32)
    base = np.array([[0.8, 0.2, 0.1]], np.float32)
    front = np.asarray(N.ggx_direct(pos, nor, np.array([[0, 0, 3]], np.float32), view, base,
                                    np.array([0.3], np.float32), np.array([0.0], np.float32)), np.float64)
    behind = np.asarray(N.ggx_direct(pos, nor, np.array([[0, 0, -3]], np.float32), view, base,
                                     np.array([0.3], np.float32), np.array([0.0], np.float32)), np.float64)
    assert front.shape[-1] == 3
    assert (front >= 0).all(), "no negative radiance"
    assert front.sum() > 0, "a lit face must produce light"
    assert behind.sum() < front.sum(), "a light behind the surface cannot illuminate it"

    mirror = np.array([[0, 0, 3]], np.float32)
    chrome = np.array([[0.9, 0.9, 0.9]], np.float32)
    sharp = float(np.asarray(N.ggx_direct(pos, nor, mirror, view, chrome, np.array([0.05], np.float32),
                                          np.array([1.0], np.float32))).sum())
    dull = float(np.asarray(N.ggx_direct(pos, nor, mirror, view, chrome, np.array([0.9], np.float32),
                                         np.array([1.0], np.float32))).sum())
    assert sharp > dull * 3, f"roughness 0.05 gave {sharp}, 0.9 gave {dull}"

    # a black dielectric still reflects F0 = 0.04 -- it must be *dim*, not zero (zero would mean the
    # specular layer is missing, which is what makes plastics look flat)
    black = np.array([[0.0, 0.0, 0.0]], np.float32)
    dark = float(np.asarray(N.ggx_direct(pos, nor, mirror, view, black, np.array([0.4], np.float32),
                                         np.array([0.0], np.float32))).sum())
    white = float(np.asarray(N.ggx_direct(pos, nor, mirror, view, np.array([[0.9, 0.9, 0.9]], np.float32),
                                         np.array([0.4], np.float32), np.array([0.0], np.float32))).sum())
    assert 0.0 < dark < white * 0.1, f"black gave {dark}, white gave {white}"
    lit = np.asarray(N.ggx_direct(pos, nor, mirror, view, black, np.array([0.4], np.float32),
                                  np.array([0.0], np.float32), ambient=0.25), np.float64)
    assert lit.sum() > dark, "ambient must add energy"
