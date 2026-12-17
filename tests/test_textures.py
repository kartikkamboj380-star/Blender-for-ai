"""Textures must survive every way a material can be built.

Four separate defects let an authored texture disappear without an error, and every one of them
showed up in the film as a *look* problem rather than a crash: a ``dict.pop()`` default that
destroyed the texture kind, ``isinstance(cfg, dict)`` rejecting ``TextureSpec`` objects, a slot
loop that never mentioned ``emission``, and -- the one that hid all the others -- ``_mat()``
assigning ``textures`` with ``setattr``, which skips ``__post_init__`` and left the whole field as
a list that no consumer could read.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from kartik import procedural as P
from kartik.errors import ValidationError
from kartik.scene import MaterialSpec, SceneSpec, TextureSpec, normalise_textures


def test_list_form_keeps_the_texture_kind():
    """The [{slot, ...}] authoring form used to lose ``kind`` to a dict.pop() default."""
    m = MaterialSpec.from_dict({
        "name": "facade",
        "textures": [
            {"slot": "emission", "kind": "brick", "scale": 0.5, "mortar": 0.8},
            {"slot": "roughness", "kind": "worley", "scale": 0.4},
        ],
    })
    assert set(m.textures) == {"emission", "roughness"}
    assert m.textures["emission"].kind == "brick"
    assert m.textures["emission"].mortar == pytest.approx(0.8)
    assert m.textures["roughness"].kind == "worley"


def test_bare_kind_names_in_the_shorthand_form():
    m = MaterialSpec.from_dict({"name": "x", "textures": ["checker", "marble"]})
    kinds = sorted(t.kind for t in m.textures.values())
    assert kinds == ["checker", "marble"]


def test_type_alias_and_opacity_synonym():
    m = MaterialSpec.from_dict({"name": "x", "textures": [
        {"slot": "opacity", "type": "checker"}]})
    assert "alpha" in m.textures
    assert m.textures["alpha"].kind == "checker"


def test_assigning_textures_by_hand_still_normalises():
    """The regression that made the whole city read as flat glowing boxes."""
    m = MaterialSpec(name="facade", emission_strength=12.0)
    m.textures = [{"slot": "emission", "kind": "windows", "pane": 2.4, "duty": 0.2}]
    m.textures = normalise_textures(m.textures, m.SLOTS)
    assert isinstance(m.textures, dict)
    assert m.textures["emission"].kind == "windows"
    assert m.textures["emission"].pane == pytest.approx(2.4)


def test_mat_helper_normalises_what_it_sets():
    from kartik.vehicles import _mat

    spec = SceneSpec(name="t")
    _mat(spec, "asphalt_test", base_color="#101010", roughness=0.4,
         textures=[{"slot": "bump", "kind": "stucci", "scale": 2.0}])
    m = spec.materials["asphalt_test"]
    assert isinstance(m.textures, dict) and "bump" in m.textures
    assert m.textures["bump"].kind == "stucci"


def test_windows_texture_kind_is_valid_and_round_trips():
    m = MaterialSpec.from_dict({"name": "t", "emission_strength": 10.0, "textures": [
        {"slot": "emission", "kind": "windows", "pane": 2.2, "floor": 3.2, "duty": 0.16,
         "mullion": 0.22, "warm_color": "#ffe6bd", "cool_color": "#bcd6ff"}]})
    t = m.textures["emission"]
    assert t.kind == "windows" and t.duty == pytest.approx(0.16)
    back = MaterialSpec.from_dict(dataclasses.asdict(m))
    assert back.textures["emission"].kind == "windows"


def test_unknown_slot_is_dropped_not_fatal():
    m = MaterialSpec.from_dict({"name": "t", "textures": [{"slot": "not_a_slot", "kind": "noise"}]})
    assert "not_a_slot" not in m.textures


def test_invalid_texture_kind_still_rejects():
    with pytest.raises(ValidationError):
        TextureSpec.from_dict({"kind": "spaghetti"})


def test_procedural_windows_scatters_panes_at_the_requested_duty():
    """The duty cycle has to be roughly what was asked for, or the skyline is either dark or white."""
    # a genuine 2D raster: sampling along a diagonal line through the lattice correlates the pane
    # and storey indices and measures a duty cycle that resembles nothing the caller asked for
    gx, gy = np.meshgrid(np.linspace(0.0, 100.0, 220), np.linspace(0.0, 60.0, 220))
    pts = np.stack([gx.ravel(), np.zeros(gx.size), gy.ravel()], axis=1)
    mullion = 0.22
    glass = (1.0 - mullion) ** 2                    # the fraction of each cell that is pane
    for duty in (0.05, 0.16, 0.4):
        out = P.windows(pts, pane=2.2, floor=3.2, duty=duty, mullion=mullion, seed=5)
        lit = float((out.sum(axis=1) > 1e-6).mean())
        want = duty * glass
        assert want * 0.8 < lit < want * 1.3, (duty, round(lit, 4), round(want, 4))


def test_procedural_windows_is_deterministic_per_cell():
    pts = np.stack([np.linspace(0, 40, 800), np.zeros(800), np.linspace(0, 30, 800)], axis=1)
    a = P.windows(pts, 2.2, 3.2, 0.16, 0.2, seed=1)
    b = P.windows(pts, 2.2, 3.2, 0.16, 0.2, seed=1)
    c = P.windows(pts, 2.2, 3.2, 0.16, 0.2, seed=2)
    assert np.allclose(a, b)
    assert not np.allclose(a, c), "a different seed must move which windows are lit"


def test_windows_evaluate_dispatch():
    pts = np.stack([np.linspace(0, 20, 300), np.zeros(300), np.linspace(0, 15, 300)], axis=1)
    out = P.evaluate("windows", pts, {"pane": 2.0, "floor": 3.0, "duty": 0.3, "seed": 2})
    assert out.shape == (300, 3)


def test_signature_ignores_camera_but_not_visibility():
    """Choosing which camera renders is a scene property, not a geometry edit.

    Including ``spec.camera`` in the hash made every shot change look like a rebuild, which on a
    1000-tower city costs ~220 s of Cycles setup -- 26 shots meant ~1.5 h of pure re-ingest in a
    6 h render.
    """
    def scene():
        from kartik.scene import ObjectSpec
        s = SceneSpec(name="sig")
        s.materials["m"] = MaterialSpec(name="m", base_color="#202020", roughness=0.4)
        s.add(ObjectSpec(name="cam_a", kind="camera", camera={"lens": 35.0}))
        s.add(ObjectSpec(name="cam_b", kind="camera", camera={"lens": 85.0}))
        s.add(ObjectSpec(name="box", kind="mesh", primitive="cube", material="m"))
        return s

    a = scene()
    a.camera = "cam_a"
    b = scene()
    b.camera = "cam_b"
    assert a.signature() == b.signature(), "camera selection must not invalidate the compiled scene"

    c = scene()
    c.camera = "cam_a"
    c.objects[-1].hide_render = True
    assert a.signature() != c.signature(), "visibility is geometry-relevant and must invalidate"

    d = scene()
    d.camera = "cam_a"
    d.materials["m"].roughness = 0.9
    assert a.signature() != d.signature(), "a material edit must invalidate the compiled scene"
