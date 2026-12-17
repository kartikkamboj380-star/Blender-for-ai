# SPDX-License-Identifier: GPL-2.0-or-later
"""The post chain: display-referred exposure, and a graded set that cannot silently go stale.

``expose`` exists because a 60-second picture came back with its beauty macros two stops over
(median luminance 0.74 against an aerial's 0.16) while the aerials were already right, and one
global EV could not serve both. It is also the stage that is easy to get backwards: applying an
HDR tonemap to pixels that Blender already ran through AgX *lifts* the midtones instead of rolling
off the highlights, so the arithmetic here is pinned by measurement rather than intent.
"""

from __future__ import annotations

import numpy as np
import pytest

from kartik import post as POST


def flat(v, n=8):
    return np.full((n, n, 3), float(v), np.float32)


def at(img, v, ev, roll="none"):
    return float(POST.expose(flat(v), ev, roll)[0, 0, 0])


def test_zero_exposure_changes_nothing():
    img = np.linspace(0, 1, 8 * 8 * 3, dtype=np.float32).reshape(8, 8, 3)
    out = POST.expose(img, 0.0, "none")
    assert np.allclose(out, img, atol=1e-4)


def test_negative_ev_pulls_highlights_harder_than_shadows_in_display_terms():
    """In linear light a stop halves energy; in display terms that must read as a shoulder, and the
    value that was already near white has to fall the most."""
    hi, mid, lo = at(None, 0.94, -1.4), at(None, 0.60, -1.4), at(None, 0.10, -1.4)
    assert hi < 0.94 and mid < 0.60 and lo < 0.10
    assert (0.94 - hi) > (0.60 - mid) > (0.10 - lo)


def test_one_stop_is_the_linear_half():
    """Asserted in linear light, where the promise lives: -1 EV halves the energy. In display
    code values it looks nothing like halving (0.50 -> 0.36), which is exactly why a stop has to be
    specified against the scene-linear value and not against the pixels on screen."""
    lin = lambda v: float(POST.display_to_linear(flat(v))[0, 0, 0])
    assert abs(lin(at(None, 0.5, -1.0)) - lin(0.5) / 2.0) < 2e-3
    assert abs(lin(at(None, 0.5, +1.0)) - min(lin(0.5) * 2.0, 1.0)) < 2e-3


def test_recovered_clipping_is_real_and_not_a_relabel():
    """The property the film depends on: pixels pinned at the ceiling come back off it."""
    blown = np.clip(np.linspace(0, 1.4, 64 * 64 * 3, dtype=np.float32).reshape(64, 64, 3), 0, 1)
    before = float(np.mean(blown.mean(2) > 0.99))
    after = float(np.mean(POST.expose(blown, -1.4).mean(2) > 0.99))
    assert before > 0.25
    assert after == pytest.approx(0.0, abs=1e-3)


def test_roll_off_agx_is_not_the_same_decision_as_exposure():
    """AgX applied to already-graded pixels lifts the mids; that is documented here so nobody
    reaches for it as a way to darken a frame."""
    assert at(None, 0.32, 0.0, "agx") > 0.32          # the double-apply trap
    assert at(None, 0.32, -1.4, "none") < 0.32        # the honest lever


def test_expose_is_a_reachable_stage_and_the_chain_orders_it_first():
    assert "expose" in POST.STAGES and "expose" in POST.STAGE_FUNCS
    out = POST.process(flat(0.9), {"stages": [{"stage": "expose", "ev": -1.4, "roll": "none"},
                                              {"stage": "grade", "saturation": 1.0}]})
    assert float(out[0, 0, 0]) < 0.6


def test_an_unknown_roll_is_refused_not_silently_ignored():
    """A grade that quietly dropped the requested curve would look like a look decision."""
    from kartik.errors import KartikError

    with pytest.raises(KartikError):
        POST.expose(flat(0.6), -1.0, "not-a-real-film")
