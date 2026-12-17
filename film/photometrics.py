"""Night-exterior photometry for BILLIONAIRE'S LAST LAP.

Measured, not guessed. Area-weighted light output was computed for every emissive
material in the assembled scene (``vertex areas x emission strength``) and the result
explained the blown-out dailies: the tower facades carry 12,000,000 m2 of emitting
surface, so a radiance of 34 W/m2.sr on them out-shines every practical in the scene by
two orders of magnitude, while the car lamps -- 5 m2 of headlamp lens -- were sitting at
14 and reading as dead.

Radiance is in W/m2.sr (Cycles' emission strength). Values are chosen so that

  * the road is lit by its sodium practicals (that is the exposure reference),
  * the skyline glows without lifting the blacks,
  * lenses, neon and sparks blow *locally* -- a clipped headlamp is what sells night
    automotive footage, a clipped sky is not.

Reference points: full moonlight on the ground ~0.001 W/m2.sr, a lit office window
~5-50, a sodium luminaire lens ~1e5 cd/m2, an LED headlamp projectolens far higher.
"""
from __future__ import annotations

# material name -> radiance (W/m2.sr). Assigned, not max()'d: the generators' own
# defaults are for daylight previz and are far too hot for a graded night.
EMISSIVE = {
    # --- city fabric -------------------------------------------------------
    # Scene-referenced, not absolute: 12,000,000 m2 of facade means even a physically
    # modest window radiance out-shines every practical in the shot. These three numbers
    # were picked by measurement (480x270 test renders) so the skyline contributes about
    # a third of the frame's light and no highlight clips. They work together with the
    # brick mortar duty cycle in kartik/city.py: ~8% of the facade is lit, and each of
    # those panes carries the radiance, which is what a real skyline looks like.
    "tower_glass": 0.026,
    "tower_stone": 0.016,
    "tower_dark": 0.021,
    "city_ground": 0.0,
    "sidewalk": 0.0,
    # --- road furniture ----------------------------------------------------
    "road_marking": 3.2,
    "road_paint_yellow": 4.0,
    "streetlamp_head": 2200.0,
    "tunnel_strip": 620.0,
    "rooftop_beacon": 900.0,
    # --- signage -----------------------------------------------------------
    "neon_cyan": 1100.0,
    "neon_magenta": 950.0,
    "neon_amber": 850.0,
    # --- car lamps (tiny areas: these are meant to clip) -------------------
    "headlamp_glow": 14000.0,
    "taillamp_glow": 7000.0,
    "brake_glow": 9000.0,
    "marker_glow": 2200.0,
    # --- aircraft ----------------------------------------------------------
    "nav_red": 2600.0,
    "nav_green": 2600.0,
    "nav_white": 3200.0,
    "strobe_white": 9000.0,
    "searchlight_lens": 6000.0,
    # --- accident ----------------------------------------------------------
    "spark": 9000.0,
    "flame": 2600.0,
    "glasschip": 900.0,
    "smoke_puff": 0.0,
    "moon_glow": 24.0,
}

# Everything in the "big area" group gets scaled by this so the skyline can be graded
# without disturbing the fixtures. TOWER_GLOW=0 gives a pure practical-lit night.
BIG_AREA_KEYS = ("tower_glass", "tower_stone", "tower_dark")
