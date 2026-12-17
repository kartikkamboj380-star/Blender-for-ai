"""BILLIONAIRE'S LAST LAP -- scene assembly and shot list.

Run directly to build and save the whole film scene:

    .venv/bin/python film/lastlap.py            # build, validate, save .blend + plan json
    .venv/bin/python film/lastlap.py --stills    # also drop one reference frame per shot

Every moving element comes from :mod:`kartik.dynamics`: the cars, the helicopters
that track them, the wheel angles, the slow-motion block and the crash all read the
same per-frame state, so nothing can drift out of agreement with anything else.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Callable, Dict, List, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from kartik import city as C
from kartik import dynamics as D
from kartik import aircraft as A
from kartik import vehicles as V
from kartik.animation import animate, keyframe
from kartik.camera import aim_euler
from kartik.scene import MaterialSpec, ObjectSpec, SceneSpec

FPS = 24.0
DURATION = 60.0
# the field, in grid order. Index 2 is the car that goes into the barrier.
ORDER = ["pagani_huayra", "bugatti_chiron", "lamborghini_aventador",
         "ferrari_sf90", "mclaren_750s", "koenigsegg_jesko"]
NFRAMES = int(FPS * DURATION)              # 1440
PROJECT = "film/billionaires_last_lap"
# Photometric calibration. Measured against the light-only render (emission killed), the
# practicals alone need +3.6 EV to sit at middle grey; at that gain the emissive fixtures
# have to be scaled or the towers and headlamps blow the frame. Both knobs are environmental
# so the look can be re-tuned without touching the table.
EM_SCALE = float(os.environ.get("EMISSION_SCALE", "1.0"))
MOON_POWER = float(os.environ.get("MOON_POWER", "1.1"))
FILM_EXPOSURE = float(os.environ.get("EXPOSURE", "1.85"))
TOWER_GLOW = float(os.environ.get("TOWER_GLOW", "1.0"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import photometrics as PHOTE  # noqa: E402  measured night photometry
SLOWMO = (725, 924)                        # frames of the accident block
SLOWMO_SCALE = 0.40


def time_scale(frame: int) -> float:
    """Story-seconds per frame: 1.0 normally, 0.40 across the accident."""
    return SLOWMO_SCALE if SLOWMO[0] <= frame < SLOWMO[1] else 1.0


_STORY_CACHE: list[float] = []


def story_time(frame: int) -> float:
    """Story seconds elapsed at film ``frame``. The slow-motion block compresses
    8.33 s of picture into 3.33 s of race time, so every timing in the film has to be
    converted through this or the cars arrive twenty seconds early."""
    while len(_STORY_CACHE) < int(frame):
        _STORY_CACHE.append(time_scale(len(_STORY_CACHE) + 1) / FPS)
    return float(sum(_STORY_CACHE[:int(frame) - 1]))


def calibrate(route, key: str, frames, *, s_target: float, f_target: int, s0: float,
              reaction: float, lane: int, lanes: int, path=None, v_lo: float = 35.0,
              v_hi: float = 95.0, iters: int = 20, brake_events=()) -> tuple[float, object]:
    """Solve for the target speed that puts the car at ``s_target`` on ``f_target``.

    Timing the picture on physics rather than asserting it: the first pass hard-coded
    speeds, launched the field 16 s early and drove them off the end of the route.
    """
    mid = 0.5 * (v_lo + v_hi)
    st = None
    for _ in range(iters):
        mid = 0.5 * (v_lo + v_hi)
        st = D.plan_car(route, key, frames, fps=FPS, s0=s0, v0=0.0, lane=lane, lanes=lanes,
                        wet=True, reaction=reaction, target_speed=mid, time_scale=time_scale,
                        path=path, brake_events=brake_events)
        if float(st.at(int(f_target))["s"]) < float(s_target):
            v_lo = mid
        else:
            v_hi = mid
    return mid, st


def macro_rig(key: str, anchor: str, pull: float, side: float, height: float) -> tuple:
    """Body-relative macro eye/target in metres, derived from the car's real dimensions.

    A close-up rig has to stand *outside* the panel it photographs: an eye placed inside
    the bodywork renders the inside of a mesh, which is what made the first macro dailies
    black. ``pull`` is the distance back from the feature, ``side`` the lateral sign.
    """
    m = V.CAR_MODELS[key]
    hl, hw, hh = m.length * 0.5, m.width * 0.5, m.height
    fw = hl * 0.26
    if anchor == "exhaust":
        tgt = (-hl + 0.10, side * hw * 0.40, 0.30)
        eye = (-hl - pull, side * (hw * 0.55 + pull * 0.30), 0.30 + height)
    elif anchor == "front":
        tgt = (hl - 0.14, side * hw * 0.32, 0.46)
        eye = (hl + pull * 0.80, side * (hw * 0.50 + pull * 0.28), 0.46 + height)
    elif anchor == "wheel":
        tgt = (hl - fw - 0.06, side * (hw - 0.12), 0.31)
        eye = (hl - fw + 0.34, side * (hw + pull * 0.62), 0.22 + height)
    elif anchor == "flank":
        tgt = (hl * 0.02, side * hw, hh * 0.52)
        eye = (-pull * 0.55, side * (hw + pull * 0.90), hh * 0.48 + height)
    elif anchor == "canopy":
        tgt = (-hl * 0.10, side * hw * 0.28, hh * 0.88)
        eye = (-hl * 0.10 + pull * 0.42, side * (hw * 0.62 + pull * 0.80), hh * 0.96 + height)
    elif anchor == "wing":
        tgt = (-hl + 0.16, 0.0, hh * 1.00)
        eye = (-hl - pull, side * hw * 0.30, hh * 1.04 + height)
    else:
        tgt = (-hl + 0.12, 0.0, hh * 0.35)
        eye = (-hl - pull, side * hw, hh * 0.45 + height)
    return (tuple(eye), tuple(tgt))


# --------------------------------------------------------------------------- shot list
# sec: on-screen duration; kind: rig archetype; lens/fstop: real optics.
# eye/target are (s, lateral, up) triples in *route* space, or callables.
SHOTS: List[dict] = [
    dict(name="A1_city_aerial", sec=3.5, lens=24.0, fstop=4.0, kind="aerial",
         eye=(lambda f, ctx: ctx["heli_cam_eye"](f, 232.0)), tgt=(lambda f, ctx: ctx["grid_center"](f, 60.0)),
         note="H125-mounted wide over the skyline at 232 m; the avenue and the field appear below."),
    dict(name="A2_drone_descend", sec=2.7, lens=28.0, fstop=5.6, kind="drone",
         eye=(lambda f, ctx: ctx["descend"](f, 170.0, 34.0)), tgt=(lambda f, ctx: ctx["grid_center"](f, 4.0)),
         note="Drone descends through the canyons onto the grid, push-in the whole time."),
    dict(name="A3_field_orbit", sec=2.3, lens=35.0, fstop=2.8, kind="orbit",
         eye=(lambda f, ctx: ctx["orbit"](f, 21.0, 2.1)), tgt=(lambda f, ctx: ctx["field_center"](f, 1.1)),
         note="Low orbit across the six cars on the line, wet asphalt reflecting the gantry."),
    dict(name="C1_pagani_exhaust", sec=2.0, lens=105.0, fstop=2.0, kind="macro", car=0,
         eye=macro_rig(ORDER[0], "exhaust", 2.3, -1.0, 0.16)[0],
         tgt=macro_rig(ORDER[0], "exhaust", 2.3, -1.0, 0.16)[1],
         note="Titanium quad outlets, heat glow cycling with the revs."),
    dict(name="C2_bugatti_lights", sec=1.9, lens=85.0, fstop=2.0, kind="macro", car=1,
         eye=macro_rig(ORDER[1], "front", 1.9, -1.0, 0.1)[0],
         tgt=macro_rig(ORDER[1], "front", 1.9, -1.0, 0.1)[1],
         note="Front light bar and the W16 grille, city neon sliding across the paint."),
    dict(name="C3_lambo_wheel", sec=1.9, lens=135.0, fstop=2.8, kind="macro", car=2,
         eye=macro_rig(ORDER[2], "wheel", 1.35, -1.0, 0.06)[0],
         tgt=macro_rig(ORDER[2], "wheel", 1.35, -1.0, 0.06)[1],
         note="Forged rim and caliper at ground level, tyre wall reading the load."),
    dict(name="C4_ferrari_paint", sec=1.8, lens=100.0, fstop=2.0, kind="macro", car=3,
         eye=macro_rig(ORDER[3], "flank", 1.75, -1.0, 0.05)[0],
         tgt=macro_rig(ORDER[3], "flank", 1.75, -1.0, 0.05)[1],
         note="Flank macro: the reflections are the shot -- that is what sells the clearcoat."),
    dict(name="C5_mclaren_canopy", sec=1.7, lens=50.0, fstop=2.0, kind="macro", car=4,
         eye=macro_rig(ORDER[4], "canopy", 1.6, -1.0, 0.22)[0],
         tgt=macro_rig(ORDER[4], "canopy", 1.6, -1.0, 0.22)[1],
         note="Cockpit glass and the mirror folding out, over-the-shoulder from the pit lane."),
    dict(name="C6_jesko_wing", sec=1.65, lens=200.0, fstop=2.8, kind="macro", car=5,
         eye=macro_rig(ORDER[5], "wing", 3.2, 1.0, 0.3)[0],
         tgt=macro_rig(ORDER[5], "wing", 3.2, 1.0, 0.3)[1],
         note="Long-lens from the tail: the active wing rises as the revs build."),
    dict(name="L1_launch_low", sec=2.4, lens=24.0, fstop=4.0, kind="roadlevel",
         eye=(lambda f, ctx: ctx["launch_cam"](f)), tgt=(lambda f, ctx: ctx["leader"](f, 0.75)),
         note="Camera on the tarmac, 26 m ahead of the grid: the field launches over it."),
    dict(name="L2_chase_side", sec=2.5, lens=35.0, fstop=2.8, kind="chase",
         eye=(lambda f, ctx: ctx["chase_eye"](f, 0.0, 1.95)), tgt=(lambda f, ctx: ctx["leader"](f, 0.9)),
         note="Roof camera on the chase car, side-by-side with the leader."),
    dict(name="L3_heli_tracking", sec=2.0, lens=50.0, fstop=4.0, kind="aerial",
         eye=(lambda f, ctx: ctx["heli_track_eye"](f, 78.0)), tgt=(lambda f, ctx: ctx["leader"](f, 0.6)),
         note="EC145 nose camera looking back down the avenue at the field."),
    dict(name="L4_drone_pullup", sec=1.7, lens=20.0, fstop=5.6, kind="drone",
         eye=(lambda f, ctx: ctx["pullup"](f)), tgt=(lambda f, ctx: ctx["leader"](f, 0.4)),
         note="Drone rises off the deck as the field accelerates away."),
    dict(name="B1_tele_pass", sec=1.9, lens=200.0, fstop=4.0, kind="static",
         eye=(lambda f, ctx: ctx["pack_cam"](f, -78.0, -23.0, 1.05)), tgt=(lambda f, ctx: ctx["leader"](f, 0.8)),
         note="Super-tele at the corner entry: 320 m of radius compressed into the frame."),
    dict(name="X1_traction_loss", sec=2.75, lens=40.0, fstop=2.8, kind="static",
         eye=(lambda f, ctx: ctx["corner_cam"](f, -12.4, 0.72, -34.0)), tgt=(lambda f, ctx: ctx["crash_car"](f, 0.6)),
         kind_override="roadlevel",
         note="Slow motion starts: the outside front goes light and the car refuses the corner."),
    dict(name="X2_impact", sec=3.0, lens=85.0, fstop=2.8, kind="static",
         eye=(lambda f, ctx: ctx["corner_cam"](f, 15.5, 1.45, 26.0)), tgt=(lambda f, ctx: ctx["crash_point"](f, 0.4)),
         note="Across the track. Carbon, glass and sparks go up on the contact frame."),
    dict(name="X3_roll", sec=2.6, lens=24.0, fstop=4.0, kind="static",
         eye=(lambda f, ctx: ctx["corner_cam"](f, 19.0, 2.2, 48.0)), tgt=(lambda f, ctx: ctx["crash_car"](f, 0.8)),
         note="Wide from the tunnel side as the car trips and rolls; the field swerves around it."),
    dict(name="X4_topdown", sec=2.0, lens=28.0, fstop=5.6, kind="aerial",
         eye=(lambda f, ctx: ctx["heli_over_crash"](f, 96.0)), tgt=(lambda f, ctx: ctx["crash_car"](f, 0.0)),
         note="Straight down from the hover: the roll, the smoke, the avoidances."),
    dict(name="T1_tunnel_entry", sec=2.4, lens=35.0, fstop=2.8, kind="static",
         eye=(lambda f, ctx: ctx["tunnel_mouth_cam"](f)), tgt=(lambda f, ctx: ctx["battle_pair"](f, 0.7)),
         note="The two survivors dive for the portal, sodium light banding across the glass."),
    dict(name="T2_tunnel_battle", sec=2.6, lens=50.0, fstop=2.0, kind="static",
         eye=(lambda f, ctx: ctx["tunnel_inside_cam"](f)), tgt=(lambda f, ctx: ctx["battle_pair"](f, 0.6)),
         note="Camera 40 m inside the tube, backing up toward the oncoming pair."),
    dict(name="T3_exit_burst", sec=2.4, lens=24.0, fstop=5.6, kind="roadlevel",
         eye=(lambda f, ctx: ctx["tunnel_exit_cam"](f)), tgt=(lambda f, ctx: ctx["battle_lead"](f, 0.8)),
         note="They come out of the dark into the bridge lights, side by side."),
    dict(name="BR1_bridge_side", sec=2.75, lens=135.0, fstop=2.8, kind="static",
         eye=(lambda f, ctx: ctx["bridge_side_cam"](f)), tgt=(lambda f, ctx: ctx["battle_lead"](f, 0.7)),
         note="From the pylon: long lens, the city glittering under the deck."),
    dict(name="BR2_bridge_hero", sec=3.0, lens=40.0, fstop=2.0, kind="chase",
         eye=(lambda f, ctx: ctx["bridge_hero_cam"](f)), tgt=(lambda f, ctx: ctx["battle_pair"](f, 0.9)),
         note="Anamorphic head-on, the chase car reversing down the deck."),
    dict(name="F1_finish_line", sec=2.5, lens=24.0, fstop=4.0, kind="roadlevel",
         eye=(lambda f, ctx: ctx["finish_cam"](f)), tgt=(lambda f, ctx: ctx["battle_pair"](f, 0.8)),
         note="On the line, both cars, the gantry screen strobing."),
    dict(name="F2_gantry_cam", sec=2.2, lens=28.0, fstop=2.8, kind="static",
         eye=(lambda f, ctx: ctx["gantry_cam"](f)), tgt=(lambda f, ctx: ctx["battle_lead"](f, 0.4)),
         note="From the gantry itself as they pass under it."),
    dict(name="F3_crane_title", sec=3.6, lens=35.0, fstop=5.6, kind="crane",
         eye=(lambda f, ctx: ctx["crane_up"](f, 78.0)), tgt=(lambda f, ctx: ctx["skyline_tilt"](f)),
         note="Crane rises off the tail of the field into the skyline for the title card."),
]


def shot_frames() -> tuple[List[dict], List[int]]:
    """Turn seconds into exact frame ranges covering 1..NFRAMES."""
    total_sec = sum(s["sec"] for s in SHOTS)
    scale = NFRAMES / total_sec
    out, f = [], 1
    for i, s in enumerate(SHOTS):
        dur = s["sec"] * scale
        n = max(2, int(round(dur)))
        if i == len(SHOTS) - 1:
            n = NFRAMES - f + 1
        shot = dict(s)
        shot["first"], shot["last"], shot["index"] = f, f + n - 1, i
        out.append(shot)
        f += n
    return out, [s["first"] for s in out]


# --------------------------------------------------------------------------- helpers
def _mat(spec: SceneSpec, name: str, **fields) -> str:
    m = spec.materials.get(name) or MaterialSpec(name=name)
    for k, v in fields.items():
        if hasattr(m, k):
            setattr(m, k, v)
    spec.materials[name] = m
    return name


def _light(spec: SceneSpec, name: str, kind: str, loc, *, power: float, color: str,
           size: float = 0.5, spread_deg: float | None = None, aim=None,
           angle_deg: float = 0.53) -> str:
    """Add a light. ``aim`` is a world point to point the fixture at; a sun uses
    ``angle_deg`` for its angular diameter (the real sun/moon is 0.53 deg)."""
    rot = (0.0, 0.0, 0.0)
    if aim is not None:
        import numpy as _np
        from kartik.camera import aim_euler as _aim
        rot = _aim(_np.array(loc, float), _np.array(aim, float))
    d = {"type": kind, "energy": float(power), "color": color}
    if kind in ("area", "disk"):
        d["shape"] = "DISK" if kind == "disk" else "RECTANGLE"
        d["size"] = float(size)
        d["radius"] = float(size) * 0.5
    elif kind == "point":
        d["size"] = float(size)
        d["radius"] = float(size) * 0.5
    elif kind == "spot":
        d["size"] = float(size)
        d["spot_size"] = math.radians(spread_deg or 40.0)
        d["spot_blend"] = 0.35
    elif kind == "sun":
        d["angle"] = math.radians(angle_deg)
    spec.add(ObjectSpec(name=name, kind="light", location=tuple(float(x) for x in loc),
                        rotation_euler=tuple(float(x) for x in rot), light=d))
    return name


def add_smoke(spec: SceneSpec, name: str, origin: Tuple[float, float, float], direction: Tuple[float, float],
              frames: Sequence[int], start: int, count: int = 26, grow: float = 0.85,
              drift: float = 4.2, material: str = "smoke_puff", seed: int = 1) -> List[str]:
    """Tyre smoke as advected blend-mode billboards.

    A smoke volume would have doubled the frame time on this hardware; this is the
    same shape of answer production teams use for high-speed car coverage -- a
    hundred soft sprites, driven by the slip window, graded by the post pass.
    """
    rng = np.random.default_rng(seed)
    made = []
    for i in range(count):
        life = rng.uniform(0.45, 1.5)
        delay = rng.uniform(0.0, 1.0)
        ang = rng.uniform(0.0, 2 * math.pi)
        spd = rng.uniform(0.6, 3.4)
        vx = direction[0] * drift + math.cos(ang) * spd
        vy = direction[1] * drift + math.sin(ang) * spd
        vz = rng.uniform(0.5, 1.9)
        f0 = start + delay * (frames[-1] - start) * 0.35
        f1 = f0 + life * 24.0
        ss = float(rng.uniform(0.35, 0.95))
        rad = float(rng.uniform(0.55, 1.35))
        obj = spec.add(ObjectSpec(name=f"{name}_{i}", kind="mesh", primitive="ico_sphere",
                                  params={"radius": rad, "subdivisions": 1},
                                  location=(origin[0], origin[1], origin[2] + 0.2),
                                  material=material, scale=(ss,) * 3, show_in_preview=False))
        ks = [f for f in frames if f0 - 6 <= f <= f1 + 6] or [int(f0)]
        if len(ks) < 2:
            continue
        t = np.array([(f - f0) / max(1e-6, f1 - f0) for f in ks], float)
        for ch, v0 in ((0, origin[0]), (1, origin[1])):
            animate(spec, obj.name, f"location[{ch}]", ks, [v0 + [vx, vy][ch] * tt * life for tt in t],
                    interpolation="linear")
        animate(spec, obj.name, "location[2]", ks,
                [origin[2] + 0.2 + vz * tt * life * 0.9 for tt in t], interpolation="linear")
        g = grow * life
        animate(spec, obj.name, "scale[0]", ks, [ss * (0.35 + tt * g) for tt in t], interpolation="linear")
        animate(spec, obj.name, "scale[1]", ks, [ss * (0.35 + tt * g) for tt in t], interpolation="linear")
        animate(spec, obj.name, "scale[2]", ks, [ss * (0.28 + tt * g * 0.8) for tt in t], interpolation="linear")
        made.append(obj.name)
    return made


def add_sparks(spec: SceneSpec, name: str, origin, normal, frames, start, count: int = 44,
               speed: float = 22.0, material: str = "spark") -> List[str]:
    rng = np.random.default_rng(7)
    made = []
    for i in range(count):
        a = rng.uniform(0.0, 2 * math.pi)
        up = rng.uniform(0.35, 1.0)
        sp = speed * rng.uniform(0.35, 1.0)
        vx = normal[0] * sp * 0.55 + math.cos(a) * sp * 0.6
        vy = normal[1] * sp * 0.55 + math.sin(a) * sp * 0.6
        vz = sp * up * 0.8
        life = rng.uniform(0.22, 0.7)
        f0 = start + rng.uniform(0, 3)
        f1 = f0 + life * 24.0
        obj = spec.add(ObjectSpec(name=f"{name}_{i}", kind="mesh", primitive="cube",
                                  params={"size": 0.05}, location=origin, material=material,
                                  show_in_preview=False))
        ks = [f for f in frames if f0 <= f <= f1] or [int(f0)]
        if len(ks) < 2:
            continue
        t = np.array([(f - f0) / max(1e-6, f1 - f0) for f in ks], float)
        g = 9.81 * life
        animate(spec, obj.name, "location[0]", ks, [origin[0] + vx * tt * life for tt in t], interpolation="linear")
        animate(spec, obj.name, "location[1]", ks, [origin[1] + vy * tt * life for tt in t], interpolation="linear")
        animate(spec, obj.name, "location[2]", ks,
                [origin[2] + (vz * tt - 0.5 * g * tt * tt) * life for tt in t], interpolation="linear")
        animate(spec, obj.name, "scale[0]", ks, [1.0 - 0.85 * tt for tt in t], interpolation="linear")
        animate(spec, obj.name, "scale[1]", ks, [1.0 - 0.85 * tt for tt in t], interpolation="linear")
        animate(spec, obj.name, "scale[2]", ks, [1.0 - 0.85 * tt for tt in t], interpolation="linear")
        made.append(obj.name)
    return made


# --------------------------------------------------------------------------- build
def build(fx_frames: int = NFRAMES, quality: float = 1.0) -> tuple[SceneSpec, dict]:
    """Assemble the whole 60-second film. Returns (spec, context)."""
    frames = list(range(1, fx_frames + 1))
    spec = SceneSpec(name="billionaires_last_lap")
    spec.fps = FPS
    spec.frame_start, spec.frame_end = 1, fx_frames
    route = C.default_route()
    info = C.build_city(spec, route, seed=7, detail=quality)
    mats = info["materials"]
    _mat(spec, "smoke_puff", base_color="#8f959c", metallic=0.0, roughness=1.0,
         alpha=0.13, blend_mode="blend", emission_color="#c8ccd2", emission_strength=0.10)
    _mat(spec, "spark", base_color="#1a1206", emission_color="#ffb43c", emission_strength=64.0,
         roughness=0.5)
    _mat(spec, "flame", base_color="#1a0b02", emission_color="#ff7a1a", emission_strength=42.0)
    _mat(spec, "moon_glow", base_color="#0e1220", emission_color="#9fb6d8", emission_strength=1.6)
    _mat(spec, "chase_paint", base_color="#0d0f12", metallic=0.55, roughness=0.30,
         coat=0.7, coat_roughness=0.08)

    shots, _starts = shot_frames()

    # ---- the field: six cars, four of them surviving to the finish ------------
    order = ["pagani_huayra", "bugatti_chiron", "lamborghini_aventador",
             "ferrari_sf90", "mclaren_750s", "koenigsegg_jesko"]
    grid_lane = {0: 2, 1: 3, 2: 1, 3: 4, 4: 0, 5: 2}
    crash_car = 2                                  # the Aventador goes into the barrier
    cars, states = [], []
    # story beats in *story time* (seconds): launch at 8.0 s, crash onset 28.0 s
    for i, key in enumerate(order):
        m = V.CAR_MODELS[key]
        pos = route.position(C.GRID_S + i * 9.0, route.lane_offset(grid_lane[i], 5, 18.0), 0.0)
        parts = V.build_car(spec, f"car{i}", key, position=pos, heading=route.heading_at(C.GRID_S + i * 9.0))
        cars.append(parts)
    # ---- race timeline -------------------------------------------------------
    # Story seconds, converted through story_time() so the slow-motion block is honoured.
    # The field sits on the grid until the start; the speeds are solved so each landmark
    # (corner, tunnel, bridge, flag) is reached on the frame the shot table expects.
    LIGHTS_OUT = 16.0
    ONSET = SLOWMO[0] + 6                     # traction loss, first frame of the speed ramp
    FLAG = {"pagani_huayra": 1300, "bugatti_chiron": 1304, "ferrari_sf90": 1330,
            "mclaren_750s": 1344, "koenigsegg_jesko": 1358}
    for i, parts in enumerate(cars):
        s0 = C.GRID_S + i * 9.0
        lane = grid_lane[i]
        is_crash = (i == crash_car)
        plan_frames = frames
        path = scripted_lanes(route, plan_frames, i, order, time_scale)
        reaction = LIGHTS_OUT + i * 0.14
        if is_crash:
            # the crash car is a shade quicker to the corner -- it is the one that overdrives it
            v_target, pre = calibrate(route, order[i], plan_frames, s_target=C.CRASH_S - 62.0,
                                      f_target=ONSET, s0=s0, reaction=reaction, lane=lane,
                                      lanes=5, path=path)
            st, impact = D.plan_crash(route, order[i], plan_frames, fps=FPS, onset_frame=ONSET,
                                      s_at_onset=float(pre.at(ONSET)["s"]),
                                      v_at_onset=float(pre.at(ONSET)["v"]), lane=lane, lanes=5,
                                      time_scale=time_scale, pre=pre)
            D.apply_vehicle(spec, parts, st, route, fps=FPS)
            D.apply_crash(spec, parts, impact, plan_frames, st, fps=FPS,
                          debris_material=parts["materials"]["carbon"])
            states.append(st)
            cars[i]["impact"] = impact
            cars[i]["v_target"] = v_target
            continue
        # Survivors. The two front-runners are solved to cross the flag on their allotted
        # frame; the backmarkers are capped to a fraction of that so the finale is genuinely
        # a two-car duel, and everyone lifts off the throttle once the yellow is out.
        f_flag = FLAG.get(order[i], 1340)
        duel = order[i] in ("pagani_huayra", "bugatti_chiron")
        brakes = [(story_time(f_flag) + 1.1, 24.0, 0.9), (story_time(f_flag) + 3.2, 9.0, 0.85)]
        if not duel:
            brakes = [(story_time(ONSET) + 2.2 + 0.4 * i, 41.0, 0.8)] + brakes
        v_target, st2 = calibrate(route, order[i], plan_frames, s_target=C.FINISH_S,
                                  f_target=f_flag, s0=s0, reaction=reaction, lane=lane,
                                  lanes=5, path=path,
                                  v_hi=(95.0 if duel else 74.0),
                                  brake_events=brakes if not duel else [])
        st2 = D.plan_car(route, order[i], plan_frames, fps=FPS, s0=s0, v0=0.0, lane=lane, lanes=5,
                         wet=True, reaction=reaction, target_speed=v_target, time_scale=time_scale,
                         brake_events=brakes, path=path)
        D.apply_vehicle(spec, parts, st2, route, fps=FPS)
        states.append(st2)
        cars[i]["plan"] = st2
        cars[i]["v_target"] = v_target

    # ---- chase / camera car ---------------------------------------------------
    chase = V.build_car(spec, "chase", "ferrari_sf90",
                        position=route.position(C.GRID_S - 4.0, -6.4, 0.0),
                        heading=0.0, lights_on=True)
    chase["paint_override"] = spec.materials[chase["materials"]["paint"]]
    chase_parts_obj = spec.object(chase["body"])
    if chase_parts_obj is not None:
        chase_parts_obj.material = _mat(spec, "chase_paint", base_color="#0b0d10", metallic=0.55,
                                        roughness=0.30, coat=0.7, coat_roughness=0.08)
    chase_plan = D.plan_car(route, "ferrari_sf90", frames, fps=FPS, s0=C.GRID_S - 4.0, v0=0.0,
                            lane=0, lanes=5, wet=True, reaction=LIGHTS_OUT + 2.2,
                            target_speed=70.0, time_scale=time_scale,
                            brake_events=[(story_time(FLAG["pagani_huayra"]) + 1.4, 24.0, 0.9)],
                            path=scripted_lanes(route, frames, 99, order, time_scale))
    D.apply_vehicle(spec, chase, chase_plan, route, fps=FPS)
    # roof camera pod on the chase car
    _box_on(spec, chase["root"], "chase_pod", (0.05, 0.0, 1.24), (0.42, 0.30, 0.26), "chase_paint")

    # ---- helicopters ----------------------------------------------------------
    helis = []
    for i, (key, alt, off) in enumerate((("h125", 240.0, 10.0), ("ec145", 96.0, -26.0), ("md500", 62.0, 34.0))):
        parts = A.build_heli(spec, f"heli{i}", key, position=route.position(40.0, off, alt), heading=0.0)
        helis.append(parts)
    drone = A.build_drone(spec, "drone0", position=route.position(120.0, -14.0, 38.0))

    # ---- moon + city bounce ---------------------------------------------------
    spec.add(ObjectSpec(name="moon", kind="light", location=(600.0, -1400.0, 900.0),
                        rotation_euler=aim_euler((600, -1400, 900), (route.length * 0.5, 0, 0)),
                        light={"type": "sun", "energy": 0.42, "color": "#a8c4e8",
                               "angle": math.radians(0.9)}))
    spec.add(ObjectSpec(name="moon_disc", kind="mesh", primitive="disc",
                        params={"radius": 26.0, "segments": 48},
                        location=(1500.0, -3600.0, 1250.0),
                        rotation_euler=aim_euler((1500, -3600, 1250), (route.length * 0.5, 0, 0)),
                        material="moon_glow"))
    # bounce fill so the shadow side of the cars still has a gradient
    # ---- lamps, practicals and the night-exterior rig --------------------------
    # Assign the measured photometric table (see film/photometrics.py). Assignment, not
    # max(): the generators' defaults are daylight previz values and two orders of
    # magnitude too hot for a graded night -- that is what blew the first dailies.
    for key, value in PHOTE.EMISSIVE.items():
        for nm, m in spec.materials.items():
            if nm == key or nm.endswith("_" + key) or key in nm.split("_")[-2:]:
                m.emission_strength = value * (TOWER_GLOW if key in PHOTE.BIG_AREA_KEYS else 1.0)
    if EM_SCALE != 1.0:
        for m in spec.materials.values():
            if getattr(m, "emission_strength", 0.0):
                m.emission_strength = float(m.emission_strength) * EM_SCALE

    # Moonlight is directional. A point light 600 m away is inverse-square dead, which is
    # precisely why the first dailies came out black bar a couple of glinting barriers.
    spec.add(ObjectSpec(
        name="moon", kind="light", location=(0.0, 0.0, 300.0),
        rotation_euler=(math.radians(52.0), 0.0, math.radians(-128.0)),
        light={"type": "sun", "energy": MOON_POWER, "color": "#9fbcff", "angle": math.radians(0.53)}))

    # Sodium practicals follow the road. 1.6 kW from 9.4 m is what puts light on the
    # wet asphalt and makes the reflections the whole brief rests on.
    n_hps = 0
    for s_met in range(60, int(route.length), 120):
        pos = route.position(float(s_met), 0.0, 0.0)
        _light(spec, f"hps_{s_met}", "area", (pos[0], pos[1], pos[2] + 9.4), power=1700.0,
               color="#ffc27a", size=1.2, aim=(pos[0], pos[1], pos[2]))
        n_hps += 1

    # Set lighting: real night exteriors are lit, not found. One soft airball stands over
    # each story zone -- 26 m across at 80 m, cool, aimed down. That is the moon-for-a-day
    # trick inverted, and it is what gives the cars their shape and the paint its specular.
    n_fill = 0
    zones = sorted({int(round(C.GRID_S / 100) * 100), int(C.CRASH_S - 120), int(C.CRASH_S + 60),
                    int(C.SECTION_TUNNEL[0]) - 40, int(C.SECTION_TUNNEL[0]) + 100,
                    int(C.SECTION_BRIDGE[0]) + 60, int(C.SECTION_BRIDGE[1]) - 60,
                    int(C.FINISH_S) - 60, int(C.FINISH_S) + 60})
    for zone in zones:
        pos = route.position(float(min(zone, route.length - 1.0)), 0.0, 0.0)
        _light(spec, f"airball_{zone}", "area", (pos[0], pos[1], pos[2] + 82.0), power=11000.0,
               color="#b9ccf0", size=30.0, aim=(pos[0], pos[1], pos[2]))
        n_fill += 1
    if C.SECTION_TUNNEL:                        # the tunnel is a lighting set of its own
        a, b = C.SECTION_TUNNEL
        for s_met in range(int(a) + 25, int(b), 50):
            pos = route.position(float(s_met), 0.0, 0.0)
            _light(spec, f"sodium_{s_met}", "area", (pos[0], pos[1], pos[2] + 5.2), power=900.0,
                   color="#ffb46a", size=2.6, aim=(pos[0], pos[1], pos[2]))
            n_fill += 1
    # ---- accident FX ----------------------------------------------------------
    impact = cars[crash_car].get("impact") or {}
    fx: dict = {"smoke": [], "sparks": []}
    if impact.get("hit"):
        p = impact["position"]
        st = cars[crash_car]["plan"] if "plan" in cars[crash_car] else states[crash_car]
        nrm = (-math.sin(route.heading_at(impact["s"])), math.cos(route.heading_at(impact["s"])))
        fx["sparks"] = add_sparks(spec, "spark", (p[0], p[1], 0.45), (-nrm[0], -nrm[1]), frames,
                                  int(impact["frame"]), count=52, speed=26.0)
        fx["glass"] = add_sparks(spec, "glasschip", (p[0], p[1], 0.9), (-nrm[0], -nrm[1]), frames,
                                 int(impact["frame"]) + 1, count=30, speed=17.0, material="car0_glass")
        # the slide smoke from the outer front tyre
        for k, ev in enumerate(D.smoke_events(states[crash_car], FPS, threshold=0.22)):
            pos = route.position(ev["s"], route.station_at(ev["s"]).width * 0.5 - 1.2, 0.25)
            hd = route.heading_at(ev["s"])
            fx["smoke"] += add_smoke(spec, f"slide_smoke{k}", pos, (math.cos(hd), math.sin(hd)),
                                     frames, ev["frame_start"], count=34, drift=5.5, seed=11 + k)
    # launch smoke from every car's rears
    for i, st in enumerate(states):
        if i == crash_car:
            continue
        ev0 = {"s": C.GRID_S + i * 9.0 - 1.6, "frame_start": int(471 + i * 3)}
        hd = route.heading_at(ev0["s"])
        pos = route.position(ev0["s"], route.lane_offset(grid_lane[i], 5, 18.0), 0.22)
        fx["smoke"] += add_smoke(spec, f"launch_smoke{i}", pos, (math.cos(hd), math.sin(hd)), frames,
                                 ev0["frame_start"], count=22, drift=3.2, seed=31 + i)

    # ---- rotors: real rpm, so the blur is real --------------------------------
    for parts in helis + [drone]:
        spinners = [parts["rotor"]] if "rotor" in parts else []
        tail = [parts["tail_rotor"]] if "tail_rotor" in parts else []
        m = parts.get("model")
        if m is not None:
            revs = m.rpm / 60.0
            animate(spec, parts["rotor"], "rotation_euler[2]", frames,
                    [2 * math.pi * revs * (f / FPS) for f in frames], interpolation="linear")
            tprev = getattr(m, "tail_rpm", 2000.0) / 60.0
            animate(spec, parts["tail_rotor"], "rotation_euler[0]", frames,
                    [2 * math.pi * tprev * (f / FPS) for f in frames], interpolation="linear")
        else:
            for j, pn in enumerate(parts.get("props", [])):
                animate(spec, pn, "rotation_euler[2]", frames,
                        [(-1) ** j * 2 * math.pi * 150.0 * (f / FPS) for f in frames], interpolation="linear")

    # ---- cameras --------------------------------------------------------------
    ctx = make_context(route, cars, states, helis, drone, chase_plan, impact, shots)
    cams = []
    for shot in shots:
        cams.append(author_camera(spec, shot, ctx, route))

    # ---- render settings ------------------------------------------------------
    spec.render.engine = "cycles"
    spec.render.samples = int(20 * quality)
    spec.render.adaptive_sampling = True
    spec.render.adaptive_threshold = 0.14
    spec.render.denoise = True
    spec.render.denoiser = "OPENIMAGEDENOISE"
    spec.render.use_motion_blur = True
    spec.render.shutter = 0.5
    spec.render.max_bounces = 3
    spec.render.diffuse_bounces = 1
    spec.render.glossy_bounces = 2
    spec.render.transmission_bounces = 4
    spec.render.volume_bounces = 0
    spec.render.caustics = False
    spec.render.clamp_direct = 8.0
    spec.render.clamp_indirect = 4.0
    spec.render.persistent_data = True
    spec.render.max_duration = float(os.environ.get("FRAME_SECONDS", "4.5"))
    spec.render.color_management = "AgX"
    spec.render.look = "AgX - Medium High Contrast"
    spec.render.exposure = FILM_EXPOSURE
    spec.render.resolution = [int(1280 * quality), int(720 * quality)]
    # Pin the geometry. On a 3.6 GB box the memory plan used to trade resolution for headroom, and
    # because the plan is recomputed per scene.set it did so *differently for every shot*: 317 of the
    # first 845 frames came back at 640x360, 678x382, 1152x648 and so on -- unencodable, and enough to
    # make the look-dev numbers (measured on 640x360) describe a different picture than the one being
    # rendered. A film's frame size is a creative decision, not a resource to economise on.
    spec.render.percentage = 100
    spec.render.auto_resolution = False
    spec.render.fps = int(FPS)
    return spec, {**ctx, "shots": shots, "cars": cars, "states": states, "helis": helis,
                  "drone": drone, "chase": chase, "route": route, "cameras": cams, "fx": fx,
                  "crash": cars[crash_car].get("impact") or {},
                  "info": info, "mats": mats, "crash_car": crash_car}


def _box_on(spec: SceneSpec, parent: str, name: str, loc, size, material) -> None:
    from kartik.geometry import cube
    v = np.asarray(cube(1.0).verts, float) * np.asarray(size, float)
    from kartik.geometry import pad_faces
    f = [tuple(int(i) for i in x) for x in np.asarray(cube(1.0).faces, int)]
    spec.add(ObjectSpec(name=name, kind="mesh",
                        mesh=__import__("kartik.geometry", fromlist=["MeshSpec"]).MeshSpec(
                            verts=np.asarray(v, np.float32), faces=pad_faces(f), smooth=False, name=name),
                        location=loc, parent=parent, material=material))


def scripted_lanes(route, frames, car_index, order, tscale) -> list[float]:
    """Where each car should be laterally, frame by frame.

    Positions are expressed as waypoints in *screen* time so the running order --
    the battle, the accident, the two-car finish -- is authored, while the physics
    still decides how the car gets there.
    """
    lanes = {0: 3.4, 1: 0.4, 2: -3.2, 3: 6.4, 4: -6.4, 5: 3.0, 99: -6.0}
    start = lanes.get(car_index, 0.0)
    if car_index == 99:
        wps = [(1, -6.2), (300, -6.2), (520, -5.6), (900, -5.2), (1440, -5.0)]
        return D.scripted_path(route, frames, wps)
    if car_index == 2:                      # the car that crashes
        wps = [(1, start), (470, start), (700, start + 0.6), (860, start + 0.6)]
        return D.scripted_path(route, frames, wps)
    if car_index in (0, 1):                 # Pagani and Bugatti: the two survivors
        mid = 5.2 if car_index == 0 else -5.2
        wps = [(1, start), (470, start * 0.6), (700, -1.0 if car_index == 0 else 1.0),
               (760, mid * 0.7), (1000, mid), (1250, -mid * 0.5), (1440, 2.4 if car_index == 0 else -2.4)]
    else:                                   # the rest of the field behind the crash
        wps = [(1, start), (470, start), (720, start * 0.5 + (1.5 if start < 0 else -1.5)),
               (860, start * 0.4), (1100, start * 0.2 + 4.0), (1440, 6.0 if car_index % 2 else -7.0)]
    return D.scripted_path(route, frames, wps)


# --------------------------------------------------------------------------- visibility
# Hiding is per-camera, so it cannot be decided while the 26 cameras are authored: the
# flags live on shared objects and would accumulate (the last shot's rules would blank
# every other camera -- a dailies pass of near-black frames is how that showed up).
# Instead the renderer sets the rules for the shot it is about to draw, immediately
# before that shot's scene.set, which also keeps the Cycles shading budget down.
VIS_RULES = {
    "macro": {"hide_heli": True, "hide_other_cars": True, "hide_fx": True},
    "roadlevel": {"hide_heli": True},
    "static": {"hide_heli": True},
    "chase": {"hide_heli": True},
    "crane": {}, "aerial": {}, "drone": {}, "orbit": {}, "crash": {},
}


def apply_shot_visibility(spec: SceneSpec, ctx: dict, shot: dict) -> dict:
    """Set camera-ray visibility for exactly one shot. Returns what was culled."""
    rules = VIS_RULES.get(shot.get("kind_override", shot.get("kind", "")), {})
    hidden: list[str] = []
    air_names = []
    for parts in ctx.get("helis", []):
        air_names.extend(list(parts.get("objects", [])) + list(parts.get("discs", [])))
        air_names.extend(parts.get("rotors", []))
    drone = ctx.get("drone") or {}
    if drone.get("body"):
        air_names.append(drone["body"])
    air_names.extend(drone.get("props", []))
    fx = ctx.get("fx") or {}
    fx_names = list(fx.get("smoke", [])) + list(fx.get("sparks", [])) + list(fx.get("glass", [])) \
        + list((ctx.get("crash") or {}).get("debris", []))
    subject = shot.get("car")
    for ob in spec.objects:
        nm = ob.name
        hide = False
        if rules.get("hide_heli") and nm in air_names:
            hide = True
        elif rules.get("hide_fx") and nm in fx_names:
            hide = True
        elif rules.get("hide_other_cars") and subject is not None:
            for j, parts in enumerate(ctx["cars"]):
                if j == subject:
                    continue
                if nm in set(parts["objects"]) | {parts["root"]} | {w["tyre"] for w in parts["wheels"]} \
                        | {w["rim"] for w in parts["wheels"]} | {w["hub"] for w in parts["wheels"]}:
                    hide = True
        ob.hide_render = hide
        if hide:
            hidden.append(nm)
    # `signature` is what the renderer keys its scene re-ingest on: hide_render lives in the
    # compiled document, so a frame only costs the ~220 s Cycles rebuild when this set changes.
    # Shot order was chosen so the cull-heavy macro block is contiguous -- see render_film.py.
    return {"shot": shot["name"], "hidden": len(hidden), "names": hidden[:40],
            "signature": hash(frozenset(hidden))}


def make_context(route, cars, states, helis, drone, chase_plan, impact, shots) -> dict:
    """Named shot primitives. Every camera in the film is built out of these."""

    def state_at(i, f):
        st = states[i]
        return st.at(int(f))

    def lead_state(f):
        # the front-running car at frame f (the Pagani, once the field has strung out)
        cand = [i for i in range(len(states)) if i != 2 and cars[i].get("plan") is not None]
        best, bs = None, -1e9
        for i in cand:
            try:
                s = float(cars[i]["plan"].at(int(f))["s"])
            except Exception:
                continue
            if s > bs:
                best, bs = i, s
        return best if best is not None else 0

    def pos_of(i, f, up=0.0, lat_extra=0.0):
        st = states[i] if cars[i].get("plan") is None else cars[i]["plan"]
        d = st.at(int(f))
        return route.position(d["s"], d["lateral"] + lat_extra, up)

    def _f(f, ctx, fn, default):
        return fn(f, ctx) if callable(fn) else fn

    def grid_center(f, up):
        return route.position(C.GRID_S + 22.0, 0.0, up)

    def field_center(f, up):
        return route.position(C.GRID_S + 26.0, 0.0, up)

    def heli_cam_eye(f, alt):
        # a helicopter in a banked tracking pass, arc-length addressed like a car
        s = 130.0 + (f / FPS) * 26.0
        lat = 22.0 * math.sin(f / 190.0)
        base = route.position(s, lat, alt)
        return (base[0], base[1], base[2] + 1.6 * math.sin(f / 37.0))

    def heli_track_eye(f, alt):
        lead = lead_state(f)
        d = cars[lead].get("plan", states[lead]).at(int(f))
        s = d["s"] + 46.0 + 8.0 * math.sin(f / 210.0)
        return route.position(s, 6.0, alt + 3.0 * math.sin(f / 90.0))

    def heli_over_crash(f, alt):
        p = crash_xy(f)
        return (p[0] + 6.0 * math.sin(f / 120.0), p[1] + 6.0 * math.cos(f / 140.0), alt)

    def crash_xy(f):
        if impact.get("hit") and f >= impact["frame"]:
            sim = impact.get("sim")
            k = min(len(sim.locations["crash_car"]) - 1, max(0, int(f - impact["frame"])))
            v = np.asarray(sim.locations["crash_car"][k], float)
            return (float(v[0]), float(v[1]))
        d = cars[2].get("plan", states[2]).at(int(f))
        p = route.position(d["s"], d["lateral"], 0.0)
        return (p[0], p[1])

    def crash_car(f, up):
        x, y = crash_xy(f)
        return (x, y, up + 0.4)

    def crash_point(f, up):
        p = impact.get("position") or crash_xy(f)
        return (p[0], p[1], up + 0.5)

    def leader(f, up):
        lead = lead_state(f)
        d = cars[lead].get("plan", states[lead]).at(int(f))
        return route.position(d["s"], d["lateral"], up)

    def battle_lead(f, up):
        return leader(f, up)

    def battle_pair(f, up):
        a = leader(f, up)
        b = cars[1].get("plan", states[1]).at(int(f))
        pb = route.position(b["s"], b["lateral"], up)
        return ((a[0] + pb[0]) * 0.5, (a[1] + pb[1]) * 0.5, up)

    def chase_eye(f, lat, up):
        d = chase_plan.at(int(f))
        p = route.position(d["s"], d["lateral"], up)
        return p

    def descend(f, alt0, alt1):
        u = min(1.0, f / 150.0)
        s = C.GRID_S - 260.0 + u * 200.0
        alt = alt0 + (alt1 - alt0) * (u * u * (3 - 2 * u))
        return route.position(s, 18.0 * (1 - u), alt)

    def orbit(f, radius, up):
        i0 = [s for s in shots if s["name"] == "A3_field_orbit"][0]
        u = (f - i0["first"]) / max(1, i0["last"] - i0["first"])
        ang = math.radians(-52.0 + 96.0 * u)
        c = route.station_at(C.GRID_S + 26.0)
        return (c.x + radius * math.cos(ang), c.y + radius * math.sin(ang), up + 1.2 * math.sin(u * math.pi))

    def pullup(f):
        lead = lead_state(f)
        d = cars[lead].get("plan", states[lead]).at(int(f))
        u = min(1.0, max(0.0, (f - 637) / 41.0))
        return route.position(d["s"] - 16.0, 9.0, 1.4 + 26.0 * u)

    def pack_cam(f, lead_m, lat, up):
        """A trackside rig set where the pack will be mid-shot. The camera stays fixed --
        that is what a real race camera is -- but its station is chosen from the solved
        physics, so the edit and the race cannot drift apart."""
        sh = next((x for x in shots if x["first"] <= f <= x["last"]), shots[0])
        mid = (sh["first"] + sh["last"]) // 2
        li = lead_state(mid)
        d = cars[li].get("plan", states[li]).at(mid)
        p3 = route.position(d["s"] + lead_m, lat, up)
        return (p3[0], p3[1], p3[2])

    def launch_cam(f):
        """Set piece: the rig sits on the tarmac 34 m ahead of the front car and the field
        launches over it, so it has to be keyed to where the grid actually is."""
        li = max(range(len(cars)), key=lambda j: float((cars[j].get("plan") or states[j]).at(f)["s"]))
        d = (cars[li].get("plan") or states[li]).at(int(f))
        p3 = route.position(d["s"] + 34.0, -6.4, 0.42)
        return (p3[0], p3[1], p3[2])

    def corner_cam(f, lat, up, ahead=0.0):
        """Trackside rig beside the accident. The impact side and station come from the
        solved crash, so the camera is never left pointing at empty asphalt."""
        imp = impact or {}
        s_met = float(imp.get("s") or 690.0) + 8.0 + ahead
        if imp.get("lat") is not None and imp["lat"] < 0:
            lat = -lat if lat > 0 else lat          # the car left the road to the left
        p = route.position(s_met, lat, max(up, 0.55))
        return (p[0], p[1], p[2])

    def tunnel_mouth_cam(f):
        p = route.position(C.SECTION_TUNNEL[0] - 26.0, 11.5, 1.5)
        return (p[0], p[1], p[2])

    def tunnel_inside_cam(f):
        s = C.SECTION_TUNNEL[0] + 120.0 - min(60.0, (f - 1031) * 1.6)
        p = route.position(s, -5.2, 1.35)
        return (p[0], p[1], p[2])

    def tunnel_exit_cam(f):
        p = route.position(C.SECTION_TUNNEL[1] + 12.0, -9.8, 0.75)
        return (p[0], p[1], p[2])

    def bridge_side_cam(f):
        s = C.SECTION_BRIDGE[0] + 150.0 + (f - 1151) * 1.1
        p = route.position(s, 17.5, 3.4)
        return (p[0], p[1], p[2])

    def bridge_hero_cam(f):
        lead = lead_state(f)
        d = cars[lead].get("plan", states[lead]).at(int(f))
        p = route.position(d["s"] + 34.0 - (f - 1219) * 0.5, 2.2, 1.15)
        return (p[0], p[1], p[2])

    def finish_cam(f):
        p = route.position(C.FINISH_S + 10.0, -7.4, 0.55)
        return (p[0], p[1], p[2])

    def gantry_cam(f):
        p = route.position(C.FINISH_S + 3.0, 0.0, 9.4)
        return (p[0], p[1], p[2])

    def crane_up(f, alt):
        lead = lead_state(f)
        d = cars[lead].get("plan", states[lead]).at(int(f))
        u = min(1.0, (f - [s for s in shots if s["name"] == "F3_crane_title"][0]["first"]) / 84.0)
        return route.position(d["s"] - 26.0, 6.0, 1.4 + alt * u * u)

    def skyline_tilt(f):
        c = route.station_at(C.FINISH_S)
        u = min(1.0, (f - [s for s in shots if s["name"] == "F3_crane_title"][0]["first"]) / 84.0)
        return (c.x + 240.0, c.y - 300.0, 18.0 + 120.0 * u)

    return {"route": route, "cars": cars, "states": states, "helis": helis, "drone": drone,
            "chase_plan": chase_plan, "impact": impact, "shots": shots, "lead_state": lead_state,
            "grid_center": grid_center, "field_center": field_center, "heli_cam_eye": heli_cam_eye,
            "heli_track_eye": heli_track_eye, "heli_over_crash": heli_over_crash, "crash_car": crash_car,
            "crash_point": crash_point, "crash_xy": crash_xy, "leader": leader, "battle_lead": battle_lead,
            "battle_pair": battle_pair, "chase_eye": chase_eye, "descend": descend, "orbit": orbit,
            "pullup": pullup, "corner_cam": corner_cam, "launch_cam": launch_cam, "tunnel_mouth_cam": tunnel_mouth_cam,
            "tunnel_inside_cam": tunnel_inside_cam, "tunnel_exit_cam": tunnel_exit_cam,
            "bridge_side_cam": bridge_side_cam, "bridge_hero_cam": bridge_hero_cam,
            "pack_cam": pack_cam,
            "finish_cam": finish_cam, "gantry_cam": gantry_cam, "crane_up": crane_up,
            "skyline_tilt": skyline_tilt, "pos_of": pos_of}


def author_camera(spec: SceneSpec, shot: dict, ctx: dict, route) -> str:
    """One camera per shot, keyed every frame, with its own optics and shutter."""
    name = f"cam_{shot['name']}"
    frames = list(range(shot["first"], shot["last"] + 1))
    eye_fn, tgt_fn = shot["eye"], shot["tgt"]
    if shot["kind"] == "macro":                     # body-relative rigs for the close-ups
        # Keyed every frame off the car's own solved state rather than parked at the shot's
        # first frame: the field creeps a few centimetres on the grid as the lateral lag
        # settles, and at 1.5 m with a 200 mm lens that drift puts the feature out of shot.
        parts = ctx["cars"][shot["car"]]
        stt = ctx["states"][shot["car"]] if parts.get("plan") is None else parts["plan"]

        def place(fn, d):
            base = route.position(d["s"], d["lateral"], 0.0)
            psi = route.heading_at(d["s"])
            lx, ly, lz = fn
            return (base[0] + lx * math.cos(psi) - ly * math.sin(psi),
                    base[1] + lx * math.sin(psi) + ly * math.cos(psi), lz)
        eyes = [place(eye_fn, stt.at(f)) for f in frames]
        tgts = [place(tgt_fn, stt.at(f)) for f in frames]
    else:
        eyes = [eye_fn(f, ctx) if callable(eye_fn) else route.position(*eye_fn) for f in frames]
        tgts = [tgt_fn(f, ctx) if callable(tgt_fn) else route.position(*tgt_fn) for f in frames]
    # a little handheld breathing on the ground rigs, nothing on the locked-off ones
    shake = {"roadlevel": 0.055, "chase": 0.075, "drone": 0.035, "orbit": 0.02}.get(shot["kind"], 0.0)
    rng = np.random.default_rng(shot["index"] + 5)
    noise = rng.standard_normal((len(frames), 3)) * shake
    for i in range(1, len(noise)):                 # smooth it: breathing, not an earthquake
        noise[i] = noise[i] * 0.35 + noise[i - 1] * 0.65
    spec.add(ObjectSpec(name=name, kind="camera", location=tuple(eyes[0]),
                        rotation_euler=aim_euler(eyes[0], tgts[0]),
                        camera={"lens": shot["lens"], "sensor_width": 36.0, "fstop": shot["fstop"],
                                "use_dof": True, "focus_distance": float(np.linalg.norm(
                                    np.asarray(eyes[0]) - np.asarray(tgts[0]))),
                                "motion_blur": True, "shutter": 0.5}))
    for ch in range(3):
        animate(spec, name, f"location[{ch}]", frames,
                [float(eyes[i][ch] + noise[i][ch]) for i in range(len(frames))], interpolation="linear")
    eul = [aim_euler(eyes[i], tgts[i]) for i in range(len(frames))]
    for ch in range(3):
        animate(spec, name, f"rotation_euler[{ch}]", frames, [float(e[ch]) for e in eul],
                interpolation="linear")
    # focus pull + a rack on the macro rigs, and a shutter that follows the time remap
    fd = [float(np.linalg.norm(np.asarray(eyes[i]) - np.asarray(tgts[i]))) for i in range(len(frames))]
    animate(spec, name, "focus_distance", frames, fd, interpolation="linear")
    if shot["kind"] == "crane":
        animate(spec, name, "lens", frames, [shot["lens"] + 12.0 * (i / max(1, len(frames) - 1))
                                             for i in range(len(frames))], interpolation="linear")
    return name


# --------------------------------------------------------------------------- entry point
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", type=float, default=1.0)
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--frames", type=int, default=NFRAMES)
    args = ap.parse_args()
    t0 = time.time()
    spec, ctx = build(args.frames, args.quality)
    shots = ctx["shots"]
    problems = spec.validate(strict=False)
    faces = sum(len(o.mesh.faces) for o in spec.objects if getattr(o, "mesh", None))
    anim = sum(len(o.fcurves) for o in spec.objects)
    print(f"built in {time.time()-t0:.1f}s | objects {len(spec.objects)} | materials {len(spec.materials)} "
          f"| faces {faces} | animated channels {anim}")
    print(f"shots {len(shots)} | first {shots[0]['first']} last {shots[-1]['last']} | validate {len(problems)}")
    if problems:
        print("PROBLEMS:", problems[:6])
    os.makedirs(PROJECT, exist_ok=True)
    plan = {"fps": FPS, "frames": args.frames, "duration": args.frames / FPS,
            "slowmo": list(SLOWMO), "slowmo_scale": SLOWMO_SCALE,
            "shots": [{k: (v if not callable(v) else "<fn>") for k, v in s.items()} for s in shots],
            "cars": [{"make": c["model"].make, "name": c["model"].name, "root": c["root"],
                      "impact": None if not c.get("impact") else {
                          "frame": c["impact"]["frame"], "speed_kmh": round(c["impact"]["speed"] * 3.6, 1),
                          "angle_deg": round(math.degrees(c["impact"]["angle"]), 1),
                          "g_peak": round(c["impact"]["g_peak"], 1)}} for c in ctx["cars"]],
            "cues": [D.audio_cues(s, s.events.get("crash"), FPS) for s in ctx["states"]]}
    cues_path = os.path.join(PROJECT, "plan.json")
    with open(cues_path, "w") as fh:
        json.dump(plan, fh, indent=2, default=str)
    doc_path = os.path.join(PROJECT, "scene.json")
    with open(doc_path, "w") as fh:
        fh.write(spec.to_json())
    print("plan ->", cues_path, "| scene ->", doc_path, f"({os.path.getsize(doc_path)/1e6:.1f} MB)")
    for s in shots:
        print(f"  {s['index']+1:2d} {s['name']:20s} f{s['first']:4d}-{s['last']:4d} "
              f"({s['last']-s['first']+1:3d} f) {s['lens']:5.1f} mm  f/{s['fstop']:<4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
