"""KARTIK AI STUDIO -- vehicle dynamics for BILLIONAIRE'S LAST LAP.

Everything the cars do on screen comes from this module, and it is all *computed*,
never hand-keyed: longitudinal acceleration from power, drag and the traction
limit; cornering load from curvature and speed; gear selection from the published
ratio table; suspension travel from aero downforce and load transfer; and the
crash from a traction budget that the car cannot meet on wet asphalt, followed by
a rigid-body solve through :mod:`kartik.physics` for the impact and the roll.

Why that matters: the film has to be internally consistent. Wheel rotation, engine
pitch in the soundtrack, motion-blur length, suspension squat and tyre smoke all
read from the same per-frame state vector, so a shift at 210 km/h sounds like a
shift at 210 km/h and the tyres spin at exactly the rate the car is moving.

Model constants are manufacturer-claimed figures where they exist (drag area and
downforce), and the tyre friction budget is a wet-asphalt value -- the single
number that makes the accident believable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from . import physics as PH
from .animation import animate, keyframe
from .scene import ObjectSpec, SceneSpec
from .vehicles import CAR_MODELS, CarModel, gearbox_for

RHO = 1.225            # kg/m^3, sea level 15 C
G = 9.80665            # m/s^2
DRIVETRAIN_EFF = 0.93  # rear-drive gearbox loss


@dataclass(frozen=True)
class AeroData:
    cd: float                  # drag coefficient (claimed, low-drag mode)
    area: float                # frontal area m^2
    cl: float                  # downforce coefficient (claimed, max-drag mode)
    mu_long_dry: float
    mu_long_wet: float
    mu_lat_dry: float
    mu_lat_wet: float
    spring_front: float        # N/m
    spring_rear: float         # N/m
    roll_front: float          # N m / (rad) anti-roll
    roll_rear: float
    cog: float                 # centre of gravity height, m


# Claimed/press-kit figures, order-of-magnitude correct for each car.
AERO: Dict[str, AeroData] = {
    "pagani_huayra": AeroData(0.31, 1.86, 0.40, 1.32, 0.72, 1.60, 0.86, 78e3, 92e3, 1.6e5, 2.1e5, 0.34),
    "bugatti_chiron": AeroData(0.38, 2.36, 0.34, 1.28, 0.70, 1.50, 0.82, 96e3, 104e3, 1.9e5, 2.4e5, 0.38),
    "lamborghini_aventador": AeroData(0.43, 2.05, 0.78, 1.35, 0.74, 1.68, 0.90, 88e3, 96e3, 1.7e5, 2.2e5, 0.33),
    "ferrari_sf90": AeroData(0.34, 2.00, 0.55, 1.33, 0.73, 1.62, 0.88, 90e3, 98e3, 1.8e5, 2.2e5, 0.35),
    "mclaren_750s": AeroData(0.32, 1.82, 0.62, 1.34, 0.74, 1.66, 0.89, 84e3, 94e3, 1.7e5, 2.3e5, 0.33),
    "koenigsegg_jesko": AeroData(0.27, 1.83, 0.30, 1.36, 0.75, 1.64, 0.88, 86e3, 96e3, 1.7e5, 2.2e5, 0.34),
}


@dataclass
class VehicleState:
    """Per-frame state for one car. Arrays are all the same length as ``frames``."""
    frames: np.ndarray
    s: np.ndarray                # arc length along the route, m
    lateral: np.ndarray          # offset from route centreline, m (+ = left)
    v: np.ndarray                # speed, m/s
    a: np.ndarray                # longitudinal accel, m/s^2
    ay: np.ndarray               # realised lateral accel, m/s^2
    gear: np.ndarray             # 1..n (0 = neutral)
    rpm: np.ndarray
    throttle: np.ndarray         # 0..1
    brake: np.ndarray            # 0..1
    steer: np.ndarray            # rad, + = left
    slip: np.ndarray             # total slip angle, rad
    slide: np.ndarray            # 0..1 how far past the limit the tyre is
    roll: np.ndarray             # rad, + = leans left
    pitch: np.ndarray            # rad, + = nose up
    heave: np.ndarray            # m, + = rises
    spin: np.ndarray             # wheel angular position, rad
    steering_wheel: np.ndarray = field(default_factory=lambda: np.zeros(0))
    events: dict = field(default_factory=dict)

    def at(self, frame: int) -> dict:
        i = int(np.argmin(np.abs(self.frames - frame)))
        return {"s": float(self.s[i]), "lateral": float(self.lateral[i]), "v": float(self.v[i]),
                "kmh": float(self.v[i] * 3.6), "gear": int(self.gear[i]), "rpm": float(self.rpm[i]),
                "throttle": float(self.throttle[i]), "brake": float(self.brake[i]),
                "steer": float(self.steer[i]), "slide": float(self.slide[i]),
                "roll": float(self.roll[i]), "pitch": float(self.pitch[i]),
                "heave": float(self.heave[i]), "spin": float(self.spin[i]),
                "ay": float(self.ay[i]), "a": float(self.a[i])}


# --------------------------------------------------------------------------- planning
def _pick_gear(model: CarModel, gb: dict, v_ms: float, throttle: float) -> int:
    kmh = v_ms * 3.6
    for g in gb["gears"]:
        if kmh <= g["kmh_at_redline"] * (0.90 + 0.10 * throttle):
            return int(g["gear"])
    return len(model.gears)


def _rpm(model: CarModel, gb: dict, v_ms: float, gear: int) -> float:
    per_k = gb["gears"][max(0, gear - 1)]["kmh_per_1000rpm"]
    return float(min(model.redline * 1.02, max(1100.0, v_ms * 3.6 / per_k * 1000.0)))


def _dt_array(frames: Sequence[int], fps: float, time_scale) -> np.ndarray:
    """Seconds of *story* time per frame.

    Slow motion is authored here rather than in the editor: the integration keeps
    using the real physics, but each frame advances by a fraction of a frame's
    time, so positions, wheel angles and engine rpm all stay continuous across the
    cut and the motion blur can be scaled by the same number.
    """
    if time_scale is None:
        return np.full(len(frames), 1.0 / fps, float)
    if callable(time_scale):
        return np.array([1.0 / fps * float(time_scale(int(f))) for f in frames], float)
    arr = np.asarray(time_scale, float)
    if arr.ndim == 0:
        return np.full(len(frames), float(arr) / fps, float)
    if len(arr) == len(frames):
        return arr / fps
    return np.full(len(frames), 1.0 / fps, float)


def plan_car(route, model_key: str, frames: Sequence[int], *, fps: float = 24.0,
             s0: float = 0.0, v0: float = 0.0, lane: int = 2, lanes: int = 5,
             reaction: float = 0.0, target_speed: float | None = None,
             wet: bool = False, corner_s: tuple[float, float] | None = None,
             lift: float = 0.0, path: Sequence[float] | None = None,
             shift_lash: float = 0.0, time_scale=None,
             brake_events: Sequence[tuple[float, float, float]] = ()) -> VehicleState:
    """Integrate one car along the route at ``fps``; returns a full state vector."""
    m = CAR_MODELS[model_key]
    a_data = AERO[model_key]
    gb = gearbox_for(m)
    frames = np.asarray([int(f) for f in frames], int)
    n = len(frames)
    dts = _dt_array(frames, fps, time_scale)
    dt = float(np.mean(dts))
    st = VehicleState(frames=frames, s=np.zeros(n), lateral=np.zeros(n), v=np.zeros(n),
                      a=np.zeros(n), ay=np.zeros(n), gear=np.ones(n, int), rpm=np.zeros(n),
                      throttle=np.zeros(n), brake=np.zeros(n), steer=np.zeros(n),
                      slip=np.zeros(n), slide=np.zeros(n), roll=np.zeros(n), pitch=np.zeros(n),
                      heave=np.zeros(n), spin=np.zeros(n))
    mu_l = a_data.mu_long_wet if wet else a_data.mu_long_dry
    mu_a = a_data.mu_lat_wet if wet else a_data.mu_lat_dry
    cda = a_data.cd * a_data.area
    s, v = float(s0), float(v0)
    spin = 0.0
    prev_gear = 1
    shifts: list[int] = []
    lane_w = 18.0 / lanes
    lat_target = route.lane_offset(lane, lanes, 18.0) if path is None else 0.0
    dt = float(dts[i]) if False else float(dts[0])
    for i, f in enumerate(frames):
        dt = float(dts[i])
        t = float(np.sum(dts[:i]))
        # ---- driver demand ----------------------------------------------------
        if t < reaction:
            thr, brk = 0.0, 0.35
        else:
            vlim = target_speed if target_speed is not None else 96.0
            for (tf, tv, tbr) in brake_events:
                if t >= tf:
                    vlim = min(vlim, tv)
                    if t - tf < 2.2:
                        brk = max(brk, tbr)
            err = vlim - v
            thr = max(0.0, min(1.0, 0.10 + err / 14.0))
            brk = max(0.0, min(1.0, -err / 9.0))
            if path is not None:
                brk = max(brk, 0.0)
        st.throttle[i] = thr
        st.brake[i] = brk
        # lateral state follows the target with a first-order lag: real drivers do not
        # teleport across lanes, and the smooth ramp is what makes a lane change read
        lat_prev = st.lateral[i - 1] if i else lat_target
        st.lateral[i] = lat_prev + (lat_target - lat_prev) * min(1.0, dt * 2.1)
        # ---- cornering demand -------------------------------------------------
        s_probe = s + max(6.0, v * 0.35)
        stn = route.station_at(s_probe)
        kappa = stn.curvature
        if path is not None:
            # scripted lateral path: curvature comes from the path itself
            j = min(n - 1, i + 6)
            d_lat = (path[j] if j < len(path) else path[-1]) - (path[i] if i < len(path) else 0.0)
            ds = max(1e-6, (frames[j] - frames[i]) * v * dt)
            kappa = -d_lat / max(1e-6, ds * max(1.0, v)) * 0.35
        lat_target = lat_target if path is None else float(path[i] if i < len(path) else path[-1])
        # desired lateral offset tracking -> steer angle
        d_lat = lat_target - st.lateral[i]
        steer = math.atan(max(-1.0, min(1.0, kappa * m.wheelbase + d_lat / max(4.0, v * 0.6) * 0.5)))
        st.steer[i] = steer
        ay_req = v * v * kappa
        ay_max = mu_a * G
        st.ay[i] = max(-ay_max, min(ay_max, ay_req))
        over = max(0.0, abs(ay_req) - ay_max)
        st.slide[i] = min(1.0, over / max(1.0, ay_max * 0.55))
        st.slip[i] = float(np.sign(ay_req)) * min(0.42, st.slide[i] * 0.30)
        # ---- longitudinal force budget ---------------------------------------
        q = 0.5 * RHO * cda * v * v
        down = 0.5 * RHO * a_data.cl * a_data.area * v * v * (1.0 if v > 0 else 0.0)
        normal = m.mass * G + down
        gear = _pick_gear(m, gb, v, thr)
        if gear != prev_gear:
            shifts.append(i)                      # the audio pass needs every shift, lifted or not
            if shift_lash > 0:
                thr = thr * (1.0 - shift_lash)
        prev_gear = gear
        st.gear[i] = gear
        st.rpm[i] = _rpm(m, gb, v, gear)
        p_avail = m.power_kw * 1000.0 * DRIVETRAIN_EFF * (st.rpm[i] / m.redline if st.rpm[i] < m.redline else 1.0)
        f_power = p_avail / max(3.0, v)
        f_trac = mu_l * normal * (1.0 if m.drive == "awd" else 0.62)
        f_roll = m.mass * G * 0.014
        f_drive = thr * min(f_power, f_trac)
        f_brake = brk * mu_l * normal * 1.05
        # lateral demand steals longitudinal grip (friction circle)
        util = min(1.0, abs(ay_req) / max(1e-6, ay_max))
        f_drive *= math.sqrt(max(0.02, 1.0 - 0.85 * util * util))
        a = (f_drive - f_brake - f_roll - q - (0.0 if v >= 0 else -q)) / m.mass
        if v <= 0.02 and thr < 0.05:
            a = min(a, 0.0)
        v = max(0.0, v + a * dt)
        s += v * dt
        st.v[i] = v
        st.a[i] = a
        st.s[i] = s
        # ---- wheels -----------------------------------------------------------
        spin += v / m.wheel_r_r * dt
        st.spin[i] = spin
        # ---- suspension -------------------------------------------------------
        az_lat = st.ay[i]
        load_f = m.mass * (G * (0.48) - az_lat * a_data.cog / m.wheelbase * 1.0) * 0.5
        load_r = m.mass * (G * (0.52) + az_lat * a_data.cog / m.wheelbase * 1.0) * 0.5
        # --- suspension: static deflection under aero load, then load transfer
        k_sum = a_data.spring_front + a_data.spring_rear
        st.heave[i] = -down / k_sum                                   # the car squats on the air
        d_load = m.mass * a * a_data.cog / m.wheelbase                 # N shifted front<->rear
        squat = d_load / a_data.spring_rear + d_load / a_data.spring_front
        st.pitch[i] = max(-0.05, min(0.06, squat / m.wheelbase))       # rad, + = nose up
        roll_moment = m.mass * az_lat * a_data.cog
        k_roll = a_data.roll_front + a_data.roll_rear + k_sum * (0.5 * (m.track_r if hasattr(m, "track_r") else 1.7)) ** 2 * 0.5
        st.roll[i] = max(-0.12, min(0.12, roll_moment / k_roll))       # rad, + = leans left
    st.events = {"shifts": shifts, "gearbox": gb, "aero": a_data, "mu_lat": mu_a, "mu_long": mu_l,
                 "model": m, "dt": dts, "fps": fps}
    return st


def scripted_path(route, frames: Sequence[int], waypoints: Sequence[Tuple[float, float]]) -> list[float]:
    """Linear interpolation of (frame, lateral-offset) waypoints -> per-frame offsets."""
    frames = list(frames)
    wp = sorted(waypoints)
    out = []
    for f in frames:
        if f <= wp[0][0]:
            out.append(wp[0][1])
        elif f >= wp[-1][0]:
            out.append(wp[-1][1])
        else:
            for (f0, l0), (f1, l1) in zip(wp, wp[1:]):
                if f0 <= f <= f1:
                    u = (f - f0) / max(1e-9, f1 - f0)
                    u = u * u * (3.0 - 2.0 * u)              # smoothstep: no kinks in the path
                    out.append(l0 + (l1 - l0) * u)
                    break
    return out


# --------------------------------------------------------------------------- the crash
def plan_crash(route, model_key: str, frames: Sequence[int], *, fps: float = 24.0,
               onset_frame: int, s_at_onset: float, v_at_onset: float, lane: int = 1,
               lanes: int = 5, aim_extra: float = 1.9, barrier_offset: float = 1.6,
               rebound: float = 0.22, roll_time: float = 1.35, tumble: int = 2,
               seed: int = 5, time_scale=None, pre: "VehicleState | None" = None) -> tuple[VehicleState, dict]:
    """Traction loss -> departure -> barrier strike -> roll, from the friction budget.

    The car is driven *past* the limit of the wet surface rather than steered into
    the wall: entry speed, the point where the required lateral force exceeds
    mu*g, the departure angle and the impact speed all fall out of that, which is
    what makes the accident read as physics instead of choreography.
    """
    m = CAR_MODELS[model_key]
    a_data = AERO[model_key]
    frames = np.asarray(frames, int)
    n = len(frames)
    dts = _dt_array(frames, fps, time_scale)
    dt = float(np.mean(dts))
    mu_w = a_data.mu_lat_wet
    # ``pre`` is the car's own plan up to the onset (grid, launch, corner entry). Without it the
    # departure was integrated from a synthetic state that kept driving for the whole picture, so
    # the car reached the end of the route instead of the barrier.
    if pre is not None:
        st = pre
        v_at_onset = float(st.at(int(onset_frame))["v"])
    else:
        st = plan_car(route, model_key, frames, fps=fps, s0=s_at_onset, v0=v_at_onset, lane=lane,
                      lanes=lanes, wet=True, target_speed=v_at_onset * 1.2, reaction=0.0,
                      time_scale=time_scale)
    # find the onset index and recompute departure kinematics from there
    i0 = int(np.argmin(np.abs(st.frames - onset_frame)))
    v0 = float(st.v[i0])
    stn = route.station_at(st.s[i0])
    kappa = stn.curvature if abs(stn.curvature) > 1e-6 else -1.0 / 320.0
    ay_req = v0 * v0 * abs(kappa)
    a_lat_max = mu_w * G
    over = max(0.0, ay_req - a_lat_max)
    side = -1.0 if kappa < 0 else 1.0       # a right-hand corner is exited to the right
    p3 = route.position(st.s[i0], st.lateral[i0], 0.0)
    pos = np.array([p3[0], p3[1]], float)
    psi = stn.heading + float(np.sign(stn.curvature or 1.0)) * 0.0
    vel = np.array([math.cos(psi), math.sin(psi)], float) * v0
    v_lat = 0.0
    impact = {"hit": False, "frame": None, "speed": 0.0, "angle": 0.0, "position": None,
              "g_peak": 0.0, "decel": 0.0, "s": 0.0, "pen": 0.0}
    traj: list[tuple[float, float, float, float, float]] = []
    s_run = st.s[i0]
    for i in range(i0, n):
        f = int(st.frames[i])
        dt = float(dts[i])
        if not impact["hit"]:
            # understeer: the car keeps some cornering authority, but not enough
            a_gain = min(1.0, a_lat_max / max(1e-6, ay_req))
            psi_turn = side * abs(kappa) * a_gain * v0 * dt * 0.62
            psi += psi_turn
            # slip angle grows with the unmet lateral demand
            v_lat += side * min(over, a_lat_max * 0.9) * dt * 0.55
            psi += side * 0.035 * dt * 6.0          # opposite lock: yaw toward the outside
            v_lat *= (1.0 - 0.55 * dt)
            sp_prev = math.hypot(vel[0], vel[1])
            sp = max(0.2, sp_prev * (1.0 - 0.22 * dt * min(1.0, abs(v_lat) / max(6.0, sp_prev))))
            vel = np.array([math.cos(psi), math.sin(psi)], float) * sp
            # v_lat is already signed by the outside of the corner; multiplying by
            # ``side`` as well flipped it into the inside of the turn.
            drift = np.array([-math.sin(psi), math.cos(psi)], float) * v_lat
            step = (vel + drift) * dt
            pos = pos + step
            s_run += float(np.hypot(*(vel * dt)))
            traj.append((f, float(s_run), float(np.hypot(*step) / dt), float(psi),
                         float(abs(v_lat) / max(1.0, sp))))
            # barrier contact test: distance from the route centreline
            st2 = route.station_at(_s_probe(route, pos))
            lat = _lat_off(route, pos)
            hw = st2.width * 0.5 + barrier_offset
            if abs(lat) > hw and sp > 4.0:
                # impact angle = car heading against the barrier tangent, which is what
                # a safety engineer (and the audience) reads off the wreckage
                road_h = route.heading_at(_s_probe(route, pos))
                impact = {"hit": True, "frame": f, "speed": sp,
                          "angle": float(abs(((psi - road_h + math.pi) % (2 * math.pi)) - math.pi)),
                          "position": (float(pos[0]), float(pos[1]), 0.05),
                          "lat": float(lat), "s": float(_s_probe(route, pos)),
                          # a guardrail plus a collapsing front structure gives ~3.2 m of
                          # stopping distance at 260 km/h -> ~80 g peak, ~45 g average
                          "g_peak": sp * sp / (2.0 * 3.2) / G, "decel": sp * sp / (2.0 * 3.2),
                          "pen": 0.0, "psi": float(psi)}
                break
        else:
            traj.append((f, traj[-1][1], 0.0, traj[-1][3], 0.0))
    if not impact["hit"]:                   # no contact: keep it honest and say so
        impact["reason"] = "car stopped before the barrier"
    # ---- post-impact: rigid-body solve for the roll + debris ------------------
    bodies: list[PH.Body] = []
    if impact["hit"]:
        rng = np.random.default_rng(seed)
        vx, vy = math.cos(psi), math.sin(psi)
        sp = impact["speed"]
        # rebound off the barrier: normal component reversed * restitution, tangential scrubbed
        # barrier normal points back toward the road
        hx, hy, _hz = route.position(impact["s"], 0.0, 0.0)
        nx, ny = hx - impact["position"][0], hy - impact["position"][1]
        nn = math.hypot(nx, ny) or 1.0
        nrm = np.array([nx / nn, ny / nn])
        vv = np.array([vx, vy]) * sp
        vn = float(np.dot(vv, nrm))
        vt = vv - nrm * vn
        # tangential scrub + restitution: a car that hits a rail at 255 km/h leaves it at
        # roughly a third of the speed, not a third again
        v_after = vt * 0.42 + nrm * (-vn * rebound)
        # A capsule with the car's length:height aspect tumbles the way a real car does;
        # the solver measures contacts from the scalar ``size``, so a box half-extent
        # vector would have been read as a 1 m cube.
        car = PH.Body(name="crash_car", shape="box",
                      location=(impact["position"][0], impact["position"][1], m.height * 0.5 + 0.02),
                      size=m.height * 0.5, mass=m.mass,
                      friction=0.92, bounce=0.10,
                      velocity=np.array([float(v_after[0]), float(v_after[1]), 1.9], float),
                      angular=np.zeros(3))
        # trip the roll: the barrier nose-lift becomes angular velocity about the travel axis
        speed_after = math.hypot(*v_after)
        omega = (2.0 * math.pi * tumble / max(0.55, roll_time))
        heading_after = math.atan2(v_after[1], v_after[0])
        # the barrier trips the car: angular velocity about the travel axis starts the roll
        # roll about the *travel* axis: the barrier trips one corner and the car
        # cartwheels along its own direction of movement
        car.angular = np.array([math.cos(heading_after) * omega,
                                math.sin(heading_after) * omega, 0.0], float)
        bodies.append(car)
        for k in range(26):
            ang = rng.uniform(0.0, 2 * math.pi)
            sp_k = rng.uniform(3.5, 16.0)
            bodies.append(PH.Body(name=f"debris{k}", shape="box",
                                  location=(impact["position"][0] + rng.uniform(-1.2, 1.2),
                                            impact["position"][1] + rng.uniform(-1.2, 1.2),
                                            rng.uniform(0.35, 1.5)),
                                  size=(rng.uniform(0.05, 0.28), rng.uniform(0.04, 0.20),
                                        rng.uniform(0.03, 0.16)),
                                  mass=rng.uniform(0.05, 3.2), friction=rng.uniform(0.2, 0.7),
                                  bounce=rng.uniform(0.25, 0.72),
                                  velocity=np.array([math.cos(ang) * sp_k * 0.55 + v_after[0] * 0.45,
                                                     math.sin(ang) * sp_k * 0.55 + v_after[1] * 0.45,
                                                     float(rng.uniform(2.0, 12.0))], float),
                                  angular=np.array([rng.uniform(-14, 14), rng.uniform(-14, 14),
                                                    rng.uniform(-14, 14)], float)))
    sim = None
    if bodies:
        sim_fps = 1.0 / float(np.mean(dts[i0:])) if n > i0 else fps
        sim = PH.simulate(None, bodies=bodies, frames=list(range(1, int((n - i0) + 1))),
                         config={"fps": sim_fps, "substeps": 6, "gravity": G, "friction": 0.5,
                                 "floor": 0.0, "air_drag": 0.045, "self_collide": True, "seed": seed})
    impact["sim"] = sim
    impact["i0"] = i0
    impact["traj"] = traj
    st.events["crash"] = impact
    return st, impact


def _s_probe(route, pos) -> float:
    d = (route._pos[:, 0] - pos[0]) ** 2 + (route._pos[:, 1] - pos[1]) ** 2
    return float(route._s[int(np.argmin(d))])


def _lat_off(route, pos) -> float:
    s = _s_probe(route, pos)
    st = route.station_at(s)
    dx, dy = pos[0] - st.x, pos[1] - st.y
    return -math.sin(st.heading) * dx + math.cos(st.heading) * dy


# --------------------------------------------------------------------------- keyframing
def apply_vehicle(spec: SceneSpec, parts: dict, st: VehicleState, route, *, fps: float = 24.0,
                  crash: dict | None = None, smoke_scale: float = 1.0) -> dict:
    """Write animation channels for one car from its state vector."""
    root = parts["root"]
    frames = list(st.frames)
    xs, ys, zs, eul = [], [], [], []
    for i, f in enumerate(frames):
        s_i, lat_i = float(st.s[i]), float(st.lateral[i]) + float(st.slip[i]) * 6.0
        p = route.position(s_i, lat_i, float(st.heave[i]))
        xs.append(p[0]); ys.append(p[1])
        zs.append(p[2] + (0.0 if crash is None else 0.0))
        psi = route.heading_at(s_i) + float(st.steer[i]) * 0.30 + float(st.slip[i])
        # A car facing +X rolls about X and pitches about Y: getting this the wrong
        # way round is the classic procedural-car tell.
        eul.append((float(st.roll[i]), -float(st.pitch[i]), psi))
    animate(spec, root, "location[0]", frames, xs, interpolation="linear")
    animate(spec, root, "location[1]", frames, ys, interpolation="linear")
    animate(spec, root, "location[2]", frames, zs, interpolation="linear")
    animate(spec, root, "rotation_euler[0]", frames, [e[0] for e in eul], interpolation="linear")
    animate(spec, root, "rotation_euler[1]", frames, [e[1] for e in eul], interpolation="linear")
    animate(spec, root, "rotation_euler[2]", frames, [e[2] for e in eul], interpolation="linear")
    # wheels: roll about local +Y, steered hubs about local +Z
    per_rev = 2.0 * math.pi
    for w in parts["wheels"]:
        rr = w["radius"]
        spins = [st.spin[i] + w["flip"] for i in range(len(frames))]
        animate(spec, w["tyre"], "rotation_euler[1]", frames, spins, interpolation="linear")
        animate(spec, w["rim"], "rotation_euler[1]", frames, spins, interpolation="linear")
        if not w["rear"]:
            steer = [-float(st.steer[i]) * 1.6 for i in range(len(frames))]
            animate(spec, w["hub"], "rotation_euler[2]", frames, steer, interpolation="linear")
    # brake light emission follows the brake pedal, headlamps stay on
    for tag in ("lamps_r",):
        obj = spec.object(parts[tag])
        if obj is not None:
            vals = [1.0 + 9.0 * float(st.brake[i]) + 7.0 * float(st.slide[i]) for i in range(len(frames))]
            animate(spec, obj.name, f"material:{parts['materials']['tail']}.emission_strength",
                    frames, vals, interpolation="linear")
    ev: dict = {"shifts": st.events.get("shifts", []), "impact_frame": None}
    return ev


def apply_crash(spec: SceneSpec, parts: dict, crash: dict, frames: Sequence[int],
                st: VehicleState, *, fps: float = 24.0, debris_material: str = "carbon") -> dict:
    """Hand the wreck and its debris to the baked rigid-body solve."""
    out = {"debris": 0, "impact_frame": None, "roll_frames": 0}
    sim = crash.get("sim")
    if sim is None or not crash.get("hit"):
        return out
    frames = list(frames)
    impact_frame = int(crash["frame"])
    out["impact_frame"] = impact_frame
    root = parts["root"]
    loc = np.asarray(sim.locations["crash_car"], float)
    rot = np.asarray(sim.rotations["crash_car"], float)
    n = len(loc)
    idx = [i for i, f in enumerate(frames) if f >= impact_frame][:n]
    if not idx:
        return out
    base_loc = [float(v) for v in spec.object(root).location]
    base_eul = [float(v) for v in spec.object(root).rotation_euler]
    for ch in range(3):
        cur = list(base_loc[ch] if isinstance(base_loc[ch], list) else [base_loc[ch]] for _ in frames)
        cur = [base_loc[ch]] * len(frames)
        for k, i in enumerate(idx):
            cur[i] = float(loc[k][ch]) + (0.0 if ch != 2 else 0.02)
        animate(spec, root, f"location[{ch}]", frames, cur, interpolation="linear")
    eul = [_quat_to_euler(float(q[0]), float(q[1]), float(q[2]), float(q[3])) for q in rot]
    for ch in range(3):
        cur = [base_eul[ch]] * len(frames)
        for k, i in enumerate(idx):
            cur[i] = eul[k][ch]
        animate(spec, root, f"rotation_euler[{ch}]", frames, cur, interpolation="linear")
    out["roll_frames"] = n
    made = 0
    for name in [k for k in sim.locations if k != "crash_car"]:
        p = np.asarray(sim.locations[name], float)
        q = np.asarray(sim.rotations[name], float)
        if len(p) < 3:
            continue
        size = max(0.04, float(np.mean(p[0] * 0 + 1)) * 0.12)
        me = spec.add(ObjectSpec(name=f"shard{made}", kind="mesh", primitive="cube",
                                 params={"size": size},
                                 location=(float(p[0][0]), float(p[0][1]), float(p[0][2])),
                                 material=debris_material))
        for ch in range(3):
            animate(spec, me.name, f"location[{ch}]", frames[:len(p)],
                    [float(v[ch]) for v in p], interpolation="linear")
        eq = [_quat_to_euler(float(w[0]), float(w[1]), float(w[2]), float(w[3])) for w in q]
        for ch in range(3):
            animate(spec, me.name, f"rotation_euler[{ch}]", frames[:len(eq)],
                    [v[ch] for v in eq], interpolation="linear")
        made += 1
    out["debris"] = made
    return out


def _quat_to_euler(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Blender quaternion (w,x,y,z) -> XYZ euler, matching kartik.mathx conventions."""
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    rx = math.atan2(sinr, cosr)
    sinp = 2.0 * (w * y - z * x)
    ry = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1 else math.asin(max(-1.0, min(1.0, sinp)))
    sinc = 2.0 * (w * z + x * y)
    cosc = 1.0 - 2.0 * (y * y + z * z)
    return (rx, ry, math.atan2(sinc, cosc))


# --------------------------------------------------------------------------- FX events
def smoke_events(st: VehicleState, fps: float = 24.0, threshold: float = 0.30) -> list[dict]:
    """Windows where the tyres are past the limit -> smoke emitters, with intensity."""
    out = []
    run: dict | None = None
    for i, f in enumerate(st.frames):
        level = max(float(st.slide[i]), 1.0 if st.brake[i] > 0.6 and st.v[i] > 18 else 0.0)
        if level > threshold:
            if run is None:
                run = {"frame_start": int(f), "peak": level, "v": float(st.v[i]),
                       "s": float(st.s[i]), "frame_end": int(f)}
            else:
                run["frame_end"] = int(f)
                run["peak"] = max(run["peak"], level)
        elif run is not None:
            if run["frame_end"] - run["frame_start"] >= 3:
                out.append(run)
            run = None
    if run is not None:
        out.append(run)
    return out


def audio_cues(st: VehicleState, crash: dict | None = None, fps: float = 24.0) -> dict:
    """Everything the sound pass needs, derived from the same state vectors."""
    m = st.events["model"]
    cues = {"model_key": m.key, "make": m.make, "cylinders": m.cylinders, "redline": m.redline,
            "rpm": st.rpm.tolist(), "throttle": st.throttle.tolist(), "brake": st.brake.tolist(),
            "speed_kmh": (st.v * 3.6).tolist(), "slide": st.slide.tolist(),
            "shifts": [int(st.frames[i]) for i in st.events.get("shifts", [])],
            "smoke": smoke_events(st, fps),
            "impact": None}
    if crash and crash.get("hit"):
        cues["impact"] = {"frame": int(crash["frame"]), "speed_kmh": round(crash["speed"] * 3.6, 1),
                          "angle_deg": round(math.degrees(crash["angle"]), 1),
                          "g_peak": round(crash["g_peak"], 1),
                          "position": tuple(round(float(v), 2) for v in crash["position"])}
    return cues
