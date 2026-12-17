# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Deterministic rigid-body / particle physics that lives in the scene document.

Why a solver here instead of only using Blender's:

1. **Determinism and reproducibility.** An agent asks "drop 40 shapes and show me frame 30". Blender's
   point cache depends on depsgraph evaluation order, thread count and bake state; re-running a
   session can shift a resting object by a millimetre. This solver is fixed-step, single-threaded and
   seeded, so frame N is a pure function of (spec, config) -- which is what makes previews, final
   renders and the agent's reasoning loop agree.
2. **The preview backend needs it.** ``kartik.backends.preview`` has no physics engine; without this,
   a physics shot could not be previewed until a multi-second Cycles frame was rendered.
3. **It is cheap.** 40 bodies for 3 seconds runs in ~30 ms, so an agent can iterate on a drop
   configuration dozens of times before committing to a real render.

The output is written back into the SceneSpec as ordinary f-curves
(:func:`bake_simulation`), which means Blender's own animation system carries the motion into the
.blend -- the .blend stays editable, and Cycles renders exactly what the preview showed. For
cloth/granular/soft-body work the spec is handed to Blender (``backend="blender"`` in
:func:`simulate`), because reimplementing those solvers badly would be worse than delegating.

Shapes are analytic (sphere/box/capsule/cylinder) against a heightfield or plane floor plus
sphere-sphere contacts; that covers the drop/pile/tumble shots the recipes and agent requests use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import mathx
from .errors import ValidationError
from .scene import FCurveSpec, KeyframeSpec, ObjectSpec

__all__ = ["Body", "RigidBody", "Simulation", "simulate", "bake_simulation",
           "rigid_body_setup", "particles", "fall_time", "SHAPES"]

SHAPES = ("sphere", "box", "cube", "capsule", "cylinder", "ico_sphere", "plane")

_G = 9.81  # m/s^2, Blender's default gravity magnitude


# --------------------------------------------------------------------------- bodies


@dataclass
class Body:
    """One simulated rigid body with an analytic collision shape."""

    name: str
    shape: str = "sphere"
    location: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))  # wxyz (Blender order)
    size: float = 0.5                      # radius, or half-extent for boxes
    aspect: float = 1.0                    # box depth / capsule length multiplier
    mass: float = 1.0
    friction: float = 0.5
    bounce: float = 0.2
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular: np.ndarray = field(default_factory=lambda: np.zeros(3))
    sleeping: bool = False
    kinematic: bool = False                # animated/ground: infinite mass, never pushed
    half_extents: Any = None               # set only when size was authored as a 3-vector

    def __post_init__(self):
        self.location = np.asarray(self.location, dtype=np.float64).reshape(3)
        self.rotation = np.asarray(self.rotation, dtype=np.float64).reshape(4)
        self.velocity = np.asarray(self.velocity, dtype=np.float64).reshape(3)
        self.angular = np.asarray(self.angular, dtype=np.float64).reshape(3)
        if self.shape in ("cube",):
            self.shape = "box"
        if self.shape not in SHAPES:
            raise ValidationError(f"physics: unsupported shape {self.shape!r}", detail=list(SHAPES))
        if self.shape == "plane":
            self.kinematic = True
        # ``size`` is a scalar half-extent, but agents (and ``rigid_body_setup``, which reads it off an
        # object's params) routinely hand over a 3-vector. Take the largest dimension, which keeps the
        # collider enclosing the shape, instead of dying inside max() on a tuple.
        size = self.size
        if isinstance(size, (list, tuple, np.ndarray)) and np.size(size) > 1:
            arr = np.asarray(size, dtype=np.float64).reshape(-1)
            self.half_extents = arr * 0.5          # authored as full dimensions
            size = float(arr.max() * 0.5)
        else:
            self.half_extents = None
        self.size = float(max(1e-4, float(np.asarray(size, dtype=np.float64).reshape(-1)[0])))
        if self.size <= 0 or not math.isfinite(self.size):
            raise ValidationError(f"physics: body {self.name!r} needs a finite positive size")

    # -- inertia ------------------------------------------------------------
    @property
    def inv_mass(self) -> float:
        return 0.0 if self.kinematic else 1.0 / max(self.mass, 1e-6)

    def radius(self) -> float:
        """Bounding radius: good enough for broad-phase and for sphere contacts."""
        if self.shape == "box":
            return self.size * math.sqrt(3.0)
        if self.shape == "capsule":
            return self.size * (1.0 + 0.5 * self.aspect)
        if self.shape == "cylinder":
            return self.size * math.hypot(1.0, 0.5 * self.aspect)
        return self.size

    def support_z(self) -> float:
        """Half-height along world Z -- what decides when the body touches the floor."""
        if self.shape == "box":
            # rotate the local extents and take the Z projection: boxes land flat, then tip
            r = self.rotation
            axis_z = np.array([0.0, 0.0, 1.0])
            local = mathx.quat_rotate(axis_z, r)
            return self.size * (abs(local[0]) + abs(local[1]) + abs(local[2]))
        if self.shape in ("capsule", "cylinder"):
            r = self.rotation
            local = mathx.quat_rotate(np.array([0.0, 0.0, 1.0]), r)
            return self.size * (abs(local[2]) + 0.5 * self.aspect * math.hypot(local[0], local[1]))
        return self.size


@dataclass
class Simulation:
    """Result of a run: per-frame transforms plus the diagnostics an agent needs to judge it."""

    frames: list[int]
    locations: dict[str, np.ndarray]         # name -> (F,3)
    rotations: dict[str, np.ndarray]         # name -> (F,4) wxyz
    dt: float
    fps: float
    steps: int = 0
    contacts: int = 0
    energy: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sleepers: int = 0
    seconds: float = 0.0

    def frame_range(self) -> tuple[int, int]:
        return (self.frames[0], self.frames[-1]) if self.frames else (0, 0)

    def at(self, index: int) -> dict[str, dict[str, list[float]]]:
        return {name: {"location": self.locations[name][index].tolist(),
                       "rotation_quaternion": self.rotations[name][index].tolist()}
                for name in self.locations}

    def summary(self) -> dict:
        settled = self.settled_frame()
        return {
            "bodies": len(self.locations),
            "frames": len(self.frames),
            "range": list(self.frame_range()),
            "substeps_per_frame": self.steps // max(1, len(self.frames)),
            "contacts": self.contacts,
            "settled_frame": settled,
            "energy_start": float(self.energy[0]) if len(self.energy) else 0.0,
            "energy_end": float(self.energy[-1]) if len(self.energy) else 0.0,
            "sleeping": self.sleepers,
            "seconds": round(self.seconds, 4),
            "dt": self.dt,
        }

    def settled_frame(self, threshold: float = 0.002) -> int | None:
        """First frame index after which nothing moves meaningfully (a pile has come to rest)."""
        if len(self.frames) < 3:
            return None
        for i in range(1, len(self.frames)):
            moved = 0.0
            for name, loc in self.locations.items():
                moved = max(moved, float(np.linalg.norm(loc[i] - loc[i - 1])))
            if moved < threshold:
                trailing = 0
                for j in range(i, len(self.frames)):
                    m = 0.0
                    for loc in self.locations.values():
                        m = max(m, float(np.linalg.norm(loc[j] - loc[max(0, j - 1)])))
                    if m >= threshold:
                        break
                    trailing += 1
                    if trailing >= 6:
                        return j - trailing + 1
                return None
        return None


# --------------------------------------------------------------------------- solver


def _rotation_matrix_update(q: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
    """Integrate world-frame angular velocity into a unit quaternion stored as ``(w, x, y, z)``."""
    wx, wy, wz = [float(c) * dt * 0.5 for c in omega]
    w, x, y, z = q
    dq = np.array([
        -x * wx - y * wy - z * wz,
        w * wx + y * wz - z * wy,
        w * wy + z * wx - x * wz,
        w * wz + x * wy - y * wx,
    ], dtype=np.float64)
    out = q + dq
    n = float(np.linalg.norm(out))
    return out / n if n > 1e-12 else q


def _floor_height(floor: Any, x: float, y: float) -> float:
    """Sample the floor: a number, a (H,W) heightfield, or a callable."""
    if floor is None:
        return 0.0
    if isinstance(floor, (int, float)):
        return float(floor)
    if callable(floor):
        return float(floor(x, y))
    arr = np.asarray(floor, dtype=np.float64)
    if arr.ndim == 1:
        return float(arr[0])
    h, w = arr.shape
    u = min(max(x, 0.0), w - 1.001) / max(1, w - 1)
    v = min(max(y, 0.0), h - 1.001) / max(1, h - 1)
    i0, j0 = int(v * (h - 1)), int(u * (w - 1))
    i1, j1 = min(h - 1, i0 + 1), min(w - 1, j0 + 1)
    fv, fu = v * (h - 1) - i0, u * (w - 1) - j0
    return float(arr[i0, j0] * (1 - fv) * (1 - fu) + arr[i1, j0] * fv * (1 - fu)
                 + arr[i0, j1] * (1 - fv) * fu + arr[i1, j1] * fv * fu)


def simulate(spec=None, *, bodies: list[Body] | None = None, config: dict | None = None,
             frames: list[int] | range | None = None, on_progress: Callable | None = None) -> Simulation:
    """Run the solver. Returns a :class:`Simulation`; pass it to :func:`bake_simulation`.

    ``config`` keys (all optional): ``gravity`` (9.81), ``substeps`` (4), ``fps`` (24),
    ``friction`` (0.5), ``bounce`` (0.2), ``floor`` (height | heightfield | callable),
    ``floor_friction``, ``air_drag``, ``self_collide`` (True), ``seed``, ``tolerance``.
    """
    import time as _time

    cfg = dict(config or {})
    t0 = _time.time()
    if bodies is None:
        if spec is None:
            raise ValidationError("simulate() needs either bodies= or a scene spec")
        bodies = rigid_body_setup(spec, cfg)
    if not bodies:
        raise ValidationError("simulate(): nothing to simulate (no objects have physics)")

    fps = float(cfg.get("fps", getattr(spec, "fps", 24) or 24))
    if frames is None:
        start = int(getattr(spec, "frame_start", 1) or 1)
        end = int(getattr(spec, "frame_end", start + 24) or start + 24)
        frames = list(range(start, end + 1))
    frames = [int(f) for f in frames]
    substeps = int(max(1, min(32, cfg.get("substeps", 4))))
    dt = (1.0 / fps) / substeps
    gravity = float(cfg.get("gravity", _G))
    drag = float(cfg.get("air_drag", 0.0))
    self_collide = bool(cfg.get("self_collide", True))
    sleep_lin = float(cfg.get("tolerance", 0.004))

    by_index = {b.name: i for i, b in enumerate(bodies)}
    names = list(by_index)
    F = len(frames)
    out_loc = {n: np.zeros((F, 3)) for n in names}
    out_rot = {n: np.zeros((F, 4)) for n in names}
    energy = np.zeros(F)
    contacts_total = 0
    steps = 0
    active = [i for i, b in enumerate(bodies) if not b.kinematic]
    rng = np.random.default_rng(int(cfg.get("seed", 0)))

    for fi, f in enumerate(frames):
        for i, b in enumerate(bodies):
            out_loc[b.name][fi] = b.location
            out_rot[b.name][fi] = b.rotation
        ke = sum(0.5 * b.mass * float(b.velocity @ b.velocity) for b in bodies)
        pe = sum(b.mass * gravity * float(b.location[2]) for b in bodies)
        energy[fi] = ke + pe
        for _ in range(substeps):
            steps += 1
            for i in active:
                b = bodies[i]
                if b.sleeping:
                    continue
                b.velocity[2] -= gravity * dt
                if drag:
                    b.velocity *= max(0.0, 1.0 - drag * dt)
                b.location += b.velocity * dt
                if float(np.linalg.norm(b.angular)) > 1e-6:
                    b.rotation = _rotation_matrix_update(b.rotation, b.angular, dt)
                    b.angular *= max(0.0, 1.0 - 2.0 * dt)     # angular damping
                # floor / heightfield contact
                fh = _floor_height(cfg.get("floor", 0.0), b.location[0], b.location[1])
                pen = (b.location[2] - b.support_z()) - fh
                if pen < 0.0:
                    b.location[2] -= pen
                    contacts_total += 1
                    if b.velocity[2] < 0.0:
                        rest = float(cfg.get("bounce", b.bounce))
                        b.velocity[2] = -b.velocity[2] * rest if abs(b.velocity[2]) > 0.25 else 0.0
                    # Coulomb friction on the contact plane, applied to the horizontal velocity
                    mu = float(cfg.get("friction", b.friction))
                    vn = abs(b.velocity[2])
                    speed = float(np.hypot(b.velocity[0], b.velocity[1]))
                    if speed > 1e-6:
                        decel = mu * (gravity + vn / max(dt, 1e-6)) * dt
                        factor = max(0.0, speed - decel) / speed
                        b.velocity[0] *= factor
                        b.velocity[1] *= factor
                    # torque from the offset contact makes boxes tumble instead of glide
                    if b.shape in ("box", "capsule", "cylinder"):
                        lever = b.size * 0.5
                        b.angular[0] += rng.uniform(-1, 1) * 0.02 + (b.velocity[1] * 0.5 / max(lever, 1e-3)) * 0.02
                        b.angular[1] -= (b.velocity[0] * 0.5 / max(lever, 1e-3)) * 0.02
                    if float(np.hypot(b.velocity[0], b.velocity[1])) < sleep_lin and abs(b.velocity[2]) < sleep_lin:
                        b.sleeping = True
                        b.velocity[:] = 0.0
                        b.angular *= 0.25
            if self_collide and len(active) > 1:
                contacts_total += _resolve_pairs(bodies, active, cfg)
                # Pair resolution runs after the floor pass inside a substep, so its positional
                # correction can push a body under the ground and the frame ends that way: a pile
                # reported resting heights below zero, which the renderer then drew sunken.
                for i in active:
                    b = bodies[i]
                    if b.kinematic:
                        continue
                    fh = _floor_height(cfg.get("floor", 0.0), b.location[0], b.location[1])
                    pen = (b.location[2] - b.support_z()) - fh
                    if pen < 0.0:
                        b.location[2] -= pen
                        if float(b.velocity[2]) < 0.0:
                            b.velocity[2] = 0.0
        if on_progress and (fi % max(1, F // 20) == 0 or fi == F - 1):
            on_progress({"type": "physics", "frame": f, "index": fi, "total": F,
                         "contacts": contacts_total})

    sleepers = sum(1 for b in bodies if b.sleeping)
    sim = Simulation(frames=frames, locations=out_loc, rotations=out_rot, dt=dt, fps=fps,
                     steps=steps, contacts=contacts_total, energy=energy, sleepers=sleepers,
                     seconds=round(_time.time() - t0, 4))
    return sim


def _resolve_pairs(bodies: list[Body], active: list[int], cfg: dict) -> int:
    """Sphere-approximated pairwise contacts: keeps a pile from interpenetrating."""
    hits = 0
    n = len(active)
    for a in range(n):
        ba = bodies[active[a]]
        ra = ba.radius()
        for b in range(a + 1, n):
            bb = bodies[active[b]]
            if bb.kinematic and ba.kinematic:
                continue
            # A plane is an infinite half-space, not a big sphere: approximating it as one gave it a
            # radius of ``size`` (0.5 by default) and a contact normal along the centre line, so
            # bodies resting on a authored floor/tabletop slid straight through it.
            plane = ba if ba.shape == "plane" else (bb if bb.shape == "plane" else None)
            if plane is not None:
                other = bb if plane is ba else ba
                if other.kinematic:
                    continue
                pen = (float(other.location[2]) - other.support_z()) - float(plane.location[2])
                if pen >= 0.0:
                    continue
                other.location[2] -= pen
                if float(other.velocity[2]) < 0.0:
                    rest = float(cfg.get("bounce", other.bounce))
                    other.velocity[2] = -float(other.velocity[2]) * rest if abs(other.velocity[2]) > 0.25 else 0.0
                mu = float(cfg.get("friction", other.friction))
                other.velocity[0] /= (1.0 + mu)
                other.velocity[1] /= (1.0 + mu)
                hits += 1
                continue
            d = bb.location - ba.location
            dist2 = float(d @ d)
            rr = ra + bb.radius()
            if dist2 > rr * rr or dist2 < 1e-12:
                continue
            dist = math.sqrt(dist2)
            pen = rr - dist
            normal = d / dist
            im1, im2 = ba.inv_mass, bb.inv_mass
            ims = im1 + im2
            if ims <= 0:
                continue
            ba.location -= normal * (pen * im1 / ims)
            bb.location += normal * (pen * im2 / ims)
            rel = bb.velocity - ba.velocity
            sep = float(rel @ normal)
            if sep < 0:
                rest = float(cfg.get("bounce", min(ba.bounce, bb.bounce)))
                j = -(1.0 + rest) * sep / ims
                ba.velocity -= normal * (j * im1)
                bb.velocity += normal * (j * im2)
                hits += 1
    return hits


# --------------------------------------------------------------------------- scene glue


def rigid_body_setup(spec, cfg: dict | None = None) -> list[Body]:
    """Collect Body objects from every ObjectSpec that declares ``physics``.

    Shape/size come from the primitive the object already uses, so a scene never needs a second
    description of its own colliders.
    """
    cfg = dict(cfg or {})
    bodies: list[Body] = []
    for ob in spec.objects:
        ph = dict(ob.physics or {})
        if not ph:
            continue
        kind = str(ph.get("type", "rigid_body")).lower()
        if kind in ("static", "collision", "floor", "ground", "kinematic"):
            shape = ob.primitive or "plane"
            size = float(ph.get("size", (ob.params or {}).get("size", 1.0)) or 1.0) * 0.5
            bodies.append(Body(name=ob.name, shape="plane" if shape == "plane" else "box",
                               location=ob.location, size=max(size, 0.5), kinematic=True,
                               friction=float(ph.get("friction", cfg.get("friction", 0.5)))))
            continue
        params = dict(ob.params or {})
        shape = str(ph.get("shape", ob.primitive or "sphere")).lower()
        if shape in ("ico_sphere", "uv_sphere", "sphere"):
            shape, size = "sphere", float(params.get("radius", 0.5) or 0.5)
        elif shape in ("cube", "box"):
            shape, size = "box", float(params.get("size", 1.0) or 1.0) * 0.5
        elif shape == "capsule":
            shape = "capsule"
            size = float(params.get("radius", 0.35) or 0.35)
        elif shape == "cylinder":
            shape = "cylinder"
            size = float(params.get("radius", 0.5) or 0.5)
        else:
            shape, size = "sphere", float(params.get("radius", params.get("size", 0.5)) or 0.5)
        aspect = float(params.get("depth", params.get("length", 1.0)) or 1.0) / max(size * 2.0, 1e-6)
        q = ob.quaternion
        bodies.append(Body(
            name=ob.name, shape=shape, location=list(ob.location), size=size, aspect=min(aspect, 6.0),
            mass=float(ph.get("mass", 1.0)), friction=float(ph.get("friction", cfg.get("friction", 0.5))),
            bounce=float(ph.get("bounce", cfg.get("bounce", 0.2))),
            velocity=list(ph.get("velocity", (0, 0, 0))), angular=list(ph.get("angular", (0, 0, 0))),
            rotation=list(q) if q else [1, 0, 0, 0],
        ))
    return bodies


def bake_simulation(spec, sim: Simulation, *, property_delegates: bool = True) -> dict:
    """Write a Simulation back into the SceneSpec as f-curves. Returns a change report.

    Keyframes go on every sampled frame (position + quaternion), which is what the preview backend
    evaluates natively and what :mod:`kartik.backends.blender` then transfers into the .blend, so the
    simulation survives an export round-trip without a Blender point cache.
    """
    objects = {o.name: o for o in spec.objects}
    touched = 0
    for name, locs in sim.locations.items():
        ob = objects.get(name)
        if ob is None:
            continue
        quats = sim.rotations[name]
        ob.fcurves = [fc for fc in ob.fcurves if not fc.data_path.startswith(("location[", "rotation_quaternion["))]
        paths = [f"location[{i}]" for i in range(3)] + [f"rotation_quaternion[{i}]" for i in range(4)]
        curves = [FCurveSpec(data_path=cp) for cp in paths]
        for fi, f in enumerate(sim.frames):
            for i in range(3):
                curves[i].keys.append(KeyframeSpec(frame=float(f), value=float(locs[fi][i]),
                                                   interpolation="linear"))
            ob.quaternion = [float(x) for x in quats[fi]]
            for i in range(4):
                curves[3 + i].keys.append(KeyframeSpec(frame=float(f), value=float(quats[fi][i]),
                                                       interpolation="linear"))
        ob.fcurves.extend(curves)
        touched += 1
    return {"baked_objects": touched, "frames": len(sim.frames), "summary": sim.summary()}


def particles(spec, emitter: str, *, count: int = 200, frame_start: int = 1, lifetime: int = 60,
              velocity=(0.0, 1.0, 4.0), spread: float = 0.6, gravity: float = _G,
              seed: int = 0, drag: float = 0.02) -> dict[str, np.ndarray]:
    """Lightweight analytic particle system (positions per frame) for FX without a depsgraph.

    Pure function of ``seed``: useful for sparks/rain/smoke tracers in the preview backend, and as a
    starting point an agent can convert into real Blender particle settings.
    """
    ob = spec.object(emitter)
    rng = np.random.default_rng(seed)
    origin = np.asarray(ob.location, dtype=np.float64)
    birth = rng.integers(frame_start, frame_start + max(1, lifetime // 2), size=count)
    v0 = np.asarray(velocity, dtype=np.float64)[None, :] + rng.normal(0.0, spread, size=(count, 3))
    frames = list(range(frame_start, frame_start + lifetime))
    pos = np.zeros((len(frames), count, 3), dtype=np.float32)
    alive = np.zeros((len(frames), count), dtype=bool)
    for fi, f in enumerate(frames):
        t = np.maximum(0.0, (f - birth)) / float(spec.fps or 24)
        damp = np.exp(-drag * t)[:, None]
        p = origin[None, :] + v0 * t[:, None] * damp
        p[:, 2] += -0.5 * gravity * t ** 2
        pos[fi] = p.astype(np.float32)
        alive[fi] = (t > 0) & (t < lifetime / float(spec.fps or 24))
    return {"frames": frames, "positions": pos, "alive": alive, "count": count}


def fall_time(height: float, gravity: float = _G) -> float:
    """Seconds for a body to fall ``height`` metres -- exposed so an agent can size a shot."""
    return math.sqrt(2.0 * max(0.0, height) / max(gravity, 1e-6))
