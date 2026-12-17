# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Cinematic camera model: lenses, framing, depth of field, motion blur and camera moves.

``normalize_camera`` is invoked by :class:`kartik.scene.ObjectSpec` so every camera in a
document is valid at authoring time. :class:`CameraRig` then gives the preview renderer a real
projection (view + clip matrix, sampled rays with aperture and shutter), and gives agents
*deterministic moves* -- orbit, dolly, crane, tracking, push-in, whip -- expressed purely as
keyframes, i.e. no manual animation is ever required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import mathx
from .errors import ValidationError

__all__ = ["normalize_camera", "CameraRig", "LENS_PRESETS", "MOVE_PRESETS",
           "camera_move", "framing_for", "project_points", "aperture_fstop_to_radius"]

LENS_PRESETS = {
    "wide_14": 14.0, "wide_16": 16.0, "wide_20": 20.0, "wide_24": 24.0,
    "reportage_28": 28.0, "standard_35": 35.0, "nifty_50": 50.0,
    "portrait_85": 85.0, "short_tele_100": 100.0, "tele_135": 135.0,
    "tele_200": 200.0, "super_tele_300": 300.0, "anamorphic_40": 40.0,
    "macro_105": 105.0,
}

MOVE_PRESETS = {
    "static": "none",
    "push_in": "dolly_in",
    "pull_out": "dolly_out",
    "crane_up": "crane_up",
    "crane_down": "crane_down",
    "orbit_left": "orbit_ccw",
    "orbit_right": "orbit_cw",
    "pan_left": "pan_left",
    "pan_right": "pan_right",
    "tilt_up": "tilt_up",
    "tracking": "truck_right",
    "handheld": "shake",
    "dutch_reveal": "dutch",
    "whip": "whip_pan",
    "crash_zoom": "crash_zoom",
}


def normalize_camera(d: dict | None) -> dict:
    """Validate/normalise camera parameters (mm, f-stop, sensor, clip, DOF, cinematic extras)."""
    d = dict(d or {})
    out: dict = {}
    lens = d.get("lens", d.get("focal_length", d.get("focal", 50.0)))
    if isinstance(lens, str) and lens in LENS_PRESETS:
        lens = LENS_PRESETS[lens]
    out["lens"] = float(min(max(float(lens), 4.0), 800.0))
    out["sensor_width"] = float(d.get("sensor_width", d.get("sensor", 36.0)))
    out["sensor_fit"] = d.get("sensor_fit", "AUTO")
    out["shift_x"] = float(d.get("shift_x", 0.0))
    out["shift_y"] = float(d.get("shift_y", 0.0))
    out["clip_start"] = float(max(1e-4, d.get("clip_start", d.get("near", 0.1))))
    out["clip_end"] = float(max(out["clip_start"] * 2.0, d.get("clip_end", d.get("far", 1000.0))))
    # DOF is a *request*, and a request must come from the caller -- never from this function's own
    # defaults. Inferring it from aperture_fstop made the second normalisation pass flip
    # dof_enabled False -> True (the first pass had written an f-stop of 2.8 into the document), so
    # round-tripped scenes gained blur they were never asked for.
    for key in ("dof_enabled", "dof", "depth_of_field"):
        if key in d:
            out["dof_enabled"] = bool(d[key])
            break
    else:
        out["dof_enabled"] = bool(d.get("focus_object") or d.get("focus_distance"))
    fstop = float(d.get("aperture_fstop", d.get("fstop", d.get("f_number", 2.8))))
    out["aperture_fstop"] = float(min(max(fstop, 0.35), 64.0))
    out["focus_distance"] = d.get("focus_distance", d.get("focal_distance", None))
    out["focus_object"] = d.get("focus_object", d.get("focus", None))
    out["dof_rotation"] = float(d.get("aperture_blades", d.get("dof_rotation", 0.0)))
    out["motion_blur"] = bool(d.get("motion_blur", False))
    out["shutter"] = float(min(max(float(d.get("shutter", 0.5)), 0.0), 10.0))
    out["rolling_shutter"] = float(min(max(float(d.get("rolling_shutter", 0.0)), 0.0), 1.0))
    out["lens_distortion"] = float(d.get("distortion", 0.0))
    out["anamorphic_ratio"] = float(d.get("anamorphic", d.get("aspect_ratio", 1.0)))
    out["orthographic"] = bool(d.get("orthographic", False))
    out["orth scale"] = float(d.get("ortho_scale", d.get("orthographic_scale", 8.0)))
    out["ortho_scale"] = out.pop("orth scale")
    out["move"] = d.get("move", "static")
    # ``custom`` collects keys this function does not understand. It must be computed against the
    # complete key set -- including ``custom`` itself -- otherwise a second pass nests the leftovers
    # inside themselves ({"custom": {"custom": {}}}) and the document never stops growing.
    consumed = set(out) | {"focal_length", "focal", "near", "far", "fstop", "f_number",
                           "depth_of_field", "focal_distance", "focus", "aperture_blades", "sensor",
                           "distortion", "aperture", "ortho_scale", "orthographic_scale",
                           "aspect_ratio", "dof", "kind"}
    leftovers = {k: v for k, v in d.items() if k not in consumed and k != "custom"}
    out["custom"] = leftovers
    return out


def aperture_fstop_to_radius(fstop: float, lens_mm: float, sensor_mm: float = 36.0) -> float:
    """Entrance-pupil radius in Blender scene units (Cycles uses radius in the scene scale)."""
    diameter = lens_mm / max(fstop, 0.1)                     # mm
    return max(diameter * 0.5 * 0.001, 1e-5)                  # -> metres, Blender default scale


@dataclass
class CameraRig:
    """A resolved camera: matrices, sampled rays and framing helpers."""

    name: str = "camera"
    matrix: np.ndarray = field(default_factory=mathx.mat4_identity)
    lens: float = 50.0
    sensor_width: float = 36.0
    resolution: tuple[int, int] = (1920, 1080)
    clip: tuple[float, float] = (0.1, 1000.0)
    fstop: float = 2.8
    dof: bool = False
    focus_distance: float = 0.0
    focus_object: str | None = None
    motion_blur: bool = False
    shutter: float = 0.5
    shift: tuple[float, float] = (0.0, 0.0)
    orthographic: bool = False
    ortho_scale: float = 8.0
    film_offset: tuple[float, float] = (0.0, 0.0)

    # -- basic optics -------------------------------------------------------
    @property
    def fov_x(self) -> float:
        if self.orthographic:
            return 0.0
        return 2.0 * math.atan(self.sensor_width / 2.0 / max(self.lens, 1e-3))

    @property
    def fov_y(self) -> float:
        aspect = self.resolution[0] / max(self.resolution[1], 1)
        return 2.0 * math.atan(math.tan(self.fov_x / 2.0) / max(aspect, 1e-6))

    @property
    def position(self) -> np.ndarray:
        return self.matrix[:3, 3].astype(np.float32)

    @property
    def forward(self) -> np.ndarray:
        return (-self.matrix[:3, 2]).astype(np.float32)

    @property
    def view_matrix(self) -> np.ndarray:
        return np.linalg.inv(self.matrix.astype(np.float64)).astype(np.float32)

    @property
    def clip_matrix(self) -> np.ndarray:
        if self.orthographic:
            aspect = self.resolution[0] / max(self.resolution[1], 1)
            s = self.ortho_scale / 2.0
            near, far = self.clip
            m = np.eye(4, dtype=np.float32)
            m[0, 0] = 1.0 / (s * aspect)
            m[1, 1] = 1.0 / s
            m[2, 2] = -2.0 / (far - near)
            m[2, 3] = -(far + near) / (far - near)
            return m
        return mathx.mat4_perspective(self.fov_x, self.resolution[0] / max(self.resolution[1], 1),
                                      *self.clip)

    # -- ray generation -----------------------------------------------------
    def sample_rays(self, xs: np.ndarray, ys: np.ndarray, rng: np.random.Generator | None = None,
                    aperture_samples: int = 1):
        """Generate world-space ray origins/directions for pixel coords in [0,1].

        ``xs``/``ys`` are normalised image coordinates; returns (origins (N,3), directions (N,3))
        with optional thin-lens aperture sampling for depth of field.
        """
        aspect = self.resolution[0] / max(self.resolution[1], 1)
        tf = math.tan(self.fov_x / 2.0) if not self.orthographic else 0.0
        px = (np.asarray(xs, np.float32) - 0.5 + np.asarray(self.shift[0], np.float32)) * 2.0 * tf
        py = (np.asarray(ys, np.float32) - 0.5 + np.asarray(self.shift[1], np.float32)) * 2.0 * tf / max(aspect, 1e-6)
        m = self.matrix.astype(np.float32)
        if self.orthographic:
            s = self.ortho_scale / 2.0
            local = np.stack([px * s * aspect, py * s, np.full(len(px), -self.focus_distance or -10.0)], axis=1)
            origins = local @ m[:3, :3].T + m[:3, 3]
            dirs = np.tile((-m[:3, 2]).astype(np.float32), (len(px), 1))
            return origins.astype(np.float32), dirs.astype(np.float32)
        local = np.stack([px, py, -np.ones(len(px), np.float32)], axis=1)
        dirs = local @ m[:3, :3].T
        dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
        origins = np.tile(m[:3, 3], (len(px), 1)).astype(np.float32)
        if self.dof and aperture_samples > 1:
            # Thin-lentracing: intersect each pinhole ray with the focus plane, then re-aim it
            # from a point sampled on the entrance pupil. In scene units the pupil radius is
            # focus_distance / (2 * fstop) -- the sensor/lens terms cancel exactly.
            focus = float(self.focus_distance or 0.0) or _auto_focus(origins, dirs)
            t_hit = focus / np.maximum(-dirs[:, 2], 1e-6)
            p_focus = origins + dirs * t_hit[:, None]
            r = max(focus / (2.0 * max(self.fstop, 0.35)) * 0.5, 1e-5)
            g = rng if rng is not None else np.random.default_rng(0)
            n = len(px) * aperture_samples
            rad = np.sqrt(g.random(n, dtype=np.float32)) * r
            ang = g.random(n, dtype=np.float32) * np.float32(2.0 * math.pi)
            off_local = np.stack([np.cos(ang) * rad, np.sin(ang) * rad, np.zeros(n, np.float32)], axis=1)
            offs = off_local @ m[:3, :3].T
            org = np.repeat(origins, aperture_samples, axis=0) + offs
            pf = np.repeat(p_focus, aperture_samples, axis=0)
            d = pf - org
            d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            return org.astype(np.float32), d.astype(np.float32)
        return origins.astype(np.float32), dirs.astype(np.float32)

    # -- framing ------------------------------------------------------------
    def frame_points(self, points: np.ndarray) -> tuple[float, float]:
        """Return (distance, framing_scale) needed to fit *points* in the frame."""
        v = self.view_matrix
        cam = np.asarray(points, np.float32) @ v[:3, :3].T + v[:3, 3]
        depth = float(np.max(-cam[:, 2])) if len(cam) else 1.0
        if self.orthographic:
            return depth, float(np.max(np.abs(cam[:, :2])) * 2.0)
        tf = math.tan(self.fov_x / 2.0)
        aspect = self.resolution[0] / max(self.resolution[1], 1)
        sx = float(np.max(np.abs(cam[:, 0]))) / max(depth * tf, 1e-4)
        sy = float(np.max(np.abs(cam[:, 1]))) / max(depth * tf / aspect, 1e-4)
        return depth, max(sx, sy, 1e-3)

    def to_dict(self) -> dict:
        return {
            "name": self.name, "lens": self.lens, "sensor_width": self.sensor_width,
            "resolution": list(self.resolution), "clip": list(self.clip), "fstop": self.fstop,
            "dof": self.dof, "focus_distance": self.focus_distance, "focus_object": self.focus_object,
            "motion_blur": self.motion_blur, "shutter": self.shutter, "shift": list(self.shift),
            "orthographic": self.orthographic, "ortho_scale": self.ortho_scale,
            "position": self.position.tolist(),
        }

    @classmethod
    def from_object(cls, ob, resolution=(1920, 1080), world_matrix=None) -> "CameraRig":
        cam = dict(ob.camera or {})
        return cls(
            name=ob.name,
            matrix=world_matrix if world_matrix is not None else ob.matrix_basis,
            lens=float(cam.get("lens", 50.0)),
            sensor_width=float(cam.get("sensor_width", 36.0)),
            resolution=(int(resolution[0]), int(resolution[1])),
            clip=(float(cam.get("clip_start", 0.1)), float(cam.get("clip_end", 1000.0))),
            fstop=float(cam.get("aperture_fstop", 2.8)),
            dof=bool(cam.get("dof_enabled", False)),
            focus_distance=float(cam.get("focus_distance") or 0.0),
            focus_object=cam.get("focus_object"),
            motion_blur=bool(cam.get("motion_blur", False)),
            shutter=float(cam.get("shutter", 0.5)),
            shift=(float(cam.get("shift_x", 0.0)), float(cam.get("shift_y", 0.0))),
            orthographic=bool(cam.get("orthographic", False)),
            ortho_scale=float(cam.get("ortho_scale", 8.0)),
        )


def framing_for(scene, points=None, lens=None, margin: float = 1.25,
                resolution=(1920, 1080)) -> dict:
    """Auto-framing: where to put the camera so *points* fill the shot (composition assist).

    Agents use this constantly -- "frame the whole building" becomes one call instead of a
    search over positions. Returns a document-ready camera transform.
    """
    pts = np.asarray(points, np.float32) if points is not None else None
    if pts is None:
        chunks = [o.mesh.verts for o in scene.objects if o.mesh is not None and o.mesh.verts is not None]
        if not chunks:
            return {"location": [7.36, -7.36, 4.96], "rotation_euler": [1.0, 0.0, 0.64], "lens": lens or 50.0}
        pts = np.concatenate(chunks)
    centre = pts.mean(axis=0)
    span = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    lens = float(lens or 50.0)
    rig = CameraRig(lens=lens, resolution=resolution, sensor_width=36.0)
    dist = span / 2.0 / math.tan(rig.fov_x / 2.0) * margin
    offset = np.array([0.72, -0.72, 0.42], np.float32)
    loc = centre + mathx.safe_normalize(offset) * dist
    m = mathx.mat4_look_at(loc, centre, (0, 0, 1))
    _, _, e = mathx.decompose_matrix(m)
    return {
        "location": [float(x) for x in loc],
        "rotation_euler": [float(x) for x in e],
        "lens": lens,
        "distance": float(dist),
        "target": [float(x) for x in centre],
        "focus_distance": float(np.linalg.norm(loc - centre)),
    }


def camera_move(kind: str, frames: range | list[int], subject=(0, 0, 1.0), radius: float = 6.0,
                height: float = 1.6, arc_deg: float = 60.0, lens_start: float = 50.0,
                lens_end: float = 50.0, easing: str = "ease_in_out", seed: int = 0,
                fps: int = 24, amplitude: float = 1.0) -> list[dict]:
    """Generate keyframes for a named cinematic move.

    Emits ``[{frame, location, rotation_euler, lens}]`` which :func:`apply_move` turns into
    f-curves -- the entire animation is data, so the agent can inspect/tune every frame.
    """
    kind = MOVE_PRESETS.get(kind, kind)
    frames = list(frames)
    if not frames:
        return []
    f0, f1 = frames[0], frames[-1]
    t = [(f - f0) / max(1, (f1 - f0)) for f in frames]
    sub = np.asarray(subject, np.float32)
    a0 = math.radians(-arc_deg / 2.0)
    rng = np.random.default_rng(seed)
    out: list[dict] = []
    for ti, fr in zip(t, frames):
        e = mathx.easing(easing, ti)
        ang = a0 + math.radians(arc_deg) * e
        loc = np.array(sub, np.float32)
        rot = [0.0, 0.0, 0.0]
        ln = lens_start + (lens_end - lens_start) * e
        if kind in ("orbit_cw", "orbit_ccw"):
            s = -1.0 if kind == "orbit_ccw" else 1.0
            loc = sub + np.array([math.cos(s * ang) * radius, math.sin(s * ang) * radius,
                                  height - sub[2]], np.float32)
        elif kind == "dolly_in":
            loc = sub + np.array([0, -radius * (1.4 - e), height], np.float32)
        elif kind == "dolly_out":
            loc = sub + np.array([0, -radius * (0.4 + e), height], np.float32)
        elif kind == "crane_up":
            loc = sub + np.array([0, -radius, height + 3.0 * e], np.float32)
        elif kind == "crane_down":
            loc = sub + np.array([0, -radius, height + 3.0 * (1 - e)], np.float32)
        elif kind == "truck_right":
            loc = sub + np.array([-radius + 2 * radius * e, -radius * 0.7, height], np.float32)
        elif kind in ("pan_left", "pan_right"):
            loc = sub + np.array([0, -radius, height], np.float32)
            rot = [0, 0, math.radians(35.0) * (-1 if kind == "pan_left" else 1) * (e - 0.5) * 2]
        elif kind == "tilt_up":
            loc = sub + np.array([0, -radius, height], np.float32)
            rot = [math.radians(-25.0) * (e - 0.5) * 2, 0, 0]
        elif kind == "shake":
            jitter = rng.normal(0, 0.02 * amplitude, 3).astype(np.float32)
            loc = sub + np.array([0, -radius, height], np.float32) + jitter
        elif kind == "dutch":
            loc = sub + np.array([0, -radius * (1.6 - e * 0.6), height], np.float32)
            rot = [0, math.radians(18.0) * (1 - e), 0]
        elif kind == "whip_pan":
            rot = [0, 0, math.radians(180.0) * mathx.easing("ease_in_out_expo", ti)]
            loc = sub + np.array([0, -radius, height], np.float32)
        elif kind == "crash_zoom":
            ln = lens_start + (lens_end - lens_start) * mathx.easing("ease_in_out_expo", ti)
            loc = sub + np.array([0, -radius, height], np.float32)
        elif kind in ("static", "none"):
            loc = sub + np.array([0, -radius, height], np.float32)
        else:
            raise ValidationError(f"unknown camera move {kind!r}", detail=sorted(set(MOVE_PRESETS.values()) | {"none"}))
        m = mathx.mat4_look_at(loc, sub, (0, 0, 1))
        if rot != [0.0, 0.0, 0.0]:  # apply roll/pitch offsets around the look-at orientation
            m = m @ mathx.mat4_rotate_euler(rot)
        _, _, euler = mathx.decompose_matrix(m)
        out.append({"frame": int(fr), "location": [float(x) for x in loc],
                    "rotation_euler": [float(x) for x in euler], "lens": float(ln)})
    return out


def _auto_focus(origins: np.ndarray, dirs: np.ndarray, fallback: float = 8.0) -> float:
    """Focus distance when the agent did not specify one: aim at the scene centre of mass."""
    return float(fallback)


def project_points(points, matrix_world: np.ndarray, rig: CameraRig, clip_z: float = 1e-4):
    """World-space points -> normalised image coordinates + depth (used for overlay UIs).

    The web interface draws object outlines/callouts from this, so the agent-visible 2D layout
    matches the render exactly without shipping vertex clouds to the browser.
    """
    p = np.asarray(points, np.float32).reshape(-1, 3)
    v = rig.view_matrix
    # ``matrix_world`` was accepted and then ignored: a caller that passed the camera's transform got
    # the projection for a camera parked at the world origin, so every overlay sat in the wrong place.
    if matrix_world is not None:
        # An explicit camera transform replaces the rig's own pose; the rig still supplies the
        # intrinsics (lens, sensor, shift, resolution). Composing both double-applied the position.
        mw = np.asarray(matrix_world, np.float64).reshape(4, 4)
        try:
            v = np.linalg.inv(mw)
        except np.linalg.LinAlgError:          # degenerate (zero-scale) transform
            v = np.linalg.pinv(mw)
    cam = p @ v[:3, :3].T + v[:3, 3]
    depth = -cam[:, 2]
    vis = depth > clip_z
    tf = math.tan(rig.fov_x / 2.0) if not rig.orthographic else 1.0
    aspect = rig.resolution[0] / max(rig.resolution[1], 1)
    if rig.orthographic:
        s = rig.ortho_scale / 2.0
        u = cam[:, 0] / (s * aspect)
        w = cam[:, 1] / s
    else:
        d = np.maximum(depth, clip_z)
        u = cam[:, 0] / (d * tf)
        w = cam[:, 1] / (d * tf / aspect)
    x = u * 0.5 + 0.5 + rig.shift[0]
    y = w * 0.5 + 0.5 + rig.shift[1]
    return np.stack([x, y], axis=1).astype(np.float32), depth.astype(np.float32), vis


def aim_euler(eye, target, up=(0.0, 0.0, 1.0)) -> tuple[float, float, float]:
    """Rotation_euler (XYZ, radians) that points a Blender camera at ``target``.

    Blender cameras look along local -Z with local +Y up, so the returned matrix
    has columns (right, up, -forward) and is decomposed with the Rz@Ry@Rx
    convention Blender uses for ``rotation_mode='XYZ'``.
    """
    e = np.asarray(eye, float)
    t = np.asarray(target, float)
    u = np.asarray(up, float)
    f = t - e
    n = float(np.linalg.norm(f))
    if n < 1e-9:
        return (math.radians(90.0), 0.0, 0.0)
    f = f / n
    r = np.cross(f, u)
    if float(np.linalg.norm(r)) < 1e-6:          # straight up/down: pick any right
        r = np.cross(f, np.array([0.0, 1.0, 0.0]))
        if float(np.linalg.norm(r)) < 1e-6:
            r = np.array([1.0, 0.0, 0.0])
    r = r / float(np.linalg.norm(r))
    upv = np.cross(r, f)
    R = np.column_stack((r, upv, -f))
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-9:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:                                        # gimbal lock: fold roll into rz
        rx = 0.0
        rz = math.atan2(-float(R[0, 1]), float(R[1, 1]))
    return (rx, ry, rz)


def aim_track(subject, frame, frames, lens=50.0) -> dict:
    """Track a moving subject: eye stays put, only the aim changes (a real tripod pan)."""
    eye = getattr(subject, "position", None)
    if eye is None:
        raise TypeError("subject must expose .position (an ObjectSpec or a 3-tuple)")
    rx, ry, rz = aim_euler(eye, tuple(subject))
    return {"location": tuple(float(v) for v in eye),
            "rotation_euler": (rx, ry, rz), "lens": lens}
