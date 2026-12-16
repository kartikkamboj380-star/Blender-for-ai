# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Linear algebra, colour science and timing kernels shared by every subsystem.

Everything here is numpy-based and *engine independent*: the same math drives the built-in
software preview renderer, the geometry compiler and the Blender scene writer, which is what
lets KARTIK move a scene between backends without re-authoring it.

Conventions
-----------
* Right-handed coordinate system, Z-up -- identical to Blender's, so values transfer 1:1.
* Angles are radians unless a name ends in ``_deg``.
* Colours are linear-sRGB float triples unless a name says ``srgb``.
* Matrices are 4x4 row-major ``numpy.float32`` (Blender's ``Matrix`` is row-major too).
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "EPS",
    "vec3",
    "mat4_identity",
    "mat4_translate",
    "mat4_scale",
    "mat4_rotate_euler",
    "mat4_rotate_axis",
    "mat4_look_at",
    "mat4_perspective",
    "compose_matrix",
    "decompose_matrix",
    "quat_from_euler",
    "euler_from_quat",
    "quat_mul",
    "quat_norm",
    "quat_slerp",
    "transform_points",
    "safe_normalize",
    "sphere_direction",
    "srgb_to_linear",
    "linear_to_srgb",
    "hsv_to_rgb",
    "rgb_to_hsv",
    "aces_tonemap",
    "filmic_tonemap",
    "exposure_ev100_to_1",
    "clamp",
    "lerp",
    "smoothstep",
    "easing",
    "EASINGS",
    "blackbody_to_rgb",
    "CCT_SWATCHES",
]

EPS = 1e-7


# --------------------------------------------------------------------------- vectors

def vec3(value, default: float = 0.0) -> np.ndarray:
    """Coerce *value* into a float32 3-vector (accepts scalars, 2- and 4-length inputs)."""
    if isinstance(value, (int, float)):
        return np.array([value, value, value], dtype=np.float32)
    if value is None:
        return np.array([default, default, default], dtype=np.float32)
    if isinstance(value, np.ndarray):
        flat = value.astype(np.float32).ravel().tolist()
    else:
        flat = [float(v) for v in value]
    if len(flat) == 2:
        flat.append(default)
    if len(flat) == 1:
        flat = flat * 3
    if len(flat) > 3:
        flat = flat[:3]  # 4-vectors (homogeneous/RGBA) keep xyz
    if len(flat) < 3:
        flat += [default] * (3 - len(flat))
    return np.asarray(flat, dtype=np.float32)


def safe_normalize(v: np.ndarray, fallback=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Normalise with a guard against zero-length input."""
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    if n <= EPS:
        return vec3(fallback)
    return (v / n).astype(np.float32)


def sphere_direction(theta: float, phi: float) -> np.ndarray:
    """Unit vector from polar (theta) / azimuthal (phi) angles -- used for light sampling."""
    st, ct = math.sin(theta), math.cos(theta)
    return np.array(
        [st * math.cos(phi), st * math.sin(phi), ct], dtype=np.float32
    )


# --------------------------------------------------------------------------- matrices

def mat4_identity() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def mat4_translate(t) -> np.ndarray:
    m = mat4_identity()
    v = vec3(t)
    m[0, 3], m[1, 3], m[2, 3] = v
    return m


def mat4_scale(s) -> np.ndarray:
    m = mat4_identity()
    v = vec3(s, default=1.0)
    m[0, 0], m[1, 1], m[2, 2] = v
    return m


def mat4_rotate_euler(rpy, order: str = "XYZ") -> np.ndarray:
    """Rotation matrix from Blender-convention Euler angles (radians).

    Verified against ``mathutils.Euler``: Blender's order ``'XYZ'`` means "rotate about X,
    then Y, then Z" in the *moving* frame, i.e. ``R = Rz @ Ry @ Rx``. Multiplying in the
    literal left-to-right order silently breaks every camera/light orientation handed to
    Blender, so the string is reversed here deliberately -- do not "simplify" it.
    """
    rx, ry, rz = vec3(rpy)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    order = (order or "XYZ").upper()
    table = {"X": Rx, "Y": Ry, "Z": Rz}
    m = np.eye(3, dtype=np.float64)
    for axis in reversed(order):
        m = m @ table[axis]
    out = mat4_identity()
    out[:3, :3] = m.astype(np.float32)
    return out


def mat4_rotate_axis(axis, angle: float) -> np.ndarray:
    """Rodrigues rotation about an arbitrary axis."""
    a = safe_normalize(axis)
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = float(a[0]), float(a[1]), float(a[2])
    C = 1.0 - c
    m = np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float32,
    )
    out = mat4_identity()
    out[:3, :3] = m
    return out


def mat4_look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Camera->world matrix that aims -Z at *target* with +Y toward *up* (Blender convention).

    Equivalent to ``Vector(dir).to_track_quat('-Z', 'Y').to_matrix()`` with the eye as
    translation. The camera axes go in the *columns*: row-major assignment here would
    transpose the rotation and invert the view.
    """
    e = vec3(eye)
    t = vec3(target)
    fwd = safe_normalize(t - e, fallback=(0, -1, 0))
    upv = vec3(up, default=1.0)
    right = np.cross(fwd, upv)
    if float(np.linalg.norm(right)) < EPS:  # look straight up/down: pick any perpendicular
        alt = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(fwd[2]) > 0.99 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.cross(fwd, alt)
    right = safe_normalize(right)
    upv = safe_normalize(np.cross(right, fwd))
    m = mat4_identity()
    m[:3, 0] = right
    m[:3, 1] = upv
    m[:3, 2] = -fwd
    m[0, 3], m[1, 3], m[2, 3] = e
    return m


def mat4_perspective(fov_x: float, aspect: float, near: float, far: float) -> np.ndarray:
    """OpenGL-style perspective matrix (used by the preview renderer & camera frustum tests)."""
    f = 1.0 / math.tan(max(fov_x, 1e-4) / 2.0)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f
    m[1, 1] = f / max(aspect, 1e-6)
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def compose_matrix(location=(0, 0, 0), rotation_euler=(0, 0, 0), scale=(1, 1, 1),
                   quaternion=None) -> np.ndarray:
    """T·R·S composition (Blender's ``Matrix.LocRotScale`` equivalent)."""
    m = mat4_identity()
    if quaternion is not None:
        q = np.asarray(quaternion, dtype=np.float64)
        n = float(np.linalg.norm(q))
        if n > EPS:
            q = q / n
            w, x, y, z = (float(v) for v in q)
            m[:3, :3] = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                ],
                dtype=np.float32,
            )
    else:
        m[:3, :3] = mat4_rotate_euler(rotation_euler)[:3, :3]
    s = vec3(scale, default=1.0)
    m[:3, :3] *= s
    m[0, 3], m[1, 3], m[2, 3] = vec3(location)
    return m


def decompose_matrix(m):
    """Return (location, scale, rotation_euler) from a 4x4 matrix."""
    m = np.asarray(m, dtype=np.float64)
    loc = m[:3, 3].astype(np.float32)
    col_norms = np.linalg.norm(m[:3, :3], axis=0)
    scale = col_norms.astype(np.float32)
    r = m[:3, :3] / np.where(col_norms < EPS, 1.0, col_norms)
    # R = Rz @ Ry @ Rx (Blender 'XYZ'), so
    #   row2 = [-sin y,  cos y sin x,  cos y cos x]
    #   row0 = [cos y cos z ... ] -> z from r[1,0]/r[0,0], x from r[2,1]/r[2,2]
    cy = math.hypot(r[2, 1], r[2, 2])          # == |cos y|
    if cy < 1e-9:
        # gimbal lock (y = +-90 deg): only z -+ x is recoverable; fold x into 0
        y = math.asin(max(-1.0, min(1.0, -r[2, 0])))
        x = 0.0
        if r[2, 0] < 0.0:
            z = math.atan2(r[1, 2], r[0, 2])
        else:
            z = math.atan2(-r[1, 2], -r[0, 2])
    else:
        x = math.atan2(r[2, 1], r[2, 2])
        y = math.atan2(-r[2, 0], cy)
        z = math.atan2(r[1, 0], r[0, 0])
    return loc, scale, np.array([x, y, z], dtype=np.float32)


def quat_rotate(v, q):
    """Rotate vector(s) by a Blender-order quaternion ``(w, x, y, z)``.

    Accepts (3,) or (N,3) vectors and a single quaternion; uses the matrix form so the same
    wxyz convention as ``mathutils.Quaternion`` holds everywhere in KAS.
    """
    v = np.asarray(v, dtype=np.float64)
    single = v.ndim == 1
    vv = v.reshape(-1, 3)
    qw, qx, qy, qz = [float(c) for c in np.asarray(q, dtype=np.float64).reshape(4)]
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    x, y, z = vv[:, 0], vv[:, 1], vv[:, 2]
    # t = 2 * (q_vec x v); v' = v + w*t + q_vec x t
    tx = 2.0 * (qy * z - qz * y)
    ty = 2.0 * (qz * x - qx * z)
    tz = 2.0 * (qx * y - qy * x)
    ox = x + qw * tx + (qy * tz - qz * ty)
    oy = y + qw * ty + (qz * tx - qx * tz)
    oz = z + qw * tz + (qx * ty - qy * tx)
    out = np.stack([ox, oy, oz], axis=1)
    return out[0] if single else out


def quat_from_euler(rpy, order: str = "XYZ") -> np.ndarray:
    """Euler (radians) -> Blender quaternion ``(w, x, y, z)``.

    Composed as ``q = qz * qy * qx`` because Blender's 'XYZ' order means R = Rz @ Ry @ Rx
    (verified against ``mathutils.Euler.to_quaternion()``). Multiplying in written order
    silently mirrors every rotated object.
    """

    def axis_quat(axis: int, ang: float) -> np.ndarray:
        c, sn = math.cos(ang / 2.0), math.sin(ang / 2.0)
        v = [0.0, 0.0, 0.0]
        v[axis] = sn
        return np.array([c, *v], dtype=np.float64)

    table = {"X": (0, float(rpy[0])), "Y": (1, float(rpy[1])), "Z": (2, float(rpy[2]))}
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for axis in reversed((order or "XYZ").upper()):
        a, ang = table[axis]
        q = _qmul(q, axis_quat(a, ang))
    return quat_norm(q.astype(np.float32))


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def euler_from_quat(q):
    w, x, y, z = (float(v) for v in np.asarray(q, dtype=np.float64))
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)
    if abs(sinp) >= 0.99999:
        roll = 0.0
        yaw = math.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))
    else:
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=np.float32)


def quat_norm(q):
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    return (q / n if n > EPS else np.array([1, 0, 0, 0], dtype=np.float64)).astype(np.float32)


def quat_mul(a, b):
    aw, ax, ay, az = (float(v) for v in np.asarray(a, dtype=np.float64))
    bw, bx, by, bz = (float(v) for v in np.asarray(b, dtype=np.float64))
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float32,
    )


def quat_slerp(a, b, t: float) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 1.0 - 1e-9:
        return (a * (1 - t) + b * t).astype(np.float32)
    theta = math.acos(max(-1.0, min(1.0, d)))
    s = math.sin(theta)
    w1 = math.sin((1 - t) * theta) / s
    w2 = math.sin(t * theta) / s
    return (a * w1 + b * w2).astype(np.float32)


def transform_points(points, m: np.ndarray) -> np.ndarray:
    """Apply a 4x4 matrix to an (N,3) array; allocation-light single pass."""
    p = np.asarray(points, dtype=np.float32)
    if p.size == 0:
        return p
    m = np.asarray(m, dtype=np.float32)
    return (p @ m[:3, :3].T + m[:3, 3]).astype(np.float32, copy=False)


# --------------------------------------------------------------------------- colour

def clamp(x, lo: float = 0.0, hi: float = 1.0):
    return np.clip(x, lo, hi)


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(t, edge0: float = 0.0, edge1: float = 1.0):
    x = clamp((np.asarray(t, dtype=np.float32) - edge0) / max(edge1 - edge0, 1e-6))
    return x * x * (3 - 2 * x)


_srgb_tbl_cache: np.ndarray | None = None


def srgb_to_linear(c):
    """sRGB -> linear light (IEC 61966-2-1); accepts scalars, triples, arrays or 256 ints."""
    a = np.asarray(c, dtype=np.float32)
    scale = 1.0
    if a.max() > 1.0001:
        scale = 1.0 / 255.0
    v = a * scale
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(c):
    """Linear light -> sRGB display value in [0,1] (caller multiplies for 8-bit)."""
    v = clamp(np.asarray(c, dtype=np.float32))
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1.0 / 2.4) - 0.055).astype(np.float32)


NAMED_COLOURS: dict[str, str] = {
    # Agents write "white" more often than "#ffffff", and a renderer that rejects the word is worse
    # than one that carries a 26-entry table. Values are sRGB hex, converted exactly like the rest.
    "white": "#ffffff", "snow": "#fffafa", "smoke": "#f5f5f5", "gray": "#808080",
    "grey": "#808080", "silver": "#c0c0c0", "black": "#000000", "charcoal": "#36454f",
    "red": "#ff0000", "crimson": "#dc143c", "maroon": "#800000", "orange": "#ff8800",
    "amber": "#ffbf00", "yellow": "#ffff00", "gold": "#ffd700", "lime": "#00ff00",
    "green": "#008000", "emerald": "#50c878", "teal": "#008080", "cyan": "#00ffff",
    "sky": "#87ceeb", "azure": "#007fff", "blue": "#0000ff", "navy": "#000080",
    "indigo": "#4b0082", "violet": "#8f00ff", "purple": "#800080", "magenta": "#ff00ff",
    "pink": "#ffc0cb", "rose": "#ff007f", "brown": "#8b4513", "tan": "#d2b48c",
    "beige": "#f5f5dc", "cream": "#fffdd0", "ivory": "#fffff0",
}


def to_rgb(value, default=(1.0, 1.0, 1.0)):
    """Coerce hex strings, ints, scalars or sequences into an RGB triple (float).

    Agents routinely write ``"#ff8800"``, ``"orange"`` or ``[255, 136, 0]``; accepting all of them
    here keeps the colour parsing rule identical for materials, lights and world backgrounds.
    """
    if value is None:
        return [float(c) for c in default]
    if isinstance(value, str):
        s = value.strip().lstrip("#")
        if not s.startswith(("#", "x")) and not all(c in "0123456789abcdefABCDEF" for c in s):
            named = NAMED_COLOURS.get(s.lower())
            if named is None:
                from .errors import ValidationError

                raise ValidationError(
                    f"unknown colour name {value!r}",
                    detail={"named": sorted(NAMED_COLOURS),
                            "formats": ["#rgb", "#rrggbb", "#rrggbbaa", "0-1 triple", "0-255 triple"]},
                )
            value, s = named, named.lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) not in (6, 8):
            raise ValueError(f"invalid hex colour {value!r}")
        return [int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    if isinstance(value, (int, float)):
        v = float(value)
        return [v, v, v]
    seq = [float(v) for v in np.asarray(value, dtype=np.float64).ravel()]
    if len(seq) == 1:
        seq = seq * 3
    if len(seq) == 4:
        seq = seq[:3]
    if len(seq) != 3:
        raise ValueError(f"colour needs 3 components, got {len(seq)}: {value!r}")
    return seq


def to_linear_rgb(value, default=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Parse any colour form and return *linear-light* RGB (hex input is treated as sRGB)."""
    raw = to_rgb(value, default)
    if any(v > 1.0 for v in raw):
        raw = [v / 255.0 for v in raw]
    return np.asarray(srgb_to_linear(raw), dtype=np.float32)


def hsv_to_rgb(h: float, s: float, v: float) -> np.ndarray:
    """HSV (h in [0,1]) -> linear RGB triple."""
    if s <= 0:
        return np.array([v, v, v], dtype=np.float32)
    i = int(math.floor(h * 6.0))
    f = h * 6.0 - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i %= 6
    rgb = ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))[i]
    return np.array(rgb, dtype=np.float32)


def rgb_to_hsv(rgb):
    r, g, b = (float(x) for x in vec3(rgb))
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    v = mx
    s = 0.0 if mx <= 0 else d / mx
    if d <= 0:
        h = 0.0
    elif mx == r:
        h = ((g - b) / d) % 6.0
    elif mx == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    return (h / 6.0) % 1.0, s, v


# Blender ships an AgX-family view transform; we mirror the curve shape so the built-in
# preview renderer and Cycles output agree closely at a glance.
_ACES_MAT_IN = np.array(
    [[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]],
    dtype=np.float32,
)
# Row sums must be 1.0 or neutrals drift (the blue row in particular is
# [-0.00322, -0.72768, 1.73090]; a 0.73 typo there zeroes the blue channel of grey).
_ACES_MAT_OUT = np.array(
    [[1.60475, -0.53108, -0.07284], [-0.10208, 1.10813, -0.00649], [-0.00322, -0.72768, 1.73090]],
    dtype=np.float32,
)


def _aces_rct(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e))


def aces_tonemap(linear, exposure: float = 0.0):
    """Narkowicz' ACES filmic approximation on linear RGB (vectorised).

    The RRT/ODT fit is applied exactly once, *between* the input and output matrices -- applying
    it again after the output matrix (a tempting "simplification") collapses the blue channel of
    neutral greys to zero, because those matrices are row-sum-preserving and the second fit
    clips the tiny negative result.
    """
    v = np.asarray(linear, dtype=np.float32) * math.pow(2.0, exposure)
    v = np.clip(v, 0.0, None) @ _ACES_MAT_IN.T
    v = _aces_rct(v)
    v = v @ _ACES_MAT_OUT.T
    return linear_to_srgb(np.clip(v, 0.0, 1.0))


FILMIC_WHITE = 8.0          # scene-linear value mapped to display white


def filmic_tonemap(linear, exposure: float = 0.0):
    """Highlight-shoulder curve approximating Blender's Filmic view transform.

    This is Reinhard-with-extended-highlights (Reinhard et al. 2002), normalised so scene-linear
    ``FILMIC_WHITE`` reaches display white. It is *not* Blender's Filmic: that is a log2-domain chain
    of 4096-point curves and cannot be reproduced from the wheel without the colour-manager itself.
    The plain Reinhard toe this replaced was bit-identical to ``post.tonemap(mode="reinhard")``, so
    asking for Filmic and asking for Reinhard produced the same pixels -- and the shoulder is exactly
    the part of Filmic people are reaching for, because it keeps 2x, 4x and 8x highlights separate
    instead of collapsing them onto one grey.

    The Cycles backend uses Blender's real transform; this only grades the built-in preview.
    """
    v = np.asarray(linear, dtype=np.float32) * np.float32(math.pow(2.0, exposure))
    c = np.float32(FILMIC_WHITE * FILMIC_WHITE)
    f = v * (1.0 + v / c) / (1.0 + v)
    peak = np.float32(FILMIC_WHITE * (1.0 + FILMIC_WHITE / c) / (1.0 + FILMIC_WHITE))
    return linear_to_srgb(np.clip(f / peak, 0.0, 1.0))


def exposure_ev100_to_1(ev100: float) -> float:
    """Scene exposure -> 18% grey normalization factor (photometric light units)."""
    return 1.0 / (2 ** (ev100 - 1) * 1.2)


_CCT_SWATCHES = {
    "candle": 1850,
    "tungsten": 2856,
    "halogen": 3200,
    "warm_white": 3500,
    "neutral": 5000,
    "daylight": 5600,
    "cloudy": 6500,
    "shade": 7500,
    "overcast": 9000,
    "arc": 12000,
}
CCT_SWATCHES = dict(_CCT_SWATCHES)


def blackbody_to_rgb(temperature_k: float) -> np.ndarray:
    """Tanner Hellund approximation of Planckian locus -> sRGB triple (linear-ish)."""
    t = max(1000.0, min(40000.0, float(temperature_k))) / 100.0
    if t <= 66:
        r, g = 255.0, 99.4708025861 * math.log(t) - 161.1195681661
    else:
        r = 329.698727446 * math.pow(t - 60, -0.1332047592)
        g = 288.1221695283 * math.log(t - 60) - 444.4567371565
    if t >= 66:
        b = 255.0
    elif t <= 19:
        b = 0.0
    else:
        b = 138.5177312231 * math.log(t - 10) - 302.5349553982
    return np.array([clamp(r, 0, 255) / 255, clamp(g, 0, 255) / 255, clamp(b, 0, 255) / 255],
                    dtype=np.float32)


# --------------------------------------------------------------------------- timing / easing

def _ease_linear(t: float) -> float:
    return t


def _ease_in_out_quad(t: float) -> float:
    return 2 * t * t if t < 0.5 else -1 + (4 - 2 * t) * t


def _ease_in_out_cubic(t: float) -> float:
    return 4 * t * t * t if t < 0.5 else 1 - pow(-2 * t + 2, 3) / 2


def _ease_in_out_expo(t: float) -> float:
    if t <= 0:
        return 0.0
    if t >= 1:
        return 1.0
    return pow(2, 10 * t - 10) / 2 if t < 0.5 else (2 - pow(2, -10 * t + 10)) / 2


def _ease_back(t: float) -> float:
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * pow(t - 1, 3) + c1 * pow(t - 1, 2)


def _ease_elastic(t: float) -> float:
    if t in (0.0, 1.0):
        return t
    c4 = (2 * math.pi) / 3
    return pow(2, -10 * t) * math.sin((t * 10 - 0.75) * c4) + 1


def _ease_bounce(t: float) -> float:
    n1, d1 = 7.5625, 2.75
    if t < 1 / d1:
        return n1 * t * t
    if t < 2 / d1:
        t -= 1.5 / d1
        return n1 * t * t + 0.75
    if t < 2.5 / d1:
        t -= 2.25 / d1
        return n1 * t * t + 0.9375
    t -= 2.625 / d1
    return n1 * t * t + 0.984375


EASINGS = {
    "linear": _ease_linear,
    "ease": _ease_in_out_quad,
    "ease_in_out": _ease_in_out_quad,
    "ease_in_out_cubic": _ease_in_out_cubic,
    "ease_in_out_expo": _ease_in_out_expo,
    "back": _ease_back,
    "elastic": _ease_elastic,
    "bounce": _ease_bounce,
    "smoothstep": lambda t: t * t * (3 - 2 * t),
    "sine": lambda t: 0.5 - 0.5 * math.cos(math.pi * t),
    "hold": lambda t: 0.0,
}


def easing(name: str, t: float) -> float:
    """Evaluate a named easing curve at normalised time ``t`` in [0,1]."""
    fn = EASINGS.get(name, _ease_linear)
    return fn(max(0.0, min(1.0, float(t))))


def frame_range(start: int, end: int, step: int = 1) -> Iterable[int]:
    return range(int(start), int(end) + 1, max(1, int(step)))


def timecode(frame: int, fps: float = 24.0) -> str:
    """SMPTE-style HH:MM:SS:FF label for shot lists and logs."""
    fps = fps or 24.0
    total = int(round(frame / fps))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    ff = int(round(frame - total * fps + (frame % 1)))
    return f"{h:02d}:{m:02d}:{s:02d}:{abs(int(frame) % max(1, int(round(fps)))):02d}"


def as_list(seq: Sequence | np.ndarray) -> list:
    """JSON-safe conversion for numpy containers."""
    if isinstance(seq, np.ndarray):
        return seq.tolist()
    return list(seq)


def transform_normals(normals, m) -> np.ndarray:
    """Normals transform by the inverse-transpose of the linear part (handles non-uniform scale).

    Falls back to the plain rotation when the matrix is singular (flattened meshes).
    """
    n = np.asarray(normals, dtype=np.float32)
    if n.size == 0:
        return n
    m = np.asarray(m, dtype=np.float64)
    lin = m[:3, :3]
    try:
        nm = np.linalg.inv(lin).T if abs(float(np.linalg.det(lin))) > 1e-9 else lin
    except np.linalg.LinAlgError:
        nm = lin
    out = n @ np.asarray(nm, dtype=np.float32).T
    return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)).astype(np.float32)
