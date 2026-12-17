# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Image post-processing: denoise, bloom, grading, LUTs, grain, vignette, sharpen, upscale.

Two implementations of every kernel: a compiled C version (:mod:`kartik.native_bridge`, built
by ``./build.sh``) and a numpy version used as fallback and as the reference for the test
suite. ``kartik.native_bridge`` transparently picks whichever is available, so this module works
on a machine with no compiler at all.

Note on denoising: final Cycles frames are denoised *inside* Blender with OpenImageDenoise
(albedo/normal guides included). These kernels are for the built-in preview renderer, for
restoring passes loaded from disk, and for the extra polish stages OIDN does not do.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field

import numpy as np

from . import mathx
from .errors import ValidationError

__all__ = ["tonemap", "denoise", "bloom", "grade", "apply_lut", "grain", "vignette",
           "sharpen", "upscale", "chromatic_aberration", "composite_passes", "process",
           "STAGES", "linear_to_display", "display_to_linear"]


def _c(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, np.float32)
    if a.ndim == 2:
        a = a[..., None]
    return np.ascontiguousarray(a, dtype=np.float32)


def _as_image(img) -> np.ndarray:
    """Accept HxW, HxWx1, HxWx3, HxWx4 -> HxWx3 float32 (keeps alpha in .attrs)."""
    a = np.asarray(img, np.float32)
    if a.ndim == 2:
        return a[..., None].repeat(3, axis=2)
    if a.shape[2] == 1:
        return np.repeat(a, 3, axis=2)
    if a.shape[2] >= 3:
        return a[:, :, :3].copy()
    raise ValidationError(f"image must have 1/3/4 channels, got {a.shape}")


# --------------------------------------------------------------------------- colour pipeline

def linear_to_display(img, view: str = "AgX", exposure: float = 0.0, gamma: float = 1.0,
                      contrast: float = 1.0, lift=None, gain=None) -> np.ndarray:
    """Camera-space linear -> display-referred (what Blender's view transform does)."""
    v = _as_image(img) * math.pow(2.0, float(exposure))
    if view in ("AgX", "PBR Neutral", "Khronos PBR Neutral"):
        v = _agx(v)
    elif view == "Filmic":
        v = mathx.filmic_tonemap(np.clip(v, 0, None), 0.0)
    else:  # Standard
        v = mathx.linear_to_srgb(np.clip(v, 0, 1))
    if gamma != 1.0:
        v = np.clip(np.power(np.clip(v, 0, 1), 1.0 / max(gamma, 0.01)), 0, 1)
    if contrast != 1.0:
        v = np.clip((v - 0.5) * contrast + 0.5, 0, 1)
    if lift is not None:
        v = np.clip(v + np.asarray(lift, np.float32) * (1.0 - v), 0, 1)
    if gain is not None:
        v = np.clip(v * np.asarray(gain, np.float32), 0, 1)
    return v.astype(np.float32)


# Approximation of Blender 4.x AgX. Uses Fitschen's sRGB->AP1 / AP1->Rec.709 matrices, a
# log2 exposure ramp around the 0.4 mid-grey, and highlight desaturation -- the three
# properties that make AgX visibly different from ACES. The exact transform runs inside
# Cycles for final frames; this one only has to be neutral-preserving and monotone so the
# preview is a trustworthy proxy (asserted in tests/test_post.py).
_AGX_IN = np.array([[0.6131, 0.3395, 0.0474],
                    [0.0702, 0.9164, 0.0134],
                    [0.0206, 0.1096, 0.8698]], dtype=np.float32)
_AGX_OUT = np.array([[1.70501, -0.62179, -0.08322],
                     [-0.13029, 1.14080, -0.01051],
                     [-0.02400, -0.12897, 1.15297]], dtype=np.float32)
_AGX_EV = (-12.47, 4.03)
_AGX_MID = 0.40


def _agx(v: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(v, np.float32), 0.0, None)
    safe = np.maximum(v, 1e-10)
    ap1 = safe @ _AGX_IN.T
    lo, hi = _AGX_EV
    # toe/shoulder ramp centred so that 0.18 linear lands near display mid-grey
    x = np.log2(ap1) - math.log2(_AGX_MID)
    x = x / (hi - lo) * 0.5 + 0.5 + (0.5 - (math.log2(_AGX_MID) - lo) / (hi - lo))
    x = np.clip(x, 0.0, 1.0)
    x = x * x * (3.0 - 2.0 * x)
    rec = x @ _AGX_OUT.T
    rec = np.clip(rec, 0.0, 1.0)
    lum = rec @ np.array([0.2126, 0.7152, 0.0722], np.float32)[..., None] if rec.shape[-1] == 3 else rec
    # AgX desaturates as it approaches the shoulder
    amt = np.clip((np.squeeze(lum, axis=-1) - 0.55) / 0.45, 0.0, 1.0) * 0.45
    rec = rec * (1.0 - amt[..., None]) + lum * amt[..., None]
    out = np.where(v.max(axis=-1, keepdims=True) > 0, rec, 0.0)
    return mathx.linear_to_srgb(np.clip(out, 0.0, 1.0))


TONEMAP_MODES = ("aces", "agx", "filmic", "reinhard", "hable", "standard", "neutral", "none")


def tonemap(img, mode: str = "aces", exposure: float = 0.0) -> np.ndarray:
    """Tone map HDR linear -> LDR display. mode: aces|agx|filmic|reinhard|hable|standard|neutral|none."""
    v = _as_image(img)
    mode = str(mode).lower()
    if mode in ("agx", "standard", "neutral", "false_color"):
        # the same curves the Blender view transform exposes, so a preview and a Cycles render graded
        # through post.process agree on the look instead of disagreeing by name
        return linear_to_display(v, view={"false_color": "False Color"}.get(mode, mode.title().replace("Agx", "AgX")),
                                 exposure=exposure)
    if mode == "none":
        return np.clip(v, 0, 1)
    if mode == "aces":
        return mathx.aces_tonemap(v, exposure)
    if mode == "filmic":
        return mathx.filmic_tonemap(v, exposure)
    if mode == "reinhard":
        x = np.clip(v * math.pow(2.0, exposure), 0, None)
        return mathx.linear_to_srgb(x / (1.0 + x))
    if mode == "hable":
        x = np.clip(v * math.pow(2.0, exposure), 0, None)
        h = lambda i: (i * (2.51 * i + 0.03)) / (i * (2.43 * i + 0.59) + 0.14)  # noqa: E731
        return mathx.linear_to_srgb(np.clip(h(x) / h(np.array(11.2, np.float32)), 0, 1))
    raise ValidationError(f"unknown tonemap mode {mode!r}", detail=list(TONEMAP_MODES))


def display_to_linear(img) -> np.ndarray:
    return mathx.srgb_to_linear(_as_image(img))


# --------------------------------------------------------------------------- kernels

def _box_blur(img: np.ndarray, radius: int) -> np.ndarray:
    """Separable box blur with reflect edges -- the base of bloom and the C fallback.

    Implemented with an explicit sliding window over a padded copy so the kernel width is
    exactly ``2r+1`` on both axes (an inclusive-cumsum shortcut here silently dropped one
    sample per window, which biased bloom darker).
    """
    r = max(1, int(radius))
    out = np.asarray(img, np.float32)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="reflect")
        acc = np.zeros_like(out)
        for k in range(-r, r + 1):
            idx = np.arange(out.shape[axis], dtype=np.int64) + r + k
            acc += np.take(p, idx, axis=axis)
        out = acc / np.float32(2 * r + 1)
    return out.astype(np.float32)


def bilateral(img, radius: int = 4, sigma_space: float = 3.0, sigma_color: float = 0.08) -> np.ndarray:
    """Edge-preserving bilateral denoise for LDR images (numpy reference implementation)."""
    a = _c(img)
    r = max(1, int(radius))
    H, W, C = a.shape
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    spatial = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma_space ** 2)).astype(np.float32)
    out = np.zeros_like(a)
    norm = np.zeros((H, W), np.float32)
    pad = np.pad(a, ((r, r), (r, r), (0, 0)), mode="reflect")
    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            nb = pad[r + j:r + j + H, r + i:r + i + W]
            d2 = np.sum((nb - a) ** 2, axis=2)
            w = spatial[j + r, i + r] * np.exp(-d2 / (2 * sigma_color ** 2))
            out += nb * w[..., None]
            norm += w
    return (out / np.maximum(norm[..., None], 1e-6)).astype(np.float32)


def denoise(img, strength: float = 0.6, radius: int = 3, guide=None, passes: dict | None = None) -> np.ndarray:
    """Denoise a render.

    With ``passes`` (albedo/normal/depth) it becomes a guided joint bilateral filter -- the
    same idea as OIDN, which keeps edges that pure luminance smoothing would destroy. Without
    guides it does a fast cross-bilateral on luma.
    """
    from .native_bridge import get

    a = _c(img)
    strength = max(0.0, min(1.0, float(strength)))
    if strength <= 0:
        return a
    if passes and "albedo" in passes:
        al = _c(passes["albedo"])
        out = _joint_bilateral(a, al, radius=max(2, radius), sigma_color=0.08 / max(strength, 0.05))
    else:
        out = get("denoise")(a, radius=max(1, radius), sigma_color=0.05 + 0.12 * strength)
    return (a * (1 - strength) + out * strength).astype(np.float32)


def _joint_bilateral(base: np.ndarray, guide: np.ndarray, radius: int = 3,
                     sigma_color: float = 0.1) -> np.ndarray:
    r = max(1, int(radius))
    H, W, _ = base.shape
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    sp = np.exp(-(xx ** 2 + yy ** 2) / (2 * max(radius / 2.0, 1.0) ** 2)).astype(np.float32)
    gpad = np.pad(guide, ((r, r), (r, r), (0, 0)), mode="reflect")
    bpad = np.pad(base, ((r, r), (r, r), (0, 0)), mode="reflect")
    out = np.zeros_like(base)
    norm = np.zeros((H, W), np.float32)
    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            gs = gpad[r + j:r + j + H, r + i:r + i + W]
            bs = bpad[r + j:r + j + H, r + i:r + i + W]
            d2 = np.sum((gs - guide) ** 2, axis=2)
            w = sp[j + r, i + r] * np.exp(-d2 / (2 * sigma_color ** 2))
            out += bs * w[..., None]
            norm += w
    return (out / np.maximum(norm[..., None], 1e-6)).astype(np.float32)


def bloom(img, threshold: float = 0.75, radius: int = 12, intensity: float = 0.35,
         knee: float = 0.4) -> np.ndarray:
    """HDR-thresholded bloom. Works in linear space: call before tonemapping for realism."""
    a = _c(img)
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mask = np.clip((lum - threshold) / max(knee, 1e-4), 0, 1)[..., None]
    bright = a * mask
    for rr in (max(1, radius // 2), max(1, radius), max(1, radius * 2)):
        bright = _box_blur(bright, rr)
    return (a + bright * float(intensity)).astype(np.float32)


def grade(img, saturation: float = 1.0, temperature: float = 0.0, tint: float = 0.0,
          shadows=None, highlights=None, contrast: float = 1.0, pivot: float = 0.5,
          bleach: float = 0.0) -> np.ndarray:
    """Colour grading in display space: white balance, S-curve, split toning, bypass."""
    a = _as_image(img)
    if temperature or tint:
        shift = np.array([1.0 + temperature * 0.12, 1.0, 1.0 - temperature * 0.12], np.float32)
        shift += np.array([tint * 0.06, -abs(tint) * 0.03, -tint * 0.06], np.float32)
        a = np.clip(a * shift, 0, 1)
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)[..., None]
    if saturation != 1.0:
        a = np.clip(lum + (a - lum) * float(saturation), 0, 1)
    if contrast != 1.0:
        a = np.clip(pivot + (a - pivot) * float(contrast), 0, 1)
    if shadows is not None:
        s = (1.0 - a) ** 2
        a = np.clip(a + s * np.asarray(shadows, np.float32), 0, 1)
    if highlights is not None:
        a = np.clip(a + (a ** 2) * np.asarray(highlights, np.float32), 0, 1)
    if bleach:
        a = np.clip(a * (1 - bleach) + (lum * 0.35 + a * 0.65) * bleach, 0, 1)
    return a.astype(np.float32)


def apply_lut(img, lut: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Trilinear 3D LUT (size N => N**3 entries) or a 1D curve of 256 values."""
    a = np.clip(_as_image(img), 0, 1)
    lut = np.asarray(lut, np.float32)
    if lut.ndim == 1 or (lut.ndim == 2 and lut.shape[0] == 256 and lut.shape[1] <= 4):
        lut = lut.reshape(-1, 3) if lut.ndim > 1 and lut.shape[1] == 3 else np.stack([lut] * 3, 1)
        idx = (a * (len(lut) - 1)).astype(np.int32)
        out = lut[idx]
    else:
        n = int(round(lut.size ** (1 / 3)))
        lut = lut.reshape(n, n, n, 3)
        coords = (a * (n - 1)).astype(np.float32)
        i0 = np.clip(coords.astype(np.int32), 0, n - 2)
        f = coords - i0
        out = np.zeros_like(a)
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    w = (f[:, 0] if di else 1 - f[:, 0])[:, None] * \
                        (f[:, 1] if dj else 1 - f[:, 1])[:, None] * \
                        (f[:, 2] if dk else 1 - f[:, 2])[:, None]
                    out += w * lut[i0[:, 0] + di, i0[:, 1] + dj, i0[:, 2] + dk]
        out = out.reshape(a.shape)
    return (a * (1 - strength) + out * strength).astype(np.float32)


def grain(img, amount: float = 0.04, size: float = 1.0, seed: int = 0, luminance_modulated: bool = True) -> np.ndarray:
    """Film grain. Deterministic per seed so frames are reproducible (and testable)."""
    a = _c(img)
    if amount <= 0:
        return a
    rng = np.random.default_rng(seed)
    H, W = a.shape[0], a.shape[1]
    s = max(1.0, float(size))
    if s > 1:
        # oversample one extra row/column so the resample below has something to interpolate
        g = rng.standard_normal((int(H / s) + 1, int(W / s) + 1)).astype(np.float32)
        gy = np.linspace(0, g.shape[0] - 1, H).astype(np.int32)
        gx = np.linspace(0, g.shape[1] - 1, W).astype(np.int32)
        g = g[np.ix_(gy, gx)]
    else:
        # at size 1 the field is used directly: the padding above would make it (H+1, W+1) and the
        # add below could not broadcast -- grain(amount=..) failed at its own default size
        g = rng.standard_normal((H, W)).astype(np.float32)
    lum = (a @ np.array([0.2126, 0.7152, 0.0722], np.float32)) if luminance_modulated else None
    scale = amount * ((1.0 - np.clip(lum, 0, 1)) * 0.8 + 0.2)[..., None] if lum is not None else amount
    return np.clip(a + g[..., None] * scale, 0, 1).astype(np.float32)


def vignette(img, strength: float = 0.25, radius: float = 0.75, softness: float = 0.6,
             shape: float = 1.0) -> np.ndarray:
    a = _c(img)
    H, W = a.shape[:2]
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (x / (W - 1) - 0.5) * shape
    ny = (y / (H - 1) - 0.5) / max(shape, 1e-3)
    d = np.sqrt(nx ** 2 + ny ** 2) * 2.0
    # fall off *outwards* from `radius`: squaring the signed distance made the mask symmetric about
    # radius, so the centre was darkened exactly as much as the corners and a vignette just greyed
    # the whole frame. Clip first, then shape the ramp.
    mask = np.clip((d - radius) / max(softness, 1e-3), 0.0, 1.0) ** 2
    return (a * (1.0 - strength * mask[..., None])).astype(np.float32)


def sharpen(img, amount: float = 0.5, radius: float = 1.2) -> np.ndarray:
    """Unsharp mask with edge protection (avoids halos on denoised skin/sky)."""
    a = _c(img)
    if amount <= 0:
        return a
    blur = _box_blur(_box_blur(a, max(1, int(radius))), max(1, int(radius)))
    detail = a - blur
    dmax = np.abs(detail).max(axis=2, keepdims=True)
    detail = detail * np.clip(1.0 - dmax / 0.35, 0, 1)
    return np.clip(a + detail * float(amount), 0, 1).astype(np.float32)


def upscale(img, factor: float = 2.0, method: str = "lanczos") -> np.ndarray:
    """Resolution recovery so a draft render can be promoted to delivery size."""
    a = _as_image(img)
    H, W, C = a.shape
    nw, nh = int(round(W * factor)), int(round(H * factor))
    if method in ("nearest", "linear", "cubic", "lanczos"):
        try:
            from PIL import Image

            im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
            filt = {"nearest": Image.NEAREST, "linear": Image.BILINEAR,
                    "cubic": Image.BICUBIC, "lanczos": Image.LANCZOS}[method]
            im = im.resize((nw, nh), filt)
            return (np.asarray(im, np.float32) / 255.0).reshape(nh, nw, C)
        except Exception:
            pass
    yi = (np.linspace(0, H - 1, nh)).astype(np.int32)
    xi = (np.linspace(0, W - 1, nw)).astype(np.int32)
    return a[np.ix_(yi, xi)].astype(np.float32)


def chromatic_aberration(img, amount: float = 0.004, radial: bool = True) -> np.ndarray:
    a = _as_image(img)
    H, W, _ = a.shape
    out = a.copy()
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = (W - 1) / 2, (H - 1) / 2
    for ch, sgn in ((0, -1.0), (2, 1.0)):
        sc = 1.0 + sgn * amount
        sx = np.clip(((x - cx) * sc + cx), 0, W - 1).astype(np.int32)
        sy = np.clip(((y - cy) * sc + cy), 0, H - 1).astype(np.int32)
        out[..., ch] = a[sy, sx, ch]
    return out.astype(np.float32)


def composite_passes(passes: dict, mode: str = "combined", exposure: float = 0.0) -> np.ndarray:
    """Recombine Cycles AOVs (combined/divSpecular/divDiffuse) into a display image."""
    if mode == "combined":
        return _c(passes.get("combined", passes.get("rgb")))
    base = _c(passes.get("combined")).copy()
    if mode in ("beauty", "no_spec"):
        base -= _c(passes.get("specular", np.zeros_like(base)))
    if mode == "reflection":
        return _c(passes.get("reflection", base))
    if mode == "emission":
        return _c(passes.get("emission", base))
    if mode == "depth":
        d = _c(passes.get("depth", np.zeros_like(base)))
        return mathx.linear_to_srgb(np.clip(1.0 - d / (d.max() + 1e-6), 0, 1))
    if mode == "normal":
        return np.clip(_c(passes.get("normal", base)) * 0.5 + 0.5, 0, 1)
    return np.clip(base * math.pow(2.0, exposure), 0, 1)


# --------------------------------------------------------------------------- stage graph

STAGES = ("denoise", "bloom", "tonemap", "grade", "lut", "sharpen", "vignette",
          "grain", "aberration", "upscale", "exposure", "saturation", "contrast")


@dataclass
class PostGraph:
    """An ordered, declarative grading chain -- agents send it as plain JSON."""

    stages: list[dict] = field(default_factory=list)

    def add(self, kind: str, **params) -> "PostGraph":
        if kind not in STAGES:
            raise ValidationError(f"unknown post stage {kind!r}", detail=list(STAGES))
        self.stages.append({"stage": kind, **params})
        return self

    def run(self, img: np.ndarray) -> np.ndarray:
        return process(img, {"stages": self.stages})


def process(img: np.ndarray, spec: dict | None = None, passes: dict | None = None,
            is_linear: bool = False) -> np.ndarray:
    """Apply a declarative post spec.

    ``spec`` may be a flat dict of knobs (``{"bloom": 0.3, "saturation": 1.1}``), an ordered chain
    (``{"stages": ["bloom", {"stage": "grade", "saturation": 1.3}]}``), or a bare list of stages.
    A stage written as a plain name takes its parameters from the rest of the spec, either nested
    (``"bloom": {"threshold": 0.4}``) or as a scalar for its primary knob (``"bloom": 0.3``).
    ``is_linear`` triggers view-transform tonemapping first.
    """
    if spec is None:
        spec = {}
    if isinstance(spec, (list, tuple)):
        spec = {"stages": list(spec)}
    elif isinstance(spec, dict):
        spec = dict(spec)
    else:
        raise ValidationError(f"post spec must be a dict or a list of stages, got {type(spec).__name__}",
                              detail=list(STAGE_FUNCS))
    a = np.asarray(img, np.float32)
    if passes:
        a = composite_passes(passes, spec.get("pass", "combined"))
    if is_linear:
        a = linear_to_display(a, view=spec.get("view", "AgX"), exposure=spec.get("exposure", 0.0))
        a = tonemap(a, mode=spec.get("tonemap", "aces")) if spec.get("tonemap") else a
    if "stages" in spec:
        for st in spec["stages"]:
            if isinstance(st, str):
                kind, kw = st, {}
            elif isinstance(st, dict):
                st = dict(st)
                kind = st.pop("stage", None) or st.pop("kind", None)
                kw = st
            else:
                raise ValidationError(f"post stage must be a name or a dict, got {type(st).__name__}",
                                      detail=list(STAGE_FUNCS))
            if kind is None:
                raise ValidationError("post stage dict needs a 'stage' key", detail=list(STAGE_FUNCS))
            fn = STAGE_FUNCS.get(kind)
            if fn is None:
                raise ValidationError(f"unknown post stage {kind!r}", detail=list(STAGE_FUNCS))
            if not kw:
                nested = spec.get(kind)
                if isinstance(nested, dict):
                    kw = dict(nested)
                elif isinstance(nested, (int, float)) and kind in STAGE_PRIMARY:
                    kw = {STAGE_PRIMARY[kind]: nested}
            try:
                a = fn(a, **kw)
            except TypeError as exc:
                legal = list(inspect.signature(fn).parameters)
                raise ValidationError(f"bad arguments for post stage {kind!r}: {exc}",
                                      detail=legal, hint=f"stage parameters are {legal}") from exc
        return np.ascontiguousarray(np.clip(a, 0, 1), np.float32)
    if spec.get("denoise"):
        a = denoise(a, strength=float(spec.get("denoise", 0.5)))
    if spec.get("bloom"):
        a = bloom(a, threshold=float(spec.get("bloom_threshold", 0.75)),
                  radius=int(spec.get("bloom_radius", 12)),
                  intensity=float(spec["bloom"]))
    if spec.get("saturation") or spec.get("temperature") or spec.get("contrast") != 1.0:
        a = grade(a, saturation=float(spec.get("saturation", 1.0)),
                  temperature=float(spec.get("temperature", 0.0)),
                  tint=float(spec.get("tint", 0.0)),
                  contrast=float(spec.get("contrast", 1.0)),
                  shadows=spec.get("shadows"), highlights=spec.get("highlights"))
    if spec.get("lut"):
        a = apply_lut(a, np.load(spec["lut"]) if isinstance(spec["lut"], str) else spec["lut"],
                      float(spec.get("lut_strength", 1.0)))
    if spec.get("sharpen"):
        a = sharpen(a, float(spec["sharpen"]))
    if spec.get("vignette"):
        a = vignette(a, float(spec["vignette"]))
    if spec.get("grain"):
        a = grain(a, float(spec["grain"]), seed=int(spec.get("seed", 0)))
    if spec.get("aberration"):
        a = chromatic_aberration(a, float(spec["aberration"]))
    if spec.get("upscale"):
        a = upscale(a, float(spec["upscale"]), spec.get("upscale_method", "lanczos"))
    return np.ascontiguousarray(np.clip(a, 0, 1), np.float32)


# the single knob an agent means when it writes a bare scalar for a stage (``"bloom": 0.3``)
STAGE_PRIMARY = {
    "denoise": "strength", "bloom": "intensity", "grade": "saturation", "sharpen": "amount",
    "vignette": "strength", "grain": "amount", "aberration": "amount", "upscale": "factor",
    "exposure": "ev", "saturation": "amount", "contrast": "amount", "tonemap": "mode",
}

STAGE_FUNCS = {
    "denoise": lambda img, strength=0.6, radius=3: denoise(img, strength, radius),
    "bloom": lambda img, intensity=0.35, threshold=0.75, radius=12: bloom(img, threshold, radius, intensity),
    "tonemap": lambda img, mode="aces", exposure=0.0: tonemap(img, mode, exposure),
    "grade": lambda img, **kw: grade(img, **kw),
    "lut": lambda img, path="", strength=1.0: apply_lut(img, _load_lut(path), strength),
    "sharpen": lambda img, amount=0.5, radius=1.2: sharpen(img, amount, radius),
    "vignette": lambda img, strength=0.25, radius=0.75, softness=0.6: vignette(img, strength, radius, softness),
    "grain": lambda img, amount=0.04, size=1.0, seed=0, luminance_modulated=True: grain(
        img, amount, size, seed, luminance_modulated),
    "aberration": lambda img, amount=0.004, radial=True: chromatic_aberration(img, amount, radial),
    "chromatic_aberration": lambda img, amount=0.004, radial=True: chromatic_aberration(img, amount, radial),
    "upscale": lambda img, factor=2.0, method="lanczos": upscale(img, factor, method),
    "exposure": lambda img, ev=0.0: np.clip(_c(img) * math.pow(2.0, ev), 0, 1),
    "saturation": lambda img, amount=1.0: grade(img, saturation=amount),
    "contrast": lambda img, amount=1.0: grade(img, contrast=amount),
}


def _load_lut(path: str) -> np.ndarray:
    if not path:
        return np.eye(256, 3, dtype=np.float32)
    if path.endswith(".cube"):
        return parse_cube_lut(open(path).read())
    if path.endswith(".npy"):
        return np.load(path)
    raise ValidationError(f"unsupported LUT file {path!r} (use .cube or .npy)")


def parse_cube_lut(text: str) -> np.ndarray:
    """Parse a .cube LUT into (N,3) float32."""
    size, rows = 33, []
    for line in text.splitlines():
        line = line.strip()
        if line.upper().startswith("LUT_3D_SIZE"):
            size = int(line.split()[-1])
        elif line and not line[0].isalpha():
            parts = line.split()
            if len(parts) >= 3:
                rows.append([float(p) for p in parts[:3]])
    a = np.asarray(rows, np.float32)
    if len(a) != size ** 3:  # 1D curve form
        return a if len(a) == 256 else np.repeat(a[:1], 256, 0)
    return a
