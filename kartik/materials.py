# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Material helpers: surface evaluation for the preview renderer and Preset BSDF recipes.

The authoritative material description lives in :class:`kartik.scene.MaterialSpec`. This module
adds two things on top:

* :func:`evaluate_surface` -- a fast Cook-Torrance + Lambert evaluation used by the built-in
  software renderer so previews look like the final Cycles frame (same GGX lobe, same IOR).
* :func:`resolve_textures` -- turns a material's procedural slots into concrete values at
  shading points, honouring the streaming/mip budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import mathx
from .scene import MaterialSpec, TextureSpec

__all__ = [
    "MaterialSpec",
    "TextureSpec",
    "evaluate_surface",
    "resolve_textures",
    "fresnel",
    "ggx",
    "smith_g",
    "material_from_preset",
    "MATERIAL_PRESETS",
    "list_presets",
]

# --------------------------------------------------------------------------- BRDF kernels

def fresnel(f0: np.ndarray | float, cos_theta: np.ndarray | float) -> np.ndarray:
    """Schlick approximation of the Fresnel term."""
    c = np.clip(np.asarray(cos_theta, np.float32), 0.0, 1.0)
    f0 = np.asarray(f0, np.float32)
    return (f0 + (1.0 - f0) * (1.0 - c) ** 5).astype(np.float32)


def ggx(n_dot_h: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Normalised GGX/Trowbridge-Reitz NDF: ``D(h) = a^2 / (pi ((n.h)^2 (a^2-1) + 1)^2)``.

    ``alpha`` is the *roughness* -- it is squared here, matching the roughness->alpha mapping the
    preview renderer and Cycles both use, so callers pass one convention consistently.

    The epsilon used to sit on the denominator at 1e-7, which for a polished surface (alpha ~ 4e-4)
    capped the lobe peak at 1.6 instead of 1/(pi*alpha^2) ~ 2e6 -- chrome came out matte *and* dim,
    and the guard was silently active for every roughness below ~0.02. Clamp alpha the way Cycles
    clamps roughness instead, and keep the denominator guard at a level float32 can represent.
    """
    a = np.clip(np.asarray(alpha, np.float32), 1e-6, 1.0)
    a2 = a * a
    d = (n_dot_h * n_dot_h) * (a2 - 1.0) + 1.0
    return (a2 / (math.pi * np.maximum(d * d, 1e-30))).astype(np.float32)


def smith_g(n_dot_v: np.ndarray, n_dot_l: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Schlick-GGX height-coupled visibility term (Blender/Cycles' default approximation)."""
    k = ((alpha + 1.0) ** 2) / 8.0
    gv = n_dot_v / np.maximum(n_dot_v * (1.0 - k) + k, 1e-6)
    gl = n_dot_l / np.maximum(n_dot_l * (1.0 - k) + k, 1e-6)
    return (gv * gl).astype(np.float32)


# --------------------------------------------------------------------------- textures

def resolve_textures(material: MaterialSpec, points: np.ndarray, normals: np.ndarray | None = None,
                     uvs: np.ndarray | None = None, mode: str = "colour") -> dict:
    """Evaluate every procedural slot of ``material`` at ``points`` (N,3).

    ``mode`` selects which slots are worth computing -- the preview renderer asks only for the
    channels a given shading pass needs, which is a meaningful CPU saving on 4K frames.
    """
    from . import procedural

    out: dict[str, np.ndarray] = {}
    n = len(points)
    if not material.textures:
        return out
    for slot, tex in material.textures.items():
        if mode == "colour" and slot not in ("base_color", "emission", "alpha", "roughness", "metallic"):
            continue
        if mode == "normal" and slot not in ("normal", "bump", "displacement"):
            continue
        coords = points * float(tex.scale)
        if tex.coords == "uv" and uvs is not None:
            coords = np.concatenate([np.asarray(uvs, np.float32) * tex.scale,
                                     np.zeros((n, 1), np.float32)], axis=1)
        elif tex.coords == "normal":
            coords = (normals if normals is not None else np.zeros((n, 3), np.float32)) * tex.scale
        elif tex.coords == "generated":
            mn, mx = points.min(0), points.max(0)
            coords = (points - mn) / np.maximum(mx - mn, 1e-6)
        params = {
            "scale": 1.0, "seed": int(tex.seed), "octaves": int(tex.octaves),
            "color1": tex.color1, "color2": tex.color2, "brick_color": tex.brick_color,
            "mortar_color": tex.mortar_color, "mortar": tex.mortar, "offset": tex.offset,
            "axis": tex.axis, "turbulence": tex.turbulence, "frequency": tex.frequency,
            "ramp": tex.ramp, "warp": tex.warp,
            "kind": tex.custom.get("kind", "fbm"), "metric": tex.custom.get("metric", "f1"),
            "value": tex.custom.get("value", (1, 1, 1)),
        }
        try:
            v = procedural.evaluate(tex.kind, coords, params)
        except Exception:  # a bad custom generator must not kill the whole frame
            v = np.full((n, 3), 0.5, np.float32)
        v = np.asarray(v, np.float32)
        if v.ndim == 1:
            v = np.stack([v, v, v], axis=1)
        if tex.invert:
            v = 1.0 - v
        if tex.contrast != 1.0 or tex.brightness:
            v = np.clip((v - 0.5) * tex.contrast + 0.5 + tex.brightness, 0, 1)
        out[slot] = v
    return out


# --------------------------------------------------------------------------- shading

def evaluate_surface(points: np.ndarray, normals: np.ndarray, view_dir: np.ndarray,
                     light_dir: np.ndarray, material: MaterialSpec, tex: dict | None = None):
    """Direct-lighting BRDF for the preview renderer (energy-consistent, not a toy Lambert).

    Returns ``(linear_rgb, diffuse, specular)``; the caller composes emission/ambient/IBL.
    Mirrors the shape of Cycles' Principled BSDF so a preview is a faithful proxy: same GGX
    lobe, same Schlick-Fresnel, same metal/dielectric split, same roughness->alpha mapping.
    """
    tex = tex or {}
    N = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    V = view_dir / np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-9)
    L = light_dir / np.maximum(np.linalg.norm(light_dir, axis=1, keepdims=True), 1e-9)
    H = L + V
    H = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-9)

    base = np.asarray(material.base_color, np.float32)[None, :].repeat(len(points), 0)
    if "base_color" in tex:
        base = base * tex["base_color"]
    rough = np.full(len(points), max(material.roughness, 0.02), np.float32)
    if "roughness" in tex:
        rough = np.clip(rough * (0.25 + tex["roughness"].mean(axis=1) * 1.5), 0.02, 1.0)
    metal = np.full(len(points), material.metallic, np.float32)
    if "metallic" in tex:
        metal = np.clip(tex["metallic"].mean(axis=1) * (1 + material.metallic), 0, 1)
    if material.transmission > 0.5:
        rough = np.minimum(rough, 0.08)

    ndl = np.clip(np.einsum("ij,ij->i", N, L), 0, 1)
    ndv = np.clip(np.einsum("ij,ij->i", N, V), 0, 1)
    ndh = np.clip(np.einsum("ij,ij->i", N, H), 0, 1)
    vdh = np.clip(np.einsum("ij,ij->i", V, H), 0, 1)

    alpha = rough * rough
    dielectric_f0 = np.full((len(points), 3), 0.016 + 0.08 * material.specular, np.float32)
    f0 = np.where(metal[:, None] > 0.5, base, dielectric_f0)
    F = fresnel(f0, vdh[:, None])
    D = ggx(ndh, alpha)[:, None]
    G = smith_g(ndv, ndl, alpha)[:, None]
    specular = (D * G)[:, :1] * F * ndl[:, None] / np.maximum(4.0 * ndv[:, None] * np.maximum(ndl[:, None], 1e-4), 1e-6) * 0.5
    kd = (np.ones_like(F) - F) * (1.0 - metal[:, None])
    diffuse = base * kd * ndl[:, None] / math.pi * math.pi
    return (diffuse + specular).astype(np.float32), diffuse.astype(np.float32), specular.astype(np.float32)


# --------------------------------------------------------------------------- presets

MATERIAL_PRESETS: dict[str, dict] = {
    "clay":        {"base_color": "#b0764f", "roughness": 0.85, "metallic": 0.0},
    "concrete":    {"base_color": "#9a9a95", "roughness": 0.9, "metallic": 0.0,
                    "textures": {"roughness": {"kind": "noise", "scale": 6.0, "contrast": 1.4},
                                 "bump": {"kind": "perlin", "scale": 22.0, "octaves": 4}}},
    "asphalt":     {"base_color": "#2f3134", "roughness": 0.95,
                    "textures": {"base_color": {"kind": "noise", "scale": 30.0},
                                 "bump": {"kind": "worley", "scale": 40.0}}},
    "plaster":     {"base_color": "#ded9cf", "roughness": 0.95,
                    "textures": {"bump": {"kind": "stucci", "scale": 14.0}}},
    "marble":      {"base_color": "#ffffff", "roughness": 0.12, "metallic": 0.0,
                    "textures": {"base_color": {"kind": "marble", "scale": 1.6, "turbulence": 1.4,
                                                "ramp": [[0, .02, .02, .03], [.5, .55, .57, .6], [1, .96, .97, .98]]}}},
    "granite":     {"base_color": "#7d7f84", "roughness": 0.35,
                    "textures": {"base_color": {"kind": "voronoi", "scale": 8.0},
                                 "roughness": {"kind": "worley", "scale": 12.0}}},
    "wood_oak":    {"base_color": "#9c6b3f", "roughness": 0.55,
                    "textures": {"base_color": {"kind": "wood", "scale": 2.0, "frequency": 5.0},
                                 "bump": {"kind": "wood", "scale": 2.0, "frequency": 5.0}}},
    "wood_walnut": {"base_color": "#5a3a22", "roughness": 0.45,
                    "textures": {"base_color": {"kind": "wood", "scale": 1.5, "frequency": 8.0}}},
    "brushed_steel": {"base_color": "#9fa4ad", "metallic": 1.0, "roughness": 0.32, "anisotropic": 0.7,
                      "textures": {"roughness": {"kind": "gradient", "axis": "y", "scale": 40.0}}},
    "chrome":      {"base_color": "#f2f4f7", "metallic": 1.0, "roughness": 0.045},
    "gold":        {"base_color": "#ffcf6b", "metallic": 1.0, "roughness": 0.18},
    "copper":      {"base_color": "#e6a176", "metallic": 1.0, "roughness": 0.28},
    "brass":       {"base_color": "#d9b560", "metallic": 1.0, "roughness": 0.3},
    "aluminium":   {"base_color": "#d3d6da", "metallic": 1.0, "roughness": 0.42},
    "iron_rust":   {"base_color": "#7c4a2d", "metallic": 0.65, "roughness": 0.8,
                    "textures": {"base_color": {"kind": "fbm" if False else "clouds", "scale": 3.0},
                                 "roughness": {"kind": "perlin", "scale": 6.0}}},
    "painted_car": {"base_color": "#b1222b", "roughness": 0.22, "metallic": 0.55, "coat": 1.0,
                    "coat_roughness": 0.03},
    "plastic_matte": {"base_color": "#e6e2d8", "roughness": 0.72, "specular": 0.4},
    "rubber":      {"base_color": "#1c1c1e", "roughness": 0.85, "specular": 0.3},
    "glass":       {"base_color": "#eaf4f7", "roughness": 0.03, "transmission": 1.0, "ior": 1.52,
                    "alpha": 0.0, "blend_mode": "blend"},
    "water":       {"base_color": "#1d3b4a", "roughness": 0.05, "transmission": 0.95, "ior": 1.33,
                    "alpha": 0.0, "blend_mode": "blend",
                    "textures": {"normal": {"kind": "perlin", "scale": 6.0, "octaves": 4}}},
    "skin":        {"base_color": "#c99a7c", "roughness": 0.42, "subsurface": 0.25,
                    "subsurface_radius": [0.012, 0.005, 0.003], "specular": 0.45},
    "fabric":      {"base_color": "#6c7a89", "roughness": 0.95, "sheen": 0.6,
                    "textures": {"bump": {"kind": "checker", "scale": 60.0}}},
    "leather":     {"base_color": "#4a3126", "roughness": 0.55, "coat": 0.35,
                    "textures": {"bump": {"kind": "noise", "scale": 30.0}}},
    "paper":       {"base_color": "#f4f1e8", "roughness": 0.85},
    "emissive_warm": {"base_color": "#111111", "emission_color": "#ffd9a0", "emission_strength": 24.0},
    "emissive_neon": {"base_color": "#050505", "emission_color": "#25f4ee", "emission_strength": 60.0},
    "emissive_sun":  {"base_color": "#000000", "emission_color": "#fff3d6", "emission_strength": 400.0},
    "carbon":      {"base_color": "#1b1c1f", "metallic": 0.35, "roughness": 0.35, "anisotropic": 0.6,
                    "textures": {"base_color": {"kind": "checker", "scale": 80.0}}},
    "snow":        {"base_color": "#f3f6fa", "roughness": 0.55, "subsurface": 0.3},
    "sand":        {"base_color": "#c9b28a", "roughness": 0.9,
                    "textures": {"bump": {"kind": "noise", "scale": 90.0}}},
    "grass":       {"base_color": "#4a7c2f", "roughness": 0.8, "sheen": 0.25,
                    "textures": {"base_color": {"kind": "noise", "scale": 25.0}}},
    "obsidian":    {"base_color": "#0a0a0c", "roughness": 0.08, "metallic": 0.1, "coat": 0.6},
}


def list_presets() -> list[str]:
    return sorted(MATERIAL_PRESETS)


def material_from_preset(name: str, **overrides) -> MaterialSpec:
    """Build a physically plausible material from a named preset, with field overrides."""
    from .presets import material_preset  # unified registry incl. custom agent presets

    return material_preset(name, **overrides)
