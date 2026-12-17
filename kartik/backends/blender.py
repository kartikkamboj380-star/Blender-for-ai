# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Blender backend: compiles a SceneSpec into real bpy data-blocks and renders it with Cycles.

This is the maximum-quality path. ``kartik.scene`` is a *description* of a production; this module
is the translation into ``bpy``, which is what lets KAS inherit every native Blender capability
(geometry nodes, modifiers, rigid/cloth/soft-body physics, the compositor, the whole Cycles feature
set) instead of reimplementing a subset of them.

Rules that keep this maintainable:

* ``bpy`` is obtained through :func:`kartik.bootstrap.load_bpy`, never imported at module scope, so
  KAS stays importable (and the preview pipeline usable on a machine without Blender.
* Compilation is **idempotent and signature-driven**: the agent edits the same SceneSpec hundreds of
  times, so we only rebuild when :meth:`kartik.scene.SceneSpec.signature` changes.
* We reuse ``bpy.context.scene`` instead of creating new scenes: in background mode there is no
  window, and ``window.scene`` is the only supported way to switch the active scene. Reusing the
  existing one avoids an entire class of context-override bugs.
* Every knob comes from the spec (``render.*``, ``world.*``, ``object.physics``) so a frame is
  reproducible from the JSON alone -- which is what makes the .blend auditable.
* Cycles memory settings come from :func:`kartik.memory.plan`, so a 4K frame on a 2GB box degrades
  to tiled rendering instead of being OOM-killed.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, is_dataclass
import os
import time

import numpy as np
from pathlib import Path
from typing import Any, Callable, Iterable

from ..bootstrap import load_bpy
from ..errors import BackendError, KartikError
from .base import Backend, FrameRequest, FrameResult, Timer

__all__ = ["BlenderBackend", "compile_scene", "write_blend", "render_settings_for", "ENGINE_MAP"]

#: agents write these; bpy expects the ones on the right
ENGINE_MAP = {
    "cycles": "CYCLES",
    "eevee": "BLENDER_EEVEE_NEXT",
    # Workbench and EEVEE draw through a GL context. Headless containers without GPU/GLX do not get
    # one, and Blender's response is to call exit() -- killing the whole process with no traceback.
    # So the *preview* engine means "use kartik.backends.preview", never a GL engine, and GL engines
    # are refused by BlenderBackend.available()/render_still unless a context was verified.
    "workbench": "BLENDER_WORKBENCH",
    "preview": "CYCLES",
    "viewport": "CYCLES",
    "gl_workbench": "BLENDER_WORKBENCH",
    "gl_eevee": "BLENDER_EEVEE_NEXT",
}

#: engines that require a working GL context (see ENGINE_MAP above)
GL_ENGINES = ("BLENDER_WORKBENCH", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")

_LIGHT_TYPES = {"sun": "SUN", "point": "POINT", "spot": "SPOT", "area": "AREA",
                "area_disk": "AREA", "area_rect": "AREA", "disk": "AREA", "ellipse": "AREA",
                "portal": "SUN"}


def _text(value) -> str:
    """bpy returns some app metadata as bytes; never leak b'...' into an agent-facing dict."""
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", "replace")
    return str(value)


#: KAS only ever writes these names, so probing them is both cheap and honest about what the
#: installed Blender actually accepts (the RNA enum for view_transform is not populated at runtime).
_VIEW_CANDIDATES = ("AgX", "AgX - Punchy", "AgX - Grell - Tonemapped", "Filmic",
                    "Filmic - Medium High Contrast", "Standard", "Khronos PBR Neutral",
                    "Khronos PBR to Rec.709 (Movie)", "Neutral", "False Color", "Extensions")


def available_view_transforms(bpy, scene=None) -> list[str]:
    """Which colour-management views this Blender build will actually accept."""
    scene = scene or bpy.context.scene
    out = []
    for name in _VIEW_CANDIDATES:
        try:
            scene.view_settings.view_transform = name
            out.append(str(scene.view_settings.view_transform))
        except TypeError:
            continue
    try:
        current = str(scene.view_settings.view_transform)
        scene.view_settings.view_transform = "Standard" if "AgX" in out else current
        if out:
            scene.view_settings.view_transform = out[0]
    except TypeError:
        pass
    return sorted(set(out))


def _skipped(scene) -> list:
    raw = (scene.get("kas_skipped") if scene is not None else None) or "[]"
    try:
        return list(json.loads(str(raw)))
    except (ValueError, TypeError):
        return [str(raw)]


def _rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def _blend_path(out_path: str | Path) -> Path:
    p = Path(out_path)
    return p if p.suffix else p.with_suffix(".blend")


# --------------------------------------------------------------------------- material nodes


_PRINCIPLED_ALIASES = {
    "base_color": ("Base Color",),
    "metallic": ("Metallic",),
    "roughness": ("Roughness",),
    "specular": ("Specular IOR Level", "Specular"),
    "ior": ("IOR",),
    "alpha": ("Alpha",),
    "normal": ("Normal",),
    "coat": ("Coat Weight", "Clearcoat"),
    "coat_roughness": ("Coat Roughness", "Clearcoat Roughness"),
    "sheen": ("Sheen Weight", "Sheen"),
    "sheen_tint": ("Sheen Tint",),
    "subsurface": ("Subsurface Weight", "Subsurface"),
    "subsurface_radius": ("Subsurface Radius",),
    "subsurface_scale": ("Subsurface Scale",),
    "transmission": ("Transmission Weight", "Transmission"),
    "emission_color": ("Emission Color", "Emission"),
    "emission_strength": ("Emission Strength",),
    "anisotropic": ("Anisotropic",),
    "tangent": ("Tangent",),
}


def _socket(node, name: str):
    for cand in _PRINCIPLED_ALIASES.get(name, (name,)):
        sock = node.inputs.get(cand)
        if sock is not None:
            return sock
    return None


def _set(node, name: str, value) -> bool:
    sock = _socket(node, name)
    if sock is None:
        return False
    try:
        sock.default_value = value
    except (TypeError, AttributeError, ValueError):
        return False
    return True


_TEX_NODE = {
    "noise": "ShaderNodeTexNoise",
    "fbm": "ShaderNodeTexNoise",
    "fractal": "ShaderNodeTexNoise",
    "ridged": "ShaderNodeTexNoise",
    "clouds": "ShaderNodeTexNoise",
    "musgrave": "ShaderNodeTexNoise",
    "marble": "ShaderNodeTexNoise",
    "stucci": "ShaderNodeTexNoise",
    "voronoi": "ShaderNodeTexVoronoi",
    "worley": "ShaderNodeTexVoronoi",
    "checker": "ShaderNodeTexChecker",
    "brick": "ShaderNodeTexBrick",
    "wave": "ShaderNodeTexWave",
    "wood": "ShaderNodeTexWave",
    "spiral": "ShaderNodeTexWave",
    "gradient": "ShaderNodeTexGradient",
    "windows": "ShaderNodeTexBrick",     # normal-aware facade lattice, see _build_windows
}


def _as_rgb(v):
    """Accept a hex string or a 3-sequence as a linear RGB triple."""
    if isinstance(v, str):
        try:
            from .. import mathx as _mx
            return tuple(_mx.to_linear_rgb(v)[:3])
        except Exception:
            return (1.0, 1.0, 1.0)
    seq = [float(x) for x in v]
    return tuple(seq[:3]) if len(seq) >= 3 else (1.0, 1.0, 1.0)


def _build_windows(nt, bsdf, slot: str, cfg: dict, cursor: list) -> None:
    """Compile a *readable* facade lattice into Cycles nodes.

    A stock Brick texture is a 2D pattern -- Cycles evaluates it on the input vector's x/y pair --
    so on a tower it stripes down one pair of facades and tiles the other pair, which is why
    window grids authored with a plain brick node fall apart the moment the camera orbits. This
    builds the pattern the way a set designer thinks about it:

      * the horizontal coordinate is picked per shading point from the surface normal, so every
        facade gets a grid that runs along the wall instead of across it;
      * ``pane`` and ``floor`` are metres and the scene is metric, so a pane stays a pane whether
        the tower is 30 m or 240 m tall;
      * a White Noise hash of the *cell index* decides which windows are lit, giving a real duty
        cycle (``duty``) instead of a uniform grid -- lit offices are scattered, not striped;
      * the brick's two colours alternate by row, which is what makes warm and cool panes read as
        different tenancies rather than one flat emissive sheet.

    Authored as ``{"slot": "emission", "kind": "windows", "pane": 2.2, "floor": 3.2, "duty":
    0.16, "mullion": 0.22}``. The mask lands on Emission Strength, so the material's own
    ``emission_strength`` is the radiance of a *lit* pane and everything else stays dark structure.
    """
    def num(key, dflt, lo, hi):
        try:
            return min(hi, max(lo, float(cfg.get(key, dflt))))
        except (TypeError, ValueError):
            return dflt

    def rgb(name, dflt):
        r, g, b = _as_rgb(cfg.get(name, dflt))
        return (float(r), float(g), float(b), 1.0)

    def mth(op, dy):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        n.location = (-1700, cursor[1] - dy)
        return n

    pane = num("pane", 2.2, 0.2, 60.0)
    floor_h = num("floor", 3.2, 0.2, 60.0)
    duty = num("duty", 0.16, 0.01, 1.0)
    mullion = num("mullion", 0.22, 0.0, 0.9)
    seed = num("seed", 0.0, 0.0, 1.0e4)
    peak = float(bsdf.inputs["Emission Strength"].default_value or 1.0)
    peak *= float(cfg.get("strength", cfg.get("gain", 1.0)) or 1.0)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-2100, cursor[1])
    psep = nt.nodes.new("ShaderNodeSeparateXYZ"); psep.location = (-1900, cursor[1])
    nt.links.new(tc.outputs["Object"], psep.inputs["Vector"])
    nsep = nt.nodes.new("ShaderNodeSeparateXYZ"); nsep.location = (-1900, cursor[1] - 260)
    nt.links.new(tc.outputs["Normal"], nsep.inputs["Vector"])

    absnx = mth("ABSOLUTE", 40)
    nt.links.new(nsep.outputs["X"], absnx.inputs[0])
    inv = mth("SUBTRACT", 80)
    inv.inputs[0].default_value = 1.0
    nt.links.new(absnx.outputs[0], inv.inputs[1])
    ux = mth("MULTIPLY", 120)
    nt.links.new(psep.outputs["X"], ux.inputs[0])
    nt.links.new(inv.outputs[0], ux.inputs[1])
    uy = mth("MULTIPLY", 160)
    nt.links.new(psep.outputs["Y"], uy.inputs[0])
    nt.links.new(absnx.outputs[0], uy.inputs[1])
    u = mth("ADD", 200)
    nt.links.new(ux.outputs[0], u.inputs[0])
    nt.links.new(uy.outputs[0], u.inputs[1])
    lu = mth("DIVIDE", 240)
    nt.links.new(u.outputs[0], lu.inputs[0])
    lu.inputs[1].default_value = pane
    lv = mth("DIVIDE", 280)
    nt.links.new(psep.outputs["Z"], lv.inputs[0])
    lv.inputs[1].default_value = floor_h

    lattice = nt.nodes.new("ShaderNodeCombineXYZ"); lattice.location = (-1500, cursor[1] - 240)
    nt.links.new(lu.outputs[0], lattice.inputs["X"])
    nt.links.new(lv.outputs[0], lattice.inputs["Y"])
    cell = nt.nodes.new("ShaderNodeCombineXYZ"); cell.location = (-1500, cursor[1] - 520)
    for src_sock, sock, dy in ((lu, cell.inputs["X"], 320), (lv, cell.inputs["Y"], 360)):
        fl = mth("FLOOR", dy)
        nt.links.new(src_sock.outputs[0], fl.inputs[0])
        nt.links.new(fl.outputs[0], sock)
    cell.inputs["Z"].default_value = seed * 0.137

    brick = nt.nodes.new("ShaderNodeTexBrick"); brick.location = (-1200, cursor[1] - 240)
    _set(brick, "Scale", 1.0)
    _set(brick, "Mortar Size", mullion * 0.5)
    _set(brick, "Bias", 0.0)
    _set(brick, "Brick Width", 1.0)
    _set(brick, "Row Height", 1.0)
    _set(brick, "Offset", 0.5)
    _set(brick, "Mortar Smooth", 0.3)
    _set(brick, "Color1", rgb("warm_color", "#ffe6bd"))
    _set(brick, "Color2", rgb("cool_color", "#bcd6ff"))
    _set(brick, "Mortar", rgb("mortar_color", "#000000"))
    nt.links.new(lattice.outputs["Vector"], brick.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexWhiteNoise"); noise.location = (-1200, cursor[1] - 560)
    noise.noise_dimensions = "3D"
    nt.links.new(cell.outputs["Vector"], noise.inputs["Vector"])
    on = nt.nodes.new("ShaderNodeMath"); on.location = (-940, cursor[1] - 560)
    on.operation = "GREATER_THAN"
    on.inputs[1].default_value = 1.0 - duty
    nt.links.new(noise.outputs["Value"], on.inputs[0])

    if slot == "emission":
        mul = nt.nodes.new("ShaderNodeMath"); mul.location = (-700, cursor[1] - 420)
        mul.operation = "MULTIPLY"
        nt.links.new(on.outputs[0], mul.inputs[0])
        mul.inputs[1].default_value = peak
        nt.links.new(mul.outputs[0], bsdf.inputs["Emission Strength"])
        nt.links.new(brick.outputs["Color"], bsdf.inputs["Emission Color"])
    elif slot == "base_color":
        nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(on.outputs[0], bsdf.inputs["Roughness"])
    cursor[1] -= 900


def _build_procedural(nt, bsdf, slot: str, cfg: dict, cursor: list) -> None:
    """Wire one procedural-texture slot of a MaterialSpec into the node tree.

    ``cfg`` is the TextureSpec-shaped dict produced by :mod:`kartik.scene`; the mapping from our
    portable names to Blender texture nodes lives in ``_TEX_NODE`` so a spec written for the preview
    renderer compiles to the same look in Cycles.
    """
    kind = str(cfg.get("kind") or cfg.get("type") or "noise").lower()
    scale = float(cfg.get("scale", 1.0) or 1.0)
    detail = float(cfg.get("octaves", cfg.get("detail", 2.0)) or 2.0)

    coord = nt.nodes.get("KAS_Coord")
    if coord is None:
        coord = nt.nodes.new("ShaderNodeTexCoord")
        coord.location = (-1200, 0)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-1000, cursor[1])
    _set(mapping, "Scale", (scale, scale, scale))
    rot = cfg.get("rotation")
    if rot:
        r = [float(x) for x in rot]
        _set(mapping, "Rotation", (math.radians(r[0] or 0), math.radians(r[1] or 0), math.radians(r[2] or 0)))
    csrc = str(cfg.get("coords") or cfg.get("coordinates") or "object")
    csrc = {"object": "Object", "world": "Object", "generated": "Generated",
            "uv": "UV", "normal": "Normal"}.get(csrc.lower(), csrc.capitalize())
    nt.links.new(coord.outputs[csrc], mapping.inputs["Vector"])

    if kind == "windows":
        _build_windows(nt, bsdf, slot, cfg, cursor)
        return
    node = nt.nodes.new(_TEX_NODE.get(kind, "ShaderNodeTexNoise"))
    node.location = (-780, cursor[1])
    _set(node, "Vector", (0, 0, 0))
    if node.type == "TEX_NOISE":
        _set(node, "Scale", 1.0 if kind in _TEX_NODE else scale)
        _set(node, "Detail", detail)
        _set(node, "Roughness", float(cfg.get("roughness", 0.55)))
        _set(node, "Lacunarity", float(cfg.get("lacunarity", 2.0)))
        _set(node, "Distortion", float(cfg.get("distortion", 0.0)))
    elif node.type == "TEX_VORONOI":
        _set(node, "Scale", 1.0)
        _set(node, "Randomness", float(cfg.get("randomness", 1.0)))
        feature = str(cfg.get("feature", cfg.get("distance", "F1"))).upper()
        if feature in ("F1", "F2", "SMOOTH_F1", "DISTANCE_TO_EDGE"):
            try:
                node.feature = feature
            except TypeError:
                pass
    elif node.type == "TEX_WAVE":
        _set(node, "Scale", 1.0)
        _set(node, "Distortion", float(cfg.get("distortion", 4.0)))
        _set(node, "Detail", detail)
    elif node.type == "TEX_BRICK":
        # a window grid: mortar thickness is the duty cycle of the skyline
        _set(node, "Scale", 1.0)
        _set(node, "Mortar Size", float(cfg.get("mortar", 0.2)))
        _set(node, "Bias", float(cfg.get("offset", 0.5)))
        _set(node, "Color1", (*[float(c) for c in _as_rgb(cfg.get("brick_color", (1, 1, 1)))][:3], 1.0))
        _set(node, "Color2", (*[float(c) for c in _as_rgb(cfg.get("mortar_color", (0, 0, 0)))][:3], 1.0))
        _set(node, "Color3", (*[float(c) for c in _as_rgb(cfg.get("mortar_color", (0, 0, 0)))][:3], 1.0))
    elif node.type == "TEX_CHECKER":
        _set(node, "Scale", 1.0)
        _set(node, "Color1", (*[float(c) for c in _as_rgb(cfg.get("color1", (0, 0, 0)))][:3], 1.0))
        _set(node, "Color2", (*[float(c) for c in _as_rgb(cfg.get("color2", (1, 1, 1)))][:3], 1.0))
    cursor[1] -= 260

    src = node.outputs.get("Color") or node.outputs.get("Fac")
    ramp_cfg = cfg.get("ramp") or cfg.get("color_ramp")
    if ramp_cfg:
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.location = (-540, cursor[1] + 260)
        cr = ramp.color_ramp
        stops = list(ramp_cfg)
        if len(stops) >= 2:
            cr.elements[0].position = float(stops[0][0])
            cr.elements[0].color = (*[float(c) for c in stops[0][1]][:3], 1.0)
            cr.elements[-1].position = float(stops[-1][0])
            cr.elements[-1].color = (*[float(c) for c in stops[-1][1]][:3], 1.0)
        for stop in stops[1:-1]:
            el = cr.elements.new(float(stop[0]))
            el.color = (*[float(c) for c in stop[1]][:3], 1.0)
        nt.links.new(src, ramp.inputs["Fac"])
        src = ramp.outputs["Color"]
        cursor[1] -= 200

    if slot == "base_color":
        nt.links.new(src, bsdf.inputs["Base Color"])
    elif slot == "roughness":
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.location = (-300, cursor[1] + 260)
        _set(mr, "From Min", 0.0)
        _set(mr, "From Max", 1.0)
        _set(mr, "To Min", float(cfg.get("min", 0.05)))
        _set(mr, "To Max", float(cfg.get("max", 1.0)))
        nt.links.new(src if src.type != "RGBA" else _to_gray(nt, src, cursor), mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
        cursor[1] -= 200
    elif slot == "metallic":
        nt.links.new(src, bsdf.inputs["Metallic"])
    elif slot == "opacity":
        nt.links.new(src, bsdf.inputs["Alpha"])
    elif slot == "emission":
        # Gate the emission by the pattern. Without this branch an authored window grid
        # ("slot": "emission" -> brick/checker) is dropped on the floor and every facade
        # glows as one flat panel -- the single biggest reason the skyline read as
        # cardboard boxes. The material's own emission_strength becomes the *peak* radiance
        # of a lit pane and the texture decides which panes are on, so a night skyline can
        # be given a physically sane radiance without flooding the frame.
        fac = node.outputs.get("Fac")
        if fac is None or fac.type not in ("VALUE", "FLOAT"):
            fac = _to_gray(nt, node.outputs.get("Color", node.outputs["Fac"]), cursor)
        peak = float(bsdf.inputs["Emission Strength"].default_value or 1.0)
        peak *= float(cfg.get("strength", cfg.get("gain", 1.0)) or 1.0)
        mul = nt.nodes.new("ShaderNodeMath")
        mul.location = (-300, cursor[1] + 260)
        mul.operation = "MULTIPLY_ADD"
        mul.inputs[1].default_value = peak
        nt.links.new(fac, mul.inputs[0])
        nt.links.new(mul.outputs[0], bsdf.inputs["Emission Strength"])
        if bool(cfg.get("colour_by_texture", cfg.get("color_by_texture", False))):
            nt.links.new(node.outputs.get("Color", fac), bsdf.inputs["Emission Color"])
        cursor[1] -= 200
    elif slot in ("bump", "normal"):
        bump = nt.nodes.new("ShaderNodeBump")
        bump.location = (-300, cursor[1] + 260)
        _set(bump, "Strength", float(cfg.get("strength", 0.25)))
        _set(bump, "Distance", float(cfg.get("distance", 0.05)))
        nt.links.new(src, bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        cursor[1] -= 200


def _to_gray(nt, src_socket, cursor):
    gray = nt.nodes.new("ShaderNodeRGBToBW")
    gray.location = (-520, cursor[1] + 260)
    nt.links.new(src_socket, gray.inputs["Color"])
    return gray.outputs["Val"]


def _build_material(bpy, spec) -> Any:
    """MaterialSpec -> a real Principled BSDF node tree (procedural textures included)."""
    mat = bpy.data.materials.get(spec.name)
    if mat is None:
        mat = bpy.data.materials.new(spec.name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (320, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    base = [float(c) for c in spec.base_color][:3]
    _set(bsdf, "base_color", (*base, 1.0))
    _set(bsdf, "metallic", float(spec.metallic))
    _set(bsdf, "roughness", float(spec.roughness))
    _set(bsdf, "alpha", float(spec.alpha))
    _set(bsdf, "ior", float(spec.ior))
    if spec.transmission:
        _set(bsdf, "transmission", float(spec.transmission))
        if spec.ior < 1.2:
            _set(bsdf, "ior", 1.45)
    if spec.subsurface:
        _set(bsdf, "subsurface", float(spec.subsurface))
        rad = getattr(spec, "subsurface_radius", None) or (0.01, 0.005, 0.003)
        _set(bsdf, "subsurface_radius", tuple(float(x) for x in rad))
        _set(bsdf, "subsurface_scale", float(getattr(spec, "subsurface_scale", 0.05) or 0.05))
    if getattr(spec, "coat", 0.0):
        _set(bsdf, "coat", float(spec.coat))
        _set(bsdf, "coat_roughness", float(getattr(spec, "coat_roughness", 0.03) or 0.03))
    if getattr(spec, "sheen", 0.0):
        _set(bsdf, "sheen", float(spec.sheen))
    if getattr(spec, "anisotropic", 0.0):
        _set(bsdf, "anisotropic", float(spec.anisotropic))
    if spec.emission_strength > 0:
        em = [float(c) for c in spec.emission_color][:3]
        _set(bsdf, "emission_color", (*em, 1.0))
        _set(bsdf, "emission_strength", float(spec.emission_strength))

    tex = getattr(spec, "textures", None) or {}
    if not isinstance(tex, dict):                    # a spec assembled by hand, not from_dict
        from ..scene import normalise_textures
        tex = normalise_textures(tex, getattr(spec, "SLOTS", (
            "base_color", "roughness", "metallic", "normal", "bump", "displacement", "alpha",
            "emission", "coat", "subsurface", "ior", "specular", "anisotropic", "transmission",
            "sheen", "thickness", "ambient_occlusion")))
    cursor = [0, 400]
    # `opacity` is the name the authored documents use; MaterialSpec.SLOTS calls it `alpha`.
    # Both are accepted, and the earlier list also omitted `alpha` entirely, so puddle and
    # foliage cut-out textures never reached the shader either.
    for slot in ("base_color", "roughness", "metallic", "bump", "normal",
                 "opacity", "alpha", "emission"):
        cfg = tex.get(slot)
        # MaterialSpec.textures holds TextureSpec objects after from_dict, but a document
        # loaded straight from JSON can still hand us a plain dict: accept both. The old
        # ``isinstance(cfg, dict)`` test skipped every spec object, which meant Cycles never
        # received a single procedural texture -- materials rendered flat.
        if is_dataclass(cfg) and not isinstance(cfg, type):
            cfg = asdict(cfg)
        if not isinstance(cfg, dict) or not cfg:
            continue
        if not (cfg.get("type") or cfg.get("kind")):
            continue
        if cfg.get("path"):
            path = os.fspath(cfg["path"])
            if os.path.exists(path):
                img = bpy.data.images.load(path, check_existing=True)
                node = nt.nodes.new("ShaderNodeTexImage")
                node.image = img
                node.location = (-780, cursor[1])
                cursor[1] -= 240
                if slot == "base_color":
                    nt.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
                elif slot in ("bump", "normal"):
                    bump = nt.nodes.new("ShaderNodeBump")
                    _set(bump, "Strength", float(cfg.get("strength", 0.3)))
                    nt.links.new(node.outputs["Color"], bump.inputs["Height"])
                    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
                else:
                    chan = node.outputs["Roughness"] if (slot == "roughness"
                                                         and "Roughness" in node.outputs) else node.outputs["Color"]
                    target = bsdf.inputs.get("Roughness" if slot == "roughness" else "Alpha")
                    if target is not None:
                        nt.links.new(chan, target)
            continue
        _build_procedural(nt, bsdf, slot, cfg, cursor)

    if getattr(spec, "shadow_catcher", False):
        bsdf.inputs["Base Color"].default_value = (*base, 1.0)
        _set(bsdf, "alpha", 0.0)
        mat.blend_method = "BLEND"
        mat.is_shadow_catcher = True if hasattr(mat, "is_shadow_catcher") else mat.is_shadow_catcher
    return mat


# --------------------------------------------------------------------------- compile


def _decompose(m):
    """4x4 world matrix -> (location, scale, euler) using the Blender-verified extractor."""
    from .. import mathx

    loc, scale, eul = mathx.decompose_matrix(m)
    return ([float(x) for x in loc], [float(x) for x in scale], [float(x) for x in eul])


def _scene_values(spec, frame: float) -> dict:
    """Animated non-transform channels (light energy, lens, material values) at ``frame``."""
    from ..animation import evaluate_scene_values

    try:
        return evaluate_scene_values(spec, float(frame)) or {}
    except Exception:  # noqa: BLE001 - a driver error must not block the build
        return {}


class _Compiler:
    """One build of a SceneSpec into bpy data-blocks."""

    def __init__(self, bpy, scene, spec, *, budget=None):
        self.bpy = bpy
        self.scene = scene
        self.spec = spec
        self.budget = budget
        self.objects: dict[str, Any] = {}
        self.materials: dict[str, Any] = {}
        self.skipped: list[tuple[str, str]] = []
        self.built = {"mesh": 0, "light": 0, "camera": 0, "empty": 0, "physics": 0}

    # -- helpers ------------------------------------------------------------
    def _clear(self) -> None:
        bpy = self.bpy
        for ob in list(self.scene.objects):
            try:
                bpy.data.objects.remove(ob, do_unlink=True)
            except Exception:  # noqa: BLE001
                pass
        for block in ("meshes", "materials", "lights", "cameras", "curves", "images", "node_groups"):
            coll = getattr(bpy.data, block, None)
            if coll is None:
                continue
            for item in list(coll):
                if item.users == 0:
                    try:
                        coll.remove(item)
                    except Exception:  # noqa: BLE001
                        pass
        try:
            bpy.ops.outliner.orphans_purge(do_recursive=True)
        except Exception:  # noqa: BLE001
            pass

    def _transform(self, ob, ob_spec) -> None:
        """Apply the authored *local* transform (Blender's own convention).

        Parents are wired after every object exists, so the world matrices the .blend produces are
        identical to :func:`kartik.animation.evaluate_transforms`, which composes parent @ local the
        same way. Anything animated is (re)written by :meth:`bake`.
        """
        ob.location = tuple(float(x) for x in ob_spec.location)
        if ob_spec.quaternion is not None:
            ob.rotation_mode = "QUATERNION"
            q = ob_spec.quaternion
            ob.rotation_quaternion = (float(q[3]), float(q[0]), float(q[1]), float(q[2]))
        else:
            ob.rotation_mode = "XYZ"
            ob.rotation_euler = tuple(float(x) for x in ob_spec.rotation_euler)
        ob.scale = tuple(float(x) for x in ob_spec.scale)

    def _link(self, ob, collection: str | None = None) -> None:
        self.scene.collection.objects.link(ob)
        if collection and collection != "Scene Collection":
            coll = self.bpy.data.collections.get(collection) or self.bpy.data.collections.new(collection)
            if coll.name not in [c.name for c in self.scene.collection.children]:
                self.scene.collection.children.link(coll)
            coll.objects.link(ob)

    # -- geometry -----------------------------------------------------------
    def _mesh_from_spec(self, ob_spec):
        """ObjectSpec -> bpy mesh, whether the geometry was baked or names a primitive.

        Both paths converge on :class:`kartik.scene.MeshSpec`, so a scene that was generated by the
        preview backend (or loaded from a .ksn1/.json blob with embedded vertices) compiles to the
        identical polygon soup Cycles will ray-trace.
        """
        bpy = self.bpy
        mesh = ob_spec.mesh
        if mesh is None or getattr(mesh, "verts", None) is None or not len(mesh.verts):
            from .. import geometry as GEO

            params = dict(ob_spec.params or {})
            params.update(ob_spec.shape or {})
            mesh = GEO.make_primitive(ob_spec.primitive or "cube", params)
        verts = [[float(c) for c in v] for v in np.asarray(mesh.verts, dtype=np.float64).tolist()]
        faces = self._face_list(np.asarray(mesh.faces).tolist()
                                if hasattr(mesh.faces, "tolist") else list(mesh.faces))
        me = bpy.data.meshes.new(ob_spec.name)
        me.from_pydata(verts, [], faces)
        me.update()
        if getattr(mesh, "smooth", True):
            for poly in me.polygons:
                poly.use_smooth = True
        uv = getattr(mesh, "uvs", None)
        if uv is not None and len(uv):
            try:
                layer = me.uv_layers.new(name="KAS_UV")
                arr = np.asarray(uv, dtype=np.float64).tolist()
                for loop in me.loops:
                    vi = loop.vertex_index
                    if vi < len(arr):
                        layer.data[loop.index].uv = (float(arr[vi][0]), float(arr[vi][1]))
            except Exception:  # noqa: BLE001 - UVs are a nicety, never fatal
                pass
        return me

    @staticmethod
    def _face_list(faces) -> list:
        """Accept padded (M,4) int32 with -1 sentinels, or a plain list of tuples."""
        arr = list(faces)
        if arr and hasattr(arr[0], "tolist"):
            out = []
            for row in arr:
                idx = [int(i) for i in row.tolist() if int(i) >= 0]
                if len(idx) >= 3:
                    out.append(idx)
            return out
        return [[int(i) for i in row if int(i) >= 0] for row in arr if len([i for i in row if int(i) >= 0]) >= 3]

    def build_mesh(self, ob_spec) -> Any:
        me = self._mesh_from_spec(ob_spec)
        ob = self.bpy.data.objects.new(ob_spec.name, me)
        self._link(ob, ob_spec.collection)
        self._transform(ob, ob_spec)
        ob.hide_render = bool(ob_spec.hide_render) or not bool(ob_spec.visible)
        slots = list(ob_spec.materials or []) or ([ob_spec.material] if ob_spec.material else [])
        for mname in slots:
            spec = self.spec.materials.get(mname)
            if spec is None:
                continue
            if spec.name not in self.materials:
                self.materials[spec.name] = _build_material(self.bpy, spec)
            me.materials.append(self.materials[spec.name])
        for mod in ob_spec.modifiers or []:
            self._modifier(ob, mod)
        self.built["mesh"] += 1
        return ob

    def _modifier(self, ob, mod: dict) -> None:
        kind = str(mod.get("type", "")).lower()
        table = {"subsurf": "SUBSURF", "subdivision": "SUBSURF", "bevel": "BEVEL",
                 "solidify": "SOLIDIFY", "mirror": "MIRROR", "array": "ARRAY",
                 "displace": "DISPLACE", "decimate": "DECIMATE", "remesh": "REMESH",
                 "triangulate": "TRIANGULATE", "smooth": "SMOOTH", "weld": "WELD",
                 "simple_deform": "SIMPLE_DEFORM", "curve": "CURVE", "screw": "SCREW",
                 "spin": "SPIN", "skin": "SKIN", "cast": "CAST", "uv_project": "UV_PROJECT"}
        btype = table.get(kind)
        if btype is None:
            self.skipped.append((ob.name, f"unknown modifier {kind!r}"))
            return
        m = ob.modifiers.new(name=f"kas_{kind}", type=btype)
        for key, value in (mod.get("params") or mod.get("settings") or {}).items():
            if hasattr(m, key):
                try:
                    setattr(m, key, value)
                except (TypeError, AttributeError, ValueError):
                    self.skipped.append((ob.name, f"modifier {kind}.{key} rejected {value!r}"))
        if btype == "SUBSURF":
            m.levels = int(mod.get("levels", getattr(m, "levels", 1)))
            m.render_levels = int(mod.get("render_levels", m.levels))

    def build_light(self, ob_spec) -> Any:
        from ..lights import normalize_light

        cfg = normalize_light(ob_spec.light or {})
        t = str(cfg.get("type", "point"))
        btype = _LIGHT_TYPES.get(t, "POINT")
        ld = self.bpy.data.lights.new(ob_spec.name, btype)
        ld.energy = float(cfg.get("energy", 100.0))
        _col = cfg.get("color", (1, 1, 1))
        if isinstance(_col, str):        # defensive: never lose a light to a colour format
            from .. import mathx as _mx
            _col = _mx.to_linear_rgb(_col)
        ld.color = tuple(float(c) for c in _col[:3])
        # ``normalize_light`` already stores canonical **radians** and stamps angle_units="rad", so
        # radians() again here made a spot authored at 80 deg render at 1.4 deg and turned the sun's
        # 0.526 deg soft-shadow angle into 0.009 deg (hard, strobe-like shadows).
        _units = str(cfg.get("angle_units", "rad")).lower()
        _to_rad = (lambda v: float(v)) if _units in ("rad", "radian", "radians") else math.radians
        if btype == "SUN":
            ld.angle = _to_rad(float(cfg.get("angle", math.radians(0.526))))
        elif btype == "AREA":
            shape = str(cfg.get("shape", "")).upper()
            if shape in ("DISK", "ELLIPSE", "RECTANGLE", "SQUARE"):
                ld.shape = "RECTANGLE" if shape in ("SQUARE", "RECTANGLE") else shape
            elif t in ("area_disk", "disk"):
                ld.shape = "DISK"
            ld.size = float(cfg.get("size", 1.0))
            if hasattr(ld, "size_y") and cfg.get("size_y"):
                ld.size_y = float(cfg["size_y"])
            if hasattr(ld, "spread") and cfg.get("spread") is not None:
                # the falloff cone was captured but never written back, so a captured area light came
                # out with Blender's default spread instead of the one the document described
                ld.spread = min(math.radians(90.0), max(math.radians(1.0), float(cfg["spread"])))
        elif btype == "SPOT":
            ld.spot_size = _to_rad(float(cfg.get("spot_size", math.radians(45.0))))
            ld.spot_blend = float(cfg.get("spot_blend", 0.15))
            ld.shadow_soft_size = float(cfg.get("radius", 0.05))
        else:
            ld.shadow_soft_size = float(cfg.get("radius", 0.1))
        if hasattr(ld, "use_shadow"):
            ld.use_shadow = bool(cfg.get("cast_shadow", True))
        ob = self.bpy.data.objects.new(ob_spec.name, ld)
        self._link(ob, ob_spec.collection)
        self._transform(ob, ob_spec)
        ob.hide_render = bool(ob_spec.hide_render) or not bool(ob_spec.visible)
        self.built["light"] += 1
        return ob

    def build_camera(self, ob_spec) -> Any:
        from ..camera import normalize_camera

        cfg = normalize_camera(dict(ob_spec.camera or {}))
        cd = self.bpy.data.cameras.new(ob_spec.name)
        cd.lens = float(cfg["lens"])
        cd.sensor_width = float(cfg["sensor_width"])
        cd.sensor_fit = "AUTO"
        cd.clip_start = float(cfg["clip_start"])
        cd.clip_end = float(cfg["clip_end"])
        cd.shift_x = float(cfg["shift_x"])
        cd.shift_y = float(cfg["shift_y"])
        if cfg.get("orthographic"):
            cd.type = "ORTHO"
            cd.ortho_scale = float(cfg["ortho_scale"])
        if cfg.get("dof_enabled"):
            cd.dof.use_dof = True
            cd.dof.aperture_fstop = float(cfg["aperture_fstop"])
            cd.dof.aperture_blades = int(max(3, min(64, cfg.get("dof_rotation", 5) or 5)))
            fo = cfg.get("focus_object")
            if isinstance(fo, str) and fo in self.objects:
                cd.dof.focus_object = self.objects[fo]
            elif fo in (None, False):
                cd.dof.focus_object = None
                fd = cfg.get("focus_distance")
                cd.dof.focus_distance = float(fd) if fd else 5.0
        ob = self.bpy.data.objects.new(ob_spec.name, cd)
        self._link(ob, ob_spec.collection)
        self._transform(ob, ob_spec)
        ob.hide_render = bool(ob_spec.hide_render)
        self.built["camera"] += 1
        return ob

    # -- animation ----------------------------------------------------------
    def bake(self, transforms_by_frame: dict) -> None:
        """Write real f-curves for everything that moves, so the .blend animates on its own.

        Baking (rather than re-implementing each channel) is deliberate:
        :func:`kartik.animation.evaluate_transforms` is the single authority on where an object is
        at frame N -- it already handles f-curves, easing, extrapolation, drivers, parenting and the
        16 cinematic camera moves. If Cycles instead relied on Blender's own interpretation of the
        same data, the final render and the KAS preview/agent loop could drift apart by a sub-frame
        offset and nobody would notice until the video was cut.
        """
        from ..animation import evaluate_scene_values

        if not transforms_by_frame:
            return
        frames = sorted(transforms_by_frame)
        for ob_spec in self.spec.objects:
            ob = self.objects.get(ob_spec.name)
            if ob is None:
                continue
            animated = bool(ob_spec.fcurves) or (ob_spec.kind == "camera"
                                                 and (ob_spec.camera or {}).get("move", "static") != "static")
            if not animated:
                continue
            base = {
                "location": tuple(float(x) for x in ob_spec.location),
                "rotation_euler": tuple(float(x) for x in ob_spec.rotation_euler),
                "scale": tuple(float(x) for x in ob_spec.scale),
            }
            static_quat = ob_spec.quaternion
            for f in frames:
                world = transforms_by_frame[f].get(ob_spec.name)
                if world is None:
                    continue
                loc, scl, eul = _decompose(world)
                ob.location = loc
                if static_quat is None:
                    ob.rotation_mode = "XYZ"
                    ob.rotation_euler = eul
                ob.scale = scl
                try:
                    ob.keyframe_insert("location", frame=f)
                    if static_quat is None:
                        ob.keyframe_insert("rotation_euler", frame=f)
                    ob.keyframe_insert("scale", frame=f)
                except (AttributeError, TypeError):
                    pass
            self._bake_datablocks(ob, ob_spec, transforms_by_frame, frames, evaluate_scene_values)

    def _bake_datablocks(self, ob, ob_spec, transforms_by_frame, frames, value_fn) -> None:
        """Lens / light-energy / material-value channels, which live on the datablock."""
        for f in frames:
            values = self._values.get(f) or {}
            per_obj = values.get(ob_spec.name, {})
            for prop, value in per_obj.items():
                head = prop.split("[", 1)[0].split(".")[0]
                target = ob.data if hasattr(ob.data, head) else ob
                if not hasattr(target, head):
                    continue
                try:
                    setattr(target, head, value)
                    target.keyframe_insert(head, frame=f)
                except (AttributeError, TypeError, IndexError, ValueError):
                    continue

    # -- physics ------------------------------------------------------------
    def physics(self, ob, ob_spec) -> None:
        cfg = ob_spec.physics or {}
        kind = str(cfg.get("type", "")).lower()
        if not kind:
            return
        bpy = self.bpy
        try:
            if kind in ("rigid_body", "rigidbody", "rigid", "drop"):
                bpy.context.view_layer.objects.active = ob
                ob.select_set(True)
                bpy.ops.rigidbody.object_add(type=str(cfg.get("body", "ACTIVE")).upper())
                rb = ob.rigid_body
                rb.mass = float(cfg.get("mass", 1.0))
                rb.friction = float(cfg.get("friction", 0.5))
                rb.restitution = float(cfg.get("bounce", cfg.get("restitution", 0.2)))
                rb.use_margin = bool(cfg.get("margin"))
                rb.collision_margin = float(cfg.get("margin", 0.001))
                ob.select_set(False)
                self.built["physics"] += 1
            elif kind in ("collision", "static"):
                bpy.context.view_layer.objects.active = ob
                ob.select_set(True)
                bpy.ops.rigidbody.collision_add()
                ob.select_set(False)
                self.built["physics"] += 1
            elif kind in ("cloth", "fabric"):
                m = ob.modifiers.new("kas_cloth", type="CLOTH")
                settings = m.settings
                settings.quality = int(cfg.get("quality", 5))
                if hasattr(settings, "mass"):
                    settings.mass = float(cfg.get("mass", 0.3))
                if cfg.get("tension_stiffness"):
                    settings.tension_stiffness = float(cfg["tension_stiffness"])
                self.built["physics"] += 1
        except Exception as exc:  # noqa: BLE001 - physics needs a proper context; never fatal
            self.skipped.append((ob.name, f"physics {kind}: {exc}"))

    # -- run ----------------------------------------------------------------
    def run(self) -> dict:
        from ..animation import evaluate_transforms

        bpy = self.bpy
        self._clear()
        for spec in self.spec.materials.values():
            self.materials[spec.name] = _build_material(bpy, spec)

        # frame range to bake: capped so a 10k-frame production still compiles quickly; the
        # pipeline re-renders from the spec, so coarse baking only affects the standalone .blend.
        start, end = int(self.spec.frame_start), int(self.spec.frame_end)
        span = max(1, end - start + 1)
        step = max(1, span // 900)
        self.frames = list(range(start, end + 1, step))
        if self.frames[-1] != end:
            self.frames.append(end)
        self.transforms = {f: evaluate_transforms(self.spec, float(f)) for f in self.frames}
        self._values = {f: _scene_values(self.spec, float(f)) for f in self.frames} if span > 1 else {}

        for ob_spec in self.spec.objects:
            try:
                if ob_spec.kind == "camera":
                    ob = self.build_camera(ob_spec)
                elif ob_spec.kind == "light":
                    ob = self.build_light(ob_spec)
                elif ob_spec.kind in ("curve", "metaball", "volume", "mesh"):
                    ob = self.build_mesh(ob_spec)
                else:
                    ob = bpy.data.objects.new(ob_spec.name, None)
                    self._link(ob, ob_spec.collection)
                    self._transform(ob, ob_spec)
                    self.built["empty"] += 1
                self.objects[ob_spec.name] = ob
            except KartikError as exc:
                self.skipped.append((ob_spec.name, str(exc)))
                continue
            except Exception as exc:  # noqa: BLE001 - one bad object must not kill the build
                self.skipped.append((ob_spec.name, f"{type(exc).__name__}: {exc}"))
                continue

        # relationships need all objects present
        for ob_spec in self.spec.objects:
            ob = self.objects.get(ob_spec.name)
            if ob is None:
                continue
            parent = self.objects.get(ob_spec.parent) if ob_spec.parent else None
            if parent is not None and parent is not ob:
                ob.parent = parent
                try:
                    ob.matrix_parent_inverse = parent.matrix_world.inverted()
                except Exception:  # noqa: BLE001
                    pass
            for con in ob_spec.constraints or []:
                self._constraint(ob, con)
            self.physics(ob, ob_spec)
        self.bake(self.transforms)
        self._world()
        self._render_settings()
        try:
            self.bpy.context.view_layer.update()
        except Exception:  # noqa: BLE001
            pass
        return self.built | {"skipped": self.skipped, "objects": len(self.objects)}

    def _constraint(self, ob, con: dict) -> None:
        kind = str(con.get("type", "")).lower()
        table = {"track_to": "TRACK_TO", "damped_track": "DAMPED_TRACK",
                 "copy_location": "COPY_LOCATION", "copy_loc": "COPY_LOCATION",
                 "copy_rotation": "COPY_ROTATION", "copy_rot": "COPY_ROTATION",
                 "limit_loc": "LIMIT_LOCATION", "child_of": "CHILD_OF"}
        btype = table.get(kind)
        if btype is None:
            return
        c = ob.constraints.new(type=btype)
        target = con.get("target")
        if isinstance(target, str):
            c.target = self.objects.get(target)
        if btype == "TRACK_TO":
            c.track_axis = str(con.get("track_axis", "TRACK_NEGATIVE_Z"))
            c.up_axis = str(con.get("up_axis", "UP_Y"))

    def _world(self) -> None:
        w = self.spec.world
        bpy = self.bpy
        world = bpy.data.worlds.get("KAS_World") or bpy.data.worlds.new("KAS_World")
        self.scene.world = world
        world.use_nodes = True
        nt = world.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputWorld")
        out.location = (800, 0)
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.location = (560, 0)
        color = [float(c) for c in w.color][:3]
        bg.inputs["Color"].default_value = (*color, 1.0)
        bg.inputs["Strength"].default_value = float(w.strength)
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

        env_socket = None
        if w.hdri:
            path = os.fspath(w.hdri)
            if os.path.exists(path):
                img = bpy.data.images.load(path, check_existing=True)
                env = nt.nodes.new("ShaderNodeTexEnvironment")
                env.image = img
                env.location = (120, 260)
                if w.hdri_rotation and any(abs(float(x)) > 1e-6 for x in w.hdri_rotation):
                    coord = nt.nodes.new("ShaderNodeTexCoord")
                    mapping = nt.nodes.new("ShaderNodeMapping")
                    nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
                    mapping.inputs["Rotation"].default_value = tuple(math.radians(float(x)) for x in w.hdri_rotation)
                    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
                env_socket = env.outputs["Color"]
        if env_socket is None and w.sky:
            st = nt.nodes.new("ShaderNodeTexSky")
            st.location = (120, 260)
            kind = str(w.sky.get("type", "NISHITA")).upper()
            try:
                st.sky_type = "NISHITA" if kind in ("NISHITA", "HOSBAK", "ATMOSPHERIC") else kind
            except TypeError:
                pass
            s = w.sky
            if kind == "PREETHAM":
                _set(st, "Sun Elevation", math.radians(float(s.get("sun_elevation", 18.0))))
                _set(st, "Sun Rotation", math.radians(float(s.get("sun_rotation", 45.0))))
                _set(st, "Air Density", float(s.get("air_density", 1.0)))
                _set(st, "Dust Density", float(s.get("dust_density", 1.0)))
            else:
                _set(st, "sun_elevation", math.radians(float(s.get("sun_elevation", 18.0))))
                _set(st, "Sun Elevation", math.radians(float(s.get("sun_elevation", 18.0))))
                _set(st, "Sun Rotation", math.radians(float(s.get("sun_rotation", 45.0))))
                _set(st, "Sun Intensity", float(s.get("sun_intensity", 1.0)))
                _set(st, "Air Density", float(s.get("air_density", 1.0)))
                _set(st, "Dust Density", float(s.get("dust_density", 1.0)))
                _set(st, "Ozone Density", float(s.get("ozone_density", 1.0)))
                _set(st, "Altitude", float(s.get("altitude", 0.0)))
                try:
                    st.sun_disc = bool(s.get("sun_disc", True))
                    st.sun_disc_size = math.radians(float(s.get("sun_size", 0.526)))
                except (AttributeError, TypeError):
                    pass
            env_socket = st.outputs["Color"]
        if env_socket is not None:
            if w.background_blur:
                blur = nt.nodes.new("ShaderNodeMixRGB")
                blur.blend_type = "MIX"
                blur.inputs["Fac"].default_value = min(1.0, float(w.background_blur))
                nt.links.new(env_socket, blur.inputs["Color1"])
                nt.links.new(env_socket, blur.inputs["Color2"])
                nt.links.new(blur.outputs["Color"], bg.inputs["Color"])
            else:
                nt.links.new(env_socket, bg.inputs["Color"])

        if w.volume:
            vol = nt.nodes.new("ShaderNodeVolumePrincipled")
            vol.location = (560, -260)
            vol.inputs["Density"].default_value = float(w.volume.get("density", 0.02))
            vol.inputs["Anisotropy"].default_value = float(w.volume.get("anisotropy", 0.0))
            vcol = [float(c) for c in w.volume.get("color", (1, 1, 1))]
            vol.inputs["Color"].default_value = (*vcol[:3], 1.0)
            nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])

    def _render_settings(self, overrides: dict | None = None) -> dict:
        return render_settings_for(self.bpy, self.scene, self.spec, self.budget, overrides)


def _split_path(path: str) -> tuple[str, int | None]:
    """``location[0]`` -> ('location', 0); ``rotation_euler`` -> ('rotation_euler', None)."""
    if "[" in path and path.endswith("]"):
        head, tail = path[:-1].split("[", 1)
        try:
            return head, int(tail)
        except ValueError:
            return head, None
    comps = path.split(".")
    if len(comps) > 1 and comps[-1].isdigit():
        return ".".join(comps[:-1]), int(comps[-1])
    return path, None


def _rna_path(path: str) -> str:
    head, index = _split_path(path)
    return f"{head}[{index}]" if index is not None else head


def _path_exists(ob, prop: str, index: int | None) -> bool:
    if "." in prop:
        head, tail = prop.split(".", 1)
        sub = getattr(ob, head, None)
        return sub is not None and hasattr(sub, tail)
    if not hasattr(ob, prop):
        return False
    if index is None:
        return True
    try:
        seq = getattr(ob, prop)
        return 0 <= int(index) < len(seq)
    except TypeError:
        return False


def _key_interpolation(fc, key) -> str:
    return getattr(key, "interpolation", None) or getattr(fc, "extrapolation", "hold")


def _interp(kind: str) -> str:
    return {"bezier": "BEZIER", "linear": "LINEAR", "constant": "CONSTANT", "hold": "CONSTANT"}.get(
        str(kind).lower(), "BEZIER")


# --------------------------------------------------------------------------- render settings


def render_settings_for(bpy, scene, spec, budget=None, overrides: dict | None = None) -> dict:
    """Push SceneSpec.render (+ the memory plan) onto the bpy scene. Returns what was applied.

    ``overrides`` lets a single frame request change samples/resolution without editing the spec --
    used by the pipeline for previews, thumbnails and progressive refinement.
    """
    r = spec.render
    plan = None
    if budget is not None:
        from ..memory import plan as memory_plan

        try:
            plan = memory_plan(spec, budget)
        except KartikError:
            plan = None
    overrides = dict(overrides or {})
    ov = overrides.get("render", overrides)

    engine = ENGINE_MAP.get(str(ov.get("engine", r.engine)).lower(), "CYCLES")
    if engine in GL_ENGINES and not _gl_context_ok(bpy):
        applied_engine_note = (f"{engine} needs a GL context; none is available in this headless "
                               f"session, rendering with CYCLES instead")
        engine = "CYCLES"
    else:
        applied_engine_note = ""
    try:
        scene.render.engine = engine
    except TypeError:
        engine = "CYCLES"
        scene.render.engine = engine

    res = ov.get("resolution", r.resolution)
    scene.render.resolution_x = int(res[0])
    scene.render.resolution_y = int(res[1])
    # An explicit request from the caller outranks the plan. The pipeline already turns the plan's
    # pixel cap into a width/height (and a percentage) before it gets here; re-deriving a percentage
    # from the same cap in the backend applied it *twice*, so a 3840x2160 frame asked for at 700 MB
    # came out at 1633x918 instead of the 2189x1231 the job reported. Two owners of one decision is
    # also how a film ends up with frames at nine different sizes.
    explicit_geo = bool(ov.get("resolution") or ov.get("percentage")
                        or ov.get("width") or ov.get("height"))
    if plan is not None and getattr(r, "auto_resolution", False) and not explicit_geo:
        want = int(scene.render.resolution_x) * int(scene.render.resolution_y)
        allowed = int(plan.get("pixels", want) or want)
        auto_pct = 100 if allowed >= want else max(10, int(round(100.0 * math.sqrt(allowed / max(want, 1)))))
    else:
        auto_pct = int(r.percentage)
    pct = int(ov.get("percentage", auto_pct))
    scene.render.resolution_percentage = max(1, min(100, pct))
    scene.render.fps = int(ov.get("fps", r.fps))
    scene.frame_start = int(ov.get("frame_start", r.frame_start if r.frame_start else spec.frame_start))
    scene.frame_end = int(ov.get("frame_end", r.frame_end if r.frame_end else spec.frame_end))
    scene.render.filepath = str(ov.get("filepath", r.filepath))
    scene.render.film_transparent = bool(ov.get("film_transparent", r.film_transparent))
    scene.render.use_persistent_data = bool(plan["persistent_data"]) if plan else bool(r.persistent_data)
    scene.render.use_motion_blur = bool(ov.get("use_motion_blur", r.use_motion_blur))
    scene.render.motion_blur_shutter = float(ov.get("shutter", r.shutter))

    fmt = str(ov.get("format", r.format)).upper()
    image_formats = {"PNG": "PNG", "JPEG": "JPEG", "JPG": "JPEG", "BMP": "BMP", "TGA": "TGA",
                     "WEBP": "WEBP", "OPEN_EXR": "OPEN_EXR", "OPEN_EXR_MULTILAYER": "OPEN_EXR_MULTILAYER"}
    if fmt in image_formats:
        try:
            scene.render.image_settings.file_format = image_formats[fmt]
            scene.render.image_settings.color_mode = "RGBA" if scene.render.film_transparent else "RGB"
            scene.render.image_settings.color_depth = str(ov.get("color_depth", "8"))
            if fmt == "JPEG":
                scene.render.image_settings.quality = float(ov.get("quality", r.quality))
            elif fmt.startswith("OPEN_EXR"):
                scene.render.image_settings.color_depth = "16"
                try:
                    scene.render.image_settings.compression = str(ov.get("exr_compression", "DWAA"))
                except TypeError:
                    pass
        except (TypeError, AttributeError):
            pass

    view = str(ov.get("color_management", r.color_management))
    try:
        scene.view_settings.view_transform = view
    except TypeError:
        try:
            scene.view_settings.view_transform = "AgX"
        except TypeError:
            pass
    try:
        scene.view_settings.look = str(ov.get("look", r.look))
    except (TypeError, AttributeError):
        pass
    scene.view_settings.exposure = float(ov.get("exposure", r.exposure))
    try:
        scene.view_settings.gamma = float(ov.get("gamma", r.gamma))
    except (TypeError, AttributeError):
        pass

    applied = {"engine": engine, "resolution": [scene.render.resolution_x, scene.render.resolution_y],
               "requested_engine": str(ov.get("engine", r.engine)).upper(),
               "engine_note": applied_engine_note,
               "percentage": scene.render.resolution_percentage, "fps": scene.render.fps,
               "frames": [scene.frame_start, scene.frame_end], "view_transform": view}

    if engine == "CYCLES":
        cs = scene.cycles
        cs.samples = int(ov.get("samples", plan["samples"] if plan else r.samples))
        cs.use_adaptive_sampling = bool(ov.get("adaptive", r.adaptive_sampling))
        cs.adaptive_threshold = float(ov.get("adaptive_threshold", r.adaptive_threshold))
        cs.use_denoising = bool(ov.get("denoise", r.denoise))
        device = str(ov.get("device", r.device)).lower()
        cs.device = "GPU" if device in ("gpu", "cuda", "optix", "hip", "metal", "oneapi") else "CPU"
        if device == "auto":
            cs.device = "GPU" if _has_gpu(bpy) else "CPU"
        _configure_devices(bpy, cs, device, overrides)
        cs.max_bounces = int(r.max_bounces)
        cs.diffuse_bounces = int(r.diffuse_bounces)
        cs.glossy_bounces = int(r.glossy_bounces)
        cs.transmission_bounces = int(r.transmission_bounces)
        cs.volume_bounces = int(r.volume_bounces)
        cs.caustics_reflective = cs.caustics_refractive = bool(r.caustics)
        cs.blur_glossy = float(ov.get("blur_glossy", 0.6))
        if r.clamp_indirect:
            cs.sample_clamp_indirect = float(r.clamp_indirect)
        cd = float(ov.get("clamp_direct", r.clamp_direct))
        if cd:
            cs.sample_clamp_direct = cd
        # ---- deadline controls -------------------------------------------------
        # A production render needs a *bounded* frame time, not a fixed sample
        # count: with time_limit Cycles stops early and the denoiser finishes the
        # frame, which turns "will this ever finish" into a known quantity.
        tl = float(ov.get("max_duration", r.max_duration))
        if tl > 0:
            cs.time_limit = tl
        try:
            cs.min_samples = int(ov.get("min_samples", max(4, int(cs.samples * 0.25))))
        except (TypeError, AttributeError):
            pass
        try:
            cs.use_light_tree = bool(ov.get("light_tree", True))
            cs.light_sampling_threshold = float(ov.get("light_threshold", 0.01))
        except (TypeError, AttributeError):
            pass
        try:
            cs.use_fast_gi = bool(ov.get("fast_gi", False))
            cs.use_camera_cull = bool(ov.get("camera_cull", True))
            cs.use_lazy_brick_loading = True
        except (TypeError, AttributeError):
            pass
        try:
            name = str(ov.get("denoiser", plan["denoiser"] if plan else r.denoiser)).upper()
            cs.denoiser = "OPTIX" if name == "OPTIX" and cs.device == "GPU" else "OPENIMAGEDENOISE"
        except TypeError:
            cs.denoiser = "OPENIMAGEDENOISE"
        if int(r.threads):
            cs.threads = int(r.threads)
        if plan:
            from ..memory import blender_memory_args

            args = blender_memory_args(plan)
            tile = int(args.get("render.tile_size", 0) or 0)
            if tile >= 64:
                try:
                    scene.render.tile_x = scene.render.tile_y = tile
                except (TypeError, AttributeError):
                    pass
            threads = int(args.get("render.threads", 0) or 0)
            if threads:
                try:
                    scene.render.threads_mode = args.get("render.threads_mode", "AUTO")
                    scene.render.threads = threads
                except (TypeError, AttributeError):
                    pass
            simplify = float(args.get("render.simplify_factor", 1.0) or 1.0)
            if simplify < 1.0:
                try:
                    scene.render.use_simplify = True
                    scene.render.simplify_subdivision_render = max(0, int(2 * simplify))
                except (TypeError, AttributeError):
                    pass
            limit = int(args.get("cycles.texture_limit", 0) or 0)
            if limit:
                try:
                    bpy.context.preferences.addons["cycles"].preferences.texture_limit = limit
                except (TypeError, AttributeError, LookupError):
                    pass
            applied["tile"] = tile
            applied["simplify"] = simplify
        applied.update({
        "device": cs.device, "samples": cs.samples, "denoiser": cs.denoiser,
        "time_limit": float(getattr(cs, "time_limit", 0.0)),
        "min_samples": int(getattr(cs, "min_samples", 1)),
            "adaptive": cs.use_adaptive_sampling,
            "persistent_data": scene.render.use_persistent_data,
            "budget": plan,
        })
    elif engine == "BLENDER_EEVEE_NEXT":
        ee = getattr(scene, "eevee", None)
        if ee is not None:
            try:
                ee.taa_render_samples = int(ov.get("samples", r.samples))
                ee.use_raytracing = bool(ov.get("raytracing", True))
                ee.use_gtao = bool(ov.get("gtao", True))
                ee.bloom_quality = "HIGH"
            except (AttributeError, TypeError):
                pass
        applied["samples"] = int(ov.get("samples", r.samples))
    if scene.camera is None:
        scene.camera = next((o for o in scene.objects if o.type == "CAMERA"), None)
    return applied


_gl_ok: bool | None = None


def _gl_context_ok(bpy) -> bool:
    """Whether GL-backed engines (Workbench/EEVEE) can run here.

    Probed once, in a subprocess: without a context Blender terminates the process via exit(), so
    testing it in-process would take the API server down with it.
    """
    global _gl_ok
    if _gl_ok is not None:
        return _gl_ok
    import subprocess
    import sys as _sys

    probe = (
        "import sys,os;"
        "sys.path.insert(0,os.getcwd());"
        "from kartik.bootstrap import load_bpy;"
        "bpy=load_bpy();"
        "sc=bpy.context.scene;"
        "sc.render.engine='BLENDER_WORKBENCH';"
        "sc.render.resolution_x=32;sc.render.resolution_y=32;"
        "sc.render.image_settings.file_format='PNG';"
        "sc.render.filepath=os.path.join(os.environ.get('KAS_TMP','/tmp'),'kas_gl_probe');"
        "bpy.ops.render.render(write_still=True);"
        "print('GL_OK')"
    )
    try:
        r = subprocess.run([_sys.executable, "-c", probe], capture_output=True, text=True,
                           timeout=180, cwd=os.getcwd(), env={**os.environ, "KAS_TMP": "/tmp"})
        _gl_ok = r.returncode == 0 and "GL_OK" in r.stdout
    except Exception:  # noqa: BLE001
        _gl_ok = False
    return _gl_ok


def _has_gpu(bpy) -> bool:
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.refresh_devices()
        return any(d.device_type != "CPU" for d in prefs.devices)
    except Exception:  # noqa: BLE001
        return False


def _configure_devices(bpy, cs, device: str, opts: dict) -> None:
    """Enable GPU compute when the requested device exists; otherwise fall back to CPU."""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except LookupError:
        return
    if str(device).lower() not in ("gpu", "cuda", "optix", "hip", "metal", "oneapi"):
        try:
            prefs.compute_device_type = "NONE"
            prefs.refresh_devices()
            for d in prefs.devices:
                d.use = d.device_type == "CPU"
        except (TypeError, AttributeError):
            pass
        return
    wanted = {"cuda": ("OPTIX", "CUDA"), "optix": ("OPTIX", "CUDA"),
              "hip": ("HIP",), "metal": ("METAL",), "oneapi": ("ONEAPI",),
              "gpu": ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI", "VULKAN")}.get(
        str(device).lower(), ("OPTIX", "CUDA"))
    for ctype in wanted:
        try:
            prefs.compute_device_type = ctype
            prefs.refresh_devices()
            if any(d.device_type != "CPU" for d in prefs.devices):
                for d in prefs.devices:
                    d.use = True
                cs.device = "GPU"
                opts["gpu_backend"] = ctype
                return
        except (TypeError, AttributeError):
            continue
    cs.device = "CPU"  # requested GPU but none enumerable: degrade, do not fail


def compile_scene(spec, *, budget=None, reuse_scene: bool = True, overrides: dict | None = None) -> Any:
    """Build the bpy scene for ``spec`` and return it. Idempotent per scene signature."""
    bpy = load_bpy()
    from ..scene import SceneSpec

    if not isinstance(spec, SceneSpec):
        raise BackendError("compile_scene() expects a SceneSpec")
    scene = bpy.context.scene if reuse_scene else bpy.data.scenes.new("KAS_" + spec.name[:32])
    c = _Compiler(bpy, scene, spec, budget=budget)
    built = c.run()
    scene["kas_signature"] = str(spec.signature())
    scene["kas_objects"] = built["objects"]
    scene["kas_skipped"] = [f"{n}: {e}" for n, e in built["skipped"]]
    if overrides:
        render_settings_for(bpy, scene, spec, budget, overrides)
    if spec.camera and spec.camera in c.objects:
        scene.camera = c.objects[spec.camera]
    return scene


def write_blend(spec, path: str | Path, *, budget=None) -> Path:
    """Persist the compiled production as a .blend openable in the Blender UI."""
    bpy = load_bpy()
    compile_scene(spec, budget=budget)
    out = _blend_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    return out


# --------------------------------------------------------------------------- backend


class BlenderBackend(Backend):
    """Real Blender render backend (Cycles / EEVEE / Workbench)."""

    name = "blender"
    photoreal = True
    needs_engine = True
    supports_passes = ("depth", "normal", "uv", "ao", "object_index", "material_index",
                       "cryptomatte", "emission", "diffirect", "glossy")
    supports_animation = True

    def __init__(self, opts: dict | None = None, engine: str | None = None):
        super().__init__(opts)
        #: engine requested through get_backend("cycles"|"eevee"|"workbench"); acts as the default
        #: override so an agent can ask for an engine without editing the scene document.
        self.engine = (engine or "").lower() or None
        self.bpy = load_bpy()
        self._signature: str | None = None
        self._scene = None
        self._spec = None
        self._budget = opts.get("budget") if isinstance((opts or {}).get("budget"), dict) else None
        if self._budget is not None:
            from ..memory import Budget

            self._budget = Budget(**{k: v for k, v in self._budget.items()
                                     if k in ("ram_mb", "vram_mb", "margin")})

    # -- capability ---------------------------------------------------------
    def available(self) -> tuple[bool, str]:
        try:
            load_bpy()
            return True, ""
        except KartikError as exc:
            return False, str(exc)

    def capabilities(self) -> dict:
        bpy = self.bpy
        scene = bpy.context.scene
        views = available_view_transforms(bpy, scene)
        devices = []
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.refresh_devices()
            devices = [{"name": d.name, "type": d.device_type} for d in prefs.devices]
        except Exception:  # noqa: BLE001
            pass
        return {
            **super().capabilities(),
            "blender_version": bpy.app.version_string,
            "build": _text(getattr(bpy.app, "build_hash", "")),
            "build_date": _text(getattr(bpy.app, "build_date", "")),
            "engines": sorted(set(ENGINE_MAP.values())),
            "view_transforms": views,
            "devices": devices,
            "gpu": any(d["type"] != "CPU" for d in devices),
            "video": True,
            "physics": ("rigid_body", "cloth"),
        }

    def supports(self, feature: str) -> bool:
        return feature in {"stills", "animation", "video", "denoise", "dof", "motion_blur",
                           "physics", "procedural_materials", "hdr_world", "sky_texture",
                           "blend_export", "passes", "volumes", "constraints", "modifiers"}

    # -- build --------------------------------------------------------------
    def _skip_report(self) -> list:
        return _skipped(self._scene)

    @property
    def engine_note(self) -> str:
        """Non-empty when a GL engine had to be substituted for CYCLES in this session.

        ``render_settings_for`` already computes this note and put it in a dict nobody read, so an
        EEVEE/Workbench request silently came out as a Cycles render. The pipeline surfaces it as a
        warning instead.
        """
        requested = str(getattr(getattr(self, "_spec", None), "render", None) and self._spec.render.engine
                        or self.engine or "").lower()
        if ENGINE_MAP.get(requested) not in GL_ENGINES:
            return ""
        if _gl_context_ok(self.bpy):
            return ""
        return (f"{requested} needs a working GL context, which this headless session does not have; "
                f"rendering with cycles instead")

    def build(self, scene_spec, *, force: bool = False) -> dict:
        spec = scene_spec
        sig = spec.signature()
        if not force and self._scene is not None and self._signature == sig:
            return {"cached": True, "signature": sig[:12], "objects": len(self._scene.objects)}
        self._scene = compile_scene(spec, budget=self._budget)
        self._signature = sig
        self._spec = spec
        return {"cached": False, "signature": sig[:12], "objects": len(spec.objects),
                "skipped": _skipped(self._scene)}

    def _ensure(self, req: FrameRequest):
        spec = req.scene
        sig = spec.signature()
        if self._scene is None or self._signature != sig:
            self.build(spec)
        return self._scene

    # -- frames -------------------------------------------------------------
    def render_still(self, req: FrameRequest) -> FrameResult:
        bpy = self.bpy
        timer = Timer()
        timer.__enter__()
        scene = self._ensure(req)
        overrides = _overrides(req, self.engine)
        applied = render_settings_for(bpy, scene, req.scene, self._budget, overrides)
        note = _apply_camera(bpy, scene, req.camera or getattr(req.scene, "camera", None))
        if note and note != req.camera:
            self._camera_note = note
        _enable_passes(scene, req.passes)
        scene.cycles.seed = int(req.seed) if req.seed else 0 if hasattr(scene, "cycles") else 0
        frame = int(req.frame or scene.frame_start)
        scene.frame_set(frame)
        out = Path(req.out_path or f"out/frame_{frame:04d}.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(out.with_suffix(""))
        watcher = _ProgressWatcher(bpy, req.progress) if req.progress else None
        if watcher:
            watcher.install()
            watcher.estimate_from(int(req.width or 0), int(req.height or 0), int(req.samples or 1))
        try:
            bpy.ops.render.render(write_still=True)
        finally:
            watcher.remove() if watcher else None
        timer.__exit__(None, None, None)
        path = str(out) if out.exists() else _find_output(out)
        res = FrameResult(frame=frame, path=path, width=applied["resolution"][0],
                          height=applied["resolution"][1], seconds=round(timer.elapsed, 3),
                          backend=self.name, engine=str(applied.get("engine", "")).lower(),
                          samples=applied.get("samples", 0),
                          image=_load_linear(path) if req.keep_image else None,
                          peak_rss_mb=_rss_mb(),
                          warnings=_skipped(scene))
        budget = applied.get("budget") or {}
        res.engine_mem_mb = float(budget.get("estimated_peak_mb", 0.0) or 0.0)
        if req.passes:
            res.passes = _read_passes(path, req.passes)
        return res

    def render_frames(self, reqs: Iterable[FrameRequest]) -> Iterable[FrameResult]:
        """Render a frame range, honouring the memory plan's chunk size and recycling the engine."""
        bpy = self.bpy
        reqs = list(reqs)
        if not reqs:
            return []
        scene = self._ensure(reqs[0])
        applied = render_settings_for(bpy, scene, reqs[0].scene, self._budget, _overrides(reqs[0], self.engine))
        _enable_passes(scene, reqs[0].passes)
        chunk = int((applied.get("budget") or {}).get("chunk_frames", 32) or 32)
        out = []
        for index, req in enumerate(reqs):
            frame = int(req.frame)
            scene.frame_set(frame)
            target = Path(req.out_path or f"out/frame_{frame:04d}.png")
            target.parent.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(target.with_suffix(""))
            t = time.time()
            bpy.ops.render.render(write_still=True)
            res = FrameResult(frame=frame, path=str(target) if target.exists() else _find_output(target),
                              width=applied["resolution"][0], height=applied["resolution"][1],
                              seconds=round(time.time() - t, 3), backend=self.name,
                              engine=str(applied.get("engine", "")).lower(),
                              samples=applied.get("samples", 0),
                              image=_load_linear(str(target)) if req.keep_image else None,
                              peak_rss_mb=_rss_mb())
            out.append(res)
            if req.progress:
                req.progress({"type": "frame", "frame": frame, "index": index, "total": len(reqs),
                              "seconds": res.seconds, "path": res.path})
            if index and index % chunk == 0:
                _recycle(bpy)
        return out

    def render_animation(self, spec, *, out_dir: str | Path = "out", frames=None, on_frame=None,
                         overrides: dict | None = None) -> dict:
        """Render the whole frame range and report per-frame statistics for the video encoder."""
        bpy = self.bpy
        # Re-ingesting a scene is the single most expensive thing the engine does on a city-scale
        # document (~220 s for 1053 towers), and an animation render used to pay it on entry
        # whether or not the scene had changed. Reuse the compiled scene when the signature
        # matches, exactly as the still path does.
        if self._scene is None or self._signature != spec.signature():
            self.build(spec)
        scene = self._scene
        applied = render_settings_for(bpy, scene, spec, self._budget, overrides or {})
        frames = list(frames if frames is not None else range(scene.frame_start, scene.frame_end + 1))
        directory = Path(out_dir)
        directory.mkdir(parents=True, exist_ok=True)
        ext = str(overrides or {}).lower()
        suffix = {1: ".png", "png": ".png", "jpeg": ".jpg", "jpg": ".jpg",
                  "open_exr": ".exr", "open_exr_multilayer": ".exr"}.get(
            str(scene.render.image_settings.file_format).lower(), ".png")
        results = []
        total = 0.0
        for i, f in enumerate(frames):
            _apply_camera(bpy, scene, (overrides or {}).get("camera") or spec.camera)
            scene.frame_set(int(f))
            target = directory / f"frame_{int(f):04d}{suffix}"
            scene.render.filepath = str(target.with_suffix(""))
            t = time.time()
            bpy.ops.render.render(write_still=True)
            dt = time.time() - t
            total += dt
            results.append({"frame": int(f), "path": str(target), "seconds": round(dt, 3),
                            "rss_mb": _rss_mb()})
            if on_frame:
                on_frame(results[-1])
        return {"frames": results, "count": len(results), "seconds": round(total, 3),
                "fps": scene.render.fps, "resolution": applied["resolution"],
                "mean_seconds": round(total / max(1, len(results)), 3),
                "engine": applied["engine"], "samples": applied.get("samples")}

    def preview(self, req: FrameRequest) -> FrameResult:
        low = dict(req.settings if hasattr(req, "settings") else {})
        low.update({"samples": min(int(req.samples or 16), 16), "percentage": 50})
        req2 = FrameRequest(scene=req.scene, frame=req.frame, width=max(64, req.width // 2),
                            height=max(64, req.height // 2), samples=16, out_path=req.out_path,
                            camera=req.camera, passes=(), keep_image=req.keep_image,
                            denoise=req.denoise, seed=req.seed, progress=req.progress)
        return self.render_still(req2)

    def save_blend(self, spec, path: str | Path) -> Path:
        self.build(spec)
        return write_blend(spec, path, budget=self._budget)

    def cleanup(self) -> None:
        bpy = self.bpy
        try:
            for block in ("meshes", "materials", "images"):
                for item in list(getattr(bpy.data, block)):
                    if item.users == 0:
                        getattr(bpy.data, block).remove(item)
        except Exception:  # noqa: BLE001
            pass


#: handler lists Blender has actually exposed across versions, most useful first. ``render_progress``
#: existed in 2.x and is gone in 4.2 (only render_init/pre/post/stats/write/cancel/complete remain),
#: so the watcher installs into every list that exists and degrades to silence rather than failing a
#: render over a missing progress callback.
_PROGRESS_HANDLERS = ("render_progress", "render_stats", "render_init", "render_post")


class _ProgressWatcher:
    """Poll bpy's job list from a render handler and forward fractions to the caller."""

    def __init__(self, bpy, fn: Callable):
        self.bpy = bpy
        self.fn = fn
        self._handler = None
        self._installed: list[str] = []
        self._started = time.time()
        self._last = 0.0
        self._expected: float | None = None

    def _cb(self, *args):
        # Blender calls handlers as fn(scene, ...) (render_stats also passes a label string), so the
        # signature stays open. Headless Blender 4.2 exposes *no* real progress source -- neither
        # ``bpy.app.job`` nor ``window_manager.progress`` exists in background mode -- so the honest
        # thing is a time-based estimate, explicitly tagged, throttled to a few events per second.
        now = time.time()
        if now - self._last < 0.4:
            return 0.0
        self._last = now
        elapsed = now - self._started
        expected = self._expected
        try:
            if expected:
                frac = min(0.97, elapsed / expected)
                self.fn({"type": "sample", "progress": round(frac, 4), "estimated": True,
                         "seconds": round(elapsed, 2), "backend": "blender"})
            else:
                self.fn({"type": "tick", "seconds": round(elapsed, 2), "backend": "blender"})
        except Exception:  # noqa: BLE001 - progress must never break a render
            pass
        return 0.0

    def estimate_from(self, width: int, height: int, samples: int) -> None:
        """Seed the ETA from the machine's calibrated Cycles throughput, if it is known."""
        try:
            from ..pipeline import calibration

            cal = calibration()
            mpix = float(cal.get("cycles_mpix_per_min") or 0)
            base = float(cal.get("cycles_samples") or 8)
            if mpix and width and height:
                # Cycles time scales ~linearly with samples until denoise/adaptive floors dominate,
                # which is exactly the regime this estimate is meant to describe.
                self._expected = max(0.5, (width * height / 1e6) / mpix * 60.0 * (samples / base))
        except Exception:  # noqa: BLE001 - uncalibrated machine: ticks only, no fake ETA
            self._expected = None

    def install(self) -> None:
        """Attach to whichever render handler lists this Blender build exposes (never raises)."""
        self._handler = self._cb
        self._started = time.time()
        handlers = getattr(self.bpy.app, "handlers", None)
        if handlers is None:
            return
        for name in _PROGRESS_HANDLERS:
            bucket = getattr(handlers, name, None)
            if bucket is None:
                continue
            try:
                bucket.append(self._handler)
                self._installed.append(name)
            except (TypeError, RuntimeError):    # wrong signature / not a real render context
                continue

    def remove(self) -> None:
        handlers = getattr(self.bpy.app, "handlers", None)
        if handlers is not None and self._handler is not None:
            for name in self._installed:
                try:
                    getattr(handlers, name).remove(self._handler)
                except (ValueError, AttributeError):
                    pass
        self._installed = []
        self._handler = None


def _apply_camera(bpy, scene, name: str | None) -> str | None:
    """Point the scene at ``name`` without rebuilding anything.

    The active camera used to travel only through ``compile_scene``, and ``SceneSpec.signature()``
    included ``self.camera`` -- so every shot change looked like a scene edit and Cycles paid a
    ~220 s rebuild for it. Selecting a camera is a scene property, so the render path sets it here
    instead. A name that does not resolve is reported rather than silently ignored, because a
    silent miss is exactly how a whole dailies pass ends up rendered from the wrong shot.
    """
    if not name:
        return None
    if scene.camera is not None and scene.camera.name == name:
        return name
    ob = bpy.data.objects.get(name)
    if ob is None:
        for cand in bpy.data.objects:
            if cand.name.split(".")[0] == str(name).split(".")[0]:
                ob = cand
                break
    if ob is None or ob.type != "CAMERA":
        return f"camera {name!r} not found in the compiled scene"
    ob.hide_render = False
    try:
        ob.hide_viewport = False
    except (AttributeError, TypeError):
        pass
    scene.camera = ob
    return name


def _overrides(req: FrameRequest, engine: str | None = None) -> dict:
    return {
        "engine": engine,
        "samples": int(req.samples),
        "denoise": bool(req.denoise),
        "filepath": str(Path(req.out_path).with_suffix("")) if req.out_path else None,
        "resolution": [int(req.width), int(req.height)] if req.width and req.height else None,
        "percentage": 100,
    }


def _enable_passes(scene, passes) -> None:
    if not passes:
        return
    vl = scene.view_layers[0]
    flag = {"depth": "use_pass_depth", "normal": "use_pass_normal", "uv": "use_pass_uv",
            "ao": "use_pass_ao", "object_index": "use_pass_object_index",
            "material_index": "use_pass_material_index", "emission": "use_pass_emit",
            "diffuse": "use_pass_diffuse_direct", "glossy": "use_pass_glossy_direct"}
    for name in passes:
        attr = flag.get(str(name))
        if attr and hasattr(vl, attr):
            try:
                setattr(vl, attr, True)
            except (TypeError, AttributeError):
                pass
    if any(str(p) in ("cryptomatte", "object_index") for p in passes):
        try:
            vl.use_pass_cryptomatte_object = True
        except AttributeError:
            pass


def _load_linear(path: str):
    """Read a rendered PNG/EXR back into linear float32 for the post pipeline."""
    import numpy as np

    try:
        from PIL import Image

        img = Image.open(path)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = arr[..., None]
        arr = arr[..., :3]
        return np.power(np.clip(arr, 0.0, 1.0), 2.2)
    except Exception:  # noqa: BLE001
        return None


def _read_passes(path: str, passes) -> dict:
    out = {}
    p = Path(path)
    for name in passes:
        for cand in (p.with_suffix(f".{name}.exr"), p.parent / f"{p.stem}_{name}.exr"):
            if cand.exists():
                out[name] = str(cand)
    return out


def _recycle(bpy) -> None:
    """Drop orphan data-blocks between chunks so a 600-frame job does not grow without bound."""
    try:
        for block in ("meshes", "materials", "images"):
            for item in list(getattr(bpy.data, block)):
                if item.users == 0:
                    getattr(bpy.data, block).remove(item)
    except Exception:  # noqa: BLE001
        pass


def _find_output(out: Path) -> str:
    cands = sorted(out.parent.glob(out.stem + "*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return str(cands[0]) if cands else str(out)
