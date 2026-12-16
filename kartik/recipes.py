# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Ready-made productions. Each builder returns a complete :class:`SceneSpec` -- geometry, materials,
lights, camera, animation, render settings -- so an agent can go from nothing to a rendered clip in one
call, and then edit the spec it got back.

These are not demos for a human to click through: they are the *reference implementations* of the
scene-graph idioms KAS is built around (procedural terrain with LOD, a physics drop baked to f-curves,
an orbiting turntable with a cyclorama, emissive panels with volumetrics, a material calibration grid).
Every recipe must render correctly through both backends, which is what makes them the best regression
tests in ``tests/``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import mathx
from .camera import framing_for
from .errors import ValidationError
from .geometry import PRIMITIVES
from .lights import daylight_rig, night_rig, studio_rig, sun_and_sky
from .presets import PROFILES, WORLD_PRESETS, material_preset
from .scene import FCurveSpec, KeyframeSpec, MaterialSpec, ObjectSpec, SceneSpec

__all__ = ["product_turntable", "sci_corridor", "terrain_flyover", "physics_drop", "material_study",
           "empty_scene", "RECIPE_HELP"]


RECIPE_HELP: dict[str, dict[str, Any]] = {
    "product_turntable": {
        "params": {"subject": "primitive name (default 'lathe')", "material": "material preset",
                   "seconds": "clip length", "fps": "frame rate", "profile": "render profile",
                   "orbit_deg": "camera sweep", "lights": "studio|three|none"},
    },
    "sci_corridor": {"params": {"panels": "count", "length": "metres", "fog": "volume density",
                                "seconds": "clip length", "profile": "render profile"}},
    "terrain_flyover": {"params": {"size": "grid resolution", "seed": "terrain seed",
                                   "scale": "relief height", "seconds": "clip length",
                                   "streaming": "chunk the terrain for low RAM"}},
    "physics_drop": {"params": {"count": "bodies", "shape": "sphere|box|capsule|mixed",
                                "height": "drop height", "seconds": "clip length", "seed": "RNG seed"}},
    "material_study": {"params": {"presets": "material names (default: all)", "layout": "grid|row",
                                  "lighting": "studio|sun"}},
}


def _adopt_rig(spec: SceneSpec, docs, lights_only: bool = True) -> SceneSpec:
    """Add light-rig objects *and* register the materials they reference.

    ``kartik.lights.studio_rig`` ships a cyclorama that needs 'plaster'; forgetting to register it is
    the kind of error that only surfaces as a mysterious grey backdrop at 4K, so the helper does both
    halves atomically.
    """
    from .materials import MATERIAL_PRESETS
    from .presets import _EXTRA_MATERIALS

    known = set(MATERIAL_PRESETS) | set(_EXTRA_MATERIALS)
    for d in docs:
        ob = ObjectSpec.from_dict(d)
        if lights_only and ob.kind != "light":
            # Rigs ship their own set dressing (a plaster cyc plane). A recipe that already built a
            # backdrop must not end up with a second opaque quad parked between camera and subject,
            # which is exactly the failure that makes a product shot render as a grey wall.
            continue
        ob.name = spec.unique_name(ob.name)
        spec.add(ob)
        for name in ([ob.material] if ob.material else []) + list(ob.materials or []):
            if name not in spec.materials and name in known:
                spec.add_material(material_preset(name))
    return spec


def _apply_profile(spec: SceneSpec, profile: str | None) -> SceneSpec:
    if not profile:
        return spec
    if profile not in PROFILES:
        raise ValidationError(f"unknown profile {profile!r}", detail=sorted(PROFILES))
    cfg = PROFILES[profile]
    r = spec.render
    r.engine = cfg.get("engine", r.engine)
    r.resolution = list(cfg.get("resolution", r.resolution))
    r.samples = int(cfg.get("samples", r.samples))
    r.denoise = bool(cfg.get("denoise", r.denoise))
    r.adaptive_threshold = float(cfg.get("adaptive_threshold", r.adaptive_threshold))
    r.persistent_data = bool(cfg.get("persistent_data", r.persistent_data))
    if "max_bounces" in cfg:
        r.max_bounces = int(cfg["max_bounces"])
    r.custom["profile"] = profile
    return spec


def _orbit_distance(subject_size: float, lens_mm: float, sensor_mm: float = 36.0,
                    margin: float = 1.35, aspect: float = 16 / 9) -> float:
    """Camera distance that frames a ``subject_size``-metre object with the given lens.

    Derived from the horizontal FOV (Blender's sensor is horizontal), so a 16:9 frame is bounded by
    the vertical FOV -- the tighter of the two for a tall product.
    """
    hfov = 2.0 * math.atan(sensor_mm / 2.0 / lens_mm)
    vfov = 2.0 * math.atan(sensor_mm / aspect / lens_mm)
    return max((subject_size * margin / 2.0) / math.tan(min(hfov, vfov) / 2.0), 0.6)


def _apply_world(spec: SceneSpec, name: str, **overrides) -> SceneSpec:
    """Apply a WORLD_PRESETS entry (colour/strength/sky) to a scene."""
    preset = WORLD_PRESETS.get(name)
    if preset is None:
        raise ValidationError(f"unknown world preset {name!r}", detail=sorted(WORLD_PRESETS))
    spec.world.color = list(mathx.to_linear_rgb(preset.get("color", "#050505")))
    spec.world.strength = float(preset.get("strength", 1.0))
    if preset.get("sky"):
        spec.world.sky = dict(preset["sky"])
    if preset.get("hdri"):
        spec.world.hdri = preset["hdri"]
    spec.world.__dict__.update(overrides)
    return spec


def _sun_lamp(elevation_deg: float = 22.0, rotation_deg: float = 135.0, energy: float = 3.5,
              name: str = "sun") -> ObjectSpec:
    """A sun aligned with a Nishita sky: same azimuth, matching disc size."""
    el, az = math.radians(elevation_deg), math.radians(rotation_deg)
    direction = np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)])
    distance = 30.0
    pos = -direction * distance
    ob = ObjectSpec(name=name, kind="light", location=[float(x) for x in pos],
                    light={"type": "sun", "energy": energy, "angle": 0.526})
    m = mathx.mat4_look_at(pos, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0) if abs(direction[2]) < 0.98 else (1, 0, 0))
    _, _, e = mathx.decompose_matrix(m)
    ob.rotation_euler = [float(x) for x in e]
    return ob


def _key(obj: ObjectSpec, path: str, frame: int, value: float, ease: str = "linear") -> None:
    """Add a keyframe to an f-curve channel, creating the curve on first use."""
    cur = next((c for c in obj.fcurves if c.data_path == path), None)
    if cur is None:
        cur = FCurveSpec(data_path=path)
        obj.fcurves.append(cur)
    cur.keys.append(KeyframeSpec(frame=float(frame), value=float(value), interpolation=ease))
    cur.keys.sort(key=lambda k: k.frame)


def _orbit_camera(name: str, *, radius: float, height: float, az_start: float, az_end: float,
                  target, lens: float, frames: int, dof: bool = True, fstop: float = 2.8,
                  focus_object: str | None = None, samples: int = 32) -> ObjectSpec:
    """A camera that arcs between two azimuths, always aimed at ``target``.

    Every sampled pose is solved with ``look_at`` and keyed, so the arc keeps its framing through the
    whole shot (parenting an empty and tracking to it would be the alternative, but keyed transforms
    survive the .blend round-trip without depending on constraint evaluation order).
    """
    cam = ObjectSpec(name=name, kind="camera", location=[radius, 0.0, height],
                     camera={"lens": lens, "dof": dof, "aperture_fstop": fstop,
                             "focus_object": focus_object})
    steps = max(2, min(int(frames), 64))          # dense enough to look smooth, cheap to key
    for i in range(steps):
        frac = i / (steps - 1)
        frame = 1 + round(frac * (frames - 1))
        az = az_start + (az_end - az_start) * frac
        pos = [math.cos(az) * radius, math.sin(az) * radius, height]
        m = mathx.mat4_look_at(pos, target, (0, 0, 1))
        _, _, e = mathx.decompose_matrix(m)
        for axis, value in enumerate(pos):
            _key(cam, f"location[{axis}]", frame, value)
        for axis, value in enumerate(e):
            _key(cam, f"rotation_euler[{axis}]", frame, float(value))
    cam.location = [math.cos(az_start) * radius, math.sin(az_start) * radius, height]
    m = mathx.mat4_look_at(cam.location, target, (0, 0, 1))
    _, _, e = mathx.decompose_matrix(m)
    cam.rotation_euler = [float(x) for x in e]
    return cam


def _rest_on_floor(spec: SceneSpec, name: str, lift: float = 0.0) -> float:
    """Raise an object so the bottom of its geometry sits on z=0. Returns the new z.

    Primitives are origin-centred (Blender's convention), so a 2 m vase authored at the origin spans
    -1..+1 and half of it is underground. Agents hit this constantly, hence a helper instead of a
    docstring warning.
    """
    from . import geometry as GEO

    ob = spec.object(name)
    mesh = ob.mesh
    if mesh is None or getattr(mesh, "verts", None) is None or not len(mesh.verts):
        params = dict(ob.params or {})
        params.update(ob.shape or {})
        mesh = GEO.make_primitive(ob.primitive or "cube", params)
    zmin = float(np.asarray(mesh.verts, np.float32)[:, 2].min())
    ob.location[2] = -zmin + float(lift)
    return ob.location[2]


def _aim_at(ob: ObjectSpec, target, up=(0.0, 0.0, 1.0)) -> ObjectSpec:
    m = mathx.mat4_look_at(ob.location, target, up)
    _, _, e = mathx.decompose_matrix(m)
    ob.rotation_euler = [float(x) for x in e]
    return ob


def _spin(ob: ObjectSpec, frames: int, turns: float = 1.0, axis: int = 2,
          fps: int = 24, ease: str = "linear") -> None:
    ob.fcurves.append(FCurveSpec(data_path=f"rotation_euler[{axis}]", keys=[
        KeyframeSpec(frame=1, value=0.0, interpolation=ease),
        KeyframeSpec(frame=frames, value=turns * 2.0 * math.pi, interpolation=ease)]))


# --------------------------------------------------------------------------- recipes


def empty_scene(name: str = "kartik", **kwargs) -> SceneSpec:
    """A valid, renderable starting point: floor, camera, sky, one area light."""
    spec = SceneSpec(name=name)
    spec.add(ObjectSpec(name="floor", kind="mesh", primitive="plane", params={"size": 24},
                        material="concrete"))
    spec.add(ObjectSpec(name="subject", kind="mesh", primitive="ico_sphere",
                        params={"radius": 0.9, "subdivisions": 3}, location=[0, 0, 0.9],
                        material="clay"))
    spec.add(ObjectSpec(name="camera", kind="camera", location=[4.6, -4.6, 2.4],
                        camera={"lens": 42, "dof": True, "aperture_fstop": 4.0,
                                "focus_object": "subject"}))
    _aim_at(spec.object("camera"), [0, 0, 0.9])
    for d in studio_rig():
        spec.add(ObjectSpec.from_dict(d))
    for mname in ("concrete", "clay"):
        spec.add_material(material_preset(mname))
    _apply_world(spec, "studio_void")
    spec.camera = "camera"
    spec.frame_start, spec.frame_end = 1, 1
    return _apply_profile(spec, kwargs.get("profile"))


def product_turntable(subject: str = "lathe", material: str = "brass", seconds: float = 6.0,
                      fps: int = 24, profile: str = "balanced", orbit_deg: float = 60.0,
                      lights: str = "studio", lens: float = 65.0, background: str = "sweep",
                      **kwargs) -> SceneSpec:
    """Hero product shot: subject on a cyclorama, camera arcing with the subject counter-rotating.

    ``background="sweep"`` builds a real cove (curved floor-to-wall) so the horizon vanishes the way a
    studio backdrop does; the camera orbits rather than the object, which keeps reflections on the
    subject moving (a static camera around a spinning metal object reads as a spinning object, but a
    moving camera around a static one reads as *product footage*).
    """
    from . import geometry as GEO

    if subject not in PRIMITIVES and subject not in ("terrain", "heightfield", "scatter", "mesh"):
        raise ValidationError(f"unknown primitive {subject!r}", detail=sorted(PRIMITIVES))
    frames = max(2, int(round(seconds * fps)))
    spec = SceneSpec(name=f"turntable_{subject}", fps=fps, frame_start=1, frame_end=frames)

    # subject
    params: dict = {}
    if subject == "lathe":
        params = {"segments": 64}
    elif subject in ("ico_sphere", "uv_sphere"):
        params = {"radius": 1.0, "subdivisions": 4}
    elif subject in ("cube",):
        params = {"size": 1.4}
    elif subject in ("cylinder",):
        params = {"radius": 0.8, "depth": 1.6, "segments": 64}
    elif subject in ("torus",):
        params = {"major_radius": 0.85, "minor_radius": 0.3, "segments": 64}
    subject_height = 0.0
    if subject in ("lathe", "cylinder"):
        subject_height = 0.0
    spec.add(ObjectSpec(name="subject", kind="mesh", primitive=subject, params=params,
                        location=[0, 0, subject_height], material=material))
    top = _rest_on_floor(spec, "subject") + max(0.6, _subject_extent(subject, params)[1] * 0.55)
    _spin(spec.object("subject"), frames, turns=0.25)

    mat = material_preset(material)
    spec.add_material(mat)
    if material not in spec.materials:  # preset name may differ from the instance name
        spec.materials[material] = mat

    if background == "sweep":
        sweep = _cyclorama(spec, radius=6.0, wall_height=4.5)
        spec.add(ObjectSpec(name="backdrop", kind="mesh", mesh=sweep, material="sweep_white"))
        spec.add_material(MaterialSpec(name="sweep_white", base_color=[0.72, 0.72, 0.74],
                                       roughness=0.62, metallic=0.0))
    else:
        spec.add(ObjectSpec(name="floor", kind="mesh", primitive="plane", params={"size": 30},
                            material="concrete"))
        spec.add_material(material_preset("concrete"))

    # camera arc: a real arc *inside* the sweep, framed on the subject's mid-height
    width, height = _subject_extent(subject, params)
    radius = _orbit_distance(max(width, height * 0.8) * 1.35, lens)
    radius = min(max(radius, 2.2), 5.4)                      # stay inside the cyclorama
    cam = _orbit_camera("camera", radius=radius, height=max(1.05, height * 0.62),
                        az_start=math.radians(-38.0), az_end=math.radians(-38.0 + orbit_deg),
                        target=(0.0, 0.0, top * 0.55), lens=lens, frames=frames,
                        focus_object="subject")
    spec.add(cam)
    spec.camera = "camera"

    if lights == "studio":
        _adopt_rig(spec, studio_rig(intensity=1.0))
    elif lights == "three":
        from .lights import three_point

        _adopt_rig(spec, three_point(intensity=1.0))
    else:
        spec.add(_sun_lamp(22.0, 135.0, 3.0))
        spec.world.sky = dict(sun_and_sky(22.0, 135.0)["sky"])
    _register_referenced(spec)
    spec.world.color = [0.02, 0.02, 0.025]
    spec.world.strength = 0.35
    spec.render.use_motion_blur = True
    spec.render.shutter = 0.5
    spec.pipeline.post = {"stages": [{"stage": "bloom", "intensity": 0.06},
                              {"stage": "sharpen", "amount": 0.22}]}
    return _apply_profile(spec, profile)


def _subject_extent(subject: str, params: dict) -> tuple[float, float]:
    """(width, height) of a primitive, from the real generated geometry."""
    from . import geometry as GEO

    mesh = GEO.make_primitive(subject, params or {})
    v = np.asarray(mesh.verts, np.float32)
    ext = v.max(axis=0) - v.min(axis=0)
    return float(max(ext[0], ext[1])), float(ext[2])


def _cyclorama(spec, radius: float = 6.0, wall_height: float = 4.5, curve: float = 1.6,
               segments: int = 24, radial_segments: int = 96):
    """Floor that curves smoothly into a back wall, as a solid of revolution.

    A lathe profile is a *(radius, height)* section, so the floor runs outward from the axis and the
    cove rises at ``radius`` -- producing a seamless bowl whose horizon is never visible from a camera
    placed inside it, which is the whole point of a studio sweep.
    """
    from . import geometry as GEO

    arc = curve_segments(curve, segments)
    pts = [(0.001, 0.0), (max(0.002, radius - curve), 0.0)]      # (radius, z) -- lathe revolves XZ
    for i in range(1, arc + 1):
        a = (i / arc) * (math.pi / 2.0)
        pts.append((radius - curve + math.sin(a) * curve, curve - math.cos(a) * curve))
    pts.append((radius, max(wall_height, curve + 0.5)))           # the vertical wall
    return GEO.lathe(pts, segments=radial_segments, close_top=False, close_bottom=False)


def curve_segments(curve: float, segments: int) -> int:
    return max(4, int(segments * min(1.0, curve / 2.0)))


def sci_corridor(panels: int = 10, length: float = 26.0, fog: float = 0.035, seconds: float = 8.0,
                 fps: int = 24, profile: str = "draft", width: float = 4.2,
                 accent: str = "#37e0ff", **kwargs) -> SceneSpec:
    """Corridor of emissive panels with a dolly shot and volumetric fog.

    The fog is a real world volume (density from ``fog``), which is the single most expensive thing in
    the shot -- the pipeline's memory plan will tile it automatically on a small machine rather than
    failing, and ``profile="draft"`` keeps sample counts low for the review pass.
    """
    spec = SceneSpec(name="sci_corridor", fps=fps, frame_start=1,
                     frame_end=max(2, int(round(seconds * fps))))
    accent_rgb = [float(c) for c in mathx.to_rgb(accent)]
    spec.add_material(MaterialSpec(name="panel", base_color=[0.02, 0.02, 0.03], roughness=0.35,
                                  metallic=0.6, emission_color=accent_rgb, emission_strength=6.0))
    spec.add_material(MaterialSpec(name="hull", base_color=[0.055, 0.06, 0.075], roughness=0.42,
                                  metallic=0.85))
    spec.add_material(MaterialSpec(name="floor_grid", base_color=[0.04, 0.045, 0.055], roughness=0.25,
                                  metallic=0.9,
                                  textures={"roughness": {"type": "checker", "scale": 2.0, "min": 0.15,
                                                          "max": 0.55},
                                            "bump": {"type": "checker", "scale": 2.0, "strength": 0.12}}))
    half = length / 2.0
    spec.add(ObjectSpec(name="floor", kind="mesh", primitive="plane",
                        params={"size": max(length, width) * 1.1}, material="floor_grid"))
    spec.add(ObjectSpec(name="ceiling", kind="mesh", primitive="plane", params={"size": length * 1.1},
                        location=[0, 0, 3.4], rotation_euler=[math.pi, 0, 0], material="hull"))
    for side in (-1, 1):
        spec.add(ObjectSpec(name=f"wall_{'l' if side < 0 else 'r'}", kind="mesh", primitive="plane",
                           params={"size": length * 1.1},
                           location=[side * width / 2.0, 0, 1.7],
                           rotation_euler=[math.radians(90), 0, math.radians(90 * side)],
                           material="hull"))
    spacing = length / max(1, panels)
    for i in range(panels):
        y = -half + spacing * (i + 0.5)
        for side in (-1, 1):
            spec.add(ObjectSpec(name=f"panel_{i}_{'l' if side < 0 else 'r'}", kind="mesh",
                               primitive="cube", params={"size": 1.0},
                               location=[side * (width / 2.0 - 0.06), y, 1.55],
                               scale=[0.04, spacing * 0.30, 0.60], material="panel"))
        spec.add(ObjectSpec(name=f"strip_{i}", kind="mesh", primitive="cube", params={"size": 1.0},
                           location=[0, y, 3.30], scale=[width * 0.35, spacing * 0.12, 0.03],
                           material="panel"))
    cam = ObjectSpec(name="camera", kind="camera", location=[0, -half + 1.0, 1.62],
                     rotation_euler=[math.radians(90), 0, 0],
                     camera={"lens": 24.0, "dof": True, "aperture_fstop": 2.0})
    for fc_path, values in (("location[1]", (-half + 1.0, half - 1.5)),
                            ("location[2]", (1.62, 1.95))):
        cam.fcurves.append(FCurveSpec(data_path=fc_path, keys=[
            KeyframeSpec(frame=spec.frame_start, value=values[0], interpolation="ease" if "2" in fc_path else "linear"),
            KeyframeSpec(frame=spec.frame_end, value=values[1], interpolation="ease" if "2" in fc_path else "linear")]))
    spec.add(cam)
    spec.camera = "camera"
    spec.world.color = [0.004, 0.006, 0.010]
    spec.world.strength = 1.0
    spec.world.volume = {"density": float(fog), "anisotropy": 0.35,
                        "color": [0.55, 0.75, 0.95]}
    spec.render.use_motion_blur = True
    spec.render.shutter = 0.6
    spec.render.max_bounces = 6
    spec.pipeline.post = {"stages": [{"stage": "bloom", "intensity": 0.35, "threshold": 0.75},
                                     {"stage": "denoise", "strength": 0.6},
                                     {"stage": "sharpen", "amount": 0.18}]}
    return _apply_profile(spec, profile)


def terrain_flyover(size: int = 160, seed: int = 11, scale: float = 14.0, seconds: float = 10.0,
                    fps: int = 24, profile: str = "draft", streaming: bool = True,
                    biome: str = "alpine", **kwargs) -> SceneSpec:
    """Procedural terrain + a camera fly-through, with the chunked/LOD path exercised.

    ``streaming=True`` splits the heightfield into tiles registered as a collection so the memory
    manager can page them (and so ``decimate`` gives distant tiles fewer triangles) -- the same
    mechanism that keeps a 2 GB machine rendering a 4K landscape.
    """
    from . import procedural as P

    spec = SceneSpec(name="terrain_flyover", fps=fps, frame_start=1,
                     frame_end=max(2, int(round(seconds * fps))))
    heights = P.terrain_grid(size=size, seed=seed, octaves=6, relief=scale, biome=biome) \
        if hasattr(P, "terrain_grid") else _heights(size, seed, scale)
    palette = _biome_palette(biome)
    relief = float(scale)
    if streaming:
        tiles = 3
        step = max(32, size // tiles)
        for ty in range(tiles):
            for tx in range(tiles):
                block = heights[ty * step:(ty + 1) * step + 1, tx * step:(tx + 1) * step + 1]
                if block.size < 9:
                    continue
                mesh = _terrain_mesh(block, cell=(WORLD_SPAN / size), zscale=1.0,
                         origin=(-WORLD_SPAN / 2.0 + tx * step * (WORLD_SPAN / size),
                                 -WORLD_SPAN / 2.0 + ty * step * (WORLD_SPAN / size)))
                name = f"terrain_{ty}_{tx}"
                spec.add(ObjectSpec(name=name, kind="mesh", mesh=mesh,
                                    material=palette["ground"],
                                    collection=f"terrain_tiles/{ty}/{tx}",
                                    lod={"distance": math.hypot(tx - tiles / 2, ty - tiles / 2) * 16.0}))
    else:
        mesh = _terrain_mesh(heights, cell=WORLD_SPAN / size, zscale=1.0,
                            origin=(-WORLD_SPAN / 2.0, -WORLD_SPAN / 2.0))
        spec.add(ObjectSpec(name="terrain", kind="mesh", mesh=mesh, material=palette["ground"]))
    for mname in palette.values():
        if mname not in spec.materials and mname in _preset_names():
            spec.add_material(material_preset(mname))
    _register_referenced(spec)
    scatter = int(kwargs.get("trees", 60 if palette.get("trees") else 0))
    if scatter:
        rng = np.random.default_rng(seed + 5)
        for i in range(scatter):
            gx = int(rng.integers(2, size - 2))
            gy = int(rng.integers(2, size - 2))
            h = float(heights[gy, gx])
            spec.add(ObjectSpec(name=f"tree_{i}", kind="mesh", primitive="capsule",
                               params={"radius": 0.28, "depth": 1.9},
                               location=[gx * 48.0 / size - 24.0, gy * 48.0 / size - 24.0, h + 0.9],
                               material=palette["trees"]))
    half = WORLD_SPAN / 2.0
    cam = ObjectSpec(name="camera", kind="camera", location=[-half + 2, -half + 2, float(heights.max()) + 6.0],
                     camera={"lens": 28.0, "dof": False})
    waypoints = [(-half + 2, -half + 2, float(heights.max()) + 6.0),
                 (0.0, -half * 0.35, float(np.median(heights)) + 5.0),
                 (half * 0.55, half * 0.4, float(np.median(heights)) + 3.4),
                 (half - 2.5, half - 2.5, float(heights.max()) + 8.0)]
    frames = np.linspace(1, spec.frame_end, len(waypoints)).astype(int)
    for axis in range(3):
        cam.fcurves.append(FCurveSpec(data_path=f"location[{axis}]", keys=[
            KeyframeSpec(frame=int(frames[i]), value=float(waypoints[i][axis]), interpolation="ease")
            for i in range(len(waypoints))]))
    look = ObjectSpec(name="fly_target", kind="empty", location=[0, 0, float(np.median(heights))])
    look.constraints.append({"type": "track_to", "target": "camera", "track_axis": "TRACK_NEGATIVE_Z",
                            "up_axis": "UP_Y"})
    spec.add(look)
    for i in range(3):
        cam.fcurves.append(FCurveSpec(data_path=f"rotation_euler[{i}]", keys=[
            KeyframeSpec(frame=1, value=cam.rotation_euler[i], interpolation="ease"),
            KeyframeSpec(frame=spec.frame_end, value=cam.rotation_euler[i], interpolation="ease")]))
    spec.add(cam)
    spec.camera = "camera"
    _apply_world(spec, "midday")
    spec.world.sky = dict(sun_and_sky(24.0, 135.0)["sky"])
    spec.world.sky["sun_intensity"] = 0.35
    spec.add(_sun_lamp(24.0, 135.0, 3.2))
    spec.render.color_management = "AgX"
    spec.pipeline.post = {"stages": [{"stage": "denoise"}, {"stage": "sharpen", "amount": 0.2},
                                     {"stage": "vignette", "strength": 0.25}]}
    return _apply_profile(spec, profile)


def _heights(size: int, seed: int, relief: float) -> np.ndarray:
    from . import procedural as P

    xs = np.linspace(0, 6.0, size, dtype=np.float32)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size, np.float32)], axis=1)
    n = P.fbm(pts, octaves=6, scale=1.0, seed=seed)
    ridge = P.ridged(pts, octaves=4, scale=0.9, seed=seed + 1)
    h = (n * 0.65 + ridge * 0.5) ** 1.4 * relief
    return h.reshape(size, size).astype(np.float32)


WORLD_SPAN = 48.0  # metres of ground the terrain recipe covers


def _terrain_mesh(heights: np.ndarray, cell: float = 0.3, zscale: float = 1.0,
                  origin=(0.0, 0.0)):
    """Height array -> a scaled, positioned MeshSpec.

    ``geometry.heightfield`` builds in array-index space (it is a generic extruder), so the world
    scale is applied here rather than duplicating the triangulation logic.
    """
    from . import geometry as GEO

    mesh = GEO.heightfield(np.asarray(heights, dtype=np.float32))
    verts = np.asarray(mesh.verts, dtype=np.float32).copy()
    verts[:, 0] = verts[:, 0] * cell + origin[0]
    verts[:, 1] = verts[:, 1] * cell + origin[1]
    verts[:, 2] = verts[:, 2] * zscale
    mesh.verts = verts
    return mesh


def _biome_palette(biome: str) -> dict:
    table = {
        "alpine": {"ground": "granite", "trees": "leather", "sky": "daylight"},
        "desert": {"ground": "sand", "trees": "wood_oak", "sky": "sunset"},
        "moss": {"ground": "grass", "trees": "leather", "sky": "overcast"},
        "arctic": {"ground": "snow", "trees": "iron_rust", "sky": "dusk"},
        "volcanic": {"ground": "obsidian", "trees": "iron_rust", "sky": "night"},
    }
    return table.get(biome, table["alpine"]) | {"trees": table.get(biome, table["alpine"])["trees"]}


def physics_drop(count: int = 40, shape: str = "mixed", height: float = 4.0, seconds: float = 4.0,
                 fps: int = 24, seed: int = 3, profile: str = "draft", container: bool = True,
                 material: str = "gold", **kwargs) -> SceneSpec:
    """Rigid-body drop, simulated by :mod:`kartik.physics` and baked into f-curves.

    Deterministic: the same (count, shape, seed) always produces the same pile, so a clip can be
    re-rendered at 4K months later and still match the preview an agent approved.
    """
    from . import physics as PH

    frames = max(4, int(round(seconds * fps)))
    spec = SceneSpec(name="physics_drop", fps=fps, frame_start=1, frame_end=frames)
    rng = np.random.default_rng(seed)
    spec.add(ObjectSpec(name="ground", kind="mesh", primitive="plane", params={"size": 16},
                        material="concrete"))
    spec.object("ground").physics = {"type": "collision"}
    spec.add_material(material_preset("concrete"))
    if container:
        for i, (x, y) in enumerate(((2.4, 0), (-2.4, 0), (0, 2.4), (0, -2.4))):
            spec.add(ObjectSpec(name=f"wall_{i}", kind="mesh", primitive="cube", params={"size": 1.0},
                               location=[x, y, 0.6], scale=[0.06, 4.8 if i < 2 else 0.06, 1.2],
                               material="glass"))
        spec.add_material(material_preset("glass"))
    shapes = ["sphere", "box", "capsule"] if shape == "mixed" else [shape]
    for i in range(count):
        kind = shapes[i % len(shapes)]
        radius = float(rng.uniform(0.22, 0.40))
        x, y = rng.uniform(-1.5, 1.5, 2)
        z = height + rng.uniform(0.0, count * 0.05)
        primitive = {"sphere": "ico_sphere", "box": "cube", "capsule": "capsule"}[kind]
        params = ({"radius": radius, "subdivisions": 2} if kind == "sphere" else
                  {"size": radius * 1.7} if kind == "box" else
                  {"radius": radius * 0.65, "depth": radius * 1.8})
        name = f"drop_{i:03d}"
        spec.add(ObjectSpec(name=name, kind="mesh", primitive=primitive, params=params,
                           location=[float(x), float(y), float(z)], material=material))
        spec.object(name).physics = {"type": "rigid_body", "shape": kind, "mass": round(radius * 6, 3),
                                    "bounce": float(rng.uniform(0.05, 0.3)),
                                    "friction": float(rng.uniform(0.3, 0.7))}
    if material not in spec.materials:
        spec.add_material(material_preset(material))
    _adopt_rig(spec, studio_rig(intensity=1.15))
    cam = ObjectSpec(name="camera", kind="camera", location=[6.2, -6.2, 4.2],
                     camera={"lens": 40.0, "dof": True, "aperture_fstop": 4.0})
    _aim_at(cam, [0, 0, 0.7])
    spec.add(cam)
    spec.camera = "camera"
    spec.world.color = [0.02, 0.022, 0.03]
    spec.world.strength = 0.6
    sim = PH.simulate(spec, frames=list(range(1, frames + 1)),
                      config={"fps": fps, "substeps": kwargs.get("substeps", 5),
                              "floor": 0.0, "seed": seed, "self_collide": True})
    report = PH.bake_simulation(spec, sim)
    spec.custom["physics"] = report
    spec.render.use_motion_blur = True
    spec.render.shutter = 0.75
    return _apply_profile(spec, profile)


def material_study(presets: list[str] | None = None, layout: str = "grid", lighting: str = "studio",
                   profile: str = "balanced", radius: float = 0.55, spacing: float = 1.45,
                   **kwargs) -> SceneSpec:
    """Calibration grid: one sphere per material preset under identical light.

    This is the shot to render when validating a material library -- it makes a wrong roughness,
    a bad IOR or a broken node tree instantly visible, which is exactly what an agent needs to
    self-correct without a human review.
    """
    from .materials import MATERIAL_PRESETS
    from .presets import _EXTRA_MATERIALS

    names = list(presets) if presets else sorted({**MATERIAL_PRESETS, **_EXTRA_MATERIALS})
    n = len(names)
    cols = int(math.ceil(math.sqrt(n))) if layout == "grid" else n
    rows = int(math.ceil(n / cols))
    spec = SceneSpec(name="material_study", fps=24, frame_start=1, frame_end=1)
    spec.add(ObjectSpec(name="floor", kind="mesh", primitive="plane",
                       params={"size": max(cols, rows) * spacing * 2.2}, material="plaster"))
    spec.add_material(material_preset("plaster"))
    _register_referenced(spec)
    for i, name in enumerate(names):
        r, c = divmod(i, cols)
        x = (c - (cols - 1) / 2.0) * spacing
        y = (r - (rows - 1) / 2.0) * spacing
        spec.add(ObjectSpec(name=f"ball_{name}", kind="mesh", primitive="uv_sphere",
                           params={"radius": radius, "segments": 32, "rings": 16},
                           location=[x, y, radius], material=name))
        if name not in spec.materials:
            spec.add_material(material_preset(name))
    dist = max(9.0, cols * spacing * 0.62)
    cam = ObjectSpec(name="camera", kind="camera", location=[0, -dist, dist * 0.52],
                     camera={"lens": 45.0, "dof": False})
    _aim_at(cam, [0, 0, radius])
    spec.add(cam)
    spec.camera = "camera"
    if lighting == "sun":
        _apply_world(spec, "golden_hour")
        spec.world.sky = dict(sun_and_sky(28.0, 40.0)["sky"])
        spec.add(_sun_lamp(28.0, 40.0, 4.0))
    else:
        _adopt_rig(spec, studio_rig(intensity=1.0))
        spec.world.color = [0.03, 0.03, 0.035]
    spec.world.strength = 1.0
    return _apply_profile(spec, profile)


def _register_referenced(spec: SceneSpec) -> list[str]:
    """Register every material a scene references but does not define (returns the added names)."""
    from .materials import MATERIAL_PRESETS
    from .presets import _EXTRA_MATERIALS

    known = set(MATERIAL_PRESETS) | set(_EXTRA_MATERIALS)
    added = []
    for ob in spec.objects:
        for name in ([ob.material] if ob.material else []) + list(ob.materials or []):
            if name not in spec.materials and name in known:
                spec.add_material(material_preset(name))
                added.append(name)
    return added


def _preset_names() -> set[str]:
    from .materials import MATERIAL_PRESETS

    return set(MATERIAL_PRESETS)
