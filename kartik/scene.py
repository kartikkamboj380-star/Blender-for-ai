# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""``SceneSpec`` -- the declarative scene document at the centre of KARTIK AI STUDIO.

An AI agent never pokes at ``bpy`` directly.  It builds/patches a ``SceneSpec`` (a plain,
JSON-safe document), and the pipeline compiles that document into a real Blender scene, a
preview render, a simulation or an encoded video.  Consequences of this design:

* **Determinism** -- the same document always yields the same scene; jobs are replayable.
* **Cheap transport** -- the document is a few KB unless geometry is embedded, and embedded
  vertex buffers go through float32 + optional zlib/base64, so streaming over sockets is fast.
* **Incremental editing** -- :meth:`SceneSpec.apply_ops` mutates the document from a compact
  structured op log (add/move/set/delete...), which is what the command API exposes and what
  gives us free undo/redo and diffing.
* **Backend portability** -- nothing in this module imports ``bpy``.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import zlib
from pathlib import Path
import numpy as np
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Iterable, Sequence

from . import mathx
from .errors import ValidationError

SCENE_FORMAT = "kartik.scene"
SCENE_VERSION = 3

MeshArrays = dict[str, Any]


# --------------------------------------------------------------------------- helpers

def _json_default(value):
    """Last-resort encoder for the scene document.

    The document is what an agent reads and writes, so serialisation must not depend on every upstream
    helper having cast its numpy scalars. float32 leaks out of mesh builders constantly (an (N,3) array
    indexed and re-stored), and ``allow_nan=False`` used to turn an innocuous inf in a procedural
    parameter into a hard TypeError from inside json.
    """
    import dataclasses

    if isinstance(value, np.generic):
        item = value.item()
        return item if isinstance(item, (int, float, bool, str)) or item is None else str(item)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _pick(data: dict, *names, default=None):
    """Accept snake_case, camelCase and Blender-ish aliases for a key."""
    for n in names:
        if n in data:
            return data[n]
        alt = n.replace("_", "")
        for k, v in data.items():
            if k.replace("_", "").replace("-", "").lower() == alt.lower():
                return v
    return default


def _color(value, default=(0.8, 0.8, 0.8), linear: bool = True) -> list[float]:
    """Coerce hex strings, 3- or 4-tuples, 0-255 triples into an RGB list."""
    if value is None:
        v = list(default)
    elif isinstance(value, str):
        s = value.strip().lstrip("#")
        if len(s) == 3:
            s = "".join(c * 2 for c in s)
        if len(s) < 6:
            raise ValidationError(f"invalid hex colour {value!r} (need #rrggbb)")
        rgb = [int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
        v = mathx.srgb_to_linear(rgb).tolist() if linear else rgb
    else:
        seq = list(value)
        if len(seq) == 4:
            seq = seq[:3]
        if len(seq) == 1:
            seq = seq * 3
        if len(seq) != 3:
            raise ValidationError(f"colour must have 3 components, got {len(seq)}")
        v = [float(c) for c in seq]
    return [float(max(0.0, min(c, 1.0 if max(v) <= 1.0 else 255.0))) for c in v]


def _range(name: str, value, lo: float, hi: float) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"{name} must be numeric, got {value!r}") from None
    if math.isnan(x):
        raise ValidationError(f"{name} is NaN")
    if x < lo or x > hi:
        raise ValidationError(f"{name}={x} out of range [{lo}, {hi}]")
    return x


def _enum(name: str, value, choices: Iterable[str], *, upper: bool = False) -> str:
    v = str(value)
    if upper:
        v = v.upper()
    if v not in choices:
        raise ValidationError(f"{name}={v!r} not one of {sorted(choices)}")
    return v


# --------------------------------------------------------------------------- textures

@dataclass
class TextureSpec:
    """A procedural or image texture bound to a material input slot.

    ``kind`` names a generator implemented in :mod:`kartik.procedural` (and, when the target
    is Blender, mapped onto the equivalent built-in shader node so the *engine* does the work
    instead of our CPU).
    """

    kind: str = "perlin"          # perlin|worley|noise|checker|brick|marble|wood|clouds|
                                  # gradient|stucci|voronoi|image|ramp|constant
    scale: float = 1.0
    detail: float = 2.0
    octaves: int = 4
    seed: int = 0
    warp: float = 0.0
    contrast: float = 1.0
    brightness: float = 0.0
    invert: bool = False
    coords: str = "object"        # object|uv|generated|normal|window
    axis: str = "z"               # for gradient/marble/wood
    ramp: list[list[float]] = field(default_factory=list)   # [[pos, r, g, b], ...]
    color1: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    color2: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    path: str | None = None       # kind == 'image'
    tile: bool = True
    projection: str = "box"       # image/plane mapping for box projection
    # generator specific
    cells: float = 4.0
    # facade-lattice parameters (kind == "windows"): pane pitch, storey height, the fraction of
    # windows that are lit, and the mullion thickness, all in metres / fractions of a cell.
    pane: float = 2.2
    floor: float = 3.2
    duty: float = 0.16
    mullion: float = 0.22
    warm_color: str | None = None
    cool_color: str | None = None
    hardness: float = 0.5
    mortar: float = 0.02
    brick_color: list[float] = field(default_factory=lambda: [0.55, 0.25, 0.18])
    mortar_color: list[float] = field(default_factory=lambda: [0.85, 0.85, 0.82])
    offset: float = 0.5
    frequency: float = 3.0
    turbulence: float = 1.0
    custom: dict = field(default_factory=dict)

    KINDS = (
        "perlin", "worley", "voronoi", "noise", "checker", "brick", "marble", "wood",
        "clouds", "gradient", "stucci", "image", "ramp", "constant", "musgrave", "windows",
    )

    def __post_init__(self):
        self.kind = _enum("texture.kind", self.kind, self.KINDS)
        self.scale = _range("texture.scale", self.scale, 1e-4, 1e4)
        self.octaves = int(_range("texture.octaves", self.octaves, 0, 16))
        if self.ramp:
            self.ramp = [[float(p) for p in stop] for stop in self.ramp]
            for stop in self.ramp:
                if len(stop) != 4:
                    raise ValidationError("texture.ramp stops must be [position, r, g, b]")
                if not (0.0 <= stop[0] <= 1.0):
                    raise ValidationError("texture.ramp stop position must be in [0,1]")

    @classmethod
    def from_dict(cls, d) -> "TextureSpec":
        if isinstance(d, cls):
            return d
        if is_dataclass(d) and not isinstance(d, type):
            d = asdict(d)          # a document may already hold spec objects, not just plain dicts
        if isinstance(d, str):  # shorthand: "marble" or {"marble": {...}} handled elsewhere
            return cls(kind=d)
        if isinstance(d, dict) and len(d) == 1 and isinstance(next(iter(d.values())), dict):
            (kind, params), = d.items()
            return cls(kind=str(kind), **{k: v for k, v in params.items() if k in _TEX_FIELDS})
        data = dict(d or {})
        data.pop("_kind", None)
        return cls(**{k: v for k, v in data.items() if k in _TEX_FIELDS})


_TEX_FIELDS = {f.name for f in fields(TextureSpec)} - {"KINDS"}


# --------------------------------------------------------------------------- materials


def normalise_textures(textures, slots: Sequence[str]) -> dict:
    """Accept any of the three ways a document spells textures and return ``{slot: TextureSpec}``.

    ``textures`` arrives as a dict ``{slot: cfg}``, as a list of ``{"slot": ..., ...}`` records
    (which is what every generator in this repo actually authors), or as a list of bare kind
    names. The list form used to be handled only inside ``MaterialSpec.from_dict``, while
    ``vehicles._mat`` assigns attributes straight onto a spec -- so a material built the
    idiomatic way kept ``textures`` as a list, and every renderer that does ``spec.textures[slot]``
    silently found nothing. That is why the window grids never appeared: the data was there, in a
    list, unread.
    """
    out: dict[str, dict] = {}
    if isinstance(textures, dict):
        items = list(textures.items())
        pairs = []
        for k, v in items:
            if isinstance(v, (str,)):
                pairs.append((k, {"kind": v}))
            elif isinstance(v, dict):
                cfg = dict(v)
                cfg.setdefault("kind", cfg.pop("type", None) or str(k))
                pairs.append((k, cfg))
            elif is_dataclass(v) and not isinstance(v, type):
                pairs.append((k, asdict(v)))
            else:
                pairs.append((k, {"kind": str(v)}))
    else:
        pairs = []
        # A list of bare kind names ("textures": ["checker", "marble"]) has no slot to bind to.
        # Rather than dropping all but the last, they are placed in a fixed order of appearance --
        # colour, then roughness, then the two normal slots -- which is the order people mean it.
        free = ["base_color", "roughness", "bump", "normal"]
        for t in (textures or []):
            if isinstance(t, str):
                slot = free.pop(0) if free else "base_color"
                pairs.append((slot, {"kind": t}))
                continue
            if is_dataclass(t) and not isinstance(t, type):
                t = asdict(t)
            if not isinstance(t, dict):
                continue
            cfg = dict(t)
            slot = cfg.pop("slot", None) or cfg.get("type") or cfg.get("kind") or "base_color"
            if "type" in cfg:
                cfg.setdefault("kind", cfg["type"])
            pairs.append((str(slot), cfg))
    for slot, cfg in pairs:
        if slot not in slots:                       # tolerate the odd synonym, drop the nonsense
            slot = {"opacity": "alpha", "color": "base_color", "rough": "roughness"}.get(slot, slot)
        if slot not in slots:
            continue
        prev = out.get(slot, {})
        merged = dict(prev) if isinstance(prev, dict) else {}
        merged.update(cfg)
        out[slot] = TextureSpec.from_dict(merged)
    return out


@dataclass
class MaterialSpec:
    """Physically based material description with procedural texture slots.

    Field names deliberately mirror Blender 4.x Principled BSDF socket names so the mapping
    in :mod:`kartik.backends.blender` is a lookup rather than a translation.
    """

    name: str = "material"
    base_color: list[float] = field(default_factory=lambda: [0.8, 0.8, 0.8])
    metallic: float = 0.0
    roughness: float = 0.5
    specular: float = 0.5
    specular_tint: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    ior: float = 1.45
    alpha: float = 1.0
    transmission: float = 0.0
    thickness: float = 0.01
    coat: float = 0.0
    coat_roughness: float = 0.03
    sheen: float = 0.0
    sheen_tint: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    anisotropic: float = 0.0
    anisotropic_rotation: float = 0.0
    subsurface: float = 0.0
    subsurface_radius: list[float] = field(default_factory=lambda: [0.01, 0.01, 0.01])
    subsurface_scale: float = 0.05
    emission_color: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    emission_strength: float = 0.0
    clearcoat: float = 0.0  # alias for coat, accepted for authoring convenience
    normal_strength: float = 1.0
    bump_height: float = 0.0
    displacement: float = 0.0
    displacement_midlevel: float = 0.5
    backface_culling: bool = False
    blend_mode: str = "opaque"      # opaque|clip|blend|hashed
    shadow_color: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    textures: dict[str, Any] = field(default_factory=dict)
    presets: list[str] = field(default_factory=list)
    custom: dict = field(default_factory=dict)

    SLOTS = (
        "base_color", "roughness", "metallic", "normal", "bump", "displacement", "alpha",
        "emission", "coat", "subsurface", "ior", "specular", "anisotropic", "transmission",
        "sheen", "thickness", "ambient_occlusion",
    )
    BLEND_MODES = ("opaque", "clip", "blend", "hashed")

    def __post_init__(self):
        self.base_color = _color(self.base_color)
        self.emission_color = _color(self.emission_color, default=(1, 1, 1))
        self.specular_tint = _color(self.specular_tint, default=(1, 1, 1))
        self.sheen_tint = _color(self.sheen_tint, default=(1, 1, 1))
        self.shadow_color = _color(self.shadow_color, default=(0, 0, 0))
        self.metallic = _range("material.metallic", self.metallic, 0, 1)
        self.roughness = _range("material.roughness", self.roughness, 0.0, 1.0)
        self.specular = _range("material.specular", self.specular, 0, 1)
        self.alpha = _range("material.alpha", self.alpha, 0, 1)
        self.transmission = _range("material.transmission", self.transmission, 0, 1)
        self.coat = _range("material.coat", self.coat or self.clearcoat, 0, 1)
        self.clearcoat = self.coat
        self.sheen = _range("material.sheen", self.sheen, 0, 1)
        self.anisotropic = _range("material.anisotropic", self.anisotropic, 0, 1)
        self.subsurface = _range("material.subsurface", self.subsurface, 0, 1)
        self.emission_strength = _range("material.emission_strength", self.emission_strength, 0, 1e6)
        self.ior = _range("material.ior", self.ior, 1.0, 4.0)
        self.normal_strength = _range("material.normal_strength", self.normal_strength, 0, 5)
        self.blend_mode = _enum("material.blend_mode", self.blend_mode, self.BLEND_MODES)
        if self.subsurface > 0 and self.alpha < 1.0:
            raise ValidationError("material cannot be both subsurface and transparent")
        self.textures = normalise_textures(self.textures, self.SLOTS)

    @property
    def is_emissive(self) -> bool:
        return self.emission_strength > 0

    @property
    def is_transmissive(self) -> bool:
        return self.transmission > 0 or self.ior > 1.001 and self.alpha < 1.0

    @classmethod
    def from_dict(cls, d) -> "MaterialSpec":
        if isinstance(d, str):
            from .presets import material_preset

            return material_preset(d)
        if is_dataclass(d) and not isinstance(d, type):
            d = asdict(d)          # a MaterialSpec/TextureSpec instance is valid input, not an error
        data = dict(d or {})
        # allow {"pbr": {...}} nesting and "kind"/"type" aliases
        inner = _pick(data, "pbr", "inputs")
        if isinstance(inner, dict):
            base = {k: v for k, v in data.items() if k not in ("pbr", "inputs")}
            base.update(inner)
            data = base
        if "color" in data and "base_color" not in data:
            data["base_color"] = data.pop("color")
        if "emission" in data and "emission_strength" not in data:
            data["emission_strength"] = data.pop("emission")
        data["textures"] = data.get("textures") or {}
        # Every declared field is legal input. This used to subtract {"presets"}, which silently
        # moved a real MaterialSpec field into `custom` on the first load -- the document then
        # differed from the one that produced it, so ``scene.get`` -> ``scene.set`` was not a no-op.
        allowed = {f.name for f in fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            data.setdefault("custom", {}).update({k: data.pop(k) for k in list(unknown)})
        return cls(**data)


# --------------------------------------------------------------------------- geometry

@dataclass
class MeshSpec:
    """Indexed triangle/polygon mesh with optional UVs and per-loop data.

    Vertex/face buffers are stored as numpy float32/int32 in memory and serialised as
    base64+zlib blobs so a 100k-triangle mesh stays small on the wire.
    """

    verts: Any = None       # (N,3) float32
    faces: Any = None       # list of index tuples OR flat (M*4) int32 padded with -1
    uvs: Any = None         # (N,2) or (loops,2) float32
    face_materials: Any = None
    smooth: bool = True
    name: str = "mesh"
    auto_normals: bool = True

    def __post_init__(self):
        if self.verts is not None:
            self.verts = np.asarray(self.verts, dtype=np.float32).reshape(-1, 3)
        if self.faces is not None:
            f = self.faces
            if isinstance(f, (list, tuple)) and f and isinstance(f[0], int):
                f = np.asarray(f, dtype=np.int32).reshape(-1, 4)
            self.faces = np.asarray(f, dtype=np.int32)
            if self.faces.ndim == 2 and self.faces.shape[1] == 3:
                pad = np.full((self.faces.shape[0], 1), -1, dtype=np.int32)
                self.faces = np.concatenate([self.faces, pad], axis=1)
        if self.uvs is not None:
            self.uvs = np.asarray(self.uvs, dtype=np.float32)

    # -- numpy may not be imported above; guard at class level
    @property
    def tri_count(self) -> int:
        if self.faces is None:
            return 0
        tris = 0
        for face in self.faces:
            n = int(np.count_nonzero(np.asarray(face) >= 0))
            tris += max(0, n - 2)
        return tris

    @property
    def vert_count(self) -> int:
        return 0 if self.verts is None else int(len(self.verts))

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self.verts is None or len(self.verts) == 0:
            return None
        return self.verts.min(axis=0), self.verts.max(axis=0)

    def triangles(self):
        """Fan-triangulate n-gons into an (T,3) int32 array."""
        if self.faces is None or len(self.faces) == 0:
            return np.zeros((0, 3), dtype=np.int32)
        out: list[tuple[int, int, int]] = []
        for face in self.faces:
            idx = [int(i) for i in face if i >= 0]
            for k in range(1, len(idx) - 1):
                out.append((idx[0], idx[k], idx[k + 1]))
        return np.asarray(out, dtype=np.int32) if out else np.zeros((0, 3), dtype=np.int32)

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"name": self.name, "smooth": self.smooth}
        if self.verts is not None:
            d["verts"] = _pack(self.verts)
        if self.faces is not None:
            d["faces"] = _pack(self.faces)
        if self.uvs is not None:
            d["uvs"] = _pack(self.uvs)
        if self.face_materials is not None:
            d["face_materials"] = np.asarray(self.face_materials).tolist()
        return d

    @classmethod
    def from_dict(cls, d) -> "MeshSpec":
        if isinstance(d, MeshSpec):
            return d
        data = dict(d or {})
        for k in ("verts", "faces", "uvs"):
            if k in data:
                data[k] = _unpack(data[k])
        return cls(**{k: v for k, v in data.items() if k in {f.name for f in fields(cls)}})


def _pack(a) -> dict:
    """numpy array -> compact base64(zlib(float32/int32)) transport form."""
    arr = np.asarray(a)
    dtype = "f4" if arr.dtype.kind == "f" else "i4"
    arr = arr.astype(np.float32 if dtype == "f4" else np.int32)
    blob = zlib.compress(arr.tobytes(order="C"), 6)
    return {"__ndarray__": base64.b64encode(blob).decode("ascii"), "dtype": dtype,
            "shape": list(arr.shape), "zlib": True}


def _unpack(value):
    if isinstance(value, dict) and "__ndarray__" in value:
        raw = zlib.decompress(base64.b64decode(value["__ndarray__"]))
        dt = np.float32 if value.get("dtype", "f4") == "f4" else np.int32
        arr = np.frombuffer(raw, dtype=dt)
        shape = tuple(value.get("shape") or (-1,))
        return arr.reshape(shape) if shape else arr
    return value


# --------------------------------------------------------------------------- animation

@dataclass
class KeyframeSpec:
    frame: float
    value: Any
    interpolation: str = "bezier"   # bezier|linear|constant|ease_in|ease_out|ease|back|bounce
    handle_left: float | None = None
    handle_right: float | None = None
    easing: str = "linear"

    def __post_init__(self):
        self.frame = float(self.frame)
        self.interpolation = _enum(
            "keyframe.interpolation", self.interpolation,
            ("bezier", "linear", "constant", "ease", "back", "bounce", "elastic", "expo"),
        )


@dataclass
class FCurveSpec:
    """Animation channel: ``data_path`` addresses a property, e.g. ``location[0]``."""

    data_path: str
    keys: list[KeyframeSpec] = field(default_factory=list)
    extrapolation: str = "hold"     # hold|cycle|cycle_relative|mirror
    modifier: dict | None = None    # noise/frequency modifiers applied post-evaluation

    def __post_init__(self):
        self.keys = [k if isinstance(k, KeyframeSpec) else KeyframeSpec(**k) for k in self.keys]
        self.keys.sort(key=lambda k: k.frame)
        self.extrapolation = _enum(
            "fcurve.extrapolation", self.extrapolation,
            ("hold", "cycle", "cycle_relative", "mirror"),
        )

    def evaluate(self, frame: float) -> float:
        return evaluate_fcurve(self, frame)


# --------------------------------------------------------------------------- objects

@dataclass
class ObjectSpec:
    """Any node in the scene graph: geometry, light, camera or empty (controller)."""

    name: str = "object"
    kind: str = "mesh"              # mesh|light|camera|empty|curve
    parent: str | None = None
    collection: str = "Scene Collection"
    location: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_euler: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    scale: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    quaternion: list[float] | None = None
    visible: bool = True
    hide_render: bool = False
    show_in_preview: bool = True
    material: str | None = None
    materials: list[str] = field(default_factory=list)   # slot order
    mesh: MeshSpec | None = None
    primitive: str | None = None
    params: dict = field(default_factory=dict)
    modifiers: list[dict] = field(default_factory=list)
    shape: dict = field(default_factory=dict)            # procedural shape args alias
    light: dict = field(default_factory=dict)
    camera: dict = field(default_factory=dict)
    physics: dict = field(default_factory=dict)
    constraints: list[dict] = field(default_factory=list)
    fcurves: list[FCurveSpec] = field(default_factory=list)
    lod: dict = field(default_factory=dict)              # decimation/streaming hints
    custom: dict = field(default_factory=dict)

    KINDS = ("mesh", "light", "camera", "empty", "curve", "volume")

    def __post_init__(self):
        self.kind = _enum("object.kind", self.kind, self.KINDS)
        self.location = [float(x) for x in mathx.vec3(self.location)]
        self.rotation_euler = [float(x) for x in mathx.vec3(self.rotation_euler)]
        self.scale = [float(x) for x in mathx.vec3(self.scale, default=1.0)]
        if not self.name or not str(self.name).strip():
            raise ValidationError("object.name must be non-empty")
        self.name = str(self.name)
        if self.kind == "light":
            from .lights import normalize_light

            self.light = normalize_light(self.light)
        if self.kind == "camera":
            from .camera import normalize_camera

            self.camera = normalize_camera(self.camera)
        if self.mesh is not None and not isinstance(self.mesh, MeshSpec):
            self.mesh = MeshSpec.from_dict(self.mesh)
        self.fcurves = [f if isinstance(f, FCurveSpec) else FCurveSpec(**f) for f in self.fcurves]

    # -- transforms ---------------------------------------------------------
    @property
    def matrix_basis(self) -> np.ndarray:
        return mathx.compose_matrix(self.location, self.rotation_euler, self.scale, self.quaternion)

    def set_direction(self, target, up=(0.0, 0.0, 1.0)):
        """Aim +Z? no: Blender cameras look down -Z. Sets rotation so the object faces *target*."""
        m = mathx.mat4_look_at(self.location, target, up)
        self.rotation_euler = _mat_to_euler(m)
        return self

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "kind": self.kind,
            "location": self.location,
            "rotation_euler": self.rotation_euler,
            "scale": self.scale,
            "collection": self.collection,
            "visible": self.visible,
        }
        for k in ("parent", "hide_render", "show_in_preview", "material", "primitive", "mesh",
                  "quaternion"):
            v = getattr(self, k)
            if v not in (None, False):
                d[k] = v.to_dict() if isinstance(v, MeshSpec) else v
        for k in ("params", "shape", "light", "camera", "physics", "custom", "lod"):
            v = getattr(self, k)
            if v:
                d[k] = v
        if self.materials:
            d["materials"] = self.materials
        if self.modifiers:
            d["modifiers"] = self.modifiers
        if self.constraints:
            d["constraints"] = self.constraints
        if self.fcurves:
            d["fcurves"] = [asdict(f) for f in self.fcurves]
        return d

    @classmethod
    def from_dict(cls, d) -> "ObjectSpec":
        data = dict(d or {})
        if "type" in data and "kind" not in data:
            data["kind"] = data.pop("type")
        if "transform" in data and isinstance(data["transform"], dict):
            t = data.pop("transform")
            for k in ("location", "rotation", "rotation_euler", "scale"):
                if k in t:
                    data["rotation_euler" if k == "rotation" else k] = t[k]
        if "geometry" in data and "primitive" not in data and "mesh" not in data:
            g = data.pop("geometry")
            if isinstance(g, str):
                data["primitive"] = g
            elif isinstance(g, dict):
                data["primitive"] = g.get("type") or g.get("primitive") or "cube"
                data["params"] = {**g.get("params", {}), **{k: v for k, v in g.items() if k not in ("type", "primitive", "params")}}
        if "material" in data and isinstance(data["material"], dict):
            m = MaterialSpec.from_dict(data["material"])
            data["material"] = m.name
            data.setdefault("custom", {})["_inline_material"] = m.to_dict()
        allowed = {f.name for f in fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            data.setdefault("custom", {}).update({k: data.pop(k) for k in list(unknown)})
        return cls(**data)


def _mat_to_euler(m) -> list[float]:
    _, _, e = mathx.decompose_matrix(np.asarray(m, dtype=np.float64))
    return [float(x) for x in e]


# --------------------------------------------------------------------------- world / render

@dataclass
class WorldSpec:
    """Environment: background colour/strength, optional HDRI, volumetrics, mist."""

    color: list[float] = field(default_factory=lambda: [0.02, 0.02, 0.03])
    strength: float = 1.0
    hdri: str | None = None
    hdri_rotation: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    sun_from_hdri: bool = False
    sky: dict | None = None          # Nishita sky texture: {sun_elevation, sun_rotation, ...}
    volume: dict | None = None       # {density, anisotropy, color, step_rate}
    mist: dict | None = None
    background_blur: float = 0.0

    def __post_init__(self):
        self.color = _color(self.color, default=(0.02, 0.02, 0.03))
        self.strength = _range("world.strength", self.strength, 0.0, 1e4)
        self.hdri_rotation = [float(x) for x in mathx.vec3(self.hdri_rotation)]


@dataclass
class RenderSettings:
    """Engine selection plus the quality/cost knobs the pipeline tunes automatically."""

    engine: str = "cycles"             # cycles|eevee|workbench|preview
    device: str = "auto"               # auto|cpu|gpu
    samples: int = 128
    preview_samples: int = 16
    adaptive_sampling: bool = True
    adaptive_threshold: float = 0.01
    denoise: bool = True
    denoiser: str = "OPENIMAGEDENOISE"  # OPENIMAGEDENOISE|OPTIX
    resolution: list[int] = field(default_factory=lambda: [1920, 1080])
    percentage: int = 100
    # If True, a tight memory budget may render *below* `percentage` to fit. If False (the default)
    # the authored resolution is honoured exactly. This exists because a memory plan that rescales
    # output geometry is harmless for a single preview and fatal for an animation: it produced frames
    # at 50%, 53%, 90%, 99% inside one shot, which no encoder can ingest and which makes denoise,
    # bloom radius and grain look different from frame to frame. The pipeline does its own explicit
    # pixels->percentage conversion for previews, so opting out costs nothing there.
    auto_resolution: bool = False
    fps: int = 24
    frame_start: int = 1
    frame_end: int = 1
    film_transparent: bool = False
    use_motion_blur: bool = False
    shutter: float = 0.5
    color_management: str = "AgX"      # AgX|Filmic|Standard|Khronos PBR Neutral
    look: str = "None"
    exposure: float = 0.0
    gamma: float = 1.0
    max_bounces: int = 8
    diffuse_bounces: int = 3
    glossy_bounces: int = 4
    transmission_bounces: int = 8
    volume_bounces: int = 0
    clamp_indirect: float = 0.0
    clamp_direct: float = 0.0
    caustics: bool = False
    persistent_data: bool = True
    use_bvh_refit: bool = True
    max_duration: float = 0.0          # seconds per frame hard cap (0 = unlimited)
    format: str = "PNG"                # PNG|JPEG|OPEN_EXR_MULTILAYER|TGA|BMP
    filepath: str = "out/render"
    quality: int = 95                  # JPEG quality / EXR compression hint
    threads: int = 0                   # 0 = all
    simplify: dict = field(default_factory=dict)
    bloom: dict = field(default_factory=dict)
    volumetrics: dict = field(default_factory=dict)
    custom: dict = field(default_factory=dict)

    ENGINES = ("cycles", "eevee", "workbench", "preview", "viewport")
    FORMATS = ("PNG", "JPEG", "OPEN_EXR", "OPEN_EXR_MULTILAYER", "TGA", "BMP", "WEBP")

    def __post_init__(self):
        self.engine = _enum("render.engine", str(self.engine).lower(), self.ENGINES)
        self.device = _enum("render.device", str(self.device).lower(), ("auto", "cpu", "gpu", "cuda", "optix", "metal", "hip", "oneapi"))
        self.samples = int(_range("render.samples", self.samples, 1, 100000))
        self.preview_samples = int(_range("render.preview_samples", self.preview_samples, 1, 4096))
        self.denoiser = _enum("render.denoiser", str(self.denoiser).upper(), ("OPENIMAGEDENOISE", "OPTIX"))
        res = list(self.resolution or [1920, 1080])
        if len(res) != 2:
            raise ValidationError("render.resolution must be [width, height]")
        self.resolution = [int(_range(f"render.resolution.{i}", res[i], 1, 8192)) for i in (0, 1)]
        self.percentage = int(_range("render.percentage", self.percentage, 1, 100))
        self.fps = int(_range("render.fps", self.fps, 1, 240))
        self.format = _enum("render.format", str(self.format).upper(), self.FORMATS)
        self.color_management = _enum(
            "render.color_management", str(self.color_management),
            ("AgX", "Filmic", "Standard", "Khronos PBR Neutral", "Khronos PBR to Rec.709 (Movie)"),
        )
        self.quality = int(_range("render.quality", self.quality, 0, 100))
        self.max_bounces = int(_range("render.max_bounces", self.max_bounces, 0, 32))
        self.adaptive_threshold = _range("render.adaptive_threshold", self.adaptive_threshold, 1e-4, 1.0)

    @property
    def width(self) -> int:
        return int(round(self.resolution[0] * self.percentage / 100))

    @property
    def height(self) -> int:
        return int(round(self.resolution[1] * self.percentage / 100))

    @property
    def pixel_count(self) -> int:
        return self.width * self.height

    @property
    def frame_range(self) -> range:
        return range(int(self.frame_start), int(self.frame_end) + 1)


@dataclass
class MemoryPolicy:
    """Explicit resource envelope.  ``0`` means *auto-detect from the machine/cgroup*."""

    ram_budget_mb: int = 0
    vram_budget_mb: int = 0
    max_texture_mb: int = 0
    chunk_frames: int = 0            # frames per worker process before recycle (0 = auto)
    worker_recycle_frames: int = 0
    tile_size: int = 0               # 0 = auto (whole frame / adaptive)
    stream_assets: bool = True
    mip_limit: int = 0               # 0 = auto from resolution
    compression: str = "zlib"        # zlib|zstd|none
    out_of_core: bool = False
    low_memory_mode: bool = False
    cache_dir: str | None = None
    max_pixels_per_pass: int = 0
    budget_margin: float = 0.15      # keep 15% headroom for engine overhead

    def __post_init__(self):
        for k in ("ram_budget_mb", "vram_budget_mb", "max_texture_mb", "chunk_frames",
                  "worker_recycle_frames", "tile_size", "mip_limit", "max_pixels_per_pass"):
            v = int(getattr(self, k) or 0)
            if v < 0:
                raise ValidationError(f"memory.{k} must be >= 0 (0 = auto)")
            setattr(self, k, v)
        self.budget_margin = _range("memory.budget_margin", self.budget_margin, 0.0, 0.9)
        self.compression = _enum("memory.compression", self.compression, ("zlib", "zstd", "none"))


# --------------------------------------------------------------------------- pipeline

@dataclass
class ShotSpec:
    """A timeline segment: camera, frame range, grading and optional per-shot overrides."""

    name: str = "shot"
    camera: str | None = None
    frame_start: int = 1
    frame_end: int = 60
    transition: str = "cut"
    grade: dict = field(default_factory=dict)
    samples: int | None = None
    resolution: list[int] | None = None
    description: str = ""

    def __post_init__(self):
        self.frame_start = int(self.frame_start)
        self.frame_end = int(self.frame_end)
        if self.frame_end < self.frame_start:
            raise ValidationError(f"shot {self.name}: frame_end before frame_start")
        if self.resolution is not None and len(self.resolution) != 2:
            raise ValidationError("shot.resolution must be [width, height]")


@dataclass
class PipelineSpec:
    """End-to-end production instructions (render -> grade -> encode -> package)."""

    output_dir: str = "out"
    prefix: str = "kartik"
    encode: dict = field(default_factory=lambda: {"codec": "h264", "crf": 18, "preset": "medium"})
    audio: str | None = None
    shots: list[ShotSpec] = field(default_factory=list)
    post: dict = field(default_factory=dict)     # bloom/grain/vignette/lut/grade
    upscale: dict = field(default_factory=dict)  # {'factor':2,'method':'lanczos'}
    sequences: list[dict] = field(default_factory=list)  # multi-camera render passes
    auto: bool = True                            # let profiles pick sane quality/cost
    profile: str = "balanced"                    # draft|balanced|high|cinema|preview

    PROFILES = ("preview", "draft", "balanced", "high", "cinema")

    def __post_init__(self):
        self.profile = _enum("pipeline.profile", self.profile, self.PROFILES)
        self.shots = [s if isinstance(s, ShotSpec) else ShotSpec(**s) for s in self.shots]


# --------------------------------------------------------------------------- scene document

@dataclass
class SceneSpec:
    """The complete, portable description of one KARTIK production."""

    name: str = "kartik_scene"
    version: int = SCENE_VERSION
    units: str = "metric"
    fps: int = 24
    frame_start: int = 1
    frame_end: int = 1
    objects: list[ObjectSpec] = field(default_factory=list)
    materials: dict[str, MaterialSpec] = field(default_factory=dict)
    world: WorldSpec = field(default_factory=WorldSpec)
    render: RenderSettings = field(default_factory=RenderSettings)
    memory: MemoryPolicy = field(default_factory=MemoryPolicy)
    pipeline: PipelineSpec = field(default_factory=PipelineSpec)
    camera: str | None = None
    collections: dict[str, list[str]] = field(default_factory=dict)
    globals: dict = field(default_factory=dict)
    custom: dict = field(default_factory=dict)

    # -- object/material lookup --------------------------------------------
    def object(self, name: str) -> ObjectSpec:
        for o in self.objects:
            if o.name == name:
                return o
        raise ValidationError(f"no object named {name!r}", detail=sorted(o.name for o in self.objects))

    def has_material(self, name: str) -> bool:
        return name in self.materials

    def has_object(self, name: str) -> bool:
        return any(o.name == name for o in self.objects)

    def object_names(self) -> list[str]:
        return [o.name for o in self.objects]

    def material(self, name: str, create: bool = True) -> MaterialSpec:
        m = self.materials.get(name)
        if m is None and create:
            m = MaterialSpec(name=name)
            self.materials[name] = m
        elif m is None:
            raise ValidationError(f"no material named {name!r}", detail=sorted(self.materials))
        return m

    def cameras(self) -> list[ObjectSpec]:
        return [o for o in self.objects if o.kind == "camera"]

    def lights(self) -> list[ObjectSpec]:
        return [o for o in self.objects if o.kind == "light"]

    def active_camera(self) -> ObjectSpec | None:
        cams = self.cameras()
        if not cams:
            return None
        if self.camera:
            for c in cams:
                if c.name == self.camera:
                    return c
        return cams[0]

    # -- serialisation ------------------------------------------------------
    def to_dict(self, embed_geometry: bool = True, compact: bool = False) -> dict:
        d: dict[str, Any] = {
            "format": SCENE_FORMAT,
            "version": self.version,
            "name": self.name,
            "units": self.units,
            "fps": self.fps,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "world": asdict(self.world),
            "render": _plain(self.render),
            "memory": _plain(self.memory),
            "pipeline": {
                "output_dir": self.pipeline.output_dir,
                "prefix": self.pipeline.prefix,
                "encode": self.pipeline.encode,
                "audio": self.pipeline.audio,
                "post": self.pipeline.post,
                "upscale": self.pipeline.upscale,
                "auto": self.pipeline.auto,
                "profile": self.pipeline.profile,
                "shots": [asdict(s) for s in self.pipeline.shots],
                "sequences": self.pipeline.sequences,
            },
            "camera": self.camera,
            "collections": self.collections,
            "globals": self.globals,
            "custom": self.custom,
            "materials": {k: _plain(v) for k, v in self.materials.items()},
            "objects": [],
        }
        for o in self.objects:
            od = o.to_dict()
            if not embed_geometry:
                od.pop("mesh", None)
            d["objects"].append(od)
        if compact:
            _strip_defaults(d)
        return d

    def to_json(self, indent: int | None = None, embed_geometry: bool = True) -> str:
        return json.dumps(self.to_dict(embed_geometry=embed_geometry), indent=indent,
                          ensure_ascii=True, allow_nan=True, sort_keys=False, default=_json_default)

    def to_bytes(self, level: int = 6) -> bytes:
        """Binary container: zlib'd UTF-8 JSON with a magic header (compact disk form)."""
        payload = zlib.compress(self.to_json().encode("utf-8"), level)
        return b"KSN1" + len(payload).to_bytes(8, "little") + payload

    @classmethod
    def from_bytes(cls, blob: bytes) -> "SceneSpec":
        if blob[:4] == b"KSN1":
            n = int.from_bytes(blob[4:12], "little")
            blob = zlib.decompress(blob[12 : 12 + n])
        return cls.from_json(blob.decode("utf-8") if isinstance(blob, bytes) else blob)

    @classmethod
    def from_json(cls, text: str | bytes) -> "SceneSpec":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:  # pragma: no cover - surfaced to agent
            raise ValidationError(f"scene JSON is not parseable: {e}") from e
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "SceneSpec":
        if not isinstance(data, dict):
            raise ValidationError("scene document must be a JSON object")
        fmt = data.get("format", SCENE_FORMAT)
        if fmt != SCENE_FORMAT:
            raise ValidationError(f"unsupported scene format {fmt!r} (expected {SCENE_FORMAT!r})")
        ver = int(data.get("version", 1))
        if ver > SCENE_VERSION:
            raise ValidationError(f"scene version {ver} is newer than this build supports ({SCENE_VERSION})")
        kwargs: dict[str, Any] = {}
        for key in ("name", "units", "fps", "frame_start", "frame_end", "camera",
                    "collections", "custom", "globals"):
            if key in data and data[key] is not None:
                kwargs[key] = data[key]
        kwargs["version"] = SCENE_VERSION
        if "world" in data:
            kwargs["world"] = _construct(WorldSpec, data["world"])
        if "render" in data:
            kwargs["render"] = _construct(RenderSettings, data["render"])
        if "memory" in data:
            kwargs["memory"] = _construct(MemoryPolicy, data["memory"])
        if "pipeline" in data:
            p = dict(data["pipeline"] or {})
            p["shots"] = [_construct(ShotSpec, s) for s in p.get("shots", [])]
            kwargs["pipeline"] = _construct(PipelineSpec, p)
        mats: dict[str, MaterialSpec] = {}
        raw_mats = data.get("materials", {})
        if isinstance(raw_mats, list):
            raw_mats = {m.get("name", f"material_{i}"): m for i, m in enumerate(raw_mats)}
        for name, md in raw_mats.items():
            m = MaterialSpec.from_dict({**md, "name": md.get("name", name)})
            mats[m.name] = m
        kwargs["materials"] = mats
        objs = []
        for i, od in enumerate(data.get("objects", []) or []):
            ob = ObjectSpec.from_dict(od)
            if not ob.name:
                ob.name = f"object_{i}"
            objs.append(ob)
        kwargs["objects"] = objs
        # scene-level fps/frame aliases written by older tooling
        if "animation" in data and isinstance(data["animation"], dict):
            an = data["animation"]
            kwargs["fps"] = an.get("fps", kwargs.get("fps", 24))
            kwargs["frame_start"] = an.get("frame_start", kwargs.get("frame_start", 1))
            kwargs["frame_end"] = an.get("frame_end", kwargs.get("frame_end", 1))
        return cls(**kwargs)

    # -- construction shortcuts --------------------------------------------
    def unique_name(self, base: str) -> str:
        """Return ``base``, or ``base.001``/``.002``... if the name is already taken.

        Object names are the addressing scheme for the whole agent API (``kas.move("cube", ...)``), so
        two objects called ``backdrop`` make one of them unreachable. Blender resolves this by renaming
        on creation; KAS does the same so a rig merged into a scene cannot silently collide.
        """
        name = str(base or "object")
        taken = {o.name for o in self.objects}
        if name not in taken:
            return name
        for i in range(1, 1000):
            cand = f"{name}.{i:03d}"
            if cand not in taken:
                return cand
        raise ValidationError(f"cannot find a free name for {base!r}")

    def add(self, obj: ObjectSpec) -> ObjectSpec:
        if self.has_object(obj.name):
            n = 2
            while self.has_object(f"{obj.name}.{n:03d}"):
                n += 1
            obj.name = f"{obj.name}.{n:03d}"
        self.objects.append(obj)
        self.collections.setdefault(obj.collection, []).append(obj.name)
        return obj

    def add_material(self, mat: MaterialSpec) -> MaterialSpec:
        self.materials[mat.name] = mat
        return mat

    def remove_object(self, name: str) -> bool:
        before = len(self.objects)
        self.objects = [o for o in self.objects if o.name != name]
        for names in self.collections.values():
            if name in names:
                names.remove(name)
        return len(self.objects) != before

    def copy(self) -> "SceneSpec":
        return SceneSpec.from_dict(json.loads(self.to_json()))

    # -- validation ---------------------------------------------------------
    def duplicate_names(self) -> list[str]:
        seen, dupes = set(), set()
        for o in self.objects:
            if o.name in seen:
                dupes.add(o.name)
            seen.add(o.name)
        return sorted(dupes)

    def validate(self, *, strict: bool = True) -> list[str]:
        """Return (or raise) a list of human+machine readable problems."""
        problems: list[str] = []
        seen: set[str] = set()
        for o in self.objects:
            if o.name in seen:
                problems.append(f"duplicate object name {o.name!r}")
            seen.add(o.name)
            if o.kind == "mesh" and o.mesh is None and not o.primitive and not o.modifiers:
                if not o.params and not o.shape:
                    problems.append(f"mesh object {o.name!r} has neither geometry nor a primitive")
            for slot in [o.material, *o.materials]:
                if slot and slot not in self.materials:
                    problems.append(f"object {o.name!r} references undefined material {slot!r}")
            if o.parent and o.parent not in seen and not any(x.name == o.parent for x in self.objects):
                problems.append(f"object {o.name!r} has unknown parent {o.parent!r}")
            if o.kind == "mesh" and o.mesh is not None:
                if o.mesh.verts is None or o.mesh.faces is None:
                    problems.append(f"object {o.name!r} mesh is missing verts/faces")
                else:
                    vmax = int(o.mesh.faces.max(initial=0))
                    if vmax >= len(o.mesh.verts):
                        problems.append(
                            f"object {o.name!r} mesh face index {vmax} >= vertex count {len(o.mesh.verts)}"
                        )
        cams = self.cameras()
        if self.camera and not any(c.name == self.camera for c in cams):
            problems.append(f"active camera {self.camera!r} is not a camera object")
        if strict and not cams:
            problems.append("scene has no camera (nothing will be visible in a render)")
        if strict and not self.lights() and self.world.strength <= 0.001:
            problems.append("scene has no lights and a dark world -- the render will be black")
        if self.frame_end < self.frame_start:
            problems.append("frame_end is before frame_start")
        if strict and problems:
            raise ValidationError(problems[0], detail={"problems": problems})
        return problems

    # -- structured op log --------------------------------------------------
    def apply_ops(self, ops: Sequence[dict]) -> list[Any]:
        """Apply compact structured operations (see :mod:`kartik.ai.commands`)."""
        from .ops import apply_op

        results = []
        for i, op in enumerate(ops):
            try:
                results.append(apply_op(self, op))
            except ValidationError as e:
                raise ValidationError(f"op[{i}] {e.message}", detail=e.detail) from e
        return results

    # -- analysis (used by budgets & the agent) -----------------------------
    def signature(self) -> str:
        """Cheap content hash used to decide whether a compiled bpy scene must be rebuilt.

        Meshes are summarised by vertex count and a float checksum rather than hashed byte-wise:
        the backends call this per frame, and a 100k-triangle scene still has to cost microseconds.
        It is a *staleness detector*, not a cryptographic digest -- any scene edit changes it.
        """
        h = zlib.crc32(b"KAS-SIG-1")
        # `camera` is deliberately NOT part of the hash. Choosing which camera renders is a
        # scene property, not a geometry edit: leaving it in the signature made every shot change
        # look like a scene rebuild, which on a 1000-tower city costs ~220 s of Cycles setup per
        # shot. The backend re-applies the active camera per frame instead.
        h = zlib.crc32(f"{self.name}|{self.frame_start}|{self.frame_end}".encode(), h)
        for o in self.objects:
            h = zlib.crc32(
                f"{o.name}/{o.kind}/{o.visible}/{o.hide_render}/{o.parent}/"
                f"{[round(float(x), 5) for x in o.location]}/"
                f"{[round(float(x), 5) for x in o.rotation_euler]}/"
                f"{[round(float(x), 5) for x in o.scale]}/{o.quaternion}/"
                f"{o.primitive}/{sorted((k, repr(v)) for k, v in (o.params or {}).items())}/"
                f"{o.material}/{o.materials}/{[m.get('type') for m in (o.modifiers or [])]}/"
                f"{sorted((k, repr(v)) for k, v in (o.light or {}).items())}/"
                f"{sorted((k, repr(v)) for k, v in (o.camera or {}).items())}/"
                f"{sorted((k, repr(v)) for k, v in (o.physics or {}).items())}/"
                f"{len(o.fcurves)}:{o.fcurves[0].keys[0].value if o.fcurves and o.fcurves[0].keys else ''}/"
                f"{o.lod}".encode(), h)
            m = o.mesh
            if m is not None and m.verts is not None:
                h = zlib.crc32(f"#{len(m.verts)}/{float(np.sum(m.verts)):.4f}"
                               f"/{int(np.sum(m.faces)) if m.faces is not None else 0}".encode(), h)
        for name in sorted(self.materials):
            m = self.materials[name]
            h = zlib.crc32(f"~{name}/{_plain(m)}".encode(), h)
        h = zlib.crc32(f"!/W{_plain(self.world)}!/R{_plain(self.render)}".encode(), h)
        return f"{h:08x}"

    def stats(self) -> dict:
        verts = tris = prims = 0
        kinds: dict[str, int] = {}
        bytes_geom = 0
        for o in self.objects:
            kinds[o.kind] = kinds.get(o.kind, 0) + 1
            if o.primitive:
                prims += 1
            if o.mesh is not None and o.mesh.verts is not None:
                verts += o.mesh.vert_count
                tris += o.mesh.tri_count
                bytes_geom += o.mesh.verts.nbytes + (o.mesh.faces.nbytes if o.mesh.faces is not None else 0)
        return {
            "objects": len(self.objects),
            "kinds": kinds,
            "vertices": verts,
            "triangles": tris,
            "primitives": prims,
            "materials": len(self.materials),
            "textures": sum(len(m.textures) for m in self.materials.values()),
            "geometry_bytes": bytes_geom,
            "lights": len(self.lights()),
            "cameras": len(self.cameras()),
            "fcurves": sum(len(o.fcurves) for o in self.objects),
            "frames": max(1, self.frame_end - self.frame_start + 1),
            "resolution": list(self.render.resolution),
            "engine": self.render.engine,
            "profile": self.pipeline.profile,
        }


def _plain(obj) -> dict:
    """asdict() that also converts nested TextureSpec/dataclasses and numpy arrays."""
    out = {}
    for f in fields(obj):
        v = getattr(obj, f.name)
        out[f.name] = _plain_value(v)
    return out


def _plain_value(v):
    if is_dataclass(v) and not isinstance(v, type):
        return _plain(v)
    if isinstance(v, MeshSpec):
        return v.to_dict()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _plain_value(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain_value(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def _construct(cls, data):
    if isinstance(data, cls):
        return data
    if not isinstance(data, dict):
        raise ValidationError(f"expected object for {cls.__name__}, got {type(data).__name__}")
    allowed = {f.name for f in fields(cls)}
    payload = {k: v for k, v in data.items() if k in allowed}
    extra = {k: v for k, v in data.items() if k not in allowed}
    inst = cls(**payload)
    if extra and hasattr(inst, "custom") and isinstance(inst.custom, dict):
        inst.custom.update(extra)
    return inst


def _strip_defaults(d: dict) -> None:  # pragma: no cover - size optimisation
    """Recursively drop keys whose value equals the dataclass default (smaller payloads)."""
    if not isinstance(d, dict):
        return
    for k in list(d.keys()):
        v = d[k]
        if isinstance(v, (dict, list)):
            _strip_defaults(v)
        if v in (None, False, "", [], {}, 0) and k not in ("frame_start", "frame_end"):
            d.pop(k, None)


# --------------------------------------------------------------------------- fcurve evaluation

def evaluate_fcurve(curve: FCurveSpec, frame: float) -> float:
    """Evaluate an f-curve at ``frame`` with Blender-compatible extrapolation."""
    keys = curve.keys
    if not keys:
        return 0.0
    if len(keys) == 1:
        return _scalar(keys[0].value)
    first, last = keys[0], keys[-1]
    f = float(frame)
    if f < first.frame:
        if curve.extrapolation == "cycle":
            period = last.frame - first.frame
            if period > 0:
                f = first.frame + (f - first.frame) % period
        elif curve.extrapolation == "mirror" and last.frame > first.frame:
            period = 2 * (last.frame - first.frame)
            f = first.frame + abs(((f - first.frame) % period) - (period / 2))
    elif f > last.frame:
        if curve.extrapolation == "cycle":
            period = last.frame - first.frame
            if period > 0:
                f = first.frame + (f - first.frame) % period
        elif curve.extrapolation == "cycle_relative" and period_ok(last, first):
            period = last.frame - first.frame
            cycles = math.floor((f - first.frame) / period)
            base = first.frame + (f - first.frame) % period
            delta = (last.value if isinstance(last.value, (int, float)) else 0) - (
                first.value if isinstance(first.value, (int, float)) else 0
            )
            return _scalar(_at(curve, base)) + cycles * delta
        elif curve.extrapolation == "mirror" and last.frame > first.frame:
            period = 2 * (last.frame - first.frame)
            f = first.frame + abs(((f - first.frame) % period) - (period / 2))
    return _scalar(_at(curve, f))


def period_ok(last, first) -> bool:
    return (last.frame - first.frame) > 0 and isinstance(last.value, (int, float)) \
        and isinstance(first.value, (int, float))


def _at(curve: FCurveSpec, f: float):
    keys = curve.keys
    if f <= keys[0].frame:
        return keys[0].value
    for i in range(len(keys) - 1):
        a, b = keys[i], keys[i + 1]
        if a.frame <= f <= b.frame:
            span = b.frame - a.frame
            if span <= 0 or b.interpolation == "constant":
                return a.value
            t = (f - a.frame) / span
            if b.interpolation == "linear":
                return _mix(a.value, b.value, t)
            if b.interpolation in ("ease", "back", "bounce", "elastic", "expo"):
                return _mix(a.value, b.value, mathx.easing(b.interpolation, t))
            # bezier with auto-handles (Blender's AUTO_CLAMPED_APPROX feel)
            s = mathx.smoothstep(t)
            hl, hr = a.handle_left, a.handle_right
            if hl is not None and hr is not None:
                # value-space handles -> cubic Bezier on the scalar channel
                p0 = _num(a.value)
                p1 = _num(a.value) + float(hr)
                p2 = _num(b.value) + float(hl if hl != 0 else 0)
                p3 = _num(b.value)
                u = 1 - s
                return u**3 * p0 + 3 * u * u * s * p1 + 3 * u * s * s * p2 + s**3 * p3
            return _mix(a.value, b.value, s)
    return keys[-1].value


def _num(v) -> float:
    if isinstance(v, (list, tuple)):
        return float(np.mean(v))
    return float(v)


def _scalar(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return np.asarray(v, dtype=np.float32)
    return float(v)


def _mix(a, b, t):
    if isinstance(a, (list, tuple, np.ndarray)) or isinstance(b, (list, tuple, np.ndarray)):
        return np.asarray(a, dtype=np.float32) * (1 - t) + np.asarray(b, dtype=np.float32) * t
    return a * (1.0 - t) + b * t


# --------------------------------------------------------------------------- factories

def new_scene(name: str = "kartik_scene", **overrides) -> SceneSpec:
    """Create an empty scene with sane production defaults."""
    scene = SceneSpec(name=name)
    for k, v in overrides.items():
        if not hasattr(scene, k):
            raise ValidationError(f"unknown scene attribute {k!r}")
        setattr(scene, k, v)
    return scene


def load_scene(path: str) -> SceneSpec:
    """Load ``.json``/``.kartik``/``.kartikz``/``.blend.json`` documents from disk."""
    with open(path, "rb") as fh:
        blob = fh.read()
    if blob[:4] == b"KSN1":
        return SceneSpec.from_bytes(blob)
    if blob[:2] == b"\x1f\x8b":  # gzip
        import gzip

        blob = gzip.decompress(blob)
    text = blob.decode("utf-8")
    return SceneSpec.from_json(text)


def save_scene(scene: SceneSpec, path: str, binary: bool | None = None) -> str:
    """Write the document; binary container is chosen by ``.kartik``/``.kartikz`` extension."""
    if binary is None:
        binary = path.endswith((".kartik", ".kartikz", ".bin"))
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    mode = "wb" if binary else "w"
    with open(path, mode) as fh:
        if binary:
            fh.write(scene.to_bytes())
        else:
            fh.write(scene.to_json(indent=1))
    return path
