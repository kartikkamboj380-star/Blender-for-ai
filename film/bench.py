"""Benchmark film render settings: find the quality/time point that fits 1440 frames.

Every configuration is written into ``spec.render`` (the document is the source of truth for the
backend), and the report records seconds-per-frame so the technical report can state the real cost.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kartik import city as C
from kartik import vehicles as V
from kartik.camera import aim_euler
from kartik.scene import ObjectSpec, SceneSpec
from kartik.studio import Studio

RES = tuple(int(v) for v in os.environ.get("RES", "1280x720").split("x"))
OUT = "out/film/bench"

CONFIGS = [
    {"tag": "A_s16_t0", "samples": 16, "adaptive_threshold": 0.15, "max_duration": 0.0},
    {"tag": "B_s24_t10", "samples": 24, "adaptive_threshold": 0.15, "max_duration": 10.0},
    {"tag": "C_s32_t18", "samples": 32, "adaptive_threshold": 0.10, "max_duration": 18.0},
    {"tag": "D_s48_t26", "samples": 48, "adaptive_threshold": 0.08, "max_duration": 26.0},
]


def bench_scene() -> SceneSpec:
    route = C.default_route()
    spec = SceneSpec(name="bench")
    C.build_city(spec, route, seed=7)
    V.build_car(spec, "car0", "pagani_huayra", position=route.position(30, -2.5, 0.0), heading=0.0)
    V.build_car(spec, "car1", "bugatti_chiron", position=route.position(56, 3.0, 0.0), heading=0.0)
    eye = route.position(92, -6.4, 1.15)
    tgt = route.position(24, 0.6, 0.9)
    spec.add(ObjectSpec(name="cam", kind="camera", location=eye, rotation_euler=aim_euler(eye, tgt),
                        camera={"lens": 35, "sensor_width": 36.0, "fstop": 2.8, "use_dof": True,
                                "focus_distance": round(math.dist(eye, tgt), 2)}))
    spec.camera = "cam"
    spec.frame_start = spec.frame_end = 1
    spec.render.use_motion_blur = True
    spec.render.shutter = 0.5
    # night-specific budget: short paths, clamped, no caustics, light tree on
    spec.render.max_bounces = 3
    spec.render.diffuse_bounces = 1
    spec.render.glossy_bounces = 2
    spec.render.transmission_bounces = 3
    spec.render.volume_bounces = 0
    spec.render.caustics = False
    spec.render.clamp_direct = 6.0
    spec.render.clamp_indirect = 3.0
    spec.render.persistent_data = True
    spec.render.adaptive_sampling = True
    spec.render.denoise = True
    return spec


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    rows = []
    spec = bench_scene()
    with Studio(name="bench", opts={"out": OUT}) as kas:
        kas.call("scene.set", {"scene": spec.to_dict()})
        for cfg in CONFIGS:
            spec.render.samples = cfg["samples"]
            spec.render.adaptive_threshold = cfg["adaptive_threshold"]
            spec.render.max_duration = cfg["max_duration"]
            kas.call("scene.set", {"scene": spec.to_dict()})
            t = time.time()
            rep = kas.still(frame=1, backend="blender", samples=cfg["samples"],
                            resolution=[RES[0], RES[1]], out=f"{OUT}/{cfg['tag']}.png")
            dt = time.time() - t
            rows.append({"tag": cfg["tag"], "seconds": round(dt, 2), **cfg})
            print(f"{cfg['tag']}: {dt:.1f} s/frame  (render {rep.get('render_seconds')})", flush=True)
    with open(f"{OUT}/bench.json", "w") as fh:
        json.dump({"resolution": list(RES), "configs": rows}, fh, indent=2)
    for r in rows:
        print(f"{r['tag']:12s} {r['seconds']:6.1f} s/frame  -> 1440 frames = {r['seconds']*1440/3600:.1f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
