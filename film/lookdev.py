"""Fast model-sheet lookdev for the film's vehicles (shape and material check only).

Renders one car from four angles at low resolution and sample count so the
silhouette can be judged cheaply before the scene gets any heavier.

    .venv/bin/python film/lookdev.py [car_key]
"""
from __future__ import annotations

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kartik import vehicles as V
from kartik.scene import MaterialSpec, MeshSpec, ObjectSpec, SceneSpec
from kartik.camera import aim_euler
from kartik.studio import Studio

W, H = (int(x) for x in os.environ.get("RES", "960x540").split("x"))
SPP = int(os.environ.get("SPP", "14"))
OUT = os.environ.get("OUT", "out/film/lookdev")


def sheet_scene(key: str) -> SceneSpec:
    spec = SceneSpec(name=f"sheet_{key}")
    m = V.CAR_MODELS[key]
    V.build_car(spec, "car0", key, position=(0, 0, 0), heading=0.0, subsurf=int(os.environ.get("SUBSURF", "1")))
    spec.add(ObjectSpec(name="floor", kind="mesh", primitive="plane", params={"size": 120},
                        location=(0, 0, 0),
                        material=V._mat(spec, "studio_floor", base_color="#12161b", metallic=0.15,
                                        roughness=0.09, specular=0.6, ior=1.34)))
    # three soft boxes, automotive-photography style: broad top strip, side fill, rim
    # (position, watts, colour, size, aim target) -- aimed with the same helper the film uses
    rig = (((0.4, -6.2, 5.2), 2600, "#ffe9cc", (11.0, 3.0), (0, 0, 0.55)),
           ((-8.0, 0.6, 4.2), 1900, "#cfe0ff", (9.0, 3.0), (0, 0.2, 0.6)),
           ((8.2, 2.6, 3.6), 1700, "#ffffff", (8.0, 2.6), (0, 0.2, 0.7)),
           ((0.0, 8.4, 2.8), 1200, "#ffd9a8", (7.0, 2.0), (0, 0, 0.75)),
           ((0.0, 0.0, 8.5), 1800, "#e8f0ff", (14.0, 14.0), (0, 0, 0.6)))
    for i, ((sx, sy, sz), en, col, (a, b), tgt) in enumerate(rig):
        spec.add(ObjectSpec(name=f"softbox{i}", kind="light", location=(sx, sy, sz),
                            rotation_euler=aim_euler((sx, sy, sz), tgt),
                            light={"type": "area", "shape": "RECTANGLE", "size": a, "size_y": b,
                                   "energy": en, "color": col, "spread": 1.55,
                                   "angle_units": "rad", "canonical": True}))
    if os.environ.get("CLAY"):
        clay = MaterialSpec(name="clay", base_color="#b4b6b8", roughness=0.62, metallic=0.0)
        spec.materials.clear()
        spec.materials["clay"] = clay
        for o in spec.objects:
            if o.kind == "mesh":
                o.material = "clay"
                o.materials = []
    for k, v in (("color", "#0a1220"), ("strength", 0.8), ("aerial_perspective", 0.0)):
        if hasattr(spec.world, k):
            setattr(spec.world, k, v)
    cams = [("front34", (7.0, -7.4, 1.35), 42.0),
            ("side", (0.2, -9.6, 1.05), 50.0),
            ("rear34", (-7.4, -7.0, 1.45), 42.0),
            ("low", (5.6, -5.2, 0.42), 35.0)]
    for nm, (cx, cy, cz), lens in cams:
        spec.add(ObjectSpec(name=f"cam_" + nm, kind="camera", location=(cx, cy, cz),
                            rotation_euler=aim_euler((cx, cy, cz), (0.0, 0.0, 0.58)),
                            camera={"lens": lens, "sensor_width": 36.0, "fstop": 5.6,
                                    "focus_distance": math.hypot(cx, cy), "use_dof": True}))
    spec.camera = "cam_front34"
    spec.render.color_management = os.environ.get("CT", "AgX")
    spec.render.exposure = float(os.environ.get("EXPOSURE", "0.0"))
    spec.frame_start, spec.frame_end = 1, 1
    return spec


def main() -> int:
    key = sys.argv[1] if len(sys.argv) > 1 else "pagani_huayra"
    os.makedirs(OUT, exist_ok=True)
    views = ["front34", "side", "rear34", "low"]
    t0 = time.time()
    with Studio(name="lookdev", opts={"out": OUT}) as kas:
        for v in views:
            spec = sheet_scene(key)
            spec.camera = f"cam_{v}"
            rep = kas.call("scene.set", {"scene": spec.to_dict()})
            r = kas.still(frame=1, profile="draft", backend="blender", samples=SPP,
                          resolution=[W, H], out=f"{OUT}/{key}_{v}.png")
            print(f"{key}/{v}: {r['paths']} ({round(time.time()-t0,1)}s) engine={r.get('engine')}", flush=True)
    print("elapsed", round(time.time() - t0, 1), "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
