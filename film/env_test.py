"""Environment test: does the night city read as a real city from the air and from the road?

    .venv/bin/python film/env_test.py
"""
from __future__ import annotations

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

OUT = os.environ.get("OUT", "out/film/env")
RES = tuple(int(v) for v in os.environ.get("RES", "1280x720").split("x"))
SPP = int(os.environ.get("SPP", "16"))


def scene_with_cars() -> tuple[SceneSpec, C.Route, dict]:
    route = C.default_route()
    spec = SceneSpec(name="env_test")
    info = C.build_city(spec, route, seed=7, detail=1.0)
    # the field on the grid: two rows of three, on the racing line
    order = ["pagani_huayra", "bugatti_chiron", "lamborghini_aventador",
             "ferrari_sf90", "mclaren_750s", "koenigsegg_jesko"]
    built = []
    for i, key in enumerate(order):
        lane = i % 3
        row = i // 3
        st = route.station_at(C.GRID_S + 26.0 * row)
        lat = route.lane_offset(lane, st.lanes, st.width)
        built.append(V.build_car(spec, f"car{i}", key,
                                 position=route.position(C.GRID_S + 26.0 * row, lat, 0.0),
                                 heading=route.heading_at(C.GRID_S + 26.0 * row)))
    info["cars"] = built
    return spec, route, info


def add_cam(spec: SceneSpec, name: str, eye, tgt, lens, fstop=2.8, fd=None) -> str:
    spec.add(ObjectSpec(name=name, kind="camera", location=tuple(eye),
                        rotation_euler=aim_euler(eye, tgt),
                        camera={"lens": lens, "sensor_width": 36.0, "fstop": fstop,
                                "use_dof": True, "focus_distance": fd or
                                round(math.dist(eye, tgt), 2), "motion_blur": True,
                                "shutter": 0.5}))
    return name


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    spec, route, info = scene_with_cars()
    g = C.GRID_S
    shots = {
        # high aerial looking down the avenue at the field
        "aerial": dict(eye=route.position(g - 210, 12.0, 235.0),
                       tgt=route.position(g + 190, -4.0, 3.0), lens=24.0),
        # low, road level, wet asphalt in the foreground
        "low": dict(eye=route.position(g + 42, -7.6, 0.62),
                    tgt=route.position(g + 4.0, 1.2, 0.95), lens=35.0),
        # under the gantry, looking back at the grid
        "gantry": dict(eye=route.position(g + 74, 5.8, 2.6),
                       tgt=route.position(g + 6.0, -1.6, 1.1), lens=28.0),
    }
    t0 = time.time()
    with Studio(name="env", opts={"out": OUT}) as kas:
        for nm, cfg in shots.items():
            spec.camera = add_cam(spec, f"cam_{nm}", cfg["eye"], cfg["tgt"], cfg["lens"])
            r = kas.call("scene.set", {"scene": spec.to_dict()})
            rep = kas.still(frame=1, profile="draft", backend="blender", samples=SPP,
                            resolution=[RES[0], RES[1]], out=f"{OUT}/{nm}.png")
            w = [x for x in (rep.get("warnings") or []) if "compile" in x]
            print(f"{nm}: {rep['paths']} {round(time.time()-t0,1)}s skipped={len(rep.get('skipped',[]) or [])}"
                  f" compile_warn={len(w)}", flush=True)
            if w:
                print("   ", w[0])
    print("elapsed", round(time.time() - t0, 1), "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
