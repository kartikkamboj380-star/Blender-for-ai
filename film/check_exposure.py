"""Exposure diagnostic: which light is actually putting lumens on the sensor?

Renders a 320x180 frame of one camera with each light class removed in turn, and prints
mean/percentile luminance. Cheapest possible way to find a whiteout or a black frame --
guessing costs more than measuring.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

os.environ.setdefault("FRAME_SECONDS", "3")
sp = importlib.util.spec_from_file_location("lastlap", "film/lastlap.py")
LL = importlib.util.module_from_spec(sp)
sp.loader.exec_module(LL)

from kartik.studio import Studio

FRAME = int(sys.argv[1]) if len(sys.argv) > 1 else 1278
CAM = sys.argv[2] if len(sys.argv) > 2 else "cam_F1_finish_line"

CONFIGS = {
    "asis": [],
    "no_fills": ["airball_"],
    "no_hps": ["hps_"],
    "no_sodium": ["sodium_"],
    "no_moon": ["moon"],
    "no_emission": ["__all_emission__"],
    "only_emission": ["airball_", "hps_", "sodium_", "moon", "city_fill"],
}


def stats(a):
    lum = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    return (float(a.mean()), float(np.percentile(lum, 50)), float(np.percentile(lum, 95)),
            float((lum > 0.98).mean() * 100), float((lum < 0.02).mean() * 100))


def main() -> int:
    shot = next((s for s in LL.shot_frames()[0]
                 if CAM.endswith(s["name"])), LL.shot_frames()[0][0])
    rows = []
    for label, prefixes in CONFIGS.items():
        spec, ctx = LL.build(LL.NFRAMES, 1.0)
        kill_emission = "__all_emission__" in prefixes
        prefixes = [p for p in prefixes if p != "__all_emission__"]
        LL.apply_shot_visibility(spec, ctx, shot)
        n_off = 0
        for ob in spec.objects:
            if ob.kind == "light" and any(ob.name.startswith(p) for p in prefixes):
                ob.hide_render = True
                n_off += 1
        if kill_emission or label == "only_emission":
            for m in spec.materials.values():
                if getattr(m, "emission_strength", 0):
                    m.emission_strength = 0.0 if kill_emission else float(m.emission_strength)
        if label == "only_emission":
            for ob in spec.objects:
                if ob.kind == "light":
                    ob.hide_render = True
        spec.camera = CAM
        spec.frame_start = spec.frame_end = shot["first"]
        with Studio(name=f"exp{label}", opts={"out": f"out/film/exp/{label}"}) as kas:
            kas.call("scene.set", {"scene": spec.to_dict()})
            rep = kas.still(frame=FRAME, backend="blender", samples=6, resolution=[320, 180],
                            out=f"out/film/exp/{label}_{FRAME}.png")
            p = (rep.get("paths") or [None])[0]
            if not p or not os.path.exists(p):
                print(f"{label:16s} FAILED {rep.get('warnings')}")
                continue
            a = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0
            m, p50, p95, hi, lo = stats(a)
            rows.append((label, n_off, m, p50, p95, hi, lo))
            print(f"{label:16s} lights_off={n_off:3d} mean={m:.3f} p50={p50:.3f} p95={p95:.3f} "
                  f"clip_hi={hi:5.1f}% clip_lo={lo:5.1f}%", flush=True)
    print(json.dumps([{"config": r[0], "mean": round(r[2], 4), "p50": round(r[3], 4),
                       "clip_hi_pct": round(r[5], 2), "clip_lo_pct": round(r[6], 2)} for r in rows],
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
