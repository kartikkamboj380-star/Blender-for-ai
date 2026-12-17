#!/usr/bin/env python3
"""Lock the night exposure by rendering one shot at several stops.

Cost model, measured on this box (2 cores, no GPU): the first frame after the *visible object
set* changes costs ~220 s because Cycles has to rebuild the BVH for 1053 towers, while every
further frame in that same set costs ~13 s. So the honest way to audition a look is to pay one
warm-up per shot and sweep the display transform inside it -- ``render.exposure`` is a scene
property, so re-setting it costs a 6 s ``scene.set`` and no re-warm.

    film/lock_look.py --frames 40,816 --exposures 1.55,1.9,2.3 [--tag lock4]

Prints the luminance report for every (frame, exposure) pair; the aim for a night frame is
mean 0.32-0.48, lo (fraction under 0.02) >= 0.08 so the blacks still have black in them, and
hi (over 0.98) under 1.5 %.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                                    # noqa: E402
from PIL import Image                                                 # noqa: E402

from film import lastlap                                              # noqa: E402
from kartik.studio import Studio                                      # noqa: E402


def stats(png: Path):
    px = np.asarray(Image.open(png).convert("RGB"), dtype=np.float64) / 255.0
    l = px @ np.array([0.2126, 0.7152, 0.0722])
    return dict(mean=round(float(l.mean()), 3), p50=round(float(np.percentile(l, 50)), 3),
                p95=round(float(np.percentile(l, 95)), 3),
                lo=round(float((l < 0.02).mean()), 3), hi=round(float((l > 0.98).mean()), 3))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="40,816")
    ap.add_argument("--exposures", default="1.55,1.9,2.3")
    ap.add_argument("--tag", default="lock4")
    ap.add_argument("--w", type=int, default=960)
    ap.add_argument("--h", type=int, default=540)
    ap.add_argument("--spp", type=int, default=10)
    a = ap.parse_args(argv)

    frames = [int(x) for x in a.frames.split(",") if x.strip()]
    exps = [float(x) for x in a.exposures.split(",") if x.strip()]
    spec, ctx = lastlap.build(lastlap.NFRAMES, 1.0)
    spec.render.samples = a.spp
    spec.render.resolution = [a.w, a.h]
    out = Path("out/film")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with Studio(name="lock", opts={"out": str(ROOT / "studio_lock")}) as kas:
        for f in frames:
            sh = next(s for s in ctx["shots"] if s["first"] <= f <= s["last"])
            spec.camera = f"cam_{sh['name']}"
            lastlap.apply_shot_visibility(spec, ctx, sh)
            t0 = time.time()
            kas.call("scene.set", {"scene": spec.to_dict()})
            print(f"  {sh['name']} f{f}: scene.set {time.time()-t0:.1f}s, first frame warms Cycles",
                  flush=True)
            for e in exps:
                t1 = time.time()
                png = out / f"{a.tag}_{sh['name']}_f{f}_ev{e}.png"
                # exposure is a per-call override (the backend writes it onto
                # scene.view_settings.exposure), so a stop sweep costs frames, not warm-ups
                rep = kas.still(frame=f, backend="blender", samples=a.spp, exposure=e,
                                resolution=[a.w, a.h], out=str(png))
                got = (rep.get("paths") or [None])[0]
                src = Path(got) if got and Path(got).exists() else png
                if src.exists() and src != png:
                    src.replace(png)
                dt = time.time() - t1
                row = {"frame": f, "shot": sh["name"], "exposure": e, "seconds": round(dt, 1)}
                if png.exists():
                    row.update(stats(png))
                    print(f"    ev {e:4.2f}  mean {row['mean']:.3f}  p50 {row['p50']:.3f}  "
                          f"p95 {row['p95']:.3f}  lo {row['lo']:.3f}  hi {row['hi']:.3f}  {dt:5.0f}s",
                          flush=True)
                rows.append(row)
    (out / f"{a.tag}_report.json").write_text(json.dumps(rows, indent=2))
    print("-> " + str(out / f"{a.tag}_report.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
