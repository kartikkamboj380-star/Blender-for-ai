#!/usr/bin/env python3
"""Look-development harness: render look frames and report where the light came from.

The night city has to be tuned by measurement, not by eye. Everything emits -- 1053 towers,
78 practicals, four cars' lamps, the moon -- and the only way to know whether a change improved
the frame or just moved the problem is to measure it.

    FILM_W=640 FILM_H=360 SPP=12 EXPOSURE=1.55 TOWER_GLOW=1.0 \
        film/check_exposure.py 40,816,1290 --tag lock3 --hide towers

Each frame reports the statistics the grade is built on::

    aerial f  40 A1_city_aerial  mean 0.426 p50 0.616 p95 0.741 lo 0.220 hi 0.010  118s

``mean`` is scene luminance, ``p50``/``p95`` are shadow and highlight behaviour, ``lo`` is the
fraction of the frame below 0.02 -- the number that catches a milky, washed-out night frame --
and ``hi`` is the fraction above 0.98 (clipping). A healthy frame here is mean 0.30-0.50,
lo >= 0.08, hi < 1.5 %. ``--hide`` groups objects by the shot-group tags render_film.py uses.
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

from kartik.scene import ObjectSpec                                   # noqa: E402
from film import lastlap                                              # noqa: E402

#: frames that stand for the whole film's range of problems
SHOT_NAME = {40: "A1_city_aerial", 400: "C2_cockpit", 700: "X1_traction_loss",
             816: "X2_impact", 1150: "BR1_bridge_run", 1290: "F1_finish_line",
             1390: "F3_crane_title"}
GROUPS = {"towers": ("towers", "towers_far"), "lamps": ("lamps",), "neon": ("neon",),
          "carlamps": ("carlamps",), "moon": ("moon",), "fixtures": ("fixtures",),
          "road": ("road",), "sky": ("sky",), "cars": ("cars",)}


def lum_stats(png: Path):
    from PIL import Image
    px = np.asarray(Image.open(png).convert("RGB"), dtype=np.float64) / 255.0
    l = px @ np.array([0.2126, 0.7152, 0.0722])
    return dict(mean=round(float(l.mean()), 4), p50=round(float(np.percentile(l, 50)), 4),
                p95=round(float(np.percentile(l, 95)), 4),
                lo=round(float((l < 0.02).mean()), 4), hi=round(float((l > 0.98).mean()), 4))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="?", default="1290")
    ap.add_argument("--tag", default="probe")
    ap.add_argument("--quality", type=float, default=0.5)
    ap.add_argument("--hide", default="")
    ap.add_argument("--out", default="out/film")
    a = ap.parse_args(argv)

    frames = [int(x) for x in a.frames.split(",") if x.strip()]
    w = int(os.environ.get("FILM_W", "640"))
    h = int(os.environ.get("FILM_H", "360"))
    spp = int(os.environ.get("SPP", "12"))
    print(f"look probe  {w}x{h}  {spp} spp  exposure {os.environ.get('EXPOSURE', '1.55')}  "
          f"tower glow {os.environ.get('TOWER_GLOW', '1.0')}  frames {frames}")
    spec, ctx = lastlap.build(fx_frames=max(frames), quality=a.quality)
    spec.render.resolution = [w, h]
    spec.render.samples = spp
    spec.render.denoise = os.environ.get("DENOISE", "1") == "1"
    from kartik.studio import Studio
    kas = Studio(name="probe", opts={"out": str(ROOT / "studio_probe")})
    kas.__enter__()
    kas.call("scene.set", {"scene": spec.to_dict()})

    hide = {x.strip() for x in a.hide.split(",") if x.strip()}
    if hide:
        # The city is merged into a handful of instanced objects, so a prefix match is enough
        # and it survives the generator renaming its internals.
        pref = {"towers": ("tower", "bldg"), "lamps": ("hps", "lamp", "sodium"),
                "neon": ("neon",), "carlamps": tuple(f"car{i}_" for i in range(6)),
                "moon": ("moon",), "fixtures": ("tunnel", "gantry", "grid"),
                "sky": ("sky", "cloud"), "cars": tuple(f"car{i}" for i in range(6)),
                "air": ("heli", "drone", "airball", "chase")}
        want = [pre for name in hide for pre in pref.get(name, (name,))]
        hit = 0
        for o in spec.objects:
            if o.name.startswith(tuple(want)):
                o.hide_render = True
                hit += 1
        print(f"  hid {hit} objects matching {want}")

    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in frames:
        shot = SHOT_NAME.get(f, f"frame_{f}")
        sh = next(s for s in ctx["shots"] if s["first"] <= f <= s["last"])
        spec.camera = f"cam_{sh['name']}"
        lastlap.apply_shot_visibility(spec, ctx, sh)
        kas.call("scene.set", {"scene": spec.to_dict()})
        t0 = time.time()
        rep = kas.still(frame=f, backend="blender", samples=spp, resolution=[w, h],
                        out=str(outdir / f"{a.tag}_{shot}.png"))
        dt = time.time() - t0
        got = (rep.get("paths") or [None])[0]
        png = Path(got) if got and Path(got).exists() else Path(str(rep.get("output") or ""))
        row = {"frame": f, "shot": shot, "png": str(png), "seconds": round(dt, 1)}
        if png.exists():
            row.update(lum_stats(png))
            print(f"  f{f:4d} {shot:<18s} mean {row['mean']:.3f}  p50 {row['p50']:.3f}  "
                  f"p95 {row['p95']:.3f}  lo {row['lo']:.3f}  hi {row['hi']:.3f}  {dt:5.0f}s",
                  flush=True)
        else:
            print(f"  f{f:4d} {shot:<18s} NO OUTPUT after {dt:.0f}s", flush=True)
        rows.append(row)
    kas.__exit__(None, None, None)
    (outdir / f"{a.tag}_report.json").write_text(json.dumps(rows, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
