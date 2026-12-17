#!/usr/bin/env python3
"""Attribution probe: which object is actually responsible for what the camera sees.

Asking "why is the foreground a pale sheet?" by changing material parameters and re-rendering is
slow and, worse, only tests one hypothesis at a time. This renders the same frame under a set of
surgical overrides, each of which *names* the culprit if it moves the numbers:

    road_red      the carriageway becomes diffuse red -- proves the pale sheet is the road
    towers_off    every tower facade stops emitting -- isolates the facades' contribution
    lights_off    every lamp/headlamp/area light is disabled -- isolates the 78-light rig
    no_mirror     road roughness forced to 1.0 -- tests the grazing-Fresnel mirror theory

    .venv/bin/python film/probe_who_lights.py --frame 816 --variant road_red,towers_off
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                                    # noqa: E402
from PIL import Image                                                 # noqa: E402

from film import lastlap                                              # noqa: E402
from kartik.studio import Studio                                      # noqa: E402

TOWER_KEYS = ("tower_glass", "tower_stone", "tower_dark")


def apply_variant(spec, variant: str) -> int:
    n = 0
    if variant == "reference":
        return 0
    if variant == "road_red":
        m = spec.materials["wet_asphalt"]
        m.base_color = [1.0, 0.0, 0.0]
        m.roughness = 0.9
        m.specular = 0.2
        m.metallic = 0.0
        m.textures.pop("roughness", None)
        m.textures.pop("normal", None)
        return 1
    if variant == "no_mirror":
        m = spec.materials["wet_asphalt"]
        m.roughness = 1.0
        m.specular = 0.1
        m.textures.pop("roughness", None)
        return 1
    if variant == "towers_off":
        for k in TOWER_KEYS:
            if k in spec.materials:
                spec.materials[k].emission_strength = 0.0
                n += 1
        for o in spec.objects:
            if o.name.startswith(("tower", "bldg")):
                o.hide_render = True
                n += 1
        return n
    if variant == "lights_off":
        for o in spec.objects:
            if o.kind == "light":
                o.hide_render = True
                n += 1
        return n
    if variant == "everything_off":
        return apply_variant(spec, "towers_off") + apply_variant(spec, "lights_off")
    raise SystemExit(f"unknown variant {variant!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=816)
    ap.add_argument("--variants", default="reference,road_red,no_mirror,towers_off,lights_off")
    ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--h", type=int, default=360)
    ap.add_argument("--spp", type=int, default=12)
    ap.add_argument("--tag", default="who")
    a = ap.parse_args(argv)

    spec, ctx = lastlap.build(lastlap.NFRAMES, 1.0)
    spec.render.samples = a.spp
    spec.render.resolution = [a.w, a.h]
    sh = next(s for s in ctx["shots"] if s["first"] <= a.frame <= s["last"])
    spec.camera = f"cam_{sh['name']}"
    lastlap.apply_shot_visibility(spec, ctx, sh)
    out = Path("out/probe"); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in [v.strip() for v in a.variants.split(",") if v.strip()]:
        spec2, _ = lastlap.build(lastlap.NFRAMES, 1.0)
        spec2.render.samples = a.spp
        spec2.render.resolution = [a.w, a.h]
        spec2.camera = f"cam_{sh['name']}"
        lastlap.apply_shot_visibility(spec2, ctx, sh)
        changed = apply_variant(spec2, variant)
        with Studio(name=f"probe_{variant}", opts={"out": str(ROOT / "studio_probe")}) as kas:
            t0 = time.time()
            kas.call("scene.set", {"scene": spec2.to_dict()})
            png = out / f"{a.tag}_{variant}_f{a.frame}.png"
            rep = kas.still(frame=a.frame, backend="blender", camera=f"cam_{sh['name']}",
                            samples=a.spp, resolution=[a.w, a.h], out=str(png))
            got = (rep.get("paths") or [None])[0]
            if got and Path(got).exists() and Path(got) != png:
                Path(got).replace(png)
            dt = time.time() - t0
        row = {"variant": variant, "objects_touched": changed, "seconds": round(dt, 1)}
        if png.exists():
            px = np.asarray(Image.open(png).convert("RGB"), float) / 255.0
            lum = px @ np.array([0.2126, 0.7152, 0.0722])
            row.update(mean=round(float(lum.mean()), 4),
                       bottom_mean=round(float(lum[lum.shape[0] // 2:].mean()), 4),
                       red_minus_blue=round(float((px[..., 0] - px[..., 2]).mean()), 4))
            print(f"  {variant:14s} mean {row['mean']:.4f}  bottom {row['bottom_mean']:.4f}  "
                  f"R-B {row['red_minus_blue']:+.4f}  {dt:5.0f}s", flush=True)
        else:
            print(f"  {variant:14s} NO OUTPUT ({dt:.0f}s)", flush=True)
        rows.append(row)
    (out / f"{a.tag}_report.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
