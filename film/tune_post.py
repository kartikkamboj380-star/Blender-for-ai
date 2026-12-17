#!/usr/bin/env python3
"""Retune the film's post chain against the frames that were actually rendered.

Why this exists: ~830 frames were down before the numbers said anything useful, and the
picture's lower halves were reading 0.58-0.74 mean luminance while the sky read 0.20 — a
day-for-night inversion. The albedo work in §4 of the technical report did not fix it,
because the bright foreground is the wet asphalt *mirroring the emissive façades* at grazing
incidence, which no darkening of the kerb can reach. Re-rendering is out of the question at
that point in a six-hour schedule, and the raw frames are not clipped (3.7% of pixels), so
the fix belongs in tone, where it is free: one pass of numpy over PNGs already on disk.

Mutates `render_film.POST_SPEC` rather than rebuilding a chain, so the graded frames and this
measurement can never disagree about which look they are describing.

    .venv/bin/python film/tune_post.py
    .venv/bin/python film/tune_post.py --save agx_-1.0
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kartik import post as POST  # noqa: E402

import render_film as R  # noqa: E402

RAW = os.path.join(R.RAW, "frame_{:05d}.png")
PROBE = [40, 377, 455, 700, 816]      # aerial, control, low wide, pre-impact, impact
SIZE = (1280, 720)

# Only frames at the film's real resolution may be measured. Until the geometry was pinned the
# renderer emitted 640x360 and 1152x648 frames among the 720p ones, and bloom radius, grain size
# and the denoiser are all denominated in pixels — averaging across them produced a number that
# described no frame that exists. Measuring the wrong thing is worse than measuring nothing.
def probe_frames():
    out = []
    for f in PROBE:
        path = RAW.format(f)
        if not os.path.exists(path):
            continue
        with Image.open(path) as im:
            if im.size != SIZE:
                print(f"  (skipping f{f}: {im.size[0]}x{im.size[1]}, not the pinned resolution)")
                continue
            out.append(f)
    if not out:
        # fall back to whatever uniform frames are on disk, oldest first
        import glob
        for path in sorted(glob.glob(os.path.join(R.RAW, "frame_*.png"))):
            with Image.open(path) as im:
                if im.size == SIZE:
                    out.append(int(os.path.basename(path)[6:11]))
            if len(out) >= 5:
                break
    return out


def variants():
    """name -> mutator. A tonemap stage belongs *before* bloom: bloom reads HDR-thresholded
    linear energy, and rolling off first changes what bloom sees."""

    def none(s):
        return s

    def tm(mode, ev, **grade):
        def f(s):
            s["stages"].insert(0, {"stage": "tonemap", "mode": mode, "exposure": ev})
            for st in s["stages"]:
                if isinstance(st, dict) and st.get("stage") == "grade":
                    st.update(grade)
            return s
        return f

    yield "current", none
    for mode in ("agx", "filmic", "hable", "aces"):
        for ev in (-0.5, -1.0, -1.5):
            yield f"{mode}_{ev:+.1f}", tm(mode, ev)
    yield "agx_-1.0_hicut", tm("agx", -1.0, highlights=[0.82, 0.80, 0.78], pivot=0.32)
    yield "agx_-1.0_deep", tm("agx", -1.0, highlights=[0.86, 0.84, 0.80], pivot=0.30,
                              shadows=[0.008, 0.011, 0.022])
    yield "filmic_-1.0_hicut", tm("filmic", -1.0, highlights=[0.86, 0.84, 0.80], pivot=0.32)


FRAMES = probe_frames()


def measure(mut):
    m, lo, tp, p95, cl, sat, per = [], [], [], [], [], [], []
    for f in FRAMES:
        img = np.asarray(Image.open(RAW.format(f)).convert("RGB"), np.float32) / 255.0
        out = POST.process(img, mut(R.post_spec_for(f)))
        lum, mx, mn = out.mean(2), out.max(2), out.min(2)
        mask = lum > 0.05
        m.append(lum.mean())
        lo.append(lum[360:, :].mean())
        tp.append(lum[:140, :].mean())
        p95.append(np.percentile(lum, 95))
        cl.append(float(np.mean(lum > 0.99)))
        sat.append(float(np.mean((mx - mn)[mask] / np.maximum(mx[mask], 1e-3))))
        per.append(lum[360:, :].mean())
    if not m:
        return None
    return np.mean(m), np.mean(lo), np.mean(tp), np.mean(p95), np.mean(cl), np.mean(sat), per


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", default="", help="write graded probe frames for one chain name")
    args = ap.parse_args(argv)

    print(f"{'chain':20s} {'mean':>6s} {'lower':>6s} {'top':>6s} {'p95':>6s} {'clip%':>6s} "
          f"{'sat':>6s}   lower per frame")
    for name, mut in variants():
        r = measure(mut)
        if r is None:
            print(f"{name:20s} (no probe frames on disk yet)")
            continue
        m, lo, tp, p95, cl, sat, per = r
        print(f"{name:20s} {m:6.3f} {lo:6.3f} {tp:6.3f} {p95:6.3f} {cl * 100:6.2f} {sat:6.3f}   "
              + " ".join(f"{v:.2f}" for v in per))
        if args.save == name:
            os.makedirs("out/look", exist_ok=True)
            for f in FRAMES:
                img = np.asarray(Image.open(RAW.format(f)).convert("RGB"), np.float32) / 255.0
                out = POST.process(img, mut(R.post_spec_for(f)))
                Image.fromarray((np.clip(out, 0, 1) * 255.0 + 0.5).astype(np.uint8)).save(
                    f"out/look/tuned_{name}_{f:05d}.png")
            print(f"   -> wrote out/look/tuned_{name}_*.png")


if __name__ == "__main__":
    main()
