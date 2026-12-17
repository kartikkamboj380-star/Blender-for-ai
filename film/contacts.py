#!/usr/bin/env python3
"""Contact sheet / dailies for the film, built from frames already on disk.

This is deliberately render-free and solve-free: it reads ``shots.json`` and
PNGs and touches nothing else, so it can be run while a render is in flight
without stealing its two cores or its RAM. It tiles the **graded** frames of
every shot with the shot id, lens and frame number burned in, so the whole
60 seconds can be judged at a glance.

A shot with no frames yet is drawn as a dark gap rather than skipped, which
keeps the grid's geometry equal to the edit's and makes progress legible.

    .venv/bin/python film/contacts.py                  # one frame per shot
    .venv/bin/python film/contacts.py --per-shot 3     # a strip per shot
    .venv/bin/python film/contacts.py --cols 7 --cell 320 --raw
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = "film/billionaires_last_lap"
RAW = os.path.join(ROOT, "frames_raw")
FIN = os.path.join(ROOT, "frames")
OUT = os.path.join(ROOT, "out")
SHOTS = os.path.join(ROOT, "shots.json")
PLAN = os.path.join(ROOT, "plan.json")
GAP = (30, 20, 24)


def fit(path, cell_w, cell_h):
    """Fit one frame into a cell, letterboxed on a neutral dark."""
    im = Image.open(path).convert("RGB")
    im.thumbnail((cell_w, cell_h))
    out = Image.new("RGB", (cell_w, cell_h), (12, 14, 18))
    out.paste(im, ((cell_w - im.width) // 2, (cell_h - im.height) // 2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-shot", type=int, default=1, help="frames per shot")
    ap.add_argument("--cols", type=int, default=0, help="grid columns (0 = auto)")
    ap.add_argument("--cell", type=int, default=288, help="cell width in px")
    ap.add_argument("--raw", action="store_true", help="tile the un-graded frames")
    ap.add_argument("--out", default=os.path.join(OUT, "contact_sheet.png"))
    args = ap.parse_args(argv)

    src = RAW if args.raw else FIN
    plan = json.load(open(PLAN))
    w, h = plan.get("width", 1280), plan.get("height", 720)
    cell_w = args.cell
    cell_h = int(round(cell_w * h / w))
    bar = 20

    cells, labels, missing = [], [], 0
    for shot in json.load(open(SHOTS)):
        lo, hi = int(shot["first"]), int(shot["last"])
        for i in range(args.per_shot):
            n = lo + round((i + 0.5) * (hi - lo) / args.per_shot) - 1
            path = os.path.join(src, f"frame_{n:05d}.png")
            if os.path.exists(path):
                cells.append(fit(path, cell_w, cell_h))
            else:
                cells.append(Image.new("RGB", (cell_w, cell_h), GAP))
                missing += 1
            label = shot["name"].split("_")[0]
            if args.per_shot > 1:
                label += f" f{n}"
            if shot.get("lens"):
                label += f"  {shot['lens']:g}mm"
            labels.append(label)

    cols = args.cols or max(1, int(math.ceil(math.sqrt(len(cells) * 1.6))))
    rows = int(math.ceil(len(cells) / cols))
    sheet = Image.new("RGB", (cols * cell_w, rows * (cell_h + bar)), (8, 9, 12))
    draw = ImageDraw.Draw(sheet)
    for i, (cell, label) in enumerate(zip(cells, labels)):
        x, y = (i % cols) * cell_w, (i // cols) * (cell_h + bar)
        sheet.paste(cell, (x, y))
        draw.text((x + 6, y + cell_h + 4), label, fill=(200, 205, 215))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    sheet.save(args.out)
    print(f"contact sheet: {len(cells)} cells, {missing} awaiting render, "
          f"{cols}x{rows} at {sheet.width}x{sheet.height} -> {args.out}")


if __name__ == "__main__":
    main()
