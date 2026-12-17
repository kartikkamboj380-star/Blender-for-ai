#!/usr/bin/env python3
"""Print what the camera is actually looking at, without rendering.

The look-dev loop on this film has been repeatedly deraised by guessing which object owns a
region of the frame. This answers that directly: for a given frame, it evaluates the camera's
world transform, samples the scene's ground-ish geometry, and lists every emissive material with
its area weight -- so "why is the bottom half of the frame bright?" becomes a table instead of a
theory.

    .venv/bin/python film/inventory.py --frame 816
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                                    # noqa: E402

from film import lastlap                                              # noqa: E402
from kartik import animation as AN                                    # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=816)
    ap.add_argument("--radius", type=float, default=90.0)
    a = ap.parse_args(argv)

    spec, ctx = lastlap.build(lastlap.NFRAMES, 1.0)
    sh = next(s for s in ctx["shots"] if s["first"] <= a.frame <= s["last"])
    cam = f"cam_{sh['name']}"
    tr = AN.evaluate_transforms(spec, float(a.frame))
    M = np.asarray(tr.get(cam), float)
    eye = M[:3, 3] if M.shape == (4, 4) else np.asarray(M[:3], float)
    fwd = M[:3, 2] if M.shape == (4, 4) else np.array([0, 0, -1.0])
    print(f"frame {a.frame}  shot {sh['name']}  kind {sh.get('kind_override', sh['kind'])}")
    print(f"  camera eye {np.round(eye, 2)}  fwd {np.round(fwd / (np.linalg.norm(fwd) or 1), 3)}")
    hit = ctx.get("crash") or {}
    print(f"  impact at {np.round(np.asarray(hit.get('pos', [0, 0, 0]), float), 2)}"
          f"  speed {hit.get('speed_kmh')} km/h")

    # every vertex within radius of the camera, grouped by owning object
    near: dict[str, list] = {}
    for o in spec.objects:
        if o.kind != "mesh" or o.mesh is None or o.mesh.verts is None:
            continue
        v = np.asarray(o.mesh.verts, float)
        if not len(v):
            continue
        loc = np.asarray(o.location, float) if o.location is not None else np.zeros(3)
        d = np.linalg.norm(v + loc - eye, axis=1)
        k = int((d < a.radius).sum())
        if k:
            near.setdefault(o.name, []).append((k, float(d.min()), float(v[:, 2].max())))
    print(f"\n  meshes with vertices within {a.radius:.0f} m of the camera:")
    for name, rows in sorted(near.items(), key=lambda kv: kv[1][0][1])[:14]:
        k, dmin, zmax = rows[0]
        mat = next((o.material for o in spec.objects if o.name == name), None)
        print(f"    {name:<22s} {k:7d} verts  nearest {dmin:7.1f} m  zmax {zmax:6.1f}  mat {mat}")

    print("\n  emissive materials, ranked by declared strength:")
    mats = sorted(spec.materials.values(), key=lambda m: -float(m.emission_strength))
    for m in mats[:16]:
        if float(m.emission_strength) <= 0:
            continue
        users = [o.name for o in spec.objects if o.material == m.name][:3]
        nverts = sum(int(np.asarray(o.mesh.verts, float).shape[0]) for o in spec.objects
                     if o.material == m.name and o.mesh is not None and o.mesh.verts is not None)
        print(f"    {m.name:<20s} L={float(m.emission_strength):10.2f} color {str(m.emission_color):9s}"
              f" verts {nverts:8d}  owners {users}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
