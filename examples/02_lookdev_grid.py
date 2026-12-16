#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Example 02 -- look-dev: same geometry, different shaders, numerically checked.

Run:  .venv/bin/python examples/02_lookdev_grid.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kartik import materials as MAT  # noqa: E402
from kartik.materials import MATERIAL_PRESETS as PRESETS  # noqa: E402
from kartik.studio import Studio  # noqa: E402

BALLS = ["chrome", "gold", "brushed_steel", "glass", "water", "wood_oak", "emissive_neon", "rubber"]


def main() -> int:
    missing = [m for m in BALLS if m not in PRESETS]
    if missing:                                   # never let a demo silently name a non-existent preset
        raise SystemExit(f"these presets no longer exist: {missing}")

    with Studio(name="lookdev", opts={"out": "out/examples/02"}) as kas:
        kas.new("lookdev")
        step = 1.1
        for i, preset in enumerate(BALLS):
            kas.call("object.add", {"name": f"ball_{i:02d}", "kind": "mesh", "primitive": "uv_sphere",
                                    "params": {"radius": 0.45}, "location": [(i - len(BALLS) / 2) * step, 0, 0.45]})
            kas.call("material.add", {"name": preset, "preset": preset})
            kas.call("material.assign", {"object": f"ball_{i:02d}", "material": preset})
        kas.call("object.add", {"name": "floor", "kind": "mesh", "primitive": "plane",
                                "params": {"size": 14}, "location": [0, 0, 0]})
        kas.call("material.assign", {"object": "floor", "material": "concrete"})
        kas.call("light.rig", {"rig": "studio", "intensity": 1.1})
        kas.call("camera.add", {"name": "cam", "location": [0, -6.5, 1.6], "lens": 50})
        kas.call("camera.frame", {"camera": "cam", "to": "all", "margin": 1.15})
        kas.call("camera.set", {"camera": "cam"})

        out = kas.preview(width=960, height=540, samples=24)
        paths = out.get("paths") or [out.get("path")]
        frame = Path(paths[0])
        print(f"rendered {frame} ({frame.stat().st_size} bytes, {len(BALLS)} shaders)")

        # The interesting part is not the picture, it is that the shading model is checkable.
        # Sample one point on each ball and read back what the shader model returns. This is the
        # preview renderer's BRDF -- the same GGX lobe, Fresnel term and metal/dielectric split that
        # the Cycles node graph compiles from the identical MaterialSpec.
        n = np.array([[0.0, -0.55, 0.83]], np.float32)          # surface normal (unit)
        v = np.array([[0.0, -1.0, 0.15]], np.float32)           # toward the camera
        l = np.array([[0.35, -0.6, 0.72]], np.float32)          # toward the key light
        p = np.array([[0.0, 0.0, 0.45]], np.float32)            # shading point
        for name in BALLS:
            mat = MAT.material_from_preset(name)
            nrm = n
            if PRESETS[name].get("metallic", 0.0) >= 0.5:      # aim a metal straight at its glint
                h = l[0] + v[0]
                nrm = (h / np.linalg.norm(h)).astype(np.float32)[None, :]
            rgb, diffuse, specular = MAT.evaluate_surface(p, nrm, v, l, mat)
            rgb, diffuse, specular = (np.asarray(a, np.float64) for a in (rgb, diffuse, specular))
            print(f"  {name:14s} rgb={np.round(rgb[0], 4)} diff={float(np.mean(diffuse[0])):.4f} "
                  f"spec={float(np.mean(specular[0])):.4f}")
            if PRESETS[name].get("metallic", 0.0) >= 0.5:
                assert float(np.mean(diffuse[0])) < 0.02, f"{name} is a metal and must not scatter diffusely"
                assert float(np.mean(specular[0])) > 0.0, f"{name} is a metal and must reflect"
            elif PRESETS[name].get("transmission", 0.0) > 0.5:
                assert float(np.mean(diffuse[0])) > 0.0, f"{name} is a dielectric and must have a diffuse lobe"
        print("metal/dielectric split verified against the shader model, not just the preset table")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
