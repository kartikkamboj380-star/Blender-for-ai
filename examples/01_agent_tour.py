#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Example 01 -- what an agent can discover, and how it edits a scene.

Run:  .venv/bin/python examples/01_agent_tour.py     (no GPU, no Blender window needed)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kartik.studio import Studio  # noqa: E402


def main() -> int:
    with Studio(name="agent-tour", opts={"out": "out/examples/01"}) as kas:
        caps = kas.capabilities()
        print(f"KARTIK {caps['product']} {caps['version']} -- {len(caps['commands'])} commands, "
              f"{len(caps['aliases'])} aliases, {len(caps['ops'])} scene ops")
        print("catalogue:", {k: len(v) if hasattr(v, "__len__") else v for k, v in caps["catalog"].items()})

        # 1. Build from a recipe, then edit the document -- every edit is undoable.
        kas.build("product_turntable")
        print(f"recipe built: {len(kas.objects())} objects, {len(kas.materials())} materials")

        # 2. Script several edits in one round trip. Positional names bind to the declared arguments.
        for row in kas.script("""
            object.add pedestal mesh cylinder radius=1.6 depth=0.12 location=0,0,-0.06
            material.set pedestal brushed_steel
            object.add hero mesh torus_knot radius=0.6 location=0,0,0.75
            material.set hero chrome
            light.rig studio intensity=1.15
            camera.frame hero
        """):
            if not row["ok"]:
                print("  statement failed:", row["error"]["code"], row["error"]["message"])
        print("after script:", [o["name"] for o in kas.objects()])

        # 3. Errors are data: they name the legal values so you can recover without a human.
        try:
            kas.call("object.add", {"name": "oops", "primitive": "cube2"})
        except Exception as exc:  # noqa: BLE001
            print(f"rejected: {exc}")
            print("  legal primitives include:", sorted(exc.detail["primitives"] if isinstance(exc.detail, dict)
                                                        else exc.detail)[:6], "...")

        rep = kas.stats()
        stats = rep.get("stats", rep)          # Studio.stats() nests the scene stats beside session info
        print("scene stats:", json.dumps({k: stats[k] for k in
                                          ("objects", "vertices", "triangles", "lights", "cameras",
                                           "materials", "fcurves", "resolution", "engine")
                                          if k in stats}, default=str))
        undo = kas.undo()
        print(f"undo -> revision {undo['revision']}, {len(kas.objects())} objects")

        # 4. A real frame (the built-in rasteriser: seconds, not minutes, and genuinely ray-shaded).
        out = kas.preview(width=480, height=270)
        paths = out.get("paths") or [out.get("path")]
        print("preview frame:", paths[0], f"({Path(paths[0]).stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
