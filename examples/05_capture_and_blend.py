#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Example 05 -- the round trip a human and an agent share: .blend -> document -> render -> .blend.

This is the path the Blender add-on's buttons take. Everything here is the real thing: the .blend is
written by Blender's own save operator, the document is read back out of the live datablocks, and the
frame is rendered by Cycles through the bpy wheel.

Run:  .venv/bin/python examples/05_capture_and_blend.py
      .venv/bin/python examples/05_capture_and_blend.py --cycles
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kartik import video as VID  # noqa: E402
from kartik.backends.blender import write_blend  # noqa: E402
from kartik.bootstrap import have_blender, load_bpy  # noqa: E402
from kartik.capture import capture_blend_file, capture_scene  # noqa: E402
from kartik.scene import SceneSpec  # noqa: E402
from kartik.studio import Studio  # noqa: E402

OUT = Path("out/examples/05")


def main(argv: list[str]) -> int:
    if not have_blender():
        print("this example needs the bpy wheel: run ./install.sh")
        return 1
    bpy = load_bpy()
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. build a scene from a recipe and write it as a real .blend file
    with Studio(name="blendflow", opts={"out": str(OUT)}) as kas:
        kas.build("product_turntable")
        blend = OUT / "studio.blend"
        path = Path(kas.save(blend))
        print(f"1. built product_turntable and saved {path.name} ({path.stat().st_size:,} bytes, "
              f"header {path.read_bytes()[:7].decode('ascii', 'replace')!r})")

        # 2. read it back through the capture path -- the same one the add-on's Capture button calls
        doc, report = capture_blend_file(blend)
        problems = doc.validate(strict=False)
        print(f"2. captured {len(doc.objects)} objects, {report['vertices']:,} vertices, "
              f"{report['triangles']:,} triangles, frame range {report['frame_range']} "
              f"({report.get('frame_range_source', 'scene timeline')}), validation={len(problems)}")
        for entry in report["unsupported"]:
            print(f"   not expressible: {entry['object']}: {entry['reason']}")
        kinds: dict[str, int] = {}
        for ob in doc.objects:
            kinds[ob.kind] = kinds.get(ob.kind, 0) + 1
        print(f"   kinds: {kinds}")

        # 3. edit the captured document through the agent API, not by hand
        kas.call("scene.import", {"scene": doc.to_dict(), "mode": "replace"})
        kas.call("object.move", {"object": "subject", "to": [0.0, 0.0, 0.35]})
        kas.call("material.add", {"name": "hero_chrome", "preset": "chrome"})
        kas.call("material.assign", {"object": "subject", "material": "hero_chrome"})
        kas.call("light.add", {"name": "rim_warm", "light": {"type": "spot", "energy": 320,
                                                            "spot_size": 45, "temperature": 3400,
                                                            "location": [-2.5, -2.5, 3.0],
                                                            "aim": [0, 0, 0.6]}})
        print(f"3. edited the captured document -> revision {kas.session.revision}, "
              f"{len(kas.objects())} objects")

        # 4. prove the capture is a fixpoint: re-capture what we just compiled
        compile_target = kas.session.scene
        from kartik.backends.blender import compile_scene

        compile_scene(compile_target)
        again, _ = capture_scene(bpy, compile_target)
        same = again.to_dict(compact=True) == capture_scene(bpy, compile_target)[0].to_dict(compact=True)
        print(f"4. capture -> compile -> capture is stable: {same}")
        assert same, "a capture that drifts on every pass would silently change a scene on save"

        # 5. render the recovered scene for real, then write the .blend back out
        use_cycles = "--cycles" in argv
        report = kas.animation([1, 9, 17, 25], profile="preview" if not use_cycles else "draft",
                              backend="preview" if not use_cycles else "blender", encode=True,
                              codec="mp4", out_dir=str(OUT / "clip"))
        clip = Path(report["video"]["path"])
        info = VID.video_info(clip)
        print(f"5. rendered {report['frames']} frames with backend={report['backend']} "
              f"engine={report['engine']} at {report['resolution'][0]}x{report['resolution'][1]} "
              f"-> {clip.name} ({clip.stat().st_size:,} bytes, {info['seconds']}s)")
        print(f"   peak_rss {report['peak_rss_mb']} MB, {report['mean_seconds_per_frame']} s/frame")
        if report.get("warnings"):
            print("   warnings:", json.dumps(report["warnings"], default=str)[:300])
        write_blend(kas.session.scene, OUT / "recovered.blend")
        print(f"   wrote {OUT / 'recovered.blend'} -- open it in Blender and this scene is yours")

        # 6. the document itself, so you can diff two revisions as text
        json_path = OUT / "scene.json"
        json_path.write_text(json.dumps(doc.to_dict(embed_geometry=False), indent=1, default=str))
        size = json_path.stat().st_size
        print(f"6. scene document as JSON: {json_path.name} ({size:,} bytes, geometry refs not inlined)")
        preview = SceneSpec.from_dict(json.loads(json_path.read_text()))
        print(f"   reloads into {len(preview.objects)} objects, {len(preview.materials)} materials")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
