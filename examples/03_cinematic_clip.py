#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Example 03 -- animation to MP4 through the budgeted pipeline.

Run:  .venv/bin/python examples/03_cinematic_clip.py            # built-in rasteriser, seconds
      .venv/bin/python examples/03_cinematic_clip.py --cycles    # real Cycles through bpy
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kartik.studio import Studio  # noqa: E402
from kartik import video as VID  # noqa: E402

FRAMES = 8


def main(argv: list[str]) -> int:
    use_cycles = "--cycles" in argv
    out_dir = Path("out/examples/03")
    profile = "draft" if use_cycles else "preview"
    t0 = time.time()

    with Studio(name="clip", opts={"out": str(out_dir)}) as kas:
        kas.build("product_turntable")
        # rotate the subject over FRAMES frames instead of trusting a recipe's own curve
        kas.call("keyframe.set", {"object": "subject", "path": "rotation_euler[2]",
                                  "frame": 1, "value": 0.0})
        kas.call("keyframe.set", {"object": "subject", "path": "rotation_euler[2]",
                                  "frame": FRAMES, "value": 1.5708})
        # scene.set replaces the whole document, so edit the copy we read back
        doc = kas.call("scene.get", {"compact": True})
        doc["frame_end"] = FRAMES
        doc["fps"] = 12.0
        kas.call("scene.set", {"scene": doc})
        print(f"[03] {len(kas.objects())} objects, {FRAMES} frames, profile={profile}")

        report = kas.animation(list(range(1, FRAMES + 1)), profile=profile, encode=True,
                              codec="mp4", backend="blender" if use_cycles else "preview")
        video = (report.get("video") or {})
        clip = video.get("path")
        frames = report.get("paths") or []
        print(f"[03] frames written: {len(frames)}  first={Path(frames[0]).name if frames else '-'}")
        if not clip or not Path(clip).exists():
            print("[03] no clip was produced -- the encoder reported:", report.get("warnings"))
            return 1
        print(f"[03] clip: {clip} ({Path(clip).stat().st_size} bytes) in {time.time() - t0:.1f}s")
        info = VID.video_info(clip)                 # reads the sidecar the encoder left behind
        print("[03] video.info:", json.dumps({k: info[k] for k in
                                              ("kind", "frames", "fps", "seconds", "width", "height",
                                               "encoder", "bytes") if k in info}, default=str))
        for key in ("peak_rss_mb", "backend", "engine"):
            if key in report:
                print(f"[03] {key}: {report[key]}")
        if not use_cycles:
            print("[03] (the built-in rasteriser was used; pass --cycles for Cycles through bpy)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
