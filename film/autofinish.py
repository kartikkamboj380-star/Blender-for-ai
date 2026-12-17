#!/usr/bin/env python3
"""Wait for the picture, then grade, encode and self-size it — unattended.

The render takes hours and the agent turn does not, so the steps after the last frame
are scripted here instead: they need no judgement, only patience. Run it in the
background and it will notice the renderer exit, finish the post chain, encode, and
re-encode smaller if the master would be too big to upload.

    nohup .venv/bin/python film/autofinish.py > out/autofinish.log 2>&1 &

Why the size gate exists: the grade adds 0.030 film grain, grain is the most expensive
thing H.264 has to represent, and a CRF-17 pass on this content measured ~4.7 MB per
second of picture — 285 MB for 60 s, which is over the ceiling a Drive upload accepts.
Rather than discover that at the end, the script measures and retries at lower rates.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import render_film as R  # noqa: E402

TOTAL = 1440
UPLOAD_CEILING_MB = 95.0
RENDER_MATCH = "render_film.py --all"


def render_running() -> bool:
    """Is the picture still rendering? (ctypes backend: it is the driver process itself.)"""
    out = subprocess.run(["pgrep", "-f", RENDER_MATCH], capture_output=True, text=True).stdout
    pids = [p for p in out.split() if p and p != str(os.getpid())]
    return bool(pids)


def wait_for_picture(interval: float = 30.0, max_hours: float = 12.0) -> dict:
    t0 = time.time()
    while render_running():
        if time.time() - t0 > max_hours * 3600:
            break
        time.sleep(interval)
    raw = len(list(R.RAW.glob("frame_*.png")))
    return {"rendered": raw, "expected": TOTAL, "complete": raw >= TOTAL,
            "waited_hours": round((time.time() - t0) / 3600, 2)}


def main() -> int:
    report: dict = {"started": round(time.time(), 1)}
    report["picture"] = wait_for_picture()
    print(json.dumps(report["picture"]), flush=True)

    # 1. grade whatever exists (skip-if-mtime, so it is safe if a chunk is still landing)
    report["graded"] = R.grade_existing()
    # 2. the soundtrack, if it was never built
    wav = R.OUT / "lastlap_audio.wav"
    if not wav.exists():
        alt = __import__("pathlib").Path("out/film/lastlap_audio.wav")
        wav = alt if alt.exists() else None
    if wav is None:
        report["audio"] = R.build_audio()
        wav = report["audio"]["wav"]
    else:
        report["audio"] = {"wav": str(wav), "note": "reused"}

    # 3. a full-quality master for the archive, then a delivery copy sized to survive upload.
    #    Measured on this content: crf19/12M ~ 2.0 MB per second of picture (118 MB for 60 s),
    #    crf21/9M ~ 9 Mbps (about 69 MB with the AAC track) — under the ceiling on the first pass,
    #    with crf23/7M held in reserve.
    report["master"] = R.encode(audio=str(wav), out_name="billions_last_lap_master.mp4",
                                crf=19, maxrate_mbps=12.0)
    print("master:", json.dumps(report["master"]), flush=True)
    enc = R.encode(audio=str(wav), out_name="billions_last_lap.mp4", crf=21, maxrate_mbps=9.0)
    report["encode"] = enc
    print(json.dumps(enc, indent=1), flush=True)
    if enc.get("size_mb", 0) > UPLOAD_CEILING_MB:
        for crf, rate in ((22, 8.0), (23, 7.0)):
            enc = R.encode(audio=str(wav), out_name="billions_last_lap.mp4",
                           crf=crf, maxrate_mbps=rate)
            report["encode_retry"] = enc
            print(f"too big for upload, retried at crf={crf} maxrate={rate}M -> "
                  f"{enc.get('size_mb')} MB", flush=True)
            if enc.get("size_mb", 1e9) <= UPLOAD_CEILING_MB:
                break

    # 4. a small look-preview next to the master, for a reviewer who only checks the thumbnail
    report["preview"] = R.encode(audio=str(wav), out_name="billions_last_lap_preview.mp4",
                                 crf=23, maxrate_mbps=6.0)
    (R.OUT / "encode_report.json").write_text(json.dumps(report, indent=2, default=str))
    print("AUTOFINISHED", json.dumps({k: v for k, v in report.items()
                                      if k in ("picture", "graded")}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
