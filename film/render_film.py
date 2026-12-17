"""BILLIONAIRE'S LAST LAP -- chunked renderer, post pass, encode.

    .venv/bin/python film/render_film.py --dailies              # one frame per shot, contact sheet
    .venv/bin/python film/render_film.py --chunk 120             # render in resumable chunks
    .venv/bin/python film/render_film.py --post                  # grade + encode existing frames
    .venv/bin/python film/render_film.py --only 700-780          # frame subset

Resume is by file existence: a killed process loses nothing that was already
written. Per-frame cost is bounded by ``spec.render.max_duration`` (Cycles stops
sampling and the denoiser finishes the frame), so the total is predictable --
that number, not a sample count, is what the technical report quotes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from kartik import post as POST
from kartik.studio import Studio

import importlib.util
_spec_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lastlap.py")
_spec = importlib.util.spec_from_file_location("lastlap", _spec_path)
lastlap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lastlap)

ROOT = Path("film/billionaires_last_lap")
RAW = ROOT / "frames_raw"
FIN = ROOT / "frames"
OUT = ROOT / "out"
PROGRESS = ROOT / "progress.json"
PLAN = ROOT / "plan.json"

POST_SPEC = {
    "stages": [
        {"stage": "bloom", "threshold": 0.72, "radius": 14, "intensity": 0.30},
        # teal shadows / warm highlights: the standard night-exterior grade
        {"stage": "grade", "saturation": 1.07, "temperature": -0.05, "contrast": 1.06,
         "pivot": 0.42, "bleach": 0.06, "shadows": [0.012, 0.016, 0.030],
         "highlights": [1.03, 1.00, 0.94]},
        {"stage": "vignette", "strength": 0.30, "radius": 0.72, "softness": 0.7},
        # ±1.6 px of radial CA read as coloured fringing on lamp edges at this resolution -- the
        # drone descent came back with magenta blobs where headlamps met the denoiser. Half as much
        # keeps the lens character without painting the frame.
        {"stage": "aberration", "amount": 0.0010, "radial": True},
        {"stage": "sharpen", "amount": 0.32, "radius": 1.1},
        {"stage": "grain", "amount": 0.030, "size": 1.0, "luminance_modulated": True},
    ],
}


#: the median display luminance a night shot should sit at. Measured on the picture as rendered,
#: the shots span 0.16 (L3 heli tracking) to 0.74 (C3 wheel macro) -- 2.2 stops apart, because one
#: global EV was asked to serve both a 232 m aerial and a lens-length beauty pass on chrome.
GRADE_TARGET_MEDIAN = float(os.environ.get("GRADE_TARGET", "0.21"))
GRADE_EV_CLAMP = (-2.2, 0.35)


def post_spec_for(frame: int, ev: float = 0.0) -> dict:
    """The one chain, per frame: exposure first, then the look.

    Only the grain seed advances between frames (so grain flickers like film instead of sitting on
    the image as a fixed pattern), and ``ev`` is constant *within a shot* -- it comes from
    :func:`shot_exposures`, never from the frame itself, because a level that moves frame to frame
    reads as breathing.
    """
    cfg = json.loads(json.dumps(POST_SPEC))
    stages = cfg["stages"]
    if abs(float(ev)) > 1e-6:
        stages.insert(0, {"stage": "expose", "ev": float(ev), "roll": "none"})
    for st in stages:
        if isinstance(st, dict) and st.get("stage") == "grain":
            st["seed"] = frame
    return {"stages": stages}


def shot_exposures(frames: list[int] | None = None) -> dict[int, float]:
    """Match the shots by measuring them, the way a colourist matches a reel.

    Reads each raw frame's median luminance, takes the *median across the shot* (an outlier frame --
    the fireball, a headlamp into lens -- must not move a whole shot's level), and converts the
    distance to the target into stops. Frames are read twice overall, which costs ~25 s against a
    40-minute grade, and in exchange every shot in the cut sits at the same black level.

    Returns {frame: ev}. Clamped: post is allowed to pull an over-lit beauty pass down, and lift a
    shot that came back under, but not to invent two stops of light that were never rendered.
    """
    shots_path = ROOT / "shots.json"
    if not shots_path.exists():
        return {}
    paths = (sorted(RAW.glob("frame_*.png")) if frames is None
             else [RAW / f"frame_{f:05d}.png" for f in frames])
    med: dict[int, float] = {}
    for p in paths:
        if not p.exists():
            continue
        a = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0
        med[int(p.stem.split("_")[1])] = float(np.median(a.mean(2)))
    out: dict[int, float] = {}
    lo, hi = GRADE_EV_CLAMP
    for s in json.loads(shots_path.read_text()):
        ns = [n for n in range(int(s["first"]), int(s["last"]) + 1) if n in med]
        if not ns:
            continue
        m = float(np.median([med[n] for n in ns]))
        ev = max(lo, min(hi, math.log2(GRADE_TARGET_MEDIAN / max(m, 1e-3))))
        for n in ns:
            out[n] = round(ev, 3)
    return out


def load_progress() -> dict:
    if PROGRESS.exists():
        try:
            return json.loads(PROGRESS.read_text())
        except Exception:
            pass
    return {"frames": {}, "seconds": 0.0, "rendered": 0, "started": time.time()}


def save_progress(p: dict) -> None:
    PROGRESS.write_text(json.dumps(p, indent=2))


def frame_path(frame: int, folder: Path = RAW) -> Path:
    return folder / f"frame_{frame:05d}.png"


def chain_id() -> str:
    """Fingerprint of everything that decides the look: the stage chain, the match target, the clamp.

    The skip-if-mtime rule below is what makes re-grading cheap, and it is also a trap: grade the
    reel, change the grade, and every existing frame is silently *kept* — the encoder then mixes two
    looks in one file and nothing says so. The fingerprint is stored next to the graded frames, and a
    mismatch throws the whole set away rather than trusting a timestamp.
    """
    import hashlib

    blob = json.dumps({"post": POST_SPEC, "target": GRADE_TARGET_MEDIAN,
                       "clamp": GRADE_EV_CLAMP}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def grade_existing(seed_base: int = 0) -> int:
    """Run the declarative post chain over the raw frames and write the graded set."""
    FIN.mkdir(parents=True, exist_ok=True)
    stamp = FIN / "chain.json"
    here = chain_id()
    stale = stamp.exists() and stamp.read_text().strip() != here
    if stale:
        removed = 0
        for old in FIN.glob("frame_*.png"):
            old.unlink()
            removed += 1
        print(f"post chain changed ({stamp.read_text().strip()} -> {here}): "
              f"discarded {removed} stale graded frames")
    stamp.write_text(here + "\n")

    evs = shot_exposures()
    n = 0
    t0 = time.time()
    for src in sorted(RAW.glob("frame_*.png")):
        frame = int(src.stem.split("_")[1])
        dst = FIN / src.name
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            n += 1
            continue
        img = np.asarray(Image.open(src).convert("RGB"), np.float32) / 255.0
        out = POST.process(img, post_spec_for(frame + seed_base, evs.get(frame, 0.0)))
        Image.fromarray((np.clip(out, 0, 1) * 255.0 + 0.5).astype(np.uint8)).save(dst)
        n += 1
    print(f"graded {n} frames in {time.time()-t0:.1f}s -> {FIN} "
          f"(chain {here}, {len(set(evs.values()))} distinct shot levels)")
    return n


def ffmpeg_binary() -> str | None:
    """Find an encoder that can actually write sound.

    Blender's bundled libav can encode this film's video -- verified: it writes H.264 into MP4 at
    1280x720 with no system ffmpeg present -- but this build is **compiled without Audaspace**, so
    ``sequences.new_sound`` raises and the VSE has nothing to mix down: a Blender encode of the
    picture is always silent. ``video.encode_sequence`` now says so in its warnings instead of
    returning a silent clip as though it had honoured ``audio=``. So the mux needs a real binary:

    1. ``ffmpeg`` on PATH, if the machine has one;
    2. the static binary the ``imageio-ffmpeg`` wheel ships -- pip is reachable here where apt is not;
    3. ``None``, and the caller falls back to the silent Blender encode and reports it.
    """
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg                                  # noqa: PLC0415 - optional wheel

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        return exe if os.path.exists(exe) else None
    except Exception:  # noqa: BLE001 - no wheel, no network: fall back quietly, the caller reports
        return None


def encode(fps: float = 24.0, audio: str | None = None, out_name: str = "billions_last_lap.mp4",
           crf: int = 19, maxrate_mbps: float = 12.0) -> dict:
    """Encode the graded sequence, muxing the soundtrack when an encoder can carry it.

    ``crf``/``maxrate`` exist because of the grade: 0.030 film grain over a near-black night sky is
    the most expensive content H.264 knows about, and an unconstrained CRF 17 pass measured 38 Mbps
    on the first 64 frames -- 285 MB for 60 s, over the 100 MB a Drive upload accepts. The rate
    ceiling buys a predictable size and keeps the grain instead of smoothing it away.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / out_name
    src = FIN if any(FIN.glob("frame_*.png")) else RAW
    frames = sorted(src.glob("frame_*.png"))
    if not frames:
        return {"error": "no frames to encode"}
    pat = str(src / "frame_%05d.png")
    audio = audio or str(OUT / "lastlap_audio.wav")
    if not os.path.exists(audio):
        alt = Path("out/film/lastlap_audio.wav")          # where --audio auto wrote it
        audio = str(alt) if alt.exists() else None
    binary = ffmpeg_binary()

    if not binary:
        # last resort: Blender's libav. Correct video, and silent -- reported, never hidden.
        from kartik import video

        job = video.encode([str(f) for f in frames], dst, fps=fps, codec="mp4",
                           audio=audio, quality="HIGH")
        return {"encoder": "blender_libav", "out": str(dst), "frames": len(frames),
                "audio": None, "silent": True, "warnings": job.warnings,
                "note": "no ffmpeg binary and this Blender lacks Audaspace: video only"}

    cmd = [binary, "-y", "-hide_banner", "-loglevel", "error", "-framerate", f"{fps:.6f}",
           "-start_number", str(int(frames[0].stem.split('_')[1])), "-i", pat]
    if audio:
        cmd += ["-i", str(audio), "-c:a", "aac", "-b:a", "192k", "-shortest"]
    else:
        cmd += ["-an"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
            "-maxrate", f"{maxrate_mbps:.0f}M", "-bufsize", f"{maxrate_mbps * 2:.0f}M",
            "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
            "-movflags", "+faststart", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    size = dst.stat().st_size if dst.exists() else 0
    seconds = max(len(frames) / fps, 0.001)
    return {"returncode": r.returncode, "encoder": binary, "out": str(dst),
            "stderr": r.stderr[-800:] if r.returncode else "",
            "frames": len(frames), "seconds": round(seconds, 2), "source": str(src),
            "audio": audio, "silent": audio is None, "crf": crf,
            "maxrate_mbps": maxrate_mbps, "size_mb": round(size / 1e6, 1),
            "mb_per_s": round(size / 1e6 / seconds, 2)}


def build_audio(path: str | None = None, quality: float = 0.6) -> dict:
    """Synthesise the soundtrack from the solved motion and write it as a WAV.

    Nothing here is a stock loop: the engine tone is read off ``rpm``/``gear`` per frame, the
    squeal from ``slip``, the rush from ``v``, and the impact from the event the solver recorded --
    so the cut needs no relighting of the audio when the picture changes, and the licence position
    is that the whole track is original to this repository (see AUDIO_LICENSES.md).
    """
    from kartik import audio as AUDIO

    _spec, ctx = lastlap.build(lastlap.NFRAMES, quality)
    sc = AUDIO.score(states=ctx["states"], shots=ctx["shots"], crash=ctx.get("crash") or {},
                     fps=lastlap.FPS, model="pagani_huayra", hero_index=0,
                     duration_frames=lastlap.NFRAMES, rotors=(11.0, 9.5, 10.2))
    OUT.mkdir(parents=True, exist_ok=True)
    dst = Path(path) if path else OUT / "lastlap_audio.wav"
    mix = sc.mix()
    AUDIO.write_wav(dst, mix, sc.sample_rate)
    stem_dir = dst.parent / "stems"
    for st in sc.stems:                                   # stems, so the mix can be redone offline
        AUDIO.write_wav(stem_dir / f"{st.name}.wav", st.data * st.gain, sc.sample_rate)
    return {"wav": str(dst), "seconds": round(len(mix) / sc.sample_rate, 2),
            "peak": round(float(np.abs(mix).max()), 3), "stems": AUDIO.stem_report(sc),
            "notes": sc.notes}


def render(frames: list[int], per_shot_camera: dict[int, str], quality: float, resume: bool = True,
           note: str = "") -> dict:
    """Render a frame list in chronological order, re-ingesting the scene only when it changes.

    Two costs dominate a CPU render of this city and they are completely different animals:

    * **Re-ingest (~220 s).** ``hide_render`` is a document property, so a shot whose cull set
      differs from the previous one forces Cycles to rebuild the BVH for 1053 towers.
    * **A frame (~14 s).** Once the document is stable, a frame costs the same whether it is
      4 samples or 48: the time is geometry sync, not sampling.

    The first version of this function grouped frames by camera, which paid a re-ingest 26 times.
    It now walks the frames in order and re-sends the scene only when the *visibility signature*
    actually changes -- the shot list was arranged so the cull-heavy macro block is contiguous --
    and switches cameras per call, which the backend applies without a rebuild.
    """
    RAW.mkdir(parents=True, exist_ok=True)
    prog = load_progress()
    t_build = time.time()
    spec, ctx = lastlap.build(lastlap.NFRAMES, quality)
    shot_of = {}
    for sh in ctx["shots"]:
        for f in range(sh["first"], sh["last"] + 1):
            shot_of[f] = sh
    stats = {"render_seconds": 0.0, "n": 0, "skipped": 0, "failed": [], "set_seconds": 0.0,
             "reingests": 0}
    pending = [f for f in frames if not (resume and frame_path(f).exists())]
    stats["skipped"] = len(frames) - len(pending)
    print(f"scene built in {time.time()-t_build:.1f}s | {len(spec.objects)} objects | "
          f"{len(pending)}/{len(frames)} frames to render", flush=True)
    current = None
    with Studio(name="film", opts={"out": str(ROOT / "studio")}) as kas:
        for idx, f in enumerate(pending):
            sh = shot_of.get(f)
            if sh is None:
                stats["failed"].append({"frame": f, "error": "no shot owns this frame"})
                continue
            vis = lastlap.apply_shot_visibility(spec, ctx, sh)
            cam = f"cam_{sh['name']}"
            if vis["signature"] != current:
                spec.camera = cam
                t0 = time.time()
                try:
                    kas.call("scene.set", {"scene": spec.to_dict()})
                except Exception as exc:
                    stats["failed"].append({"frame": f, "error": f"scene.set: {str(exc)[:160]}"})
                    current = None
                    continue
                stats["set_seconds"] += time.time() - t0
                stats["reingests"] += 1
                current = vis["signature"]
                print(f"  [{sh['name']}] scene re-ingested in {time.time()-t0:.1f}s "
                      f"(culls {vis['hidden']})", flush=True)
            dst = frame_path(f)
            t1 = time.time()
            try:
                rep = kas.still(frame=f, backend="blender", camera=cam,
                                samples=spec.render.samples,
                                resolution=list(spec.render.resolution),
                                out=str(RAW / f"tmp_{f:05d}.png"))
                got = (rep.get("paths") or [None])[0]
                if got and Path(got).exists():
                    Path(got).replace(dst)
                else:
                    raise RuntimeError(f"no output: {str(rep)[:160]}")
                dt = time.time() - t1
                stats["render_seconds"] += dt
                stats["n"] += 1
                prog["frames"][str(f)] = {"seconds": round(dt, 2), "camera": cam,
                                          "shot": sh["name"]}
                prog["rendered"] = prog.get("rendered", 0) + 1
                prog["seconds"] = round(prog.get("seconds", 0.0) + dt, 2)
                save_progress(prog)
                rate = stats["render_seconds"] / max(1, stats["n"])
                left = len(pending) - stats["n"]
                print(f"    f{f:4d} {sh['name'][:14]:<14s} {dt:5.1f}s | mean {rate:5.1f}s | "
                      f"{stats['n']}/{len(pending)} | ~{rate*left/3600:.2f} h left", flush=True)
            except Exception as exc:            # a single bad frame must not stop the picture
                stats["failed"].append({"frame": f, "error": str(exc)[:200]})
                print(f"    ! frame {f} failed: {str(exc)[:160]}", flush=True)
        save_progress(prog)
    stats["mean_seconds"] = round(stats["render_seconds"] / max(1, stats["n"]), 2)
    stats["note"] = note
    (ROOT / "render_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    return stats


def contact_sheet(frames: list[int], cols: int = 4, thumb: int = 480) -> Path | None:
    imgs = [Image.open(frame_path(f)) for f in frames if frame_path(f).exists()]
    if not imgs:
        return None
    rows = (len(imgs) + cols - 1) // cols
    w0, h0 = imgs[0].size
    th = thumb
    tw = int(th * w0 / h0)
    sheet = Image.new("RGB", (cols * tw, rows * th), (8, 8, 10))
    for i, im in enumerate(imgs):
        im = im.resize((tw, th))
        sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
    dst = ROOT / "dailies_contact_sheet.png"
    sheet.save(dst)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dailies", action="store_true", help="one frame per shot then a contact sheet")
    ap.add_argument("--chunk", type=int, default=0, help="render in chunks of N frames, resumable")
    ap.add_argument("--all", action="store_true", help="render the whole 1440-frame picture")
    ap.add_argument("--only", type=str, default="", help="frame range like 700-780")
    ap.add_argument("--post", action="store_true", help="grade existing raw frames")
    ap.add_argument("--encode", action="store_true", help="encode the graded frames")
    ap.add_argument("--quality", type=float, default=1.0)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--audio", type=str, default="",
                    help="'auto' synthesises the track from the solved physics; or pass a WAV path")
    args = ap.parse_args()

    spec, ctx = lastlap.build(lastlap.NFRAMES, args.quality)
    per_shot_camera: dict[int, str] = {}
    for s in ctx["shots"]:
        for f in range(s["first"], s["last"] + 1):
            per_shot_camera[f] = f"cam_{s['name']}"
    (ROOT).mkdir(parents=True, exist_ok=True)
    (ROOT / "shots.json").write_text(json.dumps(
        [{"name": s["name"], "first": s["first"], "last": s["last"], "lens": s["lens"],
          "fstop": s["fstop"], "kind": s["kind"], "camera": f"cam_{s['name']}", "note": s["note"]}
         for s in ctx["shots"]], indent=2))

    if args.post or args.encode or args.audio:
        wav = None
        if args.audio:
            # --audio auto  (or --audio '' ) synthesises the track from the physics; a path uses it
            if args.audio.lower() in ("auto", "synth", "procedural"):
                info = build_audio()
                print(json.dumps({k: v for k, v in info.items() if k != "stems"}, indent=2))
                wav = info["wav"]
            else:
                wav = args.audio
        if args.post:
            grade_existing()
        if args.encode:
            print(json.dumps(encode(audio=wav), indent=2))
        return 0

    if args.dailies:
        picks = [int(round(s["first"] + (s["last"] - s["first"]) * 0.5)) for s in ctx["shots"]]
        stats = render(picks, per_shot_camera, args.quality, note="dailies")
        print(json.dumps(stats, indent=2)[:600])
        sheet = contact_sheet(picks)
        print("contact sheet:", sheet)
        return 0

    if args.only:
        # accept both a range (700-780) and an explicit list (40,816,1290) -- the anchors the
        # look is tuned on are scattered across the picture, not contiguous
        frames = []
        for part in args.only.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = (part.split("-") + [part])[:2]
                frames.extend(range(int(a), int(b) + 1))
            else:
                frames.append(int(part))
    elif args.all:
        frames = list(range(1, lastlap.NFRAMES + 1))
    else:
        frames = list(range(1, min(120, lastlap.NFRAMES) + 1))
    if args.chunk:
        for i in range(0, len(frames), args.chunk):
            block = frames[i:i + args.chunk]
            st = render(block, per_shot_camera, args.quality, resume=not args.no_resume,
                        note=f"chunk {i//args.chunk}")
            print(f"[chunk {i//args.chunk}] {st['n']} frames, mean {st['mean_seconds']}s, "
                  f"skipped {st['skipped']}", flush=True)
    else:
        st = render(frames, per_shot_camera, args.quality, resume=not args.no_resume)
        print(json.dumps(st, indent=2)[:800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
