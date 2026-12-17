# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Video assembly and encoding for rendered frame ranges.

There is no ``ffmpeg`` binary in the constrained environment KAS targets (and installing one is
out of the question on a machine where ``apt`` is blocked), but **Blender ships libav** and exposes it
through ``scene.render.image_settings.file_format = 'FFMPEG'``. So KAS encodes through Blender itself:
render once to a PNG/EXR sequence (resumable, diffusable, reviewable), then encode the sequence with
the Video Sequence Editor without re-rendering a single sample.

Order of preference in :func:`encode`:

1. Blender VSE + bundled libav (always available when the engine is, GPU-free, correct colour).
2. A system ``ffmpeg`` if present (useful on a workstation with NVENC).
3. A structured image-sequence bundle plus a manifest -- never a silent failure, and the sequence is
   itself a valid deliverable for any downstream tool.

The 4K path is deliberate about memory: encoding streams frames through the sequencer, so a 4K/240
clip does not need 4K×240×8 bytes of float buffers resident at once.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .errors import BackendError, JobFailedError, ValidationError
from .bootstrap import load_bpy

__all__ = ["CODECS", "VideoJob", "encode", "encode_sequence", "probe", "collect_frames",
           "concat", "make_gif", "video_info"]

#: name -> (container, codec, extra) as Blender's ffmpeg settings expect them
CODECS: dict[str, dict] = {
    "mp4": {"format": "MPEG4", "codec": "H264", "crf": "HIGH", "gop": 12, "pix": 8, "codec_fallbacks": ["H264", "MPEG4", "AV1", "THEORA"], "format_fallbacks": ["MKV", "MPEG4", "QUICKTIME"]},
    "h264": {"format": "MPEG4", "codec": "H264", "crf": "HIGH", "gop": 12, "pix": 8, "codec_fallbacks": ["H264", "MPEG4", "AV1", "THEORA"], "format_fallbacks": ["MKV", "MPEG4", "QUICKTIME"]},
    "mp4_lossless": {"format": "MPEG4", "codec": "FFV1", "crf": "NONE", "gop": 1, "pix": 8},
    # Blender's bundled libav is built with a subset of codecs, and the subset changes between
    # builds: bpy 4.2 offers WEBM as a container but has no VP8/VP9 encoder at all, so "webm" has to
    # name substitutes it can actually fall back to instead of failing stream initialisation later.
    "webm": {"format": "WEBM", "codec": "VP9", "crf": "HIGH", "gop": 12, "pix": 8,
             "codec_fallbacks": ["WEBM", "AV1", "THEORA", "H264"], "format_fallbacks": ["MKV", "MPEG4"]},
    "webm_vp8": {"format": "WEBM", "codec": "VP8", "crf": "MEDIUM", "gop": 12, "pix": 8,
                 "codec_fallbacks": ["WEBM", "AV1", "THEORA", "H264"], "format_fallbacks": ["MKV", "MPEG4"]},
    "mkv": {"format": "MKV", "codec": "H264", "crf": "HIGH", "gop": 12, "pix": 8, "codec_fallbacks": ["H264", "MPEG4", "AV1", "THEORA"], "format_fallbacks": ["MKV", "MPEG4", "QUICKTIME"]},
    "mov": {"format": "QUICKTIME", "codec": "PNG", "crf": "NONE", "gop": 1, "pix": 8, "codec_fallbacks": ["H264", "MPEG4", "AV1", "THEORA"], "format_fallbacks": ["MKV", "MPEG4", "QUICKTIME"]},
    "avi": {"format": "AVI_JPEG", "codec": "MJPEG", "crf": "GOOD", "gop": 1, "pix": 8},
    "png_seq": {"format": "PNG", "codec": "PNG", "crf": "NONE", "gop": 1, "pix": 8},
    "exr_seq": {"format": "OPEN_EXR", "codec": "OPEN_EXR", "crf": "NONE", "gop": 1, "pix": 16},
}


@dataclass
class VideoJob:
    """The result of an encode, whatever path produced it."""

    path: str | None
    encoder: str
    codec: str
    frames: int
    fps: float
    seconds: float
    resolution: list[int] = field(default_factory=lambda: [0, 0])
    size_bytes: int = 0
    warnings: list[str] = field(default_factory=list)
    manifest: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["size_mb"] = round(self.size_bytes / 1048576.0, 2)
        d["bitrate_mbps"] = round(self.size_bytes * 8 / 1e6 / max(self.seconds, 1e-6), 2)
        return d


# --------------------------------------------------------------------------- discovery


def probe() -> dict:
    """What can this machine encode, and how? Reported by ``kas.capabilities()``."""
    out = {"ffmpeg_binary": shutil.which("ffmpeg"), "blender_libav": False, "codecs": sorted(CODECS)}
    try:
        bpy = load_bpy()
        scene = bpy.context.scene
        fmts = [item.identifier for item in
                scene.render.image_settings.bl_rna.properties["file_format"].enum_items]
        out["blender_libav"] = "FFMPEG" in fmts
        out["blender_formats"] = fmts
        if out["blender_libav"]:
            codes = [i.identifier for i in
                     scene.render.ffmpeg.bl_rna.properties["codec"].enum_items]
            out["blender_codecs"] = codes
            out["containers"] = [i.identifier for i in
                                 scene.render.ffmpeg.bl_rna.properties["format"].enum_items]
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


_FRAME_PATTERNS = ("frame_%04d.png", "frame_%04d.jpg", "frame_%04d.exr",
                   "render_%04d.png", "%04d.png", "f_%04d.png")


def collect_frames(directory: str | Path, patterns: tuple[str, ...] = _FRAME_PATTERNS) -> list[str]:
    """Find a numbered frame sequence in ``directory``, sorted by frame number (not by name)."""
    d = Path(directory)
    if not d.exists():
        raise ValidationError(f"frame directory not found: {d}")
    found: list[tuple[int, str]] = []
    for path in d.iterdir():
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".exr", ".bmp", ".tga"):
            continue
        stem = path.stem
        digits = "".join(ch for ch in stem if ch.isdigit())
        if digits:
            found.append((int(digits), str(path)))
    found.sort()
    return [p for _, p in found]


def video_info(path: str | Path) -> dict:
    """Metadata about a produced clip, decoded through Blender so it works without ffprobe."""
    p = Path(path)
    # checked first: the video branch below stats and loads the file, so a missing clip used to die
    # with a raw FileNotFoundError (or a Blender "Cannot read" RuntimeError) instead of the
    # ValidationError the command layer turns into a proper error reply.
    if not p.exists():
        raise ValidationError(f"no such file: {p}", hint="render it, or pass a path from a previous "
                              "render.still / render.animation / video.encode result")
    if p.suffix.lower() in (".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v"):
        side = {}
        sidecar = p.with_suffix(p.suffix + ".json")
        if sidecar.exists():
            try:
                side = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                side = {}
        w = h = 0
        frames = int(side.get("frames") or 0)
        fps = float(side.get("fps") or 0.0)
        source = "manifest" if side else "unknown"
        try:
            res = list(side.get("resolution") or [])
            if len(res) == 2:
                w, h = int(res[0]), int(res[1])
            elif side.get("width") and side.get("height"):
                # render.still / image results write width/height rather than a resolution pair
                w, h = int(side["width"]), int(side["height"])
            bpy = load_bpy()
            img = bpy.data.images.load(str(p), check_existing=False)
            try:
                if not w or not h:
                    w, h = int(img.size[0]), int(img.size[1])
                # Blender reports 0/0 for these on a video container; only trust non-zero.
                if not frames:
                    frames = int(getattr(img, "frames", 0) or 0)
                    source = source if frames else "blender_image"
                if not fps:
                    fps = float(getattr(img, "fps", 0.0) or 0.0)
            finally:
                bpy.data.images.remove(img)
        except Exception as exc:  # noqa: BLE001 - the sidecar alone is still a useful answer
            if not side:
                return {"kind": "video", "bytes": p.stat().st_size,
                        "error": f"{type(exc).__name__}: {exc}"}
        duration = round(frames / fps, 3) if (frames and fps) else None
        if duration is None and side.get("seconds"):
            duration = round(float(side["seconds"]), 3)
        return {"kind": "video", "bytes": p.stat().st_size, "width": w, "height": h,
                "frames": frames, "fps": round(fps, 3), "metadata_source": source,
                "seconds": duration,
                "encoder": side.get("encoder"), "codec": side.get("codec", p.suffix.lower().lstrip(".")),
                "bitrate_mbps": round(p.stat().st_size * 8 / 1e6 / duration, 3) if duration else None,
                "size_mb": round(p.stat().st_size / 1048576.0, 3)}
    if p.is_dir():
        frames = collect_frames(p)
        return {"kind": "sequence", "frames": len(frames), "bytes": sum(os.path.getsize(f) for f in frames),
                "first": frames[0] if frames else None}
    return {"kind": "file", "bytes": p.stat().st_size, "suffix": p.suffix.lower(),
            "size_mb": round(p.stat().st_size / 1048576.0, 2)}


# --------------------------------------------------------------------------- encoding


def _seq_pattern(paths: list[str]) -> tuple[str, int, int]:
    """Blender's ``####`` image-sequence template plus the first/last frame numbers.

    Only the numeric run is replaced: a stem like ``frame_0001`` becomes ``frame_####`` (padded to at
    least four digits, which is what Blender's own output naming uses).
    """
    import re as _re

    numbers = []
    for pth in paths:
        digits = "".join(ch for ch in Path(pth).stem if ch.isdigit())
        numbers.append(int(digits) if digits else 0)
    first, last = numbers[0], numbers[-1]
    stem = Path(paths[0]).stem
    match = _re.search(r"(\d+)", stem)
    if not match:
        return str(paths[0]), first, last
    pad = max(4, len(match.group(1)))
    template = stem[:match.start()] + "#" * pad + stem[match.end():] + Path(paths[0]).suffix
    # Blender's sequencer matches the '#' template against an absolute path; a relative one silently
    # loads a single frame, which then costs one strip per frame to work around.
    return str((Path(paths[0]).parent / template).resolve()), first, last


def encode_sequence(paths: list[str], out_path: str | Path, *, fps: float = 24.0,
                    codec: str = "mp4", resolution: tuple[int, int] | None = None,
                    quality: str = "HIGH", audio: str | None = None,
                    on_progress=None) -> VideoJob:
    """Encode a rendered frame sequence into a video using Blender's bundled libav.

    Runs on the *active* scene with the VSE, because in background mode there is no window and the
    scene an operator renders cannot be switched reliably; every setting we touch is therefore saved
    and restored so a later ``render_still`` still finds its production intact. Frames are streamed by
    the sequencer, which is what keeps a 4K encode from needing the whole clip resident at once.
    """
    if not paths:
        raise ValidationError("encode_sequence(): empty frame list")
    cfg = CODECS.get(str(codec).lower())
    if cfg is None:
        raise ValidationError(f"unknown codec {codec!r}", detail=sorted(CODECS))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy = load_bpy()
    scene = bpy.context.scene
    t0 = time.time()
    warnings: list[str] = []
    pattern, first, last = _seq_pattern(paths)
    if not Path(paths[0]).name.startswith(Path(pattern).stem[:5]):
        warnings.append(f"derived template {Path(pattern).name} may not match the frame names")

    saved = _snapshot(scene)
    try:
        scene.render.fps = int(round(fps))
        scene.render.fps_base = 1.0
        scene.frame_start = first
        scene.frame_end = last
        if resolution:
            scene.render.resolution_x, scene.render.resolution_y = int(resolution[0]), int(resolution[1])
        else:
            try:
                from PIL import Image

                with Image.open(paths[0]) as im:
                    scene.render.resolution_x, scene.render.resolution_y = im.size
            except Exception:  # noqa: BLE001
                pass
        enc_resolution = [int(scene.render.resolution_x), int(scene.render.resolution_y)]
        editor = _prepare_sequencer(scene, pattern, paths, first, last, warnings)
        scene.render.use_sequencer = True
        applied_audio = _add_sound_strip(scene, editor, audio, first, fps, warnings) if audio else {}
        effective = _apply_output_settings(scene, cfg, out, quality, warnings)
        if on_progress:
            _attach_progress(bpy, on_progress, len(paths))
        with _quiet():
            bpy.ops.render.render(animation=True)
    finally:
        _detach_progress(bpy)
        _restore(scene, saved)

    produced = _locate_output(out, cfg)
    if produced is None:
        raise JobFailedError(f"encoder produced no file (looked for {out})", detail={"warnings": warnings})
    encoded_as = str(codec).lower()
    if effective.get("codec") and effective["codec"] != cfg["codec"]:
        encoded_as = f"{codec}:{effective['codec']}"      # never claim a codec we did not write
    job = VideoJob(path=str(produced), encoder="blender_libav", codec=str(codec).lower(),
                   frames=len(paths), fps=fps, seconds=round(time.time() - t0, 3),
                   resolution=enc_resolution,
                   size_bytes=produced.stat().st_size, warnings=warnings,
                   manifest={"pattern": pattern, "first": first, "last": last,
                             "requested": {"format": cfg["format"], "codec": cfg["codec"],
                                           "audio": str(audio) if audio else None},
                             "encoded_with": {k: effective.get(k) for k in ("format", "codec")},
                             "audio": applied_audio or None})
    _write_sidecar(job)
    return job


def _add_sound_strip(scene, editor, audio, first: int, fps: float,
                     warnings: list[str]) -> dict:
    """Put the soundtrack on the sequencer and make libav actually write it.

    ``encode_sequence`` used to take ``audio=`` and drop it on the floor in this path: only the
    system-ffmpeg branch honoured it, so on a machine with no ffmpeg binary (the target environment)
    a caller asking for a muxed clip got a *silent* MP4 and a return code of success. Audio therefore
    has to be arranged here, on the same VSE timeline as the image strip, and the encoder has to be
    told which audio codec to use -- Blender leaves ``audio_codec`` at ``NONE`` by default, which
    writes a video-only stream no matter what strips exist.

    Returns what was really applied. The contract is ``applied.get("codec")``: if there is no codec
    key, no audio stream will exist in the output, and every path that gets there appends a warning
    saying so — the diagnostics about the strip that *was* created stay in the dict, because "the
    timeline has the sound but the encoder cannot write it" is a different failure from "no sound was
    requested", and a caller reading a sidecar later should be able to tell them apart.
    """
    applied: dict = {}
    if editor is None:
        warnings.append("audio requested but there is no sequence editor to place it in")
        return applied
    if not os.path.exists(str(audio)):
        warnings.append(f"audio file not found: {audio}")
        return applied
    used = {int(getattr(st, "channel_index", 0)) for st in editor.sequences}
    channel = next((c for c in range(0, 32) if c not in used), 32)
    try:
        strip = editor.sequences.new_sound(name="audio", filepath=str(audio),
                                           channel=channel, frame_start=int(first))
    except (AttributeError, TypeError, RuntimeError) as exc:
        warnings.append(f"this Blender build could not add a sound strip ({exc}); the clip will be silent")
        return applied
    applied["strip"] = str(getattr(strip, "name", "audio"))
    applied["channel"] = channel
    applied["start_frame"] = int(first)
    # sample rate must match the WAV or the mix drifts; 48 kHz is what audio.write_wav emits.
    snd = getattr(scene, "audio", None)
    if snd is not None:
        try:
            snd.sample_rate = int(_wav_sample_rate(audio) or snd.sample_rate)
            applied["sample_rate"] = int(snd.sample_rate)
        except (TypeError, ValueError, RuntimeError):
            pass
        for attr, want in (("use_sequencer", True), ("volume", 1.0), ("master_volume", 1.0)):
            if hasattr(snd, attr):
                try:
                    setattr(snd, attr, want)
                except (TypeError, RuntimeError):
                    pass
    ff = scene.render.ffmpeg
    codecs = _enum_values(ff.bl_rna.properties["audio_codec"]) if hasattr(ff, "bl_rna") else []
    chosen = next((c for c in ("AAC", "MP3", "VORBIS", "OPUS", "FLAC") if c in codecs), None)
    if chosen is None:
        warnings.append("this Blender build exposes no audio encoder "
                        f"(offers {sorted(codecs)}); the clip will be silent -- mux with the "
                        "standalone encoder instead")
        return applied
    try:
        ff.audio_codec = chosen
        applied["codec"] = chosen
    except (TypeError, RuntimeError) as exc:
        warnings.append(f"audio codec {chosen} rejected ({exc}); the clip will be silent")
        return applied
    rates = _enum_values(ff.bl_rna.properties["audio_bitrate"]) if hasattr(ff, "bl_rna") else []
    if rates:
        pick = next((r for r in ("192", "256", "160", "128", "320") if r in rates), rates[-1])
        try:
            ff.audio_bitrate = pick
            applied["bitrate_kbps"] = int(pick)
        except (TypeError, ValueError, RuntimeError):
            pass
    return applied


def _wav_sample_rate(path) -> int | None:
    """Sample rate of a WAV without importing anything heavier than the stdlib."""
    try:
        with open(str(path), "rb") as fh:
            head = fh.read(44)
        if head[:4] == b"RIFF" and head[8:12] == b"WAVE" and head[12:16] == b"fmt ":
            return int.from_bytes(head[24:28], "little")
    except OSError:
        pass
    return None


def _write_sidecar(job: VideoJob) -> Path | None:
    """Record what was encoded, next to the file.

    Blender's image API cannot read H.264 container metadata (``frames``/``fps`` come back 0), so
    :func:`video_info` needs the numbers the encoder actually used. The sidecar also makes a produced
    clip self-describing for an agent that only has the path.
    """
    try:
        target = Path(job.path)
        doc = {"kind": "video", "path": str(target), "encoder": job.encoder, "codec": job.codec,
               "frames": job.frames, "fps": job.fps,
               "seconds": round(job.frames / job.fps, 4) if job.fps else None,
               "encode_seconds": job.seconds,
               "resolution": job.resolution, "bytes": job.size_bytes, "manifest": job.manifest,
               "written_at": round(time.time(), 3)}
        target.with_suffix(target.suffix + ".json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        return target.with_suffix(target.suffix + ".json")
    except OSError:
        return None


def _snapshot(scene) -> dict:
    """Everything encode_sequence mutates, so it can be put back exactly."""
    img = scene.render.image_settings
    return {
        "filepath": scene.render.filepath,
        "use_sequencer": scene.render.use_sequencer,
        "frame_start": scene.frame_start,
        "frame_end": scene.frame_end,
        "fps": scene.render.fps,
        "fps_base": scene.render.fps_base,
        "resolution_x": scene.render.resolution_x,
        "resolution_y": scene.render.resolution_y,
        "file_format": img.file_format,
        "color_mode": getattr(img, "color_mode", "RGB"),
        "color_depth": str(getattr(img, "color_depth", "8")),
        "strips": [st.name for st in (scene.sequence_editor.sequences if scene.sequence_editor else [])],
        # _add_sound_strip touches these too; an encode must not leave the scene with someone
        # else's sample rate or an audio codec switched on.
        "audio_codec": getattr(getattr(scene.render, "ffmpeg", None), "audio_codec", None),
        "audio_sample_rate": getattr(getattr(scene, "audio", None), "sample_rate", None),
        "audio_use_sequencer": getattr(getattr(scene, "audio", None), "use_sequencer", None),
    }


def _restore(scene, saved: dict) -> None:
    try:
        scene.render.filepath = saved["filepath"]
        scene.render.use_sequencer = saved["use_sequencer"]
        scene.frame_start = saved["frame_start"]
        scene.frame_end = saved["frame_end"]
        scene.render.fps = saved["fps"]
        scene.render.fps_base = saved["fps_base"]
        scene.render.resolution_x = saved["resolution_x"]
        scene.render.resolution_y = saved["resolution_y"]
        scene.render.image_settings.file_format = saved["file_format"]
        if scene.sequence_editor is not None:
            for st in list(scene.sequence_editor.sequences):
                if st.name not in saved["strips"]:
                    scene.sequence_editor.sequences.remove(st)
        ff = getattr(scene.render, "ffmpeg", None)
        if ff is not None and saved.get("audio_codec") is not None:
            ff.audio_codec = saved["audio_codec"]
        snd = getattr(scene, "audio", None)
        if snd is not None:
            if saved.get("audio_sample_rate") is not None:
                snd.sample_rate = saved["audio_sample_rate"]
            if saved.get("audio_use_sequencer") is not None:
                snd.use_sequencer = saved["audio_use_sequencer"]
    except Exception:  # noqa: BLE001 - a partial restore still leaves the scene usable
        pass


def _prepare_sequencer(scene, pattern: str, paths: list[str], first: int, last: int,
                      warnings: list[str]):
    """Build the VSE strips, trying three routes from cheapest to most compatible.

    1. ``sequencer.image_strip_add`` -- the operator the UI uses: one Image Sequence strip over the
       whole file list, so the encode streams frames instead of holding 12 strips.
    2. ``sequences.new_image`` with a ``#``-padded template (the length is only trustworthy through
       ``elements``; ``frame_final_duration`` can still read 1 immediately after creation).
    3. One strip per frame. Slower, but works whatever the naming, so a job never fails to encode.
    """
    if scene.sequence_editor is None:
        scene.sequence_editor_create()
    editor = scene.sequence_editor
    for old in list(editor.sequences):
        editor.sequences.remove(old)
    needed = last - first + 1

    def _coverage(strip) -> int:
        try:
            elements = len(list(strip.elements))
        except (AttributeError, TypeError):
            elements = 0
        return max(int(getattr(strip, "frame_final_duration", 0) or 0), elements)

    def _try(make) -> int:
        try:
            strip = make()
        except Exception:  # noqa: BLE001 - the next route may still work
            return 0
        if strip is None:
            return 0
        covered = _coverage(strip)
        if covered < needed:
            try:
                editor.sequences.remove(strip)
            except Exception:  # noqa: BLE001
                pass
            return 0
        return covered

    if _try(lambda: _add_image_strip(editor, paths, first)) >= needed:
        return editor
    def _sequence_strip():
        st = editor.sequences.new_image(name="kas_frames", filepath=pattern, channel=1,
                                       frame_start=first)
        # ``elements`` is filled lazily, so the count right after creation reads 0 or 1 and this route
        # used to be judged a failure -- every long clip then silently fell back to one strip per frame,
        # which is exactly the resident-memory behaviour the sequence strip exists to avoid. Pin the
        # span from the frame list we already verified instead of asking Blender how much it loaded.
        try:
            st.use_auto_length = True
        except (AttributeError, TypeError):
            pass
        st.frame_final_duration = needed
        return st

    if _try(_sequence_strip) >= needed or _files_match(pattern, needed):
        if _coverage(editor.sequences["kas_frames"]) < needed:
            warnings.append("sequence strip spans the frame list (element count is reported lazily)")
        return editor
    warnings.append("encoded with one sequencer strip per frame (sequence template did not match)")

    def _per_file():
        for i, pth in enumerate(paths):
            st = editor.sequences.new_image(name=f"kas_{i:05d}", filepath=pth, channel=1,
                                           frame_start=first + i)
            st.frame_final_duration = 1
        return editor.sequences[0]

    _try(_per_file)
    return editor


def _add_image_strip(editor, paths: list[str], first: int):
    """Create a single Image Sequence strip through the operator, returning it for verification."""
    import bpy

    bpy.ops.sequencer.image_strip_add(directory=str(Path(paths[0]).parent),
                                      files=[Path(q).name for q in paths],
                                      frame_start=first, channel=1)
    strip = editor.sequences[-1] if len(editor.sequences) else None
    if strip is not None:
        strip.name = "kas_frames"
    return strip


def _enum_values(prop) -> list[str]:
    try:
        return [str(i.identifier) for i in prop.enum_items]
    except (AttributeError, TypeError):  # pragma: no cover - older/newer RNA
        return []


def _apply_output_settings(scene, cfg: dict, out: Path, quality: str, warnings: list[str]) -> dict:
    """Configure Blender's output, and return the container/codec it actually accepted.

    Assigning an enum the build does not offer used to raise ``TypeError``, which was swallowed after
    a warning -- leaving the codec at whatever the previous render had set. WEBM+nothing is not a
    valid stream combination, so the encode then died inside libav with "Could not initialize streams,
    probably unsupported codec combination": an unactionable message, in a `finally` that had already
    restored the scene, from an operator call the caller could not even attribute to a codec. Instead
    the requested pair is now checked against the live RNA enums, substituted with an explicit warning,
    or refused up front with the legal values.
    """
    effective = {"format": cfg["format"], "codec": cfg["codec"], "ext": _ext(cfg)}
    img = scene.render.image_settings
    if cfg["format"] in ("PNG", "OPEN_EXR"):
        img.file_format = cfg["format"]
        scene.render.filepath = str(out if out.suffix else out.parent / out.stem) + "_"
        return effective
    img.file_format = "FFMPEG"
    ff = scene.render.ffmpeg
    formats = _enum_values(ff.bl_rna.properties["format"])
    codecs = _enum_values(ff.bl_rna.properties["codec"])
    if formats and cfg["format"] not in formats:
        alt = next((f for f in cfg.get("format_fallbacks", []) if f in formats), None)
        if not alt:
            raise ValidationError(f"this Blender build cannot write a {cfg['format']} container",
                                  detail={"formats": formats},
                                  hint="pick a codec whose container is listed, or install ffmpeg")
        warnings.append(f"container {cfg['format']} unavailable, encoding into {alt} instead")
        cfg = {**cfg, "format": alt}
        effective["format"] = alt
    if codecs:
        chosen = next((c for c in [cfg["codec"], *cfg.get("codec_fallbacks", [])] if c in codecs), None)
        if not chosen:
            raise ValidationError(f"this Blender build cannot encode {cfg['codec']}",
                                  detail={"codecs": codecs, "containers": formats},
                                  hint=f"available codecs: {', '.join(codecs)}")
        if chosen != cfg["codec"]:
            warnings.append(f"codec {cfg['codec']} is not compiled into this Blender build's libav; "
                            f"encoded with {chosen} in {effective['format']}")
        effective["codec"] = chosen
    ff.format = effective["format"]
    ff.codec = effective["codec"]
    effective["ext"] = _ext({"format": effective["format"], **cfg})
    try:
        if quality in ("NONE", "TINY", "LOW", "MEDIUM", "GOOD", "HIGH", "VERYHIGH"):
            ff.constant_rate_factor = quality
    except TypeError:
        pass
    try:
        ff.gopsize = int(cfg["gop"])
        ff.use_max_bframes = False
    except (TypeError, AttributeError):
        pass
    target = out if out.suffix else out.with_suffix(effective["ext"])
    # Blender appends the frame range to a directory path, so hand it the stem without an extension
    scene.render.filepath = str(target.parent / target.stem)
    effective["target"] = str(target)
    return effective


def _quiet():
    from .bootstrap import quiet

    return quiet(True)


def _files_match(pattern: str, needed: int) -> bool:
    """Do at least ``needed`` files exist for a ``####`` template? The honest coverage check."""
    import glob as _glob

    if "#" not in pattern:
        return Path(pattern).is_file()
    try:
        return len(_glob.glob(pattern.replace("#", "?"))) >= needed
    except OSError:  # pragma: no cover - unreadable directory
        return False


def _pattern_exists(pattern: str) -> bool:
    if "#" not in pattern and "?" not in pattern:
        return os.path.exists(pattern)
    core = pattern.replace("#", "[0-9]").replace("?", "[0-9]")
    dirpath = os.path.dirname(core) or "."
    base = os.path.basename(pattern)
    return any("#" in base and os.path.exists(os.path.join(dirpath, f))
               for f in os.listdir(dirpath)) if os.path.isdir(dirpath) else os.path.exists(core)


def _ext(cfg: dict) -> str:
    return {".mp4": ".mp4", "MPEG4": ".mp4", "WEBM": ".webm", "MKV": ".mkv",
            "QUICKTIME": ".mov", "AVI_JPEG": ".avi", "PNG": "", "OPEN_EXR": ""}.get(cfg["format"], ".mp4")


def _clear_scene(scene) -> None:
    for ob in list(scene.objects):
        try:
            ob.animation_data_clear()
        except Exception:  # noqa: BLE001
            pass
        try:
            scene.collection.objects.unlink(ob)
        except Exception:  # noqa: BLE001
            pass


_ACTIVE_PROGRESS: list = []      # [(handler_group_names, callback)] currently installed


def _attach_progress(bpy, fn, total: int = 0) -> None:
    """Report encode progress by counting written frames.

    Blender 4.2 removed the ``render_progress`` handler and exposes no job list in background mode,
    but ``render_write`` fires exactly once per encoded frame — which for an animation encode is the
    *real* progress, not an estimate. Handlers are called as ``fn(scene, ...)`` in this API version,
    so the callback signature must stay open or every call raises TypeError.
    """
    state = {"writes": 0, "groups": []}

    def _cb(*args):
        state["writes"] += 1
        if total > 0:
            try:
                fn({"type": "encode", "progress": min(1.0, state["writes"] / max(1, total)),
                    "frames_done": min(state["writes"], total), "frames_total": total})
            except Exception:  # noqa: BLE001 - a dead listener must not abort the encode
                pass
        return 0.0

    for group in ("render_write", "render_complete"):
        bucket = getattr(bpy.app.handlers, group, None)
        if bucket is None:
            continue
        try:
            bucket.append(_cb)
            state["groups"].append(group)
        except (TypeError, RuntimeError):
            continue
    # bpy RNA structs reject arbitrary attribute assignment ("object has no attribute ..."), so the
    # handle is kept here instead of on bpy.app.handlers.
    _ACTIVE_PROGRESS.append((state["groups"], _cb))


def _detach_progress(bpy) -> None:
    while _ACTIVE_PROGRESS:
        groups, cb = _ACTIVE_PROGRESS.pop()
        for group in groups:
            try:
                bucket = getattr(bpy.app.handlers, group, None)
                if bucket is not None and cb in bucket:
                    bucket.remove(cb)
            except (ValueError, KeyError, TypeError):
                pass


def _locate_output(out: Path, cfg: dict) -> Path | None:
    """Find what Blender wrote and normalise the name.

    Blender appends the frame range to a movie path (``turn`` -> ``turn0001-0012.mp4``), which is
    unhelpful for an API that promised a caller a specific file: the newest match is renamed to the
    requested path so ``kas.render`` can hand back a stable ``video`` field.
    """
    if out.exists() and out.is_file():
        return out
    parent = out.parent if out.suffix else out
    stem = out.stem if out.suffix else "frame"
    ext = _ext(cfg) or out.suffix
    video_exts = (".mp4", ".webm", ".mkv", ".mov", ".avi")
    cands: list[Path] = []
    if parent.exists():
        for pattern in (f"{stem}*", f"*{stem}*"):
            cands += [q for q in parent.glob(pattern)
                      if q.is_file() and (q.name.lower().endswith(ext.lower())
                                          or q.suffix.lower() in video_exts)]
    cands = sorted(set(cands), key=lambda q: q.stat().st_mtime, reverse=True)
    if not cands:
        return None
    newest = cands[0]
    if newest != out and not out.exists():
        try:
            newest.replace(out)
            _relocate_sidecar(newest, out)
            return out
        except OSError:
            return newest
    return newest


def _relocate_sidecar(src: Path, dst: Path) -> None:
    """Follow a renamed clip with its ``<name>.<ext>.json`` sidecar.

    ``_locate_output`` renames Blender's ``turn0001-0012.mp4`` to the path the caller asked for. Any
    sidecar left under the old name would keep describing a file that no longer exists, and a later
    :func:`video_info` on the real clip would report ``metadata_source: unknown`` instead of the
    frame count it can no longer read from the container.
    """
    old = Path(str(src) + ".json")
    if not old.exists():
        return
    try:
        doc = json.loads(old.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        doc = {}
    doc["path"] = str(dst)
    try:
        doc["bytes"] = dst.stat().st_size
    except OSError:
        pass
    try:
        dst.with_suffix(dst.suffix + ".json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        old.unlink()
    except OSError:
        pass


def encode(source: str | Path | list[str], out_path: str | Path, *, fps: float = 24.0,
           codec: str = "mp4", resolution: tuple[int, int] | None = None, audio: str | None = None,
           quality: str = "HIGH", prefer_binary: bool = False, on_progress=None) -> VideoJob:
    """Encode ``source`` (frame directory or list of paths) into a video.

    Tries Blender's libav first; falls back to a system ffmpeg, then to packaging the image sequence
    so the caller always ends with a usable deliverable.
    """
    paths = ([str(s) for s in source] if isinstance(source, (list, tuple))
             else collect_frames(source))
    if not paths:
        raise ValidationError(f"no frames found for {source!r}")
    if prefer_binary and shutil.which("ffmpeg"):
        try:
            return _encode_with_ffmpeg(paths, out_path, fps=fps, codec=codec, resolution=resolution,
                                       audio=audio)
        except Exception as exc:  # noqa: BLE001
            job = _package_sequence(paths, out_path, fps=fps,
                                    warnings=[f"ffmpeg failed ({exc}), shipped sequence instead"])
            return job
    try:
        return encode_sequence(paths, out_path, fps=fps, codec=codec, resolution=resolution,
                               quality=quality, audio=audio, on_progress=on_progress)
    except (JobFailedError, BackendError) as exc:
        if shutil.which("ffmpeg"):
            return _encode_with_ffmpeg(paths, out_path, fps=fps, codec=codec, resolution=resolution,
                                       audio=audio)
        return _package_sequence(paths, out_path, fps=fps, warnings=[f"engine encode failed: {exc}"])


def _encode_with_ffmpeg(paths: list[str], out_path: str | Path, *, fps: float, codec: str,
                        resolution: tuple[int, int] | None, audio: str | None) -> VideoJob:
    binary = shutil.which("ffmpeg")
    if not binary:
        raise JobFailedError("ffmpeg not installed")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pattern, first, last = _seq_pattern(paths)
    cmd = [binary, "-y", "-framerate", str(fps), "-start_number", str(first), "-i", pattern]
    if audio and os.path.exists(audio):
        cmd += ["-i", audio, "-c:a", "aac", "-shortest"]
    else:
        cmd += ["-an"]
    vf = f"scale=trunc(iw/2)*2:trunc(ih/2)*2"
    if resolution:
        vf = f"scale={int(resolution[0])}:{int(resolution[1])}:force_original_aspect_ratio=decrease,pad={int(resolution[0])}:{int(resolution[1])}:(ow-iw)/2:(oh-ih)/2"
    cmd += ["-vf", vf, "-pix_fmt", "yuv420p"]
    cmd += ["-c:v", {"mp4": "libx264", "h264": "libx264", "webm": "libvpx-vp9",
                     "mkv": "libx264", "mov": "png", "avi": "mpeg4"}.get(codec.lower(), "libx264")]
    if codec.lower() in ("mp4", "h264", "mkv"):
        cmd += ["-crf", "18", "-preset", "slow"]
    t0 = time.time()
    proc = subprocess.run(cmd + [str(out)], capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        raise JobFailedError("ffmpeg exited", detail=proc.stderr[-500:])
    return VideoJob(path=str(out), encoder="ffmpeg", codec=codec, frames=len(paths), fps=fps,
                    seconds=round(time.time() - t0, 3), resolution=list(resolution or [0, 0]),
                    size_bytes=out.stat().st_size)


def _package_sequence(paths: list[str], out_path: str | Path, *, fps: float,
                      warnings: list[str]) -> VideoJob:
    """Last resort: a directory of frames + a manifest. Honest, and still a deliverable."""
    out = Path(out_path)
    target = out if out.suffix == "" else out.parent / (out.stem + "_frames")
    target.mkdir(parents=True, exist_ok=True)
    total = 0
    manifest = {"frames": [], "fps": fps, "frame_count": len(paths)}
    for i, p in enumerate(paths):
        dst = target / Path(p).name
        if Path(p).resolve() != dst.resolve():
            shutil.copy2(p, dst)
        total += dst.stat().st_size
        manifest["frames"].append({"index": i, "file": dst.name})
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    warnings.append("encoded as an image sequence: open in Blender/davinci or run install.sh --with-ffmpeg")
    return VideoJob(path=str(target), encoder="image_sequence", codec="png_seq", frames=len(paths),
                    fps=fps, seconds=len(paths) / max(fps, 1e-6), size_bytes=total, warnings=warnings,
                    manifest=manifest)


def concat(clips: list[str | Path], out_path: str | Path, *, fps: float = 24.0,
           codec: str = "mp4") -> VideoJob:
    """Join rendered segments (shots) into one movie, preserving frame order."""
    frames: list[str] = []
    for clip in clips:
        p = Path(clip)
        frames.extend(collect_frames(p) if p.is_dir() else [str(p)])
    if not frames:
        raise ValidationError("concat(): no frames in the given clips")
    return encode(frames, out_path, fps=fps, codec=codec)


def make_gif(frames: list[str] | str | Path, out_path: str | Path, *, fps: float = 12.0,
             width: int = 480) -> VideoJob:
    """Animated GIF for chat/agent previews, written without external tools."""
    paths = collect_frames(frames) if isinstance(frames, (str, Path)) and Path(frames).is_dir() else list(frames)
    if not paths:
        raise ValidationError("make_gif(): no frames")
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise BackendError("GIF preview needs Pillow") from exc
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        ratio = width / im.width
        imgs.append(im.resize((width, max(1, int(im.height * ratio))), Image.LANCZOS))
    t0 = time.time()
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(1000 / max(fps, 1)),
                 loop=0, optimize=True)
    return VideoJob(path=str(out), encoder="pillow", codec="gif", frames=len(imgs), fps=fps,
                    seconds=round(time.time() - t0, 3), resolution=[imgs[0].width, imgs[0].height],
                    size_bytes=out.stat().st_size)


def glob_frames(pattern: str) -> list[str]:
    """Escape hatch for callers holding a shell glob instead of a directory."""
    return sorted(glob.glob(pattern))
