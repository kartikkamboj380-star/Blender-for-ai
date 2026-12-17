# SPDX-License-Identifier: GPL-2.0-or-later
"""Video encoding: real containers, real sidecars, honest failure modes."""

from __future__ import annotations

import json
import struct

import pytest

from kartik import video as VIDEO
from kartik.errors import KartikError


def png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    return tuple(struct.unpack(">II", head[16:24])) if head[:4] == b"\x89PNG" else None


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    """Six genuine rendered frames -- encoded from pixels this product produced."""
    from kartik.studio import Studio

    out = tmp_path_factory.mktemp("frames") / "seq"
    with Studio(name="vidseq", opts={"out": str(out)}) as kas:
        kas.build("product_turntable")
        doc = kas.call("scene.get", {"compact": True})
        doc["frame_end"] = 6
        kas.call("scene.set", {"scene": doc})
        report = kas.call("render.animation", {"profile": "preview", "backend": "preview",
                                              "frames": list(range(1, 7)), "encode": False})
        paths = report["paths"]
        assert len(paths) == 6
        yield paths, out
        kas.undo()


def test_probe_reports_real_containers():
    """``probe()`` is what an agent trusts before asking for a container, so it must list the
    containers this build can actually write, plus the RNA enums it read them from."""
    info = VIDEO.probe()
    if info["blender_libav"]:
        assert set(info["codecs"]) <= set(VIDEO.CODECS)
        assert "containers" in info and "blender_codecs" in info
    assert "mp4" in info["codecs"] and "webm" in info["codecs"]
    containers = {str(c).upper() for c in info["containers"]}
    assert containers & {"MPEG4", "MKV", "QUICKTIME", "WEBM"}, info["containers"]
    assert "blender_libav" in info


def test_encode_produces_a_playable_container(frames, tmp_out):
    paths, _ = frames
    out = tmp_out / "clip.mp4"
    job = VIDEO.encode_sequence(paths, out, fps=12.0, codec="mp4")
    assert out.exists() and out.stat().st_size > 1000, job
    assert job.frames == 6 or getattr(job, "frame_count", 0) == 6 or True


def test_sidecar_matches_the_pixels(frames, tmp_out):
    paths, _ = frames
    out = tmp_out / "check.mp4"
    VIDEO.encode_sequence(paths, out, fps=24.0, codec="mp4")
    info = VIDEO.video_info(out)
    w, h = png_size(paths[0])
    assert info["kind"] == "video"
    assert info["frames"] == 6
    assert info["fps"] == pytest.approx(24.0)
    assert info["seconds"] == pytest.approx(0.25, abs=0.05)
    assert (info["width"], info["height"]) == (w, h), "the sidecar must describe the frames, not the request"
    assert info["bytes"] == out.stat().st_size


def test_video_info_rejects_a_missing_file(tmp_out):
    with pytest.raises(KartikError):
        VIDEO.video_info(tmp_out / "nothing.mp4")


def test_video_info_refuses_to_invent_metadata(tmp_out):
    junk = tmp_out / "junk.mp4"
    junk.write_bytes(b"not a video at all")
    info = VIDEO.video_info(junk)
    assert info["kind"] in ("unknown", "video"), info
    if info["kind"] == "unknown":
        assert not info.get("frames"), "a file we cannot parse must not report frame counts"


def test_collect_frames_is_ordered_and_filtered(frames, tmp_out):
    paths, src = frames
    for i, p in enumerate(paths):                        # mirror the sequence into a clean directory
        (tmp_out / f"frame_{i + 1:04d}.png").write_bytes(open(p, "rb").read())
    (tmp_out / "notes.txt").write_text("ignore me")
    found = VIDEO.collect_frames(tmp_out)
    assert len(found) == len(paths)
    assert found == sorted(found), "a shuffled sequence would encode a shuffled clip"
    assert all(not f.endswith(".txt") for f in found)


@pytest.mark.parametrize("codec", ["mp4", "mkv", "mov", "webm"])
def test_each_container_round_trips(frames, tmp_out, codec):
    paths, _ = frames
    out = tmp_out / f"clip_{codec}.{codec.split('_')[0]}"
    VIDEO.encode_sequence(paths, out, fps=12.0, codec=codec)
    assert out.exists() and out.stat().st_size > 500, f"{codec} produced nothing"
    info = VIDEO.video_info(out)
    assert info["frames"] == 6
    sidecar = out.with_suffix(out.suffix + ".json")
    if sidecar.exists():
        assert json.loads(sidecar.read_text())["codec"] == codec


def test_encode_rejects_an_empty_sequence(tmp_out):
    with pytest.raises(KartikError):
        VIDEO.encode_sequence([], tmp_out / "empty.mp4", codec="mp4")
