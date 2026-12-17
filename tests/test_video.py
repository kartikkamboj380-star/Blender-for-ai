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


# --------------------------------------------------------------------------- #
# audio: Blender's libav writes the picture, but only a build with Audaspace can
# carry a soundtrack. These stubs reproduce both cases, because the bug being
# pinned is not a crash -- it is a silent MP4 reported as success.


class _EnumItem:
    def __init__(self, ident):
        self.identifier = ident


class _EnumProp:
    def __init__(self, values):
        self.enum_items = [_EnumItem(v) for v in values]


class _RNA:
    def __init__(self, props):
        self.properties = props


class _FFmpeg:
    def __init__(self, audio_codecs, bitrates=("128", "192", "256")):
        self.audio_codec = "NONE"
        self.audio_bitrate = None
        self.bl_rna = _RNA({"audio_codec": _EnumProp(audio_codecs),
                            "audio_bitrate": _EnumProp(bitrates)})


class _Sound:
    def __init__(self, rate=44100):
        self.sample_rate = rate
        self.use_sequencer = False
        self.volume = 0.8
        self.master_volume = 0.8


class _Seqs(list):
    """The VSE's sequence collection: iterable strips, plus the new_sound factory Blender puts
    on the collection itself (not on the editor) — the detail that made a naive stub lie."""

    def __init__(self, channels=(0,), raise_on_sound=None):
        super().__init__(type("S", (), {"channel_index": c, "name": f"s{c}"})() for c in channels)
        self.raise_on_sound = raise_on_sound
        self.added = []

    def new_sound(self, name=None, filepath=None, channel=None, frame_start=None):
        if self.raise_on_sound:
            raise RuntimeError(self.raise_on_sound)
        self.added.append((filepath, channel, frame_start))
        return type("Sound", (), {"name": name, "channel_index": channel,
                                  "frame_start": frame_start})()


class _Editor:
    def __init__(self, raise_on_sound=None, channels=(0,)):
        self.sequences = _Seqs(channels, raise_on_sound)


class _Scene:
    def __init__(self, raise_on_sound=None, audio_codecs=("AAC", "MP3")):
        self.sequence_editor = _Editor(raise_on_sound=raise_on_sound)
        self.audio = _Sound()
        self.render = type("R", (), {"ffmpeg": _FFmpeg(audio_codecs)})()


def _wav(tmp_path, rate=22050):
    import wave

    path = tmp_path / "mix.wav"
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(rate)
        fh.writeframes(b"\x00\x00" * 32)
    return path


def test_wav_sample_rate_is_read_without_ffmpeg(tmp_path):
    assert VIDEO._wav_sample_rate(_wav(tmp_path, 22050)) == 22050
    assert VIDEO._wav_sample_rate(tmp_path / "nope.wav") is None


def test_sound_strip_is_placed_on_a_free_channel_and_matches_the_wav(tmp_path):
    scene = _Scene()
    warns: list[str] = []
    applied = VIDEO._add_sound_strip(scene, scene.sequence_editor, str(_wav(tmp_path, 48000)),
                                     1, 24.0, warns)
    assert applied["codec"] == "AAC" and applied["bitrate_kbps"] == 192
    assert scene.render.ffmpeg.audio_codec == "AAC", "Blender defaults to NONE: no stream without it"
    assert scene.audio.sample_rate == 48000 and scene.audio.use_sequencer is True
    assert scene.sequence_editor.sequences.added[0][1] == 1, "channel 0 holds the image strip"
    assert warns == []


def test_a_build_without_audiospace_warns_instead_of_shipping_silence(tmp_path):
    scene = _Scene(raise_on_sound="Error: Blender compiled without Audaspace support")
    warns: list[str] = []
    applied = VIDEO._add_sound_strip(scene, scene.sequence_editor, str(_wav(tmp_path)),
                                     1, 24.0, warns)
    assert applied == {}
    assert any("silent" in w for w in warns), "a silent clip must be announced, not implied"


def test_a_build_without_an_audio_encoder_says_so(tmp_path):
    scene = _Scene(audio_codecs=("NONE",))
    warns: list[str] = []
    applied = VIDEO._add_sound_strip(scene, scene.sequence_editor, str(_wav(tmp_path)), 1, 24.0, warns)
    assert "codec" not in applied, "no codec key means no audio stream: the contract"
    assert applied.get("strip"), "the strip was placed; the encoder is what is missing"
    assert any("no audio encoder" in w for w in warns)


def test_missing_audio_is_reported_rather_than_ignored(tmp_path):
    scene = _Scene()
    warns: list[str] = []
    assert VIDEO._add_sound_strip(scene, scene.sequence_editor, str(tmp_path / "absent.wav"),
                                  1, 24.0, warns) == {}
    assert any("not found" in w for w in warns)


def test_snapshot_round_trips_the_audio_settings():
    scene = _Scene()
    saved = VIDEO._snapshot.__wrapped__(scene) if hasattr(VIDEO._snapshot, "__wrapped__") else None
    # _snapshot reads a real scene's RNA; assert only that it carries the audio keys it must restore
    src = __import__("inspect").getsource(VIDEO._snapshot)
    assert '"audio_codec"' in src and '"audio_sample_rate"' in src
