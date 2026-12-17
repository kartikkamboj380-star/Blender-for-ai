"""Budgeting, asset streaming, post stages and video metadata -- the parts that decide whether a
render finishes instead of being OOM-killed."""
from __future__ import annotations

import json

import numpy as np
import pytest

from kartik import memory as MEM
from kartik import post
from kartik import streaming as STR
from kartik import video as VID
from kartik.errors import MemoryBudgetError, ValidationError
from kartik.presets import scene_recipe


# -- machine profile --------------------------------------------------------

def test_machine_detection_reports_the_host_truthfully():
    machine = MEM.detect_machine()
    assert machine.cores >= 1 and machine.threads >= 1
    assert machine.ram_total_mb > 0
    assert machine.effective_ram_mb > 0
    assert machine.effective_ram_mb <= machine.ram_total_mb
    assert machine.python
    blob = str(machine.__dict__)
    assert "gpus" in blob


def test_rss_and_format_helpers():
    assert MEM.rss_mb() > 1.0
    assert MEM.peak_rss_mb() >= MEM.rss_mb() - 1.0
    # fmt_mb always divided by MB, so a kilobyte printed as "0.0MB" in doctor reports
    assert MEM.fmt_mb(1024) == "1.0KB"
    assert MEM.fmt_mb(5 * 1024 * 1024) == "5.0MB"
    assert MEM.fmt_mb(3 * 1024 ** 3) == "3.0GB"
    assert MEM.fmt_mb(12) == "12B"


# -- budget ledger ----------------------------------------------------------

def test_budget_reserves_and_refuses_to_oversell():
    """``reserve`` is denominated in megabytes, and the ledger must actually free on release."""
    b = MEM.Budget(ram_mb=1000, vram_mb=0, margin=0.1)
    assert b.available_ram_mb() <= 1000
    b.reserve("scratch", 300)
    snap = b.snapshot()
    assert snap["ram_reserved_mb"] == 300
    assert b.fits(100) and not b.fits(10_000)
    with pytest.raises(MemoryBudgetError) as exc:
        b.reserve("whole_scene", 10_000)
    assert "10000MB" in str(exc.value) and "budget" in str(exc.value).lower()
    b.release("scratch")
    b.reserve("again", 400)                          # the space came back
    assert b.snapshot()["ram_reserved_mb"] == 400


def test_blender_memory_args_translate_a_plan_into_settings():
    spec = scene_recipe("terrain_flyover")
    args = MEM.blender_memory_args(MEM.plan(spec, MEM.Budget(ram_mb=2048)))
    assert isinstance(args, dict) and args
    flat = json.dumps(args, default=str)
    assert "tile" in flat and "threads" in flat
    assert int(args["render.threads"]) >= 1
    assert args["render.threads_mode"] in ("AUTO", "FIXED")


# -- the render plan --------------------------------------------------------

def test_plan_clamps_resolution_and_samples_to_fit_ram():
    spec = scene_recipe("terrain_flyover")
    small = MEM.plan(spec, MEM.Budget(ram_mb=1024, vram_mb=0, margin=0.1))
    big = MEM.plan(spec, MEM.Budget(ram_mb=65536, vram_mb=24576, margin=0.05))
    assert small["pixels"] <= big["pixels"], "a smaller machine must not get a bigger frame"
    assert small["samples"] <= big["samples"]
    assert small["resolution"][0] * small["resolution"][1] >= small["pixels"] * 0.5
    assert small["tile_pixels"] > 0 and small["chunk_frames"] >= 1
    assert str(small["engine"]).lower() in ("cycles", "blender_eevee_next", "workbench")


def test_plan_honours_an_explicit_pixel_override_and_reports_why():
    spec = scene_recipe("product_turntable")
    plan = MEM.plan(spec, pixels_override=96 * 54)
    assert abs(plan["pixels"] - 96 * 54) <= 96 * 54 * 0.2
    text = str(plan)
    assert "pixels" in text and plan["samples"] >= 1


def test_a_time_target_reduces_samples_not_correctness():
    spec = scene_recipe("terrain_flyover")
    fast = MEM.plan(spec, target_seconds_per_frame=1.0)
    slow = MEM.plan(spec, target_seconds_per_frame=600.0)
    assert fast["samples"] <= slow["samples"]
    assert fast["denoise"] is True, "a low-sample render must be denoised"


# -- asset streaming --------------------------------------------------------

def test_asset_stream_respects_its_budget_and_reuses_work(tmp_path):
    stream = STR.AssetStream(budget_mb=4, cache_dir=str(tmp_path / "tiles"))
    made = {"n": 0}

    def loader():
        made["n"] += 1
        return np.zeros((64, 64, 3), np.float32) + 0.25

    with stream.get("brick", loader, kind="texture") as handle:
        assert handle.data.shape == (64, 64, 3)
        assert handle.nbytes == 64 * 64 * 3 * 4
    again = stream.get("brick", loader, kind="texture")
    assert made["n"] == 1, "a resident asset must not be reloaded"
    assert stream.stats.hits >= 1
    again.release()                                  # AssetHandle.release existed only in the docs
    report = stream.report()
    assert report["budget_mb"] == pytest.approx(4.0, rel=1e-3)
    assert report["resident_mb"] <= 4.5


def test_memory_budget_error_is_actionable():
    b = MEM.Budget(ram_mb=100, vram_mb=0)
    with pytest.raises(MEM.MemoryBudgetError) as exc:
        b.reserve("scene", 5000)
    assert exc.value.detail["requested_mb"] == 5000
    assert exc.value.hint and "budget" not in exc.value.hint.lower().split()[0]


def test_stream_trims_and_reports_mips():
    stream = STR.AssetStream(budget_mb=8)
    for i in range(12):
        h = stream.get(f"tex{i}", lambda: np.full((128, 128, 4), 0.5, np.float32), kind="texture")
        h.release()
    assert stream.resident_bytes <= 8 * 1024 * 1024 * 1.25, "the cache must stay inside its budget"
    assert stream.free_bytes >= 0                              # properties, not methods
    stream.trim_to(1.0)
    assert stream.resident_bytes <= 1.25 * 1024 * 1024
    chain = stream.mip_chain("tex0", np.full((64, 64, 4), 0.5, np.float32), max_mip=4)
    levels = list(chain)
    assert len(levels) == 5, f"max_mip=4 means levels 0..4, got {len(levels)}"
    sizes = [tuple(h.data.shape) for h in levels]
    assert sizes == [(64, 64, 4), (32, 32, 4), (16, 16, 4), (8, 8, 4), (4, 4, 4)], sizes
    assert all(h.data.flags["C_CONTIGUOUS"] for h in levels), \
        "a strided mip view keeps the full-resolution base resident, defeating the chain"
    tiny = list(STR.AssetStream(budget_mb=8).mip_chain("t2", np.zeros((2, 2, 4), np.float32), max_mip=6))
    assert len(tiny) == 2, f"a 2x2 texture can only halve once, got {len(tiny)}"


def test_required_mip_shrinks_as_the_target_gets_smaller():
    assert STR.AssetStream.required_mip(2048, 2048, 2048 * 2048) == 0
    assert STR.AssetStream.required_mip(2048, 2048, 256) >= 3
    assert STR.AssetStream.required_mip(2048, 2048, 16) > STR.AssetStream.required_mip(2048, 2048, 1024)


# -- post stages ------------------------------------------------------------

def test_every_advertised_stage_exists():
    from kartik.ai.schema import CATALOG

    for stage in CATALOG()["post_stages"]:
        assert stage in post.STAGES or callable(getattr(post, stage, None)), stage


def test_tonemap_and_colour_stages_keep_images_in_range():
    img = np.random.default_rng(4).uniform(0, 4, (24, 32, 3)).astype(np.float32)
    for mode in post.TONEMAP_MODES:
        out = np.asarray(post.tonemap(img, mode=mode), np.float64)
        assert out.shape == img.shape
        assert out.min() >= -0.01 and out.max() <= 1.01, f"{mode} left [0,1]"
    with pytest.raises(ValidationError) as exc:
        post.tonemap(img, mode="wat")
    assert "aces" in str(exc.value.detail), "an unknown mode must list the legal ones"
    disp = np.asarray(post.linear_to_display(img, view="AgX"), np.float64)
    assert disp.shape == img.shape and np.isfinite(disp).all()
    assert disp.mean() > 0, "an AgX pass on a lit image must not be black"


def test_filmic_is_not_just_reinhard_in_disguise():
    """``filmic`` used to be bit-identical to ``reinhard`` -- the shoulder, which is the entire reason
    to pick Filmic, was missing. Highlights must stay separated as the value climbs."""
    lin = np.array([0.0, 0.18, 0.5, 1.0, 2.0, 4.0, 8.0], np.float32)[:, None, None].repeat(3, 2)
    f = np.asarray(post.tonemap(lin, "filmic"), np.float64)[:, 0, 0]
    r = np.asarray(post.tonemap(lin, "reinhard"), np.float64)[:, 0, 0]
    assert not np.allclose(f, r, atol=1e-3), "filmic and reinhard must be different curves"
    assert np.all(np.diff(f) >= -1e-6), "filmic must be monotonic"
    assert f[0] == pytest.approx(0.0, abs=1e-6) and f[-1] <= 1.0 + 1e-6
    gaps_f = np.diff(f[3:7])
    assert (gaps_f > 0.01).all(), f"filmic collapsed its highlights: {np.round(f, 4)}"
    assert f[2] < 0.8, "mid grey must not be blown out"


def test_process_pipeline_applies_stages_in_order(tmp_path):
    img = np.random.default_rng(9).uniform(0, 1, (32, 40, 3)).astype(np.float32)
    out = post.process(img, {"stages": ["denoise", "bloom", "grade", "sharpen", "vignette",
                                        "grain"],
                             "bloom": {"threshold": 0.4, "intensity": 0.5},
                             "grade": {"saturation": 1.3}})
    result = out[0] if isinstance(out, tuple) else out
    arr = np.asarray(result, np.float64)
    assert arr.shape[:2] == (32, 40)
    assert np.isfinite(arr).all() and 0.0 <= arr.min() and arr.max() <= 1.0 + 1e-3
    assert not np.allclose(arr, img), "the graded chain must actually change pixels"


def test_upscale_and_aberration_are_shape_correct():
    img = np.random.default_rng(2).uniform(0, 1, (16, 16, 3)).astype(np.float32)
    up = np.asarray(post.upscale(img, factor=2.0), np.float64)
    assert up.shape[0] >= 32 and up.shape[1] >= 32
    ab = np.asarray(post.chromatic_aberration(img, amount=0.01), np.float64)
    assert ab.shape == img.shape and np.isfinite(ab).all()
    vig = np.asarray(post.vignette(np.ones((16, 16, 3), np.float32), strength=0.6), np.float64)
    centre = vig[8, 8].mean()
    corner = vig[0, 0].mean()
    assert centre > corner, "a vignette must darken the corners, not the middle"


def test_composite_passes_reads_aov_sets():
    passes = {"combined": np.ones((8, 8, 3), np.float32) * 0.5,
              "depth": np.full((8, 8, 1), 3.0, np.float32),
              "normal": np.tile(np.array([0, 0, 1], np.float32), (8, 8, 1)),
              "alpha": np.ones((8, 8, 1), np.float32)}
    out = np.asarray(post.composite_passes(passes, mode="combined"), np.float64)
    assert out.shape[:2] == (8, 8) and np.isfinite(out).all()


# -- video metadata ---------------------------------------------------------

def test_probe_describes_the_encoder_situation(tmp_path):
    info = VID.probe()
    assert isinstance(info, dict) and info
    text = json.dumps(info, default=str).lower()
    assert "codec" in text or "encoder" in text or "h264" in text


def test_collect_frames_orders_and_filters(tmp_path):
    from pathlib import Path

    for i in (1, 2, 10, 3):
        (tmp_path / f"frame_{i:04d}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "notes.txt").write_text("ignore me")
    frames = VID.collect_frames(tmp_path)
    assert len(frames) == 4, frames
    nums = [Path(f).stem.split("_")[-1] for f in frames]
    assert nums == ["0001", "0002", "0003", "0010"], "frames must sort numerically, not lexically"


def test_video_info_is_honest_about_a_missing_file(tmp_path):
    """The path check used to run *after* the loader, so a missing clip raised FileNotFoundError."""
    for name in ("nope.mp4", "nope.png"):
        with pytest.raises(ValidationError) as exc:
            VID.video_info(tmp_path / name)
        assert "no such file" in str(exc.value)
        assert exc.value.hint, "a missing-input error must say what to do next"


def test_sidecar_metadata_round_trip(tmp_path):
    """A rendered clip must describe itself without ffmpeg to read it back."""
    from pathlib import Path

    manifest = tmp_path / "clip.mp4"
    manifest.write_bytes(b"\x00\x00\x00\x20ftypisom")          # not a real clip, metadata is what matters
    sidecar = tmp_path / "clip.mp4.json"          # the writer's convention: <clip>.<ext>.json
    sidecar.write_text(json.dumps({"frames": 12, "fps": 24.0, "resolution": [64, 36],
                                   "encoder": "blender_libav"}))
    info = VID.video_info(manifest)
    assert info["frames"] == 12 and info["fps"] == pytest.approx(24.0)
    assert info["seconds"] == pytest.approx(0.5)
    assert (info["width"], info["height"]) == (64, 36)
    assert info["metadata_source"] == "manifest", info
    assert Path(info["path"]).name == "clip.mp4" if "path" in info else True

    # a sidecar written by the still-image path uses width/height instead of a resolution pair
    other = tmp_path / "alt.mp4"
    other.write_bytes(b"\x00\x00\x00\x20ftypisom")
    (tmp_path / "alt.mp4.json").write_text(json.dumps({"frames": 5, "fps": 25.0,
                                                       "width": 32, "height": 18}))
    alt = VID.video_info(other)
    assert (alt["width"], alt["height"]) == (32, 18), alt

