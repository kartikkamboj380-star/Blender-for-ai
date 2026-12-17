# SPDX-License-Identifier: GPL-2.0-or-later
"""The budgeted pipeline: profile resolution fidelity, memory-driven ladders, chunking, outputs.

These tests exist because a plan-vs-job resolution mismatch once turned ``profile="preview"`` into a
634x356 frame -- a silently wrong output that every downstream consumer would have inherited.
"""

from __future__ import annotations

import struct

import pytest

from kartik import video as VIDEO
from kartik.errors import MemoryBudgetError
from kartik.memory import Budget, plan as memory_plan
from kartik.presets import PROFILES, scene_recipe
from kartik.scene import ObjectSpec, RenderSettings, SceneSpec


def png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG"
    return tuple(struct.unpack(">II", head[16:24]))


def render(studio, tmp_out, name, **args):
    args.setdefault("backend", "preview")
    args.setdefault("out", str(tmp_out / name))
    return studio.call("render.still", args)


# ------------------------------------------------------------------ resolution fidelity
@pytest.mark.parametrize("profile", ["preview", "draft"])
def test_profile_resolution_reaches_the_pixels(studio, tmp_out, profile):
    """The profile's resolution is a promise, not an input to a pixel-ratio calculation."""
    studio.build("product_turntable")          # document is 1920x1080; the profile must override it
    want = list(PROFILES[profile]["resolution"])
    report = render(studio, tmp_out, f"{profile}.png", profile=profile)
    assert report["resolution"] == want, report.get("warnings")
    assert png_size((report.get("paths") or [])[0]) == tuple(want)


@pytest.mark.parametrize("profile", ["balanced", "high", "cinema"])
def test_larger_profiles_select_their_resolution(studio, tmp_out, profile):
    """Same contract at 1440p/4K, asserted on the plan instead of rasterising a 4K frame."""
    studio.build("product_turntable")
    report = render(studio, tmp_out, f"{profile}.png", profile=profile, samples=1)
    assert report["resolution"] == list(PROFILES[profile]["resolution"])


def test_explicit_resolution_beats_the_profile(studio, tmp_out):
    """An agent that asked for 800x450 wants 800x450, not a silent convenience cap."""
    studio.build("product_turntable")
    report = render(studio, tmp_out, "e.png", profile="preview", resolution=[800, 450])
    assert report["resolution"] == [800, 450]
    assert png_size((report.get("paths") or [])[0]) == (800, 450)


def test_explicit_width_height_are_the_same_request(studio, tmp_out):
    studio.build("product_turntable")
    report = render(studio, tmp_out, "wh.png", profile="preview", width=720, height=405)
    assert report["resolution"] == [720, 405]


def test_thumbnail_mode_caps_when_unspecified(studio, tmp_out):
    studio.build("product_turntable")
    default = studio.call("render.thumbnail", {"out": str(tmp_out / "t.png")})
    assert default["resolution"] == [320, 180]
    asked = studio.call("render.thumbnail", {"size": [999, 562], "out": str(tmp_out / "t2.png")})
    assert asked["resolution"] == [999, 562]        # an explicit size outranks the convenience cap


# ------------------------------------------------------------------ memory ladder
def test_plan_downscales_only_when_the_frame_will_not_fit():
    sc = scene_recipe("product_turntable")
    big = 3840 * 2160
    roomy = memory_plan(sc, Budget(ram_mb=4096, vram_mb=0), pixels_override=big)
    assert roomy["pixels"] == big                            # no gratuitous shaving
    assert not any("resolution lowered" in r for r in roomy["reasons"])

    tight = memory_plan(sc, Budget(ram_mb=700, vram_mb=0), pixels_override=big)
    assert 640 * 360 <= tight["pixels"] < big
    assert any("resolution lowered to fit memory" in r for r in tight["reasons"]), tight["reasons"]


def test_plan_keeps_aspect_ratio_through_the_pipeline(studio, tmp_out):
    spec = SceneSpec(name="ladder", render=RenderSettings(resolution=[3840, 2160]))
    spec.objects.append(ObjectSpec(name="floor", kind="mesh", primitive="plane", params={"size": 10}))
    spec.objects.append(ObjectSpec(name="cam", kind="camera", location=[0, -6, 2],
                                   camera={"lens": 50.0}))
    spec.camera = "cam"
    studio.call("scene.set", {"scene": spec.to_dict()})
    report = render(studio, tmp_out, "ladder.png", profile="cinema", samples=1)
    w, h = report["resolution"]
    assert abs(w / h - 16 / 9) < 0.02, (w, h)                # aspect preserved, never anamorphic squash


def test_budget_replaces_a_tag_instead_of_accumulating():
    b = Budget(ram_mb=1024, vram_mb=0)
    b.reserve("geometry", 400)
    assert b.fits(300) and not b.fits(4000)
    with pytest.raises(MemoryBudgetError) as exc:
        b.reserve("whole_scene", 4000)
    assert "4000" in str(exc.value)
    assert exc.value.hint                                    # an agent needs the next move, not just the refusal

    b.reserve("geometry", 50)                                # re-planning the same stage
    assert b.snapshot()["ram_reserved_mb"] == 50
    b.release("geometry")
    assert b.snapshot()["ram_reserved_mb"] == 0


# ------------------------------------------------------------------ chunking + outputs
def test_animation_encodes_at_profile_resolution(studio, tmp_out):
    studio.build("product_turntable")
    doc = studio.call("scene.get", {"compact": True})
    doc["frame_end"] = 6
    studio.call("scene.set", {"scene": doc})
    report = studio.call("render.animation", {"profile": "preview", "backend": "preview",
                                             "frames": list(range(1, 7)), "encode": True,
                                             "codec": "mp4", "out_dir": str(tmp_out / "clip")})
    assert len(report["paths"]) == 6
    assert {png_size(p) for p in report["paths"]} == {(640, 360)}
    clip = report["video"]["path"]
    info = VIDEO.video_info(clip)
    assert info["frames"] == 6
    assert (info["width"], info["height"]) == (640, 360), "the sidecar must describe the real frames"
    assert "mp4" in VIDEO.probe()["codecs"]


def test_animation_reports_its_budget_decision(studio, tmp_out):
    studio.build("physics_drop")
    report = studio.call("render.animation", {"profile": "preview", "backend": "preview",
                                             "frames": list(range(1, 9)), "encode": False,
                                             "out_dir": str(tmp_out / "chunks")})
    assert report["frames"] == 8 and len(report["paths"]) == 8
    assert report["plan"]["chunk_frames"] >= 1
    assert report["peak_rss_mb"] > 0


def test_stream_plan_dry_run_reports_without_rendering(studio):
    studio.build("terrain_flyover")
    report = studio.call("stream.plan", {"budget_mb": 2048, "dry_run": True})
    assert (report.get("plan") or report).get("pixels")


def test_backend_report_is_the_backend_that_ran(studio, tmp_out):
    """Requesting the blender backend must report which backend really produced the frame."""
    studio.build("product_turntable")
    report = render(studio, tmp_out, "real.png", profile="preview", backend="blender")
    assert report["backend"] in ("blender", "preview")
    assert png_size((report.get("paths") or [report.get("path")])[0])[0] == 640
    # the reported engine is the engine that actually ran, not the profile's label
    assert report["engine"] == "cycles", report
    assert report["still"]["engine"] == "cycles"


# ------------------------------------------------------- geometry is authored, not budgeted
def _tall_scene(studio, resolution=(3840, 2160)):
    spec = SceneSpec(name="pin", render=RenderSettings(resolution=list(resolution)))
    spec.objects.append(ObjectSpec(name="floor", kind="mesh", primitive="plane", params={"size": 12}))
    spec.objects.append(ObjectSpec(name="cam", kind="camera", location=[0, -7, 2.4],
                                   camera={"lens": 50.0}))
    spec.camera = "cam"
    studio.call("scene.set", {"scene": spec.to_dict()})
    return spec


def test_memory_budget_cannot_resize_an_authored_frame(studio, tmp_out):
    """A frame's geometry is a decision; the RAM budget may not overrule it.

    A 60-second picture found 320 of its first 845 frames coming back at 640x360, 678x382,
    1152x648 -- unencodable, and graded differently frame to frame because bloom radius and
    grain size are denominated in pixels. The cause was the pipeline converting the memory
    plan's pixel cap into a resolution *of its own*, per job, with the scene size changing at
    every shot boundary as the visibility set changed.

    Asserted on the job's reported geometry rather than the written PNG: `backend="preview"`
    additionally caps pixels to stay interactive, which is a deliberate, named limit and a
    different thing from a budget quietly resizing an authored frame.
    """
    _tall_scene(studio)
    report = render(studio, tmp_out, "pinned.png", samples=1,
                    budget={"ram_mb": 700, "vram_mb": 0, "margin": 0.1})
    warn = [w for w in report.get("warnings", []) if "geometry pinned" in w]
    assert warn, report.get("warnings")
    assert report["resolution"] == [3840, 2160], (report["resolution"], warn)
    # the warning is also the proof that a *per-job* budget reached the planner: it quotes the
    # caller's 700 MB and the pixel count that budget priced, which is the second bug here
    assert "700 MB" in warn[0], warn[0]
    assert "8,294,400" in warn[0], warn[0]          # the frame that was asked for, named


def test_resolution_scaling_still_available_on_request(studio, tmp_out):
    """Opting in must still work, or this is a feature removal dressed up as a fix."""
    spec = _tall_scene(studio)
    spec.render.auto_resolution = True
    studio.call("scene.set", {"scene": spec.to_dict()})
    report = render(studio, tmp_out, "scaled.png", samples=1,
                    budget={"ram_mb": 700, "vram_mb": 0, "margin": 0.1})
    w, h = report["resolution"]
    assert (w, h) != (3840, 2160) and w < 3840, report["resolution"]
    assert abs(w / h - 16 / 9) < 0.02, (w, h)          # aspect preserved, never anamorphic squash
    assert not any("geometry pinned" in w for w in report.get("warnings", []))
