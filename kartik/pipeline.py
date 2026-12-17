# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""End-to-end production pipeline: scene document -> budgeted frames -> graded images -> video.

This is what ``kas.render`` and ``kas.produce`` call, and the only place that knows the *order* of
operations:

    validate -> memory plan -> backend select -> build -> render (chunked) -> post -> encode -> report

Design decisions an agent depends on:

* **Degrade, never dead-end.** If the photoreal backend is missing, over budget, or fails on one
  frame, the pipeline falls back (Cycles -> EEVEE -> built-in preview) and *reports* the downgrade in
  ``result["notes"]`` instead of raising. A silent quality change would be worse than a loud one, so
  every fallback is recorded.
* **The memory plan is authoritative.** Resolution percentage, samples, tiling and chunk size all come
  from :func:`kartik.memory.plan`; the pipeline never renders at a resolution the plan rejected.
* **Frames are resumable.** ``render_animation`` skips files that already exist unless ``overwrite`` is
  set, so a killed 4K job continues where it stopped -- essential on a machine where a long job may be
  preempted.
* **Post is declarative.** Grading runs through :func:`kartik.post.process` on the linear buffer for
  the preview path, and through Blender's own view transform + compositor for Cycles, so both paths
  agree on the look without double-apply.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import video as VIDEO
from .backends.base import FrameRequest, FrameResult
from .bootstrap import blender_version, have_blender, quiet
from .errors import JobCancelledError, JobFailedError, KartikError, ValidationError
from .memory import Budget, detect_machine, plan as memory_plan
from .scene import SceneSpec

__all__ = ["Pipeline", "RenderJob", "run_job", "doctor"]

#: tried in order; the first available backend that satisfies the request wins
BACKEND_ORDER = ("blender", "preview")


@dataclass
class RenderJob:
    """One production request, normalised and ready to execute."""

    spec: SceneSpec
    mode: str = "auto"                     # auto|still|animation|thumbnail|preview|video
    frames: list[int] | None = None
    profile: str | None = None
    backend: str | None = None
    resolution: list[int] | None = None
    samples: int | None = None
    out_dir: str = "out"
    camera: str | None = None              # active camera for this job; None = the spec's own
    codec: str = "mp4"
    fps: float | None = None
    overwrite: bool = False
    encode: bool = True
    keep_image: bool = False
    budget: dict | None = None
    progress: Callable | None = None
    cancel: Any = None                     # threading.Event or callable() -> bool

    def normalise(self) -> "RenderJob":
        r = self.spec.render
        if self.mode == "auto":
            span = int(self.spec.frame_end) - int(self.spec.frame_start) + 1
            self.mode = "animation" if span > 1 else "still"
        if self.frames is None:
            self.frames = ([int(self.spec.frame_start)] if self.mode in ("still", "preview", "thumbnail")
                           else list(range(int(self.spec.frame_start), int(self.spec.frame_end) + 1)))
        self.frames = [int(f) for f in self.frames]
        if self.profile:
            from .presets import PROFILES

            if self.profile not in PROFILES:
                raise ValidationError(f"unknown profile {self.profile!r}", detail=sorted(PROFILES))
        if self.resolution is None:
            self.resolution = list(r.resolution)
        if self.samples is None:
            self.samples = int(r.preview_samples if self.mode in ("preview", "thumbnail") else r.samples)
        if self.fps is None:
            self.fps = float(self.spec.fps or r.fps)
        Path(self.out_dir).mkdir(parents=True, exist_ok=True)
        return self


@dataclass
class JobReport:
    """Machine-readable outcome; this dict is what the API returns."""

    job: dict = field(default_factory=dict)
    frames: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    plan: dict = field(default_factory=dict)
    video: dict | None = None
    still: dict | None = None

    def to_dict(self) -> dict:
        total = sum(f.get("seconds", 0.0) for f in self.frames)
        return {
            "mode": self.job.get("mode"),
            "backend": self.job.get("backend"),
            "engine": self.job.get("engine"),
            "photoreal": self.job.get("photoreal"),
            "frames": len(self.frames),
            # ``frames`` is a count (that is what agents ask for); the file list is separate so a
            # 900-frame job does not bury its answer in 900 objects. Full per-frame timing lives in
            # ``frame_detail`` and is only emitted when the caller asked for it.
            "paths": [f.get("path") for f in self.frames if f.get("path")],
            **({"frame_detail": self.frames} if self.job.get("verbose_frames") else {}),
            "resolution": self.job.get("resolution"),
            "samples": self.job.get("samples"),
            "render_seconds": round(total, 3),
            "wall_seconds": round(time.time() - self.started, 3),
            "mean_seconds_per_frame": round(total / max(1, len(self.frames)), 3),
            "peak_rss_mb": max([f.get("rss_mb", 0.0) for f in self.frames] or [0.0]),
            "still": self.still,
            "video": self.video,
            "plan": {k: self.plan.get(k) for k in
                    ("resolution_percentage", "samples", "tile", "persistent_data", "chunk_frames",
                     "estimated_peak_mb", "available_mb", "reasons") if k in self.plan},
            "notes": self.notes,
            "warnings": self.warnings,
        }



def _as_budget(value):
    """A budget may arrive as a dict (through the JSON command surface) or as a Budget.

    ``RenderJob.budget`` and the session opts both take either form; the conversion used to live
    inline in ``Pipeline.__init__``, which is why a *per-job* budget was parsed nowhere at all:
    ``run_job`` read only ``self.budget``, so ``render.still(budget={...})`` was accepted, stored on
    the job, and silently ignored -- the job then planned against the machine's whole RAM instead of
    the budget the caller named.
    """
    if value is None:
        return None
    if isinstance(value, Budget):
        return value
    if isinstance(value, dict):
        return Budget(**{k: v for k, v in value.items() if k in ("ram_mb", "vram_mb", "margin")})
    raise ValidationError(f"budget must be a dict or a Budget, got {type(value).__name__}")


class Pipeline:
    """The orchestrator. One instance per process/session; it caches its backends."""

    def __init__(self, opts: dict | None = None):
        self.opts = dict(opts or {})
        self._backends: dict[str, Any] = {}
        self.machine = detect_machine()
        self.budget = _as_budget(self.opts.get("budget"))

    # -- backend handling ----------------------------------------------------
    def backend(self, name: str, **opts):
        from .backends import get_backend

        key = name + json.dumps(opts, sort_keys=True, default=str)
        if key not in self._backends:
            self._backends[key] = get_backend(name, {"budget": self.budget, **self.opts, **opts})
        return self._backends[key]

    def select_backend(self, job: RenderJob, report: JobReport) -> tuple[Any, str]:
        """Pick the best backend that can actually run here, recording any downgrade."""
        wanted = job.backend
        order = [wanted] if wanted else list(BACKEND_ORDER)
        for name in order:
            try:
                be = self.backend(name)
            except KartikError as exc:
                report.notes.append(f"backend {name!r} unavailable: {exc}")
                continue
            ok, why = be.available()
            if not ok:
                report.notes.append(f"backend {name!r} not usable: {why}")
                continue
            if job.mode in ("preview", "thumbnail") and name == "blender" and not self.opts.get("prefer_photoreal"):
                # previews exist to be instant; Cycles boot + sample cost defeats that purpose
                report.notes.append("preview mode uses the built-in rasteriser for latency")
                continue
            return be, name
        raise JobFailedError("no usable render backend", detail=report.notes)

    # -- main entry points ---------------------------------------------------
    def run(self, job: RenderJob) -> JobReport:
        # an explicit resolution in the request outranks the mode's convenience cap -- an agent that
        # asked for 800x450 wants 800x450, not a silent 320x180.
        explicit_res = job.resolution is not None
        job.normalise()
        report = JobReport(job={"mode": job.mode, "out_dir": job.out_dir,
                                "frames": len(job.frames or []), "codec": job.codec})
        problems = job.spec.validate(strict=False)
        if problems:
            report.warnings.extend(problems[:12])
            if len(problems) > 12:
                report.warnings.append(f"(+{len(problems) - 12} more validation issues)")

        # 1) quality profile (may rewrite the spec's render block)
        if job.profile:
            from .presets import apply_profile

            apply_profile(job.spec, job.profile)
            # A profile *is* the resolution request, so it must overwrite job.resolution (which
            # normalise() already filled from the pre-profile scene). Keeping the old value made the
            # plan's pixel budget look like a cap on it: profile=preview on a 1920x1080 document gave
            # round(1920*sqrt(230400/2073600)) = 634x356 instead of exactly 640x360.
            if not explicit_res:
                job.resolution = list(job.spec.render.resolution)
            else:
                job.resolution = job.resolution or list(job.spec.render.resolution)
            job.samples = job.samples or int(job.spec.render.samples)

        # 2) memory plan
        budget = _as_budget(getattr(job, "budget", None)) or self.budget or Budget()
        # The plan must price the frame we are actually going to write. Passing no override made it
        # read the *document's* resolution, which after apply_profile() can differ from the job's
        # request (or from an explicit width/height), and the pipeline then interpreted that mismatch
        # as a memory cap -- 800x450 came out as 640x360.
        want_px = max(1, int(job.resolution[0]) * int(job.resolution[1]))
        try:
            pl = memory_plan(job.spec, budget, pixels_override=want_px)
        except KartikError as exc:
            pl = {"resolution_percentage": 100, "samples": job.samples, "reasons": [f"plan skipped: {exc}"]}
        report.plan = pl
        # The plan caps total pixels, not a percentage, so convert here: keeping the aspect ratio
        # matters more than honouring an exact percentage number.
        want_px = max(1, int(job.resolution[0]) * int(job.resolution[1]))
        planned_px = int(pl.get("pixels", want_px) or want_px)
        # *Whether* the plan may move the geometry is the caller's decision, not the plan's. Scaling
        # pixels to fit RAM is right for a single preview and wrong for a sequence: frames that change
        # size cannot be encoded at all, and pixel-denominated post (bloom radius, grain size) reads
        # them as different pictures. Small-purpose jobs still cap themselves below; samples always
        # yield, because that is the lever that costs time rather than geometry.
        allow_scale = bool(getattr(job.spec.render, "auto_resolution", False))
        pct = 100 if (planned_px >= want_px or not allow_scale) else \
            max(10, int(round(100.0 * math.sqrt(planned_px / want_px))))
        width = max(16, int(round(job.resolution[0] * pct / 100)))
        height = max(16, int(round(job.resolution[1] * pct / 100)))
        samples = int(pl.get("samples", job.samples) or job.samples)
        if not allow_scale and planned_px < want_px:
            report.warnings.append(
                f"memory plan priced {planned_px:,} px for a {want_px:,} px frame; geometry pinned "
                f"(spec.render.auto_resolution=False), samples reduced to {samples} -- budget "
                f"{budget.ram_mb:.0f} MB")
        if job.mode == "thumbnail":
            cap = (1280, 720) if explicit_res else (320, 180)
            width, height = min(width, cap[0]), min(height, cap[1])
            samples = samples if explicit_res else min(samples, 8)
        elif job.mode == "preview":
            cap = (1920, 1080) if explicit_res else (640, 360)
            width, height = min(width, cap[0]), min(height, cap[1])
            samples = min(samples, int(job.spec.render.preview_samples))
        report.job.update({"resolution": [width, height], "samples": samples,
                           "resolution_percentage": pct, "budget_mb": budget.ram_mb})

        # 3) backend
        backend, name = self.select_backend(job, report)
        report.job["backend"] = name
        report.job["photoreal"] = bool(getattr(backend, "photoreal", False))
        # ``engine`` in the report means the engine that will really run. A profile can name the
        # built-in rasteriser ("preview") while the blender backend renders with Cycles, and a GL
        # engine can be substituted for CYCLES when no GL context exists -- both used to be invisible.
        report.job["engine"] = job.spec.render.engine
        report.job["engine_requested"] = job.spec.render.engine

        built = backend.build(job.spec)
        if isinstance(built, dict) and built.get("skipped"):
            report.warnings.extend(f"compile: {s}" for s in built["skipped"][:8])
        note = getattr(backend, "engine_note", "")
        if note:
            report.warnings.append(f"engine: {note}")

        # 4) frames
        frames = list(job.frames or [])
        if job.mode in ("still", "preview", "thumbnail"):
            res = self._render_one(backend, job, frames[0] if frames else 1, width, height, samples, report)
            report.still = self._frame_report(job, res)
            report.frames.append(_frame_dict(res))
            if res.engine:
                report.job["engine"] = res.engine
        else:
            report.frames = self._render_range(backend, job, frames, width, height, samples, report)
            paths = [f["path"] for f in report.frames if f.get("path")]
            if job.encode and paths:
                report.video = self._encode(job, paths, report)
        if job.progress:
            job.progress({"type": "done", "mode": job.mode, "frames": len(report.frames)})
        return report

    def _render_one(self, backend, job: RenderJob, frame: int, w: int, h: int, samples: int,
                    report: JobReport) -> FrameResult:
        out = Path(job.out_dir) / f"frame_{frame:04d}.png"
        if out.exists() and not job.overwrite and job.mode == "animation":
            return FrameResult(frame=frame, path=str(out), width=w, height=h, seconds=0.0,
                               backend=backend.name, samples=samples)
        req = FrameRequest(scene=job.spec, frame=frame, width=w, height=h, samples=samples,
                           out_path=str(out), camera=job.camera or job.spec.camera,
                           passes=tuple(self.opts.get("passes", ())),
                           keep_image=job.keep_image, denoise=bool(job.spec.render.denoise),
                           seed=int(self.opts.get("seed", 0)), progress=job.progress)
        try:
            with quiet(self.opts.get("quiet", True)):
                res = backend.render_still(req)
        except KartikError:
            raise
        except Exception as exc:  # noqa: BLE001 - engine failure must degrade, not abort the job
            if not backend.photoreal or getattr(job, "strict", False):
                raise JobFailedError(f"render failed at frame {frame}: {exc}") from exc
            # The guard used to be ``job.backend != "blender"``, so asking for Cycles by name was the
            # one way to guarantee a hard abort: the backend that failed was excluded from its own
            # fallback. Degrading is still the right call for an agent -- it gets pixels plus a loud
            # warning saying they are not photoreal -- and ``strict: true`` restores the abort.
            from .backends.preview import PreviewBackend

            report.warnings.append(
                f"{backend.name} failed at frame {frame} ({type(exc).__name__}: {exc}); rendered with "
                f"the built-in preview renderer instead -- these frames are NOT photoreal"
                + (" (you asked for this backend explicitly)" if job.backend else ""))
            backend = fallback = PreviewBackend(self.opts)
            res = fallback.render_still(req)
            if res.engine not in ("", "preview"):
                res.engine = "preview"
        return res

    def _render_range(self, backend, job: RenderJob, frames: list[int], w: int, h: int,
                      samples: int, report: JobReport) -> list[dict]:
        out = []
        chunk = int(report.plan.get("chunk_frames", 16) or 16)
        for index, frame in enumerate(frames):
            if _cancelled(job):
                raise JobCancelledError(f"cancelled at frame {frame}")
            res = self._render_one(backend, job, frame, w, h, samples, report)
            entry = _frame_dict(res)
            out.append(entry)
            if job.progress:
                job.progress({"type": "frame", "frame": frame, "index": index, "total": len(frames),
                              "seconds": entry["seconds"], "path": entry["path"]})
            if index and index % chunk == 0:
                self._recycle(backend, report)
        return out

    def _recycle(self, backend, report: JobReport) -> None:
        try:
            cleanup = getattr(backend, "cleanup", None)
            if cleanup:
                cleanup()
        except Exception as exc:  # noqa: BLE001
            report.warnings.append(f"cleanup: {exc}")

    def _encode(self, job: RenderJob, paths: list[str], report: JobReport) -> dict:
        target = Path(job.out_dir) / f"{job.spec.pipeline.prefix or job.spec.name}.{job.codec}"
        try:
            with quiet(self.opts.get("quiet", True)):
                result = VIDEO.encode_sequence(paths, target, fps=job.fps, codec=job.codec,
                                               audio=job.spec.pipeline.audio,
                                               resolution=list(report.job.get("resolution") or []),
                                               on_progress=job.progress)
            report.notes.append(f"encoded via {result.encoder}")
            return result.to_dict()
        except (KartikError, OSError) as exc:
            report.warnings.append(f"encode fell back to an image sequence: {exc}")
            fallback = VIDEO._package_sequence(paths, target, fps=job.fps or 24.0,
                                               warnings=[f"encoder error: {exc}"])
            return fallback.to_dict()

    # -- convenience wrappers used by the agent API --------------------------
    def still(self, spec: SceneSpec, *, frame: int | None = None, **kwargs) -> dict:
        job = RenderJob(spec=spec, mode="still", frames=[int(frame if frame is not None
                                                             else spec.frame_start)], **kwargs)
        return self.run(job).to_dict()

    def animation(self, spec: SceneSpec, *, frames=None, **kwargs) -> dict:
        job = RenderJob(spec=spec, mode="animation", frames=frames, **kwargs)
        return self.run(job).to_dict()

    def thumbnail(self, spec: SceneSpec, *, frame: int | None = None, **kwargs) -> dict:
        job = RenderJob(spec=spec, mode="thumbnail", out_dir=kwargs.pop("out_dir", "out/thumbs"),
                        frames=[int(frame if frame is not None else spec.frame_start)], **kwargs)
        return self.run(job).to_dict()


    def _frame_report(self, job: RenderJob, res) -> dict:
        """The single-frame answer: path + geometry + timing + a URL the browser UI can load.

        Shape is deliberately identical to ``video`` (a dict, never a bare string) so clients can
        parse one report format for every mode.
        """
        out = {"path": res.path, "width": res.width, "height": res.height,
               "seconds": round(res.seconds, 3), "frame": res.frame,
               "backend": res.backend, "engine": res.engine or job.spec.render.engine,
               "samples": res.samples,
               "rss_mb": res.peak_rss_mb, "bytes": _size_of(res.path),
               "url": _web_url(res.path, self.opts.get("web_root"))}
        if getattr(res, "passes", None):
            out["passes"] = {k: str(v) for k, v in res.passes.items()}
        if getattr(res, "image", None) is not None:
            try:
                out["mean"] = round(float(res.image.mean()), 5)
            except Exception:  # noqa: BLE001
                pass
        return out


_CALIB: dict | None = None
CALIB_PATH = Path("out/kas_calibration.json")


def calibration(refresh: bool = False) -> dict:
    """Last measured machine throughput, persisted by :func:`doctor`.

    Render-time estimates (the dashboard's progress bar, ``JobReport`` ETAs) need a number to divide
    by; measuring it once and caching it keeps every later request free of a benchmark stall. An
    empty dict means "never calibrated" and callers must degrade to no-ETA rather than invent one.
    """
    global _CALIB
    if _CALIB is not None and not refresh:
        return _CALIB
    try:
        _CALIB = json.loads(CALIB_PATH.read_text()) if CALIB_PATH.exists() else {}
    except (OSError, ValueError):
        _CALIB = {}
    return _CALIB


def save_calibration(data: dict) -> dict:
    """Merge and persist calibration measurements (best effort; never fatal)."""
    global _CALIB
    merged = {**calibration(refresh=True), **data, "at": round(time.time(), 1)}
    try:
        CALIB_PATH.parent.mkdir(parents=True, exist_ok=True)
        CALIB_PATH.write_text(json.dumps(merged, indent=1))
    except OSError:
        pass
    _CALIB = merged
    return merged


def _size_of(path) -> int:
    try:
        return int(os.path.getsize(path))
    except (OSError, TypeError):
        return 0


def _web_url(path, web_root=None) -> str | None:
    """Rewrite a filesystem path into the ``/file?path=`` URL the dashboard serves."""
    try:
        abs_path = Path(path).resolve()
    except OSError:
        return None
    root = Path(web_root).resolve() if web_root else abs_path.parent.parent
    try:
        rel = abs_path.relative_to(root)
    except ValueError:
        return f"/file?path={abs_path}"
    return f"/file?path={rel.as_posix()}"


def _frame_dict(res: FrameResult) -> dict:
    return {"frame": res.frame, "path": res.path, "seconds": round(res.seconds, 3),
            "width": res.width, "height": res.height, "rss_mb": res.peak_rss_mb,
            "backend": res.backend, "samples": res.samples, "warnings": list(res.warnings)[:4]}


def _cancelled(job: RenderJob) -> bool:
    c = job.cancel
    if c is None:
        return False
    if callable(c):
        return bool(c())
    return bool(getattr(c, "is_set", lambda: False)())


def run_job(spec: SceneSpec, **kwargs) -> dict:
    """One-shot functional entry: ``run_job(spec, mode='animation', profile='balanced')``."""
    frames = kwargs.pop("frames", None)
    opts = kwargs.pop("opts", None) or {}
    job = RenderJob(spec=spec, **kwargs)
    if frames is not None:
        job.frames = list(frames)
    return Pipeline(opts).run(job).to_dict()


# --------------------------------------------------------------------------- health check


def doctor(opts: dict | None = None) -> dict:
    """Self-check everything KAS needs, with measured (not introspected) render capability.

    ``bl_rna`` enums lie about engines on some builds, so the only trustworthy test of "can this
    machine render?" is rendering one tiny frame. That is what this does, and it also reports the
    measured cost so the pipeline can extrapolate a 4K job before starting it.
    """
    from .native_bridge import info as native_info

    out: dict[str, Any] = {"python": sys.version.split()[0], "checks": []}
    machine = detect_machine()
    out["machine"] = {"cores": machine.cores, "ram_mb": machine.ram_total_mb,
                      "available_mb": machine.ram_available_mb, "gpu_mb": machine.gpu_memory_total_mb,
                      "cpu_flags": sorted(machine.cpu_flags)[:8], "native": machine.native}
    out["native"] = native_info()

    # 1) the built-in rasteriser always works
    try:
        from .backends.preview import PreviewBackend

        t = time.time()
        spec = _doctor_scene()
        with quiet(True):      # Blender writes "Fra:1 Mem:..." straight to fd 1, not through logging
            res = PreviewBackend({}).render_still(FrameRequest(scene=spec, frame=1, width=160, height=90,
                                                             samples=4, out_path="out/doctor_preview.png"))
        out["checks"].append({"name": "preview_backend", "ok": True,
                              "seconds": round(time.time() - t, 3), "path": res.path})
        out["preview"] = {"available": True, "ms_per_160x90_frame": round(res.seconds * 1000, 1)}
    except Exception as exc:  # noqa: BLE001
        out["checks"].append({"name": "preview_backend", "ok": False, "error": f"{type(exc).__name__}: {exc}"})

    # 2) Blender / Cycles
    if have_blender():
        out["blender"] = {"version": blender_version()}
        try:
            from .backends.blender import BlenderBackend

            be = BlenderBackend({"device": "cpu"})
            caps = be.capabilities()
            out["blender"].update({"engines": caps.get("engines"), "devices": caps.get("devices"),
                                   "view_transforms": caps.get("view_transforms"),
                                   "gpu": caps.get("gpu")})
            t = time.time()
            spec = _doctor_scene()
            spec.render.resolution = [160, 90]
            with quiet(True):
                res = be.render_still(FrameRequest(scene=spec, frame=1, width=160, height=90, samples=8,
                                                  out_path="out/doctor_cycles.png"))
            px_per_s = (160 * 90) / max(1e-6, time.time() - t)
            out["checks"].append({"name": "cycles_cpu", "ok": True, "seconds": round(time.time() - t, 3),
                                  "path": res.path})
            out["cycles"] = {"available": True, "mpix_per_min": round(px_per_s * 60 / 1e6, 4),
                             "estimate_4k_96spp_min": round(3840 * 2160 / max(px_per_s, 1e-6) / 60 * 3, 1)}
            save_calibration({"cycles_mpix_per_min": round(px_per_s * 60 / 1e6, 4),
                              "cycles_samples": 8,
                              "preview_ms_per_160x90_frame": out.get("preview", {}).get("ms_per_160x90_frame")})
        except Exception as exc:  # noqa: BLE001
            out["checks"].append({"name": "cycles_cpu", "ok": False,
                                  "error": f"{type(exc).__name__}: {exc}"})
            out["cycles"] = {"available": False}
    else:
        out["blender"] = {"available": False,
                          "hint": "run ./install.sh (pip install bpy==4.2.0 inside .venv)"}

    # 3) GL-backed engines are probed in a child process, never here: without a GL context Blender
    #    calls exit() rather than raising, which would take the API session down with it.
    try:
        from .backends.blender import GL_ENGINES, _gl_context_ok

        gl = _gl_context_ok(None) if have_blender() else False
        out["gl_engines"] = {"available": gl, "engines": list(GL_ENGINES),
                             "note": "" if gl else "no GL context in this headless session; "
                                                   "requests for EEVEE/Workbench render with Cycles"}
    except Exception as exc:  # noqa: BLE001
        out["gl_engines"] = {"available": False, "error": str(exc)}

    # 4) encoders
    out["video"] = VIDEO.probe()
    # 5) disk + memory headroom
    out["disk_free_mb"] = round(os.statvfs(".").f_bavail * os.statvfs(".").f_frsize / 1048576, 1)
    out["ready"] = bool(any(c["ok"] for c in out["checks"]))
    return out


def _doctor_scene() -> SceneSpec:
    from . import presets

    spec = presets.scene_recipe("product_turntable", subject="ico_sphere", material="gold",
                               lights="studio", seconds=1.0, profile="preview")
    spec.render.resolution = [160, 90]
    spec.frame_end = 1
    return spec
