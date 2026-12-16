# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""Stateful agent sessions: the scene document plus history, jobs and telemetry.

A session is the unit of interaction. Everything an agent can affect lives here: the current
:class:`~kartik.scene.SceneSpec`, an undo stack, background render/physics jobs it can poll or cancel,
and measured statistics about what the machine did.

Undo strategy: **snapshot, not inverse-ops.** Recording a semantic inverse for each of 31 operations
would be a large surface for subtle bugs (a ``duplicate`` inverse must know which objects were new, a
``set_material`` inverse must remember the exact previous texture dict). Instead we keep gzip-compressed
scene documents, bounded by count and total bytes. A scene document is typically 5-200 KB compressed,
so 24 revisions is a few megabytes -- cheaper than a class of bugs that would corrupt a production.
"""

from __future__ import annotations

import gzip
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .. import scene as _scene_mod
from ..errors import ValidationError
from ..scene import SceneSpec

__all__ = ["Session", "Job", "JobRegistry"]

_MAX_UNDO = 24
_MAX_UNDO_BYTES = 64 * 1024 * 1024


@dataclass
class Job:
    """A background task an agent can watch: id, state, progress, result or error."""

    id: str
    kind: str
    state: str = "queued"                       # queued|running|done|error|cancelled
    started: float = field(default_factory=time.time)
    finished: float | None = None
    progress: float = 0.0
    note: str = ""
    result: Any = None
    error: dict | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    on_progress: Callable[[dict], None] | None = None
    frames_done: int = 0
    frames_total: int = 0

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "state": self.state,
                "progress": round(self.progress, 4), "note": self.note,
                "seconds": round((self.finished or time.time()) - self.started, 3),
                "frames_done": self.frames_done, "frames_total": self.frames_total,
                "result": self.result if self.state == "done" else None,
                "error": self.error}


class JobRegistry:
    """Runs jobs on worker threads and tracks them; used by ``job.*`` commands."""

    def __init__(self, limit: int = 4):
        self.jobs: dict[str, Job] = {}
        self._threads: dict[str, threading.Thread] = {}
        self.limit = limit
        self._lock = threading.Lock()

    def start(self, kind: str, fn: Callable[[Job], Any], *, frames_total: int = 0,
              on_progress: Callable[[dict], None] | None = None) -> Job:
        with self._lock:
            live = [j for j in self.jobs.values() if j.state in ("queued", "running")]
            if len(live) >= self.limit:
                raise ValidationError(f"{len(live)} jobs already running (limit {self.limit})",
                                     detail=[j.id for j in live])
            job = Job(id=f"job-{uuid.uuid4().hex[:8]}", kind=kind, frames_total=frames_total,
                      on_progress=on_progress)
            self.jobs[job.id] = job
        t = threading.Thread(target=self._run, args=(job, fn), name=job.id, daemon=True)
        self._threads[job.id] = t
        t.start()
        return job

    def _run(self, job: Job, fn: Callable[[Job], Any]) -> None:
        job.state = "running"

        def _progress(payload: dict) -> None:
            if job.cancel.is_set():
                from ..errors import JobCancelledError

                raise JobCancelledError("cancelled by caller")
            kind = payload.get("type")
            if kind == "frame":
                job.frames_done += 1
                if job.frames_total:
                    job.progress = job.frames_done / job.frames_total
            elif "progress" in payload:
                job.progress = float(payload["progress"])
            if payload.get("path"):
                job.note = str(payload["path"])
            if self.on_progress:
                self.on_progress({**payload, "job": job.id, "progress": job.progress})

        try:
            job.result = fn(_progress)
            job.progress = 1.0
            job.state = "done"
        except BaseException as exc:  # noqa: BLE001 - a worker must always record its outcome
            from ..errors import JobCancelledError, KartikError

            if isinstance(exc, JobCancelledError) or job.cancel.is_set():
                job.state = "cancelled"
                job.error = {"code": "cancelled", "message": str(exc) or "cancelled"}
            else:
                job.state = "error"
                job.error = {"code": getattr(exc, "code", type(exc).__name__),
                             "message": str(exc)[:400]}
        finally:
            job.finished = time.time()

    def cancel(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise ValidationError(f"no such job {job_id!r}", detail=list(self.jobs))
        job.cancel.set()
        if job.state in ("queued", "running"):
            job.note = "cancellation requested"
        return job

    def wait(self, job_id: str, timeout: float = 600.0) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise ValidationError(f"no such job {job_id!r}")
        thread = self._threads.get(job_id)
        if thread:
            thread.join(timeout)
        return job

    def list(self) -> list[dict]:
        return [j.to_dict() for j in sorted(self.jobs.values(), key=lambda j: j.started, reverse=True)]


class Session:
    """One agent's working session: scene + history + jobs + measurements."""

    def __init__(self, scene: SceneSpec | None = None, *, name: str = "default",
                 opts: dict | None = None, pipeline: Any = None):
        self.id = f"ses-{uuid.uuid4().hex[:8]}"
        self.name = name
        self.opts = dict(opts or {})
        if isinstance(scene, (str, os.PathLike)):
            # Agents pass a name, a path, or the document itself as text. A bare string used to be
            # stored verbatim, so the first undo snapshot died on 'str' object has no attribute to_json.
            text = os.fspath(scene).strip()
            if text.startswith("{"):
                scene = _scene_mod.SceneSpec.from_json(text)
            elif os.path.isfile(text):
                scene = _scene_mod.load_scene(text)
            else:
                scene = _scene_mod.new_scene(name=text)
        self.scene = scene or _scene_mod.new_scene(name=f"{name}_scene")
        self.created = time.time()
        self.jobs = JobRegistry(limit=int(self.opts.get("max_jobs", 4)))
        self.revision = 0
        self.events: list[dict] = []
        self._undo: list[bytes] = []
        self._redo: list[bytes] = []
        self._undo_bytes = 0
        self._pipeline = pipeline
        self._lock = threading.RLock()
        self.telemetry = {"commands": 0, "ops": 0, "renders": 0, "frames": 0,
                         "render_seconds": 0.0, "errors": 0}
        #: live listeners (SSE clients, the Blender UI) -- see :meth:`emit`
        self.hooks: list[Callable[[dict], None]] = []
        self._push_history()

    def emit(self, payload: dict) -> None:
        """Fan a progress/event payload out to live listeners; never raises into a job."""
        self._event(payload.get("type", "event"), **{k: v for k, v in payload.items()
                                                    if k != "type"})

    # -- scene lifecycle ------------------------------------------------------
    @property
    def pipeline(self):
        if self._pipeline is None:
            from ..pipeline import Pipeline

            self._pipeline = Pipeline(self.opts.get("pipeline", {}))
        return self._pipeline

    def _push_history(self) -> None:
        blob = gzip.compress(self.scene.to_json().encode("utf-8"), 6)
        self._undo.append(blob)
        self._undo_bytes += len(blob)
        while len(self._undo) > _MAX_UNDO or self._undo_bytes > _MAX_UNDO_BYTES:
            self._undo_bytes -= len(self._undo.pop(0))
        self._redo.clear()
        self.revision += 1

    def apply(self, ops) -> list:
        """Run an op list as one transaction, snapshotting for undo first."""
        if isinstance(ops, dict):
            ops = [ops]
        with self._lock:
            before = self.scene.copy()
            results = []
            try:
                for op in ops:
                    results.append(self.scene.apply_ops([op])[0])
            except Exception:
                self.scene = before            # rollback: never leave a half-applied batch
                raise
            if results:
                self._push_history()
            self.telemetry["ops"] += len(results)
            self._event("apply", ops=len(results), revision=self.revision,
                        objects=len(self.scene.objects), names=[
                            r.get("name") for r in results if isinstance(r, dict) and r.get("name")])
            return results

    def undo(self) -> dict:
        if len(self._undo) < 2:
            raise ValidationError("nothing to undo")
        current = self._undo.pop()
        self._undo_bytes -= len(current)
        self._redo.append(current)
        self._undo_bytes += len(current)
        self.scene = SceneSpec.from_json(gzip.decompress(self._undo[-1]).decode("utf-8"))
        self.revision += 1
        self._event("undo")
        return {"revision": self.revision, "objects": len(self.scene.objects)}

    def redo(self) -> dict:
        if not self._redo:
            raise ValidationError("nothing to redo")
        blob = self._redo.pop()
        self._undo_bytes -= len(blob)
        self._undo.append(blob)
        self.scene = SceneSpec.from_json(gzip.decompress(blob).decode("utf-8"))
        self.revision += 1
        self._event("redo")
        return {"revision": self.revision, "objects": len(self.scene.objects)}

    def set_scene(self, scene: SceneSpec, *, tag: str = "load") -> dict:
        with self._lock:
            self.scene = scene
            self._push_history()
            self._event(tag)
            return {"revision": self.revision, "name": scene.name, "objects": len(scene.objects)}

    # -- persistence ----------------------------------------------------------
    def save(self, path: str | Path, *, fmt: str = "auto") -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        suffix = p.suffix.lower()
        if fmt == "auto":
            fmt = {".json": "json", ".ksn1": "ksn1", ".blend": "blend", ".zip": "ksn1"}.get(suffix, "json")
        if fmt == "blend":
            from ..backends.blender import write_blend

            return write_blend(self.scene, p)
        blob = self.scene.to_bytes() if fmt == "ksn1" else self.scene.to_json(indent=2).encode("utf-8")
        p.write_bytes(blob)
        return p

    def load(self, path: str | Path) -> dict:
        p = Path(path)
        raw = p.read_bytes()
        spec = SceneSpec.from_bytes(raw) if p.suffix.lower() in (".ksn1", ".zip") else \
            SceneSpec.from_json(raw.decode("utf-8"))
        return self.set_scene(spec, tag=f"load:{p.name}")

    # -- jobs -----------------------------------------------------------------
    def start_job(self, kind: str, fn: Callable, *, frames_total: int = 0) -> dict:
        job = self.jobs.start(kind, fn, frames_total=frames_total, on_progress=self.emit)
        self._event("job.start", kind=kind, job=job.id)
        return job.to_dict()

    # -- reporting ------------------------------------------------------------
    def stats(self) -> dict:
        st = self.scene.stats()
        return {"session": self.id, "name": self.name, "revision": self.revision,
               "age_seconds": round(time.time() - self.created, 1),
               "undo_depth": len(self._undo) - 1, "redo_depth": len(self._redo),
               "undo_bytes": self._undo_bytes, "jobs": len(self.jobs.jobs),
               "telemetry": self.telemetry, "scene": st}

    def history(self, limit: int = 40) -> list[dict]:
        return self.events[-limit:]

    def _event(self, kind: str, **data) -> None:
        """Record an event and fan it out to live listeners.

        This used to be record-only, so scene edits never reached ``GET /events``: a dashboard or an
        agent watching the stream saw render progress but nothing about the document changing, which
        is the one thing a second client needs to know.
        """
        self.events.append({"t": round(time.time() - self.created, 3), "kind": kind, **data})
        if len(self.events) > 500:
            del self.events[:200]
        payload = {"type": kind, **data}
        for hook in list(self.hooks):
            try:
                hook(payload)
            except Exception:  # noqa: BLE001 - a dead subscriber must not break a command
                pass

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "revision": self.revision,
               "scene": self.scene.name, "stats": self.stats()}


class SessionStore:
    """Small in-memory session manager for the server (one session per connection/id)."""

    def __init__(self, opts: dict | None = None):
        self.opts = opts or {}
        self.sessions: dict[str, Session] = {}
        self.default_id: str | None = None
        self._lock = threading.Lock()

    def get(self, session_id: str | None = None, *, create: bool = True) -> Session:
        """Look a session up. ``None`` means *the default session* -- it must be sticky.

        A stateless default would silently discard every mutation an HTTP client makes, since most
        clients never send a session id; that is the single easiest way to build an API where
        "add a cube" appears to succeed and the next request shows an empty scene.
        """
        with self._lock:
            if session_id is None:
                if self.default_id in self.sessions:
                    return self.sessions[self.default_id]
                ses = self._new()
                self.default_id = ses.id
                return ses
            if session_id in self.sessions:
                return self.sessions[session_id]
            if session_id == "default":
                return self.get(None)
            if not create:
                raise ValidationError(f"unknown session {session_id!r}", detail=list(self.sessions))
            return self._new(session_id)

    def _new(self, session_id: str | None = None) -> Session:
        ses = Session(opts=self.opts)
        if session_id:
            ses.id = session_id
        self.sessions[ses.id] = ses
        return ses

    def drop(self, session_id: str) -> bool:
        with self._lock:
            return self.sessions.pop(session_id, None) is not None

    def list(self) -> list[dict]:
        with self._lock:
            return [s.to_dict() for s in self.sessions.values()]
