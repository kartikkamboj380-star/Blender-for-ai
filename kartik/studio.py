# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-3.0-or-later (Blender-compatible).
"""``Studio`` — the one-object Python facade over the whole product.

Everything the JSON protocol can do, you can do from Python without thinking about transport::

    from kartik import Studio

    kas = Studio()
    kas.build("product_turntable", subject="ico_sphere", material="gold")
    kas.still(profile="draft")                       # -> out/<scene>/frame_0001.png
    report = kas.animation(profile="preview", codec="mp4")

The facade owns a :class:`~kartik.ai.session.Session`, so it also carries undo history, background jobs
and telemetry. :meth:`Studio.call` is the single dispatch point — the command script interpreter
(:mod:`kartik.ai.dsl`) and :class:`~kartik.ai.server.StdioServer` both call exactly that method, which
is why a script written against the HTTP server runs unchanged in-process.

Useful extras over the raw protocol:

* attribute access to the live document (``kas.scene.objects``) without a round trip
* :meth:`Studio.render` chooses still/animation from the frame span, so you never pass a wrong mode
* context-manager support closes the server and releases Blender handles
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from .ai.commands import COMMANDS, canonical, execute
from .ai.session import Session
from .errors import KartikError, ValidationError
from .scene import SceneSpec

__all__ = ["Studio", "studio"]


class Studio:
    """Programmatic entry point: build, animate, simulate, render, encode — from one object."""

    def __init__(self, scene: SceneSpec | None = None, *, opts: dict | None = None,
                 name: str = "kartik"):
        self.session = Session(scene=scene, name=name, opts=opts or {})
        self._server = None

    # -- conveniences ---------------------------------------------------------
    @property
    def scene(self) -> SceneSpec:
        return self.session.scene

    @property
    def jobs(self):
        return self.session.jobs

    @property
    def pipeline(self):
        return self.session.pipeline

    def __repr__(self) -> str:
        st = self.session.scene.stats()
        return (f"<Studio {self.session.id} scene={self.session.scene.name!r} "
                f"objects={st.get('objects')} revision={self.session.revision}>")

    # -- core dispatch --------------------------------------------------------
    def call(self, cmd: str, args: dict | None = None, *, source: str = "python",
             raise_on_error: bool = True) -> Any:
        """Run one command and return its ``result``.

        ``raise_on_error=True`` matches Python expectations (``try/except KartikError``); the JSON
        transports set it to False and use :meth:`send` instead.
        """
        resp = self.send({**{"cmd": cmd, "args": dict(args or {})}, "source": source})
        if resp.get("ok"):
            return resp["result"]
        if raise_on_error:
            err = resp.get("error") or {}
            raise ValidationError(err.get("message", f"command {cmd!r} failed"),
                                 detail=err.get("detail"))
        return resp

    def send(self, request: dict | str | list) -> dict:
        """Dispatch a raw protocol request (dict, ``{"batch": [...]}`` or a DSL script string)."""
        return execute(self.session, request)

    def script(self, text: str, *, path: str | None = None, stop_on_error: bool = True) -> list[dict]:
        """Run a KARTIK command script (see :mod:`kartik.ai.dsl`)."""
        from .ai import dsl

        if path:
            text = Path(path).read_text()
        return dsl.run_script(text, self, stop_on_error=stop_on_error)

    # -- building -------------------------------------------------------------
    def build(self, recipe: str, *, name: str | None = None, **kwargs) -> dict:
        """Load a scene recipe (``product_turntable``, ``physics_drop``, ...) as the working scene."""
        out = self.call("scene.recipe", {"recipe": recipe, "name": name, **kwargs})
        return out

    def new(self, name: str = "kartik", **kwargs) -> dict:
        return self.call("scene.new", {"name": name, **kwargs})

    def load(self, path: str | Path) -> dict:
        return self.call("scene.load", {"path": str(path)})

    def save(self, path: str | Path | None = None, *, fmt: str = "auto") -> str:
        return str(self.call("scene.save", {"path": str(path or f"out/{self.scene.name}"),
                                           "format": fmt})["path"])

    def add(self, *ops: dict) -> list:
        """Apply one or more scene operations (the same op dicts the document format uses)."""
        return self.call("scene.apply", {"ops": list(ops)})["results"]

    def undo(self) -> dict:
        return self.call("session.undo")

    def redo(self) -> dict:
        return self.call("session.redo")

    # -- inspection -----------------------------------------------------------
    def objects(self, kind: str | None = None) -> list[dict]:
        return self.call("object.list", {"kind": kind} if kind else {})["objects"]

    def materials(self, detail: bool = False) -> dict:
        return self.call("material.list", {"detail": detail})

    def stats(self) -> dict:
        return self.call("scene.stats")

    def capabilities(self, **kwargs) -> dict:
        from .ai.schema import capabilities

        return capabilities(**kwargs)

    def doctor(self) -> dict:
        from .pipeline import doctor

        return doctor(self.session.opts.get("pipeline", {}))

    def info(self) -> dict:
        return self.session.stats()

    # -- rendering ------------------------------------------------------------
    def still(self, frame: int | None = None, **kwargs) -> dict:
        return self.call("render.still", {**({"frame": frame} if frame else {}), **kwargs})

    def animation(self, frames: Iterable[int] | None = None, **kwargs) -> dict:
        return self.call("render.animation", {**({"frames": list(frames)} if frames else {}), **kwargs})

    def preview(self, frame: int | None = None, **kwargs) -> dict:
        kwargs.setdefault("width", 640)
        kwargs.setdefault("height", 360)
        return self.call("render.preview", {**({"frame": frame} if frame else {}), **kwargs})

    def render(self, **kwargs) -> dict:
        """Still or animation, decided by the scene's frame span (or an explicit ``mode``)."""
        mode = kwargs.pop("mode", None)
        if mode is None:
            span = int(self.scene.frame_end) - int(self.scene.frame_start) + 1
            mode = "animation" if span > 1 or kwargs.get("frames") else "still"
        return self.call(f"render.{mode}", kwargs)

    def encode(self, frames: str | list[str], out: str | Path, **kwargs) -> dict:
        return self.call("video.encode", {"frames": frames, "out": str(out), **kwargs})

    def simulate(self, **kwargs) -> dict:
        return self.call("physics.simulate", kwargs)

    # -- serving --------------------------------------------------------------
    def serve(self, *, host: str = "127.0.0.1", port: int = 8789, background: bool = True,
              token: str | None = None):
        """Expose this studio over HTTP. Returns the server (already started if ``background``)."""
        from .ai.server import HttpServer

        store = self.session.__dict__.get("_store")
        srv = HttpServer(host=host, port=port, opts=self.session.opts, token=token)
        srv.store.sessions[self.session.id] = self.session
        srv.store.default_id = self.session.id
        self.session.hooks.append(srv.bus.publish)
        self.session._bus_attached = True
        self._server = srv
        if store is not None:
            srv.store.sessions.update(store.sessions)
        if background:
            srv.start()
            print(f"Studio serving on {srv.url}", flush=True)
            return srv
        srv.serve_forever()
        return srv

    def stdio_server(self, **kwargs) -> "Any":
        """A stdio JSON-lines server bound to this studio (what the Blender add-on pumps)."""
        from .ai.server import StdioServer

        srv = StdioServer(**kwargs)
        srv.store.sessions[self.session.id] = self.session
        srv.store.default_id = self.session.id
        srv.session = self.session
        return srv

    def close(self) -> None:
        if self._server is not None:
            self._server.stop()
            self._server = None

    def __enter__(self) -> "Studio":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


def studio(**kwargs) -> Studio:
    """Create a :class:`Studio`. Module-level so ``from kartik import studio`` reads naturally."""
    return Studio(**kwargs)
