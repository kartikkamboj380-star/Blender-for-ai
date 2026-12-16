# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-3.0-or-later (Blender-compatible).
"""The AI control layer: schema, commands, sessions, and transports.

Nothing in here knows what a mouse is. An agent -- a language model, a script, a web service -- can
describe a scene, mutate it, animate it, simulate it, render it and encode the result, entirely through
JSON. Three entry points share one command table (:data:`kartik.ai.commands.COMMANDS`):

``commands.execute(session, request)``
    in-process dispatch (used by :class:`kartik.studio.Studio` and the ``kas`` CLI)
``server.StdioServer``
    JSON-lines over stdin/stdout -- the mode that runs *inside* Blender
``server.HttpServer``
    JSON-RPC over HTTP plus an SSE event stream and the HTML dashboard

Design rules that shaped this layer:

* **Every error is a correction.** Failures carry the legal values in ``detail``, because the cheapest
  thing an agent can do with an enum list is fix the call; the most expensive thing it can do with a
  bare "invalid input" is invent something else.
* **One request, one response, always.** A crash inside a command becomes ``{"ok": false}``, never a
  closed socket -- a silent disconnect is indistinguishable from a network fault and triggers retries
  of half-applied state.
* **Reads are cheap, writes are versioned.** Every mutation bumps ``session.revision`` and pushes an
  undo snapshot, so ``scene.get`` can be polled freely.
"""

from __future__ import annotations

from .commands import ALIASES, COMMANDS, COMMAND_HELP, canonical, capabilities, execute
from .dsl import compile_expression, eval_env, parse_script, run_script, safe_eval
from .schema import CATALOG, command_schema, scene_schema
from .session import Job, JobRegistry, Session, SessionStore

__all__ = ["COMMANDS", "COMMAND_HELP", "ALIASES", "canonical", "execute", "capabilities",
           "Session", "SessionStore", "Job", "JobRegistry", "scene_schema", "command_schema",
           "CATALOG", "run_script", "parse_script", "compile_expression", "safe_eval", "eval_env",
           "serve_stdio", "serve_http", "HttpServer", "StdioServer"]


def serve_stdio(**opts):
    """Start the stdin/stdout JSON-lines loop (blocking)."""
    from .server import StdioServer

    return StdioServer(**opts).serve_forever()


def serve_http(host: str = "0.0.0.0", port: int = 8789, **opts):
    """Start the HTTP/JSON-RPC server and return it (call ``.serve_forever()`` to block)."""
    from .server import HttpServer

    return HttpServer(host=host, port=port, **opts)
