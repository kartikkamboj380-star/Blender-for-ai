# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-3.0-or-later (Blender-compatible).
"""Transports for the command protocol: stdio (in-Blender) and HTTP/SSE (outside it).

Two servers, one dispatch table. Nothing here parses scene semantics -- it only moves JSON.

``StdioServer``
    Reads one JSON object per line from stdin, writes one per line to stdout. This is the transport
    used *inside* Blender, where an HTTP port is awkward and a pipe is natural: the add-on pumps the
    queue from a ``bpy.app.timers`` callback so blocking IO never happens on the main thread.

``HttpServer``
    ``POST /rpc`` for commands, ``GET /events`` for a server-sent-event progress stream, plus a
    dashboard at ``/`` and read-only ``/file`` for showing renders. stdlib only -- no FastAPI, no
    Flask, because this has to run inside Blender's Python where you cannot pip install anything.

Both emit the exact same response objects as :func:`kartik.ai.commands.execute`, so an agent can swap
transports without changing a line of its own code.

Security posture: bind to loopback by default. The server can write files and run shell-adjacent work
(video encode), so it is **not** internet-facing by design; ``token`` adds a shared secret for LAN use.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

from .commands import execute
from .session import SessionStore

__all__ = ["StdioServer", "HttpServer", "serve_stdio", "serve_http", "EventBus"]

_ROOT = Path(__file__).resolve().parents[2]
_UI_DIR = _ROOT / "ui"


class EventBus:
    """Fan-out of job/render progress to ``GET /events`` subscribers (bounded, lossy, non-blocking)."""

    def __init__(self, history: int = 256):
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()
        self.recent: list[dict] = []
        self.history = history
        self.count = 0

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def publish(self, payload: dict) -> None:
        self.count += 1
        row = {"t": round(time.time(), 3), **payload}
        self.recent.append(row)
        if len(self.recent) > self.history:
            del self.recent[: self.history // 2]
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(row)
            except Exception:  # noqa: BLE001 - a slow client is dropped, never a blocker
                pass


def _sweep_string(value: str, seconds: float) -> str:
    """Return ``value`` if it is safe to print, with a hard cap -- logs must never flood a terminal."""
    if len(value) <= 4096:
        return value
    return value[:2048] + f"\n... [{len(value) - 4096} chars suppressed] ...\n" + value[-2048:]


class StdioServer:
    """Line-delimited JSON-RPC over stdin/stdout, safe to embed in Blender's main thread."""

    def __init__(self, store: SessionStore | None = None, *, opts: dict | None = None,
                 stdin=None, stdout=None, echo_ids: bool = True):
        self.store = store or SessionStore(opts or {})
        self.opts = opts or {}
        self.stdin = stdin or sys.stdin
        self.stdout = stdout or sys.stdout
        self.echo_ids = echo_ids
        self.bus = EventBus()
        self.session = self.store.get(self.opts.get("session"))
        self.session.hooks.append(self.bus.publish)
        self.stats = {"lines": 0, "errors": 0, "started": time.time()}
        self._stop = threading.Event()

    # -- core loop ------------------------------------------------------------
    def handle_line(self, line: str) -> str | None:
        """Parse, dispatch and serialise one line. Returns the response text (or None to skip)."""
        line = line.strip()
        if not line or line.startswith("#"):
            return None
        if line in ("quit", "exit", ":q"):
            self._stop.set()
            return json.dumps({"ok": True, "result": {"bye": True}})
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            self.stats["errors"] += 1
            return json.dumps({"ok": False, "error": {"code": "bad_json", "message": str(exc),
                                                     "hint": "one JSON object per line"}})
        self.stats["lines"] += 1
        response = self.dispatch(request)
        return json.dumps(response, separators=(",", ":"), default=str)

    def dispatch(self, request) -> dict:
        if isinstance(request, dict) and "session" in request:
            self.session = self.store.get(request["session"])
        return execute(self.session, request)

    def serve_forever(self) -> dict:
        """Blocking read loop. Returns final stats (useful when driven from a test or CLI)."""
        out = self.stdout
        for line in self.stdin:
            text = self.handle_line(line)
            if text is not None:
                out.write(text + "\n")
                out.flush()
            if self._stop.is_set():
                break
        return self.stats

    # -- non-blocking pump (Blender timers) -----------------------------------
    def pump(self, max_lines: int = 8) -> int:
        """Process up to ``max_lines`` already-buffered requests without blocking. Returns count."""
        did = 0
        while did < max_lines:
            try:
                line = self.stdin.readline()
            except (ValueError, OSError):        # non-blocking pipe not ready
                break
            if not line:
                break
            did += 1
            text = self.handle_line(line)
            if text is not None:
                self.stdout.write(text + "\n")
                self.stdout.flush()
        return did


class HttpServer:
    """HTTP+JSON-RPC front end with an SSE progress stream and the browser dashboard."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8789, *,
                 store: SessionStore | None = None, opts: dict | None = None,
                 token: str | None = None, ui_dir: str | Path | None = None):
        self.host = host
        self.port = int(port)
        self.opts = opts or {}
        self.store = store or SessionStore(self.opts)
        self.token = token if token is not None else os.environ.get("KAS_TOKEN")
        self.ui_dir = Path(ui_dir) if ui_dir else _UI_DIR
        self.bus = EventBus()
        for ses in self.store.sessions.values():
            ses.hooks.append(self.bus.publish)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self.started = time.time()
        self.stats = {"requests": 0, "commands": 0, "errors": 0, "bytes_out": 0}

    # -- lifecycle ------------------------------------------------------------
    @property
    def url(self) -> str:
        host = self.host if self.host not in ("0.0.0.0", "") else "127.0.0.1"
        actual = self.port
        if self._httpd is not None:
            actual = self._httpd.server_address[1]
        return f"http://{host}:{actual}"

    def start(self) -> "HttpServer":
        """Bind and serve on a background thread (returns immediately)."""
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._handler_class())
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                       name="kas-http", daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Bind and block (Ctrl-C to stop)."""
        self.start()
        print(f"KARTIK AI STUDIO  ->  {self.url}   (token: {'set' if self.token else 'none'})",
              file=sys.stderr, flush=True)
        try:
            while self._thread and self._thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self, join_timeout: float = 5.0) -> None:
        """Shut down and reap threads -- never leave a live Python thread around bpy's exit."""
        self._stopping.set()
        httpd, thread = self._httpd, self._thread
        self._httpd = self._thread = None
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:  # noqa: BLE001
                pass
            try:
                httpd.server_close()
            except Exception:  # noqa: BLE001
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(join_timeout)

    def _handler_class(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "KARTIK/1.0"
            # One request per connection for ordinary calls: a handler thread parked on keep-alive
            # input outlives stop() and segfaults bpy at interpreter exit. SSE opts back in itself.

            # ---- plumbing
            def log_message(self, fmt, *args):        # keep the console readable
                if outer.opts.get("verbose"):
                    sys.stderr.write("  %s\n" % (fmt % args))

            def _allowed(self, path: str) -> bool:
                if not outer.token:
                    return True
                if path in ("/health", "/"):
                    return True
                got = self.headers.get("X-KAS-Token") or ""
                if not got:
                    auth = self.headers.get("Authorization") or ""
                    got = auth.split()[-1] if auth.lower().startswith("bearer ") else ""
                if not got:
                    got = parse_qs(urlparse(self.path).query).get("token", [""])[0]
                return got == outer.token

            def _send(self, code: int, body: bytes, ctype: str = "application/json",
                      extra: dict | None = None) -> None:
                self.close_connection = True
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, X-KAS-Token")
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
                outer.stats["bytes_out"] += len(body)

            def _json(self, payload, code: int = 200) -> None:
                self._send(code, json.dumps(payload, default=str).encode("utf-8"))

            def _read_body(self) -> bytes:
                n = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(n) if n else b""

            # ---- routes
            def do_OPTIONS(self):
                self._send(204, b"", "text/plain",
                           {"Access-Control-Allow-Methods": "GET, POST, OPTIONS"})

            def do_HEAD(self):
                self.do_GET()

            def do_GET(self):
                try:
                    self._do_GET()
                except Exception as exc:  # noqa: BLE001 - never drop the socket without an answer
                    outer.stats["errors"] += 1
                    self._json({"ok": False, "error": {"code": "handler_error",
                                                       "message": f"{type(exc).__name__}: {exc}",
                                                       "hint": "retry with a documented route; "
                                                              "GET /health lists nothing else you need"}},
                               500)

            def _do_GET(self):
                outer.stats["requests"] += 1
                parsed = urlparse(self.path)
                path = unquote(parsed.path)
                if not self._allowed(path):
                    return self._json({"ok": False, "error": {"code": "unauthorized",
                                                             "message": "missing or bad X-KAS-Token"}}, 401)
                if path in ("/", "/ui", "/index.html"):
                    return self._dashboard()
                if path == "/health":
                    return self._json({"ok": True, "product": "KARTIK AI STUDIO",
                                       "uptime": round(time.time() - outer.started, 1),
                                       "sessions": len(outer.store.sessions),
                                       "events": outer.bus.count, "stats": outer.stats})
                if path in ("/capabilities", "/schema"):
                    from .commands import execute as _ex
                    from .session import Session as _S

                    ses = outer.store.get(parse_qs(parsed.query).get("session", [None])[0])
                    q = parse_qs(parsed.query)
                    cmd = "system.capabilities" if path == "/capabilities" else "system.schema"
                    args = ({"schema": q.get("schema", ["1"])[0] not in ("0", "false"),
                             "live": q.get("live", ["1"])[0] not in ("0", "false")}
                            if path == "/capabilities" else {})
                    return self._json(_ex(ses, {"cmd": cmd, "args": args}))
                if path == "/jobs":
                    return self._json({"ok": True, "sessions": outer.store.list()})
                if path == "/events":
                    pass
                if path.startswith("/file"):
                    return self._serve_file(parse_qs(parsed.query))
                if path.startswith("/events"):
                    return self._sse(parse_qs(parsed.query))
                # the static-file probe lives on the server (``outer``), not the handler: reading
                # ``self.ui_dir`` here raised AttributeError, which aborted the socket, so *every*
                # unknown URL died with no response instead of the 404 that lists the legal routes.
                probe = path.lstrip("/")
                if probe:
                    try:
                        exists = (outer.ui_dir / probe).exists()
                    except OSError:                      # NUL bytes, names too long, untranslatable paths
                        exists = False
                    if exists:
                        return self._static(probe)
                return self._json({"ok": False, "error": {"code": "not_found", "path": path,
                                                          "routes": ["/", "/rpc", "/capabilities",
                                                                    "/schema", "/events", "/file",
                                                                    "/health"]}}, 404)

            def do_POST(self):
                try:
                    self._do_POST()
                except Exception as exc:  # noqa: BLE001
                    outer.stats["errors"] += 1
                    self._json({"ok": False, "error": {"code": "handler_error",
                                                       "message": f"{type(exc).__name__}: {exc}"}}, 500)

            def _do_POST(self):
                outer.stats["requests"] += 1
                path = urlparse(self.path).path
                if not self._allowed(path):
                    return self._json({"ok": False, "error": {"code": "unauthorized"}}, 401)
                raw = self._read_body()
                if path not in ("/", "/rpc", "/execute", "/command"):
                    return self._json({"ok": False, "error": {"code": "not_found", "path": path}}, 404)
                try:
                    request = json.loads(raw.decode("utf-8") or "{}")
                except json.JSONDecodeError as exc:
                    outer.stats["errors"] += 1
                    return self._json({"ok": False, "error": {"code": "bad_json",
                                                             "message": str(exc)[:300]}}, 400)
                sid = None
                if isinstance(request, dict):
                    sid = request.get("session")
                session = outer.store.get(sid)
                if not _attached(session):
                    session.hooks.append(outer.bus.publish)
                    session._bus_attached = True
                    outer.store.sessions[session.id] = session
                outer.stats["commands"] += 1
                response = execute(session, request)
                if not response.get("ok"):
                    outer.stats["errors"] += 1
                return self._json(response)

            # -- handlers
            def _dashboard(self):
                index = outer.ui_dir / "index.html"
                if not index.exists():
                    return self._json({"ok": True, "product": "KARTIK AI STUDIO", "server": outer.url,
                                       "hint": "ui/index.html not found; POST /rpc to drive the studio"})
                return self._send(200, index.read_bytes(), "text/html; charset=utf-8")

            def _static(self, rel: str):
                target = (outer.ui_dir / rel).resolve()
                try:
                    target.relative_to(outer.ui_dir.resolve())
                except ValueError:
                    return self._json({"ok": False, "error": {"code": "bad_path"}}, 400)
                if not target.is_file():
                    return self._json({"ok": False, "error": {"code": "missing", "path": rel}}, 404)
                ctype = {".js": "text/javascript", ".css": "text/css", ".html": "text/html",
                         ".svg": "image/svg+xml", ".json": "application/json"}.get(target.suffix,
                                                                                   "text/plain")
                return self._send(200, target.read_bytes(), ctype + "; charset=utf-8"
                                  if ctype.startswith("text") or ctype.endswith("json") else ctype)

            def _serve_file(self, query: dict):
                """Hand back a render so the dashboard can show pixels. Restricted to the workspace."""
                rel = query.get("path", [""])[0]
                if not rel:
                    return self._json({"ok": False, "error": {"code": "missing_path"}}, 400)
                cand = Path(rel) if os.path.isabs(rel) else (_ROOT / rel)
                cand = cand.resolve()
                try:
                    cand.relative_to(_ROOT.resolve())
                except ValueError:
                    return self._json({"ok": False, "error": {"code": "outside_workspace",
                                                             "root": str(_ROOT)}}, 403)
                if not cand.is_file():
                    return self._json({"ok": False, "error": {"code": "missing", "path": rel}}, 404)
                # every artifact this product writes should come back with a usable type, or the
                # dashboard downloads a report as "file.bin" and an agent cannot read it inline
                ctype = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                         ".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
                         ".mkv": "video/x-matroska", ".avi": "video/x-msvideo",
                         ".blend": "application/octet-stream",
                         ".json": "application/json", ".gif": "image/gif", ".webp": "image/webp",
                         ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff",
                         ".exr": "image/x-exr", ".hdr": "image/vnd.radiance",
                         ".mp3": "audio/mpeg", ".wav": "audio/wav",
                         ".md": "text/markdown", ".txt": "text/plain", ".log": "text/plain",
                         ".csv": "text/csv", ".yaml": "text/yaml", ".yml": "text/yaml",
                         ".glb": "model/gltf-binary", ".gltf": "model/gltf+json",
                         ".obj": "text/plain", ".fbx": "application/octet-stream",
                         ".py": "text/x-python", ".kas": "text/plain"}.get(cand.suffix.lower(),
                                                                          "application/octet-stream")
                return self._send(200, cand.read_bytes(), ctype,
                                  {"Content-Disposition": f"inline; filename={cand.name!r}"})

            def _sse(self, query: dict):
                """Progress stream: render/frame events as they happen, with replay of recent ones."""
                qs = {k: v[0] for k, v in query.items()}
                replay = max(0, min(int(float(qs.get("replay", 12))), outer.bus.history))
                idle = float(qs.get("idle_timeout", 0) or 0)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                q = outer.bus.subscribe()
                try:
                    self.wfile.write(b"event: hello\ndata: {\"ok\": true}\n\n")
                    for row in outer.bus.recent[-replay:] if replay else []:
                        self.wfile.write(f"data: {json.dumps(row, default=str)}\n\n".encode())
                    self.wfile.flush()
                    last = time.time()
                    while not outer._stopping.is_set():
                        try:
                            row = q.get(timeout=1.0)
                        except queue.Empty:
                            if idle and time.time() - last > idle:
                                break
                            if time.time() - last > 15:
                                self.wfile.write(b": ping\n\n")   # keep proxies/NAT warm
                                self.wfile.flush()
                                last = time.time()
                            continue
                        self.wfile.write(f"data: {json.dumps(row, default=str)}\n\n".encode())
                        self.wfile.flush()
                        last = time.time()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    outer.bus.unsubscribe(q)

        return Handler


def _attached(session) -> bool:
    """True when this session's events already reach the server's event bus."""
    return getattr(session, "_bus_attached", False)


def serve_stdio(**opts) -> dict:
    """Convenience: run a stdio session loop on the current process's streams."""
    return StdioServer(opts=opts).serve_forever()


def serve_http(host: str = "127.0.0.1", port: int = 8789, *, background: bool = False, **opts):
    """Convenience: start the HTTP server; ``background=True`` returns the server object."""
    srv = HttpServer(host=host, port=port, opts=opts.get("opts") or {}, token=opts.get("token"))
    if background:
        return srv.start()
    srv.serve_forever()
    return srv
