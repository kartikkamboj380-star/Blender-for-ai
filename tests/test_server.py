# SPDX-License-Identifier: GPL-2.0-or-later
"""The two transports an agent actually uses: HTTP and JSON-lines stdio."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from kartik.ai.server import HttpServer, StdioServer


def get(url, token=None, timeout=10):
    """Fetch JSON, returning the status for error responses instead of raising (the API answers
    failures with a body an agent is meant to read)."""
    req = urllib.request.Request(url, headers={"X-KAS-Token": token} if token else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def post(url, payload, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


@pytest.fixture(scope="module")
def server():
    srv = HttpServer(host="127.0.0.1", port=0).start()
    yield srv
    srv.stop()


# ------------------------------------------------------------------ HTTP
def test_health_and_discovery(server):
    status, health = get(server.url + "/health")
    assert status == 200 and health["ok"] and health["product"] == "KARTIK AI STUDIO"
    status, caps = get(server.url + "/capabilities")
    assert status == 200
    result = caps["result"]
    assert result["commands"] and result["counts"]["aliases"]
    assert "blender" in result and "protocol" in result


def test_one_request_one_response(server):
    status, reply = post(server.url + "/rpc", {"cmd": "system.ping", "args": {}})
    assert status == 200 and reply["ok"] and "result" in reply
    assert reply["result"]["session_id"]


def test_command_failure_is_still_a_200_with_a_structured_error(server):
    """An agent must be able to read the failure; an HTTP 500 hides the payload in an error body."""
    status, reply = post(server.url + "/rpc", {"cmd": "object.add",
                                              "args": {"kind": "mesh", "primitive": "cube2",
                                                       "name": "bad"}})
    assert status == 200
    assert reply["ok"] is False
    err = reply["error"]
    assert err["code"] and err["message"]
    assert "cube2" in err["message"] or "primitive" in err["message"]


def test_unknown_command_names_legal_values(server):
    status, reply = post(server.url + "/rpc", {"cmd": "no.such.command", "args": {}})
    assert reply["ok"] is False
    assert reply["error"]["code"]
    detail = json.dumps(reply["error"], default=str)
    assert "object.add" in detail or "available" in detail.lower(), detail[:200]


def test_batch_and_script(server):
    _, reply = post(server.url + "/rpc", {"batch": [{"cmd": "system.ping"},
                                                    {"cmd": "system.machine"}]})
    assert reply["ok"] and len(reply["result"]["responses"]) == 2
    _, script = post(server.url + "/rpc", {"script": "build product_turntable\nscene.stats"})
    assert script["ok"], script["error"]
    assert script["result"]["revision"]


def test_undecodable_json_is_reported_not_raised(server):
    req = urllib.request.Request(server.url + "/rpc", data=b"{not json",
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            status, body = r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:
        status, body = exc.code, json.loads(exc.read().decode())
    assert body["ok"] is False and body["error"]["code"] == "bad_json", (status, body)


def test_file_route_is_sandboxed(server):
    status, reply = get(server.url + "/file?path=../README.md")
    assert status == 403 and reply["error"]["code"] == "outside_workspace"
    status, reply = get(f"http://127.0.0.1:{server.port}/file?path=/etc/passwd")
    assert status == 403 and reply["error"]["code"] == "outside_workspace"
    with urllib.request.urlopen(server.url + "/file?path=README.md", timeout=10) as r:
        assert r.status == 200 and r.headers["Content-Type"].startswith("text/markdown")
        assert r.read(8) == b"# KARTIK"
    status, reply = get(server.url + "/file")
    assert status == 400 and reply["error"]["code"] == "missing_path"


def test_unknown_route_lists_the_routes(server):
    """A 404 with no body teaches an agent nothing; this one is the route table."""
    status, reply = get(server.url + "/nope")
    assert status == 404 and reply["ok"] is False
    assert reply["error"]["code"] == "not_found"
    assert "/rpc" in reply["error"]["routes"] and "/capabilities" in reply["error"]["routes"]


def test_malformed_paths_answer_instead_of_dropping_the_connection(server):
    # a NUL byte in a query made (ui_dir / probe) raise ValueError, which aborted the socket
    status, reply = get(server.url + "/file?path=%00etc")
    assert status in (400, 403, 500) and reply["ok"] is False and reply["error"]["code"]


def test_dashboard_is_served(server):
    with urllib.request.urlopen(server.url + "/", timeout=10) as r:
        body = r.read().decode("utf-8", "replace")
    assert r.status == 200 and "KARTIK" in body
    assert "capabilities" in body.lower(), "the UI must expose the same discovery surface"


def test_token_guards_the_api():
    srv = HttpServer(host="127.0.0.1", port=0, token="s3cret").start()
    try:
        # /health and / stay open (a monitor and a browser need them); everything else is guarded
        status, reply = get(srv.url + "/capabilities")
        assert status == 401 and reply["ok"] is False, (status, reply)
        status, reply = get(srv.url + "/rpc", token="wrong")
        assert status == 401
        status, body = get(srv.url + "/capabilities", token="s3cret")
        assert status == 200 and body["ok"], body
        status, body = get(srv.url + "/health?token=s3cret")
        assert status == 200, "query token must work so a browser can stream events"
    finally:
        srv.stop()


def test_stop_releases_the_port():
    """An agent that restarts the server must not have to guess a new port -- and a stray thread
    outliving bpy's shutdown is the classic way this product used to hang on exit."""
    import socket

    srv = HttpServer(host="127.0.0.1", port=0).start()
    port, thread = srv.port, srv._thread
    srv.stop()
    assert not thread.is_alive(), "the serve_forever thread outlived stop()"
    probe = socket.socket()
    try:
        probe.bind(("127.0.0.1", port))               # succeeds only if the listener really closed
    except OSError as exc:
        pytest.fail(f"port {port} still bound after stop(): {exc}")
    finally:
        probe.close()
    assert not thread.is_alive()


# ------------------------------------------------------------------ stdio (the add-on's transport)
def test_stdio_json_lines():
    srv = StdioServer()
    line = srv.handle_line(json.dumps({"id": 7, "cmd": "system.ping"}))
    reply = json.loads(line)
    assert reply["ok"] and reply["id"] == 7
    assert srv.handle_line("") is None, "blank lines must not emit a reply"


def test_stdio_reports_errors_on_the_same_line():
    srv = StdioServer()
    reply = json.loads(srv.handle_line(json.dumps({"cmd": "system.capabilities", "args": {}})))
    assert reply["ok"]
    reply = json.loads(srv.handle_line(json.dumps({"cmd": "object.add",
                                                  "args": {"kind": "mesh", "primitive": "nope"}})))
    assert reply["ok"] is False and reply["error"]["code"]


def test_stdio_survives_garbage():
    srv = StdioServer()
    reply = json.loads(srv.handle_line("this is not json"))
    assert reply["ok"] is False and reply["error"]["code"] in ("bad_json", "parse_error",
                                                              "validation_error")


def test_stdio_batches_and_scripts():
    srv = StdioServer()
    reply = json.loads(srv.handle_line(json.dumps({"batch": [{"cmd": "system.ping"},
                                                             {"cmd": "system.machine"}]})))
    assert reply["ok"] and len(reply["result"]["responses"]) == 2
