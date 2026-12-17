"""The agent-facing layer: discovery, dispatch, sessions, scripts, and both transports."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import kartik
from kartik.ai import commands as C
from kartik.ai import schema
from kartik.ai import dsl
from kartik.ai.schema import CATALOG, capabilities, command_schema, scene_schema
from kartik.errors import ValidationError
from kartik.studio import Studio


# -- discovery --------------------------------------------------------------

def test_capabilities_describe_everything_the_agent_can_ask_for():
    caps = capabilities(live=False)
    for key in ("product", "version", "protocol", "commands", "counts", "catalog", "ops",
                "blender", "native"):
        assert key in caps, f"capabilities is missing {key}"
    assert len(caps["commands"]) >= 60
    assert caps["counts"]["primitives"] == len(caps["catalog"]["primitives"])
    assert "cube" in caps["catalog"]["primitives"]
    text = json.dumps(caps, sort_keys=True, default=str)
    assert len(text) > 1000, "a capabilities blob under a kilobyte is not a description of the product"
    assert caps["protocol"]["kind"] and caps["protocol"]["batch"] is not None


def test_schema_is_json_shaped_and_covers_the_command_table():
    schema = command_schema()
    assert isinstance(schema, dict) and len(schema) >= len(C.COMMANDS) * 0.8
    doc = scene_schema()
    assert "objects" in json.dumps(doc, default=str)
    cat = CATALOG()
    for key in ("primitives", "materials", "lenses", "camera_moves", "light_rigs",
                "render_profiles", "scene_recipes", "video_codecs", "world_presets",
                "procedural_generators", "post_stages", "backends", "ops"):
        assert cat[key], f"catalogue {key} is empty"
    assert len(cat["primitives"]) >= 12 and len(cat["materials"]) >= 20


def test_command_names_are_canonical_and_aliased():
    assert "scene.recipe" in C.COMMANDS
    for alias, target in C.ALIASES.items():
        assert target in C.COMMANDS, f"alias {alias!r} points at {target!r}, which does not exist"
    for alias in ("object.create", "scene.build", "material.assign", "scene.check"):
        assert C.canonical(alias) in C.COMMANDS, alias


def test_unknown_command_lists_alternatives_and_the_closest_match():
    resp = C.execute(None, {"cmd": "scene.recepie"})
    assert resp["ok"] is False
    blob = json.dumps(resp, default=str)
    assert "scene.recipe" in blob, "a typo must be answered with the real name"
    assert resp["error"]["code"], "errors need a machine-readable code"


def test_execute_works_without_a_session():
    resp = C.execute(None, {"cmd": "system.ping"})
    assert resp["ok"] is True, resp
    assert set(resp) >= {"ok", "id", "result"}
    assert resp["result"]["session"].startswith("ses-"), "a transient session is still a session"


def test_batch_and_ops_forms_dispatch_in_one_request():
    resp = C.execute(None, {"batch": [{"cmd": "system.ping"}, {"cmd": "system.machine"}]})
    assert resp["ok"] is True
    assert resp["result"]["count"] == 2 and resp["result"]["failures"] == []
    assert len(resp["result"]["responses"]) == 2
    ops = [{"op": "add_object", "kind": "mesh", "name": "crate", "primitive": "cube"}]
    applied = C.execute(None, {"ops": ops})
    assert applied["ok"] is True, applied


# -- dispatch / sessions ----------------------------------------------------

def test_mutations_are_versioned(studio):
    first = studio.call("scene.apply", {"ops": [{"op": "add_object", "kind": "mesh", "name": "a",
                                                "primitive": "cube"}]})
    assert first["session_id"] and isinstance(first["revision"], int)
    second = studio.call("scene.apply", {"ops": [{"op": "add_object", "kind": "mesh", "name": "b",
                                                 "primitive": "cube"}]})
    assert second["revision"] > first["revision"], "mutations must advance the revision"
    assert studio.call("scene.get")["revision"] == second["revision"]


def test_undo_and_redo_move_the_scene_back_and_forward(studio):
    studio.call("scene.apply", {"ops": [{"op": "add_object", "kind": "mesh", "name": "box",
                                        "primitive": "cube"}]})
    names = lambda: [o["name"] for o in studio.objects()]
    assert "box" in names()
    undone = studio.undo()
    assert undone.get("ok", True) is not False and "box" not in names(), "undo must restore the document"
    redone = studio.redo()
    assert redone.get("ok", True) is not False and "box" in names()


def test_every_command_is_documented(studio):
    """64 commands: the discovery surface must be complete, or an agent can only guess."""
    caps = studio.call("system.capabilities", {"schema": True})
    assert caps["commands"], "the capabilities reply must list the commands"
    documented = json.dumps(command_schema(), default=str)
    missing = [name for name in C.COMMANDS if name not in documented]
    assert not missing, f"commands with no schema entry: {missing}"


def test_sessions_are_isolated(tmp_path):
    a = Studio(name="alpha", opts={"out": str(tmp_path / "a")})
    b = Studio(name="beta", opts={"out": str(tmp_path / "b")})
    try:
        a.call("scene.apply", {"ops": [{"op": "add_object", "kind": "mesh", "name": "only_a",
                                       "primitive": "cube"}]})
        assert "only_a" in [o["name"] for o in a.objects()]
        assert "only_a" not in [o["name"] for o in b.objects()]
        assert a.scene.name != b.scene.name
    finally:
        a.close()
        b.close()


def test_structured_errors_carry_a_code_and_legal_values(studio):
    """``call`` raises for the Python user; ``send`` returns the wire response for the transport."""
    with pytest.raises(ValidationError) as exc:
        studio.call("scene.recipe", {"recipe": "no_such_recipe"})
    assert exc.value.code == "validation_error"
    assert "product_turntable" in json.dumps(exc.value.detail, default=str), \
        "the error must list the real recipes"
    resp = studio.send({"cmd": "scene.recipe", "args": {"recipe": "no_such_recipe"}})
    assert resp["ok"] is False and resp["error"]["code"] == "validation_error"


# -- the script language ----------------------------------------------------

def test_capability_counts_add_up():
    """Discovery numbers must describe the same surface, or an agent stops trusting any of them.

    ``ops`` used to be 25 in the counts and 31 in the list, with nothing explaining the gap -- and an
    agent that concluded ``object_add`` was illegal would have written worse scripts.
    """
    from kartik.ops import OPS, OP_NAMES

    caps = schema.capabilities(live=False)
    counts, catalog = caps["counts"], caps["catalog"]
    assert set(catalog) <= set(counts)
    assert counts["ops"] == len(OP_NAMES) == len(catalog["ops"])
    assert counts["op_aliases"] == len(caps["op_aliases"])
    assert counts["ops"] + counts["op_aliases"] == counts["ops_callable"] == len(OPS)
    assert counts["ops_callable"] == len(caps["ops"])
    # every documented alias resolves to a canonical op, and every command alias to a real command
    assert set(caps["op_aliases"].values()) <= set(OP_NAMES)
    assert set(caps["aliases"].values()) <= set(C.COMMANDS)
    assert counts["aliases"] == len(caps["aliases"]) == len(C.ALIASES)
    for name, canonical in caps["op_aliases"].items():
        assert OPS[name] is OPS[canonical]


def test_dsl_parses_the_documented_forms():
    steps = dsl.parse_script(
        "scene.recipe product_turntable\n"
        "material.set box brass roughness=0.05\n"
        "render still resolution=[64, 48] samples=4 out='out/x.png'\n"
        "let n = 3\n"
        "object.move box to=0,0,$n\n"
    )
    assert len(steps) == 5
    assert steps[0]["command"] in ("scene.recipe", "recipe")
    assert steps[1]["args"] == {"object": "box", "material": "brass", "roughness": 0.05}, \
        "bare tokens must bind to the command's positional arguments"
    args = steps[2]["args"]
    assert steps[2]["command"] == "render.still", "``render still`` is shorthand for render.still"
    assert args["resolution"] == [64, 48], "bracketed lists must survive the parser"
    assert args["out"] == "out/x.png", "quotes must be stripped"


def test_safe_eval_is_a_whitelist():
    env = dsl.eval_env()
    assert dsl.safe_eval("1 + 2 * 3", env) == 7
    assert dsl.safe_eval("clamp(0.5 + 1.0, 0, 1)", env) == 1.0
    for forbidden in ("__import__('os')", "open('/etc/passwd')", "lambda: 1", "().__class__"):
        with pytest.raises(Exception):
            dsl.safe_eval(forbidden, env)


def test_script_runs_end_to_end(tmp_path):
    st = Studio(name="script", opts={"out": str(tmp_path / "script")})
    try:
        result = st.script(
            "scene.new demo\n"
            "object.add hero mesh cube size=1.5 location=0,0,0.75\n"
            "light.add key sun energy=3 rotation=45,0,30\n"
            "camera.add cam lens=50 location=0,-5,2\n"
            "object.look_at cam target=hero\n"
            "render.thumbnail resolution=[96, 64] samples=2\n"
        )
        bad = [r for r in result if r.get("ok") is False]
        assert not bad, f"a step failed: {bad}"
        assert len(st.objects()) == 3
        shots = [r for r in result if isinstance(r.get("result"), dict) and r["result"].get("paths")]
        assert shots, f"the render step must report its output: {result[-1]}"
        import os

        written = shots[-1]["result"]["paths"]
        assert written and all(os.path.isfile(p) or p.startswith("out/") for p in written)
    finally:
        st.close()


def test_script_reports_bad_lines_instead_of_running_half_of_them(tmp_path):
    st = Studio(name="bad", opts={"out": str(tmp_path / "bad")})
    try:
        result = st.script("object.add ok mesh cube\nobject.add nope mesh notaprimitive\n",
                           stop_on_error=False)
        bad = [r for r in result if r.get("ok") is False]
        assert len(bad) == 1, f"expected exactly one failure, got {result}"
        assert bad[0]["command"] == "object.add"
        assert "notaprimitive" in json.dumps(bad[0]["error"], default=str)
        assert "cube" in json.dumps(bad[0]["error"]["detail"], default=str), "list the legal shapes"
        assert [o["name"] for o in st.objects()] == ["ok"], "a failed line must not add an object"
    finally:
        st.close()


# -- transports -------------------------------------------------------------

def test_stdio_server_answers_a_request_pair(tmp_path):
    """The stdio transport is the one that runs inside Blender, so line-in/line-out must be exact."""
    from kartik.ai.server import StdioServer

    server = StdioServer(opts={"out": str(tmp_path / "stdio")})
    first = json.loads(server.handle_line(json.dumps({"cmd": "system.capabilities", "id": 1})))
    second = json.loads(server.handle_line(json.dumps({"cmd": "scene.new", "args": {"name": "s"},
                                                       "id": 2})))
    assert first["ok"] is True and first["id"] == 1
    assert second["result"]["name"] == "s", second
    assert second["id"] == 2, "the response must carry the request id back"
    assert server.handle_line("") is None, "blank lines are not requests"
    broken = json.loads(server.handle_line("{not json"))
    assert broken["ok"] is False and broken["error"]["code"], "a malformed line still gets one response"
    assert json.loads(server.handle_line("quit"))["ok"] is True, "quit must answer before stopping"
    assert server._stop.is_set(), "quit must end the loop"


def _start(port, st):
    from kartik.ai.server import HttpServer

    srv = HttpServer(host="0.0.0.0", port=port, opts=st.session.opts, token=None)
    srv.store.sessions[st.session.id] = st.session
    srv.store.default_id = st.session.id
    st.session.hooks.append(srv.bus.publish)
    srv.start()
    return srv


def _rpc(base, payload):
    req = urllib.request.Request(base + "/rpc", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def test_http_transport_is_stateful_and_streams_events(tmp_path):
    st = Studio(name="http", opts={"out": str(tmp_path / "http")})
    base = "http://127.0.0.1:8741"
    srv = _start(8741, st)
    try:
        built = _rpc(base, {"cmd": "scene.recipe", "args": {"recipe": "sci_corridor"},
                            "session_id": st.session.id})
        assert built["ok"] is True, built
        assert built["result"]["objects"] >= 30

        # statefulness: a second request on the same session must see the first one's mutation
        got = _rpc(base, {"cmd": "scene.get", "session_id": st.session.id})
        assert got["result"]["name"] == "sci_corridor", "the HTTP transport lost the session"

        _rpc(base, {"cmd": "object.move", "args": {"object": "camera", "to": [0, -3, 1]},
                    "session_id": st.session.id})
        again = _rpc(base, {"cmd": "scene.get", "session_id": st.session.id})
        cam = [o for o in again["result"]["objects"] if o["name"] == "camera"][0]
        assert [round(float(v), 3) for v in cam["location"]] == [0.0, -3.0, 1.0], \
            "a mutation from one request must be visible in the next"
        assert again["result"]["revision"] > built["result"]["revision"], "reads must report the version"

        with urllib.request.urlopen(base + "/capabilities", timeout=30) as resp:
            caps = json.loads(resp.read())
        assert caps["ok"] is True and caps["result"]["commands"], \
            "GET /capabilities must return the capability document"
        assert len(caps["result"]["commands"]) >= 60

        # a bad command is a 200 with ok:false, not a closed socket: one request, one response, and
        # an HTTP error status is indistinguishable from a network fault to a retrying agent
        err = _rpc(base, {"cmd": "no.such.command"})
        assert err["ok"] is False and err["error"]["code"], err
        assert "scene.get" in json.dumps(err, default=str), "the reply must name real commands"

        # the SSE stream must deliver the events the session emitted. read1() rather than read(n):
        # the stream stays open by design, so a blocking read would sit here until the timeout.
        import time

        body = ""
        with urllib.request.urlopen(base + f"/events?session_id={st.session.id}", timeout=10) as sse:
            _rpc(base, {"cmd": "object.add", "args": {"name": "beacon", "kind": "mesh",
                                                      "primitive": "cube"},
                        "session_id": st.session.id})
            deadline = time.time() + 12
            while time.time() < deadline:
                try:
                    chunk = sse.read1(2048)
                except Exception:
                    break
                if not chunk:
                    break
                body += chunk.decode(errors="replace")
                if "beacon" in body:
                    break
        assert "event:" in body or "data:" in body, f"no event frame arrived: {body[:200]!r}"
        assert "apply" in body, f"the mutation never reached the stream: {body[:300]!r}"
        assert "beacon" in body, "the event should name what was added"
    finally:
        srv.stop()
        st.close()


def test_session_out_directory_is_honoured(tmp_path):
    """``opts["out"]`` used to be collected and ignored: every render went to ./out regardless, so two
    sessions building the same scene name overwrote each other outside the directory asked for."""
    st = Studio(name="rooted", opts={"out": str(tmp_path / "renders")})
    try:
        st.call("object.add", {"name": "cube", "kind": "mesh", "primitive": "cube"})
        st.call("camera.add", {"name": "cam", "lens": 35, "location": [0, -4, 1], "look_at": "cube"})
        st.call("light.add", {"name": "key", "type": "point", "energy": 200, "location": [2, -2, 3]})
        report = st.call("render.thumbnail", {"size": [64, 36]})
        for path in report["paths"]:
            assert str(tmp_path / "renders") in str(path), f"{path} escaped the session out root"
            assert Path(path).is_file(), f"{path} was reported but never written"
    finally:
        st.close()


def test_dashboard_and_file_routes(tmp_path):
    # /file is sandboxed to the workspace root, so this session renders into ./out
    st = Studio(name="ui")
    st.call("scene.recipe", {"recipe": "product_turntable"})
    base = "http://127.0.0.1:8742"
    srv = _start(8742, st)
    try:
        with urllib.request.urlopen(base + "/", timeout=30) as resp:
            html = resp.read().decode()
        assert resp.status == 200 and "KARTIK" in html.upper()
        assert "capabilities" in html.lower(), "the dashboard must surface the discovery endpoint"

        shot = _rpc(base, {"cmd": "render.thumbnail", "args": {"size": [96, 54]},
                           "session_id": st.session.id})
        assert shot["ok"] is True, shot
        path = shot["result"]["paths"][0]
        with urllib.request.urlopen(base + f"/file?path={path}", timeout=30) as resp:
            blob = resp.read()
        assert resp.status == 200 and blob[:8] == b"\x89PNG\r\n\x1a\n", "no PNG came back"

        # /file must not be a path-traversal primitive
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/file?path=/etc/passwd", timeout=30)
    finally:
        srv.stop()
        st.close()
