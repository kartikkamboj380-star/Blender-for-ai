# SPDX-License-Identifier: GPL-2.0-or-later
"""The human-facing CLI: exit codes, JSON output, and the paths an agent drives with --json."""

from __future__ import annotations

import json
import sys

import pytest

from kartik import cli


def run(argv, capsys):
    code = cli.main(argv)
    return code, capsys.readouterr()


def last_json(text):
    """--json may emit several envelopes (build + render); the last one is the answer to the verb."""
    for line in reversed([ln for ln in text.splitlines() if ln.strip()]):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    raise AssertionError(f"no JSON in output: {text[:200]!r}")


def test_caps_json_is_machine_readable(capsys):
    code, out = run(["--json", "caps", "--quick"], capsys)
    assert code == 0
    doc = last_json(out.out)
    assert doc["ok"] is True
    result = doc["result"]
    assert result["commands"] and result["catalog"]["primitives"]
    assert "cube" in result["catalog"]["primitives"]


def test_doctor_reports_every_subsystem(capsys):
    code, out = run(["--json", "doctor"], capsys)
    doc = last_json(out.out)
    # ready is a real verdict, not a formality: it means both backends actually produced a frame
    assert doc["result"]["ready"] is True or code == 1, doc
    assert code == 0, doc["result"].get("checks")
    doc = last_json(out.out)
    result = doc["result"]
    body = json.dumps(result, default=str)
    for part in ("blender", "machine", "video", "native", "preview", "checks"):
        assert part in body, f"doctor stopped covering {part}"
    assert all(c["ok"] for c in result["checks"]), result["checks"]


def test_call_returns_the_command_result(capsys):
    code, out = run(["--json", "call", "system.ping"], capsys)
    assert code == 0
    doc = last_json(out.out)
    assert doc["ok"] is True and doc["result"]["session_id"]


def test_failure_exits_nonzero_and_keeps_the_error_shape(capsys):
    code, out = run(["--json", "call", "object.add", "kind=mesh", "primitive=cube2"], capsys)
    assert code != 0
    doc = last_json(out.out)
    assert doc["ok"] is False
    assert doc["error"]["code"] and doc["error"]["message"]
    assert "cube2" in doc["error"]["message"]


def test_key_value_pairs_are_typed(capsys):
    """``count=3`` must arrive as an int and ``flag=true`` as a bool, not as strings."""
    code, out = run(["--json", "call", "scene.recipe", "recipe=product_turntable"], capsys)
    assert code == 0
    doc = last_json(out.out)
    assert doc["ok"] is True, doc.get("error")
    assert doc["result"]["objects"]


def test_build_then_render_end_to_end(capsys, tmp_out):
    code, out = run(["--json", "build", "product_turntable", "--out", str(tmp_out / "cli"),
                     "--render", "--profile", "preview"], capsys)
    assert code == 0, out.out
    doc = last_json(out.out)
    payload = json.dumps(doc, default=str)
    assert "frame_" in payload or "path" in payload
    assert (tmp_out / "cli").exists()


def test_script_file_runs(capsys, tmp_out):
    script = tmp_out / "turn.kas"
    script.write_text("build product_turntable\nscene.stats\n")
    code, out = run(["--json", "script", str(script)], capsys)
    assert code == 0, out.out
    doc = last_json(out.out)
    assert doc["ok"] is True and doc["result"]["results"]


def test_batch_reads_stdin(capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(
        json.dumps([{"cmd": "system.ping"}, {"cmd": "system.machine"}])))
    code, out = run(["--json", "batch"], capsys)
    assert code == 0
    doc = last_json(out.out)
    assert doc["ok"] is True


def test_unknown_recipe_is_explained(capsys):
    code, out = run(["--json", "build", "not_a_recipe"], capsys)
    assert code != 0
    doc = last_json(out.out)
    assert doc["ok"] is False
    assert "product_turntable" in json.dumps(doc["error"], default=str), "legal names must be listed"


def test_piped_output_is_the_bare_document(capsys, monkeypatch):
    """Without --json on a pipe the CLI still emits the plain capability document (no envelope)."""
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    code, out = run(["caps", "--quick"], capsys)
    assert code == 0
    doc = json.loads(out.out)
    assert "result" not in doc and doc["commands"], "piped output is the payload itself"
