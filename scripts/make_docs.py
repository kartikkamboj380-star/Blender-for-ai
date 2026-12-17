#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate docs/COMMAND_REFERENCE.md from the live command registry.

The reference is the document an AI agent reads before it drives the studio, so it must not be able to
drift from the code. Every table here comes out of ``kartik.ai.commands`` (COMMANDS / COMMAND_HELP /
ALIASES) and ``kartik.ai.schema.CATALOG()`` -- add a command and it appears; delete one and it vanishes.

Run it with ``./run.sh docs`` and check the result in; the file is committed so a reader on GitHub gets
it without installing anything.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _group(name: str) -> str:
    return name.split(".")[0]


def build(out_dir: Path, *, stamp: bool = True) -> Path:
    from kartik import __version__
    from kartik.ai.commands import ALIASES, COMMANDS, COMMAND_HELP
    from kartik.ai.schema import CATALOG
    from kartik.ops import OP_NAMES
    from kartik.post import STAGES
    from kartik.presets import PROFILES, RECIPES

    cat = CATALOG()
    groups: dict[str, list[str]] = {}
    for name in sorted(COMMANDS):
        groups.setdefault(_group(name), []).append(name)

    lines: list[str] = []
    w = lines.append
    w("# Command reference")
    w("")
    w("Every command below is reachable through all four transports -- the Python facade "
      "(``Studio.call``), HTTP (`POST /rpc`), stdio (one JSON object per line) and the DSL -- with the "
      "same name, the same arguments and the same structured errors. This file is generated from the "
      "command registry by `scripts/make_docs.py`; do not edit it by hand.")
    w("")
    w(f"- **Product**: KARTIK AI STUDIO {__version__}")
    w(f"- **Commands**: {len(COMMANDS)} (plus {len(ALIASES)} aliases an agent may reach for)")
    w(f"- **Scene ops**: {len(list(OP_NAMES))}")
    w(f"- **Transports**: HTTP (`/rpc`, `/events`, `/capabilities`, `/file`), stdio, in-process, DSL scripts")
    w("")
    w("## Request and reply shape")
    w("")
    w("```json")
    w(json.dumps({"cmd": "object.add", "args": {"name": "hero", "primitive": "cube"},
                  "session_id": "optional", "id": "correlation-1"}, indent=1))
    w("```")
    w("")
    w("```json")
    w(json.dumps({"ok": True, "id": "correlation-1", "session_id": "s-1", "revision": 4,
                  "result": {"name": "hero"}}, indent=1))
    w("```")
    w("")
    w("```json")
    w(json.dumps({"ok": False, "id": "correlation-2",
                  "error": {"code": "validation_error", "message": "light.energy must be >= 0.0, got -5.0",
                            "detail": ["energy", "intensity", "power"], "hint": "use lumens instead"}},
                 indent=1))
    w("```")
    w("")
    w("- A failed command answers **200 with `ok: false`** on HTTP: the transport worked, the "
      "command did not. Non-2xx is reserved for transport faults (bad JSON, unknown route, auth).")
    w("- Extra top-level keys are folded into `args`, so `{\"cmd\": \"object.move\", \"object\": \"a\", "
      "\"to\": [1,2,3]}` is legal; protocol keys (`cmd`, `args`, `session_id`, `id`, `method`, `params`, "
      "`revision`, `pretty`) never leak into the command.")
    w("- Every mutation advances `revision`. Reads report it inside `result`. A stale `revision` is how "
      "a client notices another writer touched the scene.")
    w("")
    w("## Aliases")
    w("")
    w("Agents invent names. These are accepted and normalised before dispatch:")
    w("")
    w("| Alias | Command |")
    w("|---|---|")
    for alias in sorted(ALIASES):
        w(f"| `{alias}` | `{ALIASES[alias]}` |")
    w("")
    for group, names in groups.items():
        w(f"## `{group}.*`")
        w("")
        for name in names:
            help_ = COMMAND_HELP.get(name) or {}
            w(f"### `{name}`")
            w("")
            if help_:
                w("| argument | meaning |")
                w("|---|---|")
                for arg, desc in help_.items():
                    w(f"| `{arg}` | {desc} |")
            else:
                w("_No declared arguments: it reads the session scene as-is._")
            w("")
    w("## Scene ops (`scene.apply`)")
    w("")
    w("`scene.apply` runs a list of ops as **one transaction** with one undo step:")
    w("")
    w("```json")
    w(json.dumps({"cmd": "scene.apply", "args": {"ops": [
        {"op": "add_object", "name": "puck", "primitive": "cylinder", "params": {"radius": 0.5}},
        {"op": "set_material", "object": "puck", "material": "chrome"},
        {"op": "move", "object": "puck", "to": [0, 0, 0.05]}]}}, indent=1))
    w("```")
    w("")
    w("Op names: " + ", ".join(f"`{n}`" for n in sorted(OP_NAMES)))
    w("")
    w("## Catalogue")
    w("")
    for key in sorted(cat):
        value = cat[key]
        if isinstance(value, (list, tuple)):
            w(f"### `{key}` ({len(value)})")
            w("")
            w(", ".join(f"`{v}`" for v in value))
            w("")
        elif isinstance(value, dict):
            w(f"### `{key}`")
            w("")
            w("```json")
            w(json.dumps(value, indent=1, default=str)[:12000])
            w("```")
            w("")
    w("## Fixed vocabulary")
    w("")
    w(f"- Render profiles: {', '.join(f'`{p}`' for p in sorted(PROFILES))}")
    w(f"- Recipes: {', '.join(f'`{r}`' for r in sorted(RECIPES))}")
    w(f"- Post stages: {', '.join(f'`{s}`' for s in STAGES)}")
    w("")
    w("## Errors")
    w("")
    w("| code | meaning | what to do |")
    w("|---|---|---|")
    w("| `validation_error` | a value is outside its type/range/enum | read `detail`: it lists the legal values |")
    w("| `unknown_object` | an object/material/camera name does not exist | `object.list`, or `object.find` |")
    w("| `unknown_command` | the command name is not registered | `system.capabilities` returns every name |")
    w("| `backend_unavailable` | that engine/device is not usable here | `system.doctor`, or fall back to `backend: preview` |")
    w("| `memory_budget_exceeded` | the frame would not fit in RAM/VRAM | `hint` names the levers: profile, resolution, streaming |")
    w("| `job_cancelled` | a job was cancelled by the caller or by ESC | re-issue with a smaller profile |")
    w("| `job_failed` | rendering/encoding failed mid-run | read `detail.warnings`, check `out_dir` permissions |")
    w("| `native_extension_error` | the optional C kernels are missing | run `./build.sh` (the numpy path is used instead) |")
    w("")
    w("Array fields (`mesh.verts`, `mesh.faces`, `mesh.uvs`, ...) use a compact transport form so a "
      "million-triangle scene stays transferable:")
    w("")
    w("```json")
    w('{"__ndarray__": "<base64 of zlib-compressed bytes>", "dtype": "f4", "shape": [1922, 3], "zlib": true}')
    w("```")
    w("")
    w("Decode with `numpy.frombuffer(zlib.decompress(base64.b64decode(b), dtype=np.float32).reshape(shape)`; "
      "`SceneSpec.from_dict` does it for you, and `scene.save(fmt=\"json\")` round-trips either way.")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "COMMAND_REFERENCE.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "docs"))
    args = ap.parse_args()
    path = build(Path(args.out))
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
