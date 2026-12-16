# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-3.0-or-later (Blender-compatible).
"""``kas`` -- the command line front end to the same command table the AI protocol uses.

Every subcommand below is a thin wrapper around :func:`kartik.ai.commands.execute`, so the CLI, the HTTP
API, the Blender add-on and a Python notebook all exercise one implementation. That is deliberate: when
an agent's tool call and a human's shell command can drift apart, one of them is wrong.

    ./run.sh doctor                      environment / hardware / engine report
    ./run.sh demo [recipe]               build -> render -> encode a short clip
    ./run.sh serve --port 8712           AI control API + web interface
    kas caps --json                      machine-readable capability document
    kas call render.still profile=draft frame=1
    kas script scene.kas                 run a command script
    kas stdio                            JSON-lines loop (this is what Blender spawns)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):                      # allow `python kartik/cli.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from .ai.commands import COMMANDS, execute        # noqa: E402
from .ai.session import Session                   # noqa: E402


# --------------------------------------------------------------------- helpers


def _kv_to_args(pairs):
    """Parse ``key=value`` CLI pairs, honouring JSON literals and ``@file``.

    ``--arg`` lists are the CLI equivalent of the protocol's ``args`` object, and agents generate
    them by concatenating strings, so the parser has to be forgiving about quoting.
    """
    out = {}
    for item in pairs or ():
        if "=" not in item:
            raise SystemExit(f"expected key=value, got {item!r}")
        key, raw = item.split("=", 1)
        key = key.replace("-", "_").lstrip("-")
        if raw.startswith("@"):
            raw = Path(raw[1:]).read_text()
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
    return out


def _print(value, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(value, indent=1, default=str))
        return
    if isinstance(value, dict):
        for key, val in value.items():
            if isinstance(val, (dict, list)):
                val = json.dumps(val, default=str)
                if len(val) > 160:
                    val = val[:157] + "..."
            print(f"  {key:22s} {val}")
    else:
        print(value)


def _emit(payload, as_json: bool = False, *, ok: bool = True, error: dict | None = None) -> None:
    """Print a command result.

    In ``--json`` mode this always writes the **wire envelope** (``{"ok", "result"}`` /
    ``{"ok": false, "error"}``) -- the same object ``POST /rpc`` returns -- so an agent can parse CLI
    and HTTP output with one code path instead of learning which subcommand prints a bare payload.
    """
    if not as_json:
        _print(payload)
        return
    body = {"ok": ok, "result": payload} if ok else {"ok": False, "error": error or {}}
    if ok:
        body["result"] = payload
    print(json.dumps(body, default=str))


def _session(opts) -> Session:
    return Session(name=opts.scene, opts={"pipeline": {"device": opts.device}})


def _send(session, cmd, args=None, *, as_json: bool = False):
    """Dispatch one request (name+args, or a raw ``{"batch"/"script"/"ops": ...}`` document).

    Failure contract, because this is the entry point an agent shells out to:

    ``--json``   the full error envelope goes to **stdout** and the process exits 2, so whatever the
                 caller piped is parseable JSON either way. Human mode keeps the message on stderr.
    """
    request = cmd if isinstance(cmd, dict) else {"cmd": cmd, "args": dict(args or {})}
    resp = execute(session, request)
    if resp.get("ok"):
        return resp["result"]
    if as_json:
        print(json.dumps({"ok": False, "error": resp.get("error") or {}}, default=str))
        raise SystemExit(2)
    err = resp["error"]
    print(f"error[{err['code']}]: {err['message']}", file=sys.stderr)
    if err.get("detail"):
        print("  detail: " + json.dumps(err["detail"], default=str)[:400], file=sys.stderr)
    if err.get("hint"):
        print(f"  hint: {err['hint']}", file=sys.stderr)
    raise SystemExit(2)


# --------------------------------------------------------------------- commands


def cmd_doctor(opts) -> int:
    from .pipeline import doctor

    rep = doctor({"device": opts.device})
    if opts.json:
        print(json.dumps({"ok": bool(rep.get("ready")), "result": rep}, default=str))
        return 0 if rep.get("ready") else 1
    print("KARTIK AI STUDIO -- environment report")
    b = rep.get("blender") or {}
    m = rep.get("machine") or {}
    nat = rep.get("native") or {}
    vid = rep.get("video") or {}
    gl = rep.get("gl_engines") or {}
    cyc = rep.get("cycles") or {}
    pre = rep.get("preview") or {}
    print(f"  python       : {rep.get('python')}")
    print(f"  machine      : {m.get('cores')} cores / {m.get('ram_mb')} MB RAM "
          f"({m.get('available_mb')} MB free)  gpu={m.get('gpu_mb')} MB")
    print(f"  native       : {'yes' if nat.get('native') else 'NO (numpy fallback)'}  "
          f"abi={nat.get('abi')}  kernels={len(nat.get('features') or [])}")
    if not b:
        print("  blender      : MISSING -- run ./install.sh")
    else:
        print(f"  blender      : {b.get('version')}  engines={','.join(b.get('engines') or []) or '-'}")
        print(f"  devices      : {b.get('devices') or []}  gpu={'yes' if b.get('gpu') else 'no'}")
        print(f"  view transforms: {', '.join(b.get('view_transforms') or [])}")
        print(f"  GL engines   : {'usable' if gl.get('available') else 'unavailable (no GL context) -> Cycles only'}")
        print(f"  cycles       : {cyc.get('mpix_per_min')} MPix/min  "
              f"4K@96spp ~{cyc.get('estimate_4k_96spp_min')} min")
        print(f"  preview      : {pre.get('ms_per_160x90_frame')} ms per 160x90 frame")
    print(f"  video        : {'external ffmpeg' if vid.get('ffmpeg_binary') else 'Blender libav'}  "
          f"codecs={','.join((vid.get('codecs') or [])[:6])}")
    print(f"  disk free    : {rep.get('disk_free_mb')} MB")
    for check in rep.get("checks") or []:
        mark = "ok  " if check.get("ok") else "FAIL"
        extra = check.get("error") or check.get("hint") or ""
        print(f"  [{mark}] {check.get('name',''):18s} {check.get('seconds', '')}s {str(extra)[:70]}")
    print(f"  ready        : {rep.get('ready')}")
    return 0 if rep.get("ready") else 1


def cmd_caps(opts) -> int:
    from .ai.schema import capabilities

    doc = capabilities(include_schema=opts.schema, live=not opts.quick)
    if opts.json:
        print(json.dumps({"ok": True, "result": doc}, default=str))
        return 0
    if not sys.stdout.isatty():
        print(json.dumps(doc, indent=1 if opts.pretty else None, default=str))
        return 0
    print(f"{doc['product']} v{doc['version']}  protocol={doc['protocol']}")
    print(f"  commands: {len(doc['commands'])}   ops: {len(doc['ops'])}")
    print("  catalog:")
    for key, value in (doc.get("catalog") or {}).items():
        shown = value if not isinstance(value, (list, dict)) else list(value)[:8]
        print(f"    {key:22s} {shown}{' ...' if isinstance(value, (list, dict)) and len(value) > 8 else ''}")
    return 0


def cmd_call(opts) -> int:
    session = _session(opts)
    args = _kv_to_args(opts.args)
    if opts.recipe:
        session.set_scene(_recipe(opts.recipe, **args))
    result = _send(session, opts.cmd, args, as_json=opts.json)
    _emit(result, opts.json)
    return 0


def _recipe(name, **kwargs):
    from .presets import scene_recipe

    return scene_recipe(name, **kwargs)


def cmd_build(opts) -> int:
    from .presets import RECIPES

    session = _session(opts)
    args = _kv_to_args(opts.args)
    if opts.recipe not in RECIPES:
        # the legal values go in the payload, not only in prose, so an agent can pick one from here
        if opts.json:
            print(json.dumps({"ok": False, "error": {
                "code": "validation_error", "message": f"unknown recipe {opts.recipe!r}",
                "detail": {"recipes": sorted(RECIPES)},
                "hint": f"choose one of {sorted(RECIPES)}"}}, default=str))
        else:
            print(f"unknown recipe {opts.recipe!r}; legal: {sorted(RECIPES)}", file=sys.stderr)
        return 2
    built = _send(session, "scene.recipe", {"recipe": opts.recipe, **args}, as_json=opts.json)
    _emit(built, opts.json)
    for op in opts.ops or ():
        ops = json.loads(op) if op.strip().startswith(("[", "{")) else [json.loads("{" + op + "}")]
        _send(session, "scene.apply", {"ops": ops}, as_json=opts.json)
    if opts.blend:
        _print({"blend": _send(session, "scene.export_blend", {"path": opts.blend},
                               as_json=opts.json)})
    if opts.save:
        _print({"scene": _send(session, "scene.save", {"path": opts.save, "format": "auto"},
                               as_json=opts.json)})
    if opts.render:
        cmd = "render.animation" if opts.frames and opts.frames != 1 else "render.still"
        _emit(_send(session, cmd, {"profile": opts.profile, "frames": opts.frames,
                                   "codec": opts.codec, "out_dir": opts.out, "width": opts.width,
                                   "height": opts.height, "fps": opts.fps}, as_json=opts.json),
              opts.json)
    return 0


def cmd_render(opts) -> int:
    session = _session(opts)
    if opts.recipe:
        _send(session, "scene.recipe", {"recipe": opts.recipe, "profile": opts.profile},
              as_json=opts.json)
    args = {"profile": opts.profile, "backend": opts.backend, "codec": opts.codec,
           "out_dir": opts.out, "fps": opts.fps, "samples": opts.samples,
           "width": opts.width, "height": opts.height, "out": opts.out_file}
    args = {k: v for k, v in args.items() if v is not None}
    t = time.time()
    if opts.animation or opts.frames:
        args["frames"] = list(range(1, int(opts.frames or 1) + 1)) if opts.frames else "all"
        rep = _send(session, "render.animation", args, as_json=opts.json)
    else:
        rep = _send(session, "render.still", {**args, "frame": opts.frame}, as_json=opts.json)
    summary = {k: rep.get(k) for k in ("mode", "backend", "engine", "frames", "resolution", "samples",
                                       "render_seconds", "wall_seconds", "peak_rss_mb", "still",
                                       "video", "warnings")}
    if opts.json:
        _emit(summary, True)
    else:
        print(json.dumps(summary, indent=1, default=str))
        print(f"  total wall   : {round(time.time() - t, 2)}s")
    return 0


def cmd_script(opts) -> int:
    session = _session(opts)
    text = Path(opts.path).read_text() if opts.path and opts.path != "-" else sys.stdin.read()
    rows = _send(session, "script.run", {"text": text}, as_json=opts.json)
    results = rows.get("results", []) if isinstance(rows, dict) else list(rows or [])
    ok = all(bool(row.get("ok")) for row in results)
    if opts.json:
        _emit(rows, True, ok=ok)
        return 0 if ok else 1
    for row in results:
        mark = "ok " if row.get("ok") else "ERR"
        detail = json.dumps(row.get("result") or row.get("error"), default=str)
        print(f"  [{mark}] {row.get('command', '?'):20s} {detail[:120]}")
    return 0 if ok else 1


def cmd_batch(opts) -> int:
    session = _session(opts)
    payload = json.loads(Path(opts.path).read_text() if opts.path else sys.stdin.read())
    request = {"batch": payload} if isinstance(payload, list) else payload
    _emit(_send(session, request, as_json=opts.json), opts.json)
    return 0


def cmd_serve(opts) -> int:
    from .ai.server import HttpServer

    srv = HttpServer(host=opts.host, port=opts.port, token=opts.token,
                    opts={"pipeline": {"device": opts.device}})
    if opts.daemon:
        srv.start()
        print(json.dumps({"url": srv.url, "pid": os.getpid()}))
        return 0
    print(f"KARTIK AI STUDIO  ->  {srv.url}", file=sys.stderr)
    srv.serve_forever()
    return 0


def cmd_stdio(opts) -> int:
    from .ai.server import StdioServer

    srv = StdioServer(opts={"pipeline": {"device": opts.device}})
    print(json.dumps({"ok": True, "result": {"hello": "KARTIK AI STUDIO", "commands": len(COMMANDS),
                                            "session": srv.session.id}}), flush=True)
    stats = srv.serve_forever()
    print(json.dumps({"ok": True, "result": {"stats": stats}}), flush=True)
    return 0


def cmd_demo(opts) -> int:
    """The whole product in one command: recipe -> frames -> encode -> report."""
    session = _session(opts)
    recipe = opts.recipe or "product_turntable"
    t0 = time.time()
    print(f"[demo] recipe={recipe} profile={opts.profile} backend={opts.backend} "
          f"{opts.width}x{opts.height} frames={opts.frames}")
    built = _send(session, "scene.recipe", {"recipe": recipe, "profile": opts.profile, "name": opts.name,
                                           "seconds": (opts.frames or 12) / float(opts.fps or 12),
                                           "fps": opts.fps or 12})
    print(f"[demo] scene: {built['objects']} objects, revision {built['revision']}")
    rep = _send(session, "render.animation", {"frames": list(range(1, (opts.frames or 12) + 1)),
                                             "profile": opts.profile, "backend": opts.backend,
                                             "out_dir": opts.out, "codec": opts.codec,
                                             "fps": opts.fps, "width": opts.width, "height": opts.height,
                                             "out": opts.out_file, "overwrite": True})
    still, video = rep.get("still"), rep.get("video") or {}
    print(f"[demo] backend={rep.get('backend')} frames={rep.get('frames')} "
          f"resolution={rep.get('resolution')} peak_rss={rep.get('peak_rss_mb')}MB")
    if still:
        print(f"[demo] still : {still.get('path')} ({still.get('bytes')} bytes)")
    if video.get("path"):
        info = _send(session, "video.info", {"path": video["path"]})
        print(f"[demo] video : {video['path']} encoder={video.get('encoder')} "
              f"frames={info.get('frames')} fps={info.get('fps')} "
              f"bytes={video.get('size_bytes')} bitrate={video.get('bitrate_mbps')} Mbps")
    for w in rep.get("warnings") or []:
        print(f"[demo] note  : {w}")
    print(f"[demo] done in {round(time.time() - t0, 1)}s")
    return 0 if video.get("path") or still else 1


def cmd_jobs(opts) -> int:
    session = _session(opts)
    _emit(_send(session, "job.list", {}, as_json=opts.json), opts.json)
    return 0


# --------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="kas", description="KARTIK AI STUDIO control CLI")
    ap.add_argument("--device", default=os.environ.get("KAS_DEVICE", "cpu"),
                    help="cpu | cuda | optix | metal | oneapi (default: cpu)")
    ap.add_argument("--scene", default="cli", help="session/scene label")
    ap.add_argument("--json", action="store_true", help="JSON output")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="environment, engines, memory and video report")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("caps", help="capability document (what an agent can call)")
    p.add_argument("--schema", action="store_true", help="include the full scene schema")
    p.add_argument("--quick", action="store_true", help="skip live measurement")
    p.add_argument("--pretty", action="store_true", help="indent the JSON")
    p.set_defaults(fn=cmd_caps)

    p = sub.add_parser("call", help="run one command: kas call object.add name=cube ...")
    p.add_argument("cmd")
    p.add_argument("args", nargs="*", help="key=value pairs (JSON literals allowed, @file too)")
    p.add_argument("--recipe", help="build a recipe into the session first")
    p.set_defaults(fn=cmd_call)

    p = sub.add_parser("build", help="build a recipe (optionally save/render it)")
    p.add_argument("recipe")
    p.add_argument("--arg", dest="args", action="append", help="recipe kwarg key=value")
    p.add_argument("--op", dest="ops", action="append", help="extra scene op JSON")
    p.add_argument("--blend", help="write a .blend to this path")
    p.add_argument("--save", help="write the scene document to this path")
    p.add_argument("--render", action="store_true", help="render after building")
    p.add_argument("--profile", default="preview")
    p.add_argument("--frames", type=int)
    p.add_argument("--codec", default="mp4")
    p.add_argument("--out", default="out/cli")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--fps", type=float, default=24)
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("render", help="render a still or an animation")
    p.add_argument("--recipe")
    p.add_argument("--profile", default="draft")
    p.add_argument("--backend", default=None)
    p.add_argument("--frame", type=int, default=1)
    p.add_argument("--frames", type=int, help="render N frames and encode")
    p.add_argument("--animation", action="store_true", help="render the whole frame range")
    p.add_argument("--out", default="out/cli")
    p.add_argument("--out-file", dest="out_file", help="rename the produced file")
    p.add_argument("--codec", default="mp4")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--samples", type=int)
    p.add_argument("--fps", type=float, default=24)
    p.set_defaults(fn=cmd_render)

    p = sub.add_parser("script", help="run a KARTIK command script file")
    p.add_argument("path", nargs="?")
    p.set_defaults(fn=cmd_script)

    p = sub.add_parser("batch", help="run a JSON batch from file or stdin")
    p.add_argument("path", nargs="?")
    p.set_defaults(fn=cmd_batch)

    p = sub.add_parser("demo", help="build, render and encode a short clip end to end")
    p.add_argument("recipe", nargs="?", default="product_turntable")
    p.add_argument("--profile", default="preview")
    p.add_argument("--backend", default=None)
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--fps", type=float, default=12)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=270)
    p.add_argument("--out", default="out/demo")
    p.add_argument("--out-file", dest="out_file")
    p.add_argument("--codec", default="mp4")
    p.add_argument("--name", default="demo")
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("serve", help="AI control API + web interface")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=int(os.environ.get("KAS_PORT", 8712)))
    p.add_argument("--token", default=os.environ.get("KAS_TOKEN"))
    p.add_argument("--daemon", action="store_true", help="start, print JSON, exit")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("stdio", help="JSON-lines server on stdin/stdout (Blender add-on)")
    p.set_defaults(fn=cmd_stdio)

    p = sub.add_parser("jobs", help="list background jobs")
    p.set_defaults(fn=cmd_jobs)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    opts = ap.parse_args(argv)
    try:
        return int(opts.fn(opts) or 0)
    except SystemExit as exc:   # _send signals failure this way; tests/imports want a code back
        return int(exc.code or 0)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
