# AI agent guide

How to drive KARTIK AI STUDIO as an agent. Everything here is real: the commands, the error shapes and
the numbers come from this build, and every transport is the same command bus.

## 0. Start by asking what exists

Never guess names. One call returns the whole surface:

```bash
curl -s localhost:8712/capabilities | python3 -m json.tool
```

```python
from kartik.studio import Studio
kas = Studio()
caps = kas.capabilities()          # commands, aliases, ops, catalogue, limits, backend state
```

`capabilities()` gives you:

| key | what it answers |
|---|---|
| `commands` | every `cmd` name accepted, with its argument types (66) |
| `aliases` | 85 alternate spellings (`object.create` → `object.add`, `scene.build` → `scene.recipe`) |
| `ops` | every name `scene.apply` accepts (31) |
| `op_aliases` | the 5 underscore spellings and what they resolve to (`object_add` → `add_object`) |
| `counts` | one number per vocabulary — `counts.ops` (26) is canonical, `counts.ops_callable` (31) is the full surface, `counts.op_aliases` (5) is the difference |
| `catalog.primitives` / `catalog.procedural_generators` | legal `primitive` values (16 / 14) |
| `catalog.materials` / `catalog.world_presets` | legal preset names (32 / 10) |
| `catalog.render_profiles` | `draft, preview, balanced, high, cinema` |
| `catalog.scene_recipes` | `product_turntable, material_study, sci_corridor, terrain_flyover, physics_drop` |
| `catalog.camera_moves`, `catalog.lenses`, `catalog.light_rigs`, `catalog.post_stages`, `catalog.video_codecs` | fixed vocabularies |

Read the counts from the document instead of hard-coding them: they are derived from the dispatcher,
and an agent that memorised "25 ops" would have concluded that `object_add` was illegal.
| `blender` | real Blender version, engines, devices, view transforms — or which libraries are stubbed |
| `native` | whether the C kernels loaded (`abi`, `functions`) |

`system.schema {"cmd": "render.still"}` returns the argument contract for one command.

## 1. Three ways in

**HTTP** (a running server, `./run.sh serve`):

```bash
curl -s localhost:8712/rpc -H 'content-type: application/json' -d '{
  "cmd": "scene.recipe", "args": {"name": "product_turntable"}}'
curl -s localhost:8712/rpc -d '{"cmd":"render.still","args":{"profile":"preview","frame":12}}'
```

**stdio** (no port, no permissions — the agent spawns the process):

```bash
./run.sh serve --stdio
{"cmd":"object.add","name":"hero","primitive":"torus","params":{"radius":1.0}}
{"cmd":"render.preview","args":{"width":320,"height":180}}
{"cmd":"quit"}
```

**Python** (in-process, no server):

```python
from kartik.studio import Studio
with Studio(name="brief-7", opts={"out": "/tmp/brief7"}) as kas:
    kas.build("sci_corridor")
    kas.call("light.rig", {"rig": "dramatic", "intensity": 1.2})
    kas.call("camera.move", {"camera": "camera", "move": "push_in", "to": "hero"})
    print(kas.still(profile="preview"))
```

`Studio.call` returns the unwrapped result and **raises** `KartikError` on failure; `Studio.send`
returns the wire dict (`{"ok": ..., "error": ...}`) like the transports do. Pick one and be consistent.

## 2. The DSL, when you would rather write lines

```text
scene.recipe product_turntable
object.add hero mesh cube size=1.5 location=0,0,1
material.set hero chrome
light.rig studio intensity=1.3
camera.frame hero
keyframe.set hero location frame=1 value=0,0,1
keyframe.set hero location frame=24 value=0,0,2
render still profile=preview out=/tmp/hero.png
```

Send it as `{"script": "..."}` or `{"commands": [...]}` to any transport — one round trip, one reply per
statement, `stop_on_error` honoured. Positional tokens bind to the command's declared argument order
(`object.add hero mesh cube size=1.5` is `name=hero kind=mesh primitive=cube`), `$name` expands
variables, and `render still` is accepted for `render.still`.

## 3. Reading failures

```json
{"ok": false, "id": "r7",
 "error": {"code": "validation_error",
           "message": "primitive='cube2' is not a known primitive",
           "detail": {"primitives": ["cone", "cube", "..."], "generators": ["..."]},
           "hint": "see system.capabilities -> catalog.primitives"}}
```

- `detail` names the legal values. `hint` names the recovery. Both are machine-readable.
- A bad command is **HTTP 200 with `ok: false`**. You never have to distinguish transport faults from
  product faults by status code alone (4xx/5xx mean the request never reached a command).
- `revision` on every reply tells you whether you are working on the scene you think you are.

Codes: `validation_error`, `unknown_object`, `unknown_command`, `backend_unavailable`,
`memory_budget_exceeded`, `job_cancelled`, `job_failed`, `native_extension_error`.

## 4. Long work: jobs, progress, cancellation

```python
job = kas.call("render.animation", {"profile": "high", "wait": False})   # returns {"id": "j-3", ...}
while True:
    st = kas.call("job.status", {"id": job["id"]})
    print(st["state"], st.get("frames_done"), "/", st.get("frames_total"))
    if st["state"] in ("done", "failed", "cancelled"):
        break
    if too_slow: kas.call("job.cancel", {"id": job["id"]})
result = kas.call("job.wait", {"id": job["id"], "timeout": 600})
```

Live progress also arrives on the event stream — `GET /events` (SSE) publishes `apply` (scene edits,
with `revision`/`objects`/`names`), `job.start`, `job.progress`, `job.done`, and `hello` on connect.
Read it with a deadline and a non-blocking `read1()`, never a bare `read()` that waits forever.

## 5. Staying inside the machine

```python
info = kas.doctor()                     # ready, engines, devices, measured throughput, warnings
plan = kas.call("stream.plan", {"profile": "cinema"})
```

Rules of thumb, all enforced by the product rather than suggested:

- Ask for a **profile**, not a sample count. `memory.plan` then decides resolution, tiles and chunking.
- `render.profile` values are `draft, preview, balanced, high, cinema`. There is no `final`.
- If `memory_budget_exceeded` appears, lower the profile or the resolution — do not retry the same call.
- Set `opts.out` (or `KARTIK_OUT`) so each session writes its own tree; otherwise outputs land in `./out`
  relative to the server's working directory, where another session can overwrite them.
- Textures: `stream.stats` shows what is resident. Pin only what a chunk needs; the cache spills to disk.

## 6. Editing safely

- `scene.get` is the document. Diff it, do not guess its contents.
- Batch edits go through `scene.apply` (one transaction, one undo step, all-or-nothing).
- `session.undo` / `session.redo` work across every transport. `session.history` shows what you did.
- `object.find` accepts a name or a fuzzy query and returns candidates; `object.get` returns one object.
- Unknown names are **not** silently created: `object.add` validates `primitive`, `object.set` rejects
  keys that are not attributes and lists the legal ones instead of no-oping.

## 7. Getting the artist's work into the document

`scene.capture` reads the **live** `.blend` (from inside Blender via the add-on, or from the `bpy` the
server owns) back into a `SceneSpec`: evaluated modifiers baked, lights, cameras, world, render
settings, and animation sampled to f-curves. The reply's `capture` block is the honesty contract — read
it before trusting the document:

```json
{"revision": 9, "objects": 72,
 "capture": {"objects": 72, "vertices": 50724, "triangles": 96642, "materials": 2,
             "animation": "baked (1 objects)", "frame_range": [1, 240],
             "frame_range_source": "animation (the scene timeline was not set)",
             "unsupported": [{"object": "fly_target", "reason": "constraints ['TRACK_TO'] are not re-expressed"}],
             "skipped": [], "validation": []}}
```

`scene.load {"path": "x.blend"}` refuses to run unless you add `open=true`, because opening a `.blend`
discards whatever the user has on screen.

## 8. Numbers you can quote

Measured on the reference container (4 vCPU, no GPU, `./run.sh doctor`):

- Cycles **0.7641 MPix/min** on CPU; the built-in preview **894.8 ms** for a 160×90 frame.
- `./run.sh demo` — `product_turntable`, 6 frames at 320×180 through **real Cycles**, encoded to
  `turn.mp4` (7689 bytes) with peak RSS **345 MB** in **20.4 s**, plus a `.json` sidecar describing it.
- Native C kernels (`./build.sh`) run the hot math about **20× faster** than numpy while agreeing to
  ~1e-7 relative error, verified per function in `tests/test_native.py`.
- Codecs available: `avi, exr_seq, h264, mkv, mov, mp4` (+ gif/webm depending on the build).

## 9. What is *not* here

- No GPU in this container (`devices: []`), so Cycles runs on CPU; the code path for OPTIX/CUDA exists
  and is used when `system.doctor` reports devices.
- EEVEE and Workbench need a GL context and are refused headless — use `backend: preview` for
  iteration and Cycles for quality.
- `post.tonemap(mode="filmic")` is an extended-Reinhard shoulder, **not** Blender's log-domain Filmic
  curve (which cannot be reproduced from the wheel). The Cycles path uses Blender's real transform, so
  a graded preview and a render differ slightly in the highlights by design — and the docstring says so.
- `video.probe` reports whether an external `ffmpeg` exists; encoding otherwise uses Blender's bundled
  LibAV. Either way the sidecar JSON is what `video.info` reads back, because Blender's image API cannot
  report frames/fps from an H.264 container.
