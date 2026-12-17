# Architecture

KARTIK AI STUDIO (KAS) is a control layer and production pipeline around Blender. One document
describes a production; one command bus mutates it; one pipeline turns it into pixels and video. The
design follows from a single requirement: **an AI agent must be able to operate the whole thing
without a mouse, a keyboard, or a human reading logs.**

```
                 ┌──────────────────────────────────────────────┐
   agents ──────▶│                 kartik.ai                    │  humans ──────▶ ui/index.html
                 │  commands · schema · dsl · session · server  │
                 └───────────────┬──────────────────────────────┘
                                 │  one command bus, four transports
                                 ▼
                        ┌─────────────────┐        ┌────────────────────┐
                        │  kartik.studio  │◀──────▶│  kartik.cli        │
                        │  Python facade  │        │  ./run.sh / kas    │
                        └────────┬────────┘        └────────────────────┘
                                 │
                                 ▼
        ┌────────────────────────────────────────────────────────────┐
        │              SceneSpec  (kartik/scene.py)                  │  the single source of
        │  objects · materials · world · camera · render · memory    │  truth: JSON, versioned,
        │  f-curves · physics · collections     (kartik/*.py)        │  signed, undoable
        └───────┬───────────────────────┬──────────────────┬─────────┘
                ▼                       ▼                  ▼
      ┌───────────────────┐   ┌──────────────────┐  ┌──────────────────┐
      │ backends/blender  │   │ backends/preview │  │  kartik.capture  │
      │ real Cycles/EEVEE │   │ numpy rasteriser │  │  .blend → spec   │
      │ via the bpy wheel │   │ (no GL needed)   │  │  (the inverse)   │
      └─────────┬─────────┘   └────────┬─────────┘  └──────────────────┘
                └──────────┬───────────┘
                           ▼
              ┌────────────────────────┐   ┌──────────────────────────┐
              │ kartik/pipeline.py     │──▶│ post.py · video.py       │
              │ budget, chunks, AOVs   │   │ grading, denoise, MP4    │
              └────────────────────────┘   └──────────────────────────┘
                           ▲
              ┌────────────┴─────────────┐
              │ memory.py · streaming.py │  the budget planner and the asset cache
              │ native/ (C kernels)      │  the accelerated math, bit-identical to numpy
              └──────────────────────────┘
```

## The document layer

`kartik/scene.py` defines `SceneSpec` and its sub-specs (`ObjectSpec`, `MaterialSpec`, `MeshSpec`,
`FCurveSpec`, `WorldSpec`, `RenderSpec`-shaped dict, `ShotSpec`, `PipelineSpec`). Everything else reads
or writes it, which buys four things:

1. **Transport.** `to_json` / `from_json` / `to_bytes` / `from_bytes` (`.ksn1`: a gzipped bundle), and
   large numeric fields use a compact transport form (`{"__ndarray__": base64(zlib), "dtype", "shape"}`)
   so a million-triangle scene survives a network hop. `SceneSpec.from_dict` decodes it; hand-written
   plain arrays are accepted too.
2. **Identity.** `SceneSpec.signature()` is a content hash. The Blender backend recompiles only when it
   changes, so an agent can issue a hundred edits and the expensive work happens once.
3. **Determinism.** A frame is a pure function of the document plus the profile: same JSON, same pixels.
4. **Reversibility.** Every mutation is pushed onto a gzip-compressed undo stack with a byte ceiling
   (`kartik/ai/session.py`), and `revision` increments so a client can tell whether it is stale.

Validation is deliberately *tolerant on read, strict on write*: `from_dict` accepts aliases, missing
fields, degrees or radians, hex or name colours, and stamps what it normalised so a second pass is a
no-op. `validate(strict=...)` is what reports problems to the user. The idempotency marker matters:
`ObjectSpec.from_dict` normalises on load *and* the backend normalises again at render time, so
without the stamp every round-trip converted sRGB→linear and degrees→radians twice, darkening scenes.

## Geometry, look-dev and motion

- `geometry.py` — 16 parametric primitives plus 14 procedural generators (terrain, bolt, gear, pipe,
  springs, uv sphere variants, …), mesh ops (bevel-ish chamfer, subdivide, solidify, boolean-lite,
  mirror), BVH for ray tests, and `make_primitive(name, params)` which both backends call, so a
  preview and a Cycles render agree on the polygon soup.
- `procedural.py` — Perlin, simplex-ish gradients, Worley/Voronoi, fbm, ramps, brick/checker/wave,
  heightfield sampling. The C kernels in `native/kartik_kernels.c` accelerate the hot ones and are
  required to be **bit-identical** to the numpy reference (asserted in `tests/test_native.py` to
  ~1e-7 relative), so acceleration never changes the picture.
- `materials.py` — a material graph that compiles to real Blender node trees: Principled inputs,
  procedural texture slots, bump, coat, transmission, subsurface, anisotropy, emission, and 32 presets.
  `ggx()` is the shading kernel the preview uses; its NDF denominator is clamped so a polished surface
  keeps its specular peak instead of truncating it.
- `lights.py` — photometric authoring: lumens→watts per emitter type, Kelvin→blackbody colour, and
  **canonical storage in radians** (`angle_units: "rad"`). Rigs: studio, three-point, daylight, night,
  sun-and-sky, product, dramatic. Both backends read the canonical values, and
  `tests/test_lights.py` pins the conversions because a double conversion here shrinks a spot cone by
  a factor of 57.3 and turns a sun's soft-shadow angle into a hard one.
- `camera.py` — lens/sensor geometry (`fov_x = 2·atan(sensor/2·focal)`), DOF (f-stop→radius),
  framing, tracking, and 15 named camera moves (orbit, crane, dolly, whip, handheld, dutch reveal, …). `project_points` honours `matrix_world`, which is what
  lets an agent ask "where on screen is this object".
- `animation.py` / `physics.py` — f-curves with named easings, camera paths that keep framing through an
  arc, and a deterministic rigid-body/particles solver (pure-python core, seeded), so a simulation is
  reproducible from the document alone.

## Two render backends

`kartik/backends/base.py` defines the contract; the pipeline does not care which one answered.

**`backends/blender.py`** is the maximum-quality path: it compiles the `SceneSpec` into real
data-blocks (`bpy`) and renders with Cycles. It is idempotent and signature-driven, reuses
`bpy.context.scene` rather than creating scenes (in background mode `window.scene` is the only
supported way to switch scenes, and reusing avoids a whole class of context-override bugs), and writes
a genuine `.blend` so the production is auditable in Blender itself. AOV passes (depth, normal,
position, alpha) come out as extra buffers for `post.process`.

GL engines (`BLENDER_WORKBENCH`, `BLENDER_EEVEE_NEXT`) are **refused** unless a GL context was verified:
headless containers without GLX make Blender call `exit()`, killing the process with no traceback. That
is why `"preview"` in this product means the built-in rasteriser, never a GL engine.

**`backends/preview.py`** is a numpy software rasteriser: BVH-free tiled scanline shading of the same
triangles with the same `ggx` kernel, the same lights and the same camera model. It exists because a
look-dev loop has to iterate in *seconds* on a machine with no GPU and no display, and because the
product must still do something honest when Blender is absent. It is not a mock: it ray-primitives,
shades, and writes real PNGs.

`out/kas_calibration.json` records measured throughput for each backend on the current machine, so
"how long will this take" is answered from history rather than guesswork.

## The budget layer

`memory.py` builds a `MachineProfile` (cores, RAM, cgroup limits, GPUs, WSL detection, CPU flags),
and `plan(spec, budget)` turns a scene plus an envelope into concrete render settings: sample count,
resolution, tile size, chunk length, denoise, thread count, persistent data. Smaller budget ⇒ fewer
pixels and samples; a tight per-frame deadline lowers samples and forces denoising.
`blender_memory_args(plan)` translates that into `bpy` settings (tile rendering, simplification,
texture limits, OIDN). `streaming.py` is the LRU asset cache: mip chains, tile-on-demand decode, zlib
disk spill, pin/release, and a `MemoryBudgetError` that names the levers when a frame will not fit.

## The AI layer

`kartik/ai/` is the part that makes this agent-operable rather than merely scriptable:

- `commands.py` — 66 commands (plus 85 alias spellings), each with an argument description an agent
  can read; `script`-mode verbs `build`, `capture`, `animate`, `encode` resolve through the same table
  (`system.schema` / `system.capabilities`). One request → one reply. Failures answer `ok: false` with
  `code`, `message`, `detail` (the legal values) and `hint` (the recovery), and are *never* exceptions
  on the wire.
- `session.py` — session store, undo/redo, telemetry, event recording, job registry (`wait: false`
  returns a job handle; `job.status` / `job.wait` / `job.cancel` drive it).
- `dsl.py` — the line-oriented scripting surface (`object.add hero mesh cube size=1.5`,
  `let n = 3`, `render still`), positional and keyword arguments, batch `script.run`.
- `server.py` — `HttpServer` (`POST /rpc`, `GET /events` SSE, `GET /capabilities`, sandboxed
  `GET /file`, and the dashboard at `/`), `StdioServer` (one JSON object per line, for agents that
  spawn the process instead of a port), `EventBus` for live progress.
- `schema.py` — the self-describing catalogue: primitives, generators, presets, profiles, ops, limits.

`ui/index.html` is a human dashboard over the same API — no separate code path, so what a person sees
and what an agent does cannot diverge. `addon/kartik_ai_studio/` is the Blender add-on: it captures the
open `.blend` into a document, renders through the same budgeted pipeline as a cancellable modal job,
and can start the control API *inside* the running Blender so an external agent drives the file on
screen.

## Why the layers are allowed to touch

`kartik/*` never imports `bpy` at module scope — it goes through `kartik/bootstrap.py`, which imports
the real wheel, or (in containers missing X/OpenGL libraries) pre-loads generated stub `.so`s with
`RTLD_GLOBAL` so the loader is satisfied without ever calling into them (`scripts/bootstrap/make_stub_libs.py`).
That is the only reason Cycles works headless in a container at all, and it is why `system.doctor`
exists: it tells the caller honestly what is real and what is stubbed.
