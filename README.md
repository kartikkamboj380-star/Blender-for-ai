# KARTIK AI STUDIO

**An AI-first 3D creation, animation, simulation and photorealistic video production
engine, built on Blender.**

KARTIK AI STUDIO (KAS) is a complete control layer and production pipeline that lets an AI
agent drive every capability of Blender — modelling, procedural generation, PBR shading,
lighting, physics, animation, cinematic camera work, Cycles/EEVEE rendering, denoising and
4K video encoding — through typed APIs, structured commands and automation, with **no mouse
and no keyboard anywhere in the loop**.

It is designed around three hard constraints:

1. **AI-operable.** Every feature is reachable through a schema-described command API
   (`kartik.ai`), a Python API, a structured scene document, and a CLI. The agent can
   self-discover the whole surface with `kas.capabilities()`.
2. **Memory-frugal.** A budget manager, a streaming asset cache, chunked subprocess frame
   rendering and engine settings that adapt to the machine let it produce maximum quality
   inside a fixed RAM/VRAM envelope.
3. **Real, not a mockup.** Rendering is real Blender: Cycles through the `bpy` wheel, EEVEE/Workbench
   where a GL context exists. Geometry, materials and animation are compiled into genuine `.blend`
   files. Video is encoded with Blender's bundled libav (H.264/WebM/…) or external `ffmpeg`.
   Where an engine genuinely cannot run — EEVEE in a container with no GL context — the report says
   so and the built-in software backend takes over, rather than pretending. `./run.sh doctor` prints
   which of these paths are live, measured on your machine.

```
 kartik/                     KARTIK AI STUDIO Python package
   mathx.py                  linear algebra, colour science, easing kernels (numpy)
   scene.py                  the SceneSpec document: single source of truth (JSON/binary)
   geometry.py               procedural mesh generators + mesh operations + BVH
   procedural.py             noise/textures (Perlin, Worley, fbm, Voronoi, ramps, …)
   materials.py              PBR material graph -> Blender node trees
   lights.py                 photometric light rig + HDRI/IES helpers
   camera.py                 cinematic camera: lens, DOF, motion blur, tracking, framing
   animation.py              f-curves, drivers, camera paths, sequencer/timeline
   physics.py                deterministic rigid body, particles, cloth (pure-python core)
   memory.py                 RAM/VRAM budget, cgroup awareness, telemetry
   streaming.py              LRU asset streaming, mip/tile on-demand decode
   post.py                   denoise, bloom, ACES tonemap, grain, vignette, LUT
   video.py                  frame sequence -> MP4/WebM/GIF (Blender FFmpeg or external)
   pipeline.py               the production orchestrator (quality profiles, chunking)
   capture.py                live scene / .blend -> SceneSpec (the add-on's import path)
   presets.py, recipes.py    render profiles and the five built scene recipes
   ops.py                    the 31-name scene-operation vocabulary scene.apply executes
   backends/                 blender.py (Cycles/EEVEE), preview.py (built-in software)
   ai/                       commands.py, schema.py, server.py, dsl.py, session.py
   studio.py, cli.py         Python facade (Studio) and the `kas` command line
   bootstrap.py              headless bpy enablement, native kernel bridge
   native/                   C kernels (built by ./build.sh)
 addon/kartik_ai_studio/     Blender add-on: panel, capture, render, serve
 ui/index.html               dashboard served by the same process as the API
 scripts/bootstrap/          headless bpy enablement (stub libraries), install helpers
 scripts/make_docs.py        regenerates docs/COMMAND_REFERENCE.md from the dispatcher
 tests/                      pytest suite (unit + integration + real-render)
 docs/                       architecture, agent guide, command reference, tuning guides
 examples/                   five runnable end-to-end scripts (see Examples below)
```

## Examples

Five scripts, each of which actually renders (add `--cycles` where it is offered):

```bash
.venv/bin/python examples/01_agent_tour.py      # discovery, recipe build, DSL batch, error recovery, undo
.venv/bin/python examples/02_lookdev_grid.py    # 8 shaders on one subject, BRDF checked numerically
.venv/bin/python examples/03_cinematic_clip.py  # keyframed turntable -> MP4 through the budgeted pipeline
.venv/bin/python examples/04_memory_bounded.py  # what the RAM budget decides, and what it refuses
.venv/bin/python examples/05_capture_and_blend.py  # .blend -> document -> edit -> render -> .blend
```

## Quick start

```bash
./install.sh            # venv + bpy + native kernels + headless enablement
./build.sh              # compile C kernels, rebuild stubs if needed
./run.sh doctor         # verify Blender, devices, memory budget
./run.sh serve          # AI control API + web interface on :8712
./run.sh demo           # build, render and encode a short cinematic clip
```

Full documentation: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ·
[docs/AI_AGENT_GUIDE.md](docs/AI_AGENT_GUIDE.md) · [docs/COMMAND_REFERENCE.md](docs/COMMAND_REFERENCE.md) ·
[docs/MEMORY_AND_GPU.md](docs/MEMORY_AND_GPU.md) · [docs/RENDERING_PIPELINE.md](docs/RENDERING_PIPELINE.md)

## License

KARTIK AI STUDIO is free software, licensed under **GPL-2.0-or-later** — the same license as
Blender — so it may be linked with and derived from Blender sources. See [LICENSE](LICENSE),
[NOTICE](NOTICE) and [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).
