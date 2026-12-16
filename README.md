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
3. **Real, not a mockup.** Rendering is real Blender Cycles/EEVEE. Geometry, materials and
   animation are compiled into genuine `.blend` files. Video is encoded with Blender's
   bundled FFmpeg (H.264) or OpenEXR/PNG sequences.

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
   backends/                 blender.py (Cycles/EEVEE), preview.py (built-in software)
   ai/                       commands.py, schema.py, server.py, dsl.py, session.py
   ui/                       custom web interface + Blender add-on
   native/                   C kernels (built by ./build.sh)
 scripts/bootstrap/          headless bpy enablement (stub libraries), install helpers
 tests/                      pytest suite (unit + integration + real-render)
 docs/                       architecture, API, command reference, tuning guide
 examples/                   runnable scene recipes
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
