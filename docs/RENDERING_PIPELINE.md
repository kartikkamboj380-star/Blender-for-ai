# Rendering pipeline

`kartik/pipeline.py` is the orchestrator: it turns a `SceneSpec` plus a quality intent into files on disk
and an honest report about what it cost.

```
SceneSpec ─▶ profile ─▶ memory.plan ─▶ backend selection ─▶ frames (chunked)
                                                              │
                             post.process ◀── AOV passes ◀────┘
                                   │
                             video.encode ─▶ clip + sidecar JSON ─▶ RenderReport
```

## Profiles

Ask for one of these five; the numbers are what the shipped build uses:

| profile | engine | resolution | samples | adaptive threshold | notes |
|---|---|---|---|---|---|
| `preview` | built-in rasteriser | 640×360 | 16 | 0.05 | no GPU, no GL, seconds per frame |
| `draft` | Cycles | 1280×720 | 32 | 0.05 | continuity/blocking review |
| `balanced` | Cycles | 1920×1080 | 96 | 0.02 | the default production look |
| `high` | Cycles | 2560×1440 | 256 | 0.01 | 10 bounces |
| `cinema` | Cycles | 3840×2160 | 512 | 0.005 | 12 bounces, PNG master |

`render.profile` is the dial; the memory planner is allowed to lower everything else beneath it
(tiles, chunks, threads, persistent data) when the machine cannot hold the request. There is no `final`
profile — asking for one is an error that lists these five.

## Backends

| backend | what it is | when it wins |
|---|---|---|
| `blender` | the real thing: SceneSpec → `bpy` data-blocks → Cycles (or EEVEE/Workbench where a GL context exists) | quality, AOVs, the .blend audit trail |
| `preview` | numpy software rasteriser over the same triangles, the same GGX kernel, the same camera model | iteration speed, machines with no GPU/GL, and CI |

`Pipeline.select_backend()` decides, and the report says which one actually rendered — a preview is never
presented as a Cycles frame. `render.backend` overrides.

## Frames: chunking and memory

For an animation the pipeline renders in **chunks** (`memory.plan`'s `chunk_frames`). A chunk runs, its
buffers are released, and — when the plan calls for it — the next chunk runs in a fresh subprocess. That
is the containment strategy for the two ways long renders die: a leak that grows per frame, and a BVH
that outgrows RAM after a few hundred frames. Chunk boundaries are also where progress is published
(`/events`, `job.status`) and where cancellation is checked (`job.cancel`, `ESC` in the add-on).

Per-frame the backend can request AOV passes (combined, depth, normal, position, alpha, and crypto/ID where
the engine offers them). Those buffers are what `post.process(img, spec, passes=...)` consumes, so grading
can use real geometry information instead of guessing it from colour.

## Post: 13 stages, one declarative spec

`STAGES = denoise, bloom, tonemap, grade, lut, sharpen, vignette, grain, aberration, upscale, exposure,
saturation, contrast`

```python
kas.call("post.process", {"path": "out/f.png", "stages": [
    "denoise", {"stage": "bloom", "threshold": 0.85, "intensity": 0.4},
    {"stage": "grade", "saturation": 1.08, "contrast": 1.05},
    {"stage": "vignette", "strength": 0.35}, "grain"]})
```

Both spellings work — an ordered list of names or dicts, with parameters nested under the stage name or
given as a bare scalar for its primary knob (`"bloom": 0.4`). Unknown stages raise with the legal list;
bad parameters raise naming the stage's own signature. `grain` is deterministic per seed, so two frames of
the same shot agree. `vignette` falls off *outwards* from `radius` (the centre stays at full exposure).
`tonemap` accepts `aces, agx, filmic, reinhard, hable, standard, neutral, none`.

## Video

`kartik/video.py` encodes frame sequences with Blender's bundled LibAV (`encoder: blender_libav`) or an
external `ffmpeg` when one is present (`video.probe` reports which).

- `collect_frames(dir)` sorts **numerically** — `0001, 0002, 0003, 0010`, not lexical order, which would
  otherwise reorder frame 10 before frame 2.
- Codecs advertised by the catalogue: `avi, exr_seq, h264, mkv, mov, mp4` (+ `gif`, `webm`, `png_seq`
  depending on the build); `video.probe` lists what this machine can actually write.
- Blender appends frame ranges to movie paths (`turn` → `turn0001-0006.mp4`). `_locate_output` renames the
  result to the path the caller was promised and **takes the sidecar with it**, so a clip never ends up
  with metadata that describes a file that no longer exists.
- Every clip writes `<name>.<ext>.json`: frames, fps, seconds, resolution, bytes, encoder, codec, bitrate,
  and the source sequence manifest. `video.info` reads that sidecar first — Blender's image API reports
  `frames = 0` for an H.264 container, so without it "how long is this clip" would be unanswerable.
- Missing input paths raise `ValidationError` naming the file, not a raw `FileNotFoundError`.

## The report

`RenderReport.to_dict()` is what `render.still` / `render.animation` return:

```
paths / still / video        where the files are
job: resolution, samples, profile, backend, engine, frames, fps, seconds
peak_rss_mb                  measured high-water RAM (this is how the budget claims are checkable)
passes                       AOV buffers written
warnings                     degraded paths, skipped features, "GL engine refused", ...
```

`out/kas_calibration.json` stores measured throughput (frames/second per profile per backend on this
machine) so the next estimate is based on history rather than a guess.

## Verified end to end

`./run.sh demo` builds `product_turntable`, renders 6 frames at 320×180 through **real Cycles**, encodes
`turn.mp4` (7689 bytes) with a sidecar, and prints peak RSS (345 MB) and wall time (20.4 s) on the
reference container. `tests/test_pipeline.py` asserts the same shape on a smaller budget, and
`tests/test_video.py` asserts the sequencing, sidecar and error paths.
