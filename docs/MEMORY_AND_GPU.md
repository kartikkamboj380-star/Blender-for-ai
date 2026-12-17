# Memory and GPU budgeting

Rendering the biggest frame a machine can survive is a scheduling problem, not a quality problem. KAS
solves it in one place — `kartik/memory.py` — so no caller has to hand-tune sample counts to avoid an
OOM kill.

## What is measured

`detect_machine()` returns a `MachineProfile`:

| field | meaning |
|---|---|
| `cores`, `threads` | logical CPUs, capped by affinity/cgroup quota where the kernel reports one |
| `ram_total_mb`, `ram_available_mb` | from the OS (`/proc/meminfo`), not from the caller's optimism |
| `cgroup_limit_mb` | container ceiling; the *effective* budget is `min(available, cgroup_limit)` |
| `gpu_memory_total_mb`, `gpus` | enumerated through `bpy` preferences; empty list means CPU-only |
| `is_wsl`, `cpu_flags`, `python`, `effective_ram_mb` | the facts that change the plan |

`system.machine` exposes it verbatim; `system.doctor` adds the measured throughput of each backend.

## The plan

```python
from kartik import memory as MEM
from kartik.presets import scene_recipe

budget = MEM.Budget()                                    # detect, then reserve a margin (default 15%)
plan = MEM.plan(scene_recipe("product_turntable"), budget)
```

`plan` is a dict an agent can read and the backend can execute:

```
engine 'cycles'  pixels 2073600  samples 96  resolution [1920, 1080]
tile_pixels 2073600  chunk_frames 32  denoise True  threads 2  persistent_data True
```

Every lever exists because a different failure mode needs a different fix:

- **`pixels` / `samples`** — the direct cost. A per-frame time target
  (`plan(spec, budget, target_seconds_per_frame=1.0)`) lowers samples and *forces* denoising, because a
  noisy denoised frame looks better than a clean frame that never finished.
- **`tile_pixels`** — a frame that will not fit is rendered in tiles, so peak memory stops scaling with
  resolution.
- **`chunk_frames`** — how many frames a single subprocess handles before restarting. 1 means "restart
  for every frame", which is how a leak or a bloated BVH is contained; 32 means "amortise the Blender
  start-up cost".
- **`threads`** — fewer threads, less per-thread sample buffer.
- **`persistent_data`** — keeps BVH/textures across frames: faster, but it holds memory hostage, so it is
  dropped when the envelope is tight.
- **`denoise`** — buying samples with compute is expensive; OIDN buys them with a second of CPU.

`blender_memory_args(plan, engine="cycles")` turns the plan into actual `bpy` settings:

```
render.threads_mode FIXED · render.threads 2 · render.tile_size 1440
cycles.use_persistent_data True · render.use_single_layer True
render.simplify_factor 1.0 · cycles.texture_limit 1024
```

`Budget` also keeps a **ledger** (`reserve(tag, mb, vram=0)`, `release(tag)`, `available_ram_mb()`,
`fits(mb)`, `snapshot()`), denominated in **megabytes**, with a 15 % margin by default. Over-subscribing
raises `MemoryBudgetError` naming the request, the budget and the levers:

```json
{"code": "memory_budget_exceeded",
 "message": "cannot reserve 5000MB for scene: only 72MB of the 100MB budget is free",
 "detail": {"requested_mb": 5000, "budget_mb": 100},
 "hint": "render smaller (render.profile / resolution), stream textures instead of pinning them, or release reservations"}
```

## Streaming instead of loading

`kartik/streaming.py` is an LRU asset cache that is aware of the same budget:

- `get(key, loader, kind=...)` returns a **context-managed** `AssetHandle`; `handle.release()` (or the
  `with` block) unpins it. Resident assets are not re-loaded — verified in `tests/test_budget.py`.
- `mip_chain(name, array, max_mip=4)` registers levels 0..4 as **contiguous copies**, so a low-res
  level does not keep the full-resolution base alive. Chains stop when a level can no longer be halved,
  not at an arbitrary element count.
- `required_mip(width, height, target_px)` (a static method) answers "which level is sharp enough for
  this output size", which is how a 4K texture costs ~nothing in a 640×360 preview.
- `trim_to(mb)`, `discard(kind=...)`, `stats` (hits, misses, peak) and `report()` make the cache
  inspectable; `disk_spill` compresses with zlib into `cache_dir`.
- `stream.plan` / `stream.stats` are the commands; `MemoryBudgetError` is the failure.

## GPU

Devices are enumerated through `bpy.context.preferences.addons["cycles"].preferences` — CPU plus any
OPTIX / CUDA / HIP / METAL devices Blender reports, with a *render* device test rather than trusting
what the enumerator lists (a device that enumerates but fails to render is worse than none).

On the reference container `system.doctor` reports `devices: []`: no GPU, Cycles on CPU, and the planner
consequently tiles and chunks aggressively. The GPU path is exercised only when a device actually renders,
and `render.device` ("auto" / "cpu" / "gpu") is honoured with an honest `backend_unavailable` error if the
request cannot be met.

`render.profile` also sets Cycles texture limits and simplification from the budget, so a 32 GB scene on an
8 GB box degrades in *visible quality* (texture resolution, indirect bounces) instead of dying.

## What is deliberately not done

- No optimistic allocation. If the plan says a frame will not fit, it is tiled, not attempted.
- No silent clamping of a bad request. `render.profile "final"` errors with the legal list rather than
  quietly becoming `cinema`.
- No pretending a stub is a GPU. `system.doctor` distinguishes "Blender is real", "Blender is loaded
  against stub libraries" and "no GPU", and the pipeline tells you which path it took.
