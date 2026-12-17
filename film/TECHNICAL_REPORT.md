# *A Billionaire's Last Lap* — technical report

Sixty seconds of night motorsport, generated end-to-end by KARTIK AI STUDIO on a two-core,
GPU-less container: **26 shots, 1 440 frames, 1 280 × 720, Cycles CPU, no stock assets and no
licensed audio.** This document records how it was made, what the machine actually cost, and where
it fell short of the film that was intended.

---

## 1. The picture

Six hypercars run a 2.3 km closed-road circuit through a 1 053-tower city at 2 a.m. On the exit of
the long left at 732 m the Aventador loses traction at 232 km/h and finds the barrier. The film
follows the accident from four angles — cockpit, trackside, helicopter and crash-zoom — and then
lets the remaining five cars run to the line.

| | |
|---|---|
| Duration | 60.0 s (`1 440` frames at `24 fps`) |
| Shots | 26, ranging from 1.0 s (`X1_traction_loss` speed-ramp block) to 3.5 s |
| Resolution | 1 280 × 720, square pixels, Rec. 709 via AgX |
| Colour | view transform **AgX**, look **AgX – Medium High Contrast**, exposure **+1.85 EV** |
| Lenses | 20 / 24 / 28 / 35 / 40 / 50 / 85 / 100 / 105 / 135 / 200 mm, f/2–f/4 |
| Slow motion | frames 725–924 at 0.40× (the traction loss and the impact) |
| Route | 2 307.8 m: 6 corners, a 280 m tunnel, a 340 m bridge, finish at s = 2 090 m |
| Geometry | 1 053 towers, 78 rig lights, 6 cars (≈25 parts each), 3 helicopters, 1 drone, 2 chase rigs |

### Shot list

| # | Shot | Frames | Lens | Kind | What it carries |
|---|---|---|---|---|---|
| 1 | `A1_city_aerial` | 1–82 | 24 | aerial | Skyline establishing; the avenue and the field appear |
| 2 | `A2_avenue` | 83–145 | 28 | aerial | The field accelerates down the main straight |
| 3 | `A3_throttle` | 146–199 | 35 | drone | Grid start, six cars side by side |
| 4–9 | `C1…C6` | 200–454 | 105–200 | macro | Cockpit and wheel-detail block; gear changes, steering, brake ducts |
| 10 | `L1_wide` | 455–510 | 24 | roadlevel | Corner entry, three-car scrub |
| 11–13 | `L2…L4` | 511–655 | 20–50 | static/pai | Trackside passes at the hat |
| 14 | `B1_tele_pass` | 656–699 | 200 | chase | Long-lens side pass, background compression |
| 15 | `X1_traction_loss` | 700–763 | 40 | roadlevel | The snap — rear step-out begins |
| 16 | `X2_impact` | 764–833 | 85 | static | The barrier strike, 66 g |
| 17 | `X3_debris` | 834–894 | 24 | crash | Glass, bodywork, smoke |
| 18 | `X4_aftermath` | 895–941 | 28 | static | The car settles, hazard lights |
| 19–21 | `T1…T3` | 942–1114 | 24–50 | tunnel | Tunnel entry, interior strip lights, exit flare |
| 22–23 | `BR1…BR2` | 1115–1248 | 40–135 | bridge | The bridge run and the side-on crossing |
| 24 | `F1_finish_line` | 1249–1306 | 24 | static | Two-car finish |
| 25 | `F2_victory` | 1307–1357 | 28 | orbit | The winner's pass |
| 26 | `F3_crane_title` | 1358–1440 | 35 | crane | Crane rises into the skyline for the title |

---

## 2. Architecture

The film is not a Blender file with a script attached. It is a **document** that several backends
compile:

```
film/lastlap.py            authors the SceneSpec: city, cars, lights, 26 camera rigs, FX
   ├─ kartik/city.py       procedural night city, route, tunnel, bridge, streetlights, neon
   ├─ kartik/vehicles.py   6 car models, ~25 parts each, lamps, tyres with solved radii
   ├─ kartik/dynamics.py   longitudinal + lateral solve, gears, rpm, slip, the crash event
   ├─ kartik/aircraft.py   helicopter and drone flight paths, rotor discs, blade-pass rates
   └─ kartik/geometry.py    loft/extrude primitives used by all of the above
        ↓  SceneSpec (JSON-shaped, numpy arrays base64+zlib packed)
film/render_film.py        chronological renderer, resume by file existence, progress ledger
        ↓  kartik/studio.py → kartik/ai/commands.py → kartik/pipeline.py
kartik/backends/blender.py compile_scene(): objects, lights, cameras, materials → bpy + Cycles
        ↓
frames_raw/*.png → grade_existing() (kartik/post) → encode() (libx264 + AAC via ffmpeg, or
Blender's libav for silent video — see §5)
```

Because everything is derived from one spec, a look change is a *parameter* change: no manual
keyframing, no `.blend` surgery, and the whole picture can be re-derived from
`film/lastlap.py` plus the seed.

---

## 3. Story and physics calibration

The race is authored in **story time** and converted to frames by the solver, so the running order
is a decision but *how the car gets there* is arithmetic:

* `calibrate()` fits the timeline so the crash onset (story t = 28 s) lands where the barrier
  geometry allows.
* Impact: **frame 816, s = 732.0 m, 64.46 m/s (232 km/h), 66.2 g peak, lateral offset −10.7 m**,
  position `(710.19, −76.09, 0.05)`.
* Car 0: tunnel in f1063, out f1139, bridge f1183, finish f1327, top speed 319 km/h.
* The `FLAG` target of a f1300 finish is missed by 27 frames: the solver saturates at `v_hi = 95`
  m/s and cannot add the last 300 m of gap. Rather than fudge the timeline, the cut was re-planned
  around the solved arrival — `F1` covers f1249–1306 and `F2`/`F3` carry the aftermath.

### Framing gate

`film/check_framing.py` measures, per shot, subject screen occupancy, distance, and whether any
static geometry intrudes into the camera frustum — including an occlusion test, because a tower
standing in the carriageway passes every other check. The route's finish straight was split and
`FINISH_S` moved to 2 090 m as a direct result; `B1_tele_pass` uses a packed
`pack_cam(f, −78, −23, 1.05)` rig and `X1_traction_loss` was re-classified `roadlevel`.

**Current status: 26 shots, 0 geometric problems.** Representative numbers: `X2_impact` 0.67 of
frame at 48 m, `T1` 0.83 / 17 m, `T2` 0.75 / 11 m, `BR2` 1.00 / 19 m, `F1` 0.92 / 10 m,
`L1` 1.00 / 35 m. Every sight line is at least 17 m from a building.

Buildings are placed by `kartik/city.py` against a **footprint-vs-corridor** test, not a centre
test: a 60 m tower whose centre sits 40 m off the centreline still stands in the carriageway, which
is how an earlier pass rendered wall for the entire frame.

---

## 4. The night look, and the bugs that hid it

This is the part worth reading. The picture looked wrong for a long time — flat, milky, "cardboard
boxes with a few big lights" — and every diagnosis of *the light rig* was correct about the
symptom and wrong about the cause. Four of the causes were in the material compiler, and all four
were silent:

1. **`MaterialSpec.from_dict` destroyed the texture kind.** The list→dict normaliser was written as
   `{t.pop("slot", t.pop("kind")): t}`. `dict.pop()` evaluates its *default argument first*, so
   `t.pop("kind")` executed even when a slot was present. Every authored texture then arrived at
   `TextureSpec` with no kind and fell back to `perlin`. Window grids, brick kerbs, worley puddles
   and marble veining had never existed in any Cycles render.
2. **`_build_material` rejected `TextureSpec` objects.** It tested `isinstance(cfg, dict)` on what
   the scene model hands over — dataclass instances — and skipped all of them; it also read the
   generator name from `cfg["type"]`, a key that does not exist in this repository's documents.
3. **The slot loop never mentioned `emission`.** The loop ran over
   `("base_color", "roughness", "metallic", "bump", "normal", "opacity")`. Emissive masks could not
   be compiled at all, so a facade glowed as one flat panel and the only way to dim it was to dim
   the material — which is exactly the dead end the earlier photometry sweeps kept hitting.
4. **Textures assigned by hand stayed a list.** `vehicles._mat()` sets fields with `setattr`, which
   bypasses `__post_init__`, so `spec.textures` remained a *list* of records. Every consumer indexes
   a dict. This one hid the other three: fixing the compiler without fixing this changed nothing,
   because the data still never reached it.

All four failed the same way — quietly, with no exception, producing a render that looked like an
artistic choice. The repair is one function,
`kartik/scene.py::normalise_textures()`, called from `__post_init__`, from `_mat()`, and
defensively at compile time, so the dict-of-`TextureSpec` is now the *only* representation that can
exist after construction.

### The window grid

With the pipeline alive, the facade needed a lattice that survives an orbit. A stock Brick texture
is evaluated on the input vector's x/y pair, so on a tower it stripes down one pair of facades and
tiles the other pair. `kartik/backends/blender.py::_build_windows` therefore builds the pattern
from primitives:

* the horizontal axis is chosen **per shading point from the surface normal**, so every facade gets
  a grid running along the wall;
* `pane` and `floor` are **metres** and the document is metric, so a pane stays a pane whether the
  tower is 30 m or 240 m tall;
* a **White Noise hash of the cell index** decides which windows are lit — a real duty cycle
  (`duty=0.15` ≈ 15 % of panes on), scattered rather than striped;
* the brick's two colours alternate by storey, which is what makes warm and cool tenancies read as
  different apartments instead of one colour temperature;
* the mask multiplies **Emission Strength**, so `emission_strength` now means *the radiance of a
  lit pane*, and everything else is dark structure.

A portable numpy twin, `kartik/procedural.py::windows()`, produces the same pattern for the preview
backend and for texture baking, so a spec authored for Cycles looks like the same film at low cost.

### Photometry

`film/photometrics.py` holds the radiance table by *area weighting*, not by taste. The measurement
that started it: at `L = 34` the tower glass covered 11.97 M m² of emissive area, giving
4.07 × 10⁸ of light output against **74.6 for all the headlamps combined**. Total facade output was
6.5 × 10⁸. In other words the buildings were the key light, the fill, and the practicals, and the
78-light rig was decoration — which is precisely why a previous ablation ("hide every light object:
frame mean changes from 0.687 to 0.688") looked like a broken renderer. It was a broken compiler.

Final table (W/m²·sr equivalent, scaled by `TOWER_GLOW`):

| Material | Pane radiance | Duty | Facade class |
|---|---|---|---|
| `tower_glass` | 8.40 | 0.15 | dark glass office |
| `tower_stone` | 5.40 | 0.12 | occupied residential |
| `tower_dark` | 4.80 | 0.07 | the dim minority |
| `streetlamp_head` | 1 500 | — | HPS heads (648 verts) |
| `tunnel_strip` | 520 | — | 400 verts of tunnel lighting |
| `rooftop_beacon` | 700 | — | blinking aviation lights |
| `neon_cyan / magenta / amber` | 760 / 660 / 600 | — | signage |
| `headlamp_glow` | 14 000 | — | 224 verts, the brightest small thing on screen |

### Albedo decisions that were actually exposure decisions

* **Towers are dark and rough** (`metallic 0.10`, `roughness 0.34`), not mirror curtain wall. The
  earlier mirror version hoovered up every streetlamp and neon sign and turned the lower frame into
  white mush.
* **Wet asphalt is not a mirror.** The roughness texture used to map the whole carriageway down to
  ≈0.05, so the road reflected the entire skyline as one pale sheet. It now runs **0.16 (standing
  water) to 0.52 (damp aggregate)** with specular held at 0.38.
* **The kerb, not the road, was blowing the frames.** `film/probe_who_lights.py` settled it:
  painting the carriageway diffuse red moved the bottom half of `X2_impact` by `R − B = +0.006` —
  i.e. nothing — while `film/inventory.py` showed the barrier 6.0 m and the guardrail 8 m from a
  1.45 m camera. A road-level lens sees the kerb at grazing incidence and the guardrail at *nothing
  but* grazing incidence. `barrier_concrete` went `#3a3d42 → #15181c`; the guardrail's polished
  steel (`#7e858d`, roughness 0.42) became dark alloy at 0.58 with stronger anisotropy so the
  highlight smears along the rail instead of blooming into a white bar.
* **Exposure** is a single global knob (`+1.85 EV`) rather than per-shot, because
  `render.exposure` lives in the scene signature and changing it per shot would cost a re-ingest.

### The fifth defect: the picture resized itself

Eight hundred and forty-five frames in, a routine census of `frames_raw` found that **320 of them
were not 1280 × 720**: 640×360, 678×382, 806×454, 1152×648, 1267×713 — 26 distinct sizes across the
cut. Nothing had crashed, nothing had warned, and every frame had been written successfully.

The memory budget was trading resolution for headroom, twice over, on a 3.6 GB machine:

* `pipeline.run_job` asks `memory.plan()` what the frame costs, and when the plan prices fewer
  pixels than the job requested it converts that cap into a width and height *of its own* — per
  job, and the scene changes at every shot boundary, so the cap moved shot to shot;
* `backends/blender.render_settings_for` then derived a `resolution_percentage` from the same plan,
  so an opted-in caller was capped twice: 3840×2160 requested → 2189×1231 reported → **1632×918
  written**;
* and `render.still(budget=…)` forwarded a per-job budget into `RenderJob.budget`, where it sat
  unread: `run_job` consulted only the session budget, so the caller's 700 MB was ignored and the
  machine's whole RAM was planned against.

For a single preview this is a reasonable economy. For an animation it is fatal in three ways: no
encoder ingests a sequence of changing frame sizes; bloom radius, grain size and chromatic
aberration are all denominated in pixels, so mixed sizes grade as different films; and the look-dev
photometry in the table above was measured on 640×360 frames, meaning it described a picture that
was not the one being rendered.

The fix is a flag and an ordering rule. `RenderSettings.auto_resolution` defaults to **False**: a
memory plan may reduce samples, tiles, chunk size and persistent data freely — those are the levers
that cost time — but it may not move geometry unless the scene author says it may. An explicit
`resolution`/`percentage`/`width`/`height` in the overrides outranks the plan outright, and a budget
that is overruled now leaves a warning in the report naming the pixel count it wanted, the count it
was refused, the sample count it fell back to, and the budget in force. `tests/test_pipeline.py`
pins both directions: pinned geometry, and opt-in scaling that still works (a feature removal dressed
up as a fix is still a removal). 320 frames were deleted and the picture re-launched from 531; the
renderer resumes by file existence, so only the unusable work cost time again.

### The sixth problem, which was mine: one EV for the whole reel

With uniform frames on disk, the per-shot measurement finally meant something, and it contradicted
the aggregate numbers I had been steering by. Median display luminance across the cut:

| Shot | median | clipped (global grade) | after shot match |
|---|---|---|---|
| `L3_heli_tracking` | 0.16 | 0.8 % | +0.35 EV |
| `A1_city_aerial` | 0.19 | 3.4 % | +0.19 EV |
| `C2_bugatti_lights` | 0.21 | 1.2 % | +0.01 EV |
| `C6_jesko_wing` | 0.31 | 6.4 % | −0.57 EV |
| `X1_traction_loss` | 0.45 | — | −0.90 EV |
| `L1_launch_low` | 0.48 | — | −1.10 EV |
| `X2_impact` | 0.59 | **19.9 %** | −1.51 EV → **1.0 %** |
| `A3_field_orbit` | 0.66 | **24.8 %** | −1.67 EV → **0.0 %** |
| `C5_mclaren_canopy` | 0.67 | **22.1 %** | −1.67 EV → **0.0 %** |
| `C3_lambo_wheel` | 0.74 | **33.9 %** | −1.81 EV → **0.0 %** |

**2.2 stops between the darkest and brightest shot**, and the pattern is not noise: the aerials and
wides were correct, and every long-lens beauty pass was blown. One global `EXPOSURE 1.85` was being
asked to serve a 232 m helicopter wide and a 135 mm f/2 macro of a chrome exhaust at once. The
technical report previously listed "per-shot exposure instead of one global EV" as something *a
funded version would add* — it was not a luxury item, it was the reason the crash shot looked like a
white sheet, and the fix cost no render time at all.

`post.expose()` is the primitive that makes it possible: display-referred, `sRGB → linear →
×2**ev → linear → sRGB`, because `grade` (which scales channels around a pivot) cannot recover a
frame pinned at the ceiling and darkening it properly also crushes shadows that were already right.
`render_film.shot_exposures()` then reads every raw frame's median, takes the **median across the
shot** so a single fireball frame cannot move a whole shot's level, converts the gap to
`GRADE_TARGET_MEDIAN = 0.21` into stops, and clamps to [−2.2, +0.35]: post may correct an over-lit
pass, it may not invent two stops of light. The level is constant within a shot and never per frame,
because a moving level reads as breathing. `chain_id()` fingerprints the chain, the target and the
clamp next to the graded frames, so the cheap skip-if-mtime re-grade can no longer keep an old look
and splice it into the encode.

Radial chromatic aberration was also halved, 0.0016 → 0.0010: at this resolution the drone descent
came back with magenta blobs where headlamps met the denoiser — lens character that had become lens
damage.

### Measured result, at the pinned resolution

At 1280 × 720, 20 samples, `EXPOSURE 1.85`, per-shot matched:

| Frame | Shot | median | lower half | clipped |
|---|---|---|---|---|
| 41 | `A1_city_aerial` | 0.24 | 0.32 | 3.7 % |
| 268 | `C2_bugatti_lights` | 0.24 | 0.39 | 1.2 % |
| 592 | `L3_heli_tracking` | 0.22 | 0.21 | 1.2 % |
| 798 | `X2_impact` | 0.49 | 0.62 | 1.0 % |
| 172 | `A3_field_orbit` | 0.51 | 0.58 | 0.0 % |
| 312 | `C3_lambo_wheel` | 0.57 | 0.51 | 0.0 % |

The remaining spread is composition, not exposure: a frame *filled* by a lit car body has a higher
median than an aerial over a dark avenue, and pushing those shots down to 0.21 would crush the paint
rather than the night. The earlier 640 × 360 table is kept above as the record of what was measured
when it was measured, but it described frames the renderer no longer produces.

---

## 5. Render engineering

**The machine.** 2 vCPU, 3.9 GB RAM, no GPU, no GL context — so EEVEE is unavailable and
`doctor` reports Cycles/CPU. Disk 18 GB free. This is the constraint that defines everything else;
it is not worked around, it is budgeted.

**The cost model, measured.** Two numbers dominate and they are different animals:

* **Re-ingest ≈ 220 s.** Anything that changes the compiled document — a `hide_render`, a material,
  a render setting — forces Cycles to rebuild the BVH for 1 053 towers.
* **A frame ≈ 13.4 s** (median) once the document is stable. Samples barely matter: 4 spp and 48
  spp both measured 13.3 s at 1 280 × 720 with `max_duration = 4.0`, because Cycles stops on the
  time budget and the remainder is geometry sync and PNG write.

The first renderer grouped frames **by camera**, which paid the 220 s re-ingest 26 times —
1.6 h of the render spent doing nothing but rebuilding a BVH. Two fixes removed almost all of it:

1. **`SceneSpec.signature()` no longer includes `camera`.** Choosing which camera renders is a
   scene property, not a geometry edit. `kartik/backends/blender.py::_apply_camera` now points the
   scene at the requested camera per frame. (The `camera` argument of `render.still` was documented
   and then *never read* by `_render_job` — so asking for a different camera silently rendered
   whatever `spec.camera` happened to hold. That was the origin of the earlier note "per-call
   camera is a no-op".)
2. **The renderer walks frames chronologically and re-sends the scene only when the *visibility
   signature* changes.** The shot list was arranged so the cull-heavy macro block is contiguous, so
   the whole picture costs ~3 re-ingests instead of 26.

`render_animation` also stopped rebuilding on entry (`if signature != cached: build`), and
`_overrides()` no longer discards look parameters it was handed.

**Post.** One chain for every frame, with a per-shot level bolted on ahead of it:

```
expose(ev = shot_exposures()[frame], roll="none")   # linear-light level, constant within a shot
  → bloom (threshold 0.72, radius 14, intensity 0.30)
  → grade  (saturation 1.07, temperature −0.05, contrast 1.06, pivot 0.42, bleach 0.06,
            shadows [0.012, 0.016, 0.030], highlights [1.03, 1.00, 0.94])
  → vignette (0.30 / 0.72 / 0.7) → aberration (0.0010 radial) → sharpen (0.32 / 1.1)
  → grain (0.030, seeded by frame so it flickers like film instead of boiling)
```

Frames are graded from the raw PNGs at ~1.7 s each, so the entire look is downstream of the render
budget: the shot matching in §4 cost no samples at all. `chain_id()` writes a fingerprint of the
chain, the match target and the clamp beside the graded set; changing the grade discards the stale
frames instead of silently keeping them, because the mtime skip that makes re-grading cheap would
otherwise splice two looks into one encode.

**Budget, as actually paid.** The prediction was 1 440 × 13.4 s + 3 × 220 s ≈ 5.6 h. It was wrong in
both directions, and the shape of the error is the useful part:

* re-ingests are *per rendered block*, not per picture. Once the resolution bug forced 320 scattered
  frames to be deleted, the chronological walk re-entered ~17 separate shot blocks, so the cost was
  ~17 × 220 s ≈ 1.0 h of BVH rebuild rather than 3 × 220 s ≈ 11 min. Deleting work in a scattered
  pattern is expensive in exactly the way a render is cheap in: contiguous.
* measured steady state was **13.2–13.6 s/frame** at 720p for the first 800 frames, then dropped to
  **7.0 s** in the helicopter and telephoto passes (fewer objects survive the cull), so the mean the
  log printed — 15–25 s — is not frame cost; it is frame cost plus ingest cost plus, in the first
  version of the display, frames recorded before the restart. Wall-clock mtimes of
  `frames_raw/*.png` are the only honest throughput measurement in this project.
* grade ≈ 40 min for 1 440 frames, encode ≈ 20 min for three passes (master, delivery, preview).

Resume is by file existence: a killed process loses nothing already written, and
`film/billionaires_last_lap/progress.json` records per-frame seconds, camera and shot.

**Encode.** KAS's own docs say there is no `ffmpeg` binary in the target environment — and the
first `encode()` written here shelled out to one anyway, which would have failed at the last step
of a six-hour render. Encoders are now resolved in order: `ffmpeg` on PATH, else the static binary
shipped by the `imageio-ffmpeg` wheel (pip works where apt does not), else Blender's bundled libav.
Blender's libav was **verified writing the picture** — H.264 in MP4, 1280×720, no system ffmpeg —
but this build is **compiled without Audaspace**: `new_sound()` raises `Error: Blender compiled
without Audaspace support`, the VSE has nothing to mix down, and a Blender encode of the film is
necessarily silent. That exposed a second, worse bug: `video.encode_sequence(..., audio=…)` accepted
an audio path and dropped it on the floor in the libav branch — only the system-ffmpeg branch
honoured it — so the engine returned a *silent* MP4 with a success status. It now places the strip,
picks an audio codec against the live RNA enums, and warns loudly when either is impossible.

Bitrates are measured, not assumed. The grade adds 0.030 film grain over near-black, the most
expensive content H.264 knows: an unconstrained `-crf 17` pass came out at 38 Mbps, ≈285 MB for
60 s. So the archive master is `-crf 19 -maxrate 12M -bufsize 24M` (≈2.0 MB/s) and the delivery copy
`-crf 21 -maxrate 9M` (≈69 MB including the 192 kbit AAC track). `-pix_fmt yuv420p -profile:v high
-level 4.1 -movflags +faststart`, 24 fps, with the soundtrack muxed in the same pass — the
`-c:v copy` route in `audio.mux()` is kept for when only the mix changes.

---

## 6. Audio

Fully synthesised from the solved motion — see [`AUDIO_LICENSES.md`](AUDIO_LICENSES.md) for the
rights position and `kartik/audio.py` for the models. Stems: hero engine (firing-rate harmonics
from `rpm`/`gear`), five rival engines, tyre scrub from `slip`, wind from `v²`, the impact and
debris from the crash event, three helicopter blade-pass whumps, and a city bed.

Two defects were caught by the new tests rather than by listening:

* the Q-parameterised FFT bandpass **collapsed on a discrete frequency grid** — at Q = 4.5 near
  2.8 kHz on a 12 000-sample buffer, no bin landed on the peak and a ninth-power skirt reduced the
  entire tyre stem to `1e-34`; it is now a Lorentzian with a minimum noise bandwidth in hertz;
* `scrub` was being measured on the hero car, which never lost traction, so the squeal stem was
  silent — it now follows whichever car actually exceeded the friction limit.

---

## 7. Test suite and repository state

`293 passed in 198.80s`: the 270-test engine baseline plus 23 new tests in
`tests/test_textures.py` and `tests/test_audio.py` that pin the defects above — including
`test_signature_ignores_camera_but_not_visibility`, the regression guard for the 1.6 h of render time
recovered here. That run was made *after* the encode-path rewrite in §5 and the `_bandpass` fix in
§6, on the same machine while the picture was rendering, so the number includes both engine changes
rather than predating them. (The 198 s, against 154 s measured on an idle machine, is the render
competing for the same two cores — the suite is not slower, the box is busy.)

```
film/
  lastlap.py          the whole 60 s as one function: build(fx_frames, quality) -> (spec, ctx)
  render_film.py      renderer (--dailies/--chunk/--all/--only/--post/--encode/--audio auto)
  contacts.py         dailies from frames on disk; deliberately render-free, so it cannot steal
                      cores or RAM from a render in flight (contacts.py reads shots.json and PNGs)
  autofinish.py       wait for the picture, grade, encode, re-encode smaller if the master would be
                      too big to upload — the steps after the last frame need patience, not judgement
  tune_post.py        candidate grade chains measured against real rendered frames
  photometrics.py     the radiance table
  check_framing.py    the framing gate (26 shots, 0 problems)
  check_exposure.py   ablation renderer for look development
  lock_look.py        per-shot stop sweep
  probe_who_lights.py attribution probe (which object owns which pixels)
  inventory.py        what the camera is looking at, without rendering
  billionaires_last_lap/{plan,shots,progress,render_stats}.json, frames_raw/, frames/, out/
```

### Limitations, stated rather than hidden

* **No dialogue, no music.** The soundtrack is an effects bed only.
* **720p CPU Cycles.** A funded pass would render 4K EXR with AOVs (the backend already supports
  depth/normal/emission/AO passes) and composite, rather than grading 8-bit PNGs.
* **No `ffmpeg` binary exists in this environment and `apt` is blocked**, and the Blender that
  renders the film is **compiled without Audaspace** — measured, not assumed:
  `sequence_editor.sequences.new_sound()` raises `Error: Blender compiled without Audaspace support`.
  Blender's libav writes the video fine (verified: H.264 in MP4 at 1280×720 with no system ffmpeg) but
  *cannot* write this soundtrack, so the mux depends on the `imageio-ffmpeg` wheel. On a machine with
  neither, `encode()` still delivers a correct picture and says `"silent": true` rather than shipping
  a silent file as if it were finished.
* **The film is rate-limited by its own grade.** 0.030 film grain over near-black is the most
  expensive content H.264 has to represent; an unconstrained CRF 17 pass measured 38 Mbps ≈ 285 MB for
  60 s. The delivery copy trades ~2 Mbps of headroom for a file small enough to send, so the uploaded
  version is *not* bit-for-bit the master.
* **Score and dialogue are absent by design** (see §2 of `AUDIO_LICENSES.md` for the clearance table a
  licensed track would have to fill); the mix is diegetic only.
* **`clamp_direct = 8.0 / clamp_indirect = 4.0`** suppresses the fireball's hottest cores; without
  the clamp the headlamp and spark materials blow out the denoiser.
* **The solver saturates at `v_hi = 95 m/s`**, hence the 27-frame late finish in §3.
* **Denoiser behaviour**: at `f816`, `no_denoise` measured 0.584 against 0.688 with OIDN — on a
  flat wet surface the denoiser *adds* about 0.1 of mean luminance. Frames are rendered with it
  because the alternative is 4× the sample budget; a future pass should raise samples instead.
* **`"moon"` remains in the X-shot hide list** in `VIS_RULES`; if a crash shot needs the moon for a
  rim light, that entry is the first thing to revisit.
* A 12-frame-per-shot sample-count sweep was not run; `max_duration` is a uniform budget, which is
  why the long telephoto passes are the noisiest frames in the cut.

### What a funded version would add

Score and dialogue (see §2 of `AUDIO_LICENSES.md` for the clearance table), motion-blur-correct
shutter curves per shot, a real HDRI for the sky instead of a nearly-black world plus practicals,
10-bit EXR intermediates with a proper composite. Per-shot exposure is now matched *in post*
(§4), which is the cheap answer; baking a per-shot `film.exposure` into the render is still the right
one, because post cannot recover a channel already pinned at 255 — and on the pre-match frames
`A3_field_orbit`, `C3_lambo_wheel` and `C5_mclaren_canopy` had 20–34% of their pixels there.

---

## 8. Reproducing the film

```bash
./install.sh                                   # Blender bpy wheel + numpy + PIL, then:
./run.sh doctor                                # what is live on this machine (Cycles/CPU: yes)
pip install -r film/requirements.txt           # imageio-ffmpeg: the film's only extra dependency

.venv/bin/python film/check_framing.py         # the framing gate: 26 shots, 0 problems
.venv/bin/python film/render_film.py --dailies # one frame per shot + a contact sheet
.venv/bin/python film/render_film.py --all     # the picture (~5.6 h on 2 cores, resumable)
.venv/bin/python film/contacts.py --cell 288   # dailies from frames on disk, render-free
.venv/bin/python film/autofinish.py            # wait, grade, encode, self-size; unattended
.venv/bin/python film/render_film.py --post --encode --audio auto
.venv/bin/python -m pytest -q                  # the full suite
```
