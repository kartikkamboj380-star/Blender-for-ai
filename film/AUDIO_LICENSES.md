# Audio licences — *A Billionaire's Last Lap*

**Status: no third-party audio is used in this film. Nothing here needs a licence, and nothing
here was sampled.**

That is a production decision, not an oversight, and it is recorded here so that anyone who later
adds a track to the picture knows exactly what they are replacing and what they would owe.

---

## 1. What the soundtrack actually is

Every sound in `film/billionaires_last_lap/out/lastlap_audio.wav` is generated at render time by
[`kartik/audio.py`](../kartik/audio.py) from data this repository already computed. There is no
sample library, no loop pack, no synthesis preset shipped from a third party, and no audio file in
the build inputs.

| Stem | Generated from | Method |
|---|---|---|
| `engine_hero` | `VehicleState.rpm`, `.gear`, `.throttle`, `.a` for car 0 | harmonic stack at the four-stroke firing rate `rpm/60 × cyl/2`, throttle-dependent spectral tilt, cycle-to-cycle phase flutter |
| `engine_rival_1…5` | the same traces for the other five cars | identical model, different cylinder count, level-dropped and panned |
| `scrub` | `VehicleState.slip`, `.v` of whichever car actually lost traction | band-shaped noise, centre frequency riding the slip angle, amplitude gated by the friction limit |
| `wind` | `\|VehicleState.v\|²` (dynamic pressure) | low-shelf noise, shelf opening with speed |
| `impact`, `debris` | the crash event the solver recorded — frame 816, 64.46 m/s, 66.2 g | noise transient + decaying resonator bank (metal modes, glass modes) + pitch-down sub |
| `heli_0…2` | rotor RPM of each helicopter in `kartik/aircraft.py` | broadband rotor noise amplitude-modulated at blade-pass rate (`rotor_hz × 4`) |
| `city_bed` | nothing — fixed procedural bed | freeway hiss, 46/92 Hz sub hum, a synthesised distant two-tone siren |

Because the audio is derived from the same solved arrays as the picture, it is in sync by
construction: the impact transient lands 8 ms after frame 816, which is the frame the collision
solver reported, and the gear shifts audible in the first act are the shifts `kartik/dynamics.py`
scheduled.

**Ownership.** The synthesis code is original to this repository (`kartik/audio.py`, added in the
film work on branch `arena/2a5f9d49-blender-for-ai`). Output of original code, driven by original
simulation data, is an original work — there is no upstream rights-holder to clear.

**Trademarks.** The stems are named after the cars' engines by *cylinder count and firing order
only* (`pagani_huayra` → V12, order 6). No manufacturer's recorded exhaust note was used, sampled,
analysed, or imitated from a recording, so no issue of a car maker's engine sound as a
trademark/mark arises. The names appear in the shot plan as descriptive shorthand for body shapes
generated procedurally in `kartik/vehicles.py`, which is a separate rights question covered by
`docs/THIRD_PARTY_NOTICES.md`.

---

## 2. If you license music instead

Should a commercial release want a scored bed under the last act, this is the exact accounting that
must be filled in. The table is deliberately structured as the clearance document, and
`encode()`/`audio.mux()` accept a replacement WAV without touching the picture.

| Field | Required entry |
|---|---|
| Track title / writer / publisher | |
| Source (production-library or direct) | |
| Licence type | sync + master use, term, territory (worldwide / per-region) |
| Media | web / short-form (≤ 2 min) — this film is 60 s |
| Fee and royalty basis | flat fee, or per-million-views royalty; quote invoice number |
| Collection societies | PRS/MCSA/PPL registration if broadcast is intended |
| Term and renewal date | |
| Proof of licence | invoice + licence PDF stored in `film/licences/` |
| Who approved | |

Rules applied to this project:

1. **No "free" loops from unverified sources.** A file with no stated licence is not public domain.
2. **No AI-generated music from a service whose terms restrict commercial output.** Terms of service
   for those services change; a film that outlives the terms is a liability.
3. **One stem per source, kept.** The procedural stems are written separately to
   `film/billionaires_last_lap/out/stems/` so a licensed track can be dropped in under
   `engine_hero`/`city_bed` without re-rendering the picture.

---

## 3. Reproducing the soundtrack

```bash
# synthesise from the solved physics (≈25 s of CPU, no network, no assets)
.venv/bin/python film/render_film.py --audio auto

# mux an existing or licensed WAV under the graded picture instead
.venv/bin/python film/render_film.py --post --encode --audio path/to/track.wav
```

`audio.mux()` copies the video stream (`-c:v copy`), so a licence change never costs a re-render —
one swap of the audio track inside an existing MP4, seconds instead of hours.

Two environment facts belong in the record here, because they decide *how* the soundtrack can reach
the picture. There is no `ffmpeg` binary on the machine this film was mixed on and `apt` is blocked;
and the Blender used as render backend is **compiled without Audaspace**, so `new_sound()` raises and
the VSE cannot carry a WAV at any sample rate. Blender's bundled libav encodes video perfectly well —
that path is verified, H.264 in MP4 — it simply has no way to include this mix. So the mux is done by
a real encoder: `ffmpeg` from PATH if present, otherwise the static binary the `imageio-ffmpeg` wheel
installs (`pip install -r film/requirements.txt`). Where neither exists, `mux()` returns a dict
explaining that the WAV must ship alongside the video, instead of failing with a bare
`FileNotFoundError` or quietly producing a silent deliverable.

---

## 4. Silence, honestly stated

The film has **no dialogue and no music**. A 60-second silent-film-style cut with a fully
synthesised effects bed was the achievable scope on a two-core, GPU-less container with no paid
asset budget, and the constraint is documented rather than hidden. See
[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) §7 for what a funded version would add.
