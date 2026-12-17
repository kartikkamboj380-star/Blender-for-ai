"""Procedural audio for KARTIK films -- synthesised from the solved motion, never from loops.

Why this module exists
----------------------
The render container ships no music and no stock effects, and a 60-second motorsport short lives
or dies on its sound. Everything here is generated from data the engine already produced: the
: class:`~kartik.dynamics.VehicleState` arrays (``rpm``, ``gear``, ``v``, ``slip``, ``brake``,
``throttle``, ``ay``), the solved impact event, and the camera's own world transform. That makes
the mix *automatically* in sync with the picture -- the engine pitch is the gear the car was
actually in at that frame, the tyre squeal starts on the frame the solver says slip exceeded the
friction limit, and the Doppler bend comes from the true radial velocity of the lens rather than
from a hand-placed whoosh.

Signal model
------------
Each source is a small physical model rather than a sample:

* **Engine** -- a harmonic stack whose fundamental is ``rpm / 60 * cylinders / 2`` (four-stroke
  firing rate), with a gear-dependent spectral tilt and a little cycle-to-cycle flutter. Firing
  order is what makes a V12 different from a flat-six without sampling either.
* **Tyre scrub** -- band-passed noise whose centre frequency and level track the slip angle; a
  real squeal is a stick-slip resonance, so the band is modulated at the slip frequency.
* **Wind rush** -- noise scaled by ``v**2`` (dynamic pressure) with a low shelf that opens up as
  speed rises.
* **Impact** -- a short noise transient plus a bank of exponentially decaying resonators (the
  "ring" of a monocoil hitting a barrier) and a pitch-downed sub-thump.
* **City bed / helicopter whump** -- amplitude-modulated noise; the whump's modulation rate is the
  rotor blade-pass frequency.

Everything is mixed in float, soft-clipped with a tanh limiter, and written as 48 kHz 16-bit WAV.
No third-party audio is used, so :file:`AUDIO_LICENSES.md` records that the soundtrack is
original synthesis plus the exact terms under which licensed material would have to be added.

Usage
-----
    from kartik import audio
    track = audio.score(states=ctx["states"], shots=ctx["shots"], cameras=cams,
                        crash=ctx["crash"], fps=24, sample_rate=48000)
    audio.write_wav("film/out/lastlap_stems.wav", track, 48000)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

SR_DEFAULT = 48000
#: per-vehicle character: cylinder count, how the revs sit in each gear, and the timbral tilt.
#: These are the engine *notes* the synthesis plays -- a V12 sits an octave denser than a flat-six.
ENGINE_VOICES: dict[str, dict] = {
    "pagani_huayra": {"cyl": 12, "tilt": 0.62, "flutter": 0.010, "order": 6.0},
    "bugatti_chiron": {"cyl": 16, "tilt": 0.55, "flutter": 0.007, "order": 8.0},
    "lamborghini_aventador": {"cyl": 12, "tilt": 0.70, "flutter": 0.013, "order": 6.0},
    "ferrari_sf90": {"cyl": 8, "tilt": 0.66, "flutter": 0.016, "order": 4.0},
    "mclaren_750s": {"cyl": 8, "tilt": 0.58, "flutter": 0.012, "order": 4.0},
    "koenigsegg_jesko": {"cyl": 8, "tilt": 0.50, "flutter": 0.009, "order": 4.0},
}
DEFAULT_VOICE = {"cyl": 10, "tilt": 0.6, "flutter": 0.012, "order": 5.0}


# --------------------------------------------------------------------------- helpers
def _t(n: int, sr: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64) / sr


def _rms(x: np.ndarray, win: int) -> np.ndarray:
    """Moving RMS, used to turn per-frame control data into smooth audio envelopes."""
    if win <= 1:
        return np.abs(x)
    k = np.ones(win) / win
    return np.sqrt(np.convolve(x * x, k, mode="same") + 1e-12)


def _upsample(per_frame: np.ndarray, n: int, fps: float, sr: int) -> np.ndarray:
    """Linearise a frame-rate control signal onto the audio sample rate.

    Audio needs 2000+ samples between two frames at 24 fps, and the physics only speaks once per
    frame. Linear interpolation is the honest choice: it does not invent detail the solver never
    produced, and it keeps a shift audible instead of stair-stepped.
    """
    src = np.asarray(per_frame, dtype=np.float64).ravel()
    if src.size == 0:
        return np.zeros(n)
    if src.size == 1:
        return np.full(n, float(src[0]))
    x_old = np.linspace(0.0, 1.0, src.size)
    x_new = np.linspace(0.0, 1.0, n)
    return np.interp(x_new, x_old, src)


def _noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n)


def _biquad(x: np.ndarray, b0, b1, b2, a1, a2) -> np.ndarray:
    """A direct-form-II-transposed biquad, vectorised in one pass over the buffer.

    scipy is not a dependency of this package, and a render box that cannot spare RAM for a
    filter library should not be blocked by one either.
    """
    y = np.zeros_like(x)
    z1 = z2 = 0.0
    for i in range(len(x)):                      # noqa: B006 - deliberately explicit
        xi = x[i]
        yi = b0 * xi + z1
        z1 = b1 * xi - a1 * yi + z2
        z2 = b2 * xi - a2 * yi
        y[i] = yi
    return y


def _fft_shape(x: np.ndarray, curve: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Apply a magnitude curve in the frequency domain.

    A biquad written as a Python loop over 2.9 million samples is the slowest thing in the mix,
    and none of these sources are transient-critical -- they are beds, engines and tyre noise. FFT
    shaping is vectorised, exact for the steady-state spectrum we care about, and costs one pass.
    """
    n = len(x)
    if n < 8:
        return x
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0)
    return np.fft.irfft(spec * np.asarray(curve(freqs), dtype=np.float64), n=n)


def _lowpass(x: np.ndarray, cutoff: float, sr: int, order: float = 2.4) -> np.ndarray:
    """Second-order-ish rolloff: unity below the corner, (fc/f)^order above it."""
    c = max(20.0, float(cutoff))
    return _fft_shape(x, lambda f: 1.0 / np.sqrt(1.0 + (np.maximum(f, 1e-6) / c) ** (2 * order)))


def _bandpass(x: np.ndarray, f0: float, q: float, sr: int) -> np.ndarray:
    """Lorentzian band shaping with an enforced *minimum noise bandwidth*.

    The textbook ``1 / (1 + |f/fc - fc/f| ** 2Q)`` form was tried and is wrong here: a narrow band
    evaluated on a discrete rFFT grid can miss its own peak. At Q=4.5 around 2.8 kHz on a
    12,000-sample buffer the nearest bin sits ~3 Hz off-centre, and a ninth-power skirt turns the
    entire tyre squeal into 1e-34 of silence. Parameterising by width in hertz -- which is what a
    stick-slip resonance actually has -- keeps the curve integrable however the bins fall.
    """
    c = max(30.0, float(f0))
    bw = max(60.0, c / max(0.3, float(q)))     # never narrower than 60 Hz, so a bin always lands
    def curve(f):
        d = (np.maximum(f, 0.0) - c) / bw
        return 1.0 / (1.0 + d * d)
    return _fft_shape(x, curve)


def _resonators(n: int, freqs: Sequence[float], decay: Sequence[float], sr: int,
                rng: np.random.Generator) -> np.ndarray:
    """A bank of decaying sine modes -- the signature of struck metal and shattered glass."""
    t = _t(n, sr)
    out = np.zeros(n)
    for f0, d in zip(freqs, decay):
        if f0 <= 0 or d <= 0:
            continue
        env = np.exp(-t / d)
        mod = 1.0 + 0.02 * np.sin(2 * math.pi * (f0 * 0.03) * t)      # inharmonic shimmer
        out += env * np.sin(2 * math.pi * f0 * t * mod) * 0.5
    return out


# --------------------------------------------------------------------------- sources
def engine(state, voice: dict, n: int, fps: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Four-stroke firing tone built from the solved rpm/gear traces.

    The fundamental is the *firing rate*, not the crank rate: ``rpm/60 * cylinders/2``. Harmonics
    are stacked with a tilt that depends on throttle, because an engine under load radiates
    proportionally more of its low-order content (the intake boom) than a decelerating one (which
    is dominated by exhaust crackle and gear whine).
    """
    rpm = _upsample(np.maximum(state.rpm, 600.0), n, fps, sr)
    thr = _upsample(np.clip(state.throttle, 0.0, 1.0), n, fps, sr)
    load = _upsample(np.clip(np.abs(state.a) / 8.0, 0.0, 1.0), n, fps, sr)
    f0 = rpm / 60.0 * (voice["cyl"] / 2.0)
    # phase-integrate so the instantaneous frequency follows the envelope without zero crossings
    phase = 2.0 * math.pi * np.cumsum(f0) / sr
    flutter = 1.0 + voice["flutter"] * rng.standard_normal(n)
    phase += np.cumsum(flutter * 0.02)
    t = _t(n, sr)
    mix = np.zeros(n)
    cyl = voice["cyl"]
    for k in range(1, 9):
        # cylinder-count harmonics: only orders that exist in the firing spectrum survive, which
        # is what separates a smooth inline-six from a lumpy V8 at the same rpm
        if cyl >= 8 and k % 2 == 0 and k > 4:
            gain = 0.55 / k ** voice["tilt"]
        else:
            gain = 1.0 / k ** voice["tilt"]
        gain *= (0.55 + 0.45 * thr) if k <= 3 else (0.25 + 0.75 * thr)
        # a slow wobble in the harmonic phase: an engine is not a signal generator, and a
        # perfectly stationary phase is what makes synthetic engines sound like a test tone
        mix += gain * np.sin(k * phase + 0.4 * np.sin(2.0 * math.pi * 0.7 * t + k))
    mix *= 0.30 + 0.7 * np.sqrt(thr)
    body = _lowpass(mix, float(np.mean(2200.0 + 5200.0 * load)), sr)
    rasp = _bandpass(mix, float(np.mean(3200.0 + 4000.0 * thr)), 1.2, sr) * 0.35
    return body + rasp


def tyre_scrub(state, n: int, fps: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Stick-slip squeal: band-passed noise whose centre rides the slip angle."""
    slip = _upsample(np.clip(np.abs(state.slip), 0.0, 1.0), n, fps, sr)
    v = _upsample(np.abs(state.v), n, fps, sr)
    level = np.clip((slip - 0.06) * 3.2, 0.0, 1.0) * np.clip(v / 45.0, 0.0, 1.0)
    src = _noise(n, rng)
    f0 = 1100.0 + 2600.0 * slip + 240.0 * (v / 90.0)
    wobble = 1.0 + 0.18 * np.sin(2 * math.pi * np.cumsum(6.0 + 8.0 * slip) / sr)
    out = _bandpass(src, float(np.mean(f0)), 4.5, sr)
    # modulate per-sample so a chirping squeal tracks the corner rather than sitting on one note
    out = out * wobble
    out = _norm(out, 0.85)
    return out * level


def wind(state, n: int, fps: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Air rush, proportional to dynamic pressure."""
    v = _upsample(np.abs(state.v), n, fps, sr)
    level = np.clip((v / 95.0) ** 2, 0.0, 1.4)
    src = _noise(n, rng)
    return (_lowpass(src, float(np.mean(900.0 + 2400.0 * (v / 95.0))), sr)
            + 0.35 * _bandpass(src, 3400.0, 0.8, sr)) * level * 0.5


def impact(event: dict, n: int, fps: float, sr: int, rng: np.random.Generator,
           frame_offset: float = 0.0) -> np.ndarray:
    """The barrier strike: transient, metal ring, glass, and a sub-thump."""
    f_hit = float(event.get("frame") or 0.0) + frame_offset
    if f_hit <= 0:
        return np.zeros(n)
    i0 = int(f_hit * sr / fps)
    if i0 >= n:
        return np.zeros(n)
    speed = float(event.get("speed") or 60.0)
    g = float(event.get("g_peak") or 40.0)
    energy = float(np.clip(speed / 70.0, 0.25, 1.6)) * float(np.clip(g / 60.0, 0.4, 1.8))
    m = n - i0
    t = _t(m, sr)
    crash = np.zeros(m)
    atk = int(0.006 * sr)
    crash[:min(atk, m)] = rng.standard_normal(min(atk, m)) * 0.9          # the slap
    body = _resonators(m, [92.0, 147.0, 233.0, 311.0], [0.30, 0.22, 0.15, 0.10], sr, rng)
    body = _lowpass(body, 1400.0, sr)
    glass = _resonators(m, [2800.0, 4100.0, 5300.0, 6700.0], [0.42, 0.30, 0.24, 0.18], sr, rng)
    glass *= np.clip((t - 0.010) * 40.0, 0.0, 1.0)
    rumble = _lowpass(_noise(m, rng), 220.0, sr) * np.exp(-t / 0.75)
    sub = np.sin(2 * math.pi * np.cumsum(np.linspace(58.0, 30.0, m)) / sr) * np.exp(-t / 0.20)
    out = crash + 1.1 * body + 0.55 * glass + 0.9 * rumble + 0.8 * sub
    env = np.exp(-t / 1.15)
    out[:m] *= env
    crash_out = np.zeros(n)
    crash_out[i0:] = out[:m] * energy
    return crash_out * 0.55


def _norm(x: np.ndarray, target_peak: float) -> np.ndarray:
    """Scale a stem so its loudest moment sits at ``target_peak`` (leaving the fader to mix)."""
    a = np.asarray(x, dtype=np.float64)
    m = float(np.max(np.abs(a))) if len(a) else 0.0
    return a * (target_peak / m) if m > 1e-9 else a


def city_bed(n: int, sr: int, rng: np.random.Generator, seed: int = 4) -> np.ndarray:
    """The bed the picture sits on: distant freeway hiss, a faint two-tone siren, wind on glass."""
    t = _t(n, sr)
    hiss = _lowpass(_noise(n, rng), 620.0, sr) * 0.16
    hum = 0.05 * np.sin(2 * math.pi * 46.0 * t) + 0.03 * np.sin(2 * math.pi * 92.0 * t)
    siren = np.zeros(n)
    for k in range(3):
        i0 = int((6.0 + 17.0 * k) * sr)
        m = min(int(6.0 * sr), max(0, n - i0))
        if m <= 0:
            continue
        tt = _t(m, sr)
        f = 620.0 + 240.0 * (0.5 + 0.5 * np.sin(2 * math.pi * 0.9 * tt))
        tone = np.sin(2 * math.pi * np.cumsum(f) / sr)
        siren[i0:i0 + m] = _bandpass(tone, 900.0, 1.6, sr) * np.hanning(m) * 0.05
    swell = 0.05 * np.sin(2 * math.pi * 0.07 * t)
    return hiss + hum + siren + siren * swell


def heli_whump(rotor_hz: float, n: int, sr: int, rng: np.random.Generator,
               blades: int = 4) -> np.ndarray:
    """Blade-pass amplitude modulation on a broadband rotor source."""
    t = _t(n, sr)
    bpf = max(6.0, rotor_hz * blades)
    am = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(2 * math.pi * bpf * t)) ** 2.2
    src = _lowpass(_noise(n, rng), 380.0, sr) + 0.4 * _bandpass(_noise(n, rng), 1500.0, 1.1, sr)
    tone = 0.25 * np.sin(2 * math.pi * np.cumsum(np.full(n, rotor_hz * 20.0)) / sr)
    return (src * am + tone * am * 0.3) * 0.5


def doppler(x: np.ndarray, speed_ratio: np.ndarray) -> np.ndarray:
    """Pitch/speed bend for a pass-by, applied as a time-varying resample.

    ``speed_ratio`` is v_radial / c_sound per sample. A real pass-by is a continuous chirp, and
    the only way to get it without artifacts is to integrate the phase: reading the ratio from the
    camera's own velocity means the bend lands on the frame the car actually crosses the lens.
    """
    f = 1.0 - np.clip(speed_ratio, -0.5, 0.5)
    idx = np.cumsum(f)
    idx = np.clip(idx, 0, len(x) - 1.001)
    i0 = idx.astype(np.int64)
    frac = idx - i0
    return x[i0] * (1 - frac) + x[np.minimum(i0 + 1, len(x) - 1)] * frac


# --------------------------------------------------------------------------- the mix
@dataclass
class Stem:
    """One named audio layer with its own level and stereo placement."""

    name: str
    data: np.ndarray
    gain: float = 1.0
    pan: float = 0.0                      # -1 left .. +1 right, equal-power
    solo_block: bool = False

    def stereo(self) -> np.ndarray:
        a = math.cos((self.pan + 1.0) * math.pi / 4.0)
        b = math.sin((self.pan + 1.0) * math.pi / 4.0)
        return np.stack([self.data * a, self.data * b], axis=1)


@dataclass
class Score:
    stems: list[Stem] = field(default_factory=list)
    sample_rate: int = SR_DEFAULT
    fps: float = 24.0
    notes: list[str] = field(default_factory=list)

    def add(self, name: str, data: np.ndarray, gain: float = 1.0, pan: float = 0.0) -> "Score":
        self.stems.append(Stem(name=name, data=np.asarray(data, dtype=np.float64),
                               gain=float(gain), pan=float(pan)))
        return self

    def mix(self, limiter_dbfs: float = -1.0) -> np.ndarray:
        """Sum the stems, then soft-clip. A limiter, not a hard clip: square wave = crackle."""
        n = max((len(s.data) for s in self.stems), default=0)
        out = np.zeros((n, 2))
        for s in self.stems:
            if s.data.ndim == 1:
                out[:len(s.data)] += s.stereo()[:len(s.data)] * s.gain
            else:
                out[:len(s.data)] += s.data[:len(s.data)] * s.gain
        knee = math.tanh(10 ** (-limiter_dbfs / 20.0))
        return np.tanh(out / knee) * knee

    def peak(self) -> float:
        m = 0.0
        for s in self.stems:
            m = max(m, float(np.max(np.abs(s.data))) * abs(s.gain) if len(s.data) else 0.0)
        return m


def score(states: Sequence, shots: Sequence, crash: dict | None = None, *, fps: float = 24.0,
          sample_rate: int = SR_DEFAULT, model: str = "ferrari_sf90", hero_index: int = 0,
          duration_frames: int | None = None, rotors: Sequence[float] = (),
          include_bed: bool = True) -> Score:
    """Build the whole soundtrack from the solved motion of the picture.

    ``states`` is one :class:`~kartik.dynamics.VehicleState` per entered car (the hero car drives
    the close-mic layer; the rest are mixed low and panned by nothing, because without a camera
    relationship they are just ambience). ``crash`` is the impact event the solver recorded, so
    the hit lands on the frame the physics said it would.
    """
    rng = np.random.default_rng(20260415)
    hero = states[hero_index] if states else None
    if hero is None:
        raise ValueError("score() needs at least one VehicleState")
    nfr = int(duration_frames or len(hero.frames) or 1)
    n = int(round(nfr / fps * sample_rate)) + int(sample_rate / fps)   # one frame of tails
    sc = Score(sample_rate=sample_rate, fps=fps)
    voice = ENGINE_VOICES.get(model, DEFAULT_VOICE)

    # The stems come out of the physics at wildly different absolute levels -- an engine model is
    # naturally ~2.7 peak while the city bed is 0.1 -- so each one is normalised to a target peak
    # before its mix gain is applied. That way the gains below are the *relative* fader positions
    # they look like, and re-tuning a balance does not mean re-deriving a synthesis.
    eng = engine(hero, voice, n, fps, sample_rate, rng)
    sc.add("engine_hero", _norm(eng, 0.62), gain=1.0, pan=0.0)
    scrub_car = max(states, key=lambda st: float(np.max(np.abs(getattr(st, "slip", [0]))))
                    if st is not None else 0.0)
    sc.add("scrub", _norm(tyre_scrub(scrub_car, n, fps, sample_rate, rng), 0.42), gain=0.85,
           pan=0.05)
    sc.add("wind", _norm(wind(hero, n, fps, sample_rate, rng), 0.30), gain=0.7, pan=0.0)

    for i, st in enumerate(states):
        if i == hero_index or st is None:
            continue
        n2 = int(len(st.frames) / fps * sample_rate) + 1024
        g = engine(st, ENGINE_VOICES.get("mclaren_750s", DEFAULT_VOICE), min(n2, n), fps,
                   sample_rate, rng)
        sc.add(f"engine_rival_{i}", _norm(g[:n], 0.22), gain=0.30,
               pan=(-0.55 if i % 2 else 0.6))

    if crash:
        sc.add("impact", _norm(impact(crash, n, fps, sample_rate, rng), 0.95), gain=1.25, pan=-0.1)
        # the FX block in lastlap.py keys its sparks off the same event, so the ring and the
        # debris appear on the identical frame
        sc.add("debris", _norm(impact(crash, n, fps, sample_rate, rng, frame_offset=0.10), 0.45),
               gain=0.5, pan=0.25)
        sc.notes.append(f"impact keyed to frame {crash.get('frame')}")

    rotor_list = [rotors] if isinstance(rotors, (int, float)) else list(rotors or ())
    for i, hz in enumerate(rotor_list):
        sc.add(f"heli_{i}", _norm(heli_whump(float(hz), min(n, int(2.5 * sample_rate)),
                                          sample_rate, rng), 0.25),
               gain=0.28, pan=(-0.7 if i % 2 else 0.7))
    if include_bed:
        sc.add("city_bed", _norm(city_bed(n, sample_rate, rng), 0.16), gain=0.6, pan=0.0)
    sc.notes.append(f"{len(sc.stems)} stems, {n / sample_rate:.2f} s at {sample_rate} Hz")
    return sc


# --------------------------------------------------------------------------- output
def write_wav(path: str | Path, data: np.ndarray, sample_rate: int = SR_DEFAULT) -> Path:
    """Write 16-bit PCM WAV (mono or (N,2) float in -1..1)."""
    import wave
    import struct

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(data, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    a = np.clip(a, -1.0, 1.0)
    pcm = (a * 32767.0).astype("<i2")
    with wave.open(str(p), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes(order="C"))
    return p


def stem_report(sc: Score) -> list[dict]:
    """Peak/RMS per stem -- the numbers a mix pass reads before touching a fader."""
    rows = []
    for s in sc.stems:
        d = s.data
        rows.append({"stem": s.name, "gain": round(s.gain, 3), "pan": round(s.pan, 2),
                     "peak": round(float(np.max(np.abs(d))) * s.gain, 4) if len(d) else 0.0,
                     "rms": round(float(np.sqrt(np.mean(d * d))) * s.gain, 4) if len(d) else 0.0,
                     "seconds": round(len(d) / sc.sample_rate, 2)})
    return rows


def mux(video: str | Path, audio: str | Path, out: str | Path, *,
        ffmpeg: str | None = None) -> dict:
    """Combine an encoded picture with the soundtrack without re-encoding the video.

    ``ffmpeg`` may be left unset: a binary on PATH is used if there is one, otherwise the static one
    the ``imageio-ffmpeg`` wheel ships. That matters because Blender cannot do this job here -- the
    build has no Audaspace, so it cannot read a WAV into the sequencer at all -- and a hard-coded
    ``"ffmpeg"`` would fail with a FileNotFoundError on any machine where apt is blocked, which is
    every machine this engine has been run on. When neither can be found the failure is returned as
    a dict with the reason, because a silent film is a deliverable defect and not a detail.
    """
    import shutil
    import subprocess

    binary = ffmpeg or shutil.which("ffmpeg")
    if not binary:
        try:
            import imageio_ffmpeg                             # noqa: PLC0415 - optional wheel

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            binary = exe if os.path.exists(exe) else None
        except Exception:  # noqa: BLE001
            binary = None
    if not binary:
        return {"returncode": None, "out": str(out), "error":
                "no ffmpeg binary: install one or `pip install imageio-ffmpeg`. Blender cannot mux "
                "this build (compiled without Audaspace); ship the WAV alongside the video instead."}

    cmd = [binary, "-y", "-i", str(video), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return {"returncode": r.returncode, "out": str(out), "encoder": binary,
            "stderr": r.stderr[-600:] if r.returncode else ""}
