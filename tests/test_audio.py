"""The synthesised soundtrack has to be honest about the motion it was derived from.

Nothing in :mod:`kartik.audio` is a sample: every layer is driven by a column of the solved
:class:`~kartik.dynamics.VehicleState`. That is the whole reason the module exists -- and it means
the tests worth writing are the ones that check the *coupling*: a louder engine when the revs are
up, squeal only while the tyres are actually slipping, and the impact transient landing on the
frame the solver recorded rather than wherever the edit happened to need a bang.
"""
from __future__ import annotations

import math
import wave

import numpy as np
import pytest

from kartik import audio
from kartik.dynamics import VehicleState


def state(n=240, v=60.0, rpm=6000.0, slip=0.0, throttle=0.8, a=0.0) -> VehicleState:
    fr = np.arange(1, n + 1, dtype=np.float64)
    return VehicleState(frames=fr, s=np.linspace(0, v * n / 24.0, n), lateral=np.zeros(n),
                        v=np.full(n, v), a=np.full(n, a), ay=np.zeros(n),
                        gear=np.full(n, 4), rpm=np.full(n, rpm), throttle=np.full(n, throttle),
                        brake=np.zeros(n), steer=np.zeros(n), slip=np.full(n, slip),
                        slide=np.zeros(n), roll=np.zeros(n), pitch=np.zeros(n), heave=np.zeros(n),
                        spin=np.zeros(n), steering_wheel=np.zeros(n), events={})


def test_engine_fundamental_follows_the_solved_rpm():
    rng = np.random.default_rng(0)
    low = audio.engine(state(rpm=2000.0), audio.ENGINE_VOICES["ferrari_sf90"], 24000, 24.0, 24000, rng)
    high = audio.engine(state(rpm=8000.0), audio.ENGINE_VOICES["ferrari_sf90"], 24000, 24.0, 24000, rng)
    assert np.isfinite(low).all() and np.isfinite(high).all()
    # zero-crossing rate is a crude but decisive proxy for pitch: more revs, more crossings
    zc = lambda x: float(np.sum(np.diff(np.sign(x)) != 0))
    assert zc(high) > zc(low) * 1.5


def test_scrub_is_silent_without_slip_and_loud_with_it():
    rng = np.random.default_rng(1)
    grip = audio.tyre_scrub(state(slip=0.0, v=70.0), 12000, 24.0, 24000, rng)
    loose = audio.tyre_scrub(state(slip=0.55, v=70.0), 12000, 24.0, 24000, rng)
    assert float(np.max(np.abs(grip))) < 1e-9, "no slip, no squeal"
    assert float(np.max(np.abs(loose))) > 0.2
    assert float(np.sqrt(np.mean(loose ** 2))) > 0.02


def test_wind_scales_with_dynamic_pressure():
    rng = np.random.default_rng(2)
    slow = audio.wind(state(v=20.0), 12000, 24.0, 24000, rng)
    fast = audio.wind(state(v=92.0), 12000, 24.0, 24000, rng)
    assert np.sqrt(np.mean(fast ** 2)) > np.sqrt(np.mean(slow ** 2)) * 2.0


def test_impact_lands_on_the_frame_the_solver_recorded():
    sr, fps = 24000, 24.0
    rng = np.random.default_rng(3)
    ev = {"frame": 100, "speed": 64.0, "g_peak": 66.0}
    x = audio.impact(ev, int(160 / fps * sr), fps, sr, rng)
    i0 = int(100 / fps * sr)
    assert float(np.max(np.abs(x[:i0]))) < 1e-9, "the hit must not start before its own frame"
    assert float(np.max(np.abs(x[i0:i0 + 200]))) > 0.1
    assert float(np.max(np.abs(x[i0:]))) > float(np.max(np.abs(x[i0 + sr // 2:]))), \
        "the crash has to decay"


def test_no_impact_without_an_event():
    rng = np.random.default_rng(4)
    assert not audio.impact({}, 1000, 24.0, 24000, rng).any()
    assert not audio.impact({"frame": None}, 1000, 24.0, 24000, rng).any()


def test_normalise_targets_a_peak():
    x = np.array([0.0, 3.0, -9.0, 1.0])
    y = audio._norm(x, 0.5)
    assert float(np.max(np.abs(y))) == pytest.approx(0.5)
    assert float(np.max(np.abs(audio._norm(np.zeros(8), 0.4)))) == 0.0


def test_doppler_bends_a_pass_by():
    sr = 24000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    tone = np.sin(2 * math.pi * 440.0 * t)
    # approaching (positive radial speed toward the listener) raises pitch in this convention
    ahead = audio.doppler(tone, np.full(sr, 0.2))
    zc_ref = float(np.sum(np.diff(np.sign(tone)) != 0))
    zc_shift = float(np.sum(np.diff(np.sign(ahead)) != 0))
    assert abs(zc_shift - zc_ref) / zc_ref > 0.05, "a 0.2 Mach pass must change the pitch audibly"


def test_filters_do_not_produce_nan():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(20000)
    for f in (50.0, 1000.0, 11000.0):
        assert np.isfinite(audio._lowpass(x, f, 24000)).all()
        assert np.isfinite(audio._bandpass(x, f, 3.0, 24000)).all()


def test_heli_whump_modulates_at_blade_rate():
    sr, rng = 24000, np.random.default_rng(6)
    x = audio.heli_whump(11.0, int(4 * sr), sr, rng, blades=4)
    assert np.isfinite(x).all()
    # read the modulation rate off the envelope spectrum; zero-crossing counting on a smoothed
    # absolute envelope also counts the broadband ripple left behind by the noise source
    w = int(0.020 * sr)
    e = np.convolve(np.abs(x), np.ones(w) / w, mode="same")
    seg = e[int(0.5 * sr):int(3.5 * sr)]
    seg = seg - seg.mean()
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    band = (freqs > 5.0) & (freqs < 120.0)
    rate = float(freqs[band][int(np.argmax(spec[band]))])
    assert 36.0 < rate < 54.0, f"4 blades at 11 Hz should whump near 44 Hz, measured {rate:.1f} Hz"


def test_write_wav_round_trips(tmp_path):
    sr = 48000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    data = np.stack([np.sin(2 * math.pi * 220 * t), -np.sin(2 * math.pi * 220 * t)], axis=1) * 0.5
    p = audio.write_wav(tmp_path / "a.wav", data, sr)
    with wave.open(str(p), "rb") as w:
        assert w.getnchannels() == 2 and w.getframerate() == sr and w.getsampwidth() == 2
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, 2) / 32767.0
    assert np.abs(raw[:, 0] + raw[:, 1]).mean() < 1e-3, "written as an L/R anti-phase pair"
    assert np.abs(raw).max() <= 1.0


def test_score_mixes_without_clipping_and_keeps_the_impact_frame(tmp_path):
    states = [state(v=v, rpm=r, slip=s) for v, r, s in
              ((88.0, 8200.0, 0.0), (80.0, 7600.0, 0.4), (75.0, 7000.0, 0.0))]
    sc = audio.score(states=states, shots=[], crash={"frame": 100, "speed": 64.0, "g_peak": 66.0},
                     fps=24.0, sample_rate=24000, model="pagani_huayra", hero_index=0,
                     duration_frames=200, rotors=(11.0,))
    mix = sc.mix()
    assert mix.shape[1] == 2
    assert np.isfinite(mix).all()
    assert float(np.abs(mix).max()) <= 1.0, "the limiter must keep the sum inside full scale"
    i0 = int(100 / 24.0 * 24000)
    assert np.abs(mix[i0:i0 + 400]).max() > np.abs(mix[:i0]).max() * 1.05
    names = {s["stem"] for s in audio.stem_report(sc)}
    assert {"engine_hero", "scrub", "wind", "impact", "city_bed"} <= names
