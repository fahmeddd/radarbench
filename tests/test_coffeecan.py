"""MIT coffee-can radar: course processing, robustness to real recordings, accuracy vs truth.

Every robustness test synthesises the problem into a real WAV file (the course
format: stereo sound-card recording, left = sync, right = video, 15 kHz video
filter, continuous triangle ramp), reads it back, and checks range AND
velocity/speed against the truth - or checks that a beginner gets a clear error.

Real-data tests use MIT's example recordings (CC BY-NC-SA, never bundled) found
through the RADARBENCH_MIT_COFFEECAN_DIR environment variable; they skip if it is unset.
"""

from __future__ import annotations

import os
import re
import struct
import warnings
from pathlib import Path

import numpy as np
import pytest

import radarbench as orad
from radarbench import coffeecan as cc
from radarbench import sar
from radarbench.waveforms.base import C

ROOT = Path(__file__).resolve().parents[1]
MIT_DIR = os.environ.get("RADARBENCH_MIT_COFFEECAN_DIR")
needs_mit = pytest.mark.skipif(not MIT_DIR, reason="RADARBENCH_MIT_COFFEECAN_DIR not set (MIT files are not bundled)")

WALKER = orad.Target(range=12, velocity=1.0, snr_db=0)
WALL = orad.Target(range=45, velocity=0.0, snr_db=15)


def _ranging_check(path, walker=WALKER, tol_rate=0.05, ramp="up", expect_polarity=None, **open_kw):
    """Open a ranging WAV, check walker range (incl. coupling) and range rate against truth."""
    rec = cc.open_wav(path, warn=False, **open_kw)
    assert rec.mode == "ranging", rec.describe()
    t, prof, info = rec.ranging(ramp, return_info=True)
    if expect_polarity:
        assert info["polarity"] == expect_polarity, info
    wf = rec.fmcw()
    r, db = cc.range_time_intensity(prof, wf)
    track = cc.track_peak(r, db, min_range=2.0)
    tt = t[1:]
    rate = np.polyfit(tt, track, 1)[0]
    assert rate == pytest.approx(walker.velocity, abs=tol_rate)  # velocity (range rate) vs truth
    truth = walker.range + walker.velocity * tt
    offset = np.median(track - truth)
    pred = cc.coupling_offset(walker.velocity, wf, ramp)
    assert offset == pytest.approx(pred, abs=0.25)  # range vs truth, incl. range-Doppler coupling
    assert np.all(np.abs(track - WALL.range) > 3)  # wall removed by the 2-pulse canceller
    return rec, t, track


# --------------------------------------------------------------------------- task 1: course processing


def _course_ranging(data, fs, f_start, f_stop, ramp_s=0.02):
    """The course's ranging steps, written from their description: rising edges of the LEFT
    channel (above 0 after 11 low samples), 20 ms of the RIGHT channel from each, subtract the
    previous profile, |IFFT| in dB; returns (ranges, rti_db)."""
    sync, video = data[:, 0], data[:, 1]
    n = int(round(ramp_s * fs))
    hi = sync > 0
    starts = [i for i in range(11, len(sync) - n) if hi[i] and not hi[i - 11:i].any()]
    prof = np.array([video[s:s + n] for s in starts])
    diff = prof[1:] - prof[:-1]
    n_fft = 4 * n
    spec = np.abs(np.fft.ifft(diff, n_fft, axis=1))[:, : n_fft // 2]
    slope = (f_stop - f_start) / ramp_s
    ranges = np.arange(n_fft // 2) * fs / n_fft * C / (2 * slope)
    return np.array(starts) / fs, ranges, 20 * np.log10(spec + 1e-30)


def test_ranging_matches_course_processing(tmp_path):
    p = tmp_path / "r.wav"
    cc.synthesize_recording("ranging", p, duration=6, targets=[WALKER, WALL], rng=1)
    fs, data = cc.read_wav(p)
    ts, r_c, db_c = _course_ranging(data, fs, cc.DEFAULT_F_START, cc.DEFAULT_F_STOP)
    track_course = r_c[2:][np.argmax(db_c[:, 2:], axis=1)]
    rec, t, track = _ranging_check(p)
    assert len(ts) == len(t)
    np.testing.assert_allclose(ts, t, atol=1.5 / fs)  # same ramps, same start times
    bin_c = r_c[1] - r_c[0]
    assert np.median(np.abs(track - track_course[: len(track)])) < bin_c  # same RTI peak range
    rate_c = np.polyfit(ts[1:], track_course, 1)[0]
    assert rate_c == pytest.approx(WALKER.velocity, abs=0.05)  # course's own range rate vs truth


def test_doppler_matches_course_processing(tmp_path):
    """Course: 4410-sample blocks, FFT, peak -> f lambda / 2. A car accelerating 8 -> 16 m/s."""

    class Accel:
        snr_db = 0.0

        def at(self, t):
            return orad.Target(range=30 + 8 * t + 2 * t * t, velocity=8 + 4 * t, snr_db=0.0)

    p = tmp_path / "d.wav"
    cc.synthesize_recording("doppler", p, duration=2, targets=[Accel()], rng=2)
    fs, data = cc.read_wav(p)
    video = data[:, 1]
    lam = C / cc.DEFAULT_DOPPLER_FC
    course = []
    for s in range(0, len(video) - 4410 + 1, 4410):
        b = video[s:s + 4410] - video[s:s + 4410].mean()
        sp = np.abs(np.fft.fft(b))[: 2205]
        course.append(np.argmax(sp[5:]) + 5)
    course = np.array(course) * fs / 4410 * lam / 2
    rec = cc.open_wav(p)
    t, speed, _ = rec.speed_track(min_speed=1.0)
    truth = 8 + 4 * t
    assert len(course) == len(t)
    assert np.max(np.abs(course - truth)) < 0.6  # course: within one 0.6 m/s bin
    assert np.max(np.abs(speed - truth)) < 0.25  # radarbench (interpolated peak): better
    assert np.max(np.abs(speed - course)) < 0.6


# --------------------------------------------------------------------------- task 2: robustness


@pytest.mark.parametrize("kw, polarity", [
    ({}, "normal"),
    ({"swap_channels": True}, "normal"),
    ({"sync_polarity": "inverted"}, "inverted"),
    ({"first_ramp_s": -0.008}, "normal"),  # recording starts mid-ramp
    ({"duration": 6.013}, "normal"),  # partial last ramp
    ({"ac_coupling_hz": 5.0}, "normal"),  # sound-card AC coupling: drooping sync
    ({"jitter_s": 2e-4}, "normal"),  # random ramp-start jitter (0.2 ms rms)
    ({"period_s": 0.040013}, "normal"),  # edges drift across the sample grid
])
def test_ranging_robust(tmp_path, kw, polarity):
    kw = dict(kw)
    duration = kw.pop("duration", 6.0)
    p = tmp_path / "x.wav"
    cc.synthesize_recording("ranging", p, duration=duration, targets=[WALKER, WALL], rng=3, **kw)
    rec, t, _ = _ranging_check(p, expect_polarity=polarity)
    if kw.get("swap_channels"):
        assert rec.roles.sync == 1 and any("RIGHT" in n for n in rec.notes)
    n_full = int((duration - (kw.get("first_ramp_s") or 0.01)) / kw.get("period_s", 0.04))
    assert abs(len(t) - n_full) <= 2


def test_mid_ramp_start_and_partial_end_drop_partial_ramps(tmp_path):
    p = tmp_path / "x.wav"
    cc.synthesize_recording("ranging", p, duration=1.013, targets=[WALKER], first_ramp_s=-0.008, rng=4)
    fs, data = cc.read_wav(p)
    t, prof = cc.ranging_profiles(*cc.split_channels(data, fs=fs), fs=fs)
    # ramps start at -8 ms + k*40 ms; only those fully inside [0, 1.013 s] are kept
    expect = [s for s in (-0.008 + 0.04 * np.arange(30)) if s > 0 and s + 0.02 <= 1.013 - 0.0005]
    np.testing.assert_allclose(t, expect, atol=2e-5)


def test_dc_offset_and_clipping_warn_and_still_measure(tmp_path):
    p = tmp_path / "x.wav"
    cc.synthesize_recording("ranging", p, duration=6, targets=[WALKER, WALL], clip_gain=4.0, dc_offset=0.1, rng=5)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cc.open_wav(p)
    msgs = " ".join(str(x.message) for x in w if issubclass(x.category, cc.CoffeeCanWarning))
    assert "CLIPPING" in msgs and "ghost" in msgs and "DC offset" in msgs
    _ranging_check(p)
    # Doppler with DC and clipping
    car = orad.Target(30, -13.4, snr_db=0)
    cc.synthesize_recording("doppler", tmp_path / "d.wav", duration=1, targets=[car], clip_gain=3.0,
                            dc_offset=-0.2, rng=6)
    t, s, _ = cc.open_wav(tmp_path / "d.wav", warn=False).speed_track()
    assert np.mean(s) == pytest.approx(13.4, abs=0.1)


@pytest.mark.parametrize("fs", [48_000, 96_000])
def test_sample_rates(tmp_path, fs):
    p = tmp_path / "x.wav"
    cc.synthesize_recording("ranging", p, duration=5, targets=[WALKER, WALL], fs=fs, rng=7)
    rec, t, _ = _ranging_check(p)
    assert rec.fs == fs and rec.ranging()[1].shape[1] == int(0.02 * fs)
    cc.synthesize_recording("doppler", tmp_path / "d.wav", duration=1, fs=fs, targets=[orad.Target(20, 6.0, snr_db=0)],
                            rng=8)
    rd = cc.open_wav(tmp_path / "d.wav")
    assert rd.cw().n_samples == int(0.1 * fs)
    assert np.mean(rd.speed_track()[1]) == pytest.approx(6.0, abs=0.1)


@pytest.mark.parametrize("fmt, ext", [("pcm8", False), ("pcm16", False), ("pcm24", False), ("pcm24", True),
                                      ("pcm32", False), ("float32", False), ("float32", True), ("float64", False)])
def test_bit_depths(tmp_path, fmt, ext):
    p = tmp_path / "x.wav"
    cc.synthesize_recording("ranging", p, duration=5, targets=[WALKER, WALL], sample_format=fmt, extensible=ext, rng=9)
    info = cc.wav_info(p)
    assert info.bits == int(fmt[-2:].lstrip("m")) and info.encoding == ("float" if fmt.startswith("float") else "pcm")
    rec, _, _ = _ranging_check(p)
    if fmt == "pcm8":
        assert any("8-bit" in n for n in rec.notes)


def test_wav_reader_exact_values(tmp_path):
    """Byte-level check of every format against hand-packed samples."""
    x = np.array([0.0, 0.5, -0.5, 0.25, -1.0])
    for fmt, tol in [("pcm8", 1 / 128), ("pcm16", 1 / 32768), ("pcm24", 2 ** -23), ("pcm32", 2 ** -31),
                     ("float32", 1e-7), ("float64", 0)]:
        cc.write_wav(tmp_path / "a.wav", 8000, [x, -x], fmt)
        fs, d = cc.read_wav(tmp_path / "a.wav")
        assert fs == 8000 and d.shape == (5, 2)
        np.testing.assert_allclose(d[:, 0], x, atol=tol)
        np.testing.assert_allclose(d[:, 1], -x, atol=tol + (1 / 128 if fmt == "pcm8" else 0))
    # hand-packed 24-bit: -1 LSB and +max
    raw = bytes([0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F])
    fmt = struct.pack("<HHIIHH", 1, 1, 8000, 24000, 3, 24)
    (tmp_path / "h.wav").write_bytes(b"RIFF" + struct.pack("<I", 4 + 24 + 8 + 6) + b"WAVEfmt " +
                                     struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", 6) + raw)
    _, d = cc.read_wav(tmp_path / "h.wav")
    np.testing.assert_allclose(d[:, 0], [-2 ** -23, (2 ** 23 - 1) / 2 ** 23])
    # data chunk size left as 0 by a recorder that crashed
    b = bytearray((tmp_path / "a.wav").read_bytes())
    i = b.index(b"data")
    b[i + 4:i + 8] = b"\0\0\0\0"
    (tmp_path / "z.wav").write_bytes(bytes(b))
    assert cc.read_wav(tmp_path / "z.wav")[1].shape == (5, 2)


def test_wav_errors_are_plain_words(tmp_path):
    (tmp_path / "n.wav").write_bytes(b"ID3\x03not a wav at all")
    with pytest.raises(cc.WavFormatError, match="not a WAV"):
        cc.read_wav(tmp_path / "n.wav")
    fmt = struct.pack("<HHIIHH", 0x11, 1, 8000, 4000, 256, 4)  # IMA ADPCM
    (tmp_path / "c.wav").write_bytes(b"RIFF" + struct.pack("<I", 4 + 24 + 8 + 4) + b"WAVEfmt " +
                                     struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", 4) + b"\0" * 4)
    with pytest.raises(cc.WavFormatError, match="compressed"):
        cc.read_wav(tmp_path / "c.wav")


def test_mono_is_doppler_only(tmp_path):
    p = tmp_path / "m.wav"
    cc.synthesize_recording("doppler", p, duration=1, targets=[orad.Target(20, -6.0, snr_db=0)], mono=True, rng=10)
    rec = cc.open_wav(p)
    assert rec.mode == "doppler" and rec.sync is None and any("Mono" in n for n in rec.notes)
    assert np.mean(rec.speed_track()[1]) == pytest.approx(6.0, abs=0.1)  # speed vs truth |v|
    with pytest.raises(ValueError, match="no sync channel.*coffeecan-doppler"):
        rec.rti()
    with pytest.raises(ValueError, match="mono"):
        cc.ranging_profiles(None, rec.video) if False else cc.open_wav(p, mode="ranging")
    # a ranging recording saved as mono (sync lost) also says why ranging is impossible
    cc.synthesize_recording("ranging", tmp_path / "rm.wav", duration=2, targets=[WALKER], mono=True, rng=11)
    with pytest.raises(ValueError, match="sync"):
        cc.open_wav(tmp_path / "rm.wav").rti()


def test_wrong_mode_errors(tmp_path):
    cc.synthesize_recording("ranging", tmp_path / "r.wav", duration=2, targets=[WALKER], rng=12)
    with pytest.raises(ValueError, match="fake speeds"):
        cc.open_wav(tmp_path / "r.wav").doppler()
    cc.synthesize_recording("doppler", tmp_path / "d.wav", duration=1, targets=[WALKER], rng=13)
    with pytest.raises(ValueError, match="no sync square wave.*coffeecan-doppler"):
        cc.open_wav(tmp_path / "d.wav", mode="ranging")
    with pytest.raises(ValueError, match="flat"):
        cc.ranging_profiles(cc.read_wav(tmp_path / "d.wav")[1][:, 0], cc.read_wav(tmp_path / "d.wav")[1][:, 1])


def test_swapped_doppler_recording_uses_louder_channel(tmp_path):
    p = tmp_path / "d.wav"
    cc.synthesize_recording("doppler", p, duration=1, targets=[orad.Target(20, 9.0, snr_db=0)], swap_channels=True,
                            rng=14)
    rec = cc.open_wav(p)
    assert rec.roles.video == 0 and rec.mode == "doppler"
    assert np.mean(rec.speed_track()[1]) == pytest.approx(9.0, abs=0.1)


def test_still_scene_polarity_unknown_falls_back_and_ranges_hold(tmp_path):
    p = tmp_path / "s.wav"
    cc.synthesize_recording("ranging", p, duration=4, targets=[orad.Target(20, 0, snr_db=10)], sync_polarity="inverted",
                            rng=15)
    rec = cc.open_wav(p)
    t, prof, info = rec.ranging(return_info=True)
    assert info["polarity_test"].polarity == "unknown" and any("could not be measured" in n for n in info["notes"])
    r, db = cc.range_time_intensity(prof, rec.fmcw(), mti=False)
    assert np.median(cc.track_peak(r, db, 2.0)) == pytest.approx(20.0, abs=0.2)  # still target: same range either way


def test_down_ramp_and_triangle_doppler(tmp_path):
    p = tmp_path / "x.wav"
    w = orad.Target(range=10, velocity=1.2, snr_db=0)
    cc.synthesize_recording("ranging", p, duration=6, targets=[w, WALL], rng=16)
    _ranging_check(p, walker=w, ramp="down")  # coupling has the opposite sign on the down-ramp
    rec = cc.open_wav(p)
    t, r, v, _ = rec.triangle()
    assert np.median(v) == pytest.approx(1.2, abs=0.08)  # signed Doppler velocity vs truth
    assert np.median(r - (w.range + w.velocity * t)) == pytest.approx(0.0, abs=0.1)  # no coupling error
    # an approaching walker gives a negative velocity: the sign is measured
    cc.synthesize_recording("ranging", p, duration=6, targets=[orad.Target(25, -1.2, snr_db=0), WALL], rng=17)
    assert np.median(cc.open_wav(p).triangle()[2]) == pytest.approx(-1.2, abs=0.08)


def test_triangle_doppler_unbiased_with_one_wall(tmp_path):
    """CC-1: a strong mover and ONE wall, symmetric triangle. The slope-ratio fit must use still
    bins only (else the mover drags it), and v_doppler must match truth within its error bar."""
    p = tmp_path / "x.wav"
    cc.synthesize_recording("ranging", p, duration=6, targets=[orad.Target(15, 2.0, snr_db=10),
                                                              orad.Target(30, 0, snr_db=4)], rng=27)
    f = cc.open_wav(p).follow(1.0, 17.0, 5.0)
    assert f["down_slope_ratio"] == pytest.approx(1.0, abs=max(0.001, 3 * f["down_slope_ratio_sigma"]))
    v, err = np.median(f["v_doppler"]), np.median(f["v_doppler_err"])
    assert abs(v - 2.0) < max(0.03, 3 * err)  # Doppler velocity vs truth
    assert np.median(np.abs(f["range"] - (15 + 2.0 * f["t"]))) < 0.1  # coupling-free range vs truth
    # no still object at all: ratio 1.0 with a note, still unbiased
    cc.synthesize_recording("ranging", p, duration=6, targets=[orad.Target(15, 2.0, snr_db=10)], rng=28)
    f = cc.open_wav(p).follow(1.0, 17.0, 5.0)
    assert f["down_slope_ratio"] == 1.0 and "not enough still objects" in f["note"]
    assert abs(np.median(f["v_doppler"]) - 2.0) < 0.03


@pytest.mark.parametrize("n_still", [1, 3, 10])
@pytest.mark.parametrize("asym", [0.0, 0.02])
def test_triangle_doppler_vs_truth_still_objects_and_asymmetry(tmp_path, n_still, asym):
    """CC-1 grid (docs/coffeecan.md section 6): 1/3/10 walls x 0 %/2 % down-ramp asymmetry.
    The up-ramp is made 2 % longer (shallower) than the down-ramp; the user's measured
    bandwidth over the 20 ms they process is passed in, as after calibrate_sweep."""
    walls = [orad.Target(float(r), 0, snr_db=4) for r in np.linspace(25, 60, n_still)] if n_still > 1 \
        else [orad.Target(30, 0, snr_db=4)]
    up = 0.02 * (1 + asym)
    p = tmp_path / "x.wav"
    cc.synthesize_recording("ranging", p, duration=6, targets=[orad.Target(15, 2.0, snr_db=10)] + walls, ramp_s=up,
                            period_s=up + 0.02, rng=n_still)
    bw = (cc.DEFAULT_F_STOP - cc.DEFAULT_F_START) * 0.02 / up
    f = cc.open_wav(p, ramp_s=0.02, f_stop=cc.DEFAULT_F_START + bw, warn=False).follow(1.0, 17.0, 5.0)
    assert abs(f["down_slope_ratio"] - (1 + asym)) < max(1e-3, 3 * f["down_slope_ratio_sigma"])
    v, err = np.median(f["v_doppler"]), np.median(f["v_doppler_err"])
    assert abs(v - 2.0) < max(0.012, 3 * err)  # Doppler velocity vs truth, within its error bar


def test_subsample_alignment_cancels_clutter_better(tmp_path):
    """Ramp period 40.013 ms: edges drift across samples. Integer cutting (the course rule) leaves
    a still wall leaking through the 2-pulse canceller; sub-sample cutting cancels it far better."""
    p = tmp_path / "x.wav"
    cc.synthesize_recording("ranging", p, duration=4, targets=[orad.Target(60, 0, snr_db=30)], period_s=0.040013, rng=18)
    rec = cc.open_wav(p)
    wf = rec.fmcw()
    res = {}
    for sub in (True, False):
        e = cc.find_sync_edges(rec.sync, rec.fs)
        _, prof = cc.cut_ramps(rec.video, e.rising, 882, subsample=sub)
        before = np.abs(wf.range_compress(prof)).max(1).mean()
        after = np.abs(wf.range_compress(prof[1:] - prof[:-1])).max(1).mean()
        res[sub] = 20 * np.log10(after / before)
    assert res[True] < res[False] - 10, res  # at least 10 dB deeper clutter cancellation
    assert res[True] < -25


def test_slope_ratio_corrects_asymmetric_triangle(tmp_path):
    """A down-ramp 2 % steeper than the up-ramp: still clutter reveals it."""
    p = tmp_path / "x.wav"
    # 40 ms period with an up-ramp of 20 ms: emulate asymmetry with period 39.6 ms (down-ramp 19.6 ms)
    cc.synthesize_recording("ranging", p, duration=4, targets=[orad.Target(30, 0, snr_db=20), orad.Target(55, 0, snr_db=15),
                                                              orad.Target(12, 1.0, snr_db=0)], period_s=0.0396, rng=19)
    rec = cc.open_wav(p, ramp_s=0.0195)
    _, pu = rec.ranging("up")
    _, pd = rec.ranging("down")
    assert cc.estimate_slope_ratio(pu, pd, rec.fs) == pytest.approx(20 / 19.6, abs=0.003)


def test_sync_edges_subsample_accuracy():
    fs = 44100
    true = 0.0123 + np.arange(40) * 0.040013
    _, d = cc.synthesize_recording("ranging", None, duration=0.85, targets=[], first_ramp_s=0.0123, period_s=0.040013,
                                   rng=20)
    e = cc.find_sync_edges(d[:, 0], fs)
    np.testing.assert_allclose(e.rising / fs, true[: len(e.rising)], atol=0.1 / fs)  # a tenth of a sample


def test_wrong_ramp_length_error(tmp_path):
    p = tmp_path / "x.wav"
    cc.synthesize_recording("ranging", p, duration=2, targets=[WALKER], ramp_s=0.012, rng=21)
    with pytest.raises(ValueError, match="ramp_s=0.012"):
        cc.open_wav(p).ranging()


# --------------------------------------------------------------------------- task 3: accuracy tables


def test_accuracy_tables_in_guide(tmp_path, monkeypatch):
    """The numbers in docs/coffeecan.md section 6 (Doppler, ranging, blind speeds, SAR)."""
    monkeypatch.chdir(tmp_path)
    # Doppler
    for i, (name, v) in enumerate([("walker", 1.4), ("jogger", -3.0), ("cyclist", 6.0), ("car, town", -13.4),
                                   ("car, highway", 29.0)]):
        cc.synthesize_recording("doppler", "d.wav", duration=2, targets=[orad.Target(30, v, snr_db=0)], rng=10 + i)
        s = cc.open_wav("d.wav").speed_track(min_speed=0.5)[1]
        assert np.mean(s) == pytest.approx(abs(v), abs=0.05), name  # speed vs truth (sign lost)
    cc.synthesize_recording("doppler", "d2.wav", duration=2, rng=3,
                            targets=[orad.Target(10, 1.4, snr_db=0), orad.Target(40, -13.4, snr_db=6)])
    t, sp, db = cc.open_wav("d2.wav").doppler()
    assert np.mean([cc.peak_speed(sp, r, 0.5, 5) for r in db]) == pytest.approx(1.4, abs=0.05)
    assert np.mean([cc.peak_speed(sp, r, 5, 40) for r in db]) == pytest.approx(13.4, abs=0.05)
    # ranging: walker table
    walker = orad.Target(range=8, velocity=1.2, snr_db=0)
    cc.synthesize_recording("ranging", "r.wav", duration=12, targets=[walker, orad.Target(40, 0, snr_db=15)], rng=4)
    rec = cc.open_wav("r.wav")
    f = rec.follow(t_start=0.0, r_start=8.0)
    truth = walker.range + walker.velocity * f["t"]
    k = cc.coupling_offset(walker.velocity, rec.fmcw())
    assert k == pytest.approx(0.632, abs=0.002)
    assert np.all(np.abs(f["range_up"] - truth - k) < 0.12)  # up-ramp range = truth + coupling
    assert np.all(np.abs(f["range"] - truth) < 0.1)  # up+down: coupling-free range vs truth
    assert np.all(np.abs(f["range_rate"][1:] - 1.2) < 0.06)  # range rate vs truth
    assert np.all(np.abs(f["v_doppler"] - 1.2) < 0.08)  # triangle Doppler velocity vs truth
    # blind speeds: measured canceller gain vs |2 sin(2 pi v T / lambda)|
    wf = rec.fmcw()
    assert wf.wavelength / (2 * 0.04) == pytest.approx(1.53, abs=0.01)
    for v, lo, hi in [(1.0, 4.5, 5.5), (1.53, -25, -12), (2.0, 3.8, 4.8)]:
        cc.synthesize_recording("ranging", "b.wav", duration=3, targets=[orad.Target(15, v, snr_db=0)], rng=5)
        _, prof = cc.open_wav("b.wav").ranging()
        ax = wf.range_axis()
        sel = (ax > 10) & (ax < 25)
        pw = (np.abs(wf.range_compress(prof)) ** 2)[:, sel].max(1).mean()
        pm = (np.abs(wf.range_compress(prof[1:] - prof[:-1])) ** 2)[:, sel].max(1).mean()
        g = 10 * np.log10(pm / pw)
        assert lo < g < hi, (v, g)
        if v != 1.53:
            assert g == pytest.approx(20 * np.log10(abs(2 * np.sin(2 * np.pi * v * 0.04 / wf.wavelength))), abs=0.3)
    # SAR
    rail = np.arange(0, 2.44, 0.0508) - 1.22
    scene = [(-3, 25, 5), (4, 40, 5), (5.5, 40, 5), (0, 60, 8)]
    cc.synthesize_recording("sar", "s.wav", scatterers=scene, rail_positions=rail, ramps_per_position=4, rng=3)
    rs = cc.open_wav("s.wav")
    assert rs.mode == "sar"
    stops = rs.sar_stops()
    assert len(stops) == len(rail)
    xg, yg = np.arange(-10, 10, 0.05), np.arange(15, 70, 0.1)
    img = np.abs(sar.backproject(stops, rs.fmcw(), rail, xg, yg))
    for x0, y0, _ in scene:
        iy, ix = np.abs(yg - y0) < 2, np.abs(xg - x0) < 0.6
        sub = img[np.ix_(iy, ix)]
        j, i = np.unravel_index(np.argmax(sub), sub.shape)
        assert abs(xg[ix][i] - x0) < 0.1 and abs(yg[iy][j] - y0) < 0.15


def test_calibrate_sweep_from_reflector(tmp_path):
    kw = dict(duration=3, f_start=2.405e9, f_stop=2.487e9)
    cc.synthesize_recording("ranging", tmp_path / "a.wav", targets=[orad.Target(25, 0, snr_db=20),
                                                                     orad.Target(12, 0, snr_db=5)], rng=1, **kw)
    cc.synthesize_recording("ranging", tmp_path / "b.wav", targets=[orad.Target(25, 0, snr_db=20)], rng=2, **kw)
    a, b = cc.open_wav(tmp_path / "a.wav"), cc.open_wav(tmp_path / "b.wav")
    cal = cc.calibrate_sweep(a.ranging()[1], 12.0, empty_profiles=b.ranging()[1])
    assert cal["bandwidth_hz"] == pytest.approx(82e6, rel=0.005)


def test_guide_code_blocks_run(tmp_path, monkeypatch):
    """Every runnable ```python block of docs/coffeecan.md (MIT-file blocks only with the env var)."""
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "docs" / "coffeecan.md").read_text("utf-8"), re.S)
    assert len(blocks) >= 5
    ns: dict = {}
    for i, b in enumerate(blocks, 1):
        if b.startswith("# needs MIT") and not MIT_DIR:
            continue
        exec(compile(b, f"coffeecan.md [block {i}]", "exec"), ns)


# --------------------------------------------------------------------------- adapters + Studio


def test_device_adapters(tmp_path):
    from radarbench.devices import get_device, open_recording

    p = tmp_path / "r.wav"
    cc.synthesize_recording("ranging", p, duration=3, targets=[WALKER, WALL], swap_channels=True,
                            sync_polarity="inverted", rng=22)
    assert get_device("coffeecan-ranging").matches(p) and not get_device("coffeecan-doppler").matches(p)
    frames = list(open_recording(p, "coffeecan-ranging", ramps_per_frame=8))
    assert frames[0].raw.shape == (1, 8, 882) and frames[0].meta["polarity"] == "inverted"
    assert frames[1].t - frames[0].t == pytest.approx(8 * 0.04, abs=1e-3)
    wf = frames[0].waveform
    r, db = cc.range_time_intensity(frames[2].raw[0], wf)
    pk = cc.track_peak(r, db, 2.0)
    tt = frames[2].t + 0.04 * np.arange(1, 8)
    assert np.median(pk - (WALKER.range + WALKER.velocity * tt)) == pytest.approx(
        cc.coupling_offset(WALKER.velocity, wf), abs=0.3)
    with pytest.raises(ValueError, match="coffeecan-ranging"):
        list(open_recording(p, "coffeecan-doppler"))
    d = tmp_path / "d.wav"
    cc.synthesize_recording("doppler", d, duration=1, targets=[orad.Target(20, -6.0, snr_db=0)], fs=48000, rng=23)
    assert get_device("coffeecan-doppler").matches(d) and not get_device("coffeecan-ranging").matches(d)
    fr = list(open_recording(d, "coffeecan-doppler"))
    assert len(fr) == 10 and fr[0].raw.shape == (1, 4800, 1)
    p2 = orad.RadarPipeline(fr[0].waveform, orad.PipelineSettings())
    det = p2.process(fr[3].raw).detections
    assert det and min(abs(x.velocity - 6.0) for x in det) < 0.6  # speed vs truth
    with pytest.raises(ValueError, match="coffeecan-doppler"):
        list(open_recording(d, "coffeecan-ranging"))


def test_studio_batch_opens_coffeecan_wavs(tmp_path):
    """Studio's batch mode runs A vs B on coffee-can WAVs (ranging with swapped channels, Doppler)."""
    import subprocess
    import sys

    p = tmp_path / "r.wav"
    cc.synthesize_recording("ranging", p, duration=3, targets=[WALKER, WALL], swap_channels=True, rng=24)
    d = tmp_path / "d.wav"
    cc.synthesize_recording("doppler", d, duration=1, targets=[orad.Target(20, 6.0, snr_db=0)], rng=25)
    for path, dev in [(p, "coffeecan-ranging"), (d, "coffeecan-doppler")]:
        out = subprocess.run([sys.executable, "-m", "radarbench.studio", "--batch", "--file", str(path), "--device", dev],
                             capture_output=True, text=True, timeout=300, cwd=ROOT)
        assert out.returncode == 0, out.stdout + out.stderr
        assert "error" not in out.stdout.lower().split("metric")[0], out.stdout
        assert "n_frames" in out.stdout
    from radarbench.studio import core

    src = core.make_file_source(core.FileParams(kind="wav_ranging", path=str(p), ramps_per_frame=8, max_frames=3))
    assert src.waveform.n_chirps == 8


def test_studio_screenshot_of_coffeecan_wav(tmp_path):
    """The offscreen screenshot path opens the coffee-can recording (not a default scenario)."""
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    import subprocess
    import sys

    p = tmp_path / "r.wav"
    cc.synthesize_recording("ranging", p, duration=3, targets=[WALKER, WALL], rng=26)
    png = tmp_path / "shot.png"
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    out = subprocess.run([sys.executable, "-m", "radarbench.studio", "--screenshot", str(png), "--file", str(p),
                          "--device", "coffeecan-ranging"], capture_output=True, text=True, timeout=300, cwd=ROOT,
                         env=env)
    assert out.returncode == 0, out.stdout + out.stderr
    assert png.is_file() and png.stat().st_size > 10_000


# --------------------------------------------------------------------------- MIT's real recordings


def _mit(*parts):
    return os.path.join(MIT_DIR, *parts)


@pytest.mark.realdata
@needs_mit
def test_mit_ranging_example():
    rec = cc.open_wav(_mit("ranging_files", "running_outside_20ms.wav"), preset="mit_example", polarity="auto")
    assert rec.mode == "ranging" and rec.roles.sync == 0
    t, prof, info = rec.ranging(return_info=True)
    assert info["polarity_test"].polarity == "inverted"  # agrees with MIT's "input appears to be inverted"
    hi, lo = info["sync_high_low_s"]
    assert hi == pytest.approx(0.0213, abs=3e-4) and lo == pytest.approx(0.0212, abs=3e-4)
    f = rec.follow(t_start=46.0, r_start=38.0, t_stop=62.0, smooth_s=2.0)  # first runner coming back
    assert f["down_slope_ratio"] == pytest.approx(1.026, abs=0.006)
    assert np.all(f["range_rate"] < -1.0) and np.all(f["range_rate"] > -5.0)  # running pace, approaching
    assert np.all(f["v_doppler"] < 0)  # the independent Doppler velocity agrees in sign
    assert np.median(np.abs(f["v_doppler"] - f["range_rate"])) < 0.5
    assert f["range"][0] > 25 and f["range"][-1] < 10


@pytest.mark.realdata
@needs_mit
def test_mit_doppler_example():
    rec = cc.open_wav(_mit("doppler_files", "Off of Newton Exit 17.wav"), preset="mit_example")
    assert rec.mode == "doppler" and rec.roles.video == 1
    t, v, snr = rec.speed_track(min_speed=2.0, max_speed=40, upsample=4)
    strong = snr > 30
    assert strong.sum() > 150
    assert 7 < np.median(v[strong]) < 11 and v[strong].max() < 15  # plausible exit-ramp traffic speeds


@pytest.mark.realdata
@needs_mit
def test_mit_sar_example_stops():
    rec = cc.open_wav(_mit("sar_files", "towardswarehouse.wav"), preset="mit_example")
    assert rec.mode == "sar"
    stops = rec.sar_stops(max_stop_s=0.25)
    assert len(stops) > 20 and stops.shape[1] == 882


@pytest.mark.realdata
@needs_mit
def test_mit_files_through_the_device_readers_are_verified():
    """The coffee-can device readers are marked hardware-verified because, on MIT's own recordings, they
    deliver exactly what the proven decoder does (whose results match MIT's published figures)."""
    from radarbench.devices import get_device, open_recording
    f = _mit("ranging_files", "running_outside_20ms.wav")
    rec = cc.open_wav(f, preset="mit_example", polarity="auto", warn=False)
    t, prof, _ = rec.ranging(return_info=True)
    frames = list(open_recording(f, device="coffeecan-ranging", preset="mit_example", polarity="auto"))
    stack = np.concatenate([fr.raw[0] for fr in frames])
    assert np.array_equal(stack, prof[:len(stack)])
    assert frames[0].meta["polarity"] == "inverted"  # as MIT's notes say
    g = _mit("doppler_files", "Off of Newton Exit 17.wav")
    rec2 = cc.open_wav(g, preset="mit_example", warn=False)
    frs = list(open_recording(g, device="coffeecan-doppler", preset="mit_example"))
    block = frs[0].raw.size
    v = np.asarray(rec2.video)
    assert all(np.allclose(fr.raw.ravel(), v[k * block:(k + 1) * block] - v[k * block:(k + 1) * block].mean())
               for k, fr in enumerate(frs))
    assert get_device("coffeecan-ranging").hardware_verified and get_device("coffeecan-doppler").hardware_verified
