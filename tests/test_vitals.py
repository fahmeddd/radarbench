"""Vital signs from radar phase (radarbench.vitals): every check is against theory or known truth.

Simulations use fixed seeds. The real-data tests at the bottom use the clinical
dataset of Schellenberger et al. 2020 and SKIP unless it is found under
``$RADARBENCH_DATA_DIR/vitals`` (or ``$RADARBENCH_VITALS_DIR``); see docs/validation.md.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import radarbench as orad
from radarbench import vitals as vs
from radarbench.simulate import Target, simulate_frame

FS = 200.0
DUR = 60.0


def cw(fc=24e9, fs=FS, dur=DUR):
    return orad.CWDoppler(fc=fc, sample_rate=fs, n_samples=int(fs * dur))


def chest_iq(motion, snr_db=30.0, fc=24e9, seed=0, fs=FS):
    radar = cw(fc, fs, motion.duration_s)
    z = simulate_frame(radar, [vs.ChestTarget(0.5, motion, snr_db=snr_db)], rng=seed)[0, :, 0]
    return z, radar


def true_mm(motion, n, fs=FS):
    d = motion.displacement(np.arange(n) / fs) * 1e3
    return d - d[0]


# -----------------------------------------------------------------------------
# displacement: amplitude, phase, lambda / (4 pi) scaling, noise vs SNR
# -----------------------------------------------------------------------------

def test_displacement_matches_truth_in_amplitude_and_phase():
    m = vs.ChestMotion(DUR, seed=1)
    z, radar = chest_iq(m, snr_db=40)
    d = vs.displacement_mm(z, radar.wavelength)
    truth = true_mm(m, len(z))
    slope, offset = np.polyfit(truth, d, 1)
    assert slope == pytest.approx(1.0, abs=0.005)           # amplitude
    xc = np.correlate(d - d.mean(), truth - truth.mean(), "full")
    assert np.argmax(xc) - (len(d) - 1) == 0                  # phase: no time shift
    # the heartbeat alone (0.3 mm) is recovered too
    h = vs.bandpass(d, FS, 0.7, 8.0)
    ht = vs.bandpass(truth, FS, 0.7, 8.0)
    assert np.corrcoef(h, ht)[0, 1] > 0.98


def test_phase_scales_as_4pi_over_lambda_and_displacement_does_not_depend_on_frequency():
    m = vs.ChestMotion(DUR, seed=2)
    swings, disp = [], []
    for fc in (10e9, 24e9, 60e9):
        z, radar = chest_iq(m, snr_db=50, fc=fc)
        ph = vs.demodulate(z)
        swings.append(np.ptp(ph))
        disp.append(vs.displacement_mm(z, radar.wavelength))
        # theory: delta phi = 4 pi d / lambda
        assert np.ptp(ph) == pytest.approx(4 * np.pi * np.ptp(true_mm(m, len(z))) * 1e-3 / radar.wavelength,
                                           rel=0.01)
    assert swings[1] / swings[0] == pytest.approx(2.4, rel=0.01)
    assert swings[2] / swings[1] == pytest.approx(2.5, rel=0.01)
    for d in disp[1:]:
        assert np.std(d - disp[0]) < 0.01  # mm


@pytest.mark.parametrize("snr_db", [20.0, 30.0, 40.0])
def test_displacement_noise_follows_phase_noise_theory(snr_db):
    """Phase noise of a tone at SNR (noise power 1) is 1/sqrt(2 SNR) rad, so d noise = lambda/(4 pi) of that."""
    m = vs.ChestMotion(DUR, seed=3)
    z, radar = chest_iq(m, snr_db=snr_db)
    err = vs.displacement_mm(z, radar.wavelength) - true_mm(m, len(z))
    theory = radar.wavelength / (4 * np.pi) / math.sqrt(2 * 10 ** (snr_db / 10)) * 1e3
    assert np.std(err) == pytest.approx(theory, rel=0.1)
    # and the measured echo SNR agrees with what was simulated
    assert vs.iq_snr_db(z) == pytest.approx(snr_db, abs=1.0)


# -----------------------------------------------------------------------------
# I/Q conditioning: DC offset and imbalance
# -----------------------------------------------------------------------------

def test_circle_fit_removes_dc_offset_bias():
    m = vs.ChestMotion(DUR, breathing_depth_mm=3.0, seed=4)
    z, radar = chest_iq(m, snr_db=35)
    truth = true_mm(m, len(z))
    amp = np.sqrt(10 ** 3.5)
    zb = z + complex(1.5 * amp, -0.8 * amp)  # a static reflector: 1.7 x the chest echo
    raw_err = np.std(vs.displacement_mm(zb, radar.wavelength) - truth)
    zc, fit = vs.correct_iq(zb, "circle")
    fixed_err = np.std(vs.displacement_mm(zc, radar.wavelength) - truth)
    assert fit.center.real == pytest.approx(1.5 * amp, rel=0.01)
    assert fit.center.imag == pytest.approx(-0.8 * amp, rel=0.01)
    assert raw_err > 0.5            # mm: badly distorted without correction
    assert fixed_err < 0.02         # mm: back to the noise floor
    # amplitude bias of the breathing swing
    assert np.ptp(vs.displacement_mm(zc, radar.wavelength)) == pytest.approx(np.ptp(truth), rel=0.02)


def test_ellipse_fit_recovers_known_imbalance_and_circle_fit_cannot():
    m = vs.ChestMotion(DUR, seed=5)
    z, radar = chest_iq(m, snr_db=35)
    truth = true_mm(m, len(z))
    amp = np.sqrt(10 ** 3.5)
    zb = vs.apply_iq_imbalance(z, dc=complex(0.7 * amp, 0.4 * amp), amplitude_imbalance=1.25,
                               phase_imbalance_deg=12.0)
    zc, fit = vs.correct_iq(zb, "ellipse")
    assert fit.amplitude_imbalance == pytest.approx(1.25, rel=0.01)
    assert fit.phase_imbalance_deg == pytest.approx(12.0, abs=0.3)
    assert fit.center.real == pytest.approx(0.7 * amp, rel=0.02)
    err_ellipse = np.std(vs.displacement_mm(zc, radar.wavelength) - truth)
    err_circle = np.std(vs.displacement_mm(vs.correct_iq(zb, "circle")[0], radar.wavelength) - truth)
    assert err_ellipse < 0.02 < 0.05 < err_circle
    assert isinstance(vs.correct_iq(zb, "auto")[1], vs.EllipseFit)  # trace covers > 180 deg -> ellipse


def test_auto_uses_circle_on_a_short_arc():
    m = vs.ChestMotion(DUR, breathing_depth_mm=0.8, heart_amp_mm=0.1, seed=6)  # ~45 degrees of arc
    z, radar = chest_iq(m, snr_db=40)
    zb = z + 3 * np.sqrt(1e4)
    zc, fit = vs.correct_iq(zb, "auto")
    assert isinstance(fit, vs.CircleFit) and fit.arc_deg < 180
    assert np.std(vs.displacement_mm(zc, radar.wavelength) - true_mm(m, len(z))) < 0.02


# -----------------------------------------------------------------------------
# rates on clean simulations: +/- 1 per minute
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("hr, br, seed", [(58.0, 12.0, 10), (72.0, 15.0, 11), (95.0, 20.0, 12)])
def test_rates_within_one_per_minute_on_clean_simulation(hr, br, seed):
    m = vs.ChestMotion(DUR, breathing_rate_bpm=br, heart_rate_bpm=hr, seed=seed)
    z, radar = chest_iq(m, snr_db=30, seed=seed)
    v = vs.estimate_vitals(z, FS, radar.wavelength)
    assert abs(v.heart_rate_bpm - m.true_heart_rate_bpm) <= 1.0
    assert abs(v.breathing_rate_bpm - m.true_breathing_rate_bpm) <= 1.0
    assert abs(v.heart_autocorr.rate_bpm - m.true_heart_rate_bpm) <= 2.0
    assert v.quality == "good"
    # the short-time track follows the windowed truth
    tr = v.heart_track
    truth = np.array([m.heart_rate_between(c - tr.window_s / 2, c + tr.window_s / 2) for c in tr.times_s])
    assert np.median(np.abs(tr.rate_bpm - truth)) < 1.5
    # beat-to-beat intervals (the radar pulse lags the beat by a fixed delay, so intervals match)
    from radarbench.validation.vitals_clinical import ibi_agreement
    bt = m.beat_times_s[(m.beat_times_s > 1) & (m.beat_times_s < DUR - 1)]
    ibi = ibi_agreement(v.beat_times_s, bt)
    assert ibi["coverage"] > 0.95 and ibi["rmse_ms"] < 20


def test_rate_estimators_individually():
    fs = 50.0
    t = np.arange(int(40 * fs)) / fs
    x = np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.sin(2 * np.pi * 2.4 * t + 1)
    assert vs.spectral_rate(x, fs).rate_bpm == pytest.approx(72.0, abs=0.2)
    assert vs.autocorr_rate(x, fs).rate_bpm == pytest.approx(72.0, abs=0.5)
    tr = vs.track_rate(x, fs, window_s=10, hop_s=2)
    assert np.all(np.abs(tr.rate_bpm - 72.0) < 0.5)


def test_noise_and_snr_dependence():
    """Accurate at high SNR; at very low SNR the rates are wrong, and then the label says so."""
    m = vs.ChestMotion(DUR, seed=4)
    errs = {}
    for snr in (30.0, 20.0, -10.0):
        e, labels = [], []
        for seed in range(3):
            z, radar = chest_iq(m, snr_db=snr, seed=seed)
            v = vs.estimate_vitals(z, FS, radar.wavelength)
            e.append(abs(v.heart_rate_bpm - m.true_heart_rate_bpm))
            labels.append(v.quality)
        errs[snr] = (max(e), labels)
    assert errs[30.0][0] < 1.0 and set(errs[30.0][1]) == {"good"}
    assert errs[20.0][0] < 1.0
    assert set(errs[-10.0][1]) == {"poor"}  # whatever it measured, it does not claim it


def test_scipy_and_numpy_bandpass_agree(monkeypatch):
    pytest.importorskip("scipy")
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal(3000)) * 0.01 + np.sin(np.arange(3000) / 50 * 2 * np.pi * 1.1)
    a = vs.bandpass(x, 50.0, 0.7, 3.0)
    monkeypatch.setattr(vs, "_USE_SCIPY", False)
    b = vs.bandpass(x, 50.0, 0.7, 3.0)
    core = slice(500, -500)
    assert np.std(a[core] - b[core]) < 0.05 * np.std(a[core])


# -----------------------------------------------------------------------------
# breathing harmonics must not pass for a heartbeat
# -----------------------------------------------------------------------------

def test_breathing_harmonic_is_not_mistaken_for_the_heartbeat():
    # quick in-breath (25 % of the cycle), deep breathing: strong harmonics at k x 0.25 Hz
    m = vs.ChestMotion(DUR, breathing_rate_bpm=15.0, breathing_depth_mm=8.0, inhale_fraction=0.25,
                       breathing_rate_jitter=0.0, heart_rate_bpm=82.0, heart_amp_mm=0.15, seed=20)
    z, radar = chest_iq(m, snr_db=30)
    d = vs.displacement_mm(z, radar.wavelength)
    # the trap: in the plain heart band the strongest peak is a breathing harmonic (k = 3, 4, ...)
    naive = vs.spectral_rate(vs.bandpass(d, FS, *vs.HEART_BAND), FS)
    k = naive.freq_hz / (m.true_breathing_rate_bpm / 60)
    assert abs(k - round(k)) < 0.05 and round(k) >= 3
    assert abs(naive.rate_bpm - m.true_heart_rate_bpm) > 5
    # the estimator subtracts the breathing harmonics and finds the heart
    v = vs.estimate_vitals(z, FS, radar.wavelength)
    assert abs(v.heart_rate_bpm - m.true_heart_rate_bpm) <= 1.0


def test_heart_rate_on_a_breathing_multiple_survives():
    """Hard rejection would throw this heart away (HR = 5 x BR); harmonic subtraction keeps it."""
    m = vs.ChestMotion(DUR, breathing_rate_bpm=20.0, heart_rate_bpm=100.0, inhale_fraction=0.5,
                       breathing_rate_jitter=0.02, seed=21)
    z, radar = chest_iq(m, snr_db=30)
    v = vs.estimate_vitals(z, FS, radar.wavelength)
    assert abs(v.heart_rate_bpm - m.true_heart_rate_bpm) <= 2.0


def test_heart_rate_sweep_and_honest_labels():
    """40 random people: >= 90 % within 5 /min, and no miss labelled "good"."""
    rng = np.random.default_rng(7)
    ok, bad_good = 0, 0
    for i in range(40):
        hr, br, fi = rng.uniform(50, 110), rng.uniform(10, 22), rng.uniform(0.3, 0.6)
        m = vs.ChestMotion(DUR, breathing_rate_bpm=br, heart_rate_bpm=hr, inhale_fraction=fi, seed=i)
        z, radar = chest_iq(m, snr_db=30, seed=i)
        v = vs.estimate_vitals(z, FS, radar.wavelength)
        if abs(v.heart_rate_bpm - m.true_heart_rate_bpm) <= 5:
            ok += 1
        elif v.quality == "good":
            bad_good += 1
    assert ok >= 36 and bad_good == 0


def test_octave_disagreement_is_labelled_poor():
    """A pure 2f tone in the heart band plus a weak f: if spectral and autocorrelation split f / 2f, quality is poor."""
    fs = 100.0
    t = np.arange(int(60 * fs)) / fs
    rng = np.random.default_rng(0)
    d = 3 * np.sin(2 * np.pi * 0.25 * t) + 0.1 * np.sin(2 * np.pi * 2.0 * t) + 0.12 * np.sin(2 * np.pi * 1.0 * t)
    d = d + 0.02 * rng.standard_normal(len(t))
    v = vs.estimate_vitals(None, fs, 0.0125, displacement=d)
    if "octave_ambiguous" in v.flags:
        assert v.quality == "poor"
    else:  # the estimators agreed; then the answer is one of the two tones
        assert min(abs(v.heart_rate_bpm - 60), abs(v.heart_rate_bpm - 120)) < 2


# -----------------------------------------------------------------------------
# body motion, FMCW, the effects hook
# -----------------------------------------------------------------------------

def test_body_motion_is_flagged():
    m = vs.ChestMotion(DUR, body_motion_per_min=6, body_motion_mm=15.0, seed=30)
    z, radar = chest_iq(m, snr_db=30)
    v = vs.estimate_vitals(z, FS, radar.wavelength)
    big = [(a, b) for a, b, mm in m.motion_events_s if abs(mm) >= 5.0]  # >= 5 mm: clearly beyond breathing
    assert len(big) >= 3
    flagged = 0
    for a, b in big:
        sel = (v.time_s >= a) & (v.time_s <= b)
        flagged += v.motion[sel].mean() > 0.5
    assert flagged >= len(big) - 1
    assert v.quality != "good"
    calm = vs.estimate_vitals(*chest_iq(vs.ChestMotion(DUR, seed=30), snr_db=30)[:1], FS, radar.wavelength)
    assert calm.motion_fraction < 0.05


def fmcw(n_chirps=1200):
    # 60 GHz, 2 GHz sampled sweep -> 7.5 cm range bins; one chirp every 50 ms (20 Hz slow time)
    return orad.FMCW(fc=60e9, bandwidth=2.0e9, chirp_duration=64e-6, idle_time=50e-3 - 64e-6, sample_rate=2e6,
                     n_samples=128, n_chirps=n_chirps)


def test_fmcw_picks_the_chest_bin_not_the_strongest_reflector():
    wf = fmcw()
    m = vs.ChestMotion(wf.dwell_time, seed=40)
    wall = Target(2.0, 0.0, snr_db=20.0)  # 20 dB stronger than the chest, but static
    chest = vs.ChestTarget(1.0, m, snr_db=0.0)
    raw = simulate_frame(wf, [chest, wall], rng=1)
    ranges = wf.range_axis()
    strongest = int(np.argmax(np.abs(wf.range_compress(raw)[0]).mean(axis=0)))
    assert abs(ranges[strongest] - 2.0) < wf.range_resolution  # a power pick would choose the wall
    v = vs.vitals_from_fmcw(raw, wf)
    assert abs(v.range_m - 1.0) <= wf.range_resolution
    assert v.range_bin == int(np.argmin(np.abs(ranges - 1.0)))
    assert abs(v.heart_rate_bpm - m.true_heart_rate_bpm) <= 1.0
    assert abs(v.breathing_rate_bpm - m.true_breathing_rate_bpm) <= 1.0
    # the displacement in the chest bin follows lambda/(4 pi) at the sweep's centre frequency
    truth = true_mm(m, wf.n_chirps, fs=1 / wf.pri)
    truth = vs._detrend(truth)
    est = vs._detrend(v.displacement_mm)
    assert np.polyfit(truth, est, 1)[0] == pytest.approx(1.0, abs=0.03)


def test_chest_effect_equals_chest_target():
    radar = cw(dur=20)
    m = vs.ChestMotion(20, seed=50)
    a = simulate_frame(radar, [vs.ChestTarget(0.8, m, snr_db=20)], noise=False)
    b = simulate_frame(radar, [], effects=[vs.ChestEffect(0.8, m, snr_db=20)], noise=False)
    assert np.max(np.abs(a - b)) < 1e-6 * np.max(np.abs(a))
    wf = fmcw(400)
    m2 = vs.ChestMotion(wf.dwell_time, seed=51)
    a = simulate_frame(wf, [vs.ChestTarget(1.0, m2, snr_db=10)], noise=False)
    b = simulate_frame(wf, [], effects=[vs.ChestEffect(1.0, m2, snr_db=10)], noise=False)
    # FMCW: the effect turns each chirp's phase at the sweep's centre frequency, which is what the
    # range FFT measures; the target is exact sample by sample. After range compression they agree.
    za, ka, _, fs = vs.fmcw_slow_time(a, wf)
    zb, kb, _, _ = vs.fmcw_slow_time(b, wf)
    assert ka == kb
    da, db = vs.displacement_mm(za, wf.wavelength), vs.displacement_mm(zb, wf.wavelength)
    assert np.std(da - db) < 0.01 * np.std(da)


def test_chest_motion_truth_and_sampled_motion():
    m = vs.ChestMotion(DUR, heart_rate_bpm=60.0, hrv_ms=30.0, rsa_ms=20.0, seed=60)
    ibi = m.beat_intervals_s()
    assert ibi.mean() == pytest.approx(1.0, abs=0.02)
    assert 0.02 < ibi.std() < 0.06
    d = m.displacement(np.arange(0, DUR, 0.01))
    assert 4.0 < np.ptp(m.breathing(np.arange(0, DUR, 0.01))) * 1e3 < 7.0  # about 5 mm peak to peak
    assert 0.25 < np.ptp(m.heart(np.arange(0, DUR, 0.01))) * 1e3 < 0.45
    s = vs.SampledMotion(d, 100.0)
    assert s.displacement(12.345) == pytest.approx(float(m.displacement(12.345)), abs=1e-6)
    assert vs.ChestTarget(1.0, s, snr_db=10).at(5.0).range == pytest.approx(1.0 + float(m.displacement(5.0)))


def test_result_object_is_studio_friendly():
    import json
    m = vs.ChestMotion(30, seed=70)
    z, radar = chest_iq(m)
    v = vs.estimate_vitals(z, FS, radar.wavelength)
    d = v.to_dict()
    json.dumps(d)
    assert d["quality"] in ("good", "fair", "poor") and "heart_rate_bpm" in d
    assert "breathing" in v.summary() and "heart" in v.summary()


# -----------------------------------------------------------------------------
# ECG truth detector (synthetic ECG, no data needed)
# -----------------------------------------------------------------------------

def test_r_peak_detector_on_synthetic_ecg():
    from radarbench.validation.vitals_clinical import detect_r_peaks
    fs = 1000.0
    rng = np.random.default_rng(3)
    rr = 0.85 + 0.05 * rng.standard_normal(80)
    beats = 0.5 + np.cumsum(rr)
    t = np.arange(int((beats[-1] + 1) * fs)) / fs
    ecg = 0.2 * np.sin(2 * np.pi * 0.2 * t) + 0.01 * rng.standard_normal(len(t))
    for b in beats:
        ecg += np.exp(-0.5 * ((t - b) / 0.008) ** 2)                  # R spike
        ecg -= 0.2 * np.exp(-0.5 * ((t - b - 0.03) / 0.01) ** 2)      # S dip
        ecg += 0.35 * np.exp(-0.5 * ((t - b - 0.28) / 0.04) ** 2)     # T wave
    for sign in (1, -1):  # either lead polarity
        r = detect_r_peaks(sign * ecg, fs)
        assert len(r) == len(beats)
        assert np.max(np.abs(r - beats)) < 0.006


# -----------------------------------------------------------------------------
# real data (skipped without the dataset)
# -----------------------------------------------------------------------------

def _vc():
    from radarbench.validation import vitals_clinical as vc
    return vc


needs_data = pytest.mark.skipif(_vc().data_dir() is None,
                                reason="clinical vital-signs data not found under RADARBENCH_DATA_DIR/vitals")


@pytest.mark.realdata
@needs_data
def test_real_loader_reads_and_bridges_gaps():
    pytest.importorskip("scipy")
    vc = _vc()
    recs = vc.list_recordings()
    assert {r["scenario"] for r in recs} <= {"Resting", "Apnea"} and len(recs) >= 1
    rec = vc.load_recording(recs[0]["path"])
    assert rec.fs_radar == 2000 and len(rec.ecg[0]) == len(rec.iq)
    assert np.all(np.isfinite(rec.iq)) and np.all(np.isfinite(rec.ecg[0]))


@pytest.mark.realdata
@needs_data
@pytest.mark.parametrize("subject", ["GDN0001", "GDN0004", "GDN0010"])
def test_real_resting_heart_rate_and_intervals(subject):
    pytest.importorskip("scipy")
    vc = _vc()
    items = [r for r in vc.list_recordings(scenarios=("Resting",)) if r["subject"] == subject]
    if not items:
        pytest.skip(f"{subject} not downloaded")
    res = vc.evaluate_recording(vc.load_recording(items[0]["path"]))
    e = res["hr_track_err"]
    assert e["n"] > 100 and e["mae"] < 1.5 and e["within"] > 0.95 and e["octave"] == 0
    assert res["ibi"]["rmse_ms"] < 40 and res["ibi"]["coverage"] > 0.9
    assert res["br_err"]["within"] > 0.9  # breathing vs thoracic impedance, +/- 2 /min


@pytest.mark.realdata
@needs_data
def test_real_all_recordings_pooled():
    pytest.importorskip("scipy")
    vc = _vc()
    res = vc.evaluate()
    rest = vc.pooled(res, "Resting")
    if rest["recordings"] < 10:
        pytest.skip("needs all ten resting recordings")
    assert rest["hr_track"]["within"] > 0.88 and rest["hr_track"]["mae"] < 2.5
    assert rest["hr_track"]["octave"] < 0.01          # no 2x / half-rate windows
    assert abs(rest["hr_track"]["bias"]) < 1.0
    assert rest["ibi"]["within_50ms"] > 0.85
    assert rest["br"]["within"] > 0.85
    for r in res:  # every recording's ECG truth exists (one Apnea file has NaN gaps)
        assert r["n_r_peaks"] > 50
