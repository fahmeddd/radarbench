"""Reviewer checks for round 7 (vital signs), independent of radarbench.vitals' own helpers.

* My own chest-motion I/Q generator (phase 4 pi d / lambda, DC offset, I/Q imbalance, noise).
* My own Kasa circle fit and arctangent demodulation as references.
* Real data (Schellenberger et al. 2020, 24 GHz CW, ECG): my own Pan-Tompkins-style R-peak detector
  gives the heart-rate truth. Data tests skip unless RADARBENCH_DATA_DIR/vitals (or
  RADARBENCH_VITALS_DIR) holds GDNxxxx/GDNxxxx_1_Resting.mat.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

V = pytest.importorskip("radarbench.vitals")
C = 299_792_458.0
LAM24 = C / 24e9


def _iq(d, dc=(0.0, 0.0), gain_imb=0.0, phase_imb_deg=0.0, snr_db=40.0, rng=None, phi0=0.3):
    """d = displacement TOWARD the radar, m -> I/Q with phase +4 pi d / lambda."""
    g = np.random.default_rng(rng)
    ph = 4 * np.pi * d / LAM24 + phi0
    i = np.cos(ph) + dc[0]
    q = (1 + gain_imb) * np.sin(ph + np.radians(phase_imb_deg)) + dc[1]
    s = 10 ** (-snr_db / 20) / math.sqrt(2)
    return i + s * g.standard_normal(len(d)) + 1j * (q + s * g.standard_normal(len(d)))


def _chest(t, f_b=0.25, a_b=4e-3, hr=72.0, a_h=0.3e-3):
    d = a_b * np.sin(2 * np.pi * f_b * t)
    for b in np.arange(0, t[-1] + 1, 60 / hr):
        d += a_h * np.exp(-0.5 * ((t - b) / 0.05) ** 2)
    return d


@pytest.mark.parametrize("dc,gi,pi_deg,a_b,tol_c,tol_um", [
    ((0.7, -0.4), 0.0, 0.0, 4e-3, 0.01, 15), ((0.7, -0.4), 0.15, 8.0, 4e-3, 0.01, 15),
    ((3.0, -2.0), 0.0, 0.0, 0.4e-3, 0.01, 15), ((3.0, -2.0), 0.15, 8.0, 0.4e-3, 0.25, 20)])
def test_displacement_and_dc_imbalance_correction(dc, gi, pi_deg, a_b, tol_c, tol_um):
    fs = 500.0
    t = np.arange(0, 60, 1 / fs)
    d = _chest(t, a_b=a_b)
    z = _iq(d, dc, gi, pi_deg, rng=2)
    zc, fit = V.correct_iq(z, "auto")
    assert abs(fit.center - complex(*dc)) < tol_c  # full circle exact; short arc + imbalance ~0.19
    dm = V.displacement_mm(zc, LAM24)
    err = dm - (-(d - d[0]) * 1e3)  # phase_sign -1: positive = away
    err -= err.mean()
    print(dc, gi, pi_deg, fit.center, np.sqrt(np.mean(err ** 2)) * 1e3, "um")
    assert np.sqrt(np.mean(err ** 2)) * 1e3 < tol_um  # noise floor at 40 dB SNR is ~7 um


def test_rates_vs_simulated_truth_random_cases():
    fs = 200.0
    t = np.arange(0, 60, 1 / fs)
    g = np.random.default_rng(7)
    eh, eb = [], []
    for k in range(25):
        hr, br = g.uniform(50, 110), g.uniform(10, 22)
        m = V.ChestMotion(duration_s=60, breathing_rate_bpm=br, heart_rate_bpm=hr, heart_amp_mm=0.3,
                          breathing_depth_mm=5, seed=k)
        vs = V.estimate_vitals(_iq(-m.displacement(t), dc=(0.5, 0.2), snr_db=30, rng=k), fs, LAM24)
        eh.append(vs.heart_rate_bpm - m.heart_rate_between(0, 60))
        eb.append(vs.breathing_rate_bpm - m.breathing_rate_between(0, 60))
    eh, eb = np.abs(eh), np.abs(eb)
    print("HR MAE", eh.mean(), "within5", np.mean(eh <= 5), "BR MAE", eb.mean())
    assert np.mean(eh <= 5) >= 0.95 and np.median(eh) < 1.0  # 40 cases: 100 %; 25 cases: 96 % (one miss); was 57 %
    assert eb.mean() < 0.6


@pytest.mark.parametrize("hr,br,shape", [(100, 19.8, "sine"), (80, 18.0, "sharp"), (55, 12.0, "sharp")])
def test_harmonic_rejection_does_not_eat_the_heart(hr, br, shape):
    """HR on a multiple of BR (5 x 19.8 = 99) with harmonic-free breathing, and HR between strong
    harmonics of a sharp (non-sinusoidal) breath."""
    fs = 500.0
    t = np.arange(0, 60, 1 / fs)
    fb = br / 60
    d = _chest(t, f_b=fb, a_b=6e-3 if shape == "sharp" else 3e-3, hr=hr, a_h=0.25e-3)
    if shape == "sharp":
        ph = (fb * t) % 1.0
        d = d - 6e-3 * np.sin(2 * np.pi * fb * t) + 6e-3 * np.where(ph < 0.35, ph / 0.35, np.exp(-(ph - 0.35) / 0.12))
    vs = V.estimate_vitals(_iq(d, dc=(0.5, 0.2), snr_db=30, rng=4), fs, LAM24)
    print(hr, br, vs.heart_rate_bpm, vs.breathing_rate_bpm, vs.quality)
    assert abs(vs.heart_rate_bpm - hr) < 3 and abs(vs.breathing_rate_bpm - br) < 1


@pytest.mark.parametrize("snr", [-5.0, 10.0])
def test_fmcw_range_bin_path(snr):
    import radarbench as rb
    from radarbench.simulate import Target, simulate_frame
    wf = rb.FMCW(fc=60e9, bandwidth=3e9, chirp_duration=50e-6, idle_time=10e-3 - 50e-6, sample_rate=2e6, n_samples=64,
                 n_chirps=3000)
    m = V.ChestMotion(duration_s=30, breathing_rate_bpm=14, heart_rate_bpm=66, heart_amp_mm=0.4,
                      breathing_depth_mm=4, seed=3)
    raw = simulate_frame(wf, [V.ChestTarget(range=1.2, motion=m, snr_db=snr), Target(range=2.5, snr_db=0)], rng=1)
    vs = V.vitals_from_fmcw(raw, wf)
    assert abs(vs.range_m - 1.2) <= wf.range_resolution
    assert abs(vs.heart_rate_bpm - m.heart_rate_between(0, 30)) < 3  # was 148 vs 65 at -5 dB before the fix
    assert abs(vs.breathing_rate_bpm - m.breathing_rate_between(0, 30)) < 1
    # my own phase from the chest bin: displacement follows truth
    rp = np.fft.fft(raw[0] * np.hanning(64)[None, :], axis=-1)
    z = np.conj(rp[:, vs.range_bin])
    A = np.column_stack([z.real, z.imag, np.ones(len(z))])
    D, E, _ = np.linalg.lstsq(A, -(np.abs(z) ** 2), rcond=None)[0]
    d = -wf.wavelength / (4 * np.pi) * np.unwrap(np.angle(z - complex(-D / 2, -E / 2)))
    tt = np.arange(wf.n_chirps) * wf.pri
    assert np.corrcoef(d, m.displacement(tt))[0, 1] > 0.99


# --------------------------------------------------------------------------
# real data: Schellenberger et al. 2020 (CC BY 4.0), never committed
# --------------------------------------------------------------------------

def _vitals_dir():
    for p in (os.environ.get("RADARBENCH_VITALS_DIR"),
              os.path.join(os.environ["RADARBENCH_DATA_DIR"], "vitals") if os.environ.get("RADARBENCH_DATA_DIR") else None):
        if p and Path(p, "GDN0001", "GDN0001_1_Resting.mat").exists():
            return Path(p)
    return None


needs_data = pytest.mark.skipif(_vitals_dir() is None, reason="clinical vitals data not found (RADARBENCH_DATA_DIR)")


def _my_r_peaks(ecg, fs):
    """Pan & Tompkins (1985) style: 5-15 Hz band-pass, derivative^2, 150 ms integration, peaks >= 300 ms apart."""
    from scipy import signal
    ecg = np.asarray(ecg, float).ravel()
    b, a = signal.butter(3, [5 / (fs / 2), 15 / (fs / 2)], "band")
    x = signal.filtfilt(b, a, ecg)
    if np.percentile(x, 99.9) < -np.percentile(x, 0.1):
        x = -x
    e = np.convolve(np.gradient(x) ** 2, np.ones(int(0.15 * fs)) / int(0.15 * fs), "same")
    pk, _ = signal.find_peaks(e, distance=int(0.3 * fs), height=np.percentile(e, 90) * 0.3)
    keep = [p for i, p in enumerate(pk) if e[p] > 0.3 * np.median(e[pk[max(0, i - 10):i + 10]])]
    h = int(0.075 * fs)
    return np.unique([p - h + int(np.argmax(x[max(0, p - h):p + h])) for p in keep]) / fs


@pytest.mark.realdata
@needs_data
@pytest.mark.parametrize("subject", ["GDN0001", "GDN0008", "GDN0010"])
def test_real_heart_rate_vs_my_ecg_truth(subject):
    """Measured (20 s windows vs my ECG): GDN0001 MAE 0.6, GDN0008 2.4, GDN0010 0.2 bpm (before the fix,
    0008 and 0010 read twice the true rate)."""
    import scipy.io as sio
    m = sio.loadmat(str(_vitals_dir() / subject / f"{subject}_1_Resting.mat"))
    fs = float(m["fs_radar"].squeeze())
    r = _my_r_peaks(m["tfm_ecg2"], float(m["fs_ecg"].squeeze()))
    rr, tm = np.diff(r), r[1:]
    vs = V.estimate_vitals(m["radar_i"].ravel() + 1j * m["radar_q"].ravel(), fs, LAM24, segment_s=60)
    T = vs.heart_track
    err = []
    for tc, b in zip(T.times_s, T.rate_bpm):
        w = (tm >= tc - T.window_s / 2) & (tm < tc + T.window_s / 2) & (rr > 0.3) & (rr < 2)
        if w.sum() >= 5 and np.isfinite(b):
            err.append(b - 60 / np.median(rr[w]))
    err = np.array(err)
    whole = 60 / np.median(rr)
    print(subject, "bias", err.mean(), "MAE", np.abs(err).mean(), "within5", np.mean(np.abs(err) <= 5))
    assert abs(vs.heart_rate_bpm - whole) < 3
    assert np.abs(err).mean() < 3.0 and np.mean(np.abs(err) <= 5) > 0.85
    assert np.mean(np.abs(err) > 0.4 * whole) < 0.02  # no octave (2x / half) errors


@pytest.mark.realdata
@needs_data
def test_their_ecg_truth_matches_mine():
    vc = pytest.importorskip("radarbench.validation.vitals_clinical")
    import scipy.io as sio
    for subject in ("GDN0001", "GDN0004", "GDN0010"):
        p = _vitals_dir() / subject / f"{subject}_1_Resting.mat"
        m = sio.loadmat(str(p))
        fe = float(m["fs_ecg"].squeeze())
        mine = _my_r_peaks(m["tfm_ecg2"], fe)
        theirs = np.asarray(vc.ecg_beats(vc.load_recording(p))[0], float)
        theirs = theirs / fe if theirs.max() > 1e4 else theirs
        d = np.array([np.min(np.abs(theirs - x)) for x in mine])
        assert len(theirs) == pytest.approx(len(mine), rel=0.02) and np.mean(d < 0.05) > 0.97
