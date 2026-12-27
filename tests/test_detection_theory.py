"""Detection theory: every result is checked against an independent prediction.

Predictions used: SciPy's incomplete gamma / non-central chi-square (when
installed), direct numerical integration of the Rician density, the textbook
closed forms, Monte Carlo with >= 1e5 trials (5-sigma binomial bounds) and
published table values.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

from radarbench import budget
from radarbench import detection_theory as dt

ROOT = Path(__file__).resolve().parents[1]
N_MC = 100_000


def _within_mc(p_exact, p_mc, n, k=5.0, floor=0.0):
    sigma = math.sqrt(max(p_exact * (1 - p_exact), 1e-12) / n)
    return abs(p_mc - p_exact) <= k * sigma + floor


# ---- thresholds and the incomplete gamma -----------------------------------


def test_threshold_single_pulse_closed_form():
    # One pulse: noise power is exponential, Pfa = exp(-T).
    for pfa in (1e-2, 1e-6, 1e-12):
        assert dt.threshold_from_pfa(pfa, 1) == pytest.approx(-math.log(pfa), rel=1e-14)


def test_threshold_round_trip_and_scipy():
    for n in (1, 2, 5, 30, 400):
        for pfa in (1e-3, 1e-6, 1e-10):
            t = dt.threshold_from_pfa(pfa, n)
            assert dt.pfa_from_threshold(t, n) == pytest.approx(pfa, rel=1e-9)
    sp = pytest.importorskip("scipy.special")
    for a in (0.5, 1, 3.7, 20, 150):
        for x in (0.01, 1.0, 5.0, 25.0, 200.0):
            assert dt.gamma_q(a, x) == pytest.approx(sp.gammaincc(a, x), rel=1e-10, abs=1e-300)
            assert dt.gamma_p(a, x) == pytest.approx(sp.gammainc(a, x), rel=1e-10, abs=1e-300)


# ---- Swerling 0: Marcum Q --------------------------------------------------


def test_steady_single_pulse_matches_rician_integral():
    """N = 1: Pd = integral over z > T of exp(-(z + s)) I0(2 sqrt(s z)) dz (Rician power density)."""
    for snr_db in (0.0, 8.0, 13.0):
        s = 10 ** (snr_db / 10)
        t = dt.threshold_from_pfa(1e-6, 1)
        z = np.linspace(t, t + 40 + 6 * s, 400_001)
        f = np.exp(-(z + s) - 2 * np.sqrt(s * z)) * np.i0(2 * np.sqrt(s * z)) * np.exp(2 * np.sqrt(s * z))
        ref = float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(z)))
        assert dt.probability_of_detection(snr_db, 1e-6) == pytest.approx(ref, rel=1e-6)


def test_steady_matches_noncentral_chi_square():
    st = pytest.importorskip("scipy.stats")
    for n in (1, 4, 16, 100):
        for snr_db in (-5.0, 3.0, 10.0):
            s = 10 ** (snr_db / 10)
            t = dt.threshold_from_pfa(1e-6, n)
            ref = st.ncx2.sf(2 * t, 2 * n, 2 * n * s)
            assert dt.probability_of_detection(snr_db, 1e-6, n) == pytest.approx(ref, rel=1e-7, abs=1e-14)


# ---- closed forms vs series -------------------------------------------------


@pytest.mark.parametrize("case", [1, 2, 3, 4])
def test_closed_forms_agree_with_series(case):
    for n in (1, 2, 3, 5, 10, 30):
        for snr_db in (0.0, 6.0, 12.0, 20.0):
            a = dt.probability_of_detection(snr_db, 1e-6, n, case)
            b = dt.pd_closed_form(snr_db, 1e-6, n, case)
            assert a == pytest.approx(b, abs=1e-11)


# ---- Monte Carlo -----------------------------------------------------------


@pytest.mark.parametrize("case", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("integration", ["noncoherent", "coherent"])
def test_monte_carlo(case, integration):
    snr_db, pfa, n = 5.0, 1e-4, 8
    exact = dt.probability_of_detection(snr_db, pfa, n, case, integration)
    mc = dt.monte_carlo_pd(snr_db, pfa, n, case, integration, n_trials=N_MC, seed=10 * case + len(integration))
    # Case 4 coherent uses a moment-matched approximation (exact at N = 1).
    floor = 0.015 if (case == 4 and integration == "coherent") else 0.0
    assert _within_mc(exact, mc, N_MC, floor=floor), (exact, mc)


def test_monte_carlo_false_alarm_rate():
    """SNR -> 0: the detector only fires on noise, at the requested rate."""
    mc = dt.monte_carlo_pd(-200.0, 1e-2, 4, 0, n_trials=200_000, seed=3)
    assert _within_mc(1e-2, mc, 200_000)


def test_coherent_pulse_to_pulse_gets_no_gain():
    """Random phase every pulse: the coherent sum's echo power grows like the noise (no SNR gain)."""
    for n in (2, 16):
        assert dt.probability_of_detection(10.0, 1e-6, n, 2, "coherent") == pytest.approx(
            dt.probability_of_detection(10.0, 1e-6, 1, 1), rel=1e-12)
    # ... while a scan-to-scan target gains exactly N.
    assert dt.probability_of_detection(10.0, 1e-6, 10, 1, "coherent") == pytest.approx(
        dt.probability_of_detection(20.0, 1e-6, 1, 1), rel=1e-12)


# ---- published values and limits -------------------------------------------


def test_published_required_snr_single_pulse():
    # Pd = 0.9, Pfa = 1e-6, N = 1 (Richards 2014 ch. 6; Skolnik 2001 Fig. 2.7 / 2.23).
    assert dt.required_snr_db(0.9, 1e-6, 1, 0) == pytest.approx(13.2, abs=0.05)
    assert dt.required_snr_db(0.9, 1e-6, 1, 1) == pytest.approx(21.1, abs=0.06)
    # Swerling 1, N = 1 has an exact inverse: Pd = Pfa^(1/(1+snr)).
    exact = 10 * math.log10(math.log(1e-6) / math.log(0.9) - 1)
    assert dt.required_snr_db(0.9, 1e-6, 1, 1) == pytest.approx(exact, abs=1e-6)
    assert dt.required_snr_db(0.9, 1e-6, 1, 3) == pytest.approx(17.3, abs=0.05)


def test_published_fluctuation_loss():
    # Skolnik (2001) Fig. 2.23: at Pd = 0.9 about 8 dB for cases 1/2 and 4 dB for cases 3/4 (N = 1).
    assert dt.fluctuation_loss_db(0.9, 1e-6, 1, 1) == pytest.approx(8.0, abs=0.3)
    assert dt.fluctuation_loss_db(0.9, 1e-6, 1, 3) == pytest.approx(4.1, abs=0.3)
    assert dt.fluctuation_loss_db(0.9, 1e-6, 1, 0) == 0.0
    # At low Pd a fluctuating target can be *easier* (it sometimes flares up).
    assert dt.fluctuation_loss_db(0.2, 1e-6, 1, 1) < 0


def test_docstring_example_values():
    assert dt.probability_of_detection(13.2, 1e-6, 1, 0) == pytest.approx(0.90, abs=0.005)
    p1 = dt.probability_of_detection(13.2, 1e-6, 1, 1)
    assert p1 == pytest.approx(1e-6 ** (1 / (1 + 10 ** 1.32)), rel=1e-12) and p1 == pytest.approx(0.53, abs=0.005)


def test_n1_limits_pulse_to_pulse_equals_scan_to_scan():
    for snr in (0.0, 10.0, 20.0):
        assert dt.probability_of_detection(snr, 1e-6, 1, 2) == pytest.approx(
            dt.probability_of_detection(snr, 1e-6, 1, 1), rel=1e-12)
        assert dt.probability_of_detection(snr, 1e-6, 1, 4) == pytest.approx(
            dt.probability_of_detection(snr, 1e-6, 1, 3), rel=1e-12)


@pytest.mark.parametrize("case", [0, 1, 2, 3, 4])
def test_limits(case):
    # No signal: Pd equals Pfa (relative accuracy even at 1e-10).
    assert dt.probability_of_detection(-60.0, 1e-10, 4, case) == pytest.approx(1e-10, rel=1e-3)
    # Huge SNR: Pd -> 1.
    assert dt.probability_of_detection(70.0, 1e-6, 4, case) > 0.999
    # Pfa -> 0 at fixed SNR: Pd -> 0, and the required SNR keeps rising.
    pds = [dt.probability_of_detection(12.0, p, 1, case) for p in (1e-4, 1e-8, 1e-16, 1e-32)]
    assert all(a > b for a, b in zip(pds, pds[1:])) and pds[-1] < 0.05
    req = [dt.required_snr_db(0.9, p, 1, case) for p in (1e-4, 1e-8, 1e-16)]
    assert req[0] < req[1] < req[2]
    assert dt.required_snr_db(1e-7, 1e-6) == -math.inf


def test_required_snr_inverts_pd():
    for case in range(5):
        for n in (1, 10):
            x = dt.required_snr_db(0.8, 1e-5, n, case)
            assert dt.probability_of_detection(x, 1e-5, n, case) == pytest.approx(0.8, abs=1e-8)


def test_roc_curve_monotone_and_above_chance():
    pfa, pd = dt.roc_curve(10.0, n_pulses=4, swerling=1)
    assert np.all(np.diff(pd) > 0) and np.all(pd >= pfa)
    _, pd_hi = dt.roc_curve(13.0, n_pulses=4, swerling=1)
    assert np.all(pd_hi > pd)


# ---- approximations vs exact -----------------------------------------------


def test_albersheim_error_vs_exact():
    worst = 0.0
    for pd in (0.3, 0.5, 0.7, 0.9):
        for pfa in (1e-7, 1e-5, 1e-3):
            for n in (1, 8, 64, 1024):
                worst = max(worst, abs(budget.albersheim_snr_db(pd, pfa, n) - dt.required_snr_db(pd, pfa, n)))
    assert worst < 0.35
    # Documented weakness: optimistic at Pd = 0.1 (about 4 dB at Pfa = 1e-3, N = 1).
    assert budget.albersheim_snr_db(0.1, 1e-3) - dt.required_snr_db(0.1, 1e-3) < -3.0


def test_shnidman_error_vs_exact():
    for case in range(5):
        for pd in (0.3, 0.5, 0.9):
            for pfa in (1e-9, 1e-6, 1e-3):
                for n in (1, 4, 16, 100):
                    err = dt.shnidman_snr_db(pd, pfa, n, case) - dt.required_snr_db(pd, pfa, n, case)
                    assert abs(err) < (0.3 if case == 0 else 0.5), (case, pd, pfa, n, err)


# ---- integration -----------------------------------------------------------


def test_integration_gain_and_loss():
    assert dt.coherent_integration_gain_db(10) == pytest.approx(10.0)
    g = [dt.noncoherent_integration_gain_db(0.9, 1e-6, n) for n in (2, 10, 100)]
    loss = [dt.integration_loss_db(0.9, 1e-6, n) for n in (2, 10, 100)]
    assert all(0 < gi < 10 * math.log10(n) for gi, n in zip(g, (2, 10, 100)))
    assert 0 < loss[0] < loss[1] < loss[2]
    # Large N: the summed power is nearly Gaussian (central limit theorem). Noise sum: mean N,
    # variance N; with signal: mean N(1+x), variance N(1+2x). Solve N x = z_fa sqrt(N) + z_d sqrt(N(1+2x)).
    from statistics import NormalDist
    zf, zd = NormalDist().inv_cdf(1 - 1e-6), NormalDist().inv_cdf(0.9)
    for n, tol in ((1000, 0.25), (4000, 0.12)):
        x = 1.0
        for _ in range(200):
            x = (zf * math.sqrt(n) + zd * math.sqrt(n * (1 + 2 * x))) / n
        assert dt.required_snr_db(0.9, 1e-6, n) == pytest.approx(10 * math.log10(x), abs=tol)
    # A pulse-to-pulse fluctuating target gains MORE than N: integration also averages out the fades.
    assert dt.noncoherent_integration_gain_db(0.9, 1e-6, 10, 2) > 10.0


# ---- M-of-N ----------------------------------------------------------------


def test_binary_probability_against_enumeration():
    from itertools import product
    p, m, n = 0.3, 3, 6
    brute = sum(p ** sum(c) * (1 - p) ** (n - sum(c)) for c in product((0, 1), repeat=n) if sum(c) >= m)
    assert dt.binary_integration_probability(p, m, n) == pytest.approx(brute, rel=1e-12)
    assert dt.binary_integration_probability(1e-9, 2, 5) == pytest.approx(10 * 1e-18, rel=1e-6)


def test_one_of_one_is_single_pulse():
    for case in (0, 1, 3):
        assert dt.m_of_n_pd(10.0, 1e-6, 1, 1, case) == pytest.approx(
            dt.probability_of_detection(10.0, 1e-6, 1, case), rel=1e-6)


@pytest.mark.parametrize("case", [0, 1, 2, 3, 4])
def test_m_of_n_monte_carlo(case):
    snr_db, pfa, m, n = 9.0, 1e-4, 3, 5
    exact = dt.m_of_n_pd(snr_db, pfa, m, n, case)
    rng = np.random.default_rng(40 + case)
    t1 = dt.threshold_from_pfa(dt._single_pfa(pfa, m, n), 1)
    shape, fast = dt.CASES[case]
    u = np.ones((N_MC, 1)) if shape is None else rng.gamma(shape, 1 / shape, (N_MC, n if fast else 1))
    s = np.sqrt(10 ** (snr_db / 10) * u)
    z = s + (rng.standard_normal((N_MC, n)) + 1j * rng.standard_normal((N_MC, n))) / math.sqrt(2)
    mc = float(((np.abs(z) ** 2 > t1).sum(axis=1) >= m).mean())
    assert _within_mc(exact, mc, N_MC), (exact, mc)


def test_optimal_m_matches_shnidman_fit():
    # Shnidman (1998): m_opt ~ 10^b N^a; (a, b) = (0.8, -0.02) case 0, (0.91, -0.38) case 2.
    for case, (a, b) in {0: (0.8, -0.02), 2: (0.91, -0.38)}.items():
        m, snr = dt.optimal_m(10, 0.9, 1e-6, case)
        assert abs(m - 10 ** b * 10 ** a) <= 1.0
        assert snr <= dt.m_of_n_required_snr_db(0.9, 1e-6, 1, 10, case)
        # Binary integration costs more SNR than summing powers.
        assert snr > dt.required_snr_db(0.9, 1e-6, 10, case)


# ---- budget ----------------------------------------------------------------


def _radar():
    from radarbench.waveforms import FMCW
    wf = FMCW(fc=77e9, bandwidth=300e6, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6, n_samples=256,
               n_chirps=64, n_rx=4)
    hw = budget.RadarHardware(tx_power_w=0.01, tx_gain_db=12, rx_gain_db=12, noise_figure_db=12)
    return wf, hw


def test_budget_range_uses_detectability_factor():
    wf, hw = _radar()
    r0 = budget.max_detection_range_target(wf, hw, 1.0, 0.9, 1e-6, swerling=0, coherent_rx=True)
    assert r0 == pytest.approx(budget.max_detection_range(wf, hw, 1.0, dt.required_snr_db(0.9, 1e-6)), rel=1e-12)
    r1 = budget.max_detection_range_target(wf, hw, 1.0, 0.9, 1e-6, swerling=1, coherent_rx=True)
    lf = dt.fluctuation_loss_db(0.9, 1e-6, 1, 1)
    assert r1 / r0 == pytest.approx(10 ** (-lf / 40), rel=1e-9)  # R^4 law
    # At that range the exact Pd is 0.9 for the fluctuating target.
    lb = budget.link_budget(wf, hw, 1.0, r1, swerling=1, coherent_rx=True)
    assert lb["pd_exact"] == pytest.approx(0.9, abs=1e-6)
    assert lb["detectability_factor_db_pd90"] == pytest.approx(dt.required_snr_db(0.9, 1e-6, 1, 1))
    # Default: receivers' powers added, as the pipeline does, so n_rx looks.
    rn = budget.max_detection_range_target(wf, hw, 1.0, swerling=0)
    d = dt.required_snr_db(0.9, 1e-6, wf.n_rx)
    assert rn == pytest.approx(budget.max_detection_range(wf, hw, 1.0, d, coherent_rx=False), rel=1e-12)


# ---- plots and docs ----------------------------------------------------------


def test_plots():
    plt = pytest.importorskip("matplotlib.pyplot")
    ax = dt.plot_roc((8, 13), n_pulses=1)
    assert len(ax.lines) == 2
    pfa, pd = dt.roc_curve(13, None, 1)
    assert np.allclose(ax.lines[1].get_ydata(), pd)
    ax2 = dt.plot_pd_vs_snr(1e-6, 1, cases=(0, 1))
    assert len(ax2.lines) == 2
    plt.close("all")


def test_docs_examples_run(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    text = (ROOT / "docs" / "detection_theory.md").read_text(encoding="utf-8")
    ns: dict = {"__name__": "__docs__"}
    for i, code in enumerate(re.findall(r"```python\n(.*?)```", text, re.S), 1):
        exec(compile(code, f"detection_theory.md [block {i}]", "exec"), ns)
