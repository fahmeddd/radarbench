"""Reviewer v3: independent checks of detection theory, waveforms, angle estimation and fixups.

Why this file exists: every number the engineers claim is re-derived here from first principles with
the reviewer's own code, seeds and scenarios -- not their tests. Each reference below is written from the
textbook definition (cited inline) and is first checked against published values, then used to judge the
library.

Conventions (from the team brief): unit-power complex noise per sample; "SNR" is per-pulse signal energy
over noise power; square-law (|x|^2) detection; N-pulse noncoherent integration sums |x|^2.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate, optimize, special, stats

# ---------------------------------------------------------------------------------------------------
# Reference 1: detection probability, Swerling 0-4 (Richards, Fundamentals of Radar Signal Processing,
# 2nd ed., ch. 6; Skolnik, Introduction to Radar Systems, 3rd ed., ch. 2; Meyer & Mayer 1973 tables).
# ---------------------------------------------------------------------------------------------------


def ref_threshold(pfa: float, n: int) -> float:
    """Noise only: each |w|^2 ~ Exp(1), so the sum of n is Gamma(n, 1); pick T with P(sum > T) = Pfa."""
    return float(special.gammainccinv(n, pfa))


def ref_pd(snr_lin: float, pfa: float, n: int, case: int) -> float:
    """Exact Pd by integration (cases 0-3). snr_lin is the average per-pulse SNR (linear)."""
    t = ref_threshold(pfa, n)

    def pd_given_total(x):
        # deterministic signal of total energy x in n pulses: 2*sum|s+w|^2 ~ noncentral chi2(2n, 2x)
        return stats.ncx2.sf(2 * t, 2 * n, 2 * x)

    if case == 0:
        return float(pd_given_total(n * snr_lin))
    if case == 2:  # amplitude Rayleigh, new every pulse: |s+w|^2 ~ Exp(1 + S) each pulse
        return float(stats.gamma.sf(t, n, scale=1 + snr_lin))
    if case == 1:  # RCS exponential, constant over the dwell
        return integrate.quad(lambda e: pd_given_total(n * snr_lin * e) * np.exp(-e), 0, np.inf, limit=200)[0]
    if case == 3:  # RCS chi-square 4 dof (pdf 4e exp(-2e), mean 1), constant over the dwell
        return integrate.quad(lambda e: pd_given_total(n * snr_lin * e) * 4 * e * np.exp(-2 * e), 0, np.inf,
                              limit=200)[0]
    raise ValueError("case 4 has no closed form here; use ref_pd_mc")


def ref_pd_mc(snr_lin: float, pfa: float, n: int, case: int, trials: int = 200_000, seed: int = 11) -> float:
    """Brute-force Monte Carlo of the same detector: draw RCS, random phase, complex noise, sum |x|^2."""
    rng = np.random.default_rng(seed)
    t = ref_threshold(pfa, n)
    if case == 0:
        p = np.full((trials, 1), snr_lin)
    elif case == 1:
        p = rng.exponential(snr_lin, (trials, 1))
    elif case == 2:
        p = rng.exponential(snr_lin, (trials, n))
    elif case == 3:
        p = rng.gamma(2, snr_lin / 2, (trials, 1))
    else:
        p = rng.gamma(2, snr_lin / 2, (trials, n))
    s = np.sqrt(p) * np.exp(1j * rng.uniform(0, 2 * np.pi, (trials, n)))
    w = (rng.standard_normal((trials, n)) + 1j * rng.standard_normal((trials, n))) / np.sqrt(2)
    return float(np.mean(np.sum(np.abs(s + w) ** 2, axis=1) > t))


def ref_required_snr_db(pd: float, pfa: float, n: int, case: int) -> float:
    return optimize.brentq(lambda s: ref_pd(10 ** (s / 10), pfa, n, case) - pd, -20, 50, xtol=1e-6)


# Published single-pulse values, Pfa = 1e-6, Pd = 0.9 (Richards FRSP 2e table 6.x; Skolnik fig. 2.x)
PUBLISHED_N1 = {0: 13.2, 1: 21.1, 2: 21.1, 3: 17.3}


@pytest.mark.parametrize("case", [0, 1, 2, 3])
def test_reference_swerling_matches_published_single_pulse(case):
    assert abs(ref_required_snr_db(0.9, 1e-6, 1, case) - PUBLISHED_N1[case]) < 0.1


def test_reference_swerling1_closed_form():
    # Swerling 1, one pulse: Pd = Pfa ** (1 / (1 + S))  ->  S = ln Pfa / ln Pd - 1
    s = np.log(1e-6) / np.log(0.9) - 1
    assert abs(ref_required_snr_db(0.9, 1e-6, 1, 1) - 10 * np.log10(s)) < 1e-3


@pytest.mark.parametrize("case", [0, 1, 2, 3])
def test_reference_integrals_match_monte_carlo(case):
    s = 10 ** (6 / 10)
    exact = ref_pd(s, 1e-3, 6, case)
    mc = ref_pd_mc(s, 1e-3, 6, case)
    assert abs(exact - mc) < 4 * np.sqrt(exact * (1 - exact) / 200_000) + 1e-4


# ---------------------------------------------------------------------------------------------------
# Reference 2: phase codes (Levanon & Mozeson, Radar Signals, 2004, ch. 6; Barker 1953; Frank 1963;
# Kretschmer & Lewis 1983 for P3/P4; Chu 1972).
# ---------------------------------------------------------------------------------------------------

BARKER = {
    2: [1, -1], 3: [1, 1, -1], 4: [1, 1, -1, 1], 5: [1, 1, 1, -1, 1], 7: [1, 1, 1, -1, -1, 1, -1],
    11: [1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1], 13: [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1],
}


def ref_acf(code) -> np.ndarray:
    c = np.asarray(code, complex)
    return np.correlate(c, c, "full")


def ref_psl_db(code) -> float:
    r = np.abs(ref_acf(code))
    n = len(code)
    return float(20 * np.log10(np.delete(r, n - 1).max() / r[n - 1]))


def ref_periodic_sidelobe(code) -> float:
    c = np.asarray(code, complex)
    r = np.abs(np.fft.ifft(np.abs(np.fft.fft(c)) ** 2))
    return float(r[1:].max() / r[0])


def ref_frank(m: int) -> np.ndarray:
    i, k = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    return np.exp(2j * np.pi * i * k / m).ravel()


def ref_p4(n: int) -> np.ndarray:
    k = np.arange(n)
    return np.exp(1j * (np.pi * k**2 / n - np.pi * k))


@pytest.mark.parametrize("n", sorted(BARKER))
def test_reference_barker_sidelobes_at_most_one(n):
    r = np.abs(ref_acf(BARKER[n]))
    assert np.delete(r, n - 1).max() <= 1 + 1e-12
    assert abs(ref_psl_db(BARKER[n]) - 20 * np.log10(1 / n)) < 1e-9


def test_reference_polyphase_periodic_perfect():
    for c in (ref_frank(4), ref_frank(8), ref_p4(64), ref_p4(37)):
        assert ref_periodic_sidelobe(c) < 1e-10


# ---------------------------------------------------------------------------------------------------
# Reference 3: Cramer-Rao bound, one source, ULA (Stoica & Nehorai 1989; Van Trees, Optimum Array
# Processing, ch. 8). Element phase psi_n = 2 pi (d/lambda) n sin(theta); unknown complex amplitude.
# Fisher information on omega = 2 pi (d/lambda) sin(theta): J = 2 K SNR sum (n - nbar)^2
#                                                             = 2 K SNR N (N^2 - 1) / 12.
# ---------------------------------------------------------------------------------------------------


def ref_crb_deg(n: int, d_over_lambda: float, theta_deg: float, snr_lin: float, k: int) -> float:
    var_omega = 6.0 / (k * snr_lin * n * (n**2 - 1))
    return float(np.degrees(np.sqrt(var_omega) / (2 * np.pi * d_over_lambda * np.cos(np.radians(theta_deg)))))


def _ula_snapshots(rng, n, d, theta_deg, snr_lin, k):
    a = np.exp(2j * np.pi * d * np.arange(n) * np.sin(np.radians(theta_deg)))
    s = np.sqrt(snr_lin) * np.exp(1j * rng.uniform(0, 2 * np.pi, k))
    w = (rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))) / np.sqrt(2)
    return np.outer(a, s) + w


def test_reference_crb_is_reached_by_brute_force_ml():
    """My own ML (Bartlett grid + bounded refine) reaches the CRB at moderate SNR: validates the formula."""
    rng = np.random.default_rng(2026)
    n, k, d, th, snr = 8, 16, 0.5, 20.0, 10.0
    idx = np.arange(n)
    grid = np.linspace(-60, 60, 2401)
    a_grid = np.exp(2j * np.pi * d * np.outer(idx, np.sin(np.radians(grid))))
    errs = []
    for _ in range(200):
        x = _ula_snapshots(rng, n, d, th, snr, k)
        r = x @ x.conj().T / k
        t0 = grid[np.argmax(np.real(np.einsum("ng,nm,mg->g", a_grid.conj(), r, a_grid)))]

        def neg(t):
            a = np.exp(2j * np.pi * d * idx * np.sin(np.radians(t)))
            return -np.real(a.conj() @ r @ a)

        errs.append(optimize.minimize_scalar(neg, bounds=(t0 - 0.1, t0 + 0.1), method="bounded",
                                             options={"xatol": 1e-7}).x - th)
    ratio = np.sqrt(np.mean(np.square(errs))) / ref_crb_deg(n, d, th, snr, k)
    assert 0.85 < ratio < 1.2, ratio


# ===================================================================================================
# detection-engineer: radarbench.detection_theory judged against the references above
# ===================================================================================================

D = pytest.importorskip("radarbench.detection_theory")


@pytest.mark.parametrize("case", [0, 1, 2, 3])
def test_detection_pd_matches_reference_integrals_on_a_wide_grid(case):
    worst = 0.0
    for n in (1, 3, 17, 64):
        for pfa in (1e-3, 1e-6, 1e-9):
            for s in (-6, 0, 4, 8, 12, 16, 22):
                worst = max(worst, abs(D.probability_of_detection(s, pfa, n, case)
                                       - ref_pd(10 ** (s / 10), pfa, n, case)))
    assert worst < 1e-8, worst


@pytest.mark.parametrize("n,s", [(1, 8.0), (5, 3.0), (12, 0.0)])
def test_detection_swerling4_matches_reviewer_monte_carlo(n, s):
    mc = ref_pd_mc(10 ** (s / 10), 1e-3, n, 4, trials=200_000, seed=404)
    lib = D.probability_of_detection(s, 1e-3, n, 4)
    assert abs(lib - mc) < 4 * np.sqrt(mc * (1 - mc) / 200_000) + 2e-4


@pytest.mark.parametrize("case", [0, 1, 2, 3])
def test_detection_required_snr_matches_published_table(case):
    assert abs(D.required_snr_db(0.9, 1e-6, 1, case) - PUBLISHED_N1[case]) < 0.1


def test_detection_swerling1_example_in_docstring_is_true():
    """D-1: the docstring example (Swerling 1, 13.2 dB, Pfa 1e-6) must state ~53 %, as Pfa^(1/(1+S)) gives."""
    exact = 1e-6 ** (1 / (1 + 10 ** 1.32))
    assert abs(D.probability_of_detection(13.2, 1e-6, 1, 1) - exact) < 1e-9
    assert "37 %" not in D.probability_of_detection.__doc__


@pytest.mark.parametrize("case", [0, 1, 2, 4])
def test_detection_coherent_integration_matches_reviewer_monte_carlo(case):
    """Coherent: |sum z|^2 / N against a one-sample threshold. Pulse-to-pulse targets gain nothing."""
    rng = np.random.default_rng(77 + case)
    n, s, pfa, trials = 6, 10 ** 0.4, 1e-3, 200_000
    if case == 0:
        p = np.full((trials, 1), s)
    elif case == 1:
        p = rng.exponential(s, (trials, 1))
    elif case == 2:
        p = rng.exponential(s, (trials, n))
    else:
        p = rng.gamma(2, s / 2, (trials, n))
    ph = rng.uniform(0, 2 * np.pi, (trials, 1 if case in (0, 1) else n))
    z = np.sqrt(p) * np.exp(1j * ph) + (rng.standard_normal((trials, n)) + 1j * rng.standard_normal((trials, n))) / np.sqrt(2)
    mc = np.mean(np.abs(z.sum(1)) ** 2 / n > -np.log(pfa))
    lib = D.probability_of_detection(4.0, pfa, n, case, integration="coherent")
    tol = 4 * np.sqrt(mc * (1 - mc) / trials) + (4e-3 if case == 4 else 2e-4)  # case 4 moment-matched
    assert abs(lib - mc) < tol, (lib, mc)


@pytest.mark.parametrize("case", [0, 1, 3, 4])
def test_detection_m_of_n_matches_reviewer_monte_carlo(case):
    """Per-pulse threshold chosen so the m-of-n rule's overall Pfa is 1e-6 (found here by my own bisection)."""
    import math
    m, n, s, trials = 3, 5, 10.0, 200_000

    def tail(p):
        return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(m, n + 1))

    p1 = 10 ** optimize.brentq(lambda lp: tail(10**lp) - 1e-6, -12, -0.01)
    rng = np.random.default_rng(500 + case)
    if case == 0:
        p = np.full((trials, 1), s)
    elif case == 1:
        p = rng.exponential(s, (trials, 1))
    elif case == 3:
        p = rng.gamma(2, s / 2, (trials, 1))
    else:
        p = rng.gamma(2, s / 2, (trials, n))
    z = np.sqrt(p) * np.exp(1j * rng.uniform(0, 2 * np.pi, (trials, n))) \
        + (rng.standard_normal((trials, n)) + 1j * rng.standard_normal((trials, n))) / np.sqrt(2)
    mc = np.mean((np.abs(z) ** 2 > -np.log(p1)).sum(1) >= m)
    assert abs(D.m_of_n_pd(10.0, 1e-6, m, n, case) - mc) < 4 * np.sqrt(mc * (1 - mc) / trials) + 2e-4


def test_detection_losses_follow_from_required_snr():
    s1, s10 = ref_required_snr_db(0.9, 1e-6, 1, 0), ref_required_snr_db(0.9, 1e-6, 10, 0)
    assert abs(D.integration_loss_db(0.9, 1e-6, 10, 0) - (10 - (s1 - s10))) < 1e-3
    assert abs(D.fluctuation_loss_db(0.9, 1e-6, 1, 1) - (ref_required_snr_db(0.9, 1e-6, 1, 1) - s1)) < 1e-3


def test_detection_shnidman_matches_my_transcription_of_the_published_equations():
    """Shnidman (2002) / Richards (2014) eqs., transcribed independently by the reviewer."""
    import math

    def shn(pd, pfa, n, case):
        kk = {0: math.inf, 1: 1, 2: n, 3: 2, 4: 2 * n}[case]
        a = 0 if n < 40 else 0.25
        eta = math.sqrt(-0.8 * math.log(4 * pfa * (1 - pfa))) + math.copysign(
            math.sqrt(-0.8 * math.log(4 * pd * (1 - pd))), pd - 0.5)
        x = eta * (eta + 2 * math.sqrt(n / 2 + (a - 0.25)))
        if math.isinf(kk):
            c = 0.0
        else:
            c1 = (((17.7006 * pd - 18.4496) * pd + 14.5339) * pd - 3.525) / kk
            c2 = (math.exp(27.31 * pd - 25.14) + (pd - 0.8) * (0.7 * math.log(1e-5 / pfa) + (2 * n - 20) / 80)) / kk
            c = c1 if pd <= 0.872 else c1 + c2
        return 10 * math.log10(10 ** (c / 10) * x / n)

    for case in range(5):
        for n in (1, 10, 50):
            for pd in (0.3, 0.9):
                assert abs(D.shnidman_snr_db(pd, 1e-6, n, case) - shn(pd, 1e-6, n, case)) < 1e-9


# ===================================================================================================
# waveform-engineer: radarbench.waveforms.codes and the ambiguity function
# ===================================================================================================

C = pytest.importorskip("radarbench.waveforms.codes")


def test_codes_psl_matches_reviewer_definitions():
    for m in (4, 8, 16):
        assert np.allclose(C.frank(m), ref_frank(m))
        for f in (C.p1, C.p2):
            assert abs(C.psl_db(f(m)) - ref_psl_db(f(m))) < 1e-9
    for n in (16, 37, 64, 100):
        assert np.allclose(C.p4(n), ref_p4(n))
        assert abs(C.psl_db(C.p3(n)) - ref_psl_db(C.p3(n))) < 1e-9
    for n in sorted(BARKER):
        assert abs(C.psl_db(C.barker(n)) - 20 * np.log10(1 / n)) < 1e-9


def test_codes_asymptotic_psl_laws_from_first_principles():
    # Frank: -> 1/(pi sqrt N); P3/P4: -> 0.48/sqrt N (geometric-series derivation, module docstring)
    assert abs(ref_psl_db(ref_frank(16)) - 20 * np.log10(1 / (np.pi * 16))) < 0.2
    assert abs(ref_psl_db(ref_p4(400)) - 20 * np.log10(0.48 / 20)) < 0.2


def test_codes_perfect_periodic_sequences():
    for c in (C.frank(8), C.p1(8), C.p3(64), C.p4(63), C.zadoff_chu(63, 5)):
        assert ref_periodic_sidelobe(c) < 1e-10
    assert ref_periodic_sidelobe(C.p2(8)) > 0.05  # P2 is not perfect, and the docs do not claim it


def test_codes_zadoff_chu_cross_correlation_constant_sqrt_n():
    a, b = C.zadoff_chu(61, 1), C.zadoff_chu(61, 3)
    xc = np.abs(np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b))))
    assert np.allclose(xc, np.sqrt(61), rtol=1e-9)


def test_codes_mps_table_psl_and_exhaustive_optimality_up_to_16():
    from itertools import product
    for n, p in C.MPS_PSL.items():
        c = C.mps_binary(n)
        assert len(c) == n and set(np.unique(c)) <= {-1.0, 1.0}
        assert round(np.delete(np.abs(ref_acf(c)), n - 1).max()) == p
    for n in range(2, 17):  # brute force: no binary code of length n beats the table
        m = np.array(list(product([1, -1], repeat=n - 1)))
        m = np.hstack([np.ones((len(m), 1)), m])
        r = np.abs(np.fft.ifft(np.abs(np.fft.fft(m, 2 * n, axis=1)) ** 2, axis=1).real)[:, 1:n]
        assert np.round(r.max(1)).min() == C.MPS_PSL[n]


@pytest.mark.parametrize("nb", range(2, 17))
def test_codes_mls_two_valued_periodic_autocorrelation(nb):
    c = C.mls(nb)
    r = np.real(np.fft.ifft(np.abs(np.fft.fft(c)) ** 2))
    assert len(c) == 2**nb - 1 and np.allclose(r[1:], -1) and abs(r[0] - len(c)) < 1e-6


@pytest.mark.parametrize("k,psl,loss", [(39, -38.47, 0.204), (52, -48.37, 0.213)])
def test_codes_mismatched_filter_matches_reviewer_least_squares(k, psl, loss):
    c = C.barker(13).astype(complex)
    n, length = 13, 13 + k - 1
    a = np.zeros((length, k), complex)
    for j in range(k):
        a[j:j + n, j] = c
    d = np.zeros(length)
    d[(length - 1) // 2] = 1
    g = np.linalg.lstsq(a, d, rcond=None)[0]
    y = np.abs(a @ g)
    mine_psl = 20 * np.log10(np.delete(y, y.argmax()).max() / y.max())
    mine_loss = -10 * np.log10(y.max() ** 2 / (np.linalg.norm(g) ** 2 * n))
    h, off = C.ls_mismatched_filter(c, k)
    yl = np.abs(np.correlate(c, h, "full"))
    lib_psl = 20 * np.log10(np.delete(yl, yl.argmax()).max() / yl.max())
    assert abs(mine_psl - psl) < 0.05 and abs(lib_psl - mine_psl) < 0.01
    assert abs(mine_loss - loss) < 0.005 and abs(C.mismatch_loss_db(c, h, off) - mine_loss) < 0.005


def test_ambiguity_volume_symmetry_peak_and_lfm_ridge():
    from radarbench.ambiguity import ambiguity_function
    fs, n = 10e6, 64
    t = np.arange(n) / fs
    k = 5e6 / (n / fs)
    lfm = np.exp(1j * np.pi * k * (t - n / fs / 2) ** 2)
    rng = np.random.default_rng(31)
    for s in (lfm, C.frank(8), rng.standard_normal(n) + 1j * rng.standard_normal(n)):
        # volume: sum |chi|^2 dtau dnu = 1 (Parseval over a full Doppler period fs, all 2n-1 lags)
        _, _, m = ambiguity_function(s, fs, max_delay=(n - 1) / fs, dopplers=np.arange(n) * fs / n, n_delay=2 * n - 1)
        assert abs(np.sum(m**2) / n - 1) < 1e-9
        d, f, m = ambiguity_function(s, fs, max_delay=(n - 1) / fs, dopplers=np.linspace(-2e6, 2e6, 81),
                                     n_delay=2 * n - 1)
        assert np.abs(m - m[::-1, ::-1]).max() < 1e-12  # |chi(-tau,-nu)| = |chi(tau,nu)|
        i, j = np.unravel_index(m.argmax(), m.shape)
        assert d[j] == 0 and f[i] == 0
    # LFM: s(t+tau) s*(t) = exp(j pi k (2 t tau + tau^2)) -> ridge at nu = -k tau
    d, f, m = ambiguity_function(lfm, fs, max_delay=2e-6, dopplers=np.linspace(-2e6, 2e6, 401), n_delay=41)
    sel = np.abs(d) > 0.3e-6
    slope = np.polyfit(d[sel], f[np.argmax(m[:, sel], axis=0)], 1)[0]
    assert abs(slope / -k - 1) < 0.01


def test_budget_range_for_fluctuating_target_gives_pd_090_by_reviewer_reference():
    """At the range budget.max_detection_range_target returns, my own Pd for the integrated SNR is exactly 0.9."""
    import radarbench as rf
    from radarbench import budget as B
    wf = rf.FMCW(fc=24e9, bandwidth=250e6, chirp_duration=200e-6, sample_rate=1.28e6, n_samples=256, n_chirps=64,
                 idle_time=50e-6, n_rx=4)
    hw = B.RadarHardware(tx_power_w=0.01, tx_gain_db=12, rx_gain_db=12, noise_figure_db=12, system_loss_db=3,
                         temperature_k=290)
    for sw in (0, 1, 3):
        r = B.max_detection_range_target(wf, hw, 1.0, 0.9, 1e-6, sw, coherent_rx=True)
        snr = float(B.integrated_snr_db(wf, hw, 1.0, r))
        assert abs(ref_pd(10 ** (snr / 10), 1e-6, 1, sw) - 0.9) < 1e-4
    r = B.max_detection_range_target(wf, hw, 1.0, 0.9, 1e-6, 1, coherent_rx=False)  # 4 rx summed in power
    snr = float(B.integrated_snr_db(wf, hw, 1.0, r, coherent_rx=False))
    assert abs(ref_pd(10 ** (snr / 10), 1e-6, 4, 1) - 0.9) < 1e-4


def test_budget_albersheim_error_statement_is_true():
    from radarbench import budget as B
    assert abs((B.albersheim_snr_db(0.1, 1e-3, 1) - ref_required_snr_db(0.1, 1e-3, 1, 0)) + 4.08) < 0.05
    for pd in (0.3, 0.5, 0.9):
        for pfa in (1e-7, 1e-3):
            for n in (1, 16, 1000):
                assert abs(B.albersheim_snr_db(pd, pfa, n) - ref_required_snr_db(pd, pfa, n, 0)) < 0.35


# ===================================================================================================
# angle-ml-engineer: angle estimators against the reviewer CRB; pipeline angle stages; ml datasets
# ===================================================================================================

A = pytest.importorskip("radarbench.angle")


def _fmcw8():
    import radarbench as rf
    return rf.FMCW(fc=76.5e9, bandwidth=1e9, chirp_duration=40e-6, sample_rate=10e6, n_samples=128, n_chirps=32, n_rx=8)


def _snaps_rows(rng, wf, thetas, snrs, k):
    pos, lam = wf.positions[:, 0], wf.wavelength
    a = np.exp(2j * np.pi * np.outer(np.sin(np.radians(thetas)), pos) / lam)
    s = np.sqrt(np.asarray(snrs, float))[:, None] * np.exp(1j * rng.uniform(0, 2 * np.pi, (len(thetas), k)))
    w = (rng.standard_normal((k, len(pos))) + 1j * rng.standard_normal((k, len(pos)))) / np.sqrt(2)
    return s.T @ a + w


def test_angle_crb_matches_reviewer_formula():
    wf = _fmcw8()
    dl = (wf.positions[1, 0] - wf.positions[0, 0]) / wf.wavelength
    for th, snr_db, k in ((20.37, 10.0, 16), (-41.0, 0.0, 4), (5.0, 25.0, 1)):
        mine = ref_crb_deg(8, dl, th, 10 ** (snr_db / 10), k)
        assert abs(A.crb_angle_deg(wf.positions, wf.wavelength, th, snr_db, k)[0] / mine - 1) < 1e-9
        stoch = A.crb_angle_deg(wf.positions, wf.wavelength, th, snr_db, k, model="stochastic")[0]
        assert abs(stoch / (mine * np.sqrt(1 + 1 / (8 * 10 ** (snr_db / 10)))) - 1) < 1e-9


@pytest.mark.parametrize("method", ["root_music", "unitary_esprit", "iaa", "music"])
def test_angle_single_source_reaches_crb_with_refine(method):
    wf = _fmcw8()
    dl = (wf.positions[1, 0] - wf.positions[0, 0]) / wf.wavelength
    rng = np.random.default_rng(4321)
    th, snr, k = 20.37, 100.0, 16
    err = [A.estimate_angles(_snaps_rows(rng, wf, [th], [snr], k), wf, 1, method=method, refine=True)[0] - th
           for _ in range(300)]
    ratio = np.sqrt(np.mean(np.square(err))) / ref_crb_deg(8, dl, th, snr, k)
    assert 0.85 < ratio < 1.15, ratio


def test_angle_pipeline_stages_have_no_grid_bias_and_keep_range_velocity():
    """Sweep the truth across a grid cell with the noise fixed: the angle error must not ramp (A-2, A-2b)."""
    import radarbench as rf
    from radarbench.pipeline import PipelineSettings
    wf = rf.FMCW(fc=76.5e9, bandwidth=600e6, chirp_duration=50e-6, idle_time=10e-6, sample_rate=10e6, n_samples=256,
                 n_chirps=64, n_rx=8)
    for method in ("bartlett", "iaa", "mvdr", "music", "root_music"):
        pipe = rf.RadarPipeline(wf, PipelineSettings(angle_method=method))
        errs = []
        for ang in np.arange(10.0, 10.25, 0.05):
            t = rf.Target(range=20.3, velocity=2.2, angle_deg=ang, snr_db=10)
            d = max(pipe.process(rf.simulate_frame(wf, [t], rng=5)).detections, key=lambda d: d.snr_db)
            r_c = t.range + t.velocity * wf.dwell_time / 2
            assert abs(d.range - r_c) < 0.1 * wf.range_resolution
            assert abs(d.velocity - t.velocity) < 0.05 * wf.velocity_resolution
            errs.append(d.angle_deg - ang)
        assert np.ptp(errs) < 0.005 and np.max(np.abs(errs)) < 0.02, (method, np.round(errs, 4))


def test_angle_beamscan_unresolved_pair_returns_one_peak():
    wf = _fmcw8()
    rng = np.random.default_rng(8)
    x = _snaps_rows(rng, wf, [10.3, 20.6], [100.0, 100.0], 32)  # 0.72 beamwidth apart
    assert len(A.estimate_angles(x, wf, 2, method="beamscan")) == 1


ML = pytest.importorskip("radarbench.ml")


def test_ml_pointcloud_labels_match_pipeline_points_and_seeds_are_prefix_stable():
    import radarbench as rf
    wf = rf.FMCW(fc=24.125e9, bandwidth=200e6, chirp_duration=100e-6, idle_time=25e-6, sample_rate=2e6, n_samples=128,
                 n_chirps=64, n_rx=4)
    a = ML.make_pointcloud_dataset(wf, n_samples=5, seed=123)
    b = ML.make_pointcloud_dataset(wf, n_samples=12, seed=123)
    assert np.array_equal(a.X, b.X[:5]) and np.allclose(a.targets, b.targets[:5], equal_nan=True)
    m, pl = b.extra["point_mask"], b.extra["point_label"]
    n = 0
    for i in range(len(b)):
        for j in np.flatnonzero(m[i] & (pl[i] >= 0)):
            x, y, z, v, _ = b.X[i, j]
            r = np.sqrt(x * x + y * y + z * z)
            k = np.nanargmin([abs(r - t[1]) / wf.range_resolution + abs(v - t[2]) for t in b.targets[i]])
            assert b.targets[i][k][0] == pl[i, j]
            assert abs(r - b.targets[i][k][1]) < 0.2 * wf.range_resolution
            assert abs(v - b.targets[i][k][2]) < 0.2 * wf.velocity_resolution  # signed: + = receding
            n += 1
    assert n >= len(b)
    parts = b.split(seed=5)
    ids = [set(p.extra["seed_index"].tolist()) for p in parts.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]) and len(ids[0] | ids[1] | ids[2]) == len(b)


# ===================================================================================================
# waveform-engineer: PMCW through the pipeline (W-1 ghosts, W-2 velocity bias, W-3 range interpolation)
# ===================================================================================================


def _pmcw(n_tx):
    from radarbench.waveforms import PMCW
    return PMCW(fc=79e9, code=tuple(C.zadoff_chu(127, 3)), chip_rate=200e6, n_periods=128, n_receivers=4, n_tx=n_tx,
                accumulate=8)


@pytest.mark.parametrize("n_tx", [1, 2, 4])
def test_pmcw_off_chip_target_one_detection_range_ok(n_tx):
    import radarbench as rf
    wf = _pmcw(n_tx)
    pipe = rf.RadarPipeline(wf)
    for frac in (0.0, 0.25, 0.5, 0.75):
        t = rf.Target(range=(20 + frac) * wf.range_resolution, velocity=-3.21, angle_deg=10.0, snr_db=0)
        dets = pipe.process(rf.simulate_frame(wf, [t], rng=3)).detections
        assert len(dets) == 1, (frac, len(dets))
        assert abs(dets[0].range - t.range) < 0.03 * wf.range_resolution


@pytest.mark.parametrize("n_tx", [1, 2, 4])
def test_pmcw_velocity_unbiased_at_any_angle(n_tx):
    """W-2: velocity error must not depend on angle (Doppler-angle coupling from the Hadamard decode)."""
    import radarbench as rf
    wf = _pmcw(n_tx)
    pipe = rf.RadarPipeline(wf)
    vbin = abs(wf.velocity_axis()[1] - wf.velocity_axis()[0])
    for ang in (-30.0, -10.0, 0.0, 10.0, 30.0):
        for v in (3.21, -3.21):
            t = rf.Target(range=20.3 * wf.range_resolution, velocity=v, angle_deg=ang, snr_db=0)
            d = max(pipe.process(rf.simulate_frame(wf, [t], noise=False)).detections, key=lambda d: d.snr_db)
            assert abs(d.velocity - v) < 0.006 * vbin, (ang, v, d.velocity - v)


# ===================================================================================================
# fixup-engineer: files written the pre-rename way still open; Doppler-sign physics
# ===================================================================================================

OLD = "open" + "rad"  # the former package name, spelled so a rename script cannot rewrite it


def test_legacy_sigmf_written_the_old_way_opens_with_truth_range_and_velocity(tmp_path):
    """Header copied field-for-field from a file the retired package wrote (reviewer, 2026-12-13)."""
    import json

    import radarbench as rf
    from radarbench.devices import sigmf
    wf = rf.FMCW(fc=24.0e9, bandwidth=250e6, chirp_duration=200e-6, sample_rate=1.28e6, n_samples=256, n_chirps=64,
                 idle_time=50e-6, n_rx=4)
    tgt = [rf.Target(range=17.3, velocity=-2.35, angle_deg=12.0, snr_db=25)]
    raw = rf.simulate_frame(wf, tgt, rng=4242)  # (rx, chirp, fast); old layout: rx interleaved, pri = n_fast + idle
    pri = 320
    stream = np.zeros((64 * pri, 4), np.complex64)
    for c in range(64):
        stream[c * pri: c * pri + 256] = raw[:, c, :].T
    (tmp_path / "old.sigmf-data").write_bytes(stream.astype("<c8").tobytes())
    g = {"core:datatype": "cf32_le", "core:sample_rate": 1280000.0, "core:version": "1.0.0", "core:num_channels": 4,
         "core:recorder": OLD, "core:description": f"{OLD} radar recording",
         "core:extensions": [{"name": OLD, "version": "1.0.0", "optional": True}],
         f"{OLD}:waveform": {"family": "FMCW", "fc": 24e9, "bandwidth": 250e6, "chirp_duration": 0.0002,
                             "sample_rate": 1280000.0, "n_samples": 256, "n_chirps": 64, "idle_time": 5e-05,
                             "n_rx": 4, "rx_spacing": None, "rx_positions": None, "complex_adc": True},
         f"{OLD}:pri_samples": pri, f"{OLD}:pulse_offset": 0, f"{OLD}:fast_offset": 0, f"{OLD}:n_fast": 256,
         f"{OLD}:frame_pulses": 64, f"{OLD}:frame_stride": 64, f"{OLD}:timing": "pri", f"{OLD}:convention": OLD}
    meta = {"global": g, "captures": [{"core:sample_start": 0, "core:frequency": 24125000000.0}], "annotations": []}
    (tmp_path / "old.sigmf-meta").write_text(json.dumps(meta))
    frames = list(sigmf.iter_frames(sigmf.read_sigmf(tmp_path / "old")))
    assert len(frames) == 1 and frames[0].waveform == wf
    assert np.max(np.abs(frames[0].raw - raw)) < 1e-5
    d = max(rf.RadarPipeline(wf).process(frames[0].raw).detections, key=lambda d: d.snr_db)
    r_c = 17.3 - 2.35 * wf.dwell_time / 2
    assert abs(d.range - r_c) < 0.05 * wf.range_resolution and abs(d.velocity + 2.35) < 0.05 * wf.velocity_resolution


def test_legacy_native_npz_written_the_old_way_opens(tmp_path):
    """Native recording with the old marker key and format name, header layout as the retired writer made it."""
    import json

    import radarbench as rf
    from radarbench.devices import native
    wf = rf.FMCW(fc=24.0e9, bandwidth=250e6, chirp_duration=200e-6, sample_rate=1.28e6, n_samples=256, n_chirps=64,
                 idle_time=50e-6, n_rx=4)
    raw = rf.simulate_frame(wf, [rf.Target(range=41.0, velocity=6.1, angle_deg=-20.0, snr_db=22)], rng=7)
    fields = {"fc": 24e9, "bandwidth": 250e6, "chirp_duration": 0.0002, "sample_rate": 1280000.0, "n_samples": 256,
              "n_chirps": 64, "idle_time": 5e-05, "n_rx": 4, "rx_spacing": None, "rx_positions": None,
              "complex_adc": True}
    truth = {"class": "Target", "fields": {"range": 41.0488, "velocity": 6.1, "angle_deg": -20.0, "rcs": 1.0,
                                           "snr_db": 22, "label": "bike", "elevation_deg": 0.0}}
    hdr = {"format": f"{OLD}-recording", "version": 1, "waveforms": [{"class": "FMCW", "fields": fields}],
           "attrs": {"note": "old"}, "frames": [{"t": 0.008, "waveform": 0, "raw": {"__ndarray__": "f0/raw"},
                                                  "truth": [truth], "meta": {}}]}
    p = tmp_path / "old.orad.npz"
    np.savez(p, **{"f0/raw": raw, f"__{OLD}__": np.frombuffer(json.dumps(hdr).encode(), np.uint8)})
    rec = native.read_recording(p)
    assert rec.waveform == wf and np.array_equal(rec.frame(0).raw, raw)
    assert abs(rec.truth[0][0].range - 41.0488) < 1e-12 and rec.truth[0][0].velocity == 6.1
    d = max(rf.RadarPipeline(wf).process(rec.frame(0).raw).detections, key=lambda d: d.snr_db)
    assert abs(d.velocity - 6.1) < 0.05 * wf.velocity_resolution


def test_doppler_sign_minus_one_hardware_keeps_range_and_true_velocity():
    """s = -1 hardware (conjugating mixer + down-chirp) records a +v target exactly as an s = +1 radar records -v.
    The reader reverses the chirps (chirps_reversed=True): velocity must read +v and range must not move, because the
    fast-time coupling follows the velocity as recorded (fixup-engineer's argument, re-derived by the reviewer)."""
    import dataclasses

    import radarbench as rf
    wf = rf.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6, n_samples=128,
                 n_chirps=64, n_rx=1)
    recorded = rf.simulate_frame(wf, [rf.Target(range=9.13, velocity=-6.4, snr_db=20)], rng=1)
    wr = dataclasses.replace(wf, chirps_reversed=True)
    d = max(rf.RadarPipeline(wr).process(recorded[:, ::-1]).detections, key=lambda d: d.snr_db)
    plain = max(rf.RadarPipeline(wf).process(recorded).detections, key=lambda d: d.snr_db)
    r_c = 9.13 - 6.4 * wf.dwell_time / 2
    assert abs(d.velocity - 6.4) < 0.02 * wf.velocity_resolution
    assert abs(plain.velocity + 6.4) < 0.02 * wf.velocity_resolution
    # same data, same coupling correction (velocity as recorded): identical range, and both on truth
    assert abs(d.range - plain.range) < 1e-9
    assert abs(d.range - r_c) < 4 * d.range_std
