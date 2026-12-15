"""Beamforming (radarbench.beamforming) checked against closed-form theory.

Every test compares a measured number with a formula from the textbooks named in
docs/beamforming.md (sidelobe levels of tapers, null depths, LCMV constraints,
GSC == MVDR, Reed-Mallett-Brennan SINR loss, loading rules, sidelobe-canceller
cancellation, coarray extents, beamwidth / directivity, beam squint, calibration
error floors). The end-to-end tests run the simulator with a strong interfering
source and report detection range AND velocity errors against the truth.
All random numbers come from fixed seeds.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import radarbench as rb
from radarbench import beamforming as bf
from radarbench import registry
from radarbench.angle import array_steering, golden_max
from radarbench.processing import get_window, taylor_window

LAM = 1.0


def _cn(rng, *shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2)


def _psl_ula_uniform(n):
    """Exact first sidelobe of |sin(N x)/(N sin x)|^2 (found numerically from the closed form)."""
    x = np.linspace(np.pi / n, 2 * np.pi / n, 200001)
    af = np.abs(np.sin(n * x) / (n * np.sin(x))) ** 2
    return 10 * np.log10(af.max())


# --------------------------------------------------------------------------
# tapers
# --------------------------------------------------------------------------


def test_taper_sidelobe_levels_match_design():
    p = bf.ula_positions(32, 0.5)
    uni = bf.peak_sidelobe_db(bf.taper(p, "uniform"), p, LAM)
    assert abs(uni - _psl_ula_uniform(32)) < 0.01 and abs(uni + 13.26) < 0.05
    for sll in (25.0, 30.0, 50.0):  # Dolph-Chebyshev: every sidelobe exactly at -sll
        assert abs(bf.peak_sidelobe_db(bf.taper(p, "chebyshev", sll), p, LAM) + sll) < 0.01
    # Taylor (nbar = 6): nearest sidelobes held at about -sll (discrete array: within 0.5 dB)
    for sll in (30.0, 35.0, 40.0):
        assert abs(bf.peak_sidelobe_db(bf.taper(p, "taylor", sll, nbar=6), p, LAM) + sll) < 0.5
    # Taylor's continuous distribution sampled on a ULA == processing.taylor_window (same shape)
    g = bf.taylor_distribution((2 * np.arange(32) - 31) / 32, 5, 35.0)
    assert np.allclose(g / g.max(), taylor_window(32, 5, 35.0), atol=1e-12)


def test_taper_on_shuffled_and_2d_and_irregular_arrays():
    rng = np.random.default_rng(3)
    p = bf.ula_positions(24, 0.5)
    perm = rng.permutation(24)
    w = bf.taper(p[perm], "chebyshev", 35.0)
    assert np.allclose(w, get_window(("chebyshev", 35.0), 24)[perm] / get_window(("chebyshev", 35.0), 24).max())
    # separable taper on a 16 x 8 grid (elements listed in random order): each principal cut has its own SLL
    pr = bf.ura_positions(16, 8, 0.5)[rng.permutation(128)]
    w2 = bf.taper(pr, "chebyshev", 25.0, sll_v_db=35.0)
    assert abs(bf.peak_sidelobe_db(w2, pr, LAM, axis=0) + 25.0) < 0.01
    assert abs(bf.peak_sidelobe_db(w2, pr, LAM, axis=1) + 35.0) < 0.01
    # irregular layout (positions jittered by up to 0.05 lambda): Taylor distribution sampled per element
    pj = p + np.column_stack([rng.uniform(-0.05, 0.05, 24), np.zeros(24)])
    psl = bf.peak_sidelobe_db(bf.taper(pj, "taylor", 30.0, nbar=5), pj, LAM)
    psl_uniform = bf.peak_sidelobe_db(np.ones(24), pj, LAM)
    # the jitter itself scatters some energy into the sidelobes, so the 30 dB design is not met
    # exactly; the taper still buys > 10 dB over uniform weights on the same irregular layout
    assert psl < -25.0 and psl < psl_uniform - 10.0, (psl, psl_uniform)
    with pytest.raises(ValueError):
        bf.taper(pj, "chebyshev", 30.0)


# --------------------------------------------------------------------------
# nulls, LCMV, GSC
# --------------------------------------------------------------------------


def test_pattern_nulls_at_requested_angles_and_depths():
    p = bf.ula_positions(16, 0.5)
    t = bf.taper(p, "taylor", 30.0)
    a0 = array_steering(p, LAM, 5.0)[0]
    w0 = t * a0
    look = abs(np.vdot(w0, a0)) ** 2
    nulls = [22.0, 40.0, -31.0]
    w = bf.null_weights(p, LAM, 5.0, nulls, taper_w=t)
    assert abs(abs(np.vdot(w, a0)) ** 2 - look) < 1e-9 * look           # look gain held exactly
    assert np.all(bf.pattern_db(w, p, LAM, nulls, reference=look) < -250)  # perfect nulls
    depths = [-45.0, -60.0, -75.0]
    wd = bf.null_weights(p, LAM, 5.0, nulls, taper_w=t, depth_db=depths)
    got = bf.pattern_db(wd, p, LAM, nulls, reference=look)
    assert np.allclose(got, depths, atol=0.01), got
    # minimum change: the rest of the pattern moves little (rms change of weights is small)
    assert np.linalg.norm(w - w0) / np.linalg.norm(w0) < 0.25
    # 2-D: a null at (az, el) = (30, 20) on an 8 x 8 grid
    pr = bf.ura_positions(8, 8, 0.5)
    w2 = bf.null_weights(pr, LAM, 0.0, [30.0], null_el_deg=20.0)
    a_null = array_steering(pr, LAM, 30.0, 20.0)[0]
    assert abs(np.vdot(w2, a_null)) < 1e-10 * abs(np.vdot(w2, array_steering(pr, LAM, 0.0)[0]))


def _interference_cov(p, angles, inr_db, noise=1.0):
    j = array_steering(p, LAM, angles)
    return noise * np.eye(len(p)) + 10 ** (inr_db / 10) * (j.T @ j.conj())


def test_lcmv_meets_constraints_exactly_and_is_minimum_power():
    rng = np.random.default_rng(1)
    p = bf.ula_positions(12, 0.5)
    r = _interference_cov(p, [-40.0, 25.0], 30.0)
    c = array_steering(p, LAM, [0.0, -3.0, 3.0, 50.0]).T  # pass a widened beam, fixed null at 50 deg
    f = np.array([1.0, 1.0, 1.0, 0.0])
    w = bf.lcmv_weights(r, c, f)
    assert np.allclose(c.conj().T @ w, f, atol=1e-12)
    p_out = np.real(np.vdot(w, r @ w))
    b = bf.blocking_matrix(c)
    for _ in range(20):  # every other feasible weight vector has more output power
        v = w + b @ _cn(rng, b.shape[1])
        assert np.allclose(c.conj().T @ v, f, atol=1e-10)
        assert np.real(np.vdot(v, r @ v)) > p_out
    a = c[:, 0]
    assert np.allclose(bf.lcmv_weights(r, a, 1.0), bf.mvdr_weights(r, a), atol=1e-12)


def test_gsc_equals_mvdr_and_lcmv():
    p = bf.ula_positions(10, 0.5)
    r = _interference_cov(p, [-30.0, 20.0, 55.0], 25.0)
    a = array_steering(p, LAM, 4.0)[0]
    g = bf.gsc_weights(r, a, 1.0)
    assert np.allclose(g.w, bf.mvdr_weights(r, a), atol=1e-12)
    assert np.allclose(g.B.conj().T @ a, 0, atol=1e-12)
    assert np.allclose(g.B.conj().T @ g.B, np.eye(9), atol=1e-12)
    c = array_steering(p, LAM, [4.0, 10.0]).T
    f = np.array([1.0, 0.5])
    assert np.allclose(bf.gsc_weights(r, c, f).w, bf.lcmv_weights(r, c, f), atol=1e-12)


# --------------------------------------------------------------------------
# SMI / RMB, diagonal loading, robust MVDR, sidelobe canceller
# --------------------------------------------------------------------------


def test_smi_sinr_loss_follows_reed_mallett_brennan():
    rng = np.random.default_rng(2024)
    n, trials = 8, 3000
    p = bf.ula_positions(n, 0.5)
    r_in = _interference_cov(p, [-35.0, 28.0], 30.0)
    lc = np.linalg.cholesky(r_in)
    a = array_steering(p, LAM, 0.0)[0]
    opt = bf.optimum_sinr(a, r_in)
    for k in (8, 13, 32, 64):
        rho = np.empty(trials)
        for t in range(trials):
            x = _cn(rng, k, n) @ lc.T
            rho[t] = bf.sinr(bf.smi_weights(x, a), a, r_in) / opt
        alpha, beta = k - n + 2, n - 1
        mean_th = bf.rmb_mean_loss(k, n)
        sd = math.sqrt(alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1)) / trials)
        assert abs(rho.mean() - mean_th) < 4 * sd, (k, rho.mean(), mean_th)
        srt = np.sort(rho)
        ks = np.max(np.abs(bf.rmb_cdf(srt, k, n) - np.arange(1, trials + 1) / trials))
        assert ks < 1.63 / math.sqrt(trials), (k, ks)  # Kolmogorov-Smirnov at the 1 % level
        print(f"K={k:3d}: mean SINR loss {10 * np.log10(rho.mean()):6.2f} dB, RMB "
              f"{10 * np.log10(mean_th):6.2f} dB, KS distance {ks:.4f}")
    assert bf.snapshots_for_loss(n, 3.0) == 2 * n - 3
    assert abs(bf.rmb_mean_loss(2 * n - 3, n) - 0.5) < 0.02


def test_diagonal_loading_rules():
    rng = np.random.default_rng(5)
    n = 16
    p = bf.ula_positions(n, 0.5)
    a = array_steering(p, LAM, 0.0)[0]
    # (1) null depth vs loading: exactly (s2 + d) / (s2 + d + N J) times the quiescent response
    v = array_steering(p, LAM, 33.0)[0]
    j = 1e3
    r = np.eye(n) + j * np.outer(v, v.conj())
    quiescent = abs(np.vdot(a, v)) ** 2
    for delta in (0.0, 1.0, 30.0, 1000.0):
        w = np.linalg.solve(r + delta * np.eye(n), a) * (1.0 + delta)  # same overall scale as the quiescent a
        got = 10 * np.log10(abs(np.vdot(w, v)) ** 2 / quiescent)
        assert abs(got - bf.loaded_null_depth_db(n, j, 1.0, delta)) < 1e-6, (delta, got)
    # (2) loaded SMI converges with ~2L snapshots, whatever N: mean loss ~ (K - L + 1)/(K + 1)
    r_in = _interference_cov(p, [30.0, -45.0], 40.0)
    lc = np.linalg.cholesky(r_in)
    opt = bf.optimum_sinr(a, r_in)
    for k in (4, 8, 16, 32):
        rho = []
        for _ in range(1500):
            x = _cn(rng, k, n) @ lc.T
            rho.append(bf.sinr(bf.mvdr_weights(rb.covariance(x) + 10 * np.eye(n), a), a, r_in) / opt)
        assert abs(np.mean(rho) - bf.lsmi_mean_loss(k, 2)) < 0.03, (k, np.mean(rho))
    # with K = 4 < N = 16 snapshots the unloaded covariance cannot even be inverted
    x = _cn(rng, 4, n) @ lc.T
    assert np.linalg.matrix_rank(rb.covariance(x)) == 4


def test_mvdr_mismatch_follows_cox_and_robust_beamformers_fix_it():
    n = 12
    p = bf.ula_positions(n, 0.5)
    q = _interference_cov(p, [-30.0, 40.0], 30.0)
    a_true = array_steering(p, LAM, 2.0)[0]     # signal really at 2 deg
    a_ass = array_steering(p, LAM, 0.0)[0]      # we believe 0 deg
    ps = 10.0                                   # signal present in the training data (10 dB per element)
    r = q + ps * np.outer(a_true, a_true.conj())
    opt = bf.optimum_sinr(a_true, q, ps)
    w = bf.mvdr_weights(r, a_ass)
    s_mvdr = bf.sinr(w, a_true, q, ps)
    assert abs(s_mvdr / bf.cox_mismatch_sinr(a_true, a_ass, q, ps) - 1) < 1e-9  # Cox (1973), exact
    eps = 1.5 * np.real(np.vdot(a_true - a_ass, a_true - a_ass))  # the ball must contain the truth
    w_rcb, a_hat, lam = bf.robust_capon_weights(r, a_ass, eps, return_details=True)
    assert abs(np.real(np.vdot(a_hat - a_ass, a_hat - a_ass)) - eps) < 1e-8 * eps  # constraint active
    w_load = np.linalg.solve(r + np.eye(n) / lam, a_ass)                           # == diagonal loading
    assert abs(abs(np.vdot(w_rcb, w_load)) / (np.linalg.norm(w_rcb) * np.linalg.norm(w_load)) - 1) < 1e-10
    s_rcb = bf.sinr(w_rcb, a_true, q, ps)
    s_es = bf.sinr(bf.eigenspace_weights(r, a_ass, 3), a_true, q, ps)
    print(f"optimum {10 * np.log10(opt):.1f} dB, MVDR (mismatched) {10 * np.log10(s_mvdr):.1f} dB, "
          f"robust Capon {10 * np.log10(s_rcb):.1f} dB, eigenspace {10 * np.log10(s_es):.1f} dB")
    assert 10 * np.log10(opt / s_mvdr) > 15     # signal cancellation
    assert 10 * np.log10(opt / s_rcb) < 1.5
    assert 10 * np.log10(opt / s_es) < 1


def test_sidelobe_canceller_cancellation_ratio_vs_theory():
    rng = np.random.default_rng(11)
    n, m, j = 16, 3, 1e3
    p = bf.ula_positions(n, 0.5)
    wm = np.ones(n)                                     # main beam toward 0 deg
    v = array_steering(p, LAM, 33.0)[0]                 # interferer in a sidelobe
    pa = np.column_stack([[-1.3, -2.1, 17.7], np.zeros(3)])
    va = array_steering(pa, LAM, 33.0)[0]
    g = abs(np.vdot(wm, v)) ** 2

    def snaps(k):
        s = math.sqrt(j) * _cn(rng, k)
        return (s[:, None] * v + _cn(rng, k, n)) @ wm, s[:, None] * va + _cn(rng, k, m)

    cr = bf.slc_cancellation_ratio(g * j, n, j, 1.0, m)
    p_in = g * j + n
    xm, xa = snaps(20000)
    w = bf.slc_weights(xm, xa)
    tm, ta = snaps(20000)
    cr_meas = p_in / np.mean(np.abs(bf.slc_output(tm, ta, w)) ** 2)
    print(f"cancellation ratio: measured {10 * np.log10(cr_meas):.2f} dB, theory {10 * np.log10(cr):.2f} dB")
    assert abs(10 * np.log10(cr_meas / cr)) < 0.15
    # the joint-covariance formula agrees with the one-interferer closed form
    full = np.zeros((m + 1, m + 1), complex)
    gm = np.vdot(wm, v)  # main-channel response
    h = np.r_[gm, va]
    full += j * np.outer(h, h.conj())
    full[0, 0] += n
    full[1:, 1:] += np.eye(m)
    assert abs(p_in / bf.slc_residual_power(full) / cr - 1) < 1e-10
    # finite training: residual is K/(K-M) times the optimum on average
    p_opt = p_in / cr
    for k in (6, 12, 48):
        res = []
        for _ in range(400):
            xm, xa = snaps(k)
            tm, ta = snaps(1000)
            res.append(np.mean(np.abs(bf.slc_output(tm, ta, bf.slc_weights(xm, xa))) ** 2))
        assert abs(np.mean(res) / p_opt / bf.slc_mean_residual_factor(k, m) - 1) < 0.06, (k, np.mean(res) / p_opt)


# --------------------------------------------------------------------------
# array geometry
# --------------------------------------------------------------------------


def test_sparse_arrays_and_mimo_virtual_positions_vs_formula():
    for n1, n2 in ((2, 3), (3, 3), (4, 5)):
        x = bf.nested_array(n1, n2)
        assert len(x) == n1 + n2
        lags, _ = bf.difference_coarray(x)
        assert bf.contiguous_lag_extent(lags) == n2 * (n1 + 1) - 1
        assert len(lags) == 2 * n2 * (n1 + 1) - 1
    for m, n in ((2, 3), (3, 4), (3, 5), (4, 5)):
        x = bf.coprime_array(m, n)
        assert len(x) == 2 * m + n - 1
        assert bf.contiguous_lag_extent(bf.difference_coarray(x)[0]) == m * n + m - 1
    for n, slots in bf.MRA_TABLE.items():
        lags, _ = bf.difference_coarray(bf.minimum_redundancy_array(n))
        assert bf.contiguous_lag_extent(lags) == slots[-1]   # no holes up to the full aperture
    # TDM-MIMO: virtual positions are tx + rx sums, the same as the waveform's own
    base = rb.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=50e-6, sample_rate=5e6, n_samples=128,
                   n_chirps=48, n_rx=4)
    mimo = rb.TDMMIMO(base=base, n_tx=3)
    v = bf.mimo_virtual_positions(mimo.tx_pos, base.positions)
    assert np.allclose(v, mimo.positions)
    lam = base.wavelength
    assert np.allclose(np.sort(v[:, 0]) / (lam / 2), np.arange(12))  # gap-free 12-element ULA
    # a 2-D MIMO layout: 2 tx stacked vertically -> 2 rows of the receive ULA
    v2 = bf.mimo_virtual_positions([(0, 0), (0, lam / 2)], base.positions)
    assert sorted(set(np.round(v2[:, 1] / (lam / 2), 9))) == [0.0, 1.0]


def test_grating_lobe_positions():
    assert np.allclose(bf.grating_lobe_angles(1.0, 1.0, 0.0), [-90.0, 90.0])
    gl = bf.grating_lobe_angles(0.75, 1.0, 30.0)
    assert np.allclose(gl, [np.degrees(np.arcsin(0.5 - 1 / 0.75))])
    p = bf.ula_positions(16, 0.75)
    w = array_steering(p, 1.0, 30.0)[0]
    assert abs(bf.pattern_db(w, p, 1.0, gl, reference=bf.beam_pattern(w, p, 1.0, 30.0)[0])[0]) < 1e-9
    assert len(bf.grating_lobe_angles(0.5, 1.0, 60.0)) == 0
    d = bf.max_spacing_no_grating(1.0, 60.0)
    assert abs(d - 1 / (1 + np.sin(np.radians(60)))) < 1e-15
    assert len(bf.grating_lobe_angles(d * 0.999, 1.0, 60.0)) == 0
    assert len(bf.grating_lobe_angles(d * 1.01, 1.0, 60.0)) == 1


def test_beamwidth_and_directivity_vs_formula():
    n = 32
    p = bf.ula_positions(n, 0.5)
    for steer in (0.0, 30.0, 50.0):
        w = array_steering(p, LAM, steer)[0]
        meas = bf.half_power_beamwidth_deg(w, p, LAM, steer)
        form = bf.beamwidth_formula_deg(n, 0.5, LAM, steer)
        assert abs(meas / form - 1) < 0.01, (steer, meas, form)
    # directivity of isotropic elements at lambda/2: N for uniform, N * taper efficiency for a taper
    assert abs(bf.directivity(np.ones(n), p, LAM) - n) < 1e-9
    t = bf.taper(p, "taylor", 35.0)
    assert abs(bf.directivity(t, p, LAM) - np.sum(t) ** 2 / np.sum(t ** 2)) < 1e-9
    # closed form (sinc matrix) vs brute-force integration of the pattern over the sphere
    rng = np.random.default_rng(7)
    pr = np.column_stack([rng.uniform(0, 3, 10), rng.uniform(0, 1.5, 10)])
    w = array_steering(pr, LAM, 20.0, 10.0)[0] * rng.uniform(0.5, 1.0, 10)
    th = np.linspace(0, np.pi, 721)
    ph = np.linspace(0, 2 * np.pi, 1441)[:-1]
    tt, pp = np.meshgrid(th, ph, indexing="ij")
    ux, uy, uz = np.sin(tt) * np.cos(pp), np.sin(tt) * np.sin(pp), np.cos(tt)  # array in the x-z plane
    k = 2 * np.pi / LAM
    af = np.exp(1j * k * (ux[..., None] * pr[:, 0] + uz[..., None] * pr[:, 1])) @ np.conj(w)
    mean_p = np.sum(np.abs(af) ** 2 * np.sin(tt)) * (th[1] - th[0]) * (ph[1] - ph[0]) / (4 * np.pi)
    peak = bf.beam_pattern(w, pr, LAM, 20.0, 10.0)[0]
    assert abs(peak / mean_p / bf.directivity(w, pr, LAM, 20.0, 10.0) - 1) < 0.01
    del uy


# --------------------------------------------------------------------------
# beam squint
# --------------------------------------------------------------------------


def test_beam_squint_phase_shift_vs_true_time_delay():
    p = bf.ula_positions(32, 0.5)  # half a wavelength at f0
    f0 = rb.C  # lambda0 = 1 m
    for f in (0.9 * f0, 1.1 * f0):
        lam = rb.C / f
        for mode, want in (("phase", float(bf.squint_angle_deg(40.0, f0, f))), ("ttd", 40.0)):
            w = bf.steering_weights(p, 40.0, f0, f, mode=mode)
            peak = golden_max(lambda t, w=w, lam=lam: float(bf.beam_pattern(w, p, lam, t)[0]), 25, 55, 1e-8)
            assert abs(peak - want) < 1e-3, (mode, f, peak, want)
    assert abs(bf.max_squint_deg(45.0, 77e9, 4e9) - 2.98) < 0.05


def test_beam_squint_across_an_fmcw_chirp_on_simulated_data():
    """Steer with phase shifters set for the band centre: the measured angle swings across the chirp
    exactly as sin(theta_app) = (f / f0) sin(theta); true-time-delay steering stays on the truth."""
    fc, bw = 9e9, 3e9
    f0 = fc + bw / 2
    wf = rb.FMCW(fc=fc, bandwidth=bw, chirp_duration=100e-6, sample_rate=2.56e6, n_samples=256, n_chirps=2,
                 n_rx=16, rx_spacing=rb.C / f0 / 2)
    rng_m, theta = 5.0, 50.0
    raw = rb.simulate_frame(wf, [rb.Target(range=rng_m, velocity=0.0, angle_deg=theta, snr_db=0)], noise=False)
    t = wf.fast_time()
    tau = 2 * rng_m / rb.C
    worst_ps, worst_ttd, swing = 0.0, 0.0, []
    for k in (0, 64, 128, 192, 255):
        x = np.conj(raw[:, 0, k])  # dechirped FMCW samples carry the conjugate of the steering phase
        f = fc + wf.slope * (t[k] - tau)  # frequency the echo left with (transmitted at t - tau)

        def scan(mode, x=x, f=f):
            return golden_max(lambda a: float(abs(np.vdot(bf.steering_weights(wf.positions, a, f0, f, mode=mode),
                                                         x)) ** 2), 20, 80, 1e-8)
        app = scan("phase")
        want = np.degrees(np.arcsin(f / f0 * np.sin(np.radians(theta))))
        worst_ps = max(worst_ps, abs(app - want))
        worst_ttd = max(worst_ttd, abs(scan("ttd") - theta))
        swing.append(app)
    print(f"phase-shift angle across the chirp: {swing[0]:.2f} .. {swing[-1]:.2f} deg (truth {theta}); "
          f"worst error vs formula {worst_ps:.1e} deg; true time delay worst error {worst_ttd:.1e} deg")
    assert worst_ps < 0.01 and worst_ttd < 0.01
    assert swing[-1] - swing[0] > 15


# --------------------------------------------------------------------------
# calibration errors and coupling
# --------------------------------------------------------------------------


def test_calibration_errors_raise_sidelobes_as_predicted():
    rng = np.random.default_rng(9)
    n = 64
    p = bf.ula_positions(n, 0.5)
    w = bf.taper(p, "chebyshev", 50.0)
    u = np.linspace(0.3, 1.0, 400)  # far sidelobe region (main lobe is |u| < ~0.07)
    a = np.exp(1j * 2 * np.pi * np.outer(u, p[:, 0]))
    for gain_std, ph in ((0.05, 3.0), (0.02, 1.0), (0.1, 6.0)):
        acc = np.zeros(len(u))
        trials = 400
        for _ in range(trials):
            g = bf.channel_errors(n, gain_std, ph, rng)
            acc += np.abs(a @ np.conj(w * g)) ** 2
        peak = np.abs(np.sum(w)) ** 2 * np.exp(-np.radians(ph) ** 2)
        meas = 10 * np.log10(acc.mean() / trials / peak)
        pred = bf.expected_sidelobe_floor_db(w, gain_std, ph)
        designed = 10 * np.log10(np.mean(np.abs(a @ w) ** 2) / np.abs(np.sum(w)) ** 2)
        pred_total = 10 * np.log10(10 ** (pred / 10) + 10 ** (designed / 10))
        print(f"errors {gain_std:.2f} / {ph:.0f} deg: mean sidelobe {meas:6.2f} dB, predicted {pred_total:6.2f} dB")
        assert abs(meas - pred_total) < 0.3
        assert meas > -50.0
    # mutual coupling: raises sidelobes; the known coupling matrix undoes it exactly
    # The array really measures M a, so weights w act like M^H w on the ideal steering vectors.
    cm = bf.mutual_coupling_matrix(n, [0.3 * np.exp(-1j), 0.1])
    w0 = bf.taper(p, "chebyshev", 40.0)
    psl_coupled = bf.peak_sidelobe_db(cm.conj().T @ w0, p, LAM)
    print(f"mutual coupling: designed -40.00 dB, with coupling {psl_coupled:.2f} dB")
    assert psl_coupled > -39.0
    w_fix = np.linalg.solve(cm.conj().T, w0)  # weights M^-H w: (M^-H w)^H M a = w^H a
    assert np.allclose(cm.conj().T @ w_fix, w0, atol=1e-12)
    assert abs(bf.peak_sidelobe_db(cm.conj().T @ w_fix, p, LAM) + 40.0) < 0.01


# --------------------------------------------------------------------------
# simulator effect, end to end
# --------------------------------------------------------------------------


def _radar():
    return rb.FMCW(fc=10e9, bandwidth=150e6, chirp_duration=100e-6, idle_time=20e-6, sample_rate=2.56e6,
                   n_samples=256, n_chirps=64, n_rx=8)


def test_directional_noise_effect_has_rank_one_covariance():
    wf = _radar()
    eff = bf.DirectionalNoise(inr_db=20.0, azimuth_deg=-35.0)
    raw = rb.simulate_frame(wf, [], effects=[eff], rng=1)
    x = raw.reshape(wf.n_rx, -1)
    r = x @ x.conj().T / x.shape[1]
    a = array_steering(wf.positions, wf.wavelength, -35.0)[0]
    want = 100.0 * np.outer(np.conj(a), a) + np.eye(wf.n_rx)  # raw FMCW: conjugate steering phase
    assert np.max(np.abs(r - want)) / 100 < 0.03
    # after range compression the interferer has the canonical steering vector: angle = -35 deg
    rd = rb.range_doppler(raw, wf)
    rr = bf.estimate_interference_covariance(rd, None)
    vec = np.linalg.eigh(rr)[1][:, -1]
    assert abs(abs(np.vdot(vec, a)) / np.sqrt(wf.n_rx) - 1) < 1e-3


def _manual_chain(raw, wf, method):
    """range-Doppler -> beamform stage -> power -> CA-CFAR -> peaks (the pipeline's order, by hand)."""
    from radarbench.cfar import ca_cfar_2d
    from radarbench.detection import extract_detections, local_maxima
    from radarbench.processing import clutter_notch_bins, noncoherent_power

    rd = rb.range_doppler(raw, wf)
    ex = np.repeat(clutter_notch_bins("hann", wf.n_pulses)[:, None], rd.shape[2], axis=1)
    ctx = registry.StageContext(wf, rb.PipelineSettings(), wf.range_axis(), wf.velocity_axis(), exclude=ex)
    out = bf.beamform_stage(method)(rd, ctx)
    power = noncoherent_power(out.cube)
    cf = ca_cfar_2d(power, (2, 2), (4, 8), 1e-6, out.cube.shape[0], exclude=ex)
    mask = local_maxima(power, cf.mask)
    dets = extract_detections(rd, power, mask, cf.noise, wf, wf.range_axis(), wf.velocity_axis())
    coupling = wf.centre_frequency / wf.slope  # FMCW range-Doppler coupling, as in the pipeline
    for d in dets:
        d.range -= d.velocity * coupling
    return dets, out


def test_end_to_end_adaptive_beamforming_recovers_target_under_interference():
    wf = _radar()
    truth = rb.Target(range=60.0, velocity=8.0, angle_deg=10.0, snr_db=-12.0)
    jam = bf.DirectionalNoise(inr_db=30.0, azimuth_deg=-35.0)
    rows = {}
    for method in ("none", "whiten", "project"):
        er, ev, ea, miss, fa = [], [], [], 0, 0
        for seed in range(6):
            raw = rb.simulate_frame(wf, [truth], effects=[jam], rng=seed)
            dets, out = _manual_chain(raw, wf, method)
            near = [d for d in dets if abs(d.range - 60) < 2 and abs(d.velocity - 8) < 2]
            fa += len(dets) - len(near)
            if not near:
                miss += 1
                continue
            d = near[0]
            er.append(d.range - truth.range)
            ev.append(d.velocity - truth.velocity)
            if out.covariance is not None:
                x = rb.range_doppler(raw, wf)[:, d.doppler_bin, d.range_bin]
                ea.append(bf.adaptive_angle(x, wf.positions, wf.wavelength, out.covariance) - truth.angle_deg)
        rows[method] = (miss, fa, er, ev, ea)
        rms = (lambda e: float(np.sqrt(np.mean(np.square(e)))) if e else float("nan"))  # noqa: E731
        print(f"{method:8s}: missed {miss}/6, false alarms {fa}, range RMSE {rms(er):.4f} m, "
              f"velocity RMSE {rms(ev):.4f} m/s, angle RMSE {rms(ea):.3f} deg")
    miss, fa, er, ev, _ = rows["none"]
    assert miss >= 5 or fa > 50   # without spatial processing the target is lost in the interference
    for m in ("whiten", "project"):
        miss, fa, er, ev, ea = rows[m]
        assert miss == 0 and fa <= 1
        assert np.sqrt(np.mean(np.square(er))) < 0.1 * wf.range_resolution
        assert np.sqrt(np.mean(np.square(ev))) < 0.1 * wf.velocity_resolution
        assert np.sqrt(np.mean(np.square(ea))) < 0.5


@pytest.mark.skipif("beamform" not in registry.KINDS, reason="pipeline 'beamform' stage patch not applied yet")
def test_pipeline_beamform_stage_end_to_end():
    wf = _radar()
    truth = rb.Target(range=60.0, velocity=3.0, angle_deg=10.0, snr_db=-12.0)  # near the notch: refinement runs
    jam = bf.DirectionalNoise(inr_db=30.0, azimuth_deg=-35.0)
    for spec, angle in (("whiten", "adaptive"), ("project", "adaptive")):
        er, ev, ea, fa = [], [], [], 0
        for seed in range(8):
            raw = rb.simulate_frame(wf, [truth], effects=[jam], rng=seed)
            res = rb.RadarPipeline(wf, rb.PipelineSettings(beamform=spec, angle_method=angle)).process(raw)
            near = [d for d in res.detections if abs(d.range - 60) < 2 and abs(d.velocity - 3) < 2]
            assert near, (spec, seed)
            fa += len(res.detections) - len(near)
            er.append(near[0].range - 60.0)
            ev.append(near[0].velocity - 3.0)
            ea.append(near[0].angle_deg - 10.0)
        rr, rv, ra = (float(np.sqrt(np.mean(np.square(e)))) for e in (er, ev, ea))
        print(f"pipeline beamform={spec}: range RMSE {rr:.4f} m, velocity RMSE {rv:.4f} m/s, "
              f"angle RMSE {ra:.3f} deg, false alarms {fa}")
        assert fa <= 1 and rr < 0.1 * wf.range_resolution and rv < 0.05 * wf.velocity_resolution and ra < 0.5
    # without the stage, the interference swamps the map
    raw = rb.simulate_frame(wf, [truth], effects=[jam], rng=0)
    plain = rb.RadarPipeline(wf).process(raw)
    assert not any(abs(d.range - 60) < 2 and abs(d.velocity - 3) < 2 for d in plain.detections) \
        or len(plain.detections) > 20


def test_beamform_stage_registered_names():
    assert dict(registry.available("angle")).get("adaptive")
    if "beamform" in registry.KINDS:
        names = dict(registry.available("beamform"))
        assert {"none", "whiten", "project"} <= set(names)
    with pytest.raises(ValueError):
        bf.beamform_stage("nope")
