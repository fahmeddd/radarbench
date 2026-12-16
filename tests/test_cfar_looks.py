"""Measured looks per range column (``effective_looks``) and the matching thresholds (``looks=``).

Why: a CFAR set for K = 8 looks runs hot in a column whose noise is worth fewer looks (channels
sharing part of it). These tests pin the maths (exact thresholds, the incomplete gamma function),
that ideal noise is left alone, and that columns with fewer looks get the design rate back.
The real-data proof is in tests/test_validation_cfar_noise.py.
"""
import numpy as np
import pytest

from radarbench import cfar as C
from radarbench.validation.cfar_noise import window_power_correlation

GUARD, TRAIN = (2, 2), (4, 8)
N_RING = len(C.ring_offsets(GUARD, TRAIN))


def test_gamma_sf_matches_reference():
    sp = pytest.importorskip("scipy.special")
    x = np.array([1e-4, 0.3, 2.0, 6.0, 9.5, 20.0, 45.0, 120.0])
    for a in (0.6, 1.0, 2.5, 6.65, 8.0, 23.4):
        ref = sp.gammaincc(a, x)
        assert np.allclose(C._gamma_sf(a, x), ref, rtol=1e-11, atol=1e-300), a


@pytest.mark.parametrize("pfa", [1e-3, 1e-6])
def test_equal_looks_give_the_ordinary_alpha(pfa):
    eff = 0.2872
    ne = C._eff(248, eff)
    assert np.isclose(C.alpha_cut_looks("ca", ne, pfa, 8, 8.0), C.alpha_ca(ne, pfa, 8), rtol=1e-9)
    ke = min(ne, round(186 * eff, 3))
    assert np.isclose(C.alpha_cut_looks("os", ne, pfa, 8, 8.0, ke), C._alpha_os_eff(248, 186, pfa, 8, eff), rtol=1e-9)
    assert np.isclose(C.alpha_cut_looks("log", ne, pfa, 8, 8.0), C.alpha_log(ne, pfa, 8), rtol=1e-9)


@pytest.mark.parametrize("kc", [3.0, 6.7, 7.5])
def test_ca_threshold_for_fewer_looks_is_exact(kc):
    """CUT Gamma(kc) (mean K), estimate = mean of N Gamma(K): X / (X + Y) is Beta(kc, N K), so
    Pfa has a closed form; the threshold must reproduce the design rate in it."""
    sp = pytest.importorskip("scipy.special")
    n, k = 71.22, 8
    for pfa in (1e-4, 1e-6):
        a = C.alpha_cut_looks("ca", n, pfa, k, kc)
        c = a * kc / (n * k)
        assert np.isclose(sp.betaincc(kc, n * k, c / (1 + c)), pfa, rtol=1e-8), (kc, pfa)
        assert a > C.alpha_ca(n, pfa, k)   # fewer looks, heavier tail, higher threshold


def _cube(n_maps=4, k=8, nd=255, nr=128, seed=0, shared=None):
    """k channels of complex white noise through a Hann Doppler FFT, (k, nd, nr) per map; ``shared``
    = {column: power} adds a component common to all channels in those columns."""
    rng = np.random.default_rng(seed)
    w = np.hanning(nd)[None, :, None]
    for _ in range(n_maps):
        x = (rng.standard_normal((k, nd, nr)) + 1j * rng.standard_normal((k, nd, nr))) / np.sqrt(2)
        if shared:
            for col, pw in shared.items():
                s = (rng.standard_normal(nd) + 1j * rng.standard_normal(nd)) * np.sqrt(pw / 2)
                x[:, :, col] += s[None, :]
        yield np.fft.fft(x * w, axis=1) / np.sqrt(np.sum(w ** 2))


def test_white_noise_keeps_every_column_at_k():
    rho = window_power_correlation(np.hanning(255), 8)
    lk = np.concatenate([C.effective_looks(c, rho_doppler=rho) for c in _cube(6)])
    assert lk.shape == (6, 128)
    assert np.mean(lk == 8.0) > 0.995, np.unique(lk, return_counts=True)


def test_shared_noise_column_is_measured():
    """Common noise of equal power in all 8 channels: covariance I + J, so tr(R)^2 / tr(R^2) =
    (8 + 8)^2 / (8 + 2 * 8 + 64) = 256 / 88 = 2.9 looks."""
    rho = window_power_correlation(np.hanning(255), 8)
    lk = np.concatenate([C.effective_looks(c, rho_doppler=rho) for c in _cube(4, seed=3, shared={40: 1.0, 41: 0.1})])
    assert abs(lk[:, 40].mean() - 256 / 88) < 0.3, lk[:, 40]
    want = (8 * 1.1) ** 2 / (8 * 1.21 + 56 * 0.01)   # a tenth shared: 7.56 looks
    assert (lk[:, 41] < 8).sum() >= 3 and abs(lk[:, 41].mean() - want) < 0.4, lk[:, 41]  # mild: the gate may miss one
    assert np.mean(lk[:, np.r_[0:40, 42:128]] == 8.0) > 0.98


def test_single_channel_returns_k():
    lk = C.effective_looks(np.ones((1, 32, 16), complex))
    assert np.all(lk == 1.0)


@pytest.mark.parametrize("fn", [C.ca_cfar_2d, C.os_cfar_2d, C.log_cfar_2d])
def test_looks_restore_the_design_rate_in_fewer_look_columns(fn):
    """Gamma(8) noise with a few columns of Gamma(5) noise (same mean): set for 8 looks the CFAR
    runs ~5x hot there; told those columns hold 5 looks it is back near the design rate, and the
    other columns are untouched."""
    rng = np.random.default_rng(7)
    cols = np.array([30, 31, 60, 61, 90, 91])
    looks = np.full((1, 128), 8.0)
    looks[0, cols] = 5.0
    pfa = 1e-3
    hot = fixed = cells = 0
    for _ in range(60):
        p = rng.gamma(8, 1 / 8, size=(128, 128))
        p[:, cols] = rng.gamma(5, 1 / 5, size=(128, len(cols)))
        a = fn(p, GUARD, TRAIN, pfa=pfa, n_integrated=8)
        b = fn(p, GUARD, TRAIN, pfa=pfa, n_integrated=8, looks=looks)
        hot += int(a.mask[:, cols].sum())
        fixed += int(b.mask[:, cols].sum())
        cells += 128 * len(cols)
        other = np.setdiff1d(np.arange(128), cols)
        assert np.array_equal(a.mask[:, other], b.mask[:, other])
    assert hot / cells / pfa > 3.0, hot / cells / pfa
    assert 0.6 < fixed / cells / pfa < 1.5, fixed / cells / pfa


def test_looks_pass_through_equalise():
    rng = np.random.default_rng(1)
    p = rng.gamma(8, 1 / 8, size=(128, 128))
    looks = np.full((1, 128), 8.0)
    a = C.ca_cfar_2d(p, GUARD, TRAIN, pfa=1e-3, n_integrated=8, equalise=True)
    b = C.ca_cfar_2d(p, GUARD, TRAIN, pfa=1e-3, n_integrated=8, equalise=True, looks=looks)
    assert np.array_equal(a.mask, b.mask) and np.allclose(a.threshold, b.threshold)
    looks[0, 50] = 6.0
    c = C.ca_cfar_2d(p, GUARD, TRAIN, pfa=1e-3, n_integrated=8, equalise=True, looks=looks)
    assert np.all(c.threshold[:, 50] > a.threshold[:, 50]) and np.allclose(c.threshold[:, 49], a.threshold[:, 49])


def test_balance_channels_restores_looks_and_rate():
    """One channel 4x noisier in a few columns (looks ~5.3 there): measured looks alone raise the
    threshold; balancing the channels first brings the looks back to ~8 and the rate to design,
    without touching other columns."""
    rho = window_power_correlation(np.hanning(255), 8)
    rng = np.random.default_rng(11)
    cols = np.array([30, 31, 70, 71])
    pfa, hits_raw, hits_bal, cells = 1e-3, 0, 0, 0
    for c in _cube(8, seed=5):
        c = c.copy()
        c[3][:, cols] *= 2.0                         # channel 3: 4x the noise power there
        c[3][:, cols] *= np.exp(1j * rng.uniform(0, 2 * np.pi, (255, len(cols))))
        lk = C.effective_looks(c, rho_doppler=rho)
        assert np.all(lk[0, cols] < 7)
        b = C.balance_channels(c, lk[0] < 8)
        assert np.array_equal(b[:, :, 0], c[:, :, 0])
        lkb = C.effective_looks(b, rho_doppler=rho)
        assert np.mean(lkb[0, cols] == 8) >= 0.5
        p_raw = (np.abs(c) ** 2).sum(0)
        p_bal = (np.abs(b) ** 2).sum(0)
        hits_raw += int(C.ca_cfar_2d(p_raw, GUARD, TRAIN, pfa=pfa, n_integrated=8, equalise=True).mask[:, cols].sum())
        hits_bal += int(C.ca_cfar_2d(p_bal, GUARD, TRAIN, pfa=pfa, n_integrated=8, equalise=True, looks=lkb).mask[:, cols].sum())
        cells += 255 * len(cols)
    assert hits_raw / cells / pfa > 1.8
    assert 0.5 < hits_bal / cells / pfa < 1.5, hits_bal / cells / pfa


def _unequal(seed, cols, k=8):
    rng = np.random.default_rng(seed)
    for c in _cube(8, seed=seed):
        c = c.copy()
        c[3][:, cols] *= 2.0 * np.exp(1j * rng.uniform(0, 2 * np.pi, (255, len(cols))))
        yield c


def test_looks_alone_under_corrects_unequal_channels():
    """K_eff matches two moments, not the far tail: one channel at 4x (K_eff 5.3) still runs hot with
    looks= alone; balancing the channels first brings it back."""
    rho = window_power_correlation(np.hanning(255), 8)
    cols = np.array([30, 31, 70, 71])
    pfa, meas, bal, cells = 1e-3, 0, 0, 0
    for c in _unequal(21, cols):
        lk = C.effective_looks(c, rho_doppler=rho)
        meas += int(C.ca_cfar_2d((np.abs(c) ** 2).sum(0), GUARD, TRAIN, pfa=pfa, n_integrated=8, equalise=True,
                                 looks=lk).mask[:, cols].sum())
        b = C.balance_channels(c, lk[0] < 8)
        lkb = C.effective_looks(b, rho_doppler=rho)
        bal += int(C.ca_cfar_2d((np.abs(b) ** 2).sum(0), GUARD, TRAIN, pfa=pfa, n_integrated=8, equalise=True,
                                looks=lkb).mask[:, cols].sum())
        cells += 255 * len(cols)
    assert meas / cells / pfa > 1.8, meas / cells / pfa
    assert bal / cells / pfa < 1.5, bal / cells / pfa


def test_signal_gate_keeps_a_coherent_echo_column_at_k():
    """A weak echo spread along one column and seen alike by every channel (a small drone's body line
    inside its own rotor-spread column) lowers K_eff and would raise that column's threshold; with
    signal_gate the column keeps K, while a column whose extra noise sits in one channel is still
    flagged."""
    rho = window_power_correlation(np.hanning(255), 8)
    rng = np.random.default_rng(4)
    for c in _cube(3, seed=9):
        c = c.copy()
        steer = np.exp(1j * rng.uniform(0, 2 * np.pi, 8))
        c[:, :, 70] += 0.7 * steer[:, None] * np.exp(1j * rng.uniform(0, 2 * np.pi, 255))[None, :]
        c[3][:, 30] *= 2.0
        plain = C.effective_looks(c, rho_doppler=rho)
        gated = C.effective_looks(c, rho_doppler=rho, signal_gate=0.5)
        assert plain[0, 70] < 8 and gated[0, 70] == 8
        assert plain[0, 30] < 8 and gated[0, 30] == plain[0, 30]


def test_balance_neighbours_default_is_unchanged():
    """neighbours=0 (the default) touches exactly the chosen columns, as before round 3."""
    c = next(_cube(1, seed=3))
    c[3][:, 40] *= 2.0
    cols = np.zeros(c.shape[2], bool)
    cols[40] = True
    a = C.balance_channels(c, cols)
    b = C.balance_channels(c, cols, neighbours=0)
    assert np.array_equal(a, b)
    assert np.array_equal(a[:, :, 39], c[:, :, 39]) and np.array_equal(a[:, :, 41], c[:, :, 41])
    d = C.balance_channels(c, cols, neighbours=2)
    assert np.array_equal(d[:, :, 40], a[:, :, 40])
    assert not np.array_equal(d[:, :, 41], c[:, :, 41]) and np.array_equal(d[:, :, 43], c[:, :, 43])


def test_balance_neighbours_fixes_the_leaked_columns():
    """A Hann range window spreads one channel's extra noise from its column into the next ones,
    too weakly for effective_looks to flag them: one channel at 4x in the centre column and 2x
    one column away. Balancing only the flagged column leaves the neighbours hot at 1e-3; with
    neighbours=2 they come back to the design rate."""
    rho = window_power_correlation(np.hanning(255), 8)
    rng = np.random.default_rng(17)
    centre = np.array([30, 70])
    side = np.array([29, 31, 69, 71])
    pfa, h0, h2, cells = 1e-3, 0, 0, 0
    for c in _cube(40, seed=13):
        c = c.copy()
        c[3][:, centre] *= 2.0 * np.exp(1j * rng.uniform(0, 2 * np.pi, (255, len(centre))))
        c[3][:, side] *= np.sqrt(2.0) * np.exp(1j * rng.uniform(0, 2 * np.pi, (255, len(side))))
        lk = C.effective_looks(c, rho_doppler=rho)
        for nb in (0, 2):
            b = C.balance_channels(c, lk[0] < 8, neighbours=nb)
            lkb = C.effective_looks(b, rho_doppler=rho)
            m = C.ca_cfar_2d((np.abs(b) ** 2).sum(0), GUARD, TRAIN, pfa=pfa, n_integrated=8, equalise=True,
                             looks=lkb).mask[:, side].sum()
            if nb == 0:
                h0 += int(m)
            else:
                h2 += int(m)
        cells += 255 * len(side)
    assert h0 / cells / pfa > 1.35, h0 / cells / pfa   # seeded: 1.50
    assert 0.6 < h2 / cells / pfa < 1.25, h2 / cells / pfa   # seeded: 1.18


def test_balance_neighbours_leave_a_gated_coherent_column_alone():
    """With signal_gate, a coherent echo's column is not flagged, so neighbours= has nothing to grow
    from: the cube is the same with and without it, and a target there is found as before."""
    rho = window_power_correlation(np.hanning(255), 8)
    rng = np.random.default_rng(4)
    for c in _cube(3, seed=9):
        c = c.copy()
        steer = np.exp(1j * rng.uniform(0, 2 * np.pi, 8))
        c[:, :, 70] += 0.7 * steer[:, None] * np.exp(1j * rng.uniform(0, 2 * np.pi, 255))[None, :]
        lk = C.effective_looks(c, rho_doppler=rho, signal_gate=0.5)
        assert lk[0, 70] == 8
        assert np.array_equal(C.balance_channels(c, lk[0] < 8, neighbours=2), C.balance_channels(c, lk[0] < 8))


def test_matched_gamma_under_corrects_the_far_tail():
    """Why looks= alone is not enough for unequal channels: one channel at 4x and seven at 1x has
    K_eff = 121 / 23 = 5.26 and the same mean as Gamma(5.26), but its true tail at the Gamma
    threshold is 1.4x / 5.4x / 27x the design rate at 1e-2 / 1e-4 / 1e-6."""
    st = pytest.importorskip("scipy.stats")
    integrate = pytest.importorskip("scipy.integrate")

    def sf_true(t):   # P(4 E + Gamma(7) > t)
        f = lambda y: st.gamma.pdf(y, 7) * np.exp(-(t - y) / 4)  # noqa: E731
        return st.gamma.sf(t, 7) + integrate.quad(f, 0, t, limit=200)[0]

    ke = 121 / 23
    got = [sf_true(st.gamma.isf(p, ke, scale=11 / ke)) / p for p in (1e-2, 1e-4, 1e-6)]
    assert np.allclose(got, [1.41, 5.38, 27.3], rtol=0.02), got
