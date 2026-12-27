"""radarbench.accel: every backend must give the NumPy reference's answer.

What is checked, and why it is the right check:
* OS-CFAR's noise estimate is a *selection* (the k-th smallest training cell), so
  any correct algorithm returns the very same number: we demand bit-exact equality
  with the original sort/partition code, across seeds, window shapes, wrap modes,
  ties (integer maps), +inf, NaN, and excluded cells (including cells left with no
  training cells at all).
* CFAR detections and the measured false-alarm rate must be identical, and that
  rate must match the design Pfa (a physics prediction, not just "code runs").
* On the street scenes the detections (range, Doppler velocity, angle) and their
  errors against truth must not change by a single bit.
* SAR backprojection sums sines and cosines in a different order on each backend,
  so it must agree to 1e-9 of the image peak, and the NumPy path must reproduce
  ``radarbench.sar.backproject`` exactly; the point target must focus where it is.
* CuPy cannot run here (no GPU), so its code runs on a NumPy-backed stand-in.
"""

from __future__ import annotations

import math
import types

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

import radarbench as orad
from radarbench import accel, cfar
from radarbench.accel import _cupy

HAVE_NUMBA = "numba" in accel.available_backends()


@pytest.fixture
def fake_cupy(monkeypatch):
    """NumPy dressed up as CuPy (``asnumpy`` and all), so the GPU code path can run here."""
    fake = types.SimpleNamespace(**{n: getattr(np, n) for n in dir(np) if not n.startswith("__")})
    fake.asnumpy = lambda a: np.asarray(a)
    monkeypatch.setattr(_cupy, "xp", fake)
    monkeypatch.setitem(accel._probe_cache, "cupy", (_cupy, ""))
    yield fake


def backends(include_fake_cupy=True):
    out = ["numpy"] + (["numba"] if HAVE_NUMBA else [])
    return out + (["cupy"] if include_fake_cupy else [])


@pytest.fixture(params=backends())
def backend(request):
    if request.param == "cupy":
        request.getfixturevalue("fake_cupy")
    with accel.use_backend(request.param) as active:
        assert active == request.param
        yield active


# ---------------------------------------------------------------------------------
# reference implementations: the code as it was before radarbench.accel existed
# ---------------------------------------------------------------------------------


def ref_os_noise(power, guard, train, k_frac, wrap):
    gd, gr = guard
    td, tr = train
    od, orr = gd + td, gr + tr
    tmask = np.ones((2 * od + 1, 2 * orr + 1), dtype=bool)
    tmask[td: td + 2 * gd + 1, tr: tr + 2 * gr + 1] = False
    n_full = int(tmask.sum())
    p = cfar._pad2(power, (od, orr), wrap)
    win = sliding_window_view(p, tmask.shape)
    k = max(1, min(n_full, int(round(k_frac * n_full))))
    noise = np.empty_like(power)
    for i in range(power.shape[0]):
        noise[i] = np.partition(win[i][:, tmask], k - 1, axis=1)[:, k - 1]
    return noise


def ref_os_noise_excluded(power, exclude, guard, train, k_frac, wrap):
    gd, gr = guard
    td, tr = train
    od, orr = gd + td, gr + tr
    tmask = np.ones((2 * od + 1, 2 * orr + 1), dtype=bool)
    tmask[td: td + 2 * gd + 1, tr: tr + 2 * gr + 1] = False
    masked = np.where(exclude, np.inf, power)
    win = sliding_window_view(cfar._pad2(masked, (od, orr), wrap), tmask.shape)
    noise = np.empty_like(power)
    n_train = np.empty(power.shape, dtype=int)
    for i in range(power.shape[0]):
        cells = np.sort(win[i][:, tmask], axis=1)
        n_v = np.isfinite(cells).sum(axis=1)
        k_v = np.clip(np.rint(k_frac * n_v).astype(int), 1, np.maximum(n_v, 1))
        noise[i] = np.take_along_axis(cells, (k_v - 1)[:, None], axis=1)[:, 0]
        n_train[i] = n_v
    return noise, n_train


def ref_log_gamma_cdf_sf(k, z):
    z = np.asarray(z, dtype=float)
    lz = np.log(z)
    i = np.arange(k)
    log_terms = i[:, None] * lz[None, :] - np.array([math.lgamma(j + 1) for j in i])[:, None]
    m = log_terms.max(axis=0)
    log_sf = -z + m + np.log(np.exp(log_terms - m).sum(axis=0))
    j = np.arange(k, k + int(4 * k + 400))
    lt = j[:, None] * lz[None, :] - np.array([math.lgamma(x + 1) for x in j])[:, None]
    m2 = lt.max(axis=0)
    log_cdf_series = -z + m2 + np.log(np.exp(lt - m2).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_cdf_compl = np.log1p(-np.exp(np.minimum(log_sf, 0.0)))
    log_cdf = np.where(log_sf < math.log(0.5), log_cdf_compl, log_cdf_series)
    return log_cdf, np.minimum(log_sf, 0.0)


# ---------------------------------------------------------------------------------
# backend selection
# ---------------------------------------------------------------------------------


def test_default_is_numpy_and_numpy_always_available():
    assert accel.available_backends()[0] == "numpy"
    with accel.use_backend("numpy"):
        assert accel.get_backend() == "numpy"
    assert orad.accel is accel


def test_unknown_name_is_an_error_but_missing_backend_falls_back_silently(monkeypatch):
    with pytest.raises(ValueError):
        accel.set_backend("fortran")
    monkeypatch.setitem(accel._probe_cache, "cupy", (None, "ImportError: No module named 'cupy'"))
    with accel.use_backend("cupy") as active:
        assert active == "numpy" and accel.get_backend() == "numpy"
        info = accel.backend_info()
        assert info["requested"] == "cupy" and "cupy unavailable" in info["reason"]


def test_auto_picks_the_fastest_available(monkeypatch):
    monkeypatch.setitem(accel._probe_cache, "cupy", (None, "no GPU"))
    with accel.use_backend("auto") as active:
        assert active == ("numba" if HAVE_NUMBA else "numpy")


def test_environment_variable_selects_backend(monkeypatch):
    monkeypatch.setenv("RADARBENCH_BACKEND", "numba")
    with accel.use_backend(None) as active:
        assert active == ("numba" if HAVE_NUMBA else "numpy")
    monkeypatch.delenv("RADARBENCH_BACKEND")
    monkeypatch.setenv("RADARBENCH_BACKEND", "numpy")
    with accel.use_backend(None) as active:
        assert active == "numpy"


def test_use_backend_restores_previous_choice():
    before = accel.get_backend()
    with accel.use_backend("auto"):
        pass
    assert accel.get_backend() == before


# ---------------------------------------------------------------------------------
# OS-CFAR selection: bit-exact
# ---------------------------------------------------------------------------------

CASES = [((2, 2), (4, 8), (True, False)), ((1, 3), (3, 6), (False, False)), ((0, 1), (2, 2), (True, True)),
         ((3, 0), (5, 1), (False, True))]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("guard,train,wrap", CASES)
def test_os_noise_bit_exact(backend, seed, guard, train, wrap):
    rng = np.random.default_rng(seed)
    p = rng.exponential(size=(48, 97)) * rng.uniform(0.5, 4, size=(1, 97))  # range-dependent noise floor
    p[10, 20] = 1e6  # a strong target in the training cells of its neighbours
    for k_frac in (0.5, 0.75, 1.0, 0.01):
        got = cfar.os_cfar_2d(p, guard, train, 1e-4, k_frac, wrap=wrap)
        assert np.array_equal(got.noise, ref_os_noise(p, guard, train, k_frac, wrap))


def test_os_noise_ties_and_infinities(backend):
    rng = np.random.default_rng(5)
    p = rng.integers(0, 4, size=(40, 80)).astype(float)  # heavy ties: only 4 distinct values
    assert np.array_equal(cfar.os_cfar_2d(p, dequantise_mode=None).noise,
                          ref_os_noise(p, (2, 2), (4, 8), 0.75, (True, False)))
    p = rng.exponential(size=(40, 80))
    p[5:9, 30:60] = np.inf  # saturated cells are ordinary (very large) values without `exclude`
    assert np.array_equal(cfar.os_cfar_2d(p).noise, ref_os_noise(p, (2, 2), (4, 8), 0.75, (True, False)))


def test_os_noise_nan_takes_the_reference_path(backend):
    p = np.random.default_rng(6).exponential(size=(30, 60))
    p[7, 7] = np.nan
    got = cfar.os_cfar_2d(p, dequantise_mode=None).noise
    assert np.array_equal(got, ref_os_noise(p, (2, 2), (4, 8), 0.75, (True, False)), equal_nan=True)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_os_noise_excluded_bit_exact(backend, seed):
    rng = np.random.default_rng(seed)
    p = rng.exponential(size=(64, 120))
    exclude = np.zeros(p.shape, bool)
    exclude[30:33] = True  # zero-velocity notch rows
    exclude[:, 100:104] = True  # a blanked range strip
    exclude |= rng.random(p.shape) < 0.03  # scattered bad cells
    exclude[50:64, 0:30] = True  # a block wider than the ring: cells with n_v = 0
    noise, n_train = ref_os_noise_excluded(p, exclude, (2, 2), (4, 8), 0.75, (True, False))
    assert (n_train == 0).any()
    tmask = np.ones((13, 21), bool)
    tmask[4:9, 8:13] = False
    counts = np.arange(tmask.sum() + 1)
    k_table = np.clip(np.rint(0.75 * counts).astype(int), 1, np.maximum(counts, 1))
    got, got_n = accel.os_noise_excluded(cfar._pad2(np.where(exclude, np.inf, p), (6, 10), (True, False)),
                                         tmask, k_table, p.shape)
    assert np.array_equal(got, noise) and np.array_equal(got_n, n_train)
    assert np.all(np.isinf(got[n_train == 0]))  # starved cells stay inf so _merge_starved sees them


def test_os_cfar_full_result_identical_across_backends_with_exclusion():
    rng = np.random.default_rng(11)
    p = rng.gamma(4, size=(128, 256))
    p[60, 100] = p[61, 100] = 400.0
    exclude = np.zeros(p.shape, bool)
    exclude[62:67] = True
    results = {}
    for b in backends(include_fake_cupy=False):
        with accel.use_backend(b):
            results[b] = cfar.os_cfar_2d(p, pfa=1e-5, n_integrated=4, exclude=exclude, cell_efficiency=0.8)
    ref = results["numpy"]
    for r in results.values():
        for f in ("mask", "threshold", "noise", "alpha", "n_train"):
            assert np.array_equal(np.asarray(getattr(r, f)), np.asarray(getattr(ref, f)))


def test_measured_pfa_identical_and_matches_design(backend):
    """Noise only: false alarms must be identical on every backend and near the design Pfa.

    256 x 1024 cells of exponential noise at Pfa = 1e-3 predict 262 false alarms
    (Poisson spread ~ +-16; windowed-bin correlation is absent here, so the exact
    alpha applies). Edge cells use reflected padding, a known small bias, so we allow
    +-25 %.
    """
    p = np.random.default_rng(2026).exponential(size=(256, 1024))
    with accel.use_backend("numpy"):
        ref_os = cfar.os_cfar_2d(p, pfa=1e-3).mask
        ref_ca = cfar.ca_cfar_2d(p, pfa=1e-3).mask
    os_ = cfar.os_cfar_2d(p, pfa=1e-3).mask
    ca = cfar.ca_cfar_2d(p, pfa=1e-3).mask
    assert np.array_equal(os_, ref_os) and np.array_equal(ca, ref_ca)
    expect = 1e-3 * p.size
    assert abs(os_.sum() - expect) < 0.25 * expect
    assert abs(ca.sum() - expect) < 0.25 * expect


# ---------------------------------------------------------------------------------
# exact NumPy-level changes in cfar / pipeline
# ---------------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 3, 8, 12, 64])
def test_log_gamma_blocks_bit_identical(k):
    z = np.exp(np.linspace(math.log(k * 1e-14), math.log(30 * k), 12000))
    a, b = cfar._log_gamma_cdf_sf(k, z), ref_log_gamma_cdf_sf(k, z)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_box_sum_and_integer_check_unchanged():
    rng = np.random.default_rng(3)
    x = rng.exponential(size=(20, 30))
    for axis in (0, 1):
        for half in (0, 1, 4):
            c = np.cumsum(x, axis=axis)
            c = np.concatenate([np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis)
            n = x.shape[axis] - 2 * half
            ref = np.take(c, np.arange(2 * half + 1, 2 * half + 1 + n), axis=axis) - np.take(c, np.arange(n), axis=axis)
            assert np.array_equal(cfar._box_sum_1d(x, half, axis), ref)
    ints = rng.integers(0, 50, size=(30, 40)).astype(float)
    assert cfar.is_integer_map(ints) and not cfar.is_integer_map(ints + 0.5)
    ints[-1, -1] = 0.25  # non-integer only beyond the quick 64-sample check
    assert not cfar.is_integer_map(ints)


def test_gamma_median_cache_is_the_median():
    from radarbench.detection import _gamma_median

    for k in (1, 4, 8):
        m = _gamma_median(k)
        assert abs(float(cfar._gamma_q(k, m)) - 0.5) < 1e-12  # half the probability lies above
        assert _gamma_median(k) == m


# ---------------------------------------------------------------------------------
# full pipeline on the street scenes: nothing moves, velocity included
# ---------------------------------------------------------------------------------


@pytest.mark.parametrize("scene", ["street_77ghz", "crowded_street_77ghz"])
@pytest.mark.parametrize("method", ["ca", "os"])
def test_street_scenes_identical_on_every_backend(scene, method, fake_cupy):
    from radarbench.bench import SCENARIOS, run_chain, tolerances

    runs = {}
    for b in backends():
        with accel.use_backend(b):
            runs[b] = run_chain(SCENARIOS[scene], orad.PipelineSettings(cfar_method=method), max_frames=4,
                                keep_frames="full")
    ref = runs["numpy"]
    rtol, vtol = tolerances(SCENARIOS[scene].waveform)
    assert ref.summary["pd"] > 0.6
    assert ref.summary["range_rmse"] < rtol and ref.summary["velocity_rmse"] < vtol  # Doppler vs truth
    for b, run in runs.items():
        for key in ("pd", "false_per_frame", "range_rmse", "velocity_rmse", "angle_rmse"):
            assert run.summary[key] == ref.summary[key] or (
                math.isnan(run.summary[key]) and math.isnan(ref.summary[key])), (b, key)
        for fa, fb in zip(run.frames, ref.frames):
            assert np.array_equal(fa.mask, fb.mask)
            assert [(d.range, d.velocity, d.angle_deg) for d in fa.detections] == \
                   [(d.range, d.velocity, d.angle_deg) for d in fb.detections]


# ---------------------------------------------------------------------------------
# SAR backprojection
# ---------------------------------------------------------------------------------


def _sar_case(kind):
    from radarbench.sar import Track, simulate_sar
    from radarbench.sar.compress import range_profiles
    from radarbench.waveforms import FMCW, LFMPulse, Pulsed

    if kind == "fmcw":
        wf = FMCW(fc=76.5e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                  n_samples=200, n_chirps=1)
        n = 120
        tr = Track.rail((np.arange(n) - (n - 1) / 2) * wf.wavelength / 4)
        truth = (0.05, 6.0)
        xg, yg = np.linspace(-0.4, 0.4, 41), np.linspace(5.5, 6.5, 33)
    else:
        wf = Pulsed(fc=3.0e9, pulse=LFMPulse(width=2e-6, bandwidth_hz=150e6), pri=8e-6, n_pulses=1,
                    sample_rate=200e6, blank_during_tx=False)
        n = 100
        tr = Track.rail((np.arange(n) - (n - 1) / 2) * wf.wavelength / 4)
        truth = (1.0, 300.0)
        xg, yg = np.linspace(-6, 6, 41), np.linspace(296, 304, 33)
    raw = simulate_sar(wf, tr, [(truth[0], truth[1], 10.0)], rng=4)
    return wf, tr, raw, truth, xg, yg, range_profiles


@pytest.mark.parametrize("kind", ["fmcw", "pulsed"])
def test_backproject_sum_matches_reference_and_focuses(backend, kind):
    from radarbench.sar import backproject
    from radarbench.sar.compress import is_fmcw

    wf, tr, raw, truth, xg, yg, range_profiles = _sar_case(kind)
    with accel.use_backend("numpy"):
        ref = backproject(raw, wf, track=tr, x_grid=xg, y_grid=yg, aperture_window="hann")
    rc, ra = range_profiles(raw, wf, "hann", 8)
    X, Y = np.meshgrid(xg, yg)
    pts = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    got = accel.backproject_sum(rc, float(ra[0]), float(ra[1] - ra[0]), tr.positions, pts,
                                orad.get_window("hann", len(tr)), fc=wf.fc,
                                slope=wf.slope if is_fmcw(wf) else 0.0,
                                phase_kind="fmcw" if is_fmcw(wf) else "carrier").reshape(X.shape)
    if backend == "numpy":
        assert np.array_equal(got, ref)  # the reference *is* backproject's loop
    assert np.max(np.abs(got - ref)) <= 1e-9 * np.max(np.abs(ref))
    iy, ix = np.unravel_index(np.argmax(np.abs(got)), got.shape)
    assert abs(xg[ix] - truth[0]) <= 2 * (xg[1] - xg[0]) and abs(yg[iy] - truth[1]) <= 2 * (yg[1] - yg[0])


def test_backproject_sum_outside_profile_contributes_nothing(backend):
    rc = np.ones((3, 10), complex)
    pos = np.zeros((3, 3))
    pts = np.array([[0.0, 0.5, 0.0], [0.0, 100.0, 0.0], [0.0, 4.5, 0.0]])  # ranges before, after, inside
    out = accel.backproject_sum(rc, 1.0, 1.0, pos, pts, np.ones(3), fc=1e9, slope=0.0, phase_kind="carrier")
    assert out[0] == 0 and out[1] == 0
    assert abs(abs(out[2]) - 3.0) < 1e-12  # three unit samples, all with the same phase
    with pytest.raises(ValueError):
        accel.backproject_sum(rc, 1.0, 1.0, pos, pts, np.ones(3), fc=1e9, slope=0.0, phase_kind="chirp")
