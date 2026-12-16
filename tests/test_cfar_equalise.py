"""Range-floor equalisation for 2-D CFAR (``equalise=True``), checked in simulation.

The real-data proof is in tests/test_validation_cfar_noise.py; these tests pin the mechanism:
on a flat floor equalising changes nothing that matters, on a floor that steps or rolls off
across range it restores the design false-alarm rate, and targets are still found.
"""
import numpy as np
import pytest

from radarbench import cfar as C

GUARD, TRAIN = (2, 2), (4, 8)
N_RING = len(C.ring_offsets(GUARD, TRAIN))


def _noise_maps(n_maps, k=8, shape=(128, 128), seed=0):
    """Independent Gamma(k)/k cells: k non-coherently added channels of white noise."""
    rng = np.random.default_rng(seed)
    return rng.gamma(k, 1.0 / k, size=(n_maps, *shape))


def _floor():
    """A real-looking range floor: a +3 dB stripe (a strong reflector's phase noise) and a
    filter roll-off over the last 24 range columns."""
    f = np.ones(128)
    f[60] = 2.0
    f[104:] = np.linspace(1.0, 0.3, 24)
    return f


def _rate(maps, pfa, equalise, floor=None, k=8):
    hits = cells = 0
    for p in maps:
        q = p if floor is None else p * floor
        res = C.ca_cfar_2d(q, GUARD, TRAIN, pfa=pfa, n_integrated=k, equalise=equalise)
        m = res.mask[:, 10:118]
        hits += int(m.sum())
        cells += m.size
    return hits / cells / pfa


def test_flat_floor_rate_is_unchanged():
    maps = _noise_maps(150)
    plain, eq = _rate(maps, 1e-3, False), _rate(maps, 1e-3, True)
    assert 0.8 < plain < 1.25 and 0.8 < eq < 1.3, (plain, eq)


def test_uneven_floor_runs_hot_without_and_at_design_with_equalisation():
    maps = _noise_maps(150, seed=1)
    plain = _rate(maps, 1e-4, False, _floor())
    eq = _rate(maps, 1e-4, True, _floor())
    assert plain > 3.0, plain
    assert 0.6 < eq < 1.6, eq


def test_threshold_and_noise_are_in_original_units():
    """Same noise estimate as a CFAR run on a map that really had a flat floor, scaled back."""
    flat = _noise_maps(1, seed=2)[0]
    p = flat * _floor()
    for fn in (C.ca_cfar_2d, C.os_cfar_2d, C.log_cfar_2d):
        res = fn(p, GUARD, TRAIN, pfa=1e-3, n_integrated=8, equalise=True)
        g = C.range_floor_gain(p)
        ref = fn(p / g, GUARD, TRAIN, pfa=1e-3, n_integrated=8)
        assert np.allclose(res.noise, ref.noise * g)
        assert np.allclose(res.threshold, np.asarray(res.alpha) * ref.noise * g)
        assert np.mean(res.mask != (p > res.threshold)) < 1e-4
        # the gain's own noise is allowed for by a slightly stricter alpha, never a looser one
        assert np.all(np.asarray(res.alpha) >= np.asarray(ref.alpha) - 1e-12)
    ca = C.ca_cfar_2d(p, GUARD, TRAIN, pfa=1e-3, n_integrated=8, equalise=True)
    ratio = ca.noise[:, 10:118] / _floor()[10:118]
    assert np.isclose(np.median(ratio), 1.0, rtol=0.1)


def test_targets_are_still_found():
    """A target spreading over a few Doppler rows barely moves its column's median."""
    p = _noise_maps(1, seed=3)[0] * _floor()
    snr = 10 ** (20 / 10)
    for d, r in [(20, 30), (70, 60), (100, 110)]:
        p[d - 2:d + 3, r] += snr * _floor()[r] * np.array([0.1, 0.5, 1.0, 0.5, 0.1])
    res = C.ca_cfar_2d(p, GUARD, TRAIN, pfa=1e-6, n_integrated=8, equalise=True)
    assert res.mask[20, 30] and res.mask[70, 60] and res.mask[100, 110]


def test_gain_honours_exclude_and_short_columns():
    p = _noise_maps(1, seed=4)[0] * _floor()
    ex = np.zeros(p.shape, bool)
    ex[60:68] = True
    p_ex = p.copy()
    p_ex[60:68] = 0.0          # a notch empties these rows: they must not pull the median down
    g = C.range_floor_gain(p_ex, ex)
    assert g.shape == (1, 128)
    assert np.allclose(np.delete(g[0, :100], 60), 1.0, atol=0.15) and np.isclose(g[0, 60], 2.0, rtol=0.15)
    assert np.all(C.range_floor_gain(p[:8]) == 1.0)   # too few Doppler rows: left alone


def test_estimate_n_integrated_on_equalised_maps():
    maps = _noise_maps(6, seed=5) * _floor()
    assert C.estimate_n_integrated(maps, equalise=True) == pytest.approx(8, abs=1)


def test_os_and_log_equalised_rates_in_uneven_floor():
    maps = _noise_maps(80, seed=6)
    for fn in (C.os_cfar_2d, C.log_cfar_2d):
        hits = cells = 0
        for p in maps:
            m = fn(p * _floor(), GUARD, TRAIN, pfa=1e-3, n_integrated=8, equalise=True).mask[:, 10:118]
            hits += int(m.sum())
            cells += m.size
        assert 0.6 < hits / cells / 1e-3 < 1.6, (fn.__name__, hits / cells / 1e-3)


def test_gain_noise_is_measured_from_the_map():
    """The split-half estimate of the per-column gain's log-variance matches the actual spread of
    column medians over many independent maps."""
    maps = _noise_maps(60, shape=(256, 128), seed=7)
    actual = np.var(np.log(np.median(maps, axis=1)))
    est = np.mean([C.gain_log_variance(m) for m in maps])
    assert 0.7 < est / actual < 1.4, (est, actual)
    assert C.gain_log_variance(maps[0][:8]) == 0.0


def test_equalised_rate_holds_in_the_far_tail():
    """Without allowing for the gain's own noise, equalising runs ~1.3-1.5x hot at 1e-5..1e-6
    (simulation); with it, the rate stays at design far out in the tail."""
    maps = _noise_maps(400, seed=8)
    assert 0.6 < _rate(maps, 1e-5, True) < 1.5


def test_pipeline_setting_cfar_equalise():
    """PipelineSettings(cfar_equalise=True) runs the pipeline's CFAR with equalise=True (off by default):
    the target is still found at the right range and velocity, and the threshold changes."""
    import radarbench as orad
    from radarbench.simulate import simulate_frame
    assert orad.PipelineSettings().cfar_equalise is False
    wf = orad.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, sample_rate=10e6, n_samples=128,
                   n_chirps=64, n_rx=4)
    ra = wf.range_axis()
    raw = simulate_frame(wf, [orad.Target(float(ra[40]), 3.0, angle_deg=5.0, snr_db=-10)], rng=1)
    plain = orad.RadarPipeline(wf).process(raw)
    pipe = orad.RadarPipeline(wf, orad.PipelineSettings(cfar_equalise=True))
    eq = pipe.process(raw)
    for res in (plain, eq):
        (d,) = res.detections
        assert abs(d.range - ra[40]) < 0.1 and abs(d.velocity - 3.0) < 0.1
    assert not np.allclose(eq.threshold, plain.threshold)  # the equalised CFAR really ran
