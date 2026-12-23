"""points_3d and the board-like TI-style settings, on simulated echoes whose truth is known exactly."""

import math

import numpy as np
import pytest

import radarbench as rb
from radarbench.points3d import (
    ONE_LIMIT,
    TWO_CHECKS,
    Points3DSettings,
    _gamma_quantile,
    noise_per_range,
    points_3d,
    relax_directions,
)
from radarbench.ti_style import COLORADAR_BOARD, second_direction_bin, ti_style_points
from radarbench.validation import point_cloud_coloradar as cr

POST_FFT_GAIN_DB = 10 * math.log10(128 * 128) - 2 * 2.5  # both FFTs, less about 2.5 dB of window loss each


def _targets(items):
    """(range, velocity, azimuth, elevation, SNR per channel after the FFTs)"""
    return [rb.Target(r, v, az, elevation_deg=el, snr_db=s - POST_FFT_GAIN_DB) for r, v, az, el, s in items]


@pytest.mark.parametrize("reverse", [True, False])
def test_points_have_the_right_place_height_and_speed(reverse):
    """Range, radial velocity, azimuth and elevation, signs included, with chirps stored either way round. A reader that
    reverses the chirps does it to negate the velocity, so the simulator's truth comes back as -v (see rb.FMCW)."""
    wf = cr.waveform(reverse)
    truth = [(3.0, 0.8, -30.0, 20.0, 30.0), (6.0, -1.1, 25.0, -15.0, 30.0), (9.0, 0.3, 5.0, 0.0, 30.0)]
    res = points_3d(rb.simulate_frame(wf, _targets(truth), rng=np.random.default_rng(1)), wf)
    assert len(res.cloud) >= 3
    for r, v, az, el, _ in truth:
        v = -v if reverse else v
        c = res.cloud
        k = int(np.argmin(np.abs(c.range - r) + np.abs(c.velocity - v)))
        assert abs(c.range[k] - r) < 0.05
        assert abs(c.velocity[k] - v) < 0.02
        assert abs(c.azimuth_deg[k] - az) < 1.5
        assert abs(c.elevation_deg[k] - el) < 3.0
        assert np.sign(c.x[k]) == np.sign(az)
        if el:
            assert np.sign(c.z[k]) == np.sign(el)


def test_two_reflectors_in_one_cell_keep_their_own_heights():
    """Same range and speed, 60 deg apart in azimuth, one high and one low: the case of a corridor's two walls."""
    wf = cr.waveform()
    truth = [(5.0, 0.7, -30.0, 15.0, 30.0), (5.0, 0.7, 30.0, -15.0, 27.0)]
    c = points_3d(rb.simulate_frame(wf, _targets(truth), rng=np.random.default_rng(3)), wf).cloud
    near = np.abs(c.range - 5.0) < 0.2
    for _, _, az, el, _ in truth:
        assert np.min(np.abs(c.azimuth_deg[near] - az) + np.abs(c.elevation_deg[near] - el)) < 4.0


def test_refitting_is_what_makes_close_pairs_right():
    """Two waves 0.3 apart in u (17 deg), random phases: without re-fitting the median height error is several times
    larger."""
    wf = cr.waveform()
    p = np.asarray(wf.positions) / wf.wavelength
    rng = np.random.default_rng(0)
    ph = np.exp(2j * np.pi * rng.uniform(0, 1, (200, 2)))
    x = 10 * ph[:, :1] * np.exp(2j * np.pi * (-0.15 * p[:, 0] + 0.25 * p[:, 1]))
    x = x + 8 * ph[:, 1:] * np.exp(2j * np.pi * (0.15 * p[:, 0] - 0.25 * p[:, 1]))
    x = x + rng.normal(0, 0.3, x.shape) + 1j * rng.normal(0, 0.3, x.shape)
    err = {}
    for n in (0, 4):
        u, w, _, on, _ = relax_directions(x, wf, 0.18, n_refits=n)
        assert on.all()
        w = np.take_along_axis(w, np.argsort(u, axis=1), axis=1)
        err[n] = np.median(np.abs(w - [0.25, -0.25]))
    assert err[4] < 0.015
    assert err[0] > 3 * err[4]


def test_noise_alone_gives_almost_no_points():
    wf = cr.waveform()
    rng = np.random.default_rng(0)
    n = sum(len(points_3d(rb.simulate_frame(wf, [], rng=rng), wf).cloud) for _ in range(20))
    assert n == 0


def test_a_flat_array_gives_a_flat_cloud():
    base = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, sample_rate=4e6, n_samples=128, n_chirps=128, n_rx=4)
    wf = rb.TDMMIMO(base=base, n_tx=2)
    raw = rb.simulate_frame(wf, _targets([(6.0, 1.0, 20.0, 0.0, 30.0)]), rng=np.random.default_rng(2))
    c = points_3d(raw, wf).cloud
    k = int(np.argmax(c.snr_db))
    assert np.all(c.z == 0)
    assert abs(c.azimuth_deg[k] - 20.0) < 1.5 and abs(c.range[k] - 6.0) < 0.1


def test_noise_estimate_and_gamma_quantile():
    # Gamma law with one look is the exponential law: the quantile is -ln(1 - q)
    assert _gamma_quantile(1, 0.25) == pytest.approx(-math.log(0.75), rel=1e-9)
    rng = np.random.default_rng(0)
    p = np.sum(rng.exponential(2.0, (12, 4000, 5)), axis=0)
    p[:1500] += 1000.0  # a third of the Doppler axis is full of echoes
    est = noise_per_range(p, 12)
    assert np.all(est > 1.9) and np.all(est < 2.4)
    p2 = np.sum(rng.exponential(2.0, (12, 4000, 5)), axis=0)
    assert np.allclose(noise_per_range(p2, 12), 2.0, rtol=0.03)


def test_relax_counts_reflectors():
    wf = cr.waveform()
    p = np.asarray(wf.positions) / wf.wavelength

    def wave(u, w):
        return np.exp(2j * np.pi * (p[:, 0] * u + p[:, 1] * w))

    x = np.array([10 * wave(0.3, 0.1), 10 * wave(-0.5, 0.2) + 7 * wave(0.4, -0.2)])
    u, w, a, on, left = relax_directions(x, wf, 0.01)
    assert on.tolist() == [[True, False], [True, True]]
    assert u[0, 0] == pytest.approx(0.3, abs=2e-3) and w[0, 0] == pytest.approx(0.1, abs=5e-3)
    assert sorted(np.round(u[1], 1)) == [-0.5, 0.4]
    assert left[0] < 0.1


def test_bad_input():
    wf = cr.waveform()
    with pytest.raises(ValueError, match="raw shape"):
        points_3d(np.zeros((4, 3, 128)), wf)
    with pytest.raises(ValueError, match="max_sources"):
        points_3d(np.zeros(wf.raw_shape), wf, Points3DSettings(max_sources=0))
    assert len(points_3d(np.zeros(wf.raw_shape, complex), wf).cloud) == 0


@pytest.mark.parametrize("value", [np.nan, np.inf, complex(0, np.nan)])
def test_one_bad_sample_is_an_error_not_an_empty_cloud(value):
    wf = cr.waveform()
    raw = rb.simulate_frame(wf, _targets([(5.0, 0.5, 10.0, 5.0, 30.0)]), rng=np.random.default_rng(0))
    assert len(points_3d(raw, wf).cloud)
    raw[1, 7, 3] = value
    with pytest.raises(ValueError, match="1 sample.* NaN or infinite"):
        points_3d(raw, wf)


def _line(n):
    return rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, sample_rate=4e6, n_samples=128, n_chirps=64, n_rx=n)


@pytest.mark.parametrize(
    "n, sources, ok",
    [(1, 1, False), (2, 1, False), (2, 2, False), (3, 1, True), (4, 2, False), (4, 1, True), (6, 2, True)],
)
def test_too_few_antennas_to_check_a_direction(n, sources, ok):
    wf = _line(n)
    raw = rb.simulate_frame(wf, [], rng=np.random.default_rng(0))
    s = Points3DSettings(max_sources=sources)
    if ok:
        points_3d(raw, wf, s)
    else:
        with pytest.raises(ValueError, match="antennas"):
            points_3d(raw, wf, s)


def test_the_antenna_limit_is_where_the_check_stops_working():
    """Random antenna values have no direction. With enough antennas Q >= 42 dB rejects them; with 2 it does not."""
    rng = np.random.default_rng(0)
    passed = {}
    for n in (2, 12):
        x = (rng.normal(size=(300, n)) + 1j * rng.normal(size=(300, n))) * math.sqrt(500)
        _, _, a, on, left = relax_directions(x, _line(n), 1.0, 2)
        p = np.maximum(n * np.abs(a) ** 2, 1e-300)
        q = 10 * np.log10(p) + 10 * np.log10(p / np.maximum(left, 1e-12)[:, None])
        passed[n] = np.mean((on & (q >= 42)).any(axis=1))
    assert passed[2] > 0.8 and passed[12] < 0.05


def test_second_direction_bin():
    p = np.full((3, 64), 0.01)
    p[:, 10] = 1.0
    p[:, 9] = p[:, 11] = 0.5
    p[1, 40] = 0.4
    p[2, 12] = 0.2  # still sliding down the first peak: not a second one
    assert second_direction_bin(p, 0.25).tolist() == [-1, 40, -1]


def test_board_settings_limit_and_order():
    wf = cr.waveform()
    rng = np.random.default_rng(5)
    items = [
        (float(r), float(v), float(a), 0.0, 35.0)
        for r, v, a in zip(np.linspace(2, 12, 60), rng.uniform(-2, 2, 60), rng.uniform(-50, 50, 60))
    ]
    raw = rb.simulate_frame(wf, _targets(items), rng=rng)
    from dataclasses import replace

    free = ti_style_points(raw, wf, replace(COLORADAR_BOARD, max_points=None)).detections
    cut = ti_style_points(raw, wf, replace(COLORADAR_BOARD, max_points=20)).detections
    assert len(cut) == 20 < len(free)
    assert min(d.velocity for d in cut) >= -0.03  # the list starts with Doppler bin 0 and counts up: receding first
    with pytest.raises(ValueError, match="grouping"):
        ti_style_points(raw, wf, replace(COLORADAR_BOARD, grouping="x"))


def test_two_checks_keep_a_faint_clean_echo_and_drop_noise():
    """An echo about 14 dB over the noise per antenna (25 dB over all 12) fails the limit on the sum Q = 42 dB,
    though its antennas agree; two separate limits keep it, in the right place. On noise alone they give almost
    nothing."""
    wf = cr.waveform()
    r, v, az, el = 6.0, 0.8, 20.0, 15.0
    found = {"sum": 0, "two": 0}
    for seed in range(8):
        raw = rb.simulate_frame(wf, _targets([(r, v, az, el, 14.0)]), rng=np.random.default_rng(seed))
        for name, s in (("sum", ONE_LIMIT), ("two", TWO_CHECKS)):
            c = points_3d(raw, wf, s).cloud
            found[name] += bool(
                np.any(
                    (np.abs(c.range - r) < 0.1) & (np.abs(c.azimuth_deg - az) < 6) & (np.abs(c.elevation_deg - el) < 12)
                )
            )
    assert found["two"] >= 7 > 2 >= found["sum"], found
    noise = sum(
        len(points_3d(rb.simulate_frame(wf, [], rng=np.random.default_rng(k)), wf, TWO_CHECKS).cloud) for k in range(5)
    )
    assert noise <= 2
    # changing another setting keeps the proven limits, and an extra limit on Q is obeyed as well
    assert (Points3DSettings(max_range=8.0).min_snr_db, Points3DSettings(max_range=8.0).min_fit_db) == (18.0, 6.5)
    raw = rb.simulate_frame(wf, _targets([(r, v, az, el, 30.0)]), rng=np.random.default_rng(0))
    assert len(points_3d(raw, wf).cloud) > 0 == len(points_3d(raw, wf, Points3DSettings(min_quality_db=200.0)).cloud)
