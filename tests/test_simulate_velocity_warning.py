"""Tests for the unambiguous-velocity aliasing warning in simulate_frame."""

from __future__ import annotations

import warnings

import radarbench as orad


def _tutorial_1_radar():
    return orad.FMCW(
        fc=77e9,
        bandwidth=1.2e9,
        chirp_duration=40e-6,
        idle_time=10e-6,
        sample_rate=10e6,
        n_samples=256,
        n_chirps=128,
        n_rx=1,
    )


def test_warns_once_above_max_velocity_and_aliases_cleanly():
    radar = _tutorial_1_radar()
    v_max = radar.max_velocity
    v_true = 30.0
    v_wrapped = v_true - 2 * v_max * round(v_true / (2 * v_max))
    tgt = orad.Target(range=20.0, velocity=v_true, snr_db=20.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw = orad.simulate_frame(radar, [tgt], rng=0)

    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user_warnings) == 1
    msg = str(user_warnings[0].message)
    assert f"{v_true:.2f}" in msg
    assert f"{v_max:.2f}" in msg
    assert f"{v_wrapped:.2f}" in msg

    res = orad.RadarPipeline(radar).process(raw)
    assert len(res.detections) == 1
    det = res.detections[0]
    assert abs(det.velocity - v_wrapped) < 0.25 * radar.velocity_resolution
    # FMCW range-Doppler coupling subtracts (aliased) det.velocity * centre_frequency / slope
    # instead of true v_true * centre_frequency / slope (~0.10 m residual), while range itself does not wrap.
    r_mid = tgt.at(radar.dwell_time / 2).range
    r_expected = r_mid + (v_true - v_wrapped) * radar.centre_frequency / radar.slope
    assert abs(det.range - r_expected) < 0.3 * radar.range_resolution
    assert abs(det.range - r_mid) < radar.range_resolution


def test_no_warning_within_max_velocity():
    radar = _tutorial_1_radar()
    tgt = orad.Target(range=20.0, velocity=10.0, snr_db=20.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        orad.simulate_frame(radar, [tgt], rng=0)

    assert [w for w in caught if issubclass(w.category, UserWarning)] == []


def test_skips_warning_when_max_velocity_does_not_apply():
    class NoVelocityLimit:
        measures_range = False
        max_velocity = float("nan")
        n_pulses = 16
        complex_adc = True
        raw_shape = (1, 16, 8)
        positions = __import__("numpy").zeros((1, 2))
        n_rx = 1
        pri = 1e-3

        def fast_time(self):
            return __import__("numpy").arange(8) * 1e-6

        def echo(self, tau, t_fast, pulse_index):
            return __import__("numpy").zeros((16, 8), dtype=complex)

        def receive_mask(self):
            return None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        orad.simulate_frame(NoVelocityLimit(), [orad.Target(range=10.0, velocity=50.0, snr_db=10.0)], rng=0)

    assert [w for w in caught if issubclass(w.category, UserWarning)] == []
