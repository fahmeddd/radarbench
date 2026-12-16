"""Tests for unfold_velocity: undoing velocity aliasing with a speed hint.

The simulated targets are checked against their true velocity, not just
against the unfolding formula, per CONTRIBUTING section 3.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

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


def _measured_velocity(radar, v_true):
    """Simulate one target and return the (aliased) velocity the pipeline reports."""
    tgt = orad.Target(range=20.0, velocity=v_true, snr_db=20.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the aliasing warning itself is tested elsewhere
        raw = orad.simulate_frame(radar, [tgt], rng=0)
    res = orad.RadarPipeline(radar).process(raw)
    assert len(res.detections) == 1
    return res.detections[0].velocity


def test_unfolds_fast_target_toward_hint():
    radar = _tutorial_1_radar()
    assert radar.max_velocity == pytest.approx(19.37, abs=0.01)
    v_measured = _measured_velocity(radar, 30.0)
    assert v_measured == pytest.approx(-8.74, abs=0.25 * radar.velocity_resolution)

    v_unfolded, k = orad.unfold_velocity(v_measured, radar.max_velocity, v_hint=25.0)
    assert k == 1
    assert v_unfolded == pytest.approx(30.0, abs=0.25 * radar.velocity_resolution)


def test_unfolds_fast_approaching_target():
    radar = _tutorial_1_radar()
    v_measured = _measured_velocity(radar, -45.0)

    v_unfolded, k = orad.unfold_velocity(v_measured, radar.max_velocity, v_hint=-40.0)
    assert k == -1
    assert v_unfolded == pytest.approx(-45.0, abs=0.25 * radar.velocity_resolution)


def test_hint_farther_than_v_max_picks_wrong_k():
    # Documents the limit: with no hint near the truth, the nearest candidate
    # is a different alias, wrong by a whole 2 * v_max.
    radar = _tutorial_1_radar()
    v_measured = _measured_velocity(radar, 30.0)

    v_unfolded, k = orad.unfold_velocity(v_measured, radar.max_velocity, v_hint=0.0)
    assert k == 0
    assert abs(v_unfolded - 30.0) > radar.max_velocity


def test_array_input_matches_element_by_element():
    v_max = 19.37
    measured = np.array([-8.74, -6.26, 3.0, 18.0])
    hints = np.array([25.0, -40.0, 5.0, -60.0])

    unfolded, k = orad.unfold_velocity(measured, v_max, hints)
    expected = [orad.unfold_velocity(float(m), v_max, float(h)) for m, h in zip(measured, hints)]
    assert unfolded == pytest.approx([v for v, _ in expected])
    assert k.tolist() == [kk for _, kk in expected]

    # A scalar hint broadcasts over an array of measurements.
    unfolded_b, k_b = orad.unfold_velocity(measured, v_max, 25.0)
    assert unfolded_b.shape == measured.shape and k_b.shape == measured.shape


def test_rejects_non_positive_v_max():
    with pytest.raises(ValueError, match="v_max"):
        orad.unfold_velocity(1.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="v_max"):
        orad.unfold_velocity(1.0, float("nan"), 1.0)
