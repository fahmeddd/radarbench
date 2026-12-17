"""Blind (Toeplitz) channel calibration, Paulraj & Kailath 1985: simulation checks."""
import numpy as np

from radarbench import calibration as C
from radarbench.angle import steering_vector


def _ramp_free_phase_deg(z):
    ph = np.unwrap(np.angle(z))
    i = np.arange(len(ph))
    return np.degrees(ph - np.polyval(np.polyfit(i, ph, 1), i))


def _scene(err, n=8, n_src=40, T=2000, seed=0):
    rng = np.random.default_rng(seed)
    th = rng.uniform(-60, 60, n_src)
    A = steering_vector(th, n, 0.5, 1.0)
    S = (rng.standard_normal((T, n_src)) + 1j * rng.standard_normal((T, n_src))) * rng.uniform(1, 10, n_src)
    X = (S @ A + (rng.standard_normal((T, n)) + 1j * rng.standard_normal((T, n))) / np.sqrt(2)) * err
    return X.T @ X.conj() / T


def test_recovers_gain_and_phase_up_to_a_ramp():
    err = C.channel_errors(8, 20.0, 1.0, rng=1)  # 20 deg phase, 1 dB gain errors
    c = C.estimate_calibration_toeplitz(_scene(err))
    res = c * err
    assert np.max(np.abs(_ramp_free_phase_deg(res))) < 3.0  # was up to ~20 deg
    assert np.max(np.abs(_ramp_free_phase_deg(err))) > 10.0
    g = np.abs(res) / np.abs(res[0])
    assert np.max(np.abs(g - 1)) < 0.05


def test_a_pure_phase_ramp_is_left_alone():
    """A straight phase ramp only steers every source; the Toeplitz structure cannot see it, and the
    estimate leaves pointing untouched."""
    ramp = np.exp(1j * np.radians(7.0) * np.arange(8))
    c = C.estimate_calibration_toeplitz(_scene(ramp), amplitude=False)
    assert np.max(np.abs(np.degrees(np.angle(c)))) < 5.0  # finite-data floor: a few degrees


def test_ideal_array_needs_no_correction():
    c = C.estimate_calibration_toeplitz(_scene(np.ones(8)))
    assert np.max(np.abs(np.degrees(np.angle(c)))) < 5.0 and np.max(np.abs(np.abs(c) - 1)) < 0.05
