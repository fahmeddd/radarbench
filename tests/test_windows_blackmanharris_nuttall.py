"""Blackman-Harris and Nuttall windows: sidelobes, coherent gain and ENBW vs published values.

Physics: a window w of length N multiplies the samples before the FFT. Its
spectrum's sidelobes set how far a strong echo leaks into bins that are a
few bins away. We zero-pad the FFT so the window's spectrum is sampled finely,
then find the first null beside the main lobe and take the highest peak past it.
"""

import numpy as np

from radarbench.processing import get_window, window_loss


def _highest_sidelobe_db(w: np.ndarray, pad: int = 64) -> float:
    n = len(w)
    spec = np.abs(np.fft.fft(w, n * pad))
    spec = np.concatenate((spec[-(n * pad // 2):], spec[: n * pad // 2]))  # centre DC
    spec_db = 20 * np.log10(spec / spec.max() + 1e-300)
    centre = n * pad // 2
    k = centre
    while k + 1 < len(spec) and spec[k + 1] < spec[k]:  # walk down the main lobe to its first null
        k += 1
    return float(np.max(spec_db[k:]))


def test_sidelobes_match_theory():
    # Published highest sidelobes: Blackman-Harris about -92 dB, Nuttall about -98 dB (within 1 dB).
    # The sidelobe level is reached only for long windows (Nuttall is -94 dB at N=64, -98 at N=256).
    w_bh = get_window("blackmanharris", 256)
    w_nu = get_window("nuttall", 256)
    sl_bh = _highest_sidelobe_db(w_bh)
    sl_nu = _highest_sidelobe_db(w_nu)
    assert abs(sl_bh - (-92.0)) < 1.0, f"blackmanharris sidelobe {sl_bh:.2f} dB, expected -92 dB"
    assert abs(sl_nu - (-98.0)) < 1.0, f"nuttall sidelobe {sl_nu:.2f} dB, expected -98 dB"


def test_gain_and_enbw_match_published_values():
    # Coherent gain = sum(w)/N; ENBW in bins = N sum(w^2) / (sum w)^2.
    n = 4096
    for name, gain_ref, enbw_ref in (("blackmanharris", 0.359, 2.00), ("nuttall", 0.364, 1.98)):
        w = get_window(name, n)
        gain = float(np.sum(w) / n)
        enbw = window_loss(w)
        assert abs(gain - gain_ref) / gain_ref < 0.01, f"{name} coherent gain {gain:.4f}, expected {gain_ref}"
        assert abs(enbw - enbw_ref) / enbw_ref < 0.01, f"{name} ENBW {enbw:.4f} bins, expected {enbw_ref}"


def _doppler_detect(name: str, seed: int = 1) -> tuple[bool, float]:
    """Weak target 6.3 Doppler bins from a strong one, 60 dB down; returns (detected, velocity bin).

    Physics of the leakage at the weak bin (M = 64 pulses, strong tone off-grid at bin 20.3):
    a Hann window's sidelobes start at -31.5 dB, 2.5 bins out, and fall about 18 dB per
    octave of distance, so at 6.3 bins they sit near -31.5 - 18*log2(6.3/2.5) = -55 dB.
    That is above the -60 dB weak target, so the weak peak is lost in the leakage. The
    4-term Blackman-Harris sidelobes are below -90 dB at this distance, so the weak target
    stands clear of its floor. Detection is a cell-averaging test: the weak bin's power must
    be 10 dB above the median of 16 training bins (guard bins excluded), and the velocity is
    the peak of an 8x zero-padded spectrum, which resolves 1/8 bin.
    """
    m_pulses = 64
    n = np.arange(m_pulses)
    w = get_window(name, m_pulses)
    rng = np.random.default_rng(seed)
    noise = 1e-4 * (rng.standard_normal(m_pulses) + 1j * rng.standard_normal(m_pulses)) / np.sqrt(2)
    strong = np.exp(2j * np.pi * 20.3 * n / m_pulses)
    weak = 1e-3 * np.exp(2j * np.pi * 26.3 * n / m_pulses)  # -60 dB relative to the strong tone
    x = (strong + weak + noise) * w
    power = np.abs(np.fft.fft(x, m_pulses)) ** 2
    cut = 26
    train = [power[(cut + s) % m_pulses] for g in range(4, 12) for s in (-g, g)]  # 16 training bins
    detected = bool(power[cut] > 10.0 * np.median(train))
    fine = np.abs(np.fft.fft(x, 8 * m_pulses)) ** 2
    lo, hi = (cut - 2) * 8, (cut + 3) * 8
    velocity_bin = (np.argmax(fine[lo:hi]) + lo) / 8.0
    return detected, float(velocity_bin)


def test_weak_target_next_to_strong_detected_with_blackmanharris_not_hann():
    detected_bh, v_bh = _doppler_detect("blackmanharris")
    detected_hann, _ = _doppler_detect("hann")
    assert detected_bh, "weak target not detected with blackmanharris"
    assert not detected_hann, "weak target detected with hann; the leakage was expected to bury it"
    assert abs(v_bh - 26.3) < 0.25, f"blackmanharris weak-target velocity bin {v_bh:.3f}, expected 26.3"
