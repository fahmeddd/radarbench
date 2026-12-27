"""Radar equation, noise and detection-probability calculators.

First principles
----------------
1. **How much power comes back?** The transmitter radiates ``Pt`` watts. An
   antenna with gain ``Gt`` concentrates it toward the target, where the power
   density is ``Pt Gt / (4 pi R^2)`` W/m^2 (power spread over a sphere). The
   target intercepts and re-radiates as if it had an area ``sigma`` (its radar
   cross section, RCS). That re-radiated power spreads over another sphere on
   the way back, and the receive antenna collects it with an effective area
   ``Gr lambda^2 / (4 pi)``. Multiplying the pieces gives the radar equation:

       Pr = Pt Gt Gr lambda^2 sigma / ((4 pi)^3 R^4 L)

   The ``R^4`` is why radar range is hard: doubling range costs 12 dB.

2. **How much noise is there?** Any resistor at temperature T produces noise
   power ``k T B`` in bandwidth B (k = Boltzmann's constant). A real receiver
   adds more, described by its noise figure F: ``Pn = k T0 F B``.

3. **What does processing buy you?** Each FFT adds signal samples *coherently*
   (amplitudes add, power grows as N^2) while noise adds *incoherently* (power
   grows as N). So an N-point FFT raises SNR by N. Range FFT x Doppler FFT x
   beamforming gives ``n_samples * n_chirps * n_rx`` of gain, minus a small
   loss for each tapering window.

4. **Is that SNR enough?** Detection is a threshold test on noisy data, so it is
   probabilistic. Albersheim's equation is a good closed-form estimate of the
   SNR needed for a probability of detection Pd at a false-alarm probability
   Pfa (non-fluctuating target).

5. **Real targets fluctuate.** A drone, ship or aircraft is many scatterers
   whose echoes add with view-dependent phases, so its echo power fades and
   flares from look to look. Seeing it reliably needs more *average* SNR than
   a steady sphere would. The exact required SNR for each Swerling case (the
   *detectability factor*) comes from :mod:`radarbench.detection_theory`;
   :func:`max_detection_range_target` uses it instead of a single SNR.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import detection_theory as _dt

K_BOLTZMANN = 1.380649e-23  # J/K
T0 = 290.0  # standard reference temperature, K


def db(x):
    """Power ratio to decibels."""
    return 10.0 * np.log10(x)


def from_db(x_db):
    """Decibels to power ratio."""
    return 10.0 ** (np.asarray(x_db) / 10.0)


@dataclass
class RadarHardware:
    """RF front-end numbers needed by the radar equation.

    Gains are peak (boresight) gains; the library treats the pattern as flat
    across the field of view unless you account for it yourself.
    """

    tx_power_w: float
    tx_gain_db: float
    rx_gain_db: float
    noise_figure_db: float
    system_loss_db: float = 0.0
    temperature_k: float = T0


def received_power(
    tx_power_w: float,
    tx_gain_db: float,
    rx_gain_db: float,
    wavelength: float,
    rcs: float,
    range_m,
    loss_db: float = 0.0,
):
    """Radar equation: echo power at the receiver input, W."""
    gt, gr, loss = from_db(tx_gain_db), from_db(rx_gain_db), from_db(loss_db)
    r = np.asarray(range_m, dtype=float)
    return tx_power_w * gt * gr * wavelength**2 * rcs / ((4 * np.pi) ** 3 * r**4 * loss)


def noise_power(bandwidth_hz: float, noise_figure_db: float, temperature_k: float = T0) -> float:
    """Receiver noise power ``k T0 F B``, W.

    ``temperature_k`` is the reference temperature used with the noise figure
    (the standard is 290 K).
    """
    return K_BOLTZMANN * temperature_k * float(from_db(noise_figure_db)) * bandwidth_hz


def per_sample_snr(wf, hw: RadarHardware, rcs: float, range_m):
    """SNR of a single recorded sample (linear) before any processing.

    ``hw.tx_power_w`` is the *peak* transmit power (for a pulsed radar, the
    power while the pulse is on; average power = peak x duty cycle).
    """
    pr = received_power(hw.tx_power_w, hw.tx_gain_db, hw.rx_gain_db, wf.wavelength, rcs, range_m, hw.system_loss_db)
    pn = noise_power(wf.noise_bandwidth, hw.noise_figure_db, hw.temperature_k)
    return pr / pn


def window_loss_db(window: np.ndarray) -> float:
    """SNR loss of a tapering window relative to no window, dB (Hann ~ 1.76 dB)."""
    from .processing import window_loss

    return float(db(window_loss(window)))


def processing_gain_db(wf, range_window="default", doppler_window="hann", coherent_rx: bool = True) -> float:
    """Total SNR gain of range compression x Doppler FFT x (coherent) beamforming, dB.

    Range compression gain depends on the waveform: FFT length for FMCW, pulse
    samples (time-bandwidth) for pulsed, none for CW. ``range_window='default'``
    uses the waveform's default taper.
    """
    from .processing import get_window, window_loss

    rw = wf.default_range_window if range_window == "default" else range_window
    g = wf.compression_gain(rw)
    g *= wf.n_pulses / window_loss(get_window(doppler_window, wf.n_pulses))
    if coherent_rx:
        g *= wf.n_rx
    return float(db(g))


def integrated_snr_db(wf, hw: RadarHardware, rcs: float, range_m, **gain_kwargs):
    """SNR after range compression, Doppler FFT and beamforming, dB."""
    return db(per_sample_snr(wf, hw, rcs, range_m)) + processing_gain_db(wf, **gain_kwargs)


def max_detection_range(wf, hw: RadarHardware, rcs: float, required_snr_db: float, **gain_kwargs) -> float:
    """Range at which the integrated SNR falls to ``required_snr_db``, m.

    Uses SNR proportional to R^-4. Ignores ambiguity and blind range; compare
    with ``wf.max_range`` and ``wf.min_range`` yourself.
    """
    snr_1m = from_db(integrated_snr_db(wf, hw, rcs, 1.0, **gain_kwargs))
    return float((snr_1m / from_db(required_snr_db)) ** 0.25)


def albersheim_snr_db(pd: float, pfa: float, n_pulses: int = 1) -> float:
    """Required single-pulse SNR (dB) for Pd at Pfa, non-fluctuating target.

    Albersheim's empirical equation (fitted to Robertson's curves for an envelope
    detector), stated range 1e-7 <= Pfa <= 1e-3, 0.1 <= Pd <= 0.9,
    1 <= n_pulses <= 8096 (non-coherent). ``n_pulses`` > 1: the SNR is per pulse.
    For coherent integration, use n_pulses=1 and compare to the *integrated* SNR.

    Measured error against the exact square-law result
    (:func:`radarbench.detection_theory.required_snr_db`, swerling=0) over that
    whole Pfa and N range: within +/-0.35 dB for 0.3 <= Pd <= 0.9; it becomes
    optimistic at low Pd (-0.9 dB at Pd = 0.2; -0.4 to -4.1 dB at Pd = 0.1, worst
    at Pfa = 1e-3). Use the exact function when it matters, and for fluctuating
    targets, which Albersheim does not cover.
    """
    if not (0 < pd < 1 and 0 < pfa < 1):
        raise ValueError("pd and pfa must be in (0, 1)")
    a = math.log(0.62 / pfa)
    b = math.log(pd / (1 - pd))
    n = n_pulses
    arg = a + 0.12 * a * b + 1.7 * b
    if arg <= 0:  # outside the formula's domain (very low Pd): no SNR requirement
        return float("-inf")
    return -5 * math.log10(n) + (6.2 + 4.54 / math.sqrt(n + 0.44)) * math.log10(arg)


def pd_from_snr(snr_db: float, pfa: float, n_pulses: int = 1) -> float:
    """Invert Albersheim's equation: probability of detection for an SNR."""
    lo, hi = 1e-6, 1 - 1e-6
    if snr_db <= albersheim_snr_db(lo, pfa, n_pulses):
        return 0.0
    if snr_db >= albersheim_snr_db(hi, pfa, n_pulses):
        return 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if albersheim_snr_db(mid, pfa, n_pulses) < snr_db:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def detectability_factor_db(pd: float, pfa: float, n_looks: int = 1, swerling: int = 0) -> float:
    """SNR (dB) each look must have for ``pd`` at ``pfa`` with ``n_looks`` summed non-coherently.

    A "look" is one sample reaching the final threshold *after* coherent
    processing (one range-Doppler cell of one dwell, or one receive channel when
    channels are added in power). ``swerling`` describes how the target's echo
    changes between those looks. Exact; see
    :func:`radarbench.detection_theory.required_snr_db`.
    """
    return _dt.required_snr_db(pd, pfa, n_looks, swerling)


def max_detection_range_target(
    wf,
    hw: RadarHardware,
    rcs: float,
    pd: float = 0.9,
    pfa: float = 1e-6,
    swerling: int = 0,
    n_looks: int | None = None,
    coherent_rx: bool = False,
    **gain_kwargs,
) -> float:
    """Range (m) at which a target of average RCS ``rcs`` is detected with probability ``pd``.

    Steps: (1) integrated SNR at 1 m from the radar equation plus processing gain
    (range FFT x Doppler FFT, and a beam if ``coherent_rx``), (2) the detectability factor
    for this Pd, Pfa, number of non-coherent looks and Swerling case, (3) solve
    ``SNR(R) = SNR(1 m) / R^4`` for R.

    ``coherent_rx`` says how the receivers are combined before detection. ``False`` (default): their powers are added,
    as :class:`~radarbench.RadarPipeline` does unless told otherwise, so ``n_looks`` is ``wf.n_rx``. ``True``: one beam
    points at the target and adds their amplitudes (``n_looks`` = 1), which reaches further but only in that direction.

    A Swerling 1 target needs ~8 dB more SNR than a steady one at Pd = 0.9, so its
    range is 10^(-8/40) ~ 0.63 times shorter: fluctuation matters.
    """
    if n_looks is None:
        n_looks = 1 if coherent_rx else int(wf.n_rx)
    d = detectability_factor_db(pd, pfa, n_looks, swerling)
    return max_detection_range(wf, hw, rcs, d, coherent_rx=coherent_rx, **gain_kwargs)


def link_budget(
    wf,
    hw: RadarHardware,
    rcs: float,
    range_m: float,
    pfa: float = 1e-6,
    swerling: int = 0,
    coherent_rx: bool = False,
    **gain_kwargs,
) -> dict:
    """Step-by-step budget for one target, every entry in plain units.

    ``required_snr_db_pd90`` / ``pd_estimate`` use Albersheim (steady target);
    ``detectability_factor_db_pd90`` / ``pd_exact`` are exact and include the
    ``swerling`` fluctuation case.

    By default the receivers' powers are added, as :class:`~radarbench.RadarPipeline` does unless told otherwise:
    ``integrated_snr_db`` and the required SNRs are then per receiver, with ``n_looks = wf.n_rx`` receivers summed.
    With ``coherent_rx=True`` one beam points at the target: a single look with the whole array's gain. The CFAR's own
    loss (about 1 dB, from estimating the noise) is not included.
    """
    pr = float(
        received_power(hw.tx_power_w, hw.tx_gain_db, hw.rx_gain_db, wf.wavelength, rcs, range_m, hw.system_loss_db)
    )
    pn = noise_power(wf.noise_bandwidth, hw.noise_figure_db, hw.temperature_k)
    n_looks = 1 if coherent_rx else int(wf.n_rx)
    gain = processing_gain_db(wf, coherent_rx=coherent_rx, **gain_kwargs)
    snr_int = float(db(pr / pn)) + gain
    return {
        "range_m": range_m,
        "rcs_m2": rcs,
        "tx_power_dbm": float(db(hw.tx_power_w * 1e3)),
        "received_power_dbm": float(db(pr * 1e3)),
        "noise_power_dbm": float(db(pn * 1e3)),
        "per_sample_snr_db": float(db(pr / pn)),
        "processing_gain_db": gain,
        "integrated_snr_db": snr_int,
        "n_looks": n_looks,
        "required_snr_db_pd90": albersheim_snr_db(0.9, pfa, n_looks),
        "pd_estimate": pd_from_snr(snr_int, pfa, n_looks),
        "swerling": int(swerling),
        "detectability_factor_db_pd90": detectability_factor_db(0.9, pfa, n_looks, swerling),
        "pd_exact": float(_dt.probability_of_detection(snr_int, pfa, n_looks, swerling)),
    }
