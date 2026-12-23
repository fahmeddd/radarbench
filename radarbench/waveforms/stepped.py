"""Stepped-frequency pulse train: a wide bandwidth built from narrowband pulses.

First principles
----------------
Range resolution needs bandwidth (``c / 2B``), but a wideband receiver and ADC
are expensive. A stepped-frequency radar gets the bandwidth *over time*
instead: it sends N narrowband pulses, each on a carrier ``df`` higher than the
last, and records one complex sample per pulse at a fixed delay after
transmission (the *range gate*). For a target at delay tau, the sample of step k
has phase

    phi_k = -2 pi f_k tau,     f_k = fc + (k - (N-1)/2) df.

Across the steps that phase is a straight line whose slope is proportional to
tau -- a *frequency* in the step index. So an inverse DFT across the N steps
turns the N samples into a **synthetic range profile**, exactly like an FMCW
range FFT turns a beat tone into range (frequency-domain sampling of the
target's response). The result:

* range resolution ``c / (2 N df)`` -- set by the total span ``N df``, not by
  the bandwidth of any single pulse;
* the profile is periodic: delays that differ by ``1/df`` give the same phase
  ramp (mod 2 pi), so the profile repeats every ``R_u = c / (2 df)``. That is
  the **range ambiguity** of the synthetic profile.

Grating lobes. Each narrowband pulse has width ``tau_p``; the gate sample sees
any target whose echo overlaps the gate, i.e. within ``+/- c tau_p / 2`` of the
gate range (amplitude falling linearly to zero: the output of a filter matched
to a rectangular pulse is a triangle). If that window is wider than ``R_u``,
targets outside the unambiguous window are still received and fold into it as
false copies ("grating lobes" of the composite range response). The trade:

* ``tau_p <= 1 / (2 df)``: the triangle's half-width is at most ``R_u / 2``, so
  nothing outside the window is received -- but the window edges get zero weight;
* ``tau_p = 1 / df`` (the default): window edges are received at half amplitude
  (-6 dB), and a target outside the window, a distance ``x`` from the gate
  (``R_u/2 < x < R_u``), folds in at amplitude ``1 - x / R_u``;
* ``tau_p > 1 / df``: more energy per pulse and a flatter window, but more and
  stronger folded copies.

Range-Doppler coupling. A target moving at v changes its delay *during* the
burst of N steps, adding a phase ramp across the steps that the inverse DFT
cannot tell from extra range: range reads too far by ``v fc / S`` with the
equivalent sweep slope ``S = df / T_step`` -- the same coupling as an FMCW
chirp. :attr:`SteppedFrequency.slope` exposes S, so :class:`RadarPipeline`
removes it using the measured Doppler (as it does for FMCW).

Doppler. One burst (all N steps) is one repetition: ``pri = N * T_step``, and an
FFT across bursts gives velocity, ``v_max = lambda / (4 N T_step)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..processing import get_window, window_loss
from .base import C, Waveform, _check_positive


@dataclass(frozen=True)
class SteppedFrequency(Waveform):
    """Stepped-frequency pulse train (one gated sample per pulse, IDFT across steps).

    Parameters
    ----------
    fc : centre of the stepped band, Hz (velocity and angle use this frequency)
    n_steps : frequencies per burst, N
    freq_step : step df, Hz. Synthetic bandwidth ``N df``; unambiguous window ``c / (2 df)``
    step_interval : time between pulses, T_step (s)
    n_bursts : bursts per coherent dwell (Doppler FFT length)
    gate_range : range of the gate sample = centre of the profile window, m
        (default: half the unambiguous window, so the profile covers 0 ... c / (2 df))
    pulse_width : narrowband pulse length, s (default ``1 / freq_step``)
    n_rx, rx_spacing, rx_positions : receive array (as for other waveforms)
    """

    fc: float
    n_steps: int
    freq_step: float
    step_interval: float
    n_bursts: int
    gate_range: float | None = None
    pulse_width: float | None = None
    n_rx: int = 1
    rx_spacing: float | None = None
    rx_positions: tuple | None = None
    family = "Stepped frequency"
    default_range_window = "hann"

    def __post_init__(self):
        _check_positive(self, "fc", "n_steps", "freq_step", "step_interval", "n_bursts", "n_rx")
        if self.gate_delay + self.tau_p >= self.step_interval:
            raise ValueError("the gate (plus one pulse) must fit before the next pulse is sent")

    # ---- derived parameters ---------------------------------------------------
    @property
    def tau_p(self) -> float:
        return self.pulse_width if self.pulse_width is not None else 1.0 / self.freq_step

    @property
    def unambiguous_window(self) -> float:
        """Length of the synthetic range profile before it repeats, ``c / (2 df)``, m."""
        return C / (2 * self.freq_step)

    @property
    def gate(self) -> float:
        return self.gate_range if self.gate_range is not None else self.unambiguous_window / 2

    @property
    def gate_delay(self) -> float:
        return 2 * self.gate / C

    @property
    def window_start(self) -> float:
        """Range of the first profile bin, m."""
        return self.gate - self.unambiguous_window / 2

    @property
    def synthetic_bandwidth(self) -> float:
        return self.n_steps * self.freq_step

    @property
    def step_frequencies(self) -> np.ndarray:
        return self.fc + (np.arange(self.n_steps) - (self.n_steps - 1) / 2) * self.freq_step

    @property
    def slope(self) -> float:
        """Equivalent sweep slope df / T_step (Hz/s), for range-Doppler coupling correction."""
        return self.freq_step / self.step_interval

    @property
    def centre_frequency(self) -> float:
        return self.fc

    @property
    def n_pulses(self) -> int:
        return self.n_bursts

    @property
    def pri(self) -> float:
        return self.n_steps * self.step_interval

    # ---- signal model -------------------------------------------------------------
    def fast_time(self) -> np.ndarray:
        """Gate sample instants within one burst: ``k T_step + gate_delay``."""
        return np.arange(self.n_steps) * self.step_interval + self.gate_delay

    def echo(self, tau, t_fast, pulse_index):
        """Gate samples for delays ``tau`` (n_bursts, n_steps).

        Amplitude: the matched-filter output of a rectangular pulse, a triangle
        ``max(0, 1 - |tau - gate_delay| / tau_p)``. Phase: ``exp(-j 2 pi f_k tau)``
        on step k's own carrier. Echoes from earlier pulses (delay > T_step) are not
        modelled; keep targets inside the gate's reach.
        """
        a = np.clip(1.0 - np.abs(tau - self.gate_delay) / self.tau_p, 0.0, None)
        return a * np.exp(-2j * np.pi * self.step_frequencies[None, :] * tau)

    def range_compress(self, raw, window="hann", n_fft=None):
        """Inverse DFT across the steps -> synthetic range profile (canonical phase).

        Steps: taper across the steps (``window``, lowers range sidelobes), shift
        so bin 0 is the window start, inverse DFT (as a sum, not a mean), and
        remove the bin-dependent phase left by the centred frequency indexing, so a
        target's peak carries exactly ``exp(-j 2 pi fc tau)``.
        """
        n = self.n_steps
        n_fft = int(n_fft or n)
        kc = np.arange(n) - (n - 1) / 2
        w = get_window(window, n)
        tau_lo = 2 * self.window_start / C
        x = np.asarray(raw) * (w * np.exp(2j * np.pi * kc * self.freq_step * tau_lo))
        y = np.fft.ifft(x, n_fft, axis=-1) * n_fft
        m = np.arange(n_fft)
        return y * np.exp(-2j * np.pi * (n - 1) / 2 * m / n_fft)

    def range_axis(self, n_fft=None):
        n_fft = int(n_fft or self.n_steps)
        return self.window_start + np.arange(n_fft) * self.unambiguous_window / n_fft

    # ---- performance ------------------------------------------------------------------
    @property
    def range_resolution(self) -> float:
        return C / (2 * self.synthetic_bandwidth)

    @property
    def max_range(self) -> float:
        """Far edge of the unambiguous profile window, m."""
        return self.window_start + self.unambiguous_window

    @property
    def min_range(self) -> float:
        return max(0.0, self.window_start)

    @property
    def noise_bandwidth(self) -> float:
        return 1.0 / self.tau_p  # receiver matched to one narrowband pulse

    def compression_gain(self, window="hann") -> float:
        """Coherent sum of N step samples: ``N / window_loss``."""
        return self.n_steps / window_loss(get_window(window, self.n_steps))

    def gate_weight(self, r) -> np.ndarray:
        """Amplitude weight of a target at range r (the triangle of the gate sample)."""
        return np.clip(1.0 - np.abs(2 * np.asarray(r, float) / C - self.gate_delay) / self.tau_p, 0.0, None)

    def _summary_rows(self):
        return [
            ("Steps x step", f"{self.n_steps} x {self.freq_step / 1e6:.3f} MHz"),
            ("Synthetic bandwidth", f"{self.synthetic_bandwidth / 1e6:.1f} MHz"),
            ("Profile window", f"{self.window_start:.1f} ... {self.max_range:.1f} m"),
            ("Pulse width", f"{self.tau_p * 1e6:.3f} us"),
            ("Burst time", f"{self.pri * 1e6:.1f} us"),
        ]
