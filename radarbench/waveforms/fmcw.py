"""FMCW (frequency-modulated continuous-wave) radar.

First principles
----------------
The radar transmits a chirp whose frequency rises linearly at slope
``S = bandwidth / chirp_duration``. An echo delayed by ``tau = 2R/c`` lags the
transmitted chirp by ``S * tau`` in frequency, so mixing the two (hardware
"dechirp") leaves a *beat tone*

    f_beat = 2 S R / c        ->        R = f_beat c / (2 S)

and an FFT of one chirp's samples is the range profile. The mixer output is
``Tx * conj(Rx)``, whose phase is

    2 pi (fc tau + S tau t - S tau^2 / 2)

``range_compress`` takes the FFT and conjugates it, which brings the data to the
library's canonical phase ``exp(-j 2 pi fc tau)`` without moving any range bin.

* Range resolution ``c / (2 B_sampled)`` — only the bandwidth swept while the
  ADC samples counts.
* Max range: the beat frequency must stay below ``fs`` (I/Q) or ``fs/2`` (real).
* No blind range: transmit and receive run simultaneously (Tx-to-Rx leakage
  appears as a strong very-close return instead).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..processing import get_window, window_loss
from .base import C, Waveform, _check_positive


@dataclass(frozen=True)
class FMCW(Waveform):
    """FMCW radar with a uniform linear receive array.

    Parameters
    ----------
    fc : chirp start frequency, Hz
    bandwidth : swept bandwidth, Hz
    chirp_duration : ramp duration, s
    sample_rate : ADC rate, samples/s
    n_samples : samples per chirp
    n_chirps : chirps per frame
    idle_time : gap between ramps, s
    n_rx : receive channels
    rx_spacing : element spacing, m (default: half the wavelength at the centre of the
        sampled sweep; pass the real board's spacing to override, or use rx_positions)
    complex_adc : True for I/Q sampling, False for a real ADC
    chirps_reversed : True when the raw rows (chirps) are stored in the *reverse* of the
        order they were recorded in. You normally never set it yourself: a reader sets
        it when its ``doppler_sign=-1`` reverses the rows to negate every velocity (for
        hardware whose chirp-to-chirp phase turns the "wrong" way, e.g. a down-chirp
        read through a conjugating mixer). A file that genuinely stores its chirps
        backwards is *not* a case for this flag: flip the rows back
        (``raw[:, ::-1]``) or use the reader's ``doppler_sign=-1``; that undoes both
        the velocity sign and the coupling at once, whereas this flag alone would fix
        the range and still report -v.

        Why it matters (first principles): the echo phase is 2 pi f tau(t). Its
        change from chirp to chirp gives the velocity, and its change *within* a
        chirp adds the Doppler shift f_D to the beat tone, so the range FFT reads
        the target too far by f_D c / (2 S) (range-Doppler coupling). Both effects
        come from the same phase, so in the *recorded* order they always agree,
        on any hardware whose ranges come out right. Reversing the rows negates
        the chirp-to-chirp step (velocity -> -v) but leaves every chirp's beat
        tone alone. The pipeline therefore removes the coupling using the
        velocity in recorded order (minus the measured one when this flag is
        set); without it, reversing would move the range by 2 v f_c / S.
        :func:`radarbench.simulate_frame` honours the flag by simulating a normal
        recording and storing its chirps backwards, i.e. what a reader with
        ``doppler_sign=-1`` hands over for a normal radar: the pipeline then reports
        the true range and velocity **-v** (the sign the flip asks for).
    """

    fc: float
    bandwidth: float
    chirp_duration: float
    sample_rate: float
    n_samples: int
    n_chirps: int
    idle_time: float = 0.0
    n_rx: int = 1
    rx_spacing: float | None = None
    rx_positions: tuple | None = None
    complex_adc: bool = True
    chirps_reversed: bool = False
    default_range_window = "hann"
    family = "FMCW"

    def __post_init__(self) -> None:
        _check_positive(self, "fc", "bandwidth", "chirp_duration", "sample_rate", "n_samples", "n_chirps", "n_rx")
        if self.idle_time < 0:
            raise ValueError("idle_time must be >= 0")
        if self.n_samples / self.sample_rate > self.chirp_duration * (1 + 1e-9):
            raise ValueError("n_samples / sample_rate is longer than the chirp")

    # ---- repetition --------------------------------------------------------
    @property
    def n_pulses(self) -> int:
        return self.n_chirps

    @property
    def pri(self) -> float:
        return self.chirp_duration + self.idle_time

    @property
    def slope(self) -> float:
        return self.bandwidth / self.chirp_duration

    @property
    def sampled_bandwidth(self) -> float:
        return self.slope * self.n_samples / self.sample_rate

    @property
    def centre_frequency(self) -> float:
        """Frequency at the middle of the sampled sweep, Hz.

        First principles: from one chirp to the next, a target's echo phase
        changes by 2*pi*f*(delay change) at *every* frequency f in the sweep.
        The range FFT averages over the samples, so the peak's phase follows
        the average frequency, i.e. the centre of the sampled sweep, not the
        start. Using fc instead makes velocities read fast by (fc + B/2)/fc:
        about 3 % for a 4 GHz sweep at 60 GHz.
        """
        return self.fc + 0.5 * self.sampled_bandwidth

    @property
    def wavelength(self) -> float:
        """Wavelength at the centre of the sampled sweep (used for velocity and angle)."""
        return C / self.centre_frequency

    # ---- signal model -------------------------------------------------------
    def fast_time(self) -> np.ndarray:
        return np.arange(self.n_samples) / self.sample_rate

    def echo(self, tau, t_fast, pulse_index):
        s = self.slope
        return np.exp(2j * np.pi * (self.fc * tau + s * tau * t_fast[None, :] - 0.5 * s * tau**2))

    def range_compress(self, raw, window="hann", n_fft=None):
        if isinstance(window, str) and window == "default":
            window = self.default_range_window
        n = raw.shape[-1]
        n_fft = int(n_fft or n)
        spec = np.fft.fft(raw * get_window(window, n), n=n_fft, axis=-1)
        if not self.complex_adc:
            spec = spec[..., : n_fft // 2]
        return np.conj(spec)

    def range_axis(self, n_fft=None):
        n = int(n_fft or self.n_samples)
        f = np.arange(n) * self.sample_rate / n
        if not self.complex_adc:
            f = f[: n // 2]
        return f * C / (2 * self.slope)

    # ---- performance --------------------------------------------------------
    @property
    def range_resolution(self) -> float:
        return C / (2 * self.sampled_bandwidth)

    @property
    def max_range(self) -> float:
        f_max = self.sample_rate if self.complex_adc else self.sample_rate / 2
        return f_max * C / (2 * self.slope)

    @property
    def noise_bandwidth(self) -> float:
        return self.sample_rate if self.complex_adc else self.sample_rate / 2

    def compression_gain(self, window="hann") -> float:
        if isinstance(window, str) and window == "default":
            window = self.default_range_window
        return self.n_samples / window_loss(get_window(window, self.n_samples))

    def _summary_rows(self):
        return [
            ("Chirp slope", f"{self.slope / 1e12:.3f} MHz/us"),
            ("Sampled bandwidth", f"{self.sampled_bandwidth / 1e6:.1f} MHz"),
        ]
