"""The common interface every radar waveform implements.

First principles: why one interface fits pulsed, FMCW and CW radar
-----------------------------------------------------------------
Every coherent radar does the same three things:

1. **Transmit** a known signal, over and over, every *repetition interval*
   (``pri``): a pulse every PRI, a chirp every chirp period, or — for CW — just a
   continuous tone, which we treat as "repeating" every ADC sample.
2. **Compress in range.** Within one repetition, turn the received signal into
   a *range profile* (energy vs. distance). How depends on the waveform:

   ===============  ==========================================================
   Waveform         Range compression
   ===============  ==========================================================
   Pulsed           matched filter: correlate with a copy of the pulse
   FMCW             dechirp in hardware, then FFT the beat tone
   CW Doppler       none — an unmodulated tone carries no range information
   ===============  ==========================================================

3. **Compare repetitions.** A moving target's echo phase steps by
   ``4 pi v T / lambda`` from one repetition to the next. An FFT across
   repetitions gives velocity, and the phase across antennas gives angle.

Steps 3 onward are *identical* for every waveform. So each waveform class only
has to answer two questions — "what does an echo with delay tau look like?"
(``echo``) and "how do I turn raw samples into range bins?" (``range_compress``)
— and everything downstream (Doppler, CFAR, beamforming, tracking) is shared.

Canonical phase convention
--------------------------
Different receivers produce opposite phase signs (an FMCW mixer outputs
``Tx * conj(Rx)``; a pulsed receiver outputs the echo itself). ``range_compress``
always returns data in one canonical form, where an echo with delay ``tau``
carries phase ``exp(-j 2 pi fc tau)``. As a result, for every waveform:

* steering vectors are ``exp(+j 2 pi n d sin(theta) / lambda)``;
* positive radial velocity means the target moves **away**;
* :func:`radarbench.processing.doppler_process` returns an ascending velocity axis.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

C = 299_792_458.0  # speed of light, m/s


class Waveform(ABC):
    """Abstract radar waveform + receiver description.

    Subclasses must provide the fields ``fc``, ``n_rx``, ``rx_spacing`` and the
    properties/methods marked abstract below.
    """

    fc: float
    n_rx: int
    rx_spacing: float | None
    rx_positions: tuple | None = None
    complex_adc: bool = True
    family: str = "generic"
    default_range_window: str | None = "hann"

    # ---- repetition structure (slow time) -------------------------------
    # Subclasses provide these as fields or properties:
    #   n_pulses : repetitions (pulses / chirps / samples) per coherent dwell
    #   pri      : repetition interval, s
    n_pulses: int
    pri: float

    # ---- fast time and range -------------------------------------------
    @abstractmethod
    def fast_time(self) -> np.ndarray:
        """Sample instants within one repetition, s (shape ``(n_fast,)``)."""

    @abstractmethod
    def echo(self, tau: np.ndarray, t_fast: np.ndarray, pulse_index: np.ndarray) -> np.ndarray:
        """Unit-amplitude received signal for round-trip delays ``tau``.

        ``tau`` has shape ``(n_pulses, n_fast)`` (it changes with time when the
        target moves). Returns complex samples of the same shape, in the
        receiver's *native* phase convention.
        """

    def receive_mask(self) -> np.ndarray | None:
        """Boolean ``(n_fast,)`` mask of samples the receiver records, or None for all."""
        return None

    @abstractmethod
    def range_compress(self, raw: np.ndarray, window="hann", n_fft: int | None = None) -> np.ndarray:
        """Raw ``(..., n_pulses, n_fast)`` -> range profiles ``(..., n_pulses, n_range)``
        in the canonical phase convention."""

    @abstractmethod
    def range_axis(self, n_fft: int | None = None) -> np.ndarray:
        """Range (m) of every bin returned by :meth:`range_compress`."""

    @property
    @abstractmethod
    def range_resolution(self) -> float:
        """Smallest separable range difference, m (nan if no range measurement)."""

    @property
    @abstractmethod
    def max_range(self) -> float:
        """Largest unambiguous range, m."""

    @property
    def min_range(self) -> float:
        """Blind range (receiver off while transmitting), m."""
        return 0.0

    @property
    def measures_range(self) -> bool:
        return True

    # ---- noise and gain --------------------------------------------------
    @property
    @abstractmethod
    def noise_bandwidth(self) -> float:
        """Noise bandwidth of one recorded sample, Hz."""

    @abstractmethod
    def compression_gain(self, window="hann") -> float:
        """Linear SNR gain of :meth:`range_compress`, including window loss."""

    @property
    def raw_shape(self) -> tuple[int, int, int]:
        return (self.n_rx, self.n_pulses, len(self.fast_time()))

    # ---- shared derived quantities ---------------------------------------
    @property
    def wavelength(self) -> float:
        return C / self.fc

    @property
    def dwell_time(self) -> float:
        """Time spanned by one coherent processing interval, s."""
        return self.n_pulses * self.pri

    @property
    def velocity_resolution(self) -> float:
        return self.wavelength / (2 * self.n_pulses * self.pri)

    @property
    def max_velocity(self) -> float:
        """Largest unambiguous |radial velocity|, m/s (complex sampling across repetitions)."""
        return self.wavelength / (4 * self.pri)

    def velocity_axis(self, n_fft: int | None = None) -> np.ndarray:
        """Ascending radial velocity (m/s) of each bin from ``doppler_process``."""
        n = int(n_fft or self.n_pulses)
        fd = (np.arange(n) - n // 2) / (n * self.pri)  # fft-shifted Doppler frequencies
        return (-fd * self.wavelength / 2)[::-1]  # canonical: receding -> negative fd; flip to ascend

    def invalid_doppler_bins(self, n_fft: int | None = None, doppler_window="hann") -> np.ndarray | None:
        """Doppler bins (bool per bin of ``velocity_axis(n_fft)``) that hold no real signal, or None.

        Most radars use every bin, so the default is None. A waveform that
        deliberately empties part of the spectrum (a single real ADC channel turned
        into a one-sided spectrum, see :class:`~radarbench.waveforms.CWDoppler`)
        returns those bins: the pipeline then neither uses them as CFAR training
        cells (an empty cell would drag the noise estimate down) nor reports
        detections in them (a peak there is numerical residue, not an echo).
        """
        return None

    # ---- receive array geometry -------------------------------------------
    @property
    def positions(self) -> np.ndarray:
        """Element positions ``(n_rx, 2)`` in metres: column 0 horizontal, column 1 vertical.

        Default is a horizontal uniform linear array with ``rx_spacing``. If
        ``rx_spacing`` is not given it is half of :attr:`wavelength`; for FMCW that
        is the wavelength at the *centre of the sampled sweep*, because real arrays
        are normally designed for the middle of their band (half a wavelength is the
        widest spacing that still gives no grating lobes, i.e. no false copies of a
        target at other angles). A real board's physical spacing does not change with
        frequency: pass it as ``rx_spacing`` (or ``rx_positions``), which always
        overrides this default. Pass ``rx_positions`` (see
        :func:`radarbench.waveforms.ura`) for a 2-D array that also measures elevation.
        """
        if self.rx_positions is not None:
            p = np.asarray(self.rx_positions, dtype=float).reshape(-1, 2)
            if len(p) != self.n_rx:
                raise ValueError("rx_positions must have n_rx rows")
            return p
        d = self.rx_spacing if self.rx_spacing is not None else self.wavelength / 2
        return np.column_stack([np.arange(self.n_rx) * d, np.zeros(self.n_rx)])

    @property
    def has_elevation(self) -> bool:
        """True when the array has vertical extent, so elevation can be measured."""
        return bool(np.ptp(self.positions[:, 1]) > 0)

    @staticmethod
    def _min_step(values) -> float:
        u = np.unique(np.round(values, 12))
        return float(np.min(np.diff(u))) if len(u) > 1 else float("nan")

    @property
    def element_spacing(self) -> float:
        """Smallest horizontal spacing between element columns, m."""
        if self.rx_positions is None:
            return self.rx_spacing if self.rx_spacing is not None else self.wavelength / 2
        d = self._min_step(self.positions[:, 0])
        return d if np.isfinite(d) else self.wavelength / 2

    @property
    def vertical_spacing(self) -> float:
        d = self._min_step(self.positions[:, 1])
        return d if np.isfinite(d) else float("nan")

    @property
    def unambiguous_angle_deg(self) -> float:
        ratio = self.wavelength / (2 * self.element_spacing)
        return 90.0 if ratio >= 1 else float(np.degrees(np.arcsin(ratio)))

    @property
    def unambiguous_elevation_deg(self) -> float:
        if not self.has_elevation:
            return 0.0
        ratio = self.wavelength / (2 * self.vertical_spacing)
        return 90.0 if ratio >= 1 else float(np.degrees(np.arcsin(ratio)))

    @property
    def angle_resolution_deg(self) -> float:
        aperture = np.ptp(self.positions[:, 0]) + self.element_spacing
        if np.ptp(self.positions[:, 0]) == 0:
            return float("nan")
        return float(np.degrees(self.wavelength / aperture))

    @property
    def elevation_resolution_deg(self) -> float:
        if not self.has_elevation:
            return float("nan")
        return float(np.degrees(self.wavelength / (np.ptp(self.positions[:, 1]) + self.vertical_spacing)))

    def _summary_rows(self) -> list[tuple[str, str]]:
        return []

    def summary(self) -> str:
        """Human-readable table of performance numbers."""
        rows = [("Radar type", self.family), ("Wavelength", f"{self.wavelength * 1e3:.2f} mm")]
        rows += self._summary_rows()
        if self.measures_range:
            rows += [
                ("Range resolution", f"{self.range_resolution:.3f} m"),
                ("Unambiguous range", f"{self.max_range:.1f} m"),
            ]
            if self.min_range > 0:
                rows.append(("Blind range", f"{self.min_range:.1f} m"))
        else:
            rows.append(("Range", "not measured"))
        rows += [
            ("Velocity resolution", f"{self.velocity_resolution:.3f} m/s"),
            ("Max |velocity|", f"{self.max_velocity:.2f} m/s"),
            ("Dwell time", f"{self.dwell_time * 1e3:.2f} ms"),
            ("Rx channels", f"{self.n_rx}"),
            ("Unambiguous FOV", f"+/-{self.unambiguous_angle_deg:.1f} deg"),
            ("Angle resolution", f"{self.angle_resolution_deg:.1f} deg (boresight)"),
        ]
        if self.has_elevation:
            rows += [
                ("Elevation FOV", f"+/-{self.unambiguous_elevation_deg:.1f} deg"),
                ("Elevation resolution", f"{self.elevation_resolution_deg:.1f} deg"),
            ]
        width = max(len(k) for k, _ in rows)
        return "\n".join(f"{k:<{width}} : {v}" for k, v in rows)


def ula(n: int, spacing: float) -> tuple:
    """Positions of a horizontal uniform linear array (for ``rx_positions``)."""
    return tuple((i * spacing, 0.0) for i in range(n))


def ura(n_h: int, n_v: int, spacing_h: float, spacing_v: float | None = None) -> tuple:
    """Positions of an ``n_h x n_v`` uniform rectangular array (row-major, horizontal fastest).

    A 2-D array measures elevation as well as azimuth, which is what turns
    detections into a 3-D point cloud. Use ``n_rx = n_h * n_v``.
    """
    spacing_v = spacing_h if spacing_v is None else spacing_v
    return tuple((i * spacing_h, j * spacing_v) for j in range(n_v) for i in range(n_h))


def _check_positive(obj, *names):
    for name in names:
        if getattr(obj, name) <= 0:
            raise ValueError(f"{name} must be positive")
