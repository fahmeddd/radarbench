"""Pulsed and pulse-Doppler radar, with plain, LFM-chirp and phase-coded pulses.

First principles
----------------
A pulsed radar transmits a short burst, switches to listening, and times the
echo: ``R = c tau / 2``. Repeating this every PRI (pulse repetition interval)
gives a train of echoes whose phase steps from pulse to pulse when the target
moves — the same Doppler principle as FMCW.

**The resolution vs. energy problem.** A short pulse resolves close targets
(``c T / 2``) but carries little energy; a long pulse carries energy but blurs
range. *Pulse compression* breaks the tie: modulate a long pulse so that it has
a wide bandwidth B, then correlate the echo with a copy of the transmitted pulse
(the **matched filter**). The output collapses to a peak about ``1/B`` wide, so

    range resolution = c / (2 B)          SNR gain = pulse samples (~ T * fs)

independent of pulse length. Common modulations:

* :class:`RectPulse` — no modulation: B ~ 1/T, no compression.
* :class:`LFMPulse` — a linear chirp inside the pulse (B set freely). Tolerant
  of Doppler (it just shifts the peak slightly, "range-Doppler coupling").
  Range sidelobes ~ -13 dB; taper the reference (``range_window='hann'``) to
  push them down at ~1-2 dB SNR cost.
* :class:`NLFMPulse` — a nonlinear chirp whose spectrum is shaped like a
  window, so the plain matched filter has low sidelobes with no window loss.
* :class:`PhaseCodedPulse` — the pulse is cut into chips whose phase follows a
  code (Barker, Frank, P4...). B ~ 1/chip. Barker-13 has -22 dB sidelobes with
  no taper, but degrades when Doppler rotates phase noticeably within a pulse.

**Two things pulsed radars cannot see.**

* *Blind range*: the receiver is off while transmitting, so echoes from closer
  than ``c T / 2`` are lost (``min_range``). Set ``blank_during_tx=False`` to
  model a radar that can listen during transmit.
* *Range ambiguity*: an echo arriving after the next pulse has gone out looks
  like a close target — it folds back by ``c PRI / 2`` (``max_range``). The
  simulator reproduces this ("second-time-around" echoes).

Velocity ambiguity is the mirror image: ``v_max = lambda / (4 PRI)``. High PRF
gives unambiguous velocity but ambiguous range; low PRF the opposite.

Phase convention: a pulsed receiver outputs the echo itself,
``s(t - tau) exp(-j 2 pi fc tau)``, which is already the canonical form.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

from ..processing import get_window, window_loss
from .base import C, Waveform, _check_positive

# --------------------------------------------------------------------------
# pulse shapes (complex envelopes)
# --------------------------------------------------------------------------


class Pulse:
    """Complex envelope s(t), non-zero only for 0 <= t < width."""

    width: float

    def envelope(self, t: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @property
    def bandwidth(self) -> float:
        raise NotImplementedError

    def _support(self, t):
        return (t >= 0) & (t < self.width)


@dataclass(frozen=True)
class RectPulse(Pulse):
    """Unmodulated pulse of length ``width`` s."""

    width: float

    def envelope(self, t):
        return self._support(t).astype(complex)

    @property
    def bandwidth(self):
        return 1.0 / self.width


@dataclass(frozen=True)
class LFMPulse(Pulse):
    """Linear-FM (chirp) pulse sweeping ``bandwidth_hz`` across ``width`` s,
    centred on the carrier (from -B/2 to +B/2). A negative ``bandwidth_hz``
    is a down-chirp (+B/2 to -B/2)."""

    width: float
    bandwidth_hz: float

    def envelope(self, t):
        k = self.bandwidth_hz / self.width
        tc = t - self.width / 2
        return np.where(self._support(t), np.exp(1j * np.pi * k * tc**2), 0)

    @property
    def bandwidth(self):
        return abs(self.bandwidth_hz)  # negative bandwidth_hz = down-chirp


@dataclass(frozen=True)
class PhaseCodedPulse(Pulse):
    """Pulse of ``len(code)`` chips, each ``chip_width`` s long.

    ``code`` holds either +/-1 values (binary codes such as Barker) or unit
    complex numbers (polyphase codes such as Frank or P4).
    """

    code: tuple
    chip_width: float
    width: float = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "code", tuple(complex(c) for c in self.code))
        object.__setattr__(self, "width", len(self.code) * self.chip_width)

    def envelope(self, t):
        idx = np.floor(t / self.chip_width).astype(int)
        inside = self._support(t)
        codes = np.asarray(self.code)
        return np.where(inside, codes[np.clip(idx, 0, len(codes) - 1)], 0)

    @property
    def bandwidth(self):
        return 1.0 / self.chip_width


def _nlfm_phase_table(width, bandwidth_hz, window, iterations):
    """Design an NLFM phase law; returns (t_grid, phase_grid) for interpolation.

    Stationary-phase design: at the instant the pulse sweeps frequency f, the
    power it puts into the spectrum is proportional to the *time spent* near f,
    i.e. ``|S(f)|^2 ~ dt/df``. To get a spectrum shaped like the window W(f), set
    ``t(f) = T * integral(W from -B/2 to f) / integral(W over the band)``, invert
    it to f(t), and integrate ``phase = 2 pi * integral f dt``.

    Iterative correction (our refinement): the stationary-phase rule is only
    approximate for a finite time-bandwidth product (the abrupt pulse edges add
    Fresnel ripple), so the actual spectrum is measured, compared with W, and
    the design density is multiplied by ``(W / |S|^2)^0.3``; the design with the
    lowest measured peak sidelobe is kept. This gains ~4 dB of PSL at TB = 100.
    """
    from ..processing import get_window

    b = abs(bandwidth_hz)
    fs = 8.0 * b
    n = max(256, int(round(width * fs)))
    fs = n / width
    t = (np.arange(n) + 0.5) / fs
    ng = 2001
    f = np.linspace(-b / 2, b / 2, ng)
    target = get_window(window, ng)
    target = target / target.max()
    dens = target.copy()
    best = None
    for _ in range(int(iterations) + 1):
        d = np.maximum(dens, 1e-9 * dens.max())
        cw = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(f))])
        fi = np.interp(t, width * cw / cw[-1], f)
        ph = 2 * np.pi * (np.cumsum(fi) - 0.5 * fi) / fs
        s = np.exp(1j * ph)
        n_fft = 1 << int(np.ceil(np.log2(4 * n)))
        spec = np.fft.fft(s, n_fft)
        r = np.abs(np.fft.ifft(np.abs(spec) ** 2))[:n]  # autocorrelation, lags >= 0
        k = 1
        while k < n - 1 and r[k + 1] < r[k]:
            k += 1  # walk down the main lobe to its first null
        psl = r[k:].max() / r[0]
        if best is None or psl < best[0]:
            best = (psl, ph)
        sp = np.fft.fftshift(np.abs(spec) ** 2)
        ff = np.fft.fftshift(np.fft.fftfreq(n_fft, 1 / fs))
        m = max(1, int(round((1 / width) / (fs / n_fft))))  # smooth over one Doppler cell (1/T)
        sp = np.convolve(sp, np.ones(m) / m, mode="same")
        sf = np.interp(f, ff, sp)
        sf = sf / sf.max()
        dens = dens * (target / np.maximum(sf, 1e-6)) ** 0.3
    ph = best[1] if bandwidth_hz > 0 else -best[1]
    return t, ph - np.interp(width / 2, t, ph)


_NLFM_CACHE: dict = {}


@dataclass(frozen=True)
class NLFMPulse(Pulse):
    """Nonlinear-FM pulse: low range sidelobes from the matched filter, with no window loss.

    Why: tapering an LFM reference (a window) lowers sidelobes but throws away
    1-2 dB of SNR, because the filter no longer matches the echo. Sidelobes come
    from the *shape of the spectrum* (the autocorrelation is the inverse Fourier
    transform of the power spectrum), so instead shape the transmitted spectrum
    itself: sweep slowly near the band centre and quickly at the edges. The
    matched filter then sees a tapered spectrum and gives low sidelobes at full
    matched-filter SNR (constant amplitude, so the transmitter still runs at
    full power).

    Parameters
    ----------
    width : pulse length T, s
    bandwidth_hz : swept bandwidth B (negative = down-sweep)
    window : the spectrum shape to aim for, any :func:`radarbench.processing.get_window`
        spec, default ``('taylor', 6, 40)``
    iterations : spectral-correction passes (see ``_nlfm_phase_table``); 0 = pure
        stationary-phase design

    Notes
    -----
    Costs: the main lobe is as wide as the window's (resolution ~1.3-1.5x
    ``c / 2B``), sidelobes approach the window's only for TB >~ 100, and the
    sidelobes rise with Doppler (less Doppler tolerant than LFM).
    """

    width: float
    bandwidth_hz: float
    window: object = ("taylor", 6, 40)
    iterations: int = 6

    def _table(self):
        key = (self.width, self.bandwidth_hz, repr(self.window), self.iterations)
        if key not in _NLFM_CACHE:
            _NLFM_CACHE[key] = _nlfm_phase_table(self.width, self.bandwidth_hz, self.window, self.iterations)
        return _NLFM_CACHE[key]

    def envelope(self, t):
        tg, ph = self._table()
        t = np.asarray(t, float)
        return np.where(self._support(t), np.exp(1j * np.interp(t, tg, ph)), 0)

    def instantaneous_frequency(self, t):
        """Instantaneous frequency (Hz, relative to the carrier) at times t."""
        tg, ph = self._table()
        return np.interp(t, tg, np.gradient(ph, tg) / (2 * np.pi))

    @property
    def bandwidth(self):
        return abs(self.bandwidth_hz)


_BARKER = {
    2: [1, -1],
    3: [1, 1, -1],
    4: [1, 1, -1, 1],
    5: [1, 1, 1, -1, 1],
    7: [1, 1, 1, -1, -1, 1, -1],
    11: [1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1],
    13: [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1],
}


def barker(n: int = 13) -> np.ndarray:
    """Barker code of length n (2, 3, 4, 5, 7, 11 or 13): peak sidelobe 1/n."""
    if n not in _BARKER:
        raise ValueError(f"Barker codes exist only for lengths {sorted(_BARKER)}")
    return np.array(_BARKER[n], dtype=float)


def frank(m: int) -> np.ndarray:
    """Frank polyphase code of length m^2."""
    i, k = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    return np.exp(2j * np.pi * (i * k).ravel() / m)


def p4(n: int) -> np.ndarray:
    """P4 polyphase code of length n (a sampled LFM; good Doppler tolerance)."""
    k = np.arange(n)
    return np.exp(1j * np.pi * k * (k - n) / n)


# --------------------------------------------------------------------------
# pulsed waveform
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Pulsed(Waveform):
    """Coherent pulse-Doppler radar.

    Parameters
    ----------
    fc : carrier frequency, Hz
    pulse : a :class:`Pulse` (RectPulse, LFMPulse, PhaseCodedPulse)
    pri : pulse repetition interval, s (PRF = 1/pri)
    n_pulses : pulses per coherent dwell
    sample_rate : complex baseband sample rate, samples/s (should be >= pulse bandwidth)
    n_rx : receive channels, rx_spacing : element spacing (default lambda/2)
    blank_during_tx : receiver off while the pulse is transmitted (blind range)
    """

    fc: float
    pulse: Pulse
    pri: float
    n_pulses: int
    sample_rate: float
    n_rx: int = 1
    rx_spacing: float | None = None
    rx_positions: tuple | None = None
    blank_during_tx: bool = True
    family = "Pulsed"

    def __post_init__(self):
        _check_positive(self, "fc", "pri", "n_pulses", "sample_rate", "n_rx")
        if self.pulse.width >= self.pri:
            raise ValueError("pulse is longer than the PRI")
        if self.sample_rate < self.pulse.bandwidth * 0.999:
            warnings.warn("sample_rate is below the pulse bandwidth: the pulse will be undersampled", stacklevel=2)

    @property
    def default_range_window(self):
        """Hann-tapered reference for LFM (lower range sidelobes), true matched filter otherwise
        (NLFM gets its low sidelobes from its spectrum, so it needs no taper)."""
        return "hann" if isinstance(self.pulse, LFMPulse) else "rect"

    @property
    def prf(self) -> float:
        return 1.0 / self.pri

    @property
    def duty_cycle(self) -> float:
        return self.pulse.width / self.pri

    # ---- signal model -------------------------------------------------------
    def fast_time(self) -> np.ndarray:
        return np.arange(int(round(self.pri * self.sample_rate))) / self.sample_rate

    def reference(self) -> np.ndarray:
        """Samples of the transmitted pulse (the matched-filter template)."""
        n = max(1, int(math.ceil(self.pulse.width * self.sample_rate - 1e-9)))
        return self.pulse.envelope(np.arange(n) / self.sample_rate)

    def echo(self, tau, t_fast, pulse_index):
        """Received pulse train for delays ``tau`` (n_pulses, n_fast).

        The envelope is placed at its exact fractional delay by a band-limited
        (FFT) shift of the sampled pulse — like a DAC-generated pulse seen through
        the receiver's anti-alias filter — so the matched-filter peak lands at the
        true range, not snapped to a sample. The carrier phase
        ``exp(-j 2 pi fc tau)`` is evaluated at every sample, which keeps Doppler
        within the pulse. Echoes later than one PRI fold into later windows.
        """
        fs, n = self.sample_rate, len(t_fast)
        ref = self.reference()
        nr = len(ref)
        pad = nr + 8
        n_buf = 1 << int(np.ceil(np.log2(2 * (2 * pad + n))))
        spec = np.fft.fft(ref, n_buf)
        f = np.fft.fftfreq(n_buf)  # cycles per sample
        d = tau[:, 0]  # delay changes negligibly (v * PRI) within one window
        k = np.floor(d / self.pri)
        out = np.zeros(tau.shape, dtype=complex)
        for dk in (0, 1):  # dk=1: tail of an echo that started in the previous window
            off = (d - (k + dk) * self.pri) * fs
            ok = ((pulse_index - (k + dk)) >= 0) & (off > -nr - 4) & (off < n + 4)
            if not ok.any():
                continue
            shift = off[ok] + pad
            y = np.fft.ifft(spec[None, :] * np.exp(-2j * np.pi * f[None, :] * shift[:, None]), axis=1)
            out[ok] += y[:, pad : pad + n]
        return out * np.exp(-2j * np.pi * self.fc * tau)

    def receive_mask(self):
        if not self.blank_during_tx:
            return None
        return self.fast_time() >= self.pulse.width

    def range_compress(self, raw, window="default", n_fft=None):
        """Matched filter along fast time (correlation with the pulse).

        ``window`` tapers the reference to lower range sidelobes (mismatched
        filter); the default 'rect' is the true matched filter. ``window`` may also
        be a receive filter object with ``taps`` and ``offset`` (such as
        :class:`radarbench.waveforms.codes.MismatchedFilter`), used in place of the
        reference; ``offset`` keeps the peak at the echo's true delay.
        """
        if window == "default":
            window = self.default_range_window
        n = raw.shape[-1]
        if hasattr(window, "taps") and hasattr(window, "offset"):  # e.g. codes.MismatchedFilter
            h = np.asarray(window.taps, complex)
            off = int(window.offset)
            n_conv = 1 << int(np.ceil(np.log2(n + 2 * len(h))))
            y = np.fft.ifft(np.fft.fft(raw, n_conv, axis=-1) * np.conj(np.fft.fft(h, n_conv)), axis=-1)
            return np.roll(y, off, axis=-1)[..., :n]  # negative lags wrapped to the end of the buffer
        ref = self.reference() * get_window(window, len(self.reference()))
        n_conv = 1 << int(np.ceil(np.log2(n + len(ref) - 1)))
        y = np.fft.ifft(np.fft.fft(raw, n_conv, axis=-1) * np.conj(np.fft.fft(ref, n_conv)), axis=-1)
        return y[..., :n]

    def range_axis(self, n_fft=None):
        return np.arange(len(self.fast_time())) * C / (2 * self.sample_rate)

    # ---- performance --------------------------------------------------------
    @property
    def range_resolution(self) -> float:
        return C / (2 * min(self.pulse.bandwidth, self.sample_rate))

    @property
    def max_range(self) -> float:
        return C * self.pri / 2

    @property
    def min_range(self) -> float:
        return C * self.pulse.width / 2 if self.blank_during_tx else 0.0

    @property
    def noise_bandwidth(self) -> float:
        return self.sample_rate

    def compression_gain(self, window="default") -> float:
        if window == "default":
            window = self.default_range_window
        ref = self.reference()
        if hasattr(window, "gain"):  # receive filter object: |h^H s|^2 / ||h||^2
            return float(window.gain(ref))
        return len(ref) / window_loss(get_window(window, len(ref)))

    def _summary_rows(self):
        return [
            ("Pulse", type(self.pulse).__name__),
            ("Pulse width", f"{self.pulse.width * 1e6:.3f} us"),
            ("Pulse bandwidth", f"{self.pulse.bandwidth / 1e6:.2f} MHz"),
            ("PRF", f"{self.prf / 1e3:.2f} kHz"),
            ("Duty cycle", f"{self.duty_cycle * 100:.2f} %"),
            ("Compression gain", f"{10 * np.log10(self.compression_gain()):.1f} dB"),
        ]
