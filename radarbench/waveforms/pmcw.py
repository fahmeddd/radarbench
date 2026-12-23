"""PMCW: phase-modulated continuous-wave radar, with code-division MIMO.

First principles
----------------
A PMCW radar transmits *all the time* (like FMCW) but, instead of sweeping the
frequency, it flips the carrier phase according to a code of L chips, each
``Tc`` long, repeated back to back. The receiver samples once per chip and
correlates each code period with the code:

* the echo delayed by tau is the code shifted by ``tau / Tc`` chips; because the
  code repeats without gaps, a whole received period is a **circular** shift of
  the code (the chips that "fall off the end" are the start of the next period).
  So range compression is a *circular* correlation, and its sidelobes are the
  code's **periodic** autocorrelation. Perfect sequences (Zadoff-Chu, Frank,
  P3/P4: zero periodic sidelobes) or binary m-sequences (flat ``-1/L``, i.e.
  ``-20 log10 L`` dB) give very clean range profiles;
* range resolution ``c Tc / 2`` (chip rate = bandwidth), unambiguous range
  ``c L Tc / 2`` (one code period), compression gain L;
* each code period is one "repetition": an FFT across periods gives velocity,
  exactly as for chirps or pulses.

Why automotive radars use it: digital codes are easy to make orthogonal, so many
radars (or many transmitters of one radar) can share a band, and the
transmitter needs no fast linear chirp synthesiser.

Code-division MIMO (outer Hadamard code)
----------------------------------------
To get a virtual array (see :mod:`radarbench.waveforms.mimo`) all N_tx
transmitters send the *same* inner code at the same time, but transmitter m
multiplies code period q by ``H[m, q mod N_tx]``, a row of an N_tx x N_tx
Hadamard matrix (+/-1, rows orthogonal). Over one group of N_tx periods the
receiver can separate the transmitters by combining the periods with each row:
``sum_q H[m, q] H[m', q] = N_tx delta(m, m')``.

That separation assumes the echo is the same in every period of the group. A
moving target's phase advances by ``4 pi v Tp / lambda`` per period (Tp = code
period), which breaks the orthogonality and leaks one transmitter into
another. The fix, like TDM-MIMO's, uses the velocity measured by the Doppler
FFT: :meth:`PMCW.to_virtual` keeps the N_tx *slots* of each group apart (as if
they were separate channels), the Doppler FFT runs on each slot, and
:meth:`PMCW.compensate_doppler` -- per Doppler bin -- removes the slot phase
``4 pi v q Tp / lambda`` and only then decodes with H. The cost is the same as
TDM: one group of N_tx periods is one Doppler sample, so ``v_max`` drops by N_tx.
The benefit over TDM: every transmitter is on all the time, so the received
energy per dwell is N_tx times larger.

Phase convention: the receiver outputs the echo itself (like a pulsed radar),
``c(t - tau) exp(-j 2 pi fc tau)`` -- already canonical.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .base import C, Waveform, _check_positive


def hadamard(n: int) -> np.ndarray:
    """Sylvester Hadamard matrix of order n (a power of 2): +/-1 entries, ``H H^T = n I``."""
    if n < 1 or n & (n - 1):
        raise ValueError("Hadamard order must be a power of 2")
    h = np.ones((1, 1))
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h


@dataclass(frozen=True)
class PMCW(Waveform):
    """Phase-modulated CW radar (binary or polyphase code), optional Hadamard code-division MIMO.

    Parameters
    ----------
    fc : carrier, Hz
    code : the inner code, L unit-magnitude values (e.g. ``codes.mls(8)``,
        ``codes.zadoff_chu(127)``)
    chip_rate : chips per second = complex sample rate = bandwidth, Hz
    n_periods : code periods per dwell, all transmitters together (a multiple of n_tx)
    n_receivers : physical receive antennas; rx_spacing / rx_positions describe them
        (``n_rx`` is then the number of *virtual* channels, n_tx * n_receivers, which
        is what the pipeline processes)
    n_tx : transmitters (1, 2, 4, 8 ...), separated by an outer Hadamard code
    accumulate : code repetitions summed into one *period* (one slot of the outer
        code). Real PMCW radars send codes far shorter than a useful Doppler sample
        interval and add many repetitions coherently before the Doppler FFT; this
        sets the Doppler sampling (``pri = n_tx * accumulate * L / chip_rate``) and
        adds ``accumulate`` to the compression gain. Range ambiguity is still one
        code length.
    cyclic_prefix : discard the first code repetition of every period before
        accumulating. With MIMO the outer sign changes between periods, so the
        first repetition still holds the tail of the *previous* period's echo (up to
        one code length of delay) with the wrong sign mix; it leaks into the other
        transmitters' channels as range ghosts (~ -20 log10(accumulate) dB). Like an
        OFDM cyclic prefix, throwing that repetition away keeps the rest exactly
        periodic. Default: on when n_tx > 1 and accumulate > 1.
    tx_positions : transmitter positions (h, v) in m; default spaced by one receive
        aperture, which gives a gap-free virtual uniform array (as TDM-MIMO)
    """

    fc: float
    code: tuple
    chip_rate: float
    n_periods: int
    n_receivers: int = 1
    rx_spacing: float | None = None
    rx_positions: tuple | None = None
    n_tx: int = 1
    tx_positions: tuple | None = None
    accumulate: int = 1
    cyclic_prefix: bool | None = None
    family = "PMCW"
    default_range_window = "hann"

    def __post_init__(self):
        object.__setattr__(self, "code", tuple(complex(c) for c in self.code))
        if self.tx_positions is not None:
            object.__setattr__(self, "n_tx", len(self.tx_positions))
        _check_positive(self, "fc", "chip_rate", "n_periods", "n_receivers", "n_tx", "accumulate")
        if len(self.code) < 2:
            raise ValueError("code needs at least 2 chips")
        hadamard(self.n_tx)  # validates the order
        if self.n_periods % self.n_tx:
            raise ValueError("n_periods must be a multiple of n_tx")

    # ---- structure ------------------------------------------------------------
    @property
    def code_length(self) -> int:
        return len(self.code)

    @property
    def code_period(self) -> float:
        return self.code_length / self.chip_rate

    @property
    def slot_period(self) -> float:
        """Duration of one period of the outer code: accumulate code repetitions, s."""
        return self.accumulate * self.code_period

    @property
    def uses_prefix(self) -> bool:
        if self.cyclic_prefix is None:
            return self.n_tx > 1 and self.accumulate > 1
        return bool(self.cyclic_prefix) and self.accumulate > 1

    @property
    def n_accumulated(self) -> int:
        """Code repetitions actually summed per period (after the cyclic prefix)."""
        return self.accumulate - int(self.uses_prefix)

    @property
    def samples_per_period(self) -> int:
        return self.accumulate * self.code_length

    @property
    def outer_code(self) -> np.ndarray:
        return hadamard(self.n_tx)

    @property
    def n_pulses(self) -> int:
        """Doppler samples per dwell: one per group of n_tx code periods."""
        return self.n_periods // self.n_tx

    @property
    def pri(self) -> float:
        return self.n_tx * self.slot_period

    @property
    def n_rx(self) -> int:
        """Virtual channels (n_tx * n_receivers): the channel count after :meth:`to_virtual`."""
        return self.n_tx * self.n_receivers

    @property
    def n_virtual(self) -> int:
        return self.n_rx

    @property
    def rx_pos_phys(self) -> np.ndarray:
        if self.rx_positions is not None:
            p = np.asarray(self.rx_positions, float).reshape(-1, 2)
            if len(p) != self.n_receivers:
                raise ValueError("rx_positions must have n_receivers rows")
            return p
        d = self.rx_spacing if self.rx_spacing is not None else self.wavelength / 2
        return np.column_stack([np.arange(self.n_receivers) * d, np.zeros(self.n_receivers)])

    @property
    def tx_pos(self) -> np.ndarray:
        if self.tx_positions is not None:
            return np.asarray(self.tx_positions, float).reshape(-1, 2)
        rx = self.rx_pos_phys
        d = self._min_step(rx[:, 0])
        d = d if np.isfinite(d) else (self.rx_spacing or self.wavelength / 2)
        step = np.ptp(rx[:, 0]) + d
        return np.column_stack([np.arange(self.n_tx) * step, np.zeros(self.n_tx)])

    @property
    def positions(self) -> np.ndarray:
        """Virtual element positions, index = tx * n_receivers + rx (just the receivers when n_tx = 1)."""
        return (self.tx_pos[:, None, :] + self.rx_pos_phys[None, :, :]).reshape(-1, 2)

    @property
    def element_spacing(self) -> float:
        d = self._min_step(self.positions[:, 0])
        return d if np.isfinite(d) else self.wavelength / 2

    @property
    def raw_shape(self):
        """Physical recording: (n_receivers, n_periods, L)."""
        return (self.n_receivers, self.n_periods, self.samples_per_period)

    # ---- signal model -----------------------------------------------------------------
    def fast_time(self) -> np.ndarray:
        return np.arange(self.samples_per_period) / self.chip_rate

    def _code_echo(self, tau, period_index, signs):
        """Received chip samples of one transmitter's code for delays tau (n_periods, n_fast).

        The code repeats without gaps, so the transmitted envelope is periodic in L
        chips except for the outer-code sign, which changes from one period (slot)
        to the next. The envelope is delayed by an exact band-limited periodic
        fractional shift (FFT of length L); each sample then takes the outer sign
        ``signs(q)`` of the slot q it was transmitted in (q < 0 = before the dwell,
        i.e. the radar was already running). Delays longer than a code fold in
        range, as on a real radar.
        """
        L = self.code_length
        ns = self.samples_per_period
        d = tau[:, 0] * self.chip_rate  # delay in chips (envelope constant within a slot)
        f = np.fft.fftfreq(L)
        shifted = np.fft.ifft(
            np.fft.fft(np.asarray(self.code))[None, :] * np.exp(-2j * np.pi * f[None, :] * d[:, None]), axis=1
        )
        env = np.tile(shifted, (1, self.accumulate))
        n = np.arange(ns)
        slot = period_index[:, None] + np.floor((n[None, :] - d[:, None]) / ns).astype(int)
        return env * signs(slot) * np.exp(-2j * np.pi * self.fc * tau)

    def echo(self, tau, t_fast, pulse_index):
        """Echo of transmitter 0 (all of it when n_tx = 1), native = canonical phase."""
        h = self.outer_code
        return self._code_echo(tau, pulse_index, lambda q: h[0, np.mod(q, self.n_tx)])

    def simulate(self, targets, snr_linear, t0: float, noise: bool, rng) -> np.ndarray:
        """Physical raw data (n_receivers, n_periods, L): all transmitters at once.

        ``snr_linear`` is the per-sample SNR of one transmitter's echo, so with
        N_tx transmitters the total received echo power is N_tx times that.
        """
        t_fast = self.fast_time()
        q = np.arange(self.n_periods)
        t = (q * self.slot_period)[:, None] + t_fast[None, :]
        rx, txp, h = self.rx_pos_phys, self.tx_pos, self.outer_code
        sig = np.zeros(self.raw_shape, complex)
        for tgt, snr in zip(targets, snr_linear):
            amp = math.sqrt(snr)
            tau0 = 2 * (tgt.range + tgt.velocity * t) / C
            az, el = math.radians(tgt.angle_deg), math.radians(tgt.elevation_deg)
            u = np.array([math.sin(az) * math.cos(el), math.sin(el)])
            for m in range(self.n_tx):
                signs = lambda qq, m=m: h[m, np.mod(qq, self.n_tx)]
                for r in range(self.n_receivers):
                    sig[r] += amp * self._code_echo(tau0 - (txp[m] @ u + rx[r] @ u) / C, q, signs)
        if noise:
            sig = sig + (rng.standard_normal(sig.shape) + 1j * rng.standard_normal(sig.shape)) / math.sqrt(2)
        return sig

    # ---- MIMO regrouping and decoding -------------------------------------------------------
    def to_virtual(self, raw: np.ndarray) -> np.ndarray:
        """Physical (n_receivers, n_tx*M, L) -> slots as channels (n_tx*n_receivers, M, L), index = slot*n_receivers + rx.

        The transmitters are *not* yet separated (that needs the velocity, see
        :meth:`compensate_doppler`); each slot q of a group becomes its own channel
        so the Doppler FFT can run on it.
        """
        n_rx, total, n_fast = raw.shape
        m = total // self.n_tx
        x = raw.reshape(n_rx, m, self.n_tx, n_fast)
        return x.transpose(2, 0, 1, 3).reshape(self.n_tx * n_rx, m, n_fast)

    def compensate_doppler(self, rd_cube: np.ndarray, velocity_axis: np.ndarray) -> np.ndarray:
        """Per Doppler bin: undo the motion phase between slots, then Hadamard-decode.

        Slot q of a group is ``q Tp`` later than slot 0, so a target at velocity v
        has an extra phase ``-4 pi v q Tp / lambda`` there; multiplying by its
        inverse lines the slots up, and ``(1/sqrt(N_tx)) sum_q H[m, q] slot_q`` then
        isolates transmitter m. Output index = tx * n_receivers + rx (virtual channel).

        The 1/sqrt(N_tx) scaling makes the whole operation (phase alignment, then
        decode) *unitary*: per Doppler bin it only rotates the channel vector. So the
        power summed over channels -- what CFAR and the range/velocity interpolation
        use -- is exactly the power before decoding, noise stays white with the same
        variance per channel, and the mixing cannot bias range or velocity; it only
        sorts the energy into the right virtual channels for the angle stage.
        """
        if self.n_tx == 1:
            return rd_cube
        n_rx = self.n_receivers
        nt = self.n_tx
        x = rd_cube.reshape(nt, n_rx, *rd_cube.shape[1:])
        qs = np.arange(nt)
        ph = np.exp(1j * 4 * np.pi * np.outer(qs, velocity_axis) * self.slot_period / self.wavelength)  # (q, dop)
        x = x * ph[:, None, :, None]
        dec = np.einsum("mq,qrdn->mrdn", self.outer_code, x) / np.sqrt(nt)
        return dec.reshape(rd_cube.shape)

    # ---- range processing -----------------------------------------------------------------------
    def _spectral_window(self, window) -> np.ndarray:
        """Taper across the correlation spectrum, in FFT order (centred on zero frequency)."""
        from ..processing import get_window

        return np.fft.ifftshift(get_window(window, self.code_length))

    def range_compress(self, raw, window="hann", n_fft=None):
        """Circular correlation of each code repetition with the code, tapered across
        frequency, summed over the ``accumulate`` repetitions of a period.

        Why a taper *across frequency*: a real receiver is band-limited, so an echo
        that arrives between two chip instants is a band-limited (sinc-interpolated)
        shift of the code. Correlating it with a perfect code gives
        ``L * periodic_sinc(n - d)`` (a Dirichlet kernel): at half a chip off-grid
        its tails are only -14 dB down beyond +/-2 bins, and CFAR reports them as
        targets. The correlation is a product of spectra, ``X(f) conj(C(f))``, and
        for a perfect code |C(f)| is flat, so multiplying by a window W(f) turns the
        Dirichlet kernel into a *windowed* one: with Hann (the default) the tails
        fall to -31 dB at half a chip and -39 dB at a quarter chip, while an on-grid
        echo still shows no sidelobes. The price is the window's SNR loss
        (1.76 dB for Hann, included in :meth:`compression_gain`) and a main lobe
        twice as wide. ``window='rect'`` is the plain matched filter.

        ``n_fft > L`` zero-pads the spectrum: a band-limited interpolation of the
        range profile (finer bins, same resolution; see :meth:`range_axis`).
        """
        L = self.code_length
        n_out = int(n_fft or L)
        if n_out < L:
            raise ValueError("n_fft must be >= code length")
        x = np.asarray(raw)
        x = x.reshape(*x.shape[:-1], self.accumulate, L)
        spec = np.fft.fft(x, axis=-1) * (np.conj(np.fft.fft(np.asarray(self.code))) * self._spectral_window(window))
        if n_out > L:
            h = (L + 1) // 2  # non-negative frequencies first, negative ones at the end
            pad = np.zeros(spec.shape[:-1] + (n_out,), complex)
            pad[..., :h] = spec[..., :h]
            pad[..., n_out - (L - h) :] = spec[..., h:]
            spec = pad
        y = np.fft.ifft(spec, axis=-1) * (n_out / L)
        return y[..., int(self.uses_prefix) :, :].sum(axis=-2)

    def range_axis(self, n_fft=None):
        n_out = int(n_fft or self.code_length)
        return np.arange(n_out) * (self.code_length / n_out) * C / (2 * self.chip_rate)

    def velocity_axis(self, n_fft=None):
        """Ascending radial velocity per Doppler bin; one Doppler sample per group of n_tx periods."""
        return super().velocity_axis(n_fft)

    @property
    def range_resolution(self) -> float:
        return C / (2 * self.chip_rate)

    @property
    def max_range(self) -> float:
        return C * self.code_period / 2

    @property
    def noise_bandwidth(self) -> float:
        return self.chip_rate

    def compression_gain(self, window="hann") -> float:
        """Peak-SNR gain of :meth:`range_compress` for a unit echo on a chip.

        Output peak ``(1/L) sum_k W_k |C_k|^2``; output noise variance (unit white
        input) ``(1/L) sum_k W_k^2 |C_k|^2``; so the gain per repetition is
        ``(sum W |C|^2)^2 / (L sum W^2 |C|^2)`` -- L for no taper, ``L / window_loss``
        for a flat-spectrum (perfect) code -- times the repetitions summed.
        """
        c2 = np.abs(np.fft.fft(np.asarray(self.code))) ** 2
        w = self._spectral_window(window)
        return float(self.n_accumulated * np.sum(w * c2) ** 2 / (self.code_length * np.sum(w**2 * c2)))

    def _summary_rows(self):
        return [
            ("Code length", f"{self.code_length} chips"),
            ("Chip rate", f"{self.chip_rate / 1e6:.1f} Mchip/s"),
            ("Repetitions per period", f"{self.accumulate}"),
            ("Transmitters", f"{self.n_tx} (Hadamard code division)"),
            ("Virtual channels", f"{self.n_virtual}"),
        ]
