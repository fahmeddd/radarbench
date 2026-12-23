"""TDM-MIMO: several transmitters taking turns, forming a larger *virtual* array.

First principles
----------------
The phase an element sees depends on the total path: transmitter -> target ->
receiver. For a far target at azimuth az, moving a transmitter by ``p_t`` changes
the path by ``p_t sin(az)``, exactly as moving a receiver by the same amount
does. So the pair (transmitter t, receiver r) behaves like a single receiver at
``p_t + p_r`` with a transmitter at the origin. With N_tx transmitters spaced by
``N_rx * d``, the N_tx x N_rx pairs form a uniform **virtual array** of
N_tx * N_rx elements: e.g. 3 TX x 4 RX -> 12 virtual channels, 3x finer angle
resolution from only 7 physical antennas. This is how automotive 77 GHz radars
get their angular resolution.

TDM (time-division multiplexing): the transmitters fire on alternate chirps
(TX0, TX1, TX2, TX0, ...). Two consequences:

* Each transmitter repeats every ``N_tx`` chirps, so the effective repetition
  interval is ``N_tx * Tc``: max unambiguous velocity drops by N_tx.
* Transmitter t's chirps are ``t * Tc`` later than TX0's. A moving target's
  phase advances during that delay, adding ``-4 pi v t Tc / lambda`` to the
  virtual channels of TX t. That looks like an angle error unless removed, so
  :meth:`TDMMIMO.compensate_doppler` undoes it per Doppler bin (the velocity of
  each bin is known after the Doppler FFT).

Raw data comes in *physical* shape ``(n_rx_physical, n_chirps_total, n_samples)``;
:meth:`TDMMIMO.to_virtual` regroups it into the virtual cube
``(n_tx * n_rx, n_chirps_total / n_tx, n_samples)`` the rest of the library uses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .base import C, Waveform
from .fmcw import FMCW


@dataclass(frozen=True)
class TDMMIMO(Waveform):
    """Time-division MIMO built on an FMCW waveform.

    Parameters
    ----------
    base : FMCW
        The chirp, with ``n_chirps`` = total chirps (all transmitters) and
        ``n_rx`` / ``rx_positions`` describing the *physical* receivers.
    tx_positions : tuple of (h, v)
        Transmitter positions in metres. Default: ``n_tx`` transmitters spaced
        ``n_rx * lambda / 2`` horizontally, which gives a gap-free virtual ULA.
    n_tx : int
        Number of transmitters (used when ``tx_positions`` is None).
    """

    base: FMCW
    n_tx: int = 2
    tx_positions: tuple | None = None
    family = "TDM-MIMO FMCW"

    def __post_init__(self):
        if self.tx_positions is not None:
            object.__setattr__(self, "n_tx", len(self.tx_positions))
        if self.base.n_chirps % self.n_tx:
            raise ValueError("base.n_chirps must be a multiple of the number of transmitters")

    # ---- geometry ------------------------------------------------------------
    @property
    def tx_pos(self) -> np.ndarray:
        if self.tx_positions is not None:
            return np.asarray(self.tx_positions, dtype=float).reshape(-1, 2)
        rx = self.base.positions
        step = np.ptp(rx[:, 0]) + self.base.element_spacing  # one physical aperture
        return np.column_stack([np.arange(self.n_tx) * step, np.zeros(self.n_tx)])

    @property
    def positions(self) -> np.ndarray:
        """Virtual element positions, index = tx * n_rx_physical + rx."""
        rx = self.base.positions
        return (self.tx_pos[:, None, :] + rx[None, :, :]).reshape(-1, 2)

    @property
    def n_rx(self) -> int:  # number of virtual channels
        return self.n_tx * self.base.n_rx

    @property
    def rx_spacing(self):
        return None

    @property
    def rx_positions(self):
        return tuple(map(tuple, self.positions))

    @property
    def element_spacing(self) -> float:
        d = self._min_step(self.positions[:, 0])
        return d if np.isfinite(d) else self.base.element_spacing

    # ---- delegated waveform properties ---------------------------------------
    @property
    def fc(self):
        return self.base.fc

    @property
    def centre_frequency(self):
        """Centre of the base chirp's sampled sweep (see ``FMCW.centre_frequency``)."""
        return self.base.centre_frequency

    @property
    def wavelength(self):
        """Wavelength at the centre of the sampled sweep, used for velocity, angle and
        the TDM phase compensation: the extra delay of transmitter t's chirp shifts the
        echo phase by 2*pi*f*(2 v t Tc / c) at every swept frequency f, and the range FFT
        averages that over the sampled sweep, i.e. evaluates it at its centre."""
        return self.base.wavelength

    @property
    def complex_adc(self):
        return self.base.complex_adc

    @property
    def default_range_window(self):
        return self.base.default_range_window

    @property
    def n_pulses(self) -> int:
        return self.base.n_chirps // self.n_tx

    @property
    def pri(self) -> float:
        return self.base.pri * self.n_tx

    def fast_time(self):
        return self.base.fast_time()

    def echo(self, tau, t_fast, pulse_index):
        return self.base.echo(tau, t_fast, pulse_index)

    def range_compress(self, raw, window="hann", n_fft=None):
        return self.base.range_compress(raw, window, n_fft)

    def range_axis(self, n_fft=None):
        return self.base.range_axis(n_fft)

    @property
    def range_resolution(self):
        return self.base.range_resolution

    @property
    def max_range(self):
        return self.base.max_range

    @property
    def noise_bandwidth(self):
        return self.base.noise_bandwidth

    def compression_gain(self, window="hann"):
        return self.base.compression_gain(window)

    @property
    def raw_shape(self):
        """Physical shape of recorded data."""
        return (self.base.n_rx, self.base.n_chirps, self.base.n_samples)

    def _summary_rows(self):
        return [
            ("Transmitters", f"{self.n_tx} (TDM)"),
            ("Physical receivers", f"{self.base.n_rx}"),
            ("Virtual channels", f"{self.n_rx}"),
        ] + self.base._summary_rows()

    # ---- MIMO-specific processing ----------------------------------------------
    def to_virtual(self, raw: np.ndarray) -> np.ndarray:
        """Physical ``(n_rx, n_tx*M, n_fast)`` -> virtual ``(n_tx*n_rx, M, n_fast)``."""
        n_rx, total, n_fast = raw.shape
        m = total // self.n_tx
        x = raw.reshape(n_rx, m, self.n_tx, n_fast)  # chirp index = pulse * n_tx + tx
        return x.transpose(2, 0, 1, 3).reshape(self.n_tx * n_rx, m, n_fast)

    def compensate_doppler(self, rd_cube: np.ndarray, velocity_axis: np.ndarray) -> np.ndarray:
        """Remove the motion-induced phase between transmitter slots (per Doppler bin)."""
        t_idx = np.repeat(np.arange(self.n_tx), self.base.n_rx)  # tx index of each virtual channel
        phase = 4 * np.pi * velocity_axis[None, :] * (t_idx[:, None] * self.base.pri) / self.wavelength
        return rd_cube * np.exp(1j * phase)[:, :, None]

    # ---- simulation ------------------------------------------------------------
    def simulate(self, targets, snr_linear, t0: float, noise: bool, rng) -> np.ndarray:
        """Physical raw data. ``snr_linear`` gives per-target per-sample SNR."""
        b = self.base
        t_fast = b.fast_time()
        m = np.arange(b.n_chirps)
        # Stored chirp m was recorded at time m*Tc, or (N-1-m)*Tc when the reader stored the
        # chirps backwards (base.chirps_reversed). tx_positions then already list the
        # transmitters in the stored order, so stored chirp m still uses tx_pos[m % n_tx].
        rec = m[::-1] if b.chirps_reversed else m
        t = (rec * b.pri)[:, None] + t_fast[None, :]
        tx_of = m % self.n_tx
        rx = b.positions
        txp = self.tx_pos
        sig = np.zeros(self.raw_shape, dtype=complex)
        for tgt, snr in zip(targets, snr_linear):
            amp = math.sqrt(snr) if b.complex_adc else math.sqrt(2 * snr)
            tau0 = 2 * (tgt.range + tgt.velocity * t) / C
            az, el = math.radians(tgt.angle_deg), math.radians(tgt.elevation_deg)
            u = np.array([math.sin(az) * math.cos(el), math.sin(el)])
            tx_path = (txp @ u)[tx_of][:, None] / C  # per chirp
            for r in range(b.n_rx):
                sig[r] += amp * b.echo(tau0 - tx_path - (rx[r] @ u) / C, t_fast, m)
        if b.complex_adc:
            if noise:
                sig = sig + (rng.standard_normal(sig.shape) + 1j * rng.standard_normal(sig.shape)) / math.sqrt(2)
            return sig
        out = sig.real
        return out + rng.standard_normal(out.shape) if noise else out
