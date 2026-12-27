"""Doppler-division MIMO (DDM): all transmitters at once, told apart by their Doppler.

First principles
----------------
Several transmitters give a radar more antenna positions, if the receivers can tell whose echo they hear. TDM lets
them take turns, which wastes power and time. DDM lets all send every chirp, but transmitter ``m`` turns its
phase by ``2 pi m / S`` from one chirp to the next. To the receiver that looks like extra speed, so the echoes of
transmitter ``m`` land ``m / S`` of the way across the Doppler spectrum. Undoing one transmitter's turning and
keeping only the middle ``1 / S`` of the spectrum leaves that transmitter alone.

The price: true speeds must fit in one slot, ``|v| < v_max / S``; beyond that they fold to another speed, often of
the other sign. The slot has hard edges, so close to its limit (beyond about 0.9 of it) part of the echo is cut off, and speed and
angle suffer. All transmitters together give ``n_tx`` times the signal power per chirp of one alone.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import numpy as np

from .fmcw import FMCW


@dataclass
class DDMMIMO:
    """An FMCW radar whose ``n_tx`` transmitters all send every chirp with their own steady phase turn.

    base : the FMCW radar with its receive antennas. ``tx_positions`` as for :class:`~radarbench.TDMMIMO`: by default the
        transmitters are spaced so that the virtual array has no gaps.
    slots : number of Doppler slots ``S`` (default ``n_tx``); ``base.n_chirps`` must be a multiple of it.
    """

    base: FMCW
    n_tx: int = 2
    tx_positions: tuple | None = None
    slots: int | None = None
    family = "DDM-MIMO FMCW"

    def __post_init__(self):
        self.slots = self.n_tx if self.slots is None else self.slots
        if self.slots < self.n_tx or self.base.n_chirps % self.slots:
            raise ValueError("slots must be at least n_tx, and n_chirps a multiple of slots")

    @property
    def tx_pos(self) -> np.ndarray:
        if self.tx_positions is not None:
            p = np.asarray(self.tx_positions, dtype=float).reshape(-1, 2)
            if len(p) != self.n_tx:
                raise ValueError("tx_positions must have n_tx rows")
            return p
        step = self.base.n_rx * self.base.element_spacing
        return np.array([(m * step, 0.0) for m in range(self.n_tx)])

    @property
    def raw_shape(self) -> tuple[int, int, int]:
        return self.base.raw_shape

    @property
    def max_velocity(self) -> float:
        return self.base.max_velocity / self.slots

    def _virtual(self, **changes) -> FMCW:
        p = (self.base.positions[None] + self.tx_pos[:, None]).reshape(-1, 2)
        return replace(self.base, n_rx=len(p), rx_positions=tuple(map(tuple, p)), rx_spacing=None, **changes)

    @property
    def codes(self) -> np.ndarray:
        """Transmitter phase factors, ``(n_tx, n_chirps)``."""
        return np.exp(2j * np.pi * np.outer(np.arange(self.n_tx), np.arange(self.base.n_chirps)) / self.slots)

    def simulate_frame(self, targets, hardware=None, noise=True, rng=None, **k) -> np.ndarray:
        """Like :func:`radarbench.simulate_frame`: every receiver hears all transmitters added up."""
        from ..simulate import _add_noise, simulate_frame

        rng = np.random.default_rng(rng)
        t_mid = k.get("t0", 0.0) + self.base.dwell_time / 2
        for v in (tg.at(t_mid).velocity for tg in targets if k.get("platform") is None):
            if abs(v) > self.max_velocity:
                warnings.warn(
                    f"target velocity {v:.2f} m/s is beyond the limit of +/-{self.max_velocity:.2f} m/s that "
                    f"{self.slots} Doppler slots leave, and will appear at another speed",
                    UserWarning,
                    stacklevel=3,
                )
        base = self.base

        class Virtual(type(base)):  # drawn as complex, but with the noise that the radar's own sampling lets in
            noise_bandwidth = property(lambda _: base.noise_bandwidth)

        virtual = self._virtual(complex_adc=True)
        object.__setattr__(virtual, "__class__", Virtual)
        each = simulate_frame(virtual, targets, hardware, noise=False, rng=rng, **k)
        each = each.reshape(self.n_tx, self.base.n_rx, *each.shape[1:])
        out = np.einsum("mrpf,mp->rpf", each, self.codes)
        if not self.base.complex_adc:
            out = out.real * np.sqrt(2)
        return _add_noise(out, self.base, rng, self.base.complex_adc) if noise else out

    def decode(self, raw) -> tuple[np.ndarray, FMCW]:
        """Separate the transmitters: ``(cube, radar)``, a recording of a plain FMCW radar that has the whole
        virtual array and ``n_chirps / slots`` chirps, ready for :class:`~radarbench.RadarPipeline`."""
        raw = np.asarray(raw)
        if raw.shape != self.raw_shape:
            raise ValueError(f"expected a recording of shape {self.raw_shape}, got {raw.shape}")
        same = {}
        if not self.base.complex_adc:
            # A real recording holds each tone twice, as +f and -f. The + half alone is a complex recording with half the
            # samples at half the rate: the same ranges, and noise of the same size.
            whole, half = raw.shape[-1], raw.shape[-1] // 2
            raw = np.fft.ifft(np.fft.fft(raw, axis=-1)[..., :half], axis=-1) * (half / whole) * np.sqrt(2)
            same = dict(n_samples=half, sample_rate=self.base.sample_rate * half / whole)
        n, s = self.base.n_chirps, self.slots
        keep = n // s
        cubes = []
        for code in self.codes:
            d = np.fft.fft(raw * np.conj(code)[None, :, None], axis=1)
            d = np.roll(d, keep // 2, axis=1)[:, :keep]  # the middle slot
            # fewer chirps, each the average of ``slots``: scale so that the noise keeps its size
            cubes.append(np.fft.ifft(np.roll(d, -(keep // 2), axis=1), axis=1) / np.sqrt(s))
        b = self._virtual(n_chirps=keep, idle_time=s * self.base.pri - self.base.chirp_duration, complex_adc=True, **same)
        return np.concatenate(cubes), b
