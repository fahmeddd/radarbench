"""Phase noise: the small, random wander of the radar's own oscillator.

First principles
----------------
A radar compares the echo with the wave it is sending *now*. If the oscillator's phase wandered by ``p(t)`` in the
meantime, the beat signal is multiplied by ``exp(j [p(t) - p(t - tau)])``, with ``tau`` the echo's travel time.

* The wander turns part of a strong echo into a skirt of noise around it, in range and in velocity. A weak
  object near a strong one can drown in that skirt.
* For near objects ``p(t)`` and ``p(t - tau)`` are almost the same and cancel. This *range correlation* lowers the
  noise at offset ``f`` by ``4 sin^2(pi f tau)``, which is why leakage from the transmitter does not blind a radar.

The noise is given the way data sheets do: a table of offsets from the carrier (Hz) and levels (dBc/Hz, the
noise power in 1 Hz on one side, relative to the carrier).

    pn = PhaseNoise(offsets_hz=(1e4, 1e5, 1e6, 1e7), dbc_per_hz=(-75, -90, -95, -115))
    raw = rb.simulate_frame(radar, targets, hardware=hw, phase_noise=pn)
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

_FINER = 4  # the wander is drawn this many times finer than the ADC samples, so that it can be read between them


@dataclass
class PhaseNoise:
    """Single-sideband phase noise of the oscillator shared by the transmitter and all receivers.

    Between the offsets given, levels follow straight lines on a log-frequency scale; outside them they stay level.
    """

    offsets_hz: tuple
    dbc_per_hz: tuple

    def __post_init__(self):
        f, p = np.asarray(self.offsets_hz, float), np.asarray(self.dbc_per_hz, float)
        if f.shape != p.shape or f.ndim != 1 or not len(f) or np.any(f <= 0) or np.any(np.diff(f) <= 0):
            raise ValueError("give rising, positive offsets in Hz and one level in dBc/Hz for each")

    def level(self, f) -> np.ndarray:
        """dBc/Hz at offset ``f``."""
        return np.interp(np.log10(np.maximum(np.abs(f), 1e-3)), np.log10(self.offsets_hz), self.dbc_per_hz)

    def wander(self, n: int, sample_rate: float, rng, highest: float = np.inf) -> np.ndarray:
        """``n`` samples of the phase ``p(t)``, radians, without anything faster than ``highest`` Hz."""
        f = np.fft.rfftfreq(n, 1 / sample_rate)
        # L rad^2/Hz on each side of the carrier
        amp = np.sqrt(10 ** (self.level(f) / 10) * sample_rate * n / 2)
        z = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * amp
        z[0] = 0.0
        z[f > highest] = 0.0
        return np.fft.irfft(z, n)

    def apply(self, wf, cube, rng) -> np.ndarray:
        """Add the noise to a clean *complex* FMCW or TDM-MIMO recording of shape ``wf.raw_shape``.

        The delay of each part of the echo is read from its beat frequency, so this works for targets, clutter
        and 3-D shapes alike. Beat frequencies more than 80 dB under the strongest are left as they are.
        """
        from .simulate import _fmcw_base, sample_times

        base = _fmcw_base(wf)
        if base is None:
            raise ValueError("phase noise is available for FMCW and TDM-MIMO radars")
        rng = np.random.default_rng(rng)
        t = sample_times(wf)[0]
        fs, n = base.sample_rate, cube.shape[-1]
        spec = np.fft.fft(cube, axis=-1)
        beat = np.fft.fftfreq(n, 1 / fs) % fs
        power = np.max(np.abs(spec) ** 2, axis=(0, 1))
        use = np.flatnonzero(power > 1e-8 * power.max())
        if not len(use):
            return cube
        tau = beat[use] / base.slope
        start = t.min() - tau.max() - 2 / fs
        fine = fs * _FINER
        p = self.wander(int(np.ceil((t.max() - start) * fine)) + 4, fine, rng, highest=fs / 2)
        read = lambda when: np.interp((when - start) * fine, np.arange(len(p)), p)  # noqa: E731
        tone = np.exp(2j * np.pi * np.outer(np.arange(n), use) / n) / n
        out = cube.astype(complex)
        for row in range(cube.shape[1]):
            change = np.exp(1j * (read(t[row])[:, None] - read(t[row][:, None] - tau[None]))) - 1
            out[:, row] += spec[:, row][:, use] @ (tone * change).T
        return out


def complex_twin(wf):
    """The same radar with complex sampling."""
    if hasattr(wf, "base"):
        return replace(wf, base=replace(wf.base, complex_adc=True))
    return replace(wf, complex_adc=True)
