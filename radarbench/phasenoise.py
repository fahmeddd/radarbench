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

import copy
from dataclasses import dataclass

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
        """Add the noise to a clean recording made with :func:`longer_twin` of the FMCW or TDM-MIMO radar ``wf``.

        Returns a complex recording of shape ``wf.raw_shape``. The delay of each part of the echo is read from its
        beat frequency, so this works for targets, clutter and 3-D shapes alike. To read it without leakage, the
        recording reaches past both ends of the real one and is faded out there: a tone between two frequency bins
        then stays within a few bins, and over the real samples, where the fade is flat, those few add up exactly.
        Parts more than 100 dB under the strongest are left as they are.
        """
        from .simulate import _fmcw_base, sample_times

        base = _fmcw_base(wf)
        rng = np.random.default_rng(rng)
        t = sample_times(wf)[0]
        fs, n = base.sample_rate, cube.shape[-1]
        inside = _guard(base) * _TWIN + np.arange(base.n_samples) * _TWIN  # the real samples in the longer recording
        fade = np.ones(n)
        k = _guard(base) * _TWIN
        fade[:k] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(k) + 0.5) / k)
        fade[-k:] = fade[:k][::-1]
        spec = np.fft.fft(cube * fade, axis=-1)
        beat = np.fft.fftfreq(n, 1 / (fs * _TWIN))
        power = np.max(np.abs(spec) ** 2, axis=(0, 1))
        use = np.flatnonzero(power > 1e-10 * power.max())
        clean = cube[..., inside]
        if not len(use):
            return clean
        tau = beat[use] / base.slope
        start = t.min() - max(tau.max(), 0.0) - 2 / fs
        fine = fs * _FINER
        p = self.wander(int(np.ceil((t.max() - min(tau.min(), 0.0) - start) * fine)) + 4, fine, rng, highest=fs / 2)
        read = lambda when: np.interp((when - start) * fine, np.arange(len(p)), p)  # noqa: E731
        tone = np.exp(2j * np.pi * np.outer(inside, use) / n) / n
        out = clean.astype(complex)
        for row in range(cube.shape[1]):
            change = np.exp(1j * (read(t[row])[:, None] - read(t[row][:, None] - tau[None]))) - 1
            out[:, row] += spec[:, row][:, use] @ (tone * change).T
        return out


_TWIN = 2  # the longer recording is sampled this many times faster, so that negative beat tones stay apart from far ones


def _guard(base) -> int:
    """Samples added before and after each chirp."""
    return max(16, base.n_samples // 2)


def longer_twin(wf):
    """The same radar with complex sampling, recording from before each chirp's first sample until after its last."""
    if hasattr(wf, "base"):
        new = copy.copy(wf)
        object.__setattr__(new, "base", longer_twin(wf.base))
        return new
    guard = _guard(wf)

    class Longer(type(wf)):
        max_range = property(lambda self: wf.max_range)
        range_resolution = property(lambda self: wf.range_resolution)
        recorded_cell = wf.range_resolution * wf.n_samples / (wf.n_samples + 2 * guard)
        noise_bandwidth = property(lambda self: wf.noise_bandwidth)
        centre_frequency = property(lambda self: wf.centre_frequency)

        def fast_time(self):
            return np.arange(self.n_samples) / self.sample_rate - guard / wf.sample_rate

    new = copy.copy(wf)
    changes = dict(complex_adc=True, sample_rate=wf.sample_rate * _TWIN, n_samples=(wf.n_samples + 2 * guard) * _TWIN)
    for name, value in changes.items():
        object.__setattr__(new, name, value)
    object.__setattr__(new, "__class__", Longer)
    return new
