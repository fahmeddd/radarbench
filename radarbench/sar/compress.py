"""Turning each recorded pulse/chirp into something an image former can use.

First principles
----------------
Every image former starts from the same physical fact: an echo from a point at
distance R arrives with delay ``tau = 2R/c`` and, at frequency f, with phase
``-2 pi f tau = -2 k R`` where ``k = 2 pi f / c`` is the wavenumber. There are two
equivalent ways to hold that information, and different algorithms prefer
different ones:

1. **Range profiles** (time domain): compress each pulse in range with the
   waveform's own method (FFT of the beat tone for FMCW, matched filter for
   pulsed) so the echo becomes a sharp peak at R carrying phase ``-2 pi fc tau``.
   Backprojection reads these profiles at the exact range of every pixel, so it
   needs them finely sampled: :func:`range_profiles` upsamples by zero-padding,
   which is exact band-limited (sinc) interpolation.

2. **Wavenumber samples** (frequency domain): one complex number per frequency
   in the sweep, ``exp(-j 2 k R)``. Omega-k and polar-format work here because
   a straight or circular aperture turns the 2-D set of (position, k) samples
   into a 2-D Fourier transform of the scene. :func:`wavenumber_data` produces it:

   * **FMCW**: after dechirp, ADC sample n was taken while the transmitter sat at
     frequency ``fc + S t_n``, so the samples *already are* frequency samples
     (that is why FMCW and stepped-frequency radar are cousins). One correction
     is needed: the dechirped phase carries an extra ``+pi S tau^2`` term, the
     residual video phase (RVP). It is removed by "deskew" (Carrara et al.,
     app. C): FFT, multiply by ``exp(-j pi f^2 / S)``, inverse FFT.
   * **Pulsed**: the spectrum of the matched-filter output at baseband frequency
     f is ``|P(f)|^2 exp(-j 2 pi (fc + f) tau)``; keep the band the pulse occupies.
"""

from __future__ import annotations

import numpy as np

from ..processing import get_window
from ..waveforms.base import C


def is_fmcw(wf) -> bool:
    """True for a dechirp-on-receive (FMCW) waveform: it has a ``slope`` (Hz/s)."""
    return hasattr(wf, "slope") and hasattr(wf, "sample_rate") and hasattr(wf, "n_samples")


def bandwidth(wf) -> float:
    """Bandwidth that sets range resolution, Hz (the *sampled* sweep for FMCW)."""
    if is_fmcw(wf):
        return float(wf.sampled_bandwidth)
    pulse = getattr(wf, "pulse", None)
    if pulse is not None:
        return float(min(pulse.bandwidth, wf.sample_rate))
    return float(C / (2 * wf.range_resolution))


def centre_wavelength(wf) -> float:
    """Wavelength at the centre of the band actually used, m: this sets cross-range resolution."""
    return float(wf.wavelength)


def phase_reference(wf, tau: np.ndarray) -> np.ndarray:
    """Phase (rad) that the range-compressed echo at its *exact* delay ``tau`` carries, with a
    minus sign removed: backprojection multiplies by ``exp(+j * phase_reference)``.

    FMCW: ``2 pi (fc tau - S tau^2 / 2)``, where fc is the frequency at the first ADC
    sample (the FFT's time origin) and the second term is the residual video phase.
    Pulsed and other waveforms: ``2 pi fc tau``.
    """
    if is_fmcw(wf):
        return 2 * np.pi * (wf.fc * tau - 0.5 * wf.slope * tau * tau)
    return 2 * np.pi * wf.fc * tau


def range_profiles(raw: np.ndarray, wf, window="hann", upsample: int = 8):
    """Range-compress every row of ``raw (n_pulses, n_fast)`` and interpolate ``upsample`` x finer.

    Returns ``(profiles, r_axis)``: complex ``(n_pulses, n_r)`` in the canonical phase
    convention and the uniformly spaced range of every bin, m.
    """
    raw = np.atleast_2d(raw)
    upsample = max(1, int(upsample))
    if is_fmcw(wf):
        n_fft = upsample * raw.shape[-1]
        return wf.range_compress(raw, window, n_fft), wf.range_axis(n_fft)
    rc = wf.range_compress(raw, window)
    r = wf.range_axis()
    if upsample == 1:
        return rc, r
    n = rc.shape[-1]
    spec = np.fft.fft(rc, axis=-1)
    big = np.zeros(rc.shape[:-1] + (n * upsample,), dtype=complex)
    h = n // 2
    big[..., :h] = spec[..., :h]
    big[..., -(n - h) :] = spec[..., h:]
    rc_up = np.fft.ifft(big, axis=-1) * upsample
    dr = r[1] - r[0] if len(r) > 1 else 1.0
    return rc_up, r[0] + np.arange(n * upsample) * dr / upsample


def analytic(raw: np.ndarray) -> np.ndarray:
    """Analytic (one-sided) version of a real signal along the last axis.

    A real ADC records ``cos(phi) = (e^{j phi} + e^{-j phi}) / 2``; keeping only the
    positive-frequency half (doubled) leaves ``e^{j phi}``, the complex signal an
    I/Q receiver would have recorded. This is the 'Hilbert transform' step of the
    MIT coffee-can SAR processing.
    """
    raw = np.asarray(raw)
    if np.iscomplexobj(raw):
        return raw
    n = raw.shape[-1]
    spec = np.fft.fft(raw, axis=-1)
    h = np.zeros(n)
    h[0] = 1.0
    if n % 2 == 0:
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[1 : (n + 1) // 2] = 2.0
    return np.fft.ifft(spec * h, axis=-1)


def wavenumber_data(raw: np.ndarray, wf, window="hann", deskew: bool = True):
    """Wavenumber-domain samples ``D (n_pulses, n_k)`` with ``D ~ exp(-j 2 k R)``, and ``k (n_k,)`` rad/m.

    ``window`` tapers across the band (the same job the range window does for
    backprojection: lower range sidelobes for slightly wider peaks).
    """
    raw = np.atleast_2d(raw)
    if is_fmcw(wf):
        s = np.conj(analytic(raw))  # canonical sign; real ADC data made one-sided first
        n = s.shape[-1]
        if deskew:
            f = np.fft.fftfreq(n, 1 / wf.sample_rate)
            s = np.fft.ifft(np.fft.fft(s, axis=-1) * np.exp(-1j * np.pi * f * f / wf.slope), axis=-1)
        t = np.arange(n) / wf.sample_rate
        k = 2 * np.pi * (wf.fc + wf.slope * t) / C
        return s * get_window(window, n)[None, :], k
    pulse = getattr(wf, "pulse", None)
    if pulse is None:
        raise ValueError(f"{type(wf).__name__} does not measure range, so it cannot form a SAR image")
    rc = wf.range_compress(raw, "rect")
    n = rc.shape[-1]
    spec = np.fft.fftshift(np.fft.fft(rc, axis=-1), axes=-1)
    f = np.fft.fftshift(np.fft.fftfreq(n, 1 / wf.sample_rate))
    b = bandwidth(wf)
    keep = np.abs(f) <= b / 2
    k = 2 * np.pi * (wf.fc + f[keep]) / C
    return spec[..., keep] * get_window(window, int(keep.sum()))[None, :], k


def sinc_interp(values: np.ndarray, u: np.ndarray, taps: int = 8) -> np.ndarray:
    """Band-limited interpolation of uniformly sampled ``values`` (last axis) at fractional
    indices ``u`` (same leading shape as values, any trailing length). Zero outside.

    A windowed sinc with ``taps`` points (Hann-tapered so the kernel ends smoothly):
    the textbook interpolator for Stolt and polar-format resampling (Cumming &
    Wong, ch. 2), accurate to roughly -40 dB for oversampled data.
    """
    n = values.shape[-1]
    i0 = np.floor(u).astype(int)
    out = np.zeros(u.shape, dtype=complex)
    half = taps // 2
    for j in range(-half + 1, half + 1):
        idx = i0 + j
        d = u - idx
        w = np.sinc(d) * np.where(np.abs(d) < half, 0.5 * (1 + np.cos(np.pi * d / half)), 0.0)
        ok = (idx >= 0) & (idx < n)
        vals = np.take_along_axis(values, np.clip(idx, 0, n - 1), axis=-1)
        out += np.where(ok, w * vals, 0)
    return out
