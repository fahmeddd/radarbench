"""Vital signs (breathing and heart rate) from the phase of a radar echo.

First principles
----------------
**Why the phase moves when the chest moves.** A radar echo comes back after a
round trip of ``2 R``. Its phase is the number of wavelengths in that trip,
times 2 pi:

    phi = -2 pi (2 R) / lambda = -4 pi R / lambda            (canonical sign)

If the chest moves by a small displacement ``d`` (R -> R + d), the phase moves by

    delta_phi = -4 pi d / lambda     <=>     d = -lambda / (4 pi) * delta_phi

At 24 GHz (lambda = 12.4 mm) one millimetre of chest motion turns the phase by
4 pi x 1 / 12.4 = 1.01 rad, almost 58 degrees. Breathing (a few mm) sweeps the
phase through whole turns; a heartbeat (0.1-0.5 mm on the chest wall) still
moves it by 6-30 degrees, far more than the noise of a decent radar. That is
why a 24 GHz radar sees sub-millimetre motion: it does not resolve the chest
in *range* (that would need tens of GHz of bandwidth), it measures the *phase*
of the one echo it gets, which changes with motion a few hundred times smaller
than its range resolution.

**The processing chain** (each step is a textbook method):

1. *I/Q conditioning.* The I and Q samples of a moving reflector trace a
   circle in the I/Q plane (radius = echo amplitude, angle = phase). Real
   receivers add a DC offset (leakage and every static reflector in the room
   add a constant phasor) and an I/Q imbalance (Q channel slightly bigger or
   smaller than I, and not exactly 90 degrees apart), which turns the circle
   into a shifted ellipse. Fitting a circle (Kasa algebraic fit refined by
   Gauss-Newton) or an ellipse (direct least-squares conic fit, Fitzgibbon,
   Pilu and Fisher 1999, in the numerically stable form of Halir and Flusser
   1998) and undoing it puts the trace back on a circle centred at the origin.
   Without it, the arctangent below measures the angle seen from the wrong
   centre and the displacement comes out distorted (wrong amplitude, harmonics).
2. *Arctangent demodulation.* ``phi = atan2(Q, I)``, then unwrap (add or
   subtract 2 pi whenever it jumps by more than pi between samples), then
   ``d = -lambda / (4 pi) * phi``. This is exact for any size of motion, unlike
   the small-angle approximation of single-channel radars.
3. *FMCW.* An FMCW radar first splits the echoes by range (range FFT). The
   chest's range bin is the one whose complex value changes the most in the
   vital-sign band (static walls are strong but do not move); its value from
   chirp to chirp is then exactly the CW I/Q signal of steps 1-2.
4. *Band separation.* Breathing lives at 0.1-0.6 Hz (6-36 breaths/min), the
   heartbeat at 0.7-3 Hz (42-180 beats/min). A zero-phase band-pass (Butterworth
   with SciPy, or the same magnitude response applied in the frequency domain
   without it) separates them. The I/Q samples are first averaged down to
   about 100 Hz, which lowers the noise before the arctangent.
5. *Why heartbeats hide under breathing harmonics, and the fix.* Breathing is
   not a pure sine (breathing in is quicker than breathing out), so its
   spectrum has harmonics at 2 f_b, 3 f_b, ... With a breathing motion 10-50
   times larger than the heartbeat, the 3rd-5th harmonics (0.75-1.25 Hz at 15
   breaths/min) can be stronger than the heartbeat and sit in the heart band.
   Skipping every peak near a multiple of f_b (the naive fix, still available
   as ``harmonics="reject"``) throws real heartbeats away too, because heart
   rates of 3-5 x the breathing rate are normal. Instead the breathing
   harmonics are *subtracted* (:func:`remove_breathing_harmonics`): breathing
   is a function of its own phase, so ``cos(k theta), sin(k theta)`` fitted by
   least squares models all its harmonics, and the heartbeat, not locked to
   that phase, is left behind.
6. *Rates.* The spectral peak in the heart band scored by harmonic summation
   ``P(f) + P(2f) + P(3f)`` (a heartbeat pulse has harmonics; a fundamental
   collects them, its own 2nd harmonic does not, so f beats 2f even when the 2f
   peak is taller), refined by parabolic interpolation; an autocorrelation
   estimate as a cross-check; and a short-time tracker (sliding windows, a few
   candidate peaks per window, the smoothest path through them chosen by
   dynamic programming), fused with beat counting where beats are regular.
7. *Beat-to-beat intervals.* Peaks of the chest *velocity* in 0.7-8 Hz (the
   quick systolic push is a sharp spike there), at least 0.6 of the local beat
   period apart; intervals between consecutive peaks.
8. *Quality.* In-band SNR measured against what pure noise would show, the
   echo SNR of the I/Q trace, the fraction of time with body motion, and
   whether the spectral and autocorrelation estimates agree (a factor-2
   split means "poor": f or 2f, nobody can tell) combine into a confidence in
   [0, 1] and a ``quality`` label.

The chest-motion simulator (:class:`ChestMotion`) produces quasi-periodic
breathing with an asymmetric in/out shape, heartbeat pulses with a realistic
two-lobe shape and heart-rate variability (including respiratory sinus
arrhythmia), and optional random body movements. Use it with any RadarBench
simulator as a target (:class:`ChestTarget`) or through the ``effects=`` hook
(:class:`ChestEffect`).

NumPy only; SciPy's Butterworth filter is used when SciPy is installed (with an
equivalent NumPy fallback).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

C = 299_792_458.0
BREATHING_BAND = (0.1, 0.6)
HEART_BAND = (0.7, 3.0)
_USE_SCIPY = True  # tests switch this off to exercise the NumPy fallback

__all__ = [
    "ibi_agreement",
    "match_beats",
    "BREATHING_BAND",
    "HEART_BAND",
    "CircleFit",
    "EllipseFit",
    "fit_circle",
    "fit_ellipse",
    "arc_span_deg",
    "correct_iq",
    "apply_iq_imbalance",
    "iq_snr_db",
    "demodulate",
    "displacement_mm",
    "bandpass",
    "RateEstimate",
    "RateTrack",
    "spectral_rate",
    "autocorr_rate",
    "track_rate",
    "detect_beats",
    "pulse_signal",
    "remove_breathing_harmonics",
    "beat_rate_track",
    "fuse_heart_tracks",
    "motion_mask",
    "VitalSigns",
    "estimate_vitals",
    "select_chest_bin",
    "fmcw_slow_time",
    "vitals_from_fmcw",
    "ChestMotion",
    "SampledMotion",
    "ChestTarget",
    "ChestEffect",
]


def _scipy_signal():
    if not _USE_SCIPY:
        return None
    try:
        import scipy.signal as sig
    except ImportError:  # pragma: no cover - depends on the environment
        return None
    return sig


# =============================================================================
# 1. I/Q conditioning: circle and ellipse fits
# =============================================================================


@dataclass
class CircleFit:
    """Circle through the I/Q trace: centre (the DC offset) and radius (echo amplitude)."""

    center: complex
    radius: float
    rms_residual: float
    arc_deg: float


@dataclass
class EllipseFit:
    """Ellipse through the I/Q trace, written as the receiver imperfections that make it.

    Model (one common textbook form): ``I = A cos(theta) + dc.real`` and
    ``Q = A * amplitude_imbalance * sin(theta + phase_imbalance) + dc.imag``.
    """

    center: complex
    amplitude_imbalance: float
    phase_imbalance_deg: float
    radius: float
    arc_deg: float


def _thin(z: np.ndarray, max_points: int) -> np.ndarray:
    step = max(1, len(z) // max_points)
    return z[::step]


def arc_span_deg(z: np.ndarray, center: complex = 0j) -> float:
    """How much of the circle the trace covers, in degrees (360 = full turns).

    Found as 360 minus the largest angular gap with no samples (1-degree cells).
    """
    ang = np.degrees(np.angle(np.asarray(z) - center)) % 360.0
    occ = np.zeros(360, bool)
    occ[np.minimum(ang.astype(int), 359)] = True
    if occ.all():
        return 360.0
    if not occ.any():
        return 0.0
    k = np.flatnonzero(occ)
    gaps = np.diff(np.concatenate([k, [k[0] + 360]])) - 1
    return float(360 - gaps.max())


def fit_circle(z, max_points: int = 50_000, n_iter: int = 20) -> CircleFit:
    """Least-squares circle through complex I/Q samples ``z``.

    Kasa's algebraic fit (solve ``x^2 + y^2 + D x + E y + F = 0`` in the least
    squares sense: one linear system) gives a start; Gauss-Newton then
    minimises the true geometric distance ``sum (|z - c| - r)^2``, which the
    algebraic fit only approximates (it is biased towards small circles when
    the trace covers a short arc).
    """
    z = _thin(np.asarray(z, complex).ravel(), max_points)
    x, y = z.real, z.imag
    mx, my = x.mean(), y.mean()
    s = max(float(np.std(x) + np.std(y)), 1e-300)
    xn, yn = (x - mx) / s, (y - my) / s
    a = np.column_stack([xn, yn, np.ones_like(xn)])
    sol, *_ = np.linalg.lstsq(a, -(xn**2 + yn**2), rcond=None)
    xc, yc = -sol[0] / 2, -sol[1] / 2
    r = math.sqrt(max(xc * xc + yc * yc - sol[2], 1e-30))
    p = np.array([xc, yc, r])
    for _ in range(n_iter):
        dx, dy = xn - p[0], yn - p[1]
        d = np.maximum(np.hypot(dx, dy), 1e-30)
        res = d - p[2]
        jac = np.column_stack([-dx / d, -dy / d, -np.ones_like(d)])
        step, *_ = np.linalg.lstsq(jac, -res, rcond=None)
        p = p + step
        if np.max(np.abs(step)) < 1e-12:
            break
    res = np.hypot(xn - p[0], yn - p[1]) - p[2]
    c = complex(mx + s * p[0], my + s * p[1])
    return CircleFit(c, float(abs(p[2]) * s), float(np.sqrt(np.mean(res**2)) * s), arc_span_deg(z, c))


def fit_ellipse(z, max_points: int = 50_000) -> EllipseFit:
    """Direct least-squares ellipse fit (Fitzgibbon et al. 1999; Halir & Flusser 1998 form).

    Fits the conic ``a x^2 + b xy + c y^2 + d x + e y + f = 0`` with the
    constraint ``4ac - b^2 = 1`` (which forces an ellipse), then reads off the
    centre (the DC offset) and the I/Q imbalance of the :class:`EllipseFit`
    model. Derivation: put ``x = A cos t``, ``y = A g sin(t + p)`` (centred);
    eliminating t gives ``x^2 / (A^2 cos^2 p) - 2 sin(p) xy / (g A^2 cos^2 p)
    + y^2 / (g^2 A^2 cos^2 p) = 1``, so ``g = sqrt(a / c)`` and
    ``sin p = -b / (2 sqrt(a c))`` for the centred, normalised conic.

    Needs a trace covering a good part of the ellipse (say > 180 degrees); on a
    short arc five parameters are poorly determined: use :func:`fit_circle`.
    """
    z = _thin(np.asarray(z, complex).ravel(), max_points)
    mx, my = z.real.mean(), z.imag.mean()
    s = max(float(np.std(z.real) + np.std(z.imag)), 1e-300)
    x, y = (z.real - mx) / s, (z.imag - my) / s
    d1 = np.column_stack([x * x, x * y, y * y])
    d2 = np.column_stack([x, y, np.ones_like(x)])
    s1, s2, s3 = d1.T @ d1, d1.T @ d2, d2.T @ d2
    t = -np.linalg.solve(s3, s2.T)
    m = s1 + s2 @ t
    m = np.vstack([m[2] / 2, -m[1], m[0] / 2])
    _, vecs = np.linalg.eig(m)
    vecs = np.real(vecs)
    cond = 4 * vecs[0] * vecs[2] - vecs[1] ** 2
    if not np.any(cond > 0):
        raise ValueError("ellipse fit failed: the I/Q trace is not elliptical")
    a1 = vecs[:, np.argmax(cond > 0)]
    a, b, c = a1
    d, e, f = t @ a1
    x0, y0 = np.linalg.solve([[2 * a, b], [b, 2 * c]], [-d, -e])
    f0 = f + (d * x0 + e * y0) / 2  # centred conic: a x^2 + b xy + c y^2 + f0 = 0
    a, b, c = -a / f0, -b / f0, -c / f0
    if a <= 0 or c <= 0:
        raise ValueError("ellipse fit failed: degenerate conic")
    g = math.sqrt(a / c)
    sp = float(np.clip(-b / (2 * math.sqrt(a * c)), -0.999, 0.999))
    radius = 1.0 / (math.sqrt(a) * math.sqrt(1 - sp * sp))
    center = complex(mx + s * x0, my + s * y0)
    return EllipseFit(center, g, math.degrees(math.asin(sp)), radius * s, arc_span_deg(z, center))


def apply_iq_imbalance(
    z, dc: complex = 0j, amplitude_imbalance: float = 1.0, phase_imbalance_deg: float = 0.0
) -> np.ndarray:
    """Spoil ideal I/Q samples the way a real receiver does (for simulations and tests).

    ``I = Re z + Re dc``, ``Q = g (Im z cos p + Re z sin p) + Im dc``: the Q channel
    has gain ``g`` and is ``p`` degrees away from quadrature; ``dc`` adds a fixed offset.
    """
    z = np.asarray(z, complex)
    p = math.radians(phase_imbalance_deg)
    i = z.real + dc.real
    q = amplitude_imbalance * (z.imag * math.cos(p) + z.real * math.sin(p)) + dc.imag
    return i + 1j * q


def correct_iq(z, method: str = "auto", segment: int | None = None):
    """Remove DC offset (and, with an ellipse, I/Q imbalance) from complex I/Q samples.

    ``method``: ``"circle"`` (DC only, robust on short arcs), ``"ellipse"``
    (DC + amplitude/phase imbalance), ``"auto"`` (ellipse when the trace covers
    at least 180 degrees and the fit is plausible: imbalance within 0.5-2 and
    +/-30 degrees; otherwise circle), ``"mean"`` (subtract the mean: wrong unless
    the trace covers whole turns, kept for comparison) or ``"none"``.
    ``segment``: fit separately on blocks of this many samples (the static
    background, and so the centre, can drift in long recordings).

    Returns ``(z_corrected, fit)`` (``fit`` is the last block's fit, or None).
    """
    z = np.asarray(z, complex)
    if segment and len(z) > segment:
        out = np.empty_like(z)
        fit = None
        for k in range(0, len(z), segment):
            blk = z[k : k + segment]
            if len(blk) < segment // 4 and k:  # tiny tail: reuse the previous fit
                out[k:] = _apply_fit(blk, fit)
                break
            out[k : k + segment], fit = correct_iq(blk, method, None)
        return out, fit
    if method == "none":
        return z.copy(), None
    if method == "mean":
        return z - z.mean(), None
    cfit = fit_circle(z)
    if method == "circle" or (method == "auto" and cfit.arc_deg < 180):
        return z - cfit.center, cfit
    if method not in ("auto", "ellipse"):
        raise ValueError(f"unknown method {method!r}")
    try:
        efit = fit_ellipse(z)
    except (ValueError, np.linalg.LinAlgError):
        if method == "ellipse":
            raise
        return z - cfit.center, cfit
    if method == "auto" and not (0.5 < efit.amplitude_imbalance < 2 and abs(efit.phase_imbalance_deg) < 30):
        return z - cfit.center, cfit
    return _apply_fit(z, efit), efit


def _apply_fit(z, fit):
    if fit is None:
        return z.copy()
    if isinstance(fit, CircleFit):
        return z - fit.center
    p = math.radians(fit.phase_imbalance_deg)
    i = z.real - fit.center.real
    q = ((z.imag - fit.center.imag) / fit.amplitude_imbalance - i * math.sin(p)) / math.cos(p)
    return i + 1j * q


MIN_IQ_SNR_DB = 8.0  # below this the arctangent slips by 2 pi too often to trust any rate


def iq_snr_db(zc) -> float:
    """Echo SNR (dB) of corrected I/Q samples, from how much they scatter about their circle.

    Complex noise of power s^2 moves each sample along the radius with variance
    s^2 / 2, so ``SNR = r^2 / s^2 = mean|z|^2 / (2 var_noise)``. The radial noise
    variance is taken from *successive differences* of ``|z|`` (half their
    variance): noise is independent sample to sample, while real changes of
    echo strength (the body turning, breathing changing the aspect) are slow and
    cancel in a difference, so they are not mistaken for noise.
    Why it matters: below about 8 dB the phase noise (``1 / sqrt(2 SNR)`` rad)
    makes the unwrapping slip by whole turns now and then, each slip a false
    step of lambda / 2 in the displacement, and every rate after that is noise.
    """
    a = np.abs(np.asarray(zc))
    v = 0.5 * float(np.var(np.diff(a))) if len(a) > 2 else 0.0
    return float("inf") if v == 0 else 10 * math.log10(float(np.mean(a)) ** 2 / (2 * v))


def demodulate(z) -> np.ndarray:
    """Arctangent demodulation: unwrapped phase ``atan2(Q, I)`` of (corrected) I/Q samples, rad."""
    return np.unwrap(np.angle(np.asarray(z, complex)))


def displacement_mm(z, wavelength: float, phase_sign: float = -1.0) -> np.ndarray:
    """Displacement (mm, relative to the first sample) from corrected I/Q samples.

    ``d = phase_sign * lambda / (4 pi) * (phi - phi_0)``. The canonical RadarBench
    phase falls as the path grows (``exp(-j 4 pi R / lambda)``): ``phase_sign = -1``
    makes positive d = moving away. Real receivers differ; flip it if needed
    (rates do not depend on the sign).
    """
    ph = demodulate(z)
    return phase_sign * wavelength / (4 * np.pi) * (ph - ph[0]) * 1e3


# =============================================================================
# 2. filters and rate estimators
# =============================================================================


def _detrend(x):
    n = len(x)
    if n < 2:
        return x - np.mean(x)
    t = np.arange(n) - (n - 1) / 2
    return x - x.mean() - t * (t @ x) / (t @ t)


def bandpass(x, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    """Zero-phase band-pass (linear trend removed first).

    With SciPy: a Butterworth band-pass of ``order`` run forwards and backwards
    (``sosfiltfilt``). Without: the same magnitude response, ``|H|^2`` of the
    analog Butterworth prototype, ``1 / (1 + ((f^2 - f0^2) / (f B))^(2 order))``
    with ``f0 = sqrt(lo hi)``, ``B = hi - lo``, applied by FFT to the signal
    padded with mirror images (so the ends do not ring).
    """
    x = _detrend(np.asarray(x, float))
    n = len(x)
    sig = _scipy_signal()
    if sig is not None:
        sos = sig.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
        return sig.sosfiltfilt(sos, x, padlen=min(n - 1, int(3 * fs / lo)))
    pad = min(n - 1, int(3 * fs / lo))
    xp = np.concatenate([2 * x[0] - x[pad:0:-1], x, 2 * x[-1] - x[-2 : -pad - 2 : -1]])
    nf = 1 << int(math.ceil(math.log2(len(xp))))
    f = np.fft.rfftfreq(nf, 1 / fs)
    f0, bw = math.sqrt(lo * hi), hi - lo
    with np.errstate(divide="ignore"):
        u = np.where(f > 0, (f**2 - f0**2) / (np.maximum(f, 1e-12) * bw), np.inf)
    h2 = 1.0 / (1.0 + u ** (2 * order))
    y = np.fft.irfft(np.fft.rfft(xp, nf) * h2, nf)[: len(xp)]
    return y[pad : pad + n]


def _decimate(x, factor: int):
    """Block-average by an integer factor (a simple anti-alias low-pass + downsample)."""
    if factor <= 1:
        return np.asarray(x)
    n = (len(x) // factor) * factor
    return np.asarray(x)[:n].reshape(-1, factor).mean(axis=1)


@dataclass
class RateEstimate:
    """One rate measurement: ``rate_bpm`` (per minute), its frequency, in-band SNR and confidence."""

    rate_bpm: float
    freq_hz: float
    snr_db: float
    confidence: float
    method: str
    flags: tuple = ()


def _spectrum(x, fs, resolution_bpm: float = 0.1):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    w = np.hanning(n)
    nfft = max(1 << int(math.ceil(math.log2(n))), int(2 ** math.ceil(math.log2(fs * 60 / resolution_bpm))))
    p = np.abs(np.fft.rfft(x * w, nfft)) ** 2
    return np.fft.rfftfreq(nfft, 1 / fs), p


N_HARMONIC_SUM = 3  # harmonic-sum scoring adds the power at 2f and 3f
MAX_HARMONIC = 5  # breathing harmonics above the 5th are too weak to matter (and too dense to reject)


def _is_harmonic(f, f_b, tol):
    """Is ``f`` within tolerance of the k-th breathing harmonic, 2 <= k <= MAX_HARMONIC?

    The tolerance grows with k (an error in f_b is multiplied by k) but is capped
    at a quarter of f_b, so that not every frequency counts as "a harmonic".
    """
    if f_b is None or not np.isfinite(f_b) or f_b <= 0:
        return False
    k = round(f / f_b)
    return 2 <= k <= MAX_HARMONIC and abs(f - k * f_b) <= min(tol(k), 0.25 * f_b)


def _peaks_in(fr, p, band):
    sel = np.flatnonzero((fr >= band[0]) & (fr <= band[1]))
    if len(sel) < 3:
        return sel, np.zeros(0, int)
    q = p[sel]
    loc = np.flatnonzero((q[1:-1] >= q[:-2]) & (q[1:-1] > q[2:])) + 1
    return sel, sel[loc]


def _parabolic(y, k):
    if k <= 0 or k >= len(y) - 1:
        return 0.0
    a, b, c = np.log(np.maximum(y[k - 1 : k + 2], 1e-300))
    den = a - 2 * b + c
    return 0.0 if den >= 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def _candidates(x, fs, band, reject_harmonics_of, harmonic_sum, duration):
    """Spectral peak candidates: (freq, score, power, is_harmonic), plus the band's noise level."""
    fr, p = _spectrum(x, fs)
    sel, pk = _peaks_in(fr, p, band)
    if len(pk) == 0:
        return [], fr, p, sel
    df = fr[1] - fr[0]
    rayleigh = 1.0 / duration
    tol = lambda k: (1.0 + 0.5 * k) * rayleigh  # noqa: E731  (fundamental error grows k-fold)
    out = []
    for k in pk:
        f = fr[k] + _parabolic(p, k) * df
        score = p[k]
        half = max(1, int(round(rayleigh / df)))
        for m in range(2, 1 + int(harmonic_sum) * N_HARMONIC_SUM):
            km = int(round(m * f / df))
            if km + half < len(p):
                score += p[km - half : km + half + 1].max()
        out.append((f, score, p[k], _is_harmonic(f, reject_harmonics_of, tol)))
    return out, fr, p, sel


def _noise_peak_db(n_bins: float) -> float:
    """Expected peak-over-median (dB) of a spectrum that is pure noise, over ``n_bins`` independent bins.

    Noise power in one bin is exponentially distributed: median = ln 2 x mean,
    and the largest of N bins is about ln N x mean. So pure noise already shows
    a "peak" ``ln N / ln 2`` times the median: ~8.5 dB for 140 bins. A peak only
    means something above that.
    """
    n = max(float(n_bins), 2.0)
    return 10 * math.log10(math.log(n) / math.log(2))


def _confidence(snr_db, n_bins) -> float:
    """0 at 3 dB above the noise-only peak level, 1 at 12 dB above it (see :func:`_noise_peak_db`)."""
    return float(np.clip((snr_db - _noise_peak_db(n_bins) - 3) / 9, 0, 1))


def spectral_rate(
    x, fs: float, band=HEART_BAND, reject_harmonics_of: float | None = None, harmonic_sum: bool = False
) -> RateEstimate:
    """Rate from the strongest spectral peak in ``band`` (Hann window, zero-padded FFT, parabolic peak).

    ``reject_harmonics_of``: a breathing frequency (Hz); peaks within
    ``(1 + k/2) / T`` of its multiples ``k f_b`` (k >= 2) are skipped, because a
    multiple of the breathing rate is far more likely a breathing harmonic than
    a heartbeat. If every peak is such a multiple, the strongest is used and
    flagged ``"harmonic_ambiguous"``. ``harmonic_sum``: score each candidate f by
    ``P(f) + P(2f) + P(3f)`` (harmonic summation, Hermes 1988). A heartbeat is a
    pulse, not a sine, so it has harmonics; its fundamental collects them all,
    while its own 2nd harmonic (at 2f) collects only P(2f) + P(4f) + P(6f), so the
    fundamental wins even when its 2nd harmonic is the taller peak. Give it a
    signal whose band reaches above 3 x the band's top (e.g. 0.7-8 Hz) so the
    harmonics are there to be summed.

    SNR: peak power over the median power of the band, dB. Confidence: how far
    that stands above what pure noise would show (:func:`_noise_peak_db`):
    0 below 3 dB above it, 1 from 12 dB above it.
    """
    x = np.asarray(x, float)
    duration = len(x) / fs
    cands, fr, p, sel = _candidates(x, fs, band, reject_harmonics_of, harmonic_sum, duration)
    if not cands:
        return RateEstimate(float("nan"), float("nan"), float("-inf"), 0.0, "spectral", ("no_peak",))
    flags = []
    clean = [c for c in cands if not c[3]]
    if not clean:
        clean = cands
        flags.append("harmonic_ambiguous")
    best = max(clean, key=lambda c: c[1])
    noise = float(np.median(p[sel]))
    snr = 10 * math.log10(max(best[2], 1e-300) / max(noise, 1e-300))
    if best[0] <= band[0] + 1.0 / duration or best[0] >= band[1] - 1.0 / duration:
        flags.append("band_edge")
    conf = _confidence(snr, (band[1] - band[0]) * duration)
    return RateEstimate(60 * best[0], best[0], snr, conf, "spectral", tuple(flags))


def autocorr_rate(x, fs: float, band=HEART_BAND, reject_harmonics_of: float | None = None) -> RateEstimate:
    """Rate from the autocorrelation: the lag (between ``1/band[1]`` and ``1/band[0]``) of the strongest repeat.

    The normalised autocorrelation ``r(k) = sum x(n) x(n+k) / sum x(n)^2`` peaks at
    the period of a periodic signal, whatever its shape (and again at 2, 3, ...
    periods: the shortest lag with a peak at least 80 % of the tallest is used). Confidence = the peak's
    height ``r`` (1 = perfectly periodic, ~0 = noise). Peaks whose frequency is a
    breathing harmonic (see :func:`spectral_rate`) are skipped when
    ``reject_harmonics_of`` is given.
    """
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    nf = 1 << int(math.ceil(math.log2(2 * n)))
    X = np.fft.rfft(x, nf)
    r = np.fft.irfft(np.abs(X) ** 2, nf)[:n]
    if r[0] <= 0:
        return RateEstimate(float("nan"), float("nan"), float("-inf"), 0.0, "autocorr", ("no_signal",))
    r = r / r[0]
    k_lo, k_hi = max(1, int(math.floor(fs / band[1]))), min(n - 2, int(math.ceil(fs / band[0])))
    if k_hi <= k_lo + 1:
        return RateEstimate(float("nan"), float("nan"), float("-inf"), 0.0, "autocorr", ("too_short",))
    seg = r[k_lo : k_hi + 1]
    loc = np.flatnonzero((seg[1:-1] >= seg[:-2]) & (seg[1:-1] > seg[2:])) + 1 + k_lo
    if len(loc) == 0:
        return RateEstimate(float("nan"), float("nan"), float("-inf"), 0.0, "autocorr", ("no_peak",))
    duration = n / fs
    tol = lambda k: (1.0 + 0.5 * k) / duration  # noqa: E731
    cands = []
    for k in loc:
        y = r[k - 1 : k + 2]
        den = y[0] - 2 * y[1] + y[2]
        dk = 0.0 if den >= 0 else float(np.clip(0.5 * (y[0] - y[2]) / den, -0.5, 0.5))
        f = fs / (k + dk)
        cands.append((f, r[k], _is_harmonic(f, reject_harmonics_of, tol)))
    flags = ()
    clean = [c for c in cands if not c[2]] or cands
    if clean is cands and any(c[2] for c in cands) and all(c[2] for c in cands):
        flags = ("harmonic_ambiguous",)
    # a periodic signal repeats at T, 2T, 3T ...; the noise-free peaks are all about as tall,
    # so the highest may be 2T. Take the SHORTEST lag whose peak reaches 80 % of the highest.
    top = max(c[1] for c in clean)
    best = max((c for c in clean if c[1] >= top - 0.2 * abs(top)), key=lambda c: c[0])
    conf = float(np.clip(best[1], 0, 1))
    snr = 10 * math.log10(max(best[1], 1e-12) / max(1 - best[1], 1e-12))
    return RateEstimate(60 * best[0], best[0], snr, conf, "autocorr", flags)


def _windows(n: int, fs: float, window_s: float, hop_s: float):
    """Sliding windows over n samples: ``(start indices, window length, centre times in s)``."""
    nw = min(n, int(round(window_s * fs)))
    starts = np.arange(0, n - nw + 1, max(1, int(round(hop_s * fs))))
    return starts, nw, (starts + nw / 2) / fs


@dataclass
class RateTrack:
    """A rate over time from sliding windows: centre times (s), rate (per minute), SNR (dB), confidence."""

    times_s: np.ndarray
    rate_bpm: np.ndarray
    snr_db: np.ndarray
    confidence: np.ndarray
    window_s: float
    hop_s: float


def track_rate(
    x,
    fs: float,
    band=HEART_BAND,
    window_s: float = 20.0,
    hop_s: float = 2.0,
    reject_harmonics_of=None,
    harmonic_sum: bool = False,
    max_jump_bpm_per_s: float = 2.0,
    n_candidates: int = 4,
) -> RateTrack:
    """Short-time rate tracker over sliding windows.

    Each window (``window_s`` long, every ``hop_s``) yields up to
    ``n_candidates`` spectral peaks (breathing harmonics skipped as in
    :func:`spectral_rate`; ``reject_harmonics_of`` may be one frequency or a
    per-window array). The track is the path through the candidates that
    maximises ``sum log(normalised peak power) - sum (jump / (max_jump * hop))^2``
    (Viterbi dynamic programming): strong peaks are preferred, but a physiologically
    impossible jump (a heart rate does not change 20 beats/min in 2 s) costs a lot.
    So one window where a harmonic or noise peak wins does not derail the track.
    """
    x = np.asarray(x, float)
    starts, nw, times = _windows(len(x), fs, window_s, hop_s)
    fb = np.broadcast_to(
        np.asarray(reject_harmonics_of if reject_harmonics_of is not None else np.nan, dtype=float), (len(starts),)
    )
    cand_f, cand_s, cand_snr = [], [], []
    for i, s0 in enumerate(starts):
        seg = x[s0 : s0 + nw]
        cands, fr, p, sel = _candidates(seg, fs, band, fb[i] if np.isfinite(fb[i]) else None, harmonic_sum, nw / fs)
        noise = float(np.median(p[sel])) if len(sel) else 1.0
        clean = [c for c in cands if not c[3]] or cands
        clean = sorted(clean, key=lambda c: -c[1])[:n_candidates]
        if not clean:
            clean = [(float("nan"), 1e-300, 1e-300, False)]
        top = max(c[1] for c in clean)
        cand_f.append(np.array([c[0] for c in clean]))
        cand_s.append(np.log(np.maximum(np.array([c[1] for c in clean]) / max(top, 1e-300), 1e-12)))
        cand_snr.append(10 * np.log10(np.maximum(np.array([c[2] for c in clean]), 1e-300) / max(noise, 1e-300)))
    if not len(starts):
        e = np.zeros(0)
        return RateTrack(e, e, e, e, window_s, hop_s)
    sig_j = max_jump_bpm_per_s * hop_s
    score = cand_s[0].copy()
    back = []
    for i in range(1, len(starts)):
        jump = 60 * (cand_f[i][:, None] - cand_f[i - 1][None, :])
        tot = score[None, :] - np.nan_to_num(jump / sig_j, nan=0.0) ** 2
        arg = np.argmax(tot, axis=1)
        back.append(arg)
        score = tot[np.arange(len(arg)), arg] + cand_s[i]
    path = [int(np.argmax(score))]
    for arg in reversed(back):
        path.append(int(arg[path[-1]]))
    path = path[::-1]
    rate = np.array([60 * cand_f[i][j] for i, j in enumerate(path)])
    snr = np.array([cand_snr[i][j] for i, j in enumerate(path)])
    nb = (band[1] - band[0]) * nw / fs
    return RateTrack(times, rate, snr, np.array([_confidence(v, nb) for v in snr]), window_s, hop_s)


def detect_beats(heart_signal, fs: float, heart_rate_bpm: float | None = None, min_fraction: float = 0.6) -> np.ndarray:
    """Beat times (s) from a heartbeat signal: one peak per beat.

    Peaks are taken strongest first, each one blocking a neighbourhood of
    ``min_fraction`` x the beat period (from ``heart_rate_bpm``: one number, or
    one per sample for a rate that changes; else from the spectral estimate), so a ripple on the slope of a beat is
    not counted twice. Only peaks above zero count (the signal is zero-mean). Each peak time is refined by parabolic
    interpolation."""
    x = np.asarray(heart_signal, float)
    if heart_rate_bpm is None or not np.all(np.isfinite(heart_rate_bpm)):
        heart_rate_bpm = spectral_rate(x, fs).rate_bpm
    hr = np.broadcast_to(np.asarray(heart_rate_bpm, float), x.shape)
    if not np.all(np.isfinite(hr)) or len(x) < 3:
        return np.zeros(0)
    gaps = np.maximum(1, (min_fraction * fs * 60.0 / hr).astype(int))
    loc = np.flatnonzero((x[1:-1] >= x[:-2]) & (x[1:-1] > x[2:]) & (x[1:-1] > 0)) + 1
    order = loc[np.argsort(-x[loc])]
    taken = np.zeros(len(x), bool)
    keep = []
    for k in order:
        if taken[k]:
            continue
        keep.append(k)
        taken[max(0, k - gaps[k]) : k + gaps[k] + 1] = True
    t = []
    for k in sorted(keep):
        a, b, c = x[k - 1], x[k], x[k + 1]
        den = a - 2 * b + c
        t.append((k + (0.5 * (a - c) / den if den < 0 else 0.0)) / fs)
    return np.array(t)


def pulse_signal(displacement_mm_, fs: float, band=(0.8, 8.0)) -> np.ndarray:
    """Chest *velocity* (mm/s) in ``band``: the signal beats are timed on.

    Why velocity and a wider band than the heart-rate band: the heart-rate band
    (0.8-3 Hz) keeps little more than the fundamental, a near-sine whose peak
    time is smeared over neighbouring beats. The chest's sharpest event in a
    beat is the quick systolic push; differentiating (velocity) turns it into a
    tall, narrow spike, and an 8 Hz upper edge keeps it narrow.
    """
    x = bandpass(displacement_mm_, fs, band[0], min(band[1], 0.45 * fs))
    return np.gradient(x) * fs


def _pulse_polarity(p, fs, heart_rate_bpm) -> float:
    """+1 or -1: which way the systolic spikes point (no truth needed).

    The spikes make the signal's distribution lopsided: if the skewness is
    clearly non-zero (|skew| > 0.5) its sign says where the spikes are.
    Otherwise both polarities are tried and the one with the smoother beat
    series (smaller median change between successive intervals) is kept.
    """
    s = p / (np.std(p) + 1e-300)
    sk = float(np.mean(s**3))
    if abs(sk) > 0.5:
        return 1.0 if sk > 0 else -1.0
    jit = []
    for sgn in (1.0, -1.0):
        rr = np.diff(detect_beats(sgn * s, fs, heart_rate_bpm))
        jit.append(np.median(np.abs(np.diff(rr))) if len(rr) > 3 else np.inf)
    return 1.0 if jit[0] <= jit[1] else -1.0


def motion_mask(
    displacement_mm_, fs: float, window_s: float = 2.0, factor: float = 4.0, floor_mm: float = 3.0
) -> np.ndarray:
    """True where the subject moved (body motion), at the input's sample rate.

    In windows of ``window_s`` the peak-to-peak swing of the displacement is
    compared with its median over the recording (what breathing alone does). A
    window swinging more than ``factor`` x that, and more than ``floor_mm``, is
    body motion: arms, posture, coughing. Rates measured there are unreliable.
    """
    d = np.asarray(displacement_mm_, float)
    n = max(2, int(window_s * fs))
    nb = len(d) // n
    mask = np.zeros(len(d), bool)
    if nb < 2:
        return mask
    blocks = d[: nb * n].reshape(nb, n)
    p2p = blocks.max(axis=1) - blocks.min(axis=1)
    bad = (p2p > factor * np.median(p2p)) & (p2p > floor_mm)
    # also a jump between neighbouring blocks (a step in posture)
    means = blocks.mean(axis=1)
    jump = np.abs(np.diff(means))
    step = np.zeros(nb, bool)
    big = (jump > factor * np.median(p2p)) & (jump > floor_mm)
    step[:-1] |= big
    step[1:] |= big
    bad |= step
    mask[: nb * n] = np.repeat(bad, n)
    if nb * n < len(d):
        mask[nb * n :] = bad[-1]
    return mask


def _analytic(x):
    """Analytic signal by FFT (the Hilbert transform): its angle is the instantaneous phase."""
    n = len(x)
    X = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1
    if n % 2 == 0:
        h[n // 2] = 1
        h[1 : n // 2] = 2
    else:
        h[1 : (n + 1) // 2] = 2
    return np.fft.ifft(X * h)


def remove_breathing_harmonics(
    displacement_mm_,
    fs: float,
    breathing_band=BREATHING_BAND,
    n_harmonics: int = 4,
    block_s: float = 30.0,
    breathing_hz=None,
) -> np.ndarray:
    """The displacement with its breathing harmonics subtracted, so they cannot pose as a heartbeat.

    First principles: breathing is periodic but not a sine, so its waveform is
    a sum of harmonics ``a_k cos(k theta(t)) + b_k sin(k theta(t))`` of one
    breathing *phase* ``theta(t)``, which advances by 2 pi per breath even when
    the rate drifts. Steps: band-pass the breathing band, take its instantaneous
    phase (angle of the analytic signal), and in overlapping blocks of
    ``block_s`` fit ``a_k, b_k`` (k = 1..``n_harmonics``) by least squares; the
    blocks are blended with sin^2 weights that add up to one. The heartbeat is
    not locked to the breathing phase, so it is (almost) orthogonal to these
    regressors and survives. ``breathing_hz`` (one rate, or the lowest and
    highest seen) narrows the phase band to 0.7 x lowest .. 1.3 x highest (and
    below 1.9 x lowest), so the 2nd harmonic cannot leak into the phase and bend
    it; only when the heart rate sits within about one
    cycle per block of a harmonic (k f_b) does part of it get removed. Up to the
    4th harmonic by default: higher ones are weak, and fitting them would
    remove more of the heart band.
    """
    d = _detrend(np.asarray(displacement_mm_, float))
    n = len(d)
    lo, hi = breathing_band
    if breathing_hz is not None:  # isolate the fundamental: the harmonics must not bend the phase
        f_lo, f_hi = (float(np.min(breathing_hz)), float(np.max(breathing_hz)))
        lo, hi = max(lo, 0.7 * f_lo), min(hi, 1.3 * f_hi, 1.9 * f_lo)
        if hi <= lo * 1.05:
            lo, hi = breathing_band
    theta = np.unwrap(np.angle(_analytic(bandpass(d, fs, lo, hi))))
    cols = [np.ones(n)]
    for k in range(1, n_harmonics + 1):
        cols += [np.cos(k * theta), np.sin(k * theta)]
    a = np.column_stack(cols)
    L = min(n, max(8, int(block_s * fs)))
    hop = max(1, L // 2)
    model = np.zeros(n)
    wsum = np.zeros(n)
    starts = list(range(0, max(1, n - L + 1), hop))
    if starts[-1] + L < n:
        starts.append(n - L)
    w = np.sin(np.pi * (np.arange(L) + 0.5) / L) ** 2
    for i, s0 in enumerate(starts):
        sl = slice(s0, s0 + L)
        coef, *_ = np.linalg.lstsq(a[sl], d[sl], rcond=None)
        ww = w.copy()
        if i == 0:
            ww[: L // 2] = 1.0  # the first and last blocks cover the ends alone
        if i == len(starts) - 1:
            ww[L // 2 :] = 1.0
        model[sl] += ww * (a[sl] @ coef)
        wsum[sl] += ww
    return d - model / np.maximum(wsum, 1e-12)


def beat_rate_track(beats, times_s, window_s: float, min_beats: int = 4, max_spread: float = 0.2) -> np.ndarray:
    """Heart rate per window from the beats inside it: 60 / median interval (NaN if unreliable).

    A window is unreliable when it holds fewer than ``min_beats`` beats or when
    its intervals disagree (median absolute deviation over ``max_spread`` of
    the median): a missed or an extra beat shows up exactly that way.
    """
    b = np.asarray(beats, float)
    out = np.full(len(times_s), np.nan)
    for i, c in enumerate(times_s):
        bb = b[(b >= c - window_s / 2) & (b <= c + window_s / 2)]
        if len(bb) < min_beats:
            continue
        rr = np.diff(bb)
        med = np.median(rr)
        if np.median(np.abs(rr - med)) <= max_spread * med:
            out[i] = 60.0 / med
    return out


def fuse_heart_tracks(spectral: RateTrack, beats, band=HEART_BAND) -> RateTrack:
    """Heart-rate track: the beat-counting rate where the beats are regular, the spectral track elsewhere.

    Why both: counting beats measures each window's rate directly and is not
    fooled by a breathing harmonic that happens to be the strongest spectral
    peak; the spectral peak still works when beats are too weak to pick one by
    one. Confidence is 1 for beat-counted windows, the spectral confidence otherwise.
    """
    br = beat_rate_track(beats, spectral.times_s, spectral.window_s)
    ok = np.isfinite(br) & (br >= 60 * band[0]) & (br <= 60 * band[1])
    return RateTrack(
        spectral.times_s,
        np.where(ok, br, spectral.rate_bpm),
        spectral.snr_db,
        np.where(ok, 1.0, spectral.confidence),
        spectral.window_s,
        spectral.hop_s,
    )


# =============================================================================
# 3. the result object and the end-to-end estimator
# =============================================================================


@dataclass
class VitalSigns:
    """Breathing and heart rate measured from one recording, plus everything needed to check them.

    Rates are per minute. ``quality`` is ``"good"`` (heart confidence >= 0.5,
    under 10 % of the time with body motion, and the autocorrelation agreeing
    within 5 /min), ``"fair"`` (confidence >= 0.2 and under 30 % motion) or
    ``"poor"`` (always, when the two estimators differ by a factor of about 2:
    one found the heartbeat's 2nd harmonic or a sub-harmonic, and nothing in
    the data says which; and always when the echo SNR ``iq_snr_db`` is under
    ``MIN_IQ_SNR_DB``). ``flags`` say why (``"low_heart_snr"``,
    ``"motion"``, ``"harmonic_ambiguous"``, ``"estimators_disagree"``, ...).
    """

    breathing_rate_bpm: float
    heart_rate_bpm: float
    breathing: RateEstimate
    heart: RateEstimate
    heart_autocorr: RateEstimate
    breathing_track: RateTrack
    heart_track: RateTrack
    beat_times_s: np.ndarray
    beat_intervals_s: np.ndarray
    time_s: np.ndarray
    displacement_mm: np.ndarray
    breathing_mm: np.ndarray
    heart_mm: np.ndarray
    fs: float
    motion: np.ndarray
    motion_fraction: float
    confidence: float
    quality: str
    flags: tuple = ()
    iq_fit: object = None
    range_bin: int | None = None
    range_m: float | None = None
    heart_track_spectral: RateTrack | None = None
    iq_snr_db: float = float("nan")

    def summary(self) -> str:
        rb = f", chest at {self.range_m:.2f} m (bin {self.range_bin})" if self.range_m is not None else ""
        return (
            f"breathing {self.breathing_rate_bpm:.1f} /min (SNR {self.breathing.snr_db:.1f} dB), "
            f"heart {self.heart_rate_bpm:.1f} /min (SNR {self.heart.snr_db:.1f} dB, autocorr "
            f"{self.heart_autocorr.rate_bpm:.1f}), {len(self.beat_times_s)} beats, "
            f"motion {100 * self.motion_fraction:.0f} %, quality {self.quality} "
            f"(confidence {self.confidence:.2f}){rb}" + (f" [{', '.join(self.flags)}]" if self.flags else "")
        )

    def to_dict(self) -> dict:
        """Plain numbers and lists (JSON-friendly), for Studio panels and logs."""
        return {
            "breathing_rate_bpm": self.breathing_rate_bpm,
            "heart_rate_bpm": self.heart_rate_bpm,
            "heart_rate_autocorr_bpm": self.heart_autocorr.rate_bpm,
            "breathing_snr_db": self.breathing.snr_db,
            "heart_snr_db": self.heart.snr_db,
            "confidence": self.confidence,
            "quality": self.quality,
            "flags": list(self.flags),
            "motion_fraction": self.motion_fraction,
            "n_beats": int(len(self.beat_times_s)),
            "mean_beat_interval_ms": float(1e3 * np.mean(self.beat_intervals_s))
            if len(self.beat_intervals_s)
            else float("nan"),
            "heart_track": {"t": self.heart_track.times_s.tolist(), "bpm": self.heart_track.rate_bpm.tolist()},
            "breathing_track": {
                "t": self.breathing_track.times_s.tolist(),
                "bpm": self.breathing_track.rate_bpm.tolist(),
            },
            "range_bin": self.range_bin,
            "range_m": self.range_m,
        }


def estimate_vitals(
    iq,
    fs: float,
    wavelength: float,
    *,
    correction: str = "auto",
    phase_sign: float = -1.0,
    fs_work: float = 100.0,
    breathing_band=BREATHING_BAND,
    heart_band=HEART_BAND,
    window_s: float = 20.0,
    hop_s: float = 2.0,
    segment_s: float | None = None,
    displacement: np.ndarray | None = None,
    harmonics: str = "subtract",
) -> VitalSigns:
    """Breathing and heart rate from a CW (or FMCW slow-time) I/Q signal.

    ``iq``: complex samples at ``fs`` (or pass ``displacement`` in mm instead and
    ``iq=None``). Steps: block-average the I/Q samples down to about
    ``fs_work``, I/Q correction (:func:`correct_iq`, per ``segment_s`` block if
    given), arctangent demodulation to mm, motion mask, band-pass into breathing and heart, then
    breathing rate (spectral), breathing harmonics removed
    (``harmonics="subtract"``: :func:`remove_breathing_harmonics`; ``"reject"``:
    skip spectral peaks on multiples of the breathing rate; ``"none"``), heart
    rate (spectral with harmonic-sum scoring; autocorrelation as a cross-check),
    sliding-window tracks, beats (timed on the chest velocity,
    :func:`pulse_signal`) and their intervals, and the quality flag.
    """
    fit = None
    factor = max(1, int(round(fs / fs_work)))
    fsw = fs / factor
    if displacement is None:
        # average the complex samples down to fs_work FIRST: noise drops by the factor
        # (13 dB for 2 kHz -> 100 Hz) before the arctangent, which needs SNR well above
        # 0 dB or the phase unwraps wrongly. Offset and imbalance are affine, so they
        # survive averaging unchanged and are fitted on the averaged trace.
        z = _decimate(np.asarray(iq, complex).ravel(), factor)
        seg = int(segment_s * fsw) if segment_s else None
        zc, fit = correct_iq(z, correction, seg)
        d = displacement_mm(zc, wavelength, phase_sign)
        iq_snr = iq_snr_db(zc)
    else:
        d = _decimate(np.asarray(displacement, float), factor)
        iq_snr = float("nan")
    t = (np.arange(len(d)) + 0.5) * factor / fs - 0.5 / fs
    mot = motion_mask(d - np.median(d), fsw)
    br = bandpass(d, fsw, *breathing_band)
    b_est = spectral_rate(br, fsw, breathing_band)
    fb = b_est.freq_hz if np.isfinite(b_est.freq_hz) else None
    bwin = max(window_s, 30.0) if len(d) / fsw >= 45 else window_s  # breathing needs a few cycles per window
    btrack = track_rate(br, fsw, breathing_band, bwin, hop_s, max_jump_bpm_per_s=1.0)
    if harmonics == "subtract":
        fb_range = np.percentile(btrack.rate_bpm, [5, 95]) / 60 if len(btrack.times_s) else (fb if fb else None)
        dh = remove_breathing_harmonics(d, fsw, breathing_band, breathing_hz=fb_range)
        rej, rej_track = None, None
    elif harmonics == "reject":
        dh, rej = d, fb
        rej_track = (
            np.interp(_windows(len(d), fsw, window_s, hop_s)[2], btrack.times_s, btrack.rate_bpm / 60)
            if len(btrack.times_s)
            else None
        )
    elif harmonics == "none":
        dh, rej, rej_track = d, None, None
    else:
        raise ValueError(f"harmonics must be 'subtract', 'reject' or 'none', not {harmonics!r}")
    hb = bandpass(dh, fsw, *heart_band)
    hw = bandpass(dh, fsw, heart_band[0], min(8.0, 0.45 * fsw))  # heart band plus its harmonics, for scoring
    h_est = spectral_rate(hw, fsw, heart_band, reject_harmonics_of=rej, harmonic_sum=True)
    h_ac = autocorr_rate(hw, fsw, heart_band, reject_harmonics_of=rej)
    htrack_spec = track_rate(hw, fsw, heart_band, window_s, hop_s, reject_harmonics_of=rej_track, harmonic_sum=True)
    local_hr = np.interp(t, htrack_spec.times_s, htrack_spec.rate_bpm) if len(htrack_spec.times_s) else h_est.rate_bpm
    pulse = pulse_signal(dh, fsw)
    pulse = pulse * _pulse_polarity(pulse, fsw, np.median(np.atleast_1d(local_hr)))
    beats = detect_beats(pulse, fsw, local_hr)
    ibi = np.diff(beats)
    htrack = fuse_heart_tracks(htrack_spec, beats, heart_band)
    hr_final = float(np.nanmedian(htrack.rate_bpm)) if len(htrack.times_s) else h_est.rate_bpm
    mf = float(mot.mean()) if len(mot) else 0.0
    flags = list(h_est.flags)
    if h_est.snr_db < 6:
        flags.append("low_heart_snr")
    if b_est.snr_db < 6:
        flags.append("low_breathing_snr")
    if mf > 0.1:
        flags.append("motion")
    if iq_snr < MIN_IQ_SNR_DB:
        flags.append("low_iq_snr")
    octave = False
    if np.isfinite(h_ac.rate_bpm) and abs(h_ac.rate_bpm - hr_final) > 5:
        flags.append("estimators_disagree")
        ratio = h_ac.rate_bpm / hr_final
        octave = abs(ratio - 2) < 0.25 or abs(ratio - 0.5) < 0.0625
        if octave:  # one estimator found f, the other 2f: we cannot tell which is the heart
            flags.append("octave_ambiguous")
    conf = h_est.confidence * (1 - mf) * (0.5 if "estimators_disagree" in flags else 1.0)
    quality = "good" if conf >= 0.5 and mf < 0.1 else "fair" if conf >= 0.2 and mf < 0.3 else "poor"
    if octave or iq_snr < MIN_IQ_SNR_DB:
        quality, conf = "poor", min(conf, 0.19)
    elif "estimators_disagree" in flags and quality == "good":
        quality = "fair"
    return VitalSigns(
        b_est.rate_bpm,
        hr_final,
        b_est,
        h_est,
        h_ac,
        btrack,
        htrack,
        beats,
        ibi,
        t,
        d,
        br,
        hb,
        fsw,
        mot,
        mf,
        float(conf),
        quality,
        tuple(dict.fromkeys(flags)),
        fit,
        heart_track_spectral=htrack_spec,
        iq_snr_db=iq_snr,
    )


# =============================================================================
# 4. FMCW: pick the chest's range bin, then its slow-time phase
# =============================================================================


def select_chest_bin(rc, slow_fs: float, ranges=None, range_limits=None, band=(0.1, 3.0)) -> int:
    """Index of the range bin whose complex value varies most inside ``band`` over slow time.

    ``rc``: range-compressed slow-time data ``(n_chirps, n_bins)`` (or with a
    leading receiver axis, which is summed in power). A wall or a desk gives a
    strong but *constant* value (all its energy at 0 Hz); a breathing chest's
    phase turns back and forth, spreading energy over 0.1-3 Hz. So the score
    is the power in that band (DC excluded), not the echo strength.
    ``range_limits`` (m, with ``ranges``) restricts the search.
    """
    rc = np.asarray(rc)
    if rc.ndim == 2:
        rc = rc[None]
    n = rc.shape[1]
    spec = np.abs(np.fft.fft(rc - rc.mean(axis=1, keepdims=True), axis=1)) ** 2
    f = np.abs(np.fft.fftfreq(n, 1 / slow_fs))
    inband = (f >= band[0]) & (f <= band[1])
    score = spec[:, inband].sum(axis=(0, 1))
    if ranges is not None and range_limits is not None:
        r = np.asarray(ranges)
        score = np.where((r >= range_limits[0]) & (r <= range_limits[1]), score, -np.inf)
    return int(np.argmax(score))


def fmcw_slow_time(raw, wf, range_limits=(0.2, 3.0), window="hann", n_fft=None):
    """``(slow_time_iq, bin, range_m, slow_fs)`` from an FMCW cube ``(n_rx, n_chirps, n_samples)``.

    Range FFT (``wf.range_compress``, canonical phase), chest bin by
    :func:`select_chest_bin`, then the bin's complex value chirp after chirp,
    summed over receivers after aligning each receiver's phase to the first
    (a coherent sum, so SNR grows with the number of receivers). The slow-time
    sample rate is ``1 / wf.pri``.
    """
    rc = wf.range_compress(np.asarray(raw), window=window, n_fft=n_fft)
    ranges = wf.range_axis(n_fft)
    fs = 1.0 / wf.pri
    k = select_chest_bin(rc, fs, ranges, range_limits)
    x = rc[:, :, k]
    ref = x[0]
    align = np.exp(-1j * np.angle(np.sum(x * np.conj(ref)[None], axis=1)))
    return np.sum(x * align[:, None], axis=0), k, float(ranges[k]), fs


def vitals_from_fmcw(raw, wf, range_limits=(0.2, 3.0), **kw) -> VitalSigns:
    """:func:`estimate_vitals` on the chest's range bin of an FMCW recording (see :func:`fmcw_slow_time`)."""
    z, k, r, fs = fmcw_slow_time(raw, wf, range_limits)
    v = estimate_vitals(z, fs, wf.wavelength, **kw)
    v.range_bin, v.range_m = k, r
    return v


# =============================================================================
# 5. the chest-motion simulator
# =============================================================================


@dataclass
class ChestMotion:
    """Simulated chest-wall displacement: breathing + heartbeat + optional body motion (metres).

    Breathing: a quasi-periodic cycle at ``breathing_rate_bpm`` whose rate and
    depth wander slowly (``breathing_rate_jitter``, ``breathing_depth_jitter``:
    relative standard deviations). Each cycle rises for ``inhale_fraction`` of
    the period and falls for the rest, both as half-cosines, so the motion is
    smooth; ``inhale_fraction = 0.5`` is a pure sine, smaller values make the
    in-breath quicker than the out-breath (as in people) and add harmonics.
    ``breathing_depth_mm`` is peak to peak.

    Heartbeat: one pulse per beat, a two-lobe shape (a systolic bump 0.12 s
    after the beat, width 0.05 s, then a smaller diastolic bump, width 0.07 s,
    0.35 of the height, at ``0.12 + 0.28 sqrt(RR / 0.8 s)`` s: 0.40 s at 75 beats/min,
    sooner in faster beats, the way the heart's cycle shortens with the
    square root of the interval, as in Bazett's QT rule), height ``heart_amp_mm``. Beat-to-beat intervals
    vary: respiratory sinus arrhythmia (the heart speeds up when breathing in,
    ``rsa_ms`` peak) plus random variation (``hrv_ms`` standard deviation).

    Body motion: ``body_motion_per_min`` random events (Poisson), each a smooth
    1-2 s shift of ``body_motion_mm`` (standard deviation) that either returns
    or leaves the body in a new position; ``motion_events_s`` lists them as
    ``(start, end, size_mm)``.

    Times are seconds from 0 to ``duration_s``; outside that the motion holds
    its end values. A fixed ``seed`` gives the same motion every time.
    """

    duration_s: float = 60.0
    breathing_rate_bpm: float = 15.0
    breathing_depth_mm: float = 5.0
    inhale_fraction: float = 0.4
    breathing_rate_jitter: float = 0.05
    breathing_depth_jitter: float = 0.1
    heart_rate_bpm: float = 72.0
    heart_amp_mm: float = 0.3
    hrv_ms: float = 25.0
    rsa_ms: float = 20.0
    body_motion_per_min: float = 0.0
    body_motion_mm: float = 10.0
    seed: int | None = 0
    grid_hz: float = 500.0
    _t: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        n = int(math.ceil(self.duration_s * self.grid_hz)) + 1
        t = np.arange(n) / self.grid_hz
        self._t = t

        # breathing: slowly wandering rate (low-pass filtered noise), phase = integral of rate
        def slow_noise(tau_s):
            w = rng.standard_normal(n)
            k = max(1, min(int(tau_s * self.grid_hz), (n - 1) // 2))
            ker = np.hanning(2 * k + 1)
            s = np.convolve(w, ker / ker.sum(), mode="same")
            return s / (s.std() + 1e-300)

        fb = self.breathing_rate_bpm / 60 * (1 + self.breathing_rate_jitter * slow_noise(10.0))
        cyc = np.concatenate([[0.0], np.cumsum(0.5 * (fb[1:] + fb[:-1]) / self.grid_hz)])
        self._breath_cycles = cyc
        u = cyc % 1.0
        fi = float(np.clip(self.inhale_fraction, 0.05, 0.95))
        shape = np.where(u < fi, 0.5 * (1 - np.cos(np.pi * u / fi)), 0.5 * (1 + np.cos(np.pi * (u - fi) / (1 - fi))))
        depth = self.breathing_depth_mm * (1 + self.breathing_depth_jitter * slow_noise(8.0))
        self._breath = 1e-3 * depth * shape
        # heartbeat: R times with HRV (RSA follows the breathing phase: shorter intervals while breathing in)
        rr0 = 60.0 / self.heart_rate_bpm
        beats = [-rr0 * rng.uniform(0, 1)]
        while beats[-1] < self.duration_s + 1.0:
            tb = beats[-1]
            ph = np.interp(tb, t, cyc) % 1.0 if tb >= 0 else 0.0
            rsa = -1e-3 * self.rsa_ms * math.sin(2 * math.pi * ph)
            beats.append(tb + max(0.3, rr0 + rsa + 1e-3 * self.hrv_ms * rng.standard_normal()))
        self.beat_times_s = np.array(beats)
        h = np.zeros(n)
        for tb, rr in zip(self.beat_times_s[:-1], np.diff(self.beat_times_s)):
            lo, hi = np.searchsorted(t, [tb - 0.1, tb + 1.0])
            tt = t[lo:hi] - tb
            t_dia = 0.12 + 0.28 * math.sqrt(rr / 0.8)  # the second lobe comes later in slower beats
            h[lo:hi] += np.exp(-0.5 * ((tt - 0.12) / 0.05) ** 2) + 0.35 * np.exp(-0.5 * ((tt - t_dia) / 0.07) ** 2)
        self._heart = 1e-3 * self.heart_amp_mm * h
        # body motion
        b = np.zeros(n)
        self.motion_events_s = []
        if self.body_motion_per_min > 0:
            m = rng.poisson(self.body_motion_per_min * self.duration_s / 60)
            for t0 in np.sort(rng.uniform(0, self.duration_s, m)):
                dur = rng.uniform(1.0, 2.0)
                amp = 1e-3 * self.body_motion_mm * rng.standard_normal()
                stays = rng.uniform() < 0.5
                x = np.clip((t - t0) / dur, 0, 1)
                bump = 0.5 * (1 - np.cos(np.pi * x)) if stays else np.sin(np.pi * x) ** 2
                b += amp * bump
                self.motion_events_s.append((float(t0), float(t0 + dur), float(amp * 1e3)))
        self._body = b

    # ---- the motion -------------------------------------------------------------
    def _at(self, arr, t):
        return np.interp(np.asarray(t, float), self._t, arr)

    def displacement(self, t) -> np.ndarray:
        """Total chest displacement (m) at times ``t`` (positive = away from the radar)."""
        return self._at(self._breath + self._heart + self._body, t)

    def breathing(self, t) -> np.ndarray:
        return self._at(self._breath, t)

    def heart(self, t) -> np.ndarray:
        return self._at(self._heart, t)

    def body(self, t) -> np.ndarray:
        return self._at(self._body, t)

    def velocity(self, t, dt: float = 1e-3) -> np.ndarray:
        t = np.asarray(t, float)
        return (self.displacement(t + dt / 2) - self.displacement(t - dt / 2)) / dt

    # ---- truth -----------------------------------------------------------------
    def beat_intervals_s(self, t0: float = 0.0, t1: float | None = None) -> np.ndarray:
        """Intervals between consecutive beats that both fall inside [t0, t1]."""
        t1 = self.duration_s if t1 is None else t1
        b = self.beat_times_s[(self.beat_times_s >= t0) & (self.beat_times_s <= t1)]
        return np.diff(b)

    def heart_rate_between(self, t0: float = 0.0, t1: float | None = None) -> float:
        """True heart rate over a window: 60 / mean beat interval inside it (per minute)."""
        ibi = self.beat_intervals_s(t0, t1)
        return float(60.0 / ibi.mean()) if len(ibi) else float("nan")

    def breathing_rate_between(self, t0: float = 0.0, t1: float | None = None) -> float:
        """True breathing rate over a window: breathing cycles completed per minute."""
        t1 = self.duration_s if t1 is None else t1
        c = np.interp([t0, t1], self._t, self._breath_cycles)
        return float(60.0 * (c[1] - c[0]) / (t1 - t0))

    @property
    def true_heart_rate_bpm(self) -> float:
        return self.heart_rate_between(0.0, self.duration_s)

    @property
    def true_breathing_rate_bpm(self) -> float:
        return self.breathing_rate_between(0.0, self.duration_s)


@dataclass
class SampledMotion:
    """A displacement sequence you already have (metres at ``fs``, starting at ``t0``), linearly interpolated."""

    displacement_m: np.ndarray
    fs: float
    t0: float = 0.0

    def displacement(self, t) -> np.ndarray:
        d = np.asarray(self.displacement_m, float)
        return np.interp(np.asarray(t, float), self.t0 + np.arange(len(d)) / self.fs, d)

    def velocity(self, t, dt: float = 1e-3) -> np.ndarray:
        t = np.asarray(t, float)
        return (self.displacement(t + dt / 2) - self.displacement(t - dt / 2)) / dt


@dataclass
class ChestTarget:
    """A person's chest as a simulator target: range ``range + motion.displacement(t)``.

    Works with :func:`radarbench.simulate_frame` for every waveform (CW, FMCW,
    pulsed, ...): the simulator evaluates :meth:`trajectory` at every sample, so
    the echo's phase follows the chest exactly. ``motion`` is a
    :class:`ChestMotion`, a :class:`SampledMotion`, or anything with a
    ``displacement(t)`` method (metres).
    """

    range: float
    motion: object
    snr_db: float | None = None
    rcs: float = 0.5
    angle_deg: float = 0.0
    elevation_deg: float = 0.0
    label: str = "chest"

    def at(self, t: float):
        from .simulate import Target

        d = float(self.motion.displacement(t))
        v = float(self.motion.velocity(t)) if hasattr(self.motion, "velocity") else 0.0
        return Target(self.range + d, v, self.angle_deg, self.rcs, self.snr_db, self.label, self.elevation_deg)

    def trajectory(self, t):
        t = np.asarray(t, float)
        az, el = math.radians(self.angle_deg), math.radians(self.elevation_deg)
        return self.range + self.motion.displacement(t), math.sin(az) * math.cos(el), math.sin(el)


@dataclass
class ChestEffect:
    """The same chest through the simulator's ``effects=[...]`` hook.

    Returns one :class:`~radarbench.simulate.Scatterers` at the chest's
    mid-dwell range whose ``pulse_gain`` carries the phase
    ``exp(-j 4 pi (d(t_m) - d(t_mid)) / lambda)`` for every repetition m (CW
    sample, or FMCW chirp). Within one FMCW chirp (tens of microseconds) the
    chest does not move measurably, so this equals :class:`ChestTarget` while
    letting a chest sit alongside clutter and multipath effects.
    """

    range: float
    motion: object
    snr_db: float = 20.0
    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0

    def scatterers(self, wf, t0, targets, hardware, rng):
        from .simulate import Scatterers, sample_times

        t, _ = sample_times(wf, t0)
        t_row = t[:, 0] + 0.5 * (t[:, -1] - t[:, 0])
        t_mid = t0 + wf.dwell_time / 2
        d_mid = float(self.motion.displacement(t_mid))
        phase = -4 * np.pi * (self.motion.displacement(t_row) - d_mid) / wf.wavelength
        return Scatterers(
            self.range + d_mid,
            0.0,
            self.azimuth_deg,
            self.elevation_deg,
            math.sqrt(10 ** (self.snr_db / 10)),
            np.exp(1j * phase)[None, :],
        )


def match_beats(radar_beats, ecg_r, max_offset_frac: float = 0.3):
    """Pair radar beats with ECG beats after removing the recording's typical radar-after-R delay.

    Returns ``(pairs, delay_s)``; ``pairs`` is an ``(n, 2)`` array of (ecg_index, radar_index).
    """
    rb, er = np.asarray(radar_beats), np.asarray(ecg_r)
    if len(rb) < 3 or len(er) < 3:
        return np.zeros((0, 2), int), float("nan")
    rr = float(np.median(np.diff(er)))
    # delay of each radar beat after the preceding R peak, wrapped into one beat period
    k = np.searchsorted(er, rb) - 1
    ok = k >= 0
    lag = rb[ok] - er[k[ok]]
    ang = 2 * np.pi * lag / rr
    delay = float((np.angle(np.mean(np.exp(1j * ang))) % (2 * np.pi)) * rr / (2 * np.pi))
    pairs = []
    shifted = rb - delay
    for i, t in enumerate(er):
        j = int(np.argmin(np.abs(shifted - t)))
        if abs(shifted[j] - t) <= max_offset_frac * rr:
            pairs.append((i, j))
    pairs = np.array(pairs, int).reshape(-1, 2)
    # one radar beat per ECG beat
    if len(pairs):
        _, first = np.unique(pairs[:, 1], return_index=True)
        pairs = pairs[np.sort(first)]
    return pairs, delay


def ibi_agreement(radar_beats, ecg_r) -> dict:
    """Interval agreement (ms) for consecutive matched beats: bias, RMSE, % within 10/50 ms, coverage."""
    pairs, delay = match_beats(radar_beats, ecg_r)
    if len(pairs) < 3:
        return {
            "n": 0,
            "coverage": 0.0,
            "delay_ms": float("nan"),
            "bias_ms": float("nan"),
            "rmse_ms": float("nan"),
            "within_10ms": float("nan"),
            "within_50ms": float("nan"),
            "corr": float("nan"),
            "loa_ms": (float("nan"), float("nan")),
        }
    cons = np.flatnonzero((np.diff(pairs[:, 0]) == 1) & (np.diff(pairs[:, 1]) == 1))
    ie = np.diff(np.asarray(ecg_r))[pairs[cons, 0]]
    ir = np.diff(np.asarray(radar_beats))[pairs[cons, 1]]
    e = 1e3 * (ir - ie)
    sd = float(e.std())
    return {
        "n": int(len(e)),
        "coverage": float(len(e) / max(1, len(ecg_r) - 1)),
        "delay_ms": 1e3 * delay,
        "bias_ms": float(e.mean()),
        "rmse_ms": float(np.sqrt(np.mean(e**2))),
        "within_10ms": float(np.mean(np.abs(e) <= 10)),
        "within_50ms": float(np.mean(np.abs(e) <= 50)),
        "corr": float(np.corrcoef(ir, ie)[0, 1]) if len(e) > 2 else float("nan"),
        "loa_ms": (float(e.mean() - 1.96 * sd), float(e.mean() + 1.96 * sd)),
    }
