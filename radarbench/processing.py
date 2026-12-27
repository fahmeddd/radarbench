"""Shared processing: windows, static-clutter removal, Doppler processing.

First principles
----------------
After range compression (done by each waveform, see :mod:`radarbench.waveforms`)
every radar's data has the same three axes:

========  ==============  ==============================  =====================
Axis      Name            What changes along it            Processing gives
========  ==============  ==============================  =====================
last      range bins      echo energy vs. delay            range
middle    slow time       phase, repetition to repetition  radial velocity (FFT)
first     channels        phase, element to element        angle (see angle.py)
========  ==============  ==============================  =====================

**Why windows?** An FFT assumes the record repeats forever. A tone that does
not fit an integer number of cycles has a jump at the seam, which smears its
energy into every bin ("spectral leakage", sidelobes at -13 dB). Tapering the
ends toward zero (Hann, Hamming, ...) suppresses the sidelobes so a small drone
is not hidden under a large building's leakage, at the price of a slightly wider
peak and ~1.8 dB of SNR.

**Why remove static clutter?** The ground, buildings and the radar's own
transmit-to-receive leakage don't move, so their echo is identical every
repetition. Subtracting the average repetition removes anything perfectly
stationary (a zero-velocity notch). Caveat: a hovering drone also has near-zero
body velocity; turn this off when that matters.
"""

from __future__ import annotations

import numpy as np


def taylor_window(n: int, nbar: int = 4, sll_db: float = 35.0) -> np.ndarray:
    """Taylor window: near sidelobes held at about ``-sll_db``, falling off beyond.

    The standard radar taper: almost the narrow main lobe of a uniform window
    with controlled sidelobes. ``nbar`` sets how many sidelobes are held level.
    """
    a = np.arccosh(10 ** (sll_db / 20)) / np.pi
    s2 = nbar**2 / (a**2 + (nbar - 0.5) ** 2)
    ma = np.arange(1, nbar)
    fm = np.zeros(nbar - 1)
    for i, m in enumerate(ma):
        numer = (-1) ** (m + 1) * np.prod(1 - m**2 / s2 / (a**2 + (ma - 0.5) ** 2))
        others = np.delete(ma, i)
        denom = 2 * np.prod(1 - m**2 / others**2)
        fm[i] = numer / denom
    k = np.arange(n)
    w = 1 + 2 * (fm[:, None] * np.cos(2 * np.pi * ma[:, None] * (k - n / 2 + 0.5) / n)).sum(0)
    return w / w.max()


def chebyshev_window(n: int, sll_db: float = 60.0) -> np.ndarray:
    """Dolph-Chebyshev window: every sidelobe exactly at ``-sll_db`` (equiripple).

    For a given sidelobe level it has the narrowest possible main lobe.
    """
    if n == 1:
        return np.ones(1)
    order = n - 1
    beta = np.cosh(np.arccosh(10 ** (abs(sll_db) / 20)) / order)
    x = beta * np.cos(np.pi * np.arange(n) / n)
    p = np.empty(n)
    hi, lo, mid = x > 1, x < -1, np.abs(x) <= 1
    p[hi] = np.cosh(order * np.arccosh(x[hi]))
    p[lo] = (2 * (n % 2) - 1) * np.cosh(order * np.arccosh(-x[lo]))
    p[mid] = np.cos(order * np.arccos(x[mid]))
    if n % 2:
        w = np.real(np.fft.fft(p))
        h = (n + 1) // 2
        w = np.concatenate((w[h - 1 : 0 : -1], w[:h]))
    else:
        w = np.real(np.fft.fft(p * np.exp(1j * np.pi / n * np.arange(n))))
        h = n // 2 + 1
        w = np.concatenate((w[h - 1 : 0 : -1], w[1:h]))
    return w / w.max()


def kaiser_window(n: int, beta: float = 8.6) -> np.ndarray:
    """Kaiser window; ``beta`` trades main-lobe width for sidelobe level (8.6 gives about -63 dB)."""
    return np.kaiser(n, beta)


def _cosine_sum_window(n: int, coeffs) -> np.ndarray:
    """Symmetric cosine-sum window: sum_k (-1)^k a_k cos(2 pi k m / (n-1)), m = 0..n-1.

    The coefficients are the published 4-term values, so the window is built
    from the formula alone (no SciPy needed).
    """
    if n < 2:
        return np.ones(n)
    m = np.arange(n)
    x = 2 * np.pi * m / (n - 1)
    return sum(((-1) ** k) * a * np.cos(k * x) for k, a in enumerate(coeffs))


def blackmanharris_window(n: int) -> np.ndarray:
    """4-term Blackman-Harris window (Harris 1978): highest sidelobe about -92 dB.

    Coherent gain 0.359 and noise-equivalent bandwidth 2.00 bins; the price is a
    main peak about 2.0 bins wide, so use it when a weak target sits next to a
    very strong one.
    """
    return _cosine_sum_window(n, (0.35875, 0.48829, 0.14128, 0.01168))


def nuttall_window(n: int) -> np.ndarray:
    """4-term Nuttall window, minimum-sidelobe version (Nuttall 1981; SciPy's ``nuttall``): sidelobes about -98 dB.

    Not the continuous-first-derivative variant (whose ends are exactly zero); these ends sit at about 3.6e-4.

    Coherent gain 0.364 and noise-equivalent bandwidth 1.98 bins.
    """
    return _cosine_sum_window(n, (0.3635819, 0.4891775, 0.1365995, 0.0106411))


_WINDOWS = {
    "rect": np.ones,
    "hann": np.hanning,
    "hanning": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
    "blackmanharris": blackmanharris_window,
    "nuttall": nuttall_window,
    "taylor": taylor_window,
    "chebyshev": chebyshev_window,
    "kaiser": kaiser_window,
}


def get_window(name, n: int) -> np.ndarray:
    """Return a length-n window.

    ``name`` is a string ('rect', 'hann', 'hamming', 'blackman', 'blackmanharris',
    'nuttall', 'taylor', 'chebyshev', 'kaiser'), a tuple with parameters such as ``('taylor', 5, 40)``
    (nbar, sidelobe dB), ``('chebyshev', 80)`` or ``('kaiser', 6)``, an explicit
    array, or None (no window).
    """
    if name is None:
        return np.ones(n)
    if isinstance(name, np.ndarray):
        if len(name) != n:
            raise ValueError("window length does not match axis length")
        return name.astype(float)
    args = ()
    if isinstance(name, tuple):
        name, args = name[0], tuple(name[1:])
    try:
        fn = _WINDOWS[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown window {name!r}; choose from {sorted(_WINDOWS)}") from exc
    return np.asarray(fn(n, *args), dtype=float)


def window_loss(window: np.ndarray) -> float:
    """Linear SNR loss of a window vs. no window: N sum(w^2) / (sum w)^2 (>= 1)."""
    w = np.asarray(window, dtype=float)
    return float(len(w) * np.sum(w**2) / np.sum(w) ** 2)


def remove_static_clutter(cube: np.ndarray, axis: int = -2, weights: np.ndarray | None = None) -> np.ndarray:
    """Subtract the (optionally weighted) mean over repetitions: a zero-velocity notch.

    Pass the Doppler window as ``weights``. Then the windowed Doppler FFT of the
    result is exactly zero in the zero-velocity bin, and a strong *moving*
    target leaves almost no residue there. A plain (unweighted) mean leaks the
    moving target's rectangular-window sidelobe into the zero-velocity bin,
    which shows up as a ghost detection at v = 0 at the same range.
    """
    if weights is None:
        return cube - cube.mean(axis=axis, keepdims=True)
    w = np.asarray(weights, dtype=float)
    shape = [1] * cube.ndim
    shape[axis] = -1
    w = w.reshape(shape)
    return cube - (cube * w).sum(axis=axis, keepdims=True) / w.sum()


def remove_chirp_offset(raw: np.ndarray, order: int = 0) -> np.ndarray:
    """Subtract each chirp's mean (``order=0``) or least-squares straight line (``order=1``) along fast time.

    For FMCW samples ``(..., n_chirps, n_samples)``. Why: an echo from range R is a tone that turns
    ``R / range_resolution`` times during the chirp, so over whole turns it averages to zero. A receiver's
    offset does not turn, so the mean *is* the offset. Offset and slow receiver noise change from chirp to
    chirp, which the static-clutter notch (one mean per dwell) cannot follow; here each chirp loses its own.

    What it costs, exactly: the unwindowed DFT bin 0 becomes zero. A Hann window mixes bins -1, 0 and 1 with
    weights -1/4, 1/2, -1/4, so white noise drops to 1/3 (-4.8 dB) in range bin 0 and to 5/6 (-0.8 dB) in bins 1
    and N - 1; every other bin keeps the same number. An echo closer than about half a range bin is removed
    with the offset. ``order=1`` also removes part of bins 1 and 2, so it costs more close to the radar; it missed the
    bar on recordings (docs/validation.md section 16) and the pipeline does not offer it.
    """
    x = np.asarray(raw)
    if order not in (0, 1):
        raise ValueError("order must be 0 (mean) or 1 (straight line)")
    out = x - x.mean(axis=-1, keepdims=True)
    if order == 1:
        t = np.arange(x.shape[-1]) - 0.5 * (x.shape[-1] - 1)
        out = out - (x @ t)[..., None] * (t / (t @ t))
    return out


def chirp_offset_noise(window, n: int, n_fft: int | None = None, order: int = 0) -> np.ndarray:
    """Share of white noise power left in every range-FFT bin after :func:`remove_chirp_offset`.

    First principles: the removal deletes what the samples have in common with a few unit vectors ``q`` (the
    constant; for ``order=1`` also the straight line). Range bin k listens with ``w[n] exp(-j 2 pi k n / n_fft)``.
    White noise loses, in that bin, the part of this listening vector that lies along each ``q``::

        left[k] = 1 - sum_q |FFT(w q)[k]|^2 / sum(w^2)

    Hann window: 1/3 in bin 0, 5/6 in the two bins beside it (one of them is the last bin), 1 elsewhere.
    """
    w = get_window(window, n)
    q = [np.full(n, 1 / np.sqrt(n))]
    if order == 1:
        t = np.arange(n) - 0.5 * (n - 1)
        q.append(t / np.linalg.norm(t))
    left = 1 - sum(np.abs(np.fft.fft(w * v, int(n_fft or n))) ** 2 for v in q) / np.sum(w**2)
    return np.clip(left, 0.0, 1.0)


def mti_filter(cube: np.ndarray, order: int = 2, axis: int = -2) -> np.ndarray:
    """Moving-target-indication (MTI) canceller along slow time.

    First principles: subtracting consecutive echoes cancels anything that did
    not move between them. A 1st-order (two-pulse) canceller outputs
    ``x[m] - x[m-1]``; its gain at Doppler f is ``|2 sin(pi f T)|``, zero at
    v = 0 and largest at half the Doppler span. Cascading it ``order`` times
    (binomial weights 1, -2, 1 for order 2) widens and deepens the notch around
    zero, which also removes slowly swaying clutter (trees, sea), at the cost of
    attenuating slow targets. The output is ``order`` repetitions shorter.

    Compared with :func:`remove_static_clutter`, which removes only perfectly
    constant returns, MTI is the classic choice for clutter with a little motion.
    """
    from math import comb

    w = np.array([(-1) ** k * comb(order, k) for k in range(order + 1)], dtype=float)
    x = np.moveaxis(cube, axis, -1)
    n = x.shape[-1] - order
    if n < 1:
        raise ValueError("not enough repetitions for this MTI order")
    y = sum(w[k] * x[..., order - k : order - k + n] for k in range(order + 1))
    return np.moveaxis(y, -1, axis)


def mti_response_db(order: int, velocity, wf) -> np.ndarray:
    """Power gain (dB) of an MTI canceller of ``order`` at radial velocities (m/s)."""
    fd = 2 * np.asarray(velocity, dtype=float) / wf.wavelength
    g = np.abs(2 * np.sin(np.pi * fd * wf.pri)) ** (2 * order)
    return 10 * np.log10(np.maximum(g, 1e-30))


def doppler_process(range_cube: np.ndarray, window="hann", n_fft: int | None = None) -> np.ndarray:
    """FFT along slow time (axis -2), ordered so the Doppler axis matches the
    ascending ``Waveform.velocity_axis()`` (negative = approaching, 0 centred)."""
    m = range_cube.shape[-2]
    w = get_window(window, m)
    n_fft = int(n_fft or m)
    spec = np.fft.fft(range_cube * w[:, None], n=n_fft, axis=-2)
    return np.flip(np.fft.fftshift(spec, axes=-2), axis=-2)


def _doppler_bins(range_cube: np.ndarray, bins, window="hann", n_fft: int | None = None) -> np.ndarray:
    """``doppler_process(range_cube, window, n_fft)[..., bins, :]`` without building the reordered cube.

    The same FFT, then only the requested output bins are read from it: output bin ``j`` of
    :func:`doppler_process` (shifted so zero velocity is centred, then flipped) is FFT bin
    ``(n_fft - 1 - j - n_fft // 2) mod n_fft``. Identical numbers, one array copy less; worth it
    when only a few bins of many spectra are needed (the notch refinement looks at 5 of 255).
    """
    m = range_cube.shape[-2]
    w = get_window(window, m)
    n_fft = int(n_fft or m)
    spec = np.fft.fft(range_cube * w[:, None], n=n_fft, axis=-2)
    src = (n_fft - 1 - np.asarray(bins) - n_fft // 2) % n_fft
    return spec[..., src, :]


def clutter_notch_bins(
    doppler_window="hann", n_pulses: int = 128, n_fft: int | None = None, threshold_db: float = -1.0
) -> np.ndarray:
    """Which Doppler bins static-clutter removal suppresses (bool per bin).

    Pushes test tones through the same weighted-mean subtraction and
    :func:`doppler_process` used by the pipeline and flags bins whose response
    drops by more than ``|threshold_db|``. With a Hann window that is the
    zero-velocity bin and its two neighbours. CFAR should not use these bins as
    *training* cells, because their noise has been partly removed.
    """
    n_fft = int(n_fft or n_pulses)
    w = get_window(doppler_window, n_pulses)
    # A bin-centred tone minus its weighted mean c = W(k)/W(0) leaves, at its own
    # bin, W(0) - |W(k)|^2 / W(0); relative to W(0) the power response is:
    wk = np.abs(np.fft.fft(w, n_fft))
    resp = (1 - wk**2 / wk[0] ** 2) ** 2
    resp = np.flip(np.fft.fftshift(resp))  # same bin order as doppler_process
    return 10 * np.log10(np.maximum(resp, 1e-30)) < threshold_db


def range_doppler(
    raw: np.ndarray,
    waveform,
    range_window="hann",
    doppler_window="hann",
    static_clutter_removal: bool = True,
    range_fft_size: int | None = None,
    doppler_fft_size: int | None = None,
) -> np.ndarray:
    """Raw cube ``(n_rx, n_pulses, n_fast)`` -> complex range-Doppler cube
    ``(n_rx, n_doppler, n_range)`` for any :class:`~radarbench.waveforms.Waveform`."""
    if static_clutter_removal:
        x = remove_static_clutter(raw, axis=-2, weights=get_window(doppler_window, raw.shape[-2]))
    else:
        x = raw
    if isinstance(range_window, str) and range_window == "default":
        range_window = waveform.default_range_window
    rc = waveform.range_compress(x, range_window, range_fft_size)
    return doppler_process(rc, doppler_window, doppler_fft_size)


def noncoherent_power(rd_cube: np.ndarray) -> np.ndarray:
    """Sum |.|^2 over channels: a range-Doppler power map using all receivers.

    This is *non-coherent* integration (phases are thrown away). It does not
    need to know the target angle, so it works for every target at once. Its
    noise follows a Gamma distribution of shape ``n_rx``, which
    :mod:`radarbench.cfar` accounts for via ``n_integrated``.
    """
    return np.sum(np.abs(rd_cube) ** 2, axis=0)


def to_db(power: np.ndarray, floor: float = 1e-30) -> np.ndarray:
    """Power to dB with a small floor to avoid log(0)."""
    return 10 * np.log10(np.maximum(power, floor))


def parabolic_offset(y_m: float, y_0: float, y_p: float) -> float:
    """Vertex offset (bins, within +/-0.5) of a parabola through three points."""
    den = y_m - 2 * y_0 + y_p
    if den >= 0:
        return 0.0
    return float(np.clip(0.5 * (y_m - y_p) / den, -0.5, 0.5))
