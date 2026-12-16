"""CFAR (Constant False Alarm Rate) detectors, 1-D and 2-D.

First principles
----------------
A detector asks, cell by cell: "is this bigger than noise alone would make
it?" A fixed threshold fails because the noise level changes with range,
weather, interference and clutter. CFAR instead *estimates* the local noise
from the cells around the cell under test (CUT) and sets

    threshold = alpha * noise_estimate

::

    [train][train][guard][ CUT ][guard][train][train]

* **Training cells** sample the local noise.
* **Guard cells** sit between them and the CUT so a target's own spread-out
  energy does not inflate the noise estimate.
* **alpha** is chosen so that, when only noise is present, the probability of
  a false alarm equals the requested ``pfa``. Because noise power after an FFT
  follows a known distribution, alpha can be computed exactly (CA) or
  numerically (OS, GO, SO) rather than guessed.

Variants
--------
* **CA** (cell averaging): mean of the training cells. Best in uniform noise;
  hurt by a second target in the training window (masking) and by clutter edges.
* **OS** (ordered statistic): the k-th smallest training cell. Robust to a few
  interfering targets; slightly worse in perfectly uniform noise.
* **GO / SO** (greatest-of / smallest-of, 1-D): compute the mean on each side
  separately; GO resists false alarms at clutter edges, SO resists masking.
* **Log-CFAR** (``method="log"`` / :func:`log_cfar_2d`): cell-averaging on
  ``log(power)``, whose exponential is the **geometric mean** of the training
  cells. Because a single strong neighbour grows slowly under a logarithm,
  a 30 dB interferer in the training window pulls the geometric mean up much
  less than the arithmetic mean, preventing target masking while costing little
  loss in uniform noise (Richards, *Fundamentals of Radar Signal Processing*,
  2nd ed.).

Noise statistics and ``n_integrated``
-------------------------------------
In one complex FFT bin, noise power is exponentially distributed. If you sum
power over K receive channels (non-coherent integration), it becomes
Gamma(K)-distributed instead, with a lighter tail. Pass ``n_integrated=K`` so
alpha is computed for the right distribution.

How alpha is computed here (no guessing, no tables)
---------------------------------------------------
If the CUT is Gamma(K) noise, the chance it exceeds a fixed level z is
``Q(K, z) = exp(-z) * sum_{i<K} z^i / i!``. The threshold ``alpha * s`` is itself
random (``s`` is the noise estimate), so

    Pfa(alpha) = E_s[ Q(K, alpha * s) ]

For CA this expectation has a closed form. For OS/GO/SO the density of ``s``
is known exactly from order statistics (the k-th smallest of N cells, or the
larger/smaller of two side means), so the expectation is a one-dimensional
integral, evaluated numerically on a fine logarithmic grid in milliseconds.
Alpha is then found by bisection.

Known approximations: windowed FFT bins are slightly correlated, which reduces
the effective number of training cells, and edge cells use reflected padding.
Both shift the real Pfa a little; measure it on noise-only data if it matters.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import accel

# --------------------------------------------------------------------------
# alpha (threshold multiplier) from Pfa
# --------------------------------------------------------------------------


def _gamma_q(k: int, z):
    """Upper regularized incomplete gamma for integer k: P(Gamma(k,1) > z)."""
    z = np.asarray(z, dtype=float)
    term = np.ones_like(z)
    total = np.ones_like(z)
    for i in range(1, k):
        term = term * z / i
        total = total + term
    return np.exp(-z) * total


def _solve_decreasing(f, target: float) -> float:
    """Find x >= 0 with f(x) = target for a decreasing f with f(0) = 1."""
    lo, hi = 0.0, 1.0
    while f(hi) > target:
        hi *= 2
        if hi > 1e12:
            raise RuntimeError("could not bracket alpha")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * hi:  # far below any physical meaning; saves ~150 evaluations
            break
    return 0.5 * (lo + hi)


def pfa_ca(alpha: float, n_train: int, n_integrated: int = 1) -> float:
    """Exact Pfa of CA-CFAR for Gamma(K) noise with threshold alpha * mean."""
    k, m = n_integrated, n_train * n_integrated
    beta = alpha / n_train
    total = 0.0
    for i in range(k):
        log_c = math.lgamma(m + i) - math.lgamma(m) - math.lgamma(i + 1)
        total += math.exp(log_c + i * math.log(beta) - (m + i) * math.log1p(beta)) if beta > 0 else (
            1.0 if i == 0 else 0.0)
    return total


@lru_cache(maxsize=1024)
def alpha_ca(n_train: int, pfa: float, n_integrated: int = 1) -> float:
    """Threshold multiplier for CA-CFAR. For K=1 this is N (Pfa^(-1/N) - 1)."""
    if n_integrated == 1:
        return n_train * (pfa ** (-1.0 / n_train) - 1.0)
    return _solve_decreasing(lambda a: pfa_ca(a, n_train, n_integrated), pfa)


def pfa_os_exact(alpha: float, n_train: int, k: int) -> float:
    """Exact Pfa of OS-CFAR for exponential noise (K=1), k-th smallest cell."""
    p = 1.0
    for i in range(k):
        p *= (n_train - i) / (n_train - i + alpha)
    return p


def _mc_alpha(sampler, pfa: float, n_integrated: int, n_mc: int, seed: int) -> float:
    """Monte-Carlo alpha (kept as an independent cross-check for the tests)."""
    rng = np.random.default_rng(seed)
    s = sampler(rng, n_mc)
    return _solve_decreasing(lambda a: float(np.mean(_gamma_q(n_integrated, a * s))), pfa)


_LOG_FLOOR = 1e-300


@lru_cache(maxsize=1024)
def _alpha_log_int(n_train: int, pfa: float, n_integrated: int = 1,
                   n_mc: int = 50_000, seed: int = 0) -> float:
    """Calibrate log-CFAR multiplier for ``n_train`` independent Gamma(K, 1) cells."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(n_mc)
    rem = n_train
    while rem > 0:
        b = min(rem, 32)
        acc += np.log(np.maximum(rng.gamma(n_integrated, 1.0, size=(b, n_mc)), _LOG_FLOOR)).sum(axis=0)
        rem -= b
    s = np.exp(acc / n_train)
    return _solve_decreasing(lambda a: float(np.mean(_gamma_q(n_integrated, a * s))), pfa)


def alpha_log(n_train: float, pfa: float, n_integrated: int = 1) -> float:
    """Threshold multiplier for log-CFAR (CA-CFAR on log-detected power).

    For linear threshold ``threshold = alpha * geometric_mean(training)``, i.e.
    detecting when ``log(x) - mean(log(training)) > log(alpha)``, so pure
    Gamma(K, 1) noise yields the requested ``pfa``. Fractional ``n_train`` (from
    correlated-cell ``cell_efficiency``) interpolates logarithmically between
    adjacent integer cell counts.
    """
    n_lo = max(1, math.floor(n_train))
    n_hi = max(1, math.ceil(n_train))
    if n_lo == n_hi:
        return _alpha_log_int(n_lo, pfa, n_integrated)
    a_lo = math.log(_alpha_log_int(n_lo, pfa, n_integrated))
    a_hi = math.log(_alpha_log_int(n_hi, pfa, n_integrated))
    frac = n_train - n_lo
    return math.exp(a_lo + frac * (a_hi - a_lo))


def _log_gamma_cdf_sf(k: int, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log P(G <= z) and log P(G > z) for G ~ Gamma(k, 1), integer k, stable for all z > 0.

    P(G > z) = exp(-z) sum_{i<k} z^i/i!  (the Poisson identity). Its complement
    P(G <= z) = exp(-z) sum_{i>=k} z^i/i! is summed directly where it is small
    (z below about k), so tiny probabilities do not vanish in 1 - (almost 1).
    """
    z = np.asarray(z, dtype=float)
    shape = z.shape
    z = z.ravel()
    i = np.arange(k)
    lg_i = np.array([math.lgamma(j + 1) for j in i])[:, None]
    # lower tail as a series, enough terms for z up to ~k + 12 sqrt(k) + 40
    j = np.arange(k, k + int(4 * k + 400))
    lg_j = np.array([math.lgamma(x + 1) for x in j])[:, None]
    log_cdf = np.empty_like(z)
    log_sf_out = np.empty_like(z)
    # Evaluated in blocks of grid points (speed only: every grid point is independent,
    # so the numbers are bit-identical). One block's (terms x points) temporaries fit
    # in the processor cache instead of streaming ~40 MB arrays through main memory.
    for s0 in range(0, z.size, _LOG_GAMMA_BLOCK):
        zb = z[s0: s0 + _LOG_GAMMA_BLOCK]
        lz = np.log(zb)
        log_terms = i[:, None] * lz[None, :] - lg_i
        m = log_terms.max(axis=0)
        log_sf = -zb + m + np.log(np.exp(log_terms - m).sum(axis=0))
        lt = j[:, None] * lz[None, :] - lg_j
        m2 = lt.max(axis=0)
        d = lt - m2
        # Terms more than e^-750 below a column's largest are exactly 0.0 after exp()
        # (below the smallest double), and adding 0.0 changes no sum, so only the rows
        # where some column is above that level are exponentiated. Bit-identical,
        # and it skips most of the 4k + 400 rows for the many small z of the grid.
        live = np.flatnonzero((d >= -750.0).any(axis=1))
        rows = d[live[0]: live[-1] + 1]
        log_cdf_series = -zb + m2 + np.log(np.exp(rows).sum(axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            log_cdf_compl = np.log1p(-np.exp(np.minimum(log_sf, 0.0)))
        log_cdf[s0: s0 + _LOG_GAMMA_BLOCK] = np.where(log_sf < math.log(0.5), log_cdf_compl, log_cdf_series)
        log_sf_out[s0: s0 + _LOG_GAMMA_BLOCK] = np.minimum(log_sf, 0.0)
    return log_cdf.reshape(shape), log_sf_out.reshape(shape)


_LOG_GAMMA_BLOCK = 512
"""Grid points per block in :func:`_log_gamma_cdf_sf` (cache-sized; does not change results)."""


GRID_LOW = 1e-14
"""Lower end of the quadrature grid, as a fraction of the density's scale."""


def _estimate_density_grid(log_pdf_fn, scale: float, n: int = 12000):
    """Grid s and quadrature weights w (sum 1) for a noise-estimate density on s > 0.

    The density is evaluated in log space on a logarithmic grid from
    ``GRID_LOW * scale`` to ``30 * scale``, then normalised, so sum(w * g(s))
    approximates E[g(s)] for any smooth g.

    Why the grid must reach so low: at a small Pfa the threshold multiplier alpha
    is large, so ``Q(K, alpha s)`` is negligible unless the noise estimate s is
    tiny. The *rare* small-s tail of the estimate's density then decides Pfa
    (e.g. smallest-of CFAR with one cell per side, Pfa 1e-6, needs s ~ 1e-6). Mass
    below the grid is at most the estimate's CDF there, which grows like s^K or
    faster near 0, so a lower end of 1e-14 x scale is safe for any Pfa >= 1e-12.
    (An earlier version stopped at 1e-4 x scale and under-estimated alpha 50-fold
    for SO with n_side = 1; reviewer finding C5.)
    """
    u = np.linspace(math.log(scale * GRID_LOW), math.log(scale * 30.0), n)
    s = np.exp(u)
    lp = log_pdf_fn(s) + u  # ds = s du on a log grid
    w = np.exp(lp - lp.max())
    return s, w / w.sum()


def _alpha_from_density(s: np.ndarray, w: np.ndarray, pfa: float, n_integrated: int) -> float:
    """Solve E_s[Q(K, alpha s)] = pfa by bisection, the expectation as a weighted sum."""
    return _solve_decreasing(lambda a: float(np.dot(w, _gamma_q(n_integrated, a * s))), pfa)


def pfa_os(alpha: float, n_train: int, k: int, n_integrated: int = 1) -> float:
    """Pfa of OS-CFAR (k-th smallest of ``n_train`` cells) for Gamma(K) noise, by exact quadrature.

    First principles: each training cell is Gamma(K) noise with CDF F. The k-th
    smallest of N such cells has density
    ``N!/((k-1)!(N-k)!) F(s)^(k-1) (1-F(s))^(N-k) f(s)``, a textbook order-statistic
    result. Averaging the CUT's exceedance probability Q(K, alpha s) over that
    density gives Pfa. For K = 1 this reproduces the closed form
    prod_i (N-i)/(N-i+alpha) (Rohling 1983).
    """
    s, w = _os_grid(n_train, k, n_integrated)
    return float(np.dot(w, _gamma_q(n_integrated, alpha * s)))


@lru_cache(maxsize=512)
def _os_grid(n_train: float, k: float, n_integrated: int):
    K = n_integrated
    lognorm = math.lgamma(n_train + 1) - math.lgamma(k) - math.lgamma(n_train - k + 1) - math.lgamma(K)

    def log_pdf(s):
        log_cdf, log_sf = _log_gamma_cdf_sf(K, s)
        return lognorm + (k - 1) * log_cdf + (n_train - k) * log_sf + (K - 1) * np.log(s) - s

    return _estimate_density_grid(log_pdf, float(K))


@lru_cache(maxsize=1024)
def alpha_os(n_train: int, k: int, pfa: float, n_integrated: int = 1,
             n_mc: int = 200_000, seed: int = 0) -> float:
    """Threshold multiplier for OS-CFAR using the k-th smallest training cell (1-based).

    K = 1 uses the closed form; K > 1 an exact numerical integral over the
    order-statistic density (see :func:`pfa_os`), which takes milliseconds.
    ``n_train`` and ``k`` may be non-integer (an effective cell count), which
    uses the integral with factorials replaced by gamma functions.
    (Earlier versions simulated 200 000 noise estimates per (n, k) pair, about
    3 s each, which made a CFAR's first frame take tens of seconds; ``n_mc`` and
    ``seed`` are accepted for backward compatibility and ignored.)
    """
    if not 1 <= k <= n_train:
        raise ValueError("k must be between 1 and n_train")
    integer = float(n_train).is_integer() and float(k).is_integer()
    if n_integrated == 1 and integer:
        return _solve_decreasing(lambda a: pfa_os_exact(a, int(n_train), int(k)), pfa)
    if n_integrated == 1:  # the same product written with gamma functions (valid for real N, k)
        n, kk = float(n_train), float(k)
        c = math.lgamma(n + 1) - math.lgamma(n - kk + 1)
        return _solve_decreasing(
            lambda a: math.exp(c + math.lgamma(n - kk + 1 + a) - math.lgamma(n + 1 + a)), pfa)
    # Non-integer n_train / k: an *effective* number of independent cells (see
    # effective_cells); the order-statistic density is still defined, with the
    # factorials written as gamma functions.
    s, w = _os_grid(n_train, k, n_integrated)
    return _alpha_from_density(s, w, pfa, n_integrated)


@lru_cache(maxsize=256)
def alpha_go_so(n_side: int, pfa: float, mode: str, n_integrated: int = 1,
                n_mc: int = 200_000, seed: int = 0) -> float:
    """Threshold multiplier for GO-/SO-CFAR with ``n_side`` training cells per side.

    Each side's mean is m = Gamma(K n, 1)/n (a sum of n Gamma(K) cells). For two
    independent sides with CDF G and density g, the larger has density
    2 g G (GO) and the smaller 2 g (1 - G) (SO); alpha follows by exact
    quadrature as for OS. ``n_mc``/``seed`` are ignored (backward compatibility).
    """
    if mode not in ("go", "so"):
        raise ValueError("mode must be 'go' or 'so'")
    m = n_integrated * n_side

    def log_pdf(x):  # x = sum over one side (Gamma(m)); s = x / n_side
        log_cdf, log_sf = _log_gamma_cdf_sf(m, x)
        base = math.log(2) + (m - 1) * np.log(x) - x - math.lgamma(m)
        return base + (log_cdf if mode == "go" else log_sf)

    x, w = _estimate_density_grid(log_pdf, float(m))
    return _alpha_from_density(x / n_side, w, pfa, n_integrated)


# --------------------------------------------------------------------------
# detectors
# --------------------------------------------------------------------------


@dataclass
class CFARResult:
    """Output of a CFAR detector. All arrays have the shape of the input."""

    mask: np.ndarray
    threshold: np.ndarray
    noise: np.ndarray
    alpha: float | np.ndarray  # array when some cells were excluded from training
    n_train: int | np.ndarray


def _gamma_quantile(k: int, upper: float) -> float:
    """z with P(Gamma(k,1) > z) = upper (integer k)."""
    lo, hi = 0.0, float(k) + 10.0 * math.sqrt(k) + 50.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if float(_gamma_q(k, mid)) > upper:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@lru_cache(maxsize=1024)
def _log_gamma_iqr(k: int) -> float:
    """Interquartile range of log(Gamma(k)): a scale-free measure of how rough the noise is."""
    return math.log(_gamma_quantile(k, 0.25) / _gamma_quantile(k, 0.75))


N_INTEGRATED_MAX = 300
"""Largest averaging :func:`estimate_n_integrated` reports (noise that smooth is nearly constant)."""


def estimate_n_integrated(power: np.ndarray, *, window: tuple[int, int] = (9, 21),
                          exclude: np.ndarray | None = None, wrap: tuple[bool, bool] = (True, False)) -> int:
    """How many independent looks a noise power map averages, measured from the map itself.

    First principles: the power in one complex FFT cell of pure noise is
    exponentially distributed, which is very spiky (it exceeds 4.6x its mean 1% of
    the time). Summing K independent looks (receive channels, chirps, frames) gives
    a Gamma(K) distribution, which gets smoother as K grows. A CFAR's threshold
    multiplier depends on K (``n_integrated``): set K too low and the threshold
    guards against spikes that are not there, so far fewer false alarms *and*
    weaker detections than designed; set it too high and false alarms climb.

    For raw data K is known (the channels you summed). For a map someone else made
    (a public dataset's range-Doppler images, a radar's on-chip output) it often is
    not: the publicly released CARRADA maps, for example, look like 23-27 looks,
    not the radar's 8 channels. This estimates K from the map:

    1. divide every cell by the mean of the ``window`` = (Doppler, range) cells
       around it, which removes slow level changes (range fall-off, gain drift)
       and leaves noise with mean 1;
    2. take the interquartile range of the log of that ratio, a measure of
       roughness that ignores scale and is barely moved by the few cells that hold
       real targets (they sit in the top quartile whatever their strength);
    3. return the K whose Gamma(K) has the same log interquartile range.

    ``power`` is one map ``(n_doppler, n_range)`` or a stack ``(..., n_doppler, n_range)``
    (more frames give a steadier answer). ``exclude`` (bool, broadcastable to
    ``power``) marks cells to leave out, e.g. the zero-velocity rows. Windowing
    correlates neighbouring cells but does not change each cell's distribution, so
    it does not bias this estimate. Returns an integer from 1 to
    :data:`N_INTEGRATED_MAX`.
    """
    p = np.asarray(power, dtype=float)
    if p.ndim < 2:
        raise ValueError("power must have at least two axes (Doppler, range)")
    def local_mean(x):
        for axis, w, wr in ((-2, window[0], wrap[0]), (-1, window[1], wrap[1])):
            half = max(int(w) // 2, 1)
            ax = x.ndim + axis
            x = _box_sum_1d(_pad_axis(x, half, ax, wr), half, ax) / (2 * half + 1)
        return x

    # Strong targets would inflate the local mean around them and make their
    # neighbours look unusually quiet, widening the spread (reading K too low).
    # So cells well above their surroundings are replaced by the local mean before
    # it is recomputed (three times). The cut can be low (4x): noise spikes it
    # replaces only lower the local mean by the same few per cent everywhere, and
    # the spread measure below ignores scale, so only *uneven* distortions (targets,
    # sidelobe ridges) matter, and those are what it removes.
    bg = local_mean(p)
    for _ in range(3):
        with np.errstate(divide="ignore", invalid="ignore"):
            bg = local_mean(np.where(p > 4.0 * bg, bg, p))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = p / bg
    ok = np.isfinite(z) & (z > 0)
    if exclude is not None:
        ok &= ~np.broadcast_to(np.asarray(exclude, dtype=bool), p.shape)
    if ok.sum() < 100:
        raise ValueError("need at least 100 usable cells to estimate n_integrated")
    q25, q75 = np.percentile(np.log(z[ok]), [25, 75])
    iqr = q75 - q25
    lo, hi = 1, N_INTEGRATED_MAX
    if iqr >= _log_gamma_iqr(lo):
        return lo
    if iqr <= _log_gamma_iqr(hi):
        return hi
    while hi - lo > 1:  # _log_gamma_iqr decreases with k
        mid = (lo + hi) // 2
        if _log_gamma_iqr(mid) > iqr:
            lo = mid
        else:
            hi = mid
    return lo if abs(_log_gamma_iqr(lo) - iqr) <= abs(_log_gamma_iqr(hi) - iqr) else hi


def _pad_axis(x: np.ndarray, pad: int, axis: int, wrap: bool) -> np.ndarray:
    width = [(0, 0)] * x.ndim
    width[axis] = (pad, pad)
    return np.pad(x, width, mode="wrap" if wrap else "reflect")


def _box_sum_1d(x: np.ndarray, half: int, axis: int) -> np.ndarray:
    """Sum over windows of length 2*half+1 along axis; output shrinks by 2*half."""
    c = np.cumsum(x, axis=axis)
    zero_shape = list(x.shape)
    zero_shape[axis] = 1
    c = np.concatenate([np.zeros(zero_shape), c], axis=axis)
    n = x.shape[axis] - 2 * half
    sl_hi = [slice(None)] * x.ndim
    sl_lo = [slice(None)] * x.ndim
    sl_hi[axis] = slice(2 * half + 1, 2 * half + 1 + n)  # slices are views: no index arrays, no copies
    sl_lo[axis] = slice(0, n)
    return c[tuple(sl_hi)] - c[tuple(sl_lo)]


def is_integer_map(power) -> bool:
    """True when every value is a non-negative whole number (an FPGA's quantised output)."""
    p = np.asarray(power)
    if p.size == 0:
        return False
    if np.issubdtype(p.dtype, np.integer):
        return bool(p.min() >= 0)
    with np.errstate(invalid="ignore"):
        head = p.ravel()[:64]  # a float map almost always fails here: skip the full-map passes
        if not np.all(head == np.floor(head)):
            return False
        return bool(np.all(np.isfinite(p)) and p.min() >= 0 and np.all(p == np.floor(p)) and p.max() > 0)


def dequantise(power, mode="auto", seed: int = 0) -> np.ndarray:
    """Undo the statistical damage of integer (LSB) quantisation before CFAR.

    Why: a ready-made power map from an FPGA (e.g. AERIS-10) holds whole numbers,
    usually *truncated* (floor). When the noise is only a few LSB, truncation
    biases every cell low by ~0.5 LSB and piles probability onto exact 0, 1, 2 ...
    The noise estimate (the mean, or the k-th smallest cell, which is often
    exactly 0) then comes out too low, while alpha was derived for continuous
    Gamma noise, so false alarms explode (OS: Pfa 0.13 instead of 1e-4 at a
    0.5 LSB noise floor; CA and OS ~9x design at 2 LSB).

    Fix (textbook *subtractive-free dither*): a truncated value n only says the
    true value was somewhere in [n, n+1). Adding an independent Uniform[0, 1)
    sample puts it back at a random point of that interval, so the map is
    continuous again with the right mean and nearly the right distribution
    (exact for noise that is flat within one LSB, i.e. a floor of >~1 LSB).
    Measured Pfa returns to design for noise floors of 1 LSB and above, and
    stays *below* design for coarser maps. A fixed ``seed`` keeps runs repeatable.

    ``mode``: "auto" (dither only if :func:`is_integer_map`), "floor" (always,
    for truncated data), "round" (Uniform[-0.5, 0.5), for round-to-nearest data),
    or None (leave as is).
    """
    p = np.asarray(power, dtype=float)
    if mode is None:
        return p
    if mode == "auto":
        if not is_integer_map(power):
            return p
        mode = "floor"
    if mode not in ("floor", "round"):
        raise ValueError("dequantise mode must be 'auto', 'floor', 'round' or None")
    med = float(np.median(p))
    if med < 1.0:
        warnings.warn(
            f"the power map is integer-valued with a median of {med:g} LSB: it is too coarsely quantised "
            "for exact CFAR statistics. Dithering keeps false alarms at or below the requested Pfa, but "
            "weak targets are lost. Scale the data up before quantising (or export more bits) if you can.",
            stacklevel=3)
    u = np.random.default_rng(seed).random(p.shape)
    return p + (u if mode == "floor" else u - 0.5)


def cfar_1d(
    x: np.ndarray,
    guard: int = 2,
    train: int = 8,
    pfa: float = 1e-6,
    method: str = "ca",
    k_frac: float = 0.75,
    n_integrated: int = 1,
    wrap: bool = False,
) -> CFARResult:
    """CFAR along a single power profile ``x`` (power, not dB).

    ``guard`` and ``train`` are cells on *each* side. ``method`` is one of
    'ca', 'os', 'go', 'so', or 'log'.

    For ``method="log"`` (log-CFAR), the noise estimate in log space is the
    mean of ``log(training cells)`` and detections satisfy
    ``log(x) - noise_estimate > log(alpha)``. Averaging logs takes the
    **geometric mean** of the training cells instead of their arithmetic mean:
    because a logarithm compresses huge peaks, one strong neighbouring target or
    interferer drags the threshold upward far less than in CA-CFAR, resisting
    target masking while preserving a constant false-alarm rate in uniform
    noise (stored ``noise`` and ``threshold`` are converted back to linear power
    via ``exp`` so callers and plots stay in consistent units).
    """
    x = dequantise(x, "auto")
    o = guard + train
    p = _pad_axis(x, o, 0, wrap)
    win = sliding_window_view(p, 2 * o + 1)  # (n, 2o+1)
    lead = win[:, :train]
    lag = win[:, train + 2 * guard + 1:]
    method = method.lower()
    if method == "ca":
        noise = (lead.sum(1) + lag.sum(1)) / (2 * train)
        alpha = alpha_ca(2 * train, pfa, n_integrated)
    elif method in ("go", "so"):
        f = np.maximum if method == "go" else np.minimum
        noise = f(lead.mean(1), lag.mean(1))
        alpha = alpha_go_so(train, pfa, method, n_integrated)
    elif method == "os":
        cells = np.concatenate([lead, lag], axis=1)
        k = max(1, min(2 * train, int(round(k_frac * 2 * train))))
        noise = np.partition(cells, k - 1, axis=1)[:, k - 1]
        alpha = alpha_os(2 * train, k, pfa, n_integrated)
    elif method == "log":
        cells = np.concatenate([lead, lag], axis=1)
        noise_log = np.log(np.maximum(cells, _LOG_FLOOR)).mean(axis=1)
        alpha = alpha_log(2 * train, pfa, n_integrated)
        mask = np.log(np.maximum(x, _LOG_FLOOR)) - noise_log > math.log(alpha)
        noise = np.exp(noise_log)
        thr = alpha * noise
        return CFARResult(mask, thr, noise, alpha, 2 * train)
    else:
        raise ValueError("method must be 'ca', 'os', 'go', 'so' or 'log'")
    thr = alpha * noise
    return CFARResult(x > thr, thr, noise, alpha, 2 * train)


def _pad2(power, outer, wrap):
    p = _pad_axis(power, outer[0], 0, wrap[0])
    return _pad_axis(p, outer[1], 1, wrap[1])


def ring_offsets(guard: tuple[int, int], train: tuple[int, int]) -> np.ndarray:
    """(doppler, range) offsets of the training cells of a 2-D CFAR ring, shape (N, 2)."""
    gd, gr = guard
    od, orr = gd + train[0], gr + train[1]
    dd, rr = np.meshgrid(np.arange(-od, od + 1), np.arange(-orr, orr + 1), indexing="ij")
    ring = ~((np.abs(dd) <= gd) & (np.abs(rr) <= gr))
    return np.column_stack([dd[ring], rr[ring]])


def effective_cells(offsets: np.ndarray, rho_doppler, rho_range=None) -> float:
    """Number of *independent* noise samples equivalent to a set of correlated training cells.

    First principles: a CFAR's threshold multiplier alpha assumes its N training
    cells are independent noise samples, so that their average wobbles by
    1/sqrt(N). A tapered FFT window (Hann, ...) makes neighbouring bins share
    noise: the average of N correlated cells wobbles *more*, as if fewer cells
    had been averaged, so the threshold dips more often and Pfa comes out too high
    (with a Hann Doppler window and the 16-cell CW ring: ~2x at Pfa 1e-3, ~4x at
    1e-4).

    For complex Gaussian noise the *power* correlation of two cells is
    ``|r|^2``, where r is their amplitude correlation. The variance of a sum of N
    equal-variance cells is ``var * sum_ij rho_ij``, the same as N_eff independent
    cells with

        N_eff = N^2 / sum_ij rho_ij          (rho_ii = 1)

    (the textbook "effective number of independent samples", e.g. Bendat & Piersol,
    used here by moment matching: the estimate is modelled as Gamma(N_eff K) / N_eff).
    ``rho_doppler[l]`` / ``rho_range[l]`` give the power correlation at bin lag l
    (l = 0, 1, ...; missing lags count as 0) and the 2-D correlation is their
    product, since range and Doppler are processed by separate FFTs.
    """
    off = np.asarray(offsets, dtype=int).reshape(-1, 2)
    n = len(off)
    if n == 0:
        return 0.0

    def lookup(rho, lag):
        if rho is None:
            return (lag == 0).astype(float)
        rho = np.asarray(rho, dtype=float)
        lag = np.abs(lag)
        return np.where(lag < len(rho), rho[np.minimum(lag, len(rho) - 1)], 0.0)

    dd = off[:, 0][:, None] - off[:, 0][None, :]
    dr = off[:, 1][:, None] - off[:, 1][None, :]
    total = float((lookup(rho_doppler, dd) * lookup(rho_range, dr)).sum())
    return min(float(n), n * n / total)


def _eff(n, efficiency: float) -> float:
    """Effective cell count, rounded so threshold tables stay cacheable."""
    return float(n) if efficiency >= 1.0 else max(1.0, round(float(n) * efficiency, 3))


def _alpha_os_eff(n: int, k: int, pfa: float, n_integrated: int, efficiency: float) -> float:
    if efficiency >= 1.0:
        return alpha_os(n, k, pfa, n_integrated)
    ne = _eff(n, efficiency)
    ke = min(ne, max(1.0, round(k * efficiency, 3)))
    return alpha_os(ne, ke, pfa, n_integrated)


def _alpha_map(n_map: np.ndarray, fn) -> np.ndarray:
    """Evaluate alpha once per distinct training-cell count."""
    out = np.full(n_map.shape, np.inf)
    for n in np.unique(n_map):
        if n >= 1:
            out[n_map == n] = fn(int(n))
    return out


MIN_TRAIN_FRACTION = 0.25
"""With ``exclude``, a cell left with fewer than this fraction of its training
cells uses the ordinary (un-excluded) ring instead; see :func:`_merge_starved`."""


def _merge_starved(res: CFARResult, full_fn, n_full: int, min_train_fraction: float) -> CFARResult:
    """Give cells that the exclusion starved of training cells the full-ring threshold.

    Why this is needed, from first principles: a CFAR threshold is
    ``alpha * (average of the training cells)``. Excluding cells from training
    (e.g. the zero-velocity rows a clutter filter emptied) is right when only a
    few are lost: those cells hold no real noise and would pull the estimate down.
    But a wide notch (a 3-pulse MTI canceller removes ~20 Doppler rows) can cover
    the *entire* training ring of the cells in its middle. With zero training cells
    the noise estimate is 0/0 and alpha (for N = 0 cells) is infinite, so the
    threshold is NaN: the cell can never be detected and plots break. With only a
    handful of cells left, alpha becomes huge (few samples = an unreliable estimate
    = a big safety factor) and the cell is nearly blind anyway.

    Such *starved* cells (fewer than ``min_train_fraction`` of the full ring) fall
    back to the ordinary ring. Its estimate is biased low by the quiet notch cells,
    so their false-alarm rate is somewhat above ``pfa``; that is the honest price of
    being able to see a strong slow target that the filter only attenuated, instead
    of being guaranteed blind there. ``res.n_train`` then reports the full count.
    """
    n_tr = np.asarray(res.n_train)
    starved = n_tr < max(1.0, min_train_fraction * n_full)
    if not np.any(starved):
        return res
    full = full_fn()
    shape = res.mask.shape
    thr, noise = res.threshold.copy(), res.noise.copy()
    alpha = np.broadcast_to(np.asarray(res.alpha, dtype=float), shape).copy()
    n_train = np.broadcast_to(n_tr, shape).copy()
    thr[starved] = np.broadcast_to(full.threshold, shape)[starved]
    noise[starved] = np.broadcast_to(full.noise, shape)[starved]
    alpha[starved] = full.alpha
    n_train[starved] = full.n_train
    return CFARResult(res.mask.copy(), thr, noise, alpha, n_train)


def ca_cfar_2d(
    power: np.ndarray,
    guard: tuple[int, int] = (2, 2),
    train: tuple[int, int] = (4, 8),
    pfa: float = 1e-6,
    n_integrated: int = 1,
    wrap: tuple[bool, bool] = (True, False),
    exclude: np.ndarray | None = None,
    min_train_fraction: float = MIN_TRAIN_FRACTION,
    cell_efficiency: float = 1.0,
    dequantise_mode="auto",
) -> CFARResult:
    """2-D cell-averaging CFAR on a (Doppler, range) power map.

    ``guard`` and ``train`` give cells on each side as (doppler, range).
    ``wrap`` says which axes are circular: Doppler is (velocity aliases), range
    is not. Uses separable running sums, so cost does not grow with window size.

    ``exclude`` (bool, same shape) marks cells that must not be used as
    training cells, e.g. the zero-velocity rows emptied by static-clutter
    removal. Those artificially quiet cells would otherwise drag the noise
    estimate down and raise the false-alarm rate. Excluded cells can still be
    *detected*; alpha is recomputed for each cell's actual number of training
    cells, so ``alpha`` and ``n_train`` are then arrays. A cell left with fewer
    than ``min_train_fraction`` of its training cells falls back to the full ring
    (so a threshold is never NaN; see :func:`_merge_starved` for why).

    ``cell_efficiency`` = N_eff / N (<= 1) for windowed, hence correlated, bins:
    alpha is computed for ``N * cell_efficiency`` independent cells (see
    :func:`effective_cells`). 1.0 (default) assumes independent cells.

    ``dequantise_mode``: an integer-valued map (FPGA output) is dithered first
    (see :func:`dequantise`); the mask then refers to the dithered map.
    """
    power = dequantise(power, dequantise_mode)
    gd, gr = guard
    od, orr = gd + train[0], gr + train[1]

    def ring_sum(a):
        pa = _pad2(a, (od, orr), wrap)
        outer = _box_sum_1d(_box_sum_1d(pa, od, 0), orr, 1)
        src = pa[od - gd: pa.shape[0] - (od - gd), orr - gr: pa.shape[1] - (orr - gr)]
        inner = _box_sum_1d(_box_sum_1d(src, gd, 0), gr, 1)
        return outer - inner

    n_full = (2 * od + 1) * (2 * orr + 1) - (2 * gd + 1) * (2 * gr + 1)
    if exclude is None:
        noise = ring_sum(power) / n_full
        alpha = alpha_ca(_eff(n_full, cell_efficiency), pfa, n_integrated)
        n_train = n_full
    else:
        valid = (~np.asarray(exclude, dtype=bool)).astype(float)
        n_train = np.rint(ring_sum(valid)).astype(int)
        noise = ring_sum(power * valid) / np.maximum(n_train, 1)
        alpha = _alpha_map(n_train, lambda n: alpha_ca(_eff(n, cell_efficiency), pfa, n_integrated))
    with np.errstate(invalid="ignore"):
        thr = alpha * noise
    res = CFARResult(power > thr, thr, noise, alpha, n_train)
    if exclude is not None:
        res = _merge_starved(res, lambda: ca_cfar_2d(power, guard, train, pfa, n_integrated, wrap,
                                                           cell_efficiency=cell_efficiency, dequantise_mode=None),
                             n_full, min_train_fraction)
        res.mask = power > res.threshold
    return res


def os_cfar_2d(
    power: np.ndarray,
    guard: tuple[int, int] = (2, 2),
    train: tuple[int, int] = (4, 8),
    pfa: float = 1e-6,
    k_frac: float = 0.75,
    n_integrated: int = 1,
    wrap: tuple[bool, bool] = (True, False),
    exclude: np.ndarray | None = None,
    min_train_fraction: float = MIN_TRAIN_FRACTION,
    cell_efficiency: float = 1.0,
    dequantise_mode="auto",
) -> CFARResult:
    """2-D ordered-statistic CFAR: noise = k-th smallest training cell.

    ``k_frac`` picks k as a fraction of the training cells (0.75 is common).
    ``exclude``, ``min_train_fraction`` and ``cell_efficiency`` work as in
    :func:`ca_cfar_2d` (for OS, alpha uses the k-th of N_eff cells, k scaled alike). Processed one Doppler row at a
    time to keep memory small. The selection itself runs in :mod:`radarbench.accel`
    (NumPy by default; the optional Numba backend reuses each cell's neighbour and is
    several times faster), with identical results on every backend.
    """
    power = dequantise(power, dequantise_mode)
    gd, gr = guard
    td, tr = train
    od, orr = gd + td, gr + tr
    tmask = np.ones((2 * od + 1, 2 * orr + 1), dtype=bool)
    tmask[td: td + 2 * gd + 1, tr: tr + 2 * gr + 1] = False
    n_full = int(tmask.sum())

    if exclude is None:
        p = _pad2(power, (od, orr), wrap)
        k = max(1, min(n_full, int(round(k_frac * n_full))))
        noise = accel.os_noise(p, tmask, k, power.shape)  # exact k-th smallest; backend = speed only
        alpha = _alpha_os_eff(n_full, k, pfa, n_integrated, cell_efficiency)
        n_train = n_full
    else:
        masked = np.where(np.asarray(exclude, dtype=bool), np.inf, power)
        p = _pad2(masked, (od, orr), wrap)
        # k for every possible count of usable training cells: k = rint(k_frac n), at least 1
        counts = np.arange(n_full + 1)
        k_table = np.clip(np.rint(k_frac * counts).astype(int), 1, np.maximum(counts, 1))
        noise, n_train = accel.os_noise_excluded(p, tmask, k_table, power.shape)  # excluded (inf) sort last
        alpha = np.full(power.shape, np.inf)
        for n in np.unique(n_train).tolist():  # k is a function of n, so one alpha per distinct n
            if n >= 1:
                alpha[n_train == n] = _alpha_os_eff(n, int(k_table[n]), pfa, n_integrated, cell_efficiency)
    with np.errstate(invalid="ignore"):
        thr = alpha * noise
    res = CFARResult(power > thr, thr, noise, alpha, n_train)
    if exclude is not None:
        res = _merge_starved(res, lambda: os_cfar_2d(power, guard, train, pfa, k_frac, n_integrated, wrap,
                                                           cell_efficiency=cell_efficiency, dequantise_mode=None),
                             n_full, min_train_fraction)
        res.mask = power > res.threshold
    return res


def log_cfar_2d(
    power: np.ndarray,
    guard: tuple[int, int] = (2, 2),
    train: tuple[int, int] = (4, 8),
    pfa: float = 1e-6,
    n_integrated: int = 1,
    wrap: tuple[bool, bool] = (True, False),
    exclude: np.ndarray | None = None,
    min_train_fraction: float = MIN_TRAIN_FRACTION,
    cell_efficiency: float = 1.0,
    dequantise_mode="auto",
) -> CFARResult:
    """2-D log-CFAR on a (Doppler, range) power map: CA-CFAR on log power.

    Averages ``log(power)`` over the training ring, so the equivalent linear
    noise estimate ``exp(mean(log(training)))`` is a geometric mean. An
    isolated high-power interferer in the ring lifts the threshold far less than
    arithmetic cell averaging, reducing masking of weaker targets nearby while
    maintaining the requested ``pfa`` in Gamma(K) noise. ``exclude``,
    ``min_train_fraction``, ``cell_efficiency`` and ``dequantise_mode`` work
    as in :func:`ca_cfar_2d`.
    """
    power = dequantise(power, dequantise_mode)
    log_p = np.log(np.maximum(power, _LOG_FLOOR))
    gd, gr = guard
    od, orr = gd + train[0], gr + train[1]

    def ring_sum(a):
        pa = _pad2(a, (od, orr), wrap)
        outer = _box_sum_1d(_box_sum_1d(pa, od, 0), orr, 1)
        src = pa[od - gd: pa.shape[0] - (od - gd), orr - gr: pa.shape[1] - (orr - gr)]
        inner = _box_sum_1d(_box_sum_1d(src, gd, 0), gr, 1)
        return outer - inner

    n_full = (2 * od + 1) * (2 * orr + 1) - (2 * gd + 1) * (2 * gr + 1)
    if exclude is None:
        noise_log = ring_sum(log_p) / n_full
        alpha = alpha_log(_eff(n_full, cell_efficiency), pfa, n_integrated)
        n_train = n_full
    else:
        valid = (~np.asarray(exclude, dtype=bool)).astype(float)
        n_train = np.rint(ring_sum(valid)).astype(int)
        noise_log = ring_sum(log_p * valid) / np.maximum(n_train, 1)
        alpha = _alpha_map(n_train, lambda n: alpha_log(_eff(n, cell_efficiency), pfa, n_integrated))
    noise = np.exp(noise_log)
    with np.errstate(invalid="ignore", divide="ignore"):
        thr = alpha * noise
        mask = (log_p - noise_log) > np.log(alpha)
    res = CFARResult(mask, thr, noise, alpha, n_train)
    if exclude is not None:
        res = _merge_starved(res, lambda: log_cfar_2d(power, guard, train, pfa, n_integrated, wrap,
                                                            cell_efficiency=cell_efficiency, dequantise_mode=None),
                             n_full, min_train_fraction)
        res.mask = (log_p - np.log(np.maximum(res.noise, _LOG_FLOOR))) > np.log(res.alpha)
    return res
