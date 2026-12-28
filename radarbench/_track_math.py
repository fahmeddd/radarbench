"""Statistics and geometry of the trackers: chi-square gates without SciPy, and what a radar measures of a moving object.

Use these through :mod:`radarbench.tracking`."""

from __future__ import annotations

import math

import numpy as np


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _gammainc_lower(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x) (series / continued fraction)."""
    if x <= 0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1:  # series
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return s * math.exp(-x + a * math.log(x) - gln)
    b, c, d = x + 1 - a, 1e300, 1.0 / (x + 1 - a)  # Lentz continued fraction for Q
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return 1.0 - math.exp(-x + a * math.log(x) - gln) * h


def chi2_cdf(x: float, dof: float) -> float:
    """P(chi-square with ``dof`` degrees of freedom <= x)."""
    return _gammainc_lower(dof / 2.0, x / 2.0)


def chi2_ppf(p: float, dof: float) -> float:
    """Inverse of :func:`chi2_cdf`: the value a chi-square variable stays below with probability ``p``."""
    if not 0 < p < 1:
        raise ValueError("p must be between 0 and 1")
    lo, hi = 0.0, dof + 10 * math.sqrt(2 * dof) + 20
    while chi2_cdf(hi, dof) < p:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if chi2_cdf(mid, dof) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def chi2_interval(dof: int, n_runs: int = 1, prob: float = 0.95) -> tuple[float, float]:
    """Two-sided ``prob`` interval for a chi-square statistic averaged over ``n_runs``
    independent runs (Bar-Shalom et al. 2001, sec. 5.4): ``n_runs * mean`` is
    chi-square with ``n_runs * dof`` degrees of freedom. Use it to judge NEES/NIS."""
    k = dof * n_runs
    a = (1 - prob) / 2
    return chi2_ppf(a, k) / n_runs, chi2_ppf(1 - a, k) / n_runs


def gate_volume(threshold: float, cov: np.ndarray) -> float:
    """Volume of the ellipsoid ``y^T S^-1 y <= threshold`` (units of the measurement space)."""
    n = cov.shape[0]
    c_n = math.pi ** (n / 2) / math.gamma(n / 2 + 1)
    return c_n * threshold ** (n / 2) * math.sqrt(max(np.linalg.det(cov), 0.0))


def _gauss(d2: float, s: np.ndarray) -> float:
    det = np.linalg.det(2 * math.pi * s)
    return math.exp(-0.5 * d2) / math.sqrt(det) if det > 0 else 0.0


def measurement_model(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predicted measurement [r, theta(rad), vr] and its Jacobian for state x = [x, y, vx, vy, ...].

    The Jacobian has as many columns as ``x`` has entries (the turn rate, if
    present, does not appear in the measurement, so its column is zero).
    """
    if not (isinstance(x, np.ndarray) and x.dtype == np.float64):  # e.g. float32: keep its own arithmetic
        px, py, vx, vy = x[:4]
        r = max(math.hypot(px, py), 1e-6)
        vr = (px * vx + py * vy) / r
        h = np.zeros((3, len(x)))
        h[0, :2] = px / r, py / r
        h[1, :2] = py / r**2, -px / r**2
        h[2, :4] = (vx - vr * px / r) / r, (vy - vr * py / r) / r, px / r, py / r
        return np.array([r, math.atan2(px, py), vr]), h
    px, py, vx, vy = x[:4].tolist()  # float64 -> Python floats: the same IEEE arithmetic, less overhead
    r, vr, h = _radar_jacobian(px, py, vx, vy, len(x))
    return np.array([r, math.atan2(px, py), vr]), h


def _measurement_jacobian(x: np.ndarray) -> np.ndarray:
    """The Jacobian of :func:`measurement_model` alone (the same numbers, without the prediction)."""
    if not (isinstance(x, np.ndarray) and x.dtype == np.float64):
        return measurement_model(x)[1]
    return _radar_jacobian(*x[:4].tolist(), len(x))[2]


def _radar_jacobian(px: float, py: float, vx: float, vy: float, n: int):
    """``(r, vr, H)`` of :func:`measurement_model` from plain floats.

    The tracker evaluates this Jacobian ~10 times per track and frame (the second-order terms
    differentiate it numerically), so it is written for speed: plain Python floats and one array
    built from a list. The arithmetic is the same, operation by operation, as filling a zero matrix.
    """
    r = max(math.hypot(px, py), 1e-6)
    vr = (px * vx + py * vy) / r
    a, b = px / r, py / r
    pad = [0.0] * (n - 4)
    h = np.array(
        [
            [a, b, 0.0, 0.0, *pad],
            [py / r**2, -px / r**2, 0.0, 0.0, *pad],
            [(vx - vr * px / r) / r, (vy - vr * py / r) / r, a, b, *pad],
        ]
    )
    return r, vr, h
