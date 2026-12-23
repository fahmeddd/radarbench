# Adapted from FilterPy (https://github.com/rlabbe/filterpy), version 2.0.0, under the MIT
# License. FilterPy's copyright notice and licence follow; the full text is also in
# THIRD_PARTY_LICENSES at the root of this repository.
#
# The MIT License (MIT)
#
# Copyright (c) 2015 Roger R. Labbe Jr
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Single-target filters ported from FilterPy (Roger R. Labbe Jr, MIT licence), opt-in.

The classes and functions below are FilterPy 2.0.0's Kalman, extended Kalman, unscented Kalman,
IMM and g-h (alpha-beta) filters and its process-noise and gain helpers, rewritten on NumPy alone
(FilterPy also needs SciPy and matplotlib). The arithmetic is kept in FilterPy's order, so the
results agree with FilterPy to the last few bits; ``docs/validation.md`` (section 12) and
``tests/test_filters_filterpy.py`` show the agreement. Each class or function names the FilterPy
one it comes from. Nothing in RadarBench uses these by default: they are for users who want the
textbook filters, and the reference that RadarBench's own filters (:mod:`radarbench.tracking`) are
checked against.

First principles, briefly (``docs/tracking.md`` explains each in full)
---------------------------------------------------------------------
* **Kalman filter** (:class:`KalmanFilter`). The estimate is a best guess ``x`` and a covariance
  ``P`` (how unsure the guess is). Each step **predicts** (move ``x`` forward with the motion model
  ``F``; ``P`` grows by the process noise ``Q``, because the target may have accelerated), then
  **corrects** with the measurement ``z``: the miss ``y = z - H x`` is added back in proportion to
  the *Kalman gain* ``K = P H^T S^-1``, with ``S = H P H^T + R`` the expected spread of the miss. A
  precise measurement (small ``R``) pulls hard; a precise prediction (small ``P``) pulls little.
* **Extended Kalman filter** (:class:`ExtendedKalmanFilter`). A radar measures range, angle and
  Doppler, which are curved functions of position and velocity; the EKF uses their straight-line
  approximation (the Jacobian ``H``) at the current estimate.
* **Unscented Kalman filter** (:class:`UnscentedKalmanFilter`). Instead of a straight line, push a
  few chosen points (*sigma points*, :class:`MerweScaledSigmaPoints`) through the curved function
  and measure the mean and spread of where they land (:func:`unscented_transform`).
* **IMM** (:class:`IMMEstimator`). Several filters, one per motion model (straight, turning), run
  side by side; each step they share their estimates in proportion to how likely each model is, and
  the model probabilities follow how well each filter predicted the measurement.
* **Alpha-beta (g-h) filters** (:class:`GHFilter`, :class:`GHKFilter`). A Kalman filter whose gains
  are frozen: ``x += g * miss``, ``v += h * miss / dt`` (and an acceleration term for g-h-k). For a
  constant-velocity target in white noise the best frozen gains follow from one number, Kalata's
  tracking index (:func:`kalata_gains`, from Bar-Shalom et al. 2001, sec. 6.5; not in FilterPy).

Conventions: states and measurements are 1-D arrays (FilterPy also accepts column vectors). Where
FilterPy calls SciPy, the port calls NumPy's equivalent (``inv``, ``cholesky``, ``eigh``), which can
round differently in the last bit. ``ExtendedKalmanFilter.predict_update`` is not ported: it
evaluates the measurement Jacobian at the state *before* the prediction.
"""

from __future__ import annotations

import math
import sys
from copy import deepcopy

import numpy as np

__all__ = [
    "KalmanFilter",
    "ExtendedKalmanFilter",
    "UnscentedKalmanFilter",
    "MerweScaledSigmaPoints",
    "unscented_transform",
    "IMMEstimator",
    "GHFilter",
    "GHKFilter",
    "Q_discrete_white_noise",
    "Q_continuous_white_noise",
    "order_by_derivative",
    "block_diag",
    "optimal_noise_smoothing",
    "least_squares_parameters",
    "critical_damping_parameters",
    "benedict_bornder_constants",
    "kalata_gains",
    "tracking_index",
    "logpdf",
    "NEES",
    "NIS",
    "FILTERPY_VERSION",
]

#: The FilterPy release this port follows.
FILTERPY_VERSION = "2.0.0"

_LOG_TINY = math.log(sys.float_info.min)


# =============================================================================================
# stats (filterpy.stats)
# =============================================================================================


def logpdf(x, mean=None, cov=1, allow_singular=True) -> float:
    """``filterpy.stats.logpdf``: log of the Gaussian density ``N(mean, cov)`` at ``x``.

    FilterPy calls ``scipy.stats.multivariate_normal.logpdf(..., allow_singular=True)``; this is the
    same computation in NumPy (eigen-decomposition of ``cov``, eigenvalues below
    ``1e6 * eps * max|eigenvalue|`` treated as zero, pseudo-determinant and pseudo-inverse).
    """
    x = np.asarray(x, dtype=float).flatten()
    dev = x if mean is None else x - np.asarray(mean, dtype=float).flatten()
    cov = np.atleast_2d(np.asarray(cov, dtype=float))
    if cov.shape == (1, 1) and dev.size > 1:
        cov = np.eye(dev.size) * cov[0, 0]
    s, u = np.linalg.eigh(cov)
    eps = 1e6 * np.finfo(float).eps * np.max(np.abs(s))
    if np.min(s) < -eps:
        raise ValueError("the covariance matrix must be symmetric positive semidefinite")
    keep = s > eps
    if not allow_singular and not keep.all():
        raise np.linalg.LinAlgError("singular matrix")
    s_pinv = np.array([0.0 if v <= eps else 1.0 / v for v in s])
    log_pdet = float(np.sum(np.log(s[keep])))
    rank = int(keep.sum())
    U = u * np.sqrt(s_pinv)
    maha = float(np.sum(np.square(dev @ U)))
    return -0.5 * (rank * math.log(2 * math.pi) + log_pdet + maha)


def NEES(xs, est_xs, ps) -> list:
    """``filterpy.stats.NEES``: normalised estimation error squared ``e^T P^-1 e`` per step.

    If the filter is consistent (its covariance is honest), each value is chi-square distributed with
    as many degrees of freedom as the state has entries (Bar-Shalom et al. 2001, sec. 5.4.2).
    """
    est_err = np.asarray(xs, dtype=float) - np.asarray(est_xs, dtype=float)
    return [float(np.dot(e.T, np.linalg.inv(p)).dot(e)) for e, p in zip(est_err, ps)]


def NIS(ys, ss) -> list:
    """Normalised innovation squared ``y^T S^-1 y`` per step (not a FilterPy function; Bar-Shalom
    et al. 2001, sec. 5.4.2). Chi-square with as many degrees of freedom as the measurement has
    entries when the filter is consistent; unlike NEES it needs no truth."""
    return [
        float(np.dot(np.asarray(y, float), np.linalg.solve(np.asarray(s, float), np.asarray(y, float))))
        for y, s in zip(ys, ss)
    ]


def _likelihood(log_likelihood: float) -> float:
    lik = math.exp(log_likelihood)
    return sys.float_info.min if lik == 0 else lik


# =============================================================================================
# process noise (filterpy.common.discretization)
# =============================================================================================


def block_diag(*blocks) -> np.ndarray:
    """``scipy.linalg.block_diag`` for 2-D blocks (FilterPy uses SciPy's)."""
    blocks = [np.atleast_2d(np.asarray(b, dtype=float)) for b in blocks]
    n = sum(b.shape[0] for b in blocks)
    m = sum(b.shape[1] for b in blocks)
    out = np.zeros((n, m))
    r = c = 0
    for b in blocks:
        out[r : r + b.shape[0], c : c + b.shape[1]] = b
        r, c = r + b.shape[0], c + b.shape[1]
    return out


def order_by_derivative(Q, dim, block_size) -> np.ndarray:
    """``filterpy.common.order_by_derivative``: reorder ``[x x' y y']``-style blocks to ``[x y x' y']``."""
    N = dim * block_size
    D = np.zeros((N, N))
    Q = np.array(Q)
    for i, x in enumerate(Q.ravel()):
        f = np.eye(block_size) * x
        ix, iy = (i // dim) * block_size, (i % dim) * block_size
        D[ix : ix + block_size, iy : iy + block_size] = f
    return D


def Q_discrete_white_noise(dim, dt=1.0, var=1.0, block_size=1, order_by_dim=True) -> np.ndarray:
    """``filterpy.common.Q_discrete_white_noise``: process noise of the *discretised* white-noise
    models (Bar-Shalom et al. 2001, sec. 6.3.2): the highest derivative is constant during each step
    and jumps by white noise of variance ``var`` between steps. ``dim`` = 2 (constant velocity, the
    "DWNA" model), 3 (constant acceleration) or 4 (constant jerk)."""
    if dim not in (2, 3, 4):
        raise ValueError("dim must be between 2 and 4")
    if dim == 2:
        Q = [[0.25 * dt**4, 0.5 * dt**3], [0.5 * dt**3, dt**2]]
    elif dim == 3:
        Q = [[0.25 * dt**4, 0.5 * dt**3, 0.5 * dt**2], [0.5 * dt**3, dt**2, dt], [0.5 * dt**2, dt, 1]]
    else:
        Q = [
            [(dt**6) / 36, (dt**5) / 12, (dt**4) / 6, (dt**3) / 6],
            [(dt**5) / 12, (dt**4) / 4, (dt**3) / 2, (dt**2) / 2],
            [(dt**4) / 6, (dt**3) / 2, dt**2, dt],
            [(dt**3) / 6, (dt**2) / 2, dt, 1.0],
        ]
    if order_by_dim:
        return block_diag(*[Q] * block_size) * var
    return order_by_derivative(np.array(Q), dim, block_size) * var


def Q_continuous_white_noise(dim, dt=1.0, spectral_density=1.0, block_size=1, order_by_dim=True) -> np.ndarray:
    """``filterpy.common.Q_continuous_white_noise``: process noise of the *continuous* white-noise
    models (Bar-Shalom et al. 2001, sec. 6.2): the highest derivative is white noise of power
    spectral density ``spectral_density`` at every instant.

    RadarBench's own constant-velocity noise (``radarbench.tracking._cv_q(dt, sigma_a)``) is this
    model with ``dim=2`` and ``spectral_density = sigma_a**2 * dt`` (so that ``sigma_a`` is the
    velocity spread after one step, ``sigma_a * dt``, divided by ``dt``)."""
    if dim not in (2, 3, 4):
        raise ValueError("dim must be between 2 and 4")
    if dim == 2:
        Q = [[(dt**3) / 3.0, (dt**2) / 2.0], [(dt**2) / 2.0, dt]]
    elif dim == 3:
        Q = [
            [(dt**5) / 20.0, (dt**4) / 8.0, (dt**3) / 6.0],
            [(dt**4) / 8.0, (dt**3) / 3.0, (dt**2) / 2.0],
            [(dt**3) / 6.0, (dt**2) / 2.0, dt],
        ]
    else:
        Q = [
            [(dt**7) / 252.0, (dt**6) / 72.0, (dt**5) / 30.0, (dt**4) / 24.0],
            [(dt**6) / 72.0, (dt**5) / 20.0, (dt**4) / 8.0, (dt**3) / 6.0],
            [(dt**5) / 30.0, (dt**4) / 8.0, (dt**3) / 3.0, (dt**2) / 2.0],
            [(dt**4) / 24.0, (dt**3) / 6.0, (dt**2 / 2.0), dt],
        ]
    if order_by_dim:
        return block_diag(*[Q] * block_size) * spectral_density
    return order_by_derivative(np.array(Q), dim, block_size) * spectral_density


# =============================================================================================
# Kalman filter (filterpy.kalman.KalmanFilter)
# =============================================================================================


def _reshape_z(z, dim_z):
    z = np.atleast_2d(np.asarray(z, dtype=float))
    if z.shape[1] == dim_z:
        z = z.T
    if z.shape != (dim_z, 1):
        raise ValueError(f"z (shape {z.shape}) must be convertible to shape ({dim_z}, 1)")
    return z[:, 0]


class KalmanFilter:
    """``filterpy.kalman.KalmanFilter`` (predict, update, likelihood), linear.

    Set ``x``, ``P``, ``F``, ``H``, ``Q`` and ``R`` after construction, as in FilterPy. ``update``
    uses the Joseph form ``P = (I - K H) P (I - K H)^T + K R K^T``, which stays symmetric and
    positive even when rounding makes ``K`` slightly off. ``alpha`` > 1 gives FilterPy's fading-memory
    filter (older measurements count less).
    """

    def __init__(self, dim_x: int, dim_z: int, dim_u: int = 0):
        if dim_x < 1:
            raise ValueError("dim_x must be 1 or greater")
        if dim_z < 1:
            raise ValueError("dim_z must be 1 or greater")
        if dim_u < 0:
            raise ValueError("dim_u must be 0 or greater")
        self.dim_x, self.dim_z, self.dim_u = dim_x, dim_z, dim_u
        self.x = np.zeros(dim_x)
        self.P = np.eye(dim_x)
        self.Q = np.eye(dim_x)
        self.B = None
        self.F = np.eye(dim_x)
        self.H = np.zeros((dim_z, dim_x))
        self.R = np.eye(dim_z)
        self._alpha_sq = 1.0
        self.K = np.zeros((dim_x, dim_z))
        self.y = np.zeros(dim_z)
        self.S = np.zeros((dim_z, dim_z))
        self.SI = np.zeros((dim_z, dim_z))
        self.z = None
        self._I = np.eye(dim_x)
        self.x_prior, self.P_prior = self.x.copy(), self.P.copy()
        self.x_post, self.P_post = self.x.copy(), self.P.copy()
        self._log_likelihood = _LOG_TINY
        self._likelihood = sys.float_info.min
        self._mahalanobis = None
        self.inv = np.linalg.inv

    def predict(self, u=None, B=None, F=None, Q=None) -> None:
        """Prior: ``x = F x (+ B u)``, ``P = alpha^2 F P F^T + Q``."""
        B = self.B if B is None else B
        F = self.F if F is None else F
        if Q is None:
            Q = self.Q
        elif np.isscalar(Q):
            Q = np.eye(self.dim_x) * Q
        if B is not None and u is not None:
            self.x = np.dot(F, self.x) + np.dot(B, u)
        else:
            self.x = np.dot(F, self.x)
        self.P = self._alpha_sq * np.dot(np.dot(F, self.P), F.T) + Q
        self.x_prior, self.P_prior = self.x.copy(), self.P.copy()

    def update(self, z, R=None, H=None) -> None:
        """Posterior from measurement ``z`` (``None``: no measurement, the prior is kept)."""
        self._log_likelihood = self._likelihood = self._mahalanobis = None
        if z is None:
            self.z = None
            self.x_post, self.P_post = self.x.copy(), self.P.copy()
            self.y = np.zeros(self.dim_z)
            return
        if R is None:
            R = self.R
        elif np.isscalar(R):
            R = np.eye(self.dim_z) * R
        if H is None:
            z = _reshape_z(z, self.dim_z)
            H = self.H
        self.y = z - np.dot(H, self.x)
        PHT = np.dot(self.P, H.T)
        self.S = np.dot(H, PHT) + R
        self.SI = self.inv(self.S)
        self.K = np.dot(PHT, self.SI)
        self.x = self.x + np.dot(self.K, self.y)
        I_KH = self._I - np.dot(self.K, H)
        self.P = np.dot(np.dot(I_KH, self.P), I_KH.T) + np.dot(np.dot(self.K, R), self.K.T)
        self.z = deepcopy(z)
        self.x_post, self.P_post = self.x.copy(), self.P.copy()

    @property
    def alpha(self) -> float:
        return self._alpha_sq**0.5

    @alpha.setter
    def alpha(self, value):
        if not np.isscalar(value) or value < 1:
            raise ValueError("alpha must be a float greater than 1")
        self._alpha_sq = value**2

    @property
    def log_likelihood(self) -> float:
        """Log-likelihood of the last measurement given the prediction (``log N(y; 0, S)``)."""
        if self._log_likelihood is None:
            self._log_likelihood = logpdf(x=self.y, cov=self.S)
        return self._log_likelihood

    @property
    def likelihood(self) -> float:
        """``exp(log_likelihood)``, never below ``sys.float_info.min`` (as FilterPy)."""
        if self._likelihood is None:
            self._likelihood = _likelihood(self.log_likelihood)
        return self._likelihood

    @property
    def mahalanobis(self) -> float:
        """``sqrt(y^T S^-1 y)``: the miss in units of its expected spread."""
        if self._mahalanobis is None:
            self._mahalanobis = math.sqrt(np.dot(np.dot(self.y.T, self.SI), self.y).item())
        return self._mahalanobis


# =============================================================================================
# extended Kalman filter (filterpy.kalman.ExtendedKalmanFilter)
# =============================================================================================


class ExtendedKalmanFilter:
    """``filterpy.kalman.ExtendedKalmanFilter`` (``predict`` and ``update``).

    ``update(z, HJacobian, Hx, R=None, args=(), hx_args=(), residual=np.subtract)``: ``Hx(x)`` is the
    predicted measurement and ``HJacobian(x)`` its Jacobian at ``x``; pass a ``residual`` that wraps
    angles for bearing measurements. FilterPy's ``predict`` is linear (``x = F x + B u``); for a
    non-linear motion model FilterPy's documentation says to override ``predict_x``. This port lets
    you set ``fx`` (the motion function ``x -> x'``) and ``FJacobian`` (its Jacobian, evaluated at the
    state before moving) as attributes instead, which is the same override.
    """

    def __init__(self, dim_x: int, dim_z: int, dim_u: int = 0):
        self.dim_x, self.dim_z, self.dim_u = dim_x, dim_z, dim_u
        self.x = np.zeros(dim_x)
        self.P = np.eye(dim_x)
        self.B = 0
        self.F = np.eye(dim_x)
        self.R = np.eye(dim_z)
        self.Q = np.eye(dim_x)
        self.y = np.zeros(dim_z)
        self.z = None
        self.K = np.zeros((dim_x, dim_z))
        self.S = np.zeros((dim_z, dim_z))
        self.SI = np.zeros((dim_z, dim_z))
        self._I = np.eye(dim_x)
        self._log_likelihood = _LOG_TINY
        self._likelihood = sys.float_info.min
        self._mahalanobis = None
        self.x_prior, self.P_prior = self.x.copy(), self.P.copy()
        self.x_post, self.P_post = self.x.copy(), self.P.copy()
        self.fx = None  # RadarBench: optional non-linear motion (the predict_x override)
        self.FJacobian = None  # RadarBench: its Jacobian at the state before moving

    def update(self, z, HJacobian, Hx, R=None, args=(), hx_args=(), residual=np.subtract) -> None:
        """Posterior: ``H = HJacobian(x)``, ``S = H P H^T + R``, ``K = P H^T S^-1``,
        ``x += K residual(z, Hx(x))``, Joseph-form ``P``."""
        if z is None:
            self.z = None
            self.x_post, self.P_post = self.x.copy(), self.P.copy()
            return
        if not isinstance(args, tuple):
            args = (args,)
        if not isinstance(hx_args, tuple):
            hx_args = (hx_args,)
        if R is None:
            R = self.R
        elif np.isscalar(R):
            R = np.eye(self.dim_z) * R
        if np.isscalar(z) and self.dim_z == 1:
            z = np.asarray([z], float)
        H = HJacobian(self.x, *args)
        PHT = np.dot(self.P, H.T)
        self.S = np.dot(H, PHT) + R
        self.SI = np.linalg.inv(self.S)
        self.K = PHT.dot(self.SI)
        hx = Hx(self.x, *hx_args)
        self.y = residual(z, hx)
        self.x = self.x + np.dot(self.K, self.y)
        I_KH = self._I - np.dot(self.K, H)
        self.P = np.dot(I_KH, self.P).dot(I_KH.T) + np.dot(self.K, R).dot(self.K.T)
        self._log_likelihood = self._likelihood = self._mahalanobis = None
        self.z = deepcopy(z)
        self.x_post, self.P_post = self.x.copy(), self.P.copy()

    def predict_x(self, u=0) -> None:
        """``x = F x + B u`` (FilterPy), or ``x = fx(x)`` with ``F = FJacobian(x)`` when ``fx`` is set."""
        if self.fx is not None:
            self.F = self.FJacobian(self.x)
            self.x = self.fx(self.x)
            return
        self.x = np.dot(self.F, self.x) + np.dot(self.B, 0 if u is None else u)

    def predict(self, u=0) -> None:
        """Prior: ``predict_x``, then ``P = F P F^T + Q``."""
        self.predict_x(u)
        self.P = np.dot(self.F, self.P).dot(self.F.T) + self.Q
        self.x_prior, self.P_prior = np.copy(self.x), np.copy(self.P)

    @property
    def log_likelihood(self) -> float:
        if self._log_likelihood is None:
            self._log_likelihood = logpdf(x=self.y, cov=self.S)
        return self._log_likelihood

    @property
    def likelihood(self) -> float:
        if self._likelihood is None:
            self._likelihood = _likelihood(self.log_likelihood)
        return self._likelihood

    @property
    def mahalanobis(self) -> float:
        if self._mahalanobis is None:
            self._mahalanobis = math.sqrt(np.dot(np.dot(self.y.T, self.SI), self.y).item())
        return self._mahalanobis


# =============================================================================================
# unscented Kalman filter (filterpy.kalman.UnscentedKalmanFilter, MerweScaledSigmaPoints,
# unscented_transform)
# =============================================================================================


def _cholesky_upper(a):
    """``scipy.linalg.cholesky(a)`` (upper triangle ``U`` with ``U^T U = a``), from NumPy's lower one."""
    return np.linalg.cholesky(a).T


class MerweScaledSigmaPoints:
    """``filterpy.kalman.MerweScaledSigmaPoints``: ``2n + 1`` sigma points (Van der Merwe 2004).

    ``lambda = alpha^2 (n + kappa) - n``; the points are ``x`` and ``x +- `` the rows of
    ``chol((n + lambda) P)``; mean weights ``lambda / (n + lambda)`` (centre) and ``1 / (2 (n + lambda))``;
    the centre's covariance weight adds ``1 - alpha^2 + beta`` (``beta = 2`` is best for Gaussians).
    """

    def __init__(self, n, alpha, beta, kappa, sqrt_method=None, subtract=None):
        self.n, self.alpha, self.beta, self.kappa = n, alpha, beta, kappa
        self.sqrt = _cholesky_upper if sqrt_method is None else sqrt_method
        self.subtract = np.subtract if subtract is None else subtract
        self._compute_weights()

    def num_sigmas(self) -> int:
        return 2 * self.n + 1

    def sigma_points(self, x, P) -> np.ndarray:
        if self.n != np.size(x):
            raise ValueError(f"expected size(x) {self.n}, but size is {np.size(x)}")
        n = self.n
        if np.isscalar(x):
            x = np.asarray([x])
        P = np.eye(n) * P if np.isscalar(P) else np.atleast_2d(P)
        lambda_ = self.alpha**2 * (n + self.kappa) - n
        U = self.sqrt((lambda_ + n) * P)
        sigmas = np.zeros((2 * n + 1, n))
        sigmas[0] = x
        for k in range(n):
            sigmas[k + 1] = self.subtract(x, -U[k])
            sigmas[n + k + 1] = self.subtract(x, U[k])
        return sigmas

    def _compute_weights(self) -> None:
        n = self.n
        lambda_ = self.alpha**2 * (n + self.kappa) - n
        c = 0.5 / (n + lambda_)
        self.Wc = np.full(2 * n + 1, c)
        self.Wm = np.full(2 * n + 1, c)
        self.Wc[0] = lambda_ / (n + lambda_) + (1 - self.alpha**2 + self.beta)
        self.Wm[0] = lambda_ / (n + lambda_)


def unscented_transform(sigmas, Wm, Wc, noise_cov=None, mean_fn=None, residual_fn=None):
    """``filterpy.kalman.unscented_transform``: weighted mean and covariance of transformed sigma points."""
    kmax, n = sigmas.shape
    x = np.dot(Wm, sigmas) if mean_fn is None else mean_fn(sigmas, Wm)
    if residual_fn is np.subtract or residual_fn is None:
        y = sigmas - x[np.newaxis, :]
        P = np.dot(y.T, np.dot(np.diag(Wc), y))
    else:
        P = np.zeros((n, n))
        for k in range(kmax):
            y = residual_fn(sigmas[k], x)
            P += Wc[k] * np.outer(y, y)
    if noise_cov is not None:
        P += noise_cov
    return x, P


class UnscentedKalmanFilter:
    """``filterpy.kalman.UnscentedKalmanFilter`` (``predict`` and ``update``).

    ``fx(x, dt)`` moves one sigma point, ``hx(x)`` gives its measurement; ``residual_z`` should wrap
    angles; ``z_mean_fn`` can average angles properly (sum of unit vectors) when they sit near +-180 deg.
    """

    def __init__(
        self,
        dim_x,
        dim_z,
        dt,
        hx,
        fx,
        points,
        sqrt_fn=None,
        x_mean_fn=None,
        z_mean_fn=None,
        residual_x=None,
        residual_z=None,
        state_add=None,
    ):
        self.x = np.zeros(dim_x)
        self.P = np.eye(dim_x)
        self.x_prior, self.P_prior = np.copy(self.x), np.copy(self.P)
        self.Q = np.eye(dim_x)
        self.R = np.eye(dim_z)
        self._dim_x, self._dim_z = dim_x, dim_z
        self.points_fn = points
        self._dt = dt
        self._num_sigmas = points.num_sigmas()
        self.hx, self.fx = hx, fx
        self.x_mean, self.z_mean = x_mean_fn, z_mean_fn
        self._log_likelihood = _LOG_TINY
        self._likelihood = sys.float_info.min
        self._mahalanobis = None
        self.msqrt = _cholesky_upper if sqrt_fn is None else sqrt_fn
        self.Wm, self.Wc = points.Wm, points.Wc
        self.residual_x = np.subtract if residual_x is None else residual_x
        self.residual_z = np.subtract if residual_z is None else residual_z
        self.state_add = np.add if state_add is None else state_add
        self.sigmas_f = np.zeros((self._num_sigmas, self._dim_x))
        self.sigmas_h = np.zeros((self._num_sigmas, self._dim_z))
        self.K = np.zeros((dim_x, dim_z))
        self.y = np.zeros(dim_z)
        self.z = None
        self.S = np.zeros((dim_z, dim_z))
        self.SI = np.zeros((dim_z, dim_z))
        self.inv = np.linalg.inv
        self.x_post, self.P_post = self.x.copy(), self.P.copy()

    def predict(self, dt=None, UT=None, fx=None, **fx_args) -> None:
        """Prior: move every sigma point with ``fx``, then the unscented transform (plus ``Q``)."""
        dt = self._dt if dt is None else dt
        UT = unscented_transform if UT is None else UT
        self.compute_process_sigmas(dt, fx, **fx_args)
        self.x, self.P = UT(self.sigmas_f, self.Wm, self.Wc, self.Q, self.x_mean, self.residual_x)
        self.sigmas_f = self.points_fn.sigma_points(self.x, self.P)  # FilterPy 2.0: redrawn at the prior
        self.x_prior, self.P_prior = np.copy(self.x), np.copy(self.P)

    def update(self, z, R=None, UT=None, hx=None, **hx_args) -> None:
        """Posterior: sigma points through ``hx``, ``S`` and the cross-covariance ``Pxz``,
        ``K = Pxz S^-1``, ``x += K y``, ``P -= K S K^T``."""
        if z is None:
            self.z = None
            self.x_post, self.P_post = self.x.copy(), self.P.copy()
            return
        hx = self.hx if hx is None else hx
        UT = unscented_transform if UT is None else UT
        if R is None:
            R = self.R
        elif np.isscalar(R):
            R = np.eye(self._dim_z) * R
        self.sigmas_h = np.atleast_2d([hx(s, **hx_args) for s in self.sigmas_f])
        zp, self.S = UT(self.sigmas_h, self.Wm, self.Wc, R, self.z_mean, self.residual_z)
        self.SI = self.inv(self.S)
        Pxz = self.cross_variance(self.x, zp, self.sigmas_f, self.sigmas_h)
        self.K = np.dot(Pxz, self.SI)
        self.y = self.residual_z(z, zp)
        self.x = self.state_add(self.x, np.dot(self.K, self.y))
        self.P = self.P - np.dot(self.K, np.dot(self.S, self.K.T))
        self.z = deepcopy(z)
        self.x_post, self.P_post = self.x.copy(), self.P.copy()
        self._log_likelihood = self._likelihood = self._mahalanobis = None

    def cross_variance(self, x, z, sigmas_f, sigmas_h) -> np.ndarray:
        Pxz = np.zeros((sigmas_f.shape[1], sigmas_h.shape[1]))
        for i in range(sigmas_f.shape[0]):
            dx = self.residual_x(sigmas_f[i], x)
            dz = self.residual_z(sigmas_h[i], z)
            Pxz += self.Wc[i] * np.outer(dx, dz)
        return Pxz

    def compute_process_sigmas(self, dt, fx=None, **fx_args) -> None:
        fx = self.fx if fx is None else fx
        sigmas = self.points_fn.sigma_points(self.x, self.P)
        for i, s in enumerate(sigmas):
            self.sigmas_f[i] = fx(s, dt, **fx_args)

    @property
    def log_likelihood(self) -> float:
        if self._log_likelihood is None:
            self._log_likelihood = logpdf(x=self.y, cov=self.S)
        return self._log_likelihood

    @property
    def likelihood(self) -> float:
        if self._likelihood is None:
            self._likelihood = _likelihood(self.log_likelihood)
        return self._likelihood

    @property
    def mahalanobis(self) -> float:
        if self._mahalanobis is None:
            self._mahalanobis = math.sqrt(np.dot(np.dot(self.y.T, self.SI), self.y).item())
        return self._mahalanobis


# =============================================================================================
# IMM (filterpy.kalman.IMMEstimator)
# =============================================================================================


class IMMEstimator:
    """``filterpy.kalman.IMMEstimator``: interacting multiple models (Blom and Bar-Shalom 1988).

    ``filters``: two or more filters with ``x``, ``P``, ``predict(u)``, ``update(z)`` and
    ``likelihood``; ``mu``: initial model probabilities; ``M[i, j]``: probability of switching from
    model ``i`` to model ``j`` in one step. Each step (Bar-Shalom et al. 2001, sec. 11.6.6):

    1. ``predict``: every filter restarts from a *mix* of all filters' estimates, weighted by
       ``omega[i, j] = M[i, j] mu[i] / cbar[j]`` (the chance the target was in model ``i`` given it is
       now in ``j``; ``cbar = mu M``), and predicts.
    2. ``update``: every filter updates; ``mu = cbar * likelihood``, normalised.
    3. The output is the ``mu``-weighted combination, with the spread between the filters added to ``P``.

    ``update(z, **kwargs)`` and ``predict(u, **kwargs)`` pass extra keyword arguments to every filter
    (RadarBench addition, so the port's EKFs can be used directly; FilterPy passes none).

    Note (FilterPy's behaviour, kept): after ``predict`` the combined ``x``/``P`` are weighted with the
    *previous* posterior probabilities ``mu``, not with the predicted ones ``cbar``.
    """

    def __init__(self, filters, mu, M):
        if len(filters) < 2:
            raise ValueError("filters must contain at least two filters")
        self.filters = filters
        self.mu = np.asarray(mu) / np.sum(mu)
        self.M = M
        x_shape = filters[0].x.shape
        for f in filters:
            if x_shape != f.x.shape:
                raise ValueError("All filters must have the same state dimension")
        self.x = np.zeros(filters[0].x.shape)
        self.P = np.zeros(filters[0].P.shape)
        self.N = len(filters)
        self.likelihood = np.zeros(self.N)
        self.omega = np.zeros((self.N, self.N))
        self._compute_mixing_probabilities()
        self._compute_state_estimate()
        self.x_prior, self.P_prior = self.x.copy(), self.P.copy()
        self.x_post, self.P_post = self.x.copy(), self.P.copy()

    def update(self, z, **kwargs) -> None:
        for i, f in enumerate(self.filters):
            f.update(z, **kwargs)
            self.likelihood[i] = f.likelihood
        self.mu = self.cbar * self.likelihood
        self.mu /= np.sum(self.mu)
        self._compute_mixing_probabilities()
        self._compute_state_estimate()
        self.x_post, self.P_post = self.x.copy(), self.P.copy()

    def predict(self, u=None, **kwargs) -> None:
        xs, Ps = [], []
        for f, w in zip(self.filters, self.omega.T):
            x = np.zeros(self.x.shape)
            for kf, wj in zip(self.filters, w):
                x += kf.x * wj
            xs.append(x)
            P = np.zeros(self.P.shape)
            for kf, wj in zip(self.filters, w):
                y = kf.x - x
                P += wj * (np.outer(y, y) + kf.P)
            Ps.append(P)
        for i, f in enumerate(self.filters):
            f.x = xs[i].copy()
            f.P = Ps[i].copy()
            f.predict(u, **kwargs)
        self._compute_state_estimate()
        self.x_prior, self.P_prior = self.x.copy(), self.P.copy()

    def _compute_state_estimate(self) -> None:
        self.x.fill(0)
        for f, mu in zip(self.filters, self.mu):
            self.x += f.x * mu
        self.P.fill(0)
        for f, mu in zip(self.filters, self.mu):
            y = f.x - self.x
            self.P += mu * (np.outer(y, y) + f.P)

    def _compute_mixing_probabilities(self) -> None:
        self.cbar = np.dot(self.mu, self.M)
        for i in range(self.N):
            for j in range(self.N):
                self.omega[i, j] = (self.M[i, j] * self.mu[i]) / self.cbar[j]


# =============================================================================================
# g-h filters (filterpy.gh)
# =============================================================================================


class GHFilter:
    """``filterpy.gh.GHFilter``: the alpha-beta filter (``g`` = alpha, ``h`` = beta), fixed time step.

    ``update(z)``: predict ``x_pred = x + dx dt``, miss ``y = z - x_pred``, then ``dx += h y / dt`` and
    ``x = x_pred + g y``. Returns ``(x, dx)``.
    """

    def __init__(self, x, dx, dt, g, h):
        self.x, self.dx, self.dt, self.g, self.h = x, dx, dt, g, h
        self.dx_prediction, self.x_prediction = self.dx, self.x
        if np.ndim(x) == 0:
            self.y, self.z = 0.0, 0.0
        else:
            self.y, self.z = np.zeros(len(x)), np.zeros(len(x))

    def update(self, z, g=None, h=None):
        g = self.g if g is None else g
        h = self.h if h is None else h
        self.dx_prediction = self.dx
        self.x_prediction = self.x + (self.dx * self.dt)
        self.y = z - self.x_prediction
        self.dx = self.dx_prediction + h * self.y / self.dt
        self.x = self.x_prediction + g * self.y
        return self.x, self.dx


class GHKFilter:
    """``filterpy.gh.GHKFilter``: the alpha-beta-gamma (g-h-k) filter, with an acceleration state.

    ``update(z)``: predict with constant acceleration, miss ``y``, then ``ddx += 2 k y / dt^2``,
    ``dx += h y / dt``, ``x += g y``. Returns ``(x, dx)``.
    """

    def __init__(self, x, dx, ddx, dt, g, h, k):
        self.x, self.dx, self.ddx = x, dx, ddx
        self.x_prediction, self.dx_prediction, self.ddx_prediction = self.x, self.dx, self.ddx
        self.dt, self.g, self.h, self.k = dt, g, h, k
        if np.ndim(x) == 0:
            self.y, self.z = 0.0, 0.0
        else:
            self.y, self.z = np.zeros(len(x)), np.zeros(len(x))

    def update(self, z, g=None, h=None, k=None):
        g = self.g if g is None else g
        h = self.h if h is None else h
        k = self.k if k is None else k
        dt = self.dt
        dt_sqr = dt**2
        self.ddx_prediction = self.ddx
        self.dx_prediction = self.dx + self.ddx * dt
        self.x_prediction = self.x + self.dx * dt + 0.5 * self.ddx * (dt_sqr)
        self.y = z - self.x_prediction
        self.ddx = self.ddx_prediction + 2 * k * self.y / dt_sqr
        self.dx = self.dx_prediction + h * self.y / dt
        self.x = self.x_prediction + g * self.y
        return self.x, self.dx


def optimal_noise_smoothing(g):
    """``filterpy.gh.optimal_noise_smoothing``: g-h-k gains for best noise smoothing at a given ``g``
    (Polge and Bhagavan 1975)."""
    h = ((2 * g**3 - 4 * g**2) + (4 * g**6 - 64 * g**5 + 64 * g**4) ** 0.5) / (8 * (1 - g))
    k = (h * (2 - g) - g**2) / g
    return g, h, k


def least_squares_parameters(n):
    """``filterpy.gh.least_squares_parameters``: g-h gains that make the filter an expanding-memory
    least-squares line fit at the ``n``-th measurement (``n`` = 0 first)."""
    den = (n + 2) * (n + 1)
    g = (2 * (2 * n + 1)) / den
    h = 6 / den
    return g, h


def critical_damping_parameters(theta, order=2):
    """``filterpy.gh.critical_damping_parameters``: critically damped (fading-memory) gains for
    discount factor ``theta`` (Brookner 1998)."""
    if theta < 0 or theta > 1:
        raise ValueError("theta must be between 0 and 1")
    if order == 2:
        return 1.0 - theta**2, (1.0 - theta) ** 2
    if order == 3:
        return 1.0 - theta**3, 1.5 * (1.0 - theta**2) * (1.0 - theta), 0.5 * (1 - theta) ** 3
    raise ValueError(f"bad order specified: {order}")


def benedict_bornder_constants(g, critical=False):
    """``filterpy.gh.benedict_bornder_constants``: Benedict-Bordner ``h`` for a given ``g`` (smallest
    transient error; FilterPy's spelling of the name is kept)."""
    g_sqr = g**2
    if critical:
        return g, 0.8 * (2.0 - g_sqr - 2 * (1 - g_sqr) ** 0.5) / g_sqr
    return g, g_sqr / (2.0 - g)


# =============================================================================================
# Kalata's tracking index (Bar-Shalom et al. 2001, sec. 6.5; not in FilterPy)
# =============================================================================================


def tracking_index(sigma_v: float, dt: float, sigma_w: float) -> float:
    """Kalata's tracking index ``lambda = sigma_v dt^2 / sigma_w``: how far the target can wander by
    random acceleration in one step (``sigma_v``: std of the acceleration of the discretised
    white-noise-acceleration model, ``Q_discrete_white_noise(2, dt, sigma_v**2)``), in units of the
    position measurement noise ``sigma_w``."""
    return sigma_v * dt**2 / sigma_w


def kalata_gains(lam: float) -> tuple[float, float]:
    """Steady-state alpha-beta gains for tracking index ``lam`` (Kalata 1984; Bar-Shalom et al.
    2001, sec. 6.5): the gains a Kalman filter for the discretised white-noise-acceleration
    model settles to, ``K = [alpha, beta / dt]``. They satisfy ``beta = 2 (2 - alpha) - 4 sqrt(1 - alpha)``
    and ``beta^2 / (1 - alpha) = lam^2``."""
    r = math.sqrt(lam * lam + 8 * lam)
    alpha = -(lam * lam + 8 * lam - (lam + 4) * r) / 8
    beta = (lam * lam + 4 * lam - lam * r) / 4
    return alpha, beta
