# Adapted from doatools.py (https://github.com/morriswmz/doatools.py), commit
# 9469db201e0418aef6b97583ef54b6fec2769502, under the MIT License. doatools.py's
# copyright notice and licence follow; the full text is also in THIRD_PARTY_LICENSES at the
# root of this repository.
#
# The MIT License (MIT)
#
# Copyright (c) 2018 Mianzhi Wang
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software
# and associated documentation files (the "Software"), to deal in the Software without
# restriction, including without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or
# substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
# DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""Direction finding methods ported from doatools.py (Mianzhi Wang, MIT licence).

The functions below are the 1-D far-field estimators and Cramer-Rao bounds of doatools.py,
rewritten as plain functions on NumPy arrays (doatools works with its own array, source and grid
objects). The arithmetic is kept in doatools' order so the results agree to the last few bits;
``docs/validation.md`` (section 11) and ``tests/test_angle_ports.py`` show the agreement. Each
function names the doatools class or function it comes from.

Conventions (the same as doatools and as :mod:`radarbench.angle`): element ``m`` sits at
``x_m`` metres along the array; a source at angle ``theta`` from broadside gives element ``m`` the
phase ``exp(j 2 pi x_m sin(theta) / wavelength)``. Angles are in **radians** here, as in doatools;
:func:`radarbench.angle.estimate_angles` converts to and from degrees. A covariance matrix is
``R = Y Y^H / T`` for snapshots ``Y`` of shape ``(M, T)`` (RadarBench's
:func:`radarbench.angle.covariance` gives the same matrix from ``(T, M)`` rows).

First principles, briefly (``docs/angle_finding.md`` explains each in full)
--------------------------------------------------------------------------
* **Beamscan / Bartlett** (``f_bartlett``): power ``a^H R a`` arriving from each direction.
* **MVDR / Capon** (``f_mvdr``): ``1 / (a^H R^-1 a)``, the power left after the best beam that keeps
  gain 1 toward ``a``.
* **MUSIC** (``f_music``): ``1 / (a^H E_n E_n^H a)``; ``E_n`` is the noise subspace (eigenvectors of
  the ``M - K`` smallest eigenvalues), perpendicular to every source's steering vector.
* **Min-Norm** (``min_norm_spectrum``): MUSIC with one special noise-subspace vector, the one with
  first element 1 and the smallest length; fewer spurious peaks.
* **Root-MUSIC** (``root_music_1d``): for a uniform linear array MUSIC's denominator is a polynomial
  in ``z = exp(j 2 pi d sin(theta) / wavelength)``; its roots nearest the unit circle give the angles.
* **ESPRIT** (``esprit_1d``): two overlapping sub-arrays see each source shifted by ``z``; the
  eigenvalues of the rotation between their signal subspaces are the ``z``.
* **CML / AML / WSF** (``cml_estimate``, ``aml_estimate``, ``wsf_estimate``): maximum-likelihood
  type searches over the angles themselves (numerical optimisation from a starting guess).
* **CRB** (``crb_sto_farfield_1d`` and friends): the smallest error variance any unbiased method can
  have.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "steering_matrix",
    "f_bartlett",
    "f_mvdr",
    "f_music",
    "get_noise_subspace",
    "min_norm_vector",
    "min_norm_spectrum",
    "search_grid",
    "refined_axes",
    "spectrum_estimate",
    "root_music_1d",
    "esprit_default_row_weights",
    "esprit_1d",
    "spatial_smooth",
    "ld_stat",
    "aic",
    "mdl",
    "projm",
    "cml_objective",
    "aml_objective",
    "wsf_weight_matrix",
    "wsf_objective",
    "ml_estimate",
    "cml_estimate",
    "aml_estimate",
    "wsf_estimate",
    "crb_sto_farfield_1d",
    "crb_det_farfield_1d",
    "crb_stouc_farfield_1d",
    "ula_locations",
]

#: Valid range of a 1-D far-field angle in radians (doatools ``FarField1DSourcePlacement.VALID_RANGES``).
VALID_RANGE = (-np.pi / 2, np.pi / 2)


def ula_locations(n: int, d0: float) -> np.ndarray:
    """Element locations ``(n, 1)`` of an ``n``-element uniform linear array with spacing ``d0``,
    computed as doatools' ``UniformLinearArray`` does (``indices @ bases``)."""
    return np.arange(n).reshape((-1, 1)) @ (np.eye(1) * d0)


def _locations(positions) -> np.ndarray:
    p = np.asarray(positions, dtype=float)
    if p.ndim == 1:
        p = p.reshape((-1, 1))
    elif p.ndim == 2 and p.shape[1] == 2 and np.all(p[:, 1] == 0):
        p = p[:, :1]
    return p


def steering_matrix(positions, wavelength: float, angles_rad, derivatives: bool = False):
    """Steering matrix ``A`` (``M x K``) and, with ``derivatives``, ``dA/dtheta``.

    From ``ArrayDesign.steering_matrix`` and ``FarField1DSourcePlacement._phase_delay_matrix_rad``
    (isotropic elements, no perturbations): ``A[m, k] = exp(j 2 pi x_m sin(theta_k) / wavelength)``.
    """
    loc = _locations(positions)
    locations = np.asarray(angles_rad, dtype=float).ravel()[np.newaxis]
    s = 2 * np.pi / wavelength
    if loc.shape[1] == 1:
        D = s * np.outer(loc, np.sin(locations))
        DD = s * np.outer(loc, np.cos(locations)) if derivatives else None
    else:
        D = s * (np.outer(loc[:, 0], np.sin(locations)) + np.outer(loc[:, 1], np.cos(locations)))
        DD = (
            s * (np.outer(loc[:, 0], np.cos(locations)) - np.outer(loc[:, 1], np.sin(locations)))
            if derivatives
            else None
        )
    A = np.exp(1j * D)
    if derivatives:
        return A, A * (1j * DD)
    return A


# --------------------------------------------------------------------------- spectra
def f_bartlett(A, R):
    """Bartlett (beamscan) spectrum ``a^H R a`` per column of ``A`` (doatools ``f_bartlett``)."""
    return np.sum(A.conj() * (R @ A), axis=0).real


def f_mvdr(A, R):
    """MVDR (Capon) spectrum ``1 / (a^H R^-1 a)`` (doatools ``f_mvdr``; ``R^-1 A`` by least squares)."""
    return 1.0 / np.sum(A.conj() * np.linalg.lstsq(R, A, None)[0], axis=0).real


def f_music(A, En):
    """MUSIC pseudo-spectrum ``1 / (a^H E_n E_n^H a)`` (doatools ``f_music``)."""
    v = En.T.conj() @ A
    return np.reciprocal(np.sum(v * v.conj(), axis=0).real)


def get_noise_subspace(R, k):
    """Eigenvectors of the ``M - k`` smallest eigenvalues of ``R`` (doatools ``get_noise_subspace``)."""
    _, E = np.linalg.eigh(R)
    return E[:, :-k]


def min_norm_vector(R, k):
    """The Min-Norm vector ``d`` (doatools ``MinNorm.estimate``): the noise-subspace vector with first
    element 1 and the smallest norm, conjugated as doatools uses it."""
    En = get_noise_subspace(R, k)
    c = En[0, :]
    w = c.conj() / (np.linalg.norm(c, 2) ** 2)
    return (En @ w).conj()


def min_norm_spectrum(A, R, k):
    """Min-Norm pseudo-spectrum ``1 / |d^H a|^2`` (doatools ``MinNorm``)."""
    d = min_norm_vector(R, k)
    x = d @ A
    return np.reciprocal(x.real**2 + x.imag**2)


# --------------------------------------------------------------------------- grid search
def search_grid(size: int = 180, start: float = -np.pi / 2, stop: float = np.pi / 2) -> np.ndarray:
    """doatools' default ``FarField1DSearchGrid`` axis: ``size`` angles from ``start`` up to (not
    including) ``stop``, in radians."""
    return np.linspace(start, stop, size, endpoint=False)


def refined_axes(axis, i: int, density: int = 10, span: int = 1) -> np.ndarray:
    """doatools ``SearchGrid.create_refined_axes_at`` for one 1-D axis around index ``i``."""
    i_lb = max(0, i - span)
    i_ub = min(len(axis) - 1, i + span)
    return np.linspace(axis[i_lb], axis[i_ub], (i_ub - i_lb) * density + 1)


def _find_peaks_simple(x):
    from scipy.signal import find_peaks

    return find_peaks(x)[0]


def spectrum_estimate(
    f_sp,
    positions,
    wavelength,
    k,
    grid=None,
    refine_estimates: bool = False,
    refinement_density: int = 10,
    refinement_iters: int = 3,
    return_spectrum: bool = False,
):
    """Peak search on a spectrum (doatools ``SpectrumBasedEstimatorBase._estimate``).

    ``f_sp(A) -> spectrum`` is evaluated on the steering matrix of ``grid`` (radians; default
    :func:`search_grid`); the ``k`` largest local maxima (SciPy ``find_peaks``) are the estimates,
    sorted by angle; ``refine_estimates`` re-searches finer grids around each (doatools' grid refinement).
    Returns ``(resolved, angles_rad)`` (and the spectrum if asked); ``resolved`` is False with fewer
    than ``k`` peaks, and the angles are then None.
    """
    grid = search_grid() if grid is None else np.asarray(grid, dtype=float)
    sp = f_sp(steering_matrix(positions, wavelength, grid)).reshape(grid.shape)
    peak_indices = _find_peaks_simple(sp)
    if len(peak_indices) < k:
        return (False, None, sp) if return_spectrum else (False, None)
    peak_values = sp[peak_indices]
    top = np.argsort(peak_values)[-k:]
    idx = np.sort(peak_indices[top])
    est = grid[idx].copy()
    if refine_estimates:
        axes = [refined_axes(grid, i, refinement_density) for i in idx]
        for r in range(refinement_iters):
            for i in range(len(axes)):
                g = axes[i]
                s = f_sp(steering_matrix(positions, wavelength, g))
                i_max = s.argmax()
                est[i] = g[i_max]
                if r == refinement_iters - 1:
                    continue
                axes[i] = refined_axes(g, i_max, refinement_density)
    return (True, est, sp) if return_spectrum else (True, est)


# --------------------------------------------------------------------------- root-MUSIC, ESPRIT
def _from_z(z, wavelength, d0):
    """Angles (radians, sorted) from roots ``z`` (doatools ``FarField1DSourcePlacement.from_z``)."""
    c = 2 * np.pi * d0 / wavelength
    sin_vals = np.angle(z) / c
    locations = np.arcsin(sin_vals)
    locations.sort()
    return locations


def root_music_1d(R, k, wavelength, d0=None):
    """Root-MUSIC for a uniform linear array (doatools ``RootMUSIC1D.estimate``).

    Returns ``(resolved, angles_rad)``; ``resolved`` is False if fewer than ``k`` roots lie inside the
    unit circle. ``R`` must be in element order (left to right). Out-of-range roots give NaN angles,
    as in doatools (``arcsin`` of a value beyond 1).
    """
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError("R should be a square matrix.")
    m = R.shape[0]
    if k > m - 1:
        raise ValueError(f"Too many sources. Maximum number of resolvable sources is {m - 1}")
    if d0 is None:
        d0 = wavelength / 2.0
    En = get_noise_subspace(R, k)
    C = En @ En.T.conj()
    coeff = np.zeros((m - 1,), dtype=np.complex128)
    for i in range(1, m):
        coeff[i - 1] += np.sum(np.diag(C, i))
    coeff = np.hstack((coeff[::-1], np.sum(np.diag(C)), coeff.conj()))
    z = np.roots(coeff)
    nz = len(z)
    mask = np.ones((nz,), dtype=np.bool_)
    for i in range(nz):
        absz = abs(z[i])
        if absz > 1.0:
            mask[i] = False
        elif absz == 1.0:
            idx, dist = -1, np.inf
            for j in range(nz):
                if j != i and mask[j]:
                    cur = abs(z[i] - z[j])
                    if cur < dist:
                        dist, idx = cur, j
            if idx < 0:
                raise RuntimeError("Unpaired point found on the unit circle, which is impossible.")
            mask[idx] = False
    z = z[mask]
    order = np.argsort(1.0 - np.abs(z))
    if len(z) < k:
        return False, None
    with np.errstate(invalid="ignore"):
        return True, _from_z(z[order[:k]], wavelength, d0)


def esprit_default_row_weights(m: int) -> np.ndarray:
    """``[1, sqrt(2), sqrt(3), ..., sqrt(3), sqrt(2), 1]`` (doatools ``get_default_row_weights``)."""
    w = np.zeros((m,))
    for i in range(m // 2):
        w[i] = i + 1
        w[m - i - 1] = i + 1
    if m % 2 == 1:
        w[m // 2] = (m + 1) / 2
    return np.sqrt(w)


def esprit_1d(R, k, wavelength, d0=None, displacement: int = 1, formulation: str = "ls", row_weights="default"):
    """ESPRIT for a uniform linear array (doatools ``Esprit1D.estimate``).

    ``formulation`` is ``"ls"`` (least squares, doatools' default) or ``"tls"`` (total least squares);
    ``row_weights`` ``"default"`` (:func:`esprit_default_row_weights`), ``"none"`` or a vector.
    Returns ``(True, angles_rad)``. One deliberate fix: doatools weights two in-place *views* of the
    signal subspace, so its weighting corrupts both sub-arrays; the port weights copies (see the
    comment in the code).
    """
    m = R.shape[0]
    if displacement < 1:
        raise ValueError("Displacement must be a non-negative integer.")
    m_reduced = m - displacement
    if k > m_reduced:
        raise ValueError(f"Too many sources. Maximum number of resolvable sources is {m_reduced}")
    if d0 is None:
        d0 = wavelength / 2.0
    if isinstance(row_weights, str):
        if row_weights == "none":
            row_weights = None
        elif row_weights == "default":
            row_weights = esprit_default_row_weights(m_reduced)
        else:
            raise ValueError("When specified using a string, row weights must be either 'none' or 'default'.")
    elif isinstance(row_weights, np.ndarray):
        if row_weights.ndim != 1 or row_weights.size != m_reduced:
            raise ValueError(f"Row weights must be a vector of length {m_reduced}.")
    else:
        raise ValueError("Row weights must be 'default', 'none', or a compatible numpy vector.")
    _, E = np.linalg.eigh(R)
    Es = E[:, -k:]
    # Fix (the one deliberate difference from doatools): doatools takes Es1 and Es2 as *views* of
    # Es and weights each in place. Both multiplies therefore act on Es itself: the second one
    # (Es2 *= w) also re-weights rows that Es1 shows. Each interior row of Es ends up weighted by the
    # product of two neighbouring row weights; for 8 elements the factors on the rows of Es are
    # [1, 1.41, 2.45, 3.46, 3.46, 2.45, 1.41, 1], so Es1 (rows 0-6) and Es2 (rows 1-7) carry different weights row by
    # row and the shift
    # invariance ESPRIT relies on (Es2 = Es1 Phi) is broken. The default ESPRIT (row_weights="default",
    # displacement=1) then returns wrong angles even at high SNR (8 elements, sources at -3 and +5 deg,
    # 23 dB, 200 snapshots: -6.4 and +8.4 deg; without weights -3.0 and +5.0 deg). Copies are weighted
    # here. Without row weights, or when the sub-arrays do not overlap (2 * displacement >= m), the
    # port and doatools agree bit for bit.
    Es1 = Es[:-displacement, :].copy()
    Es2 = Es[displacement:, :].copy()
    if row_weights is not None:
        Es1 *= row_weights[:, np.newaxis]
        Es2 *= row_weights[:, np.newaxis]
    if formulation == "tls":
        C = np.hstack((Es1, Es2))
        C = C.conj().T @ C
        _, V = np.linalg.eigh(C)
        V = np.fliplr(V)
        V12 = V[:k, k:]
        V22 = V[k:, k:]
        Phi = -np.linalg.solve(V22.T, V12.T).T
    elif formulation == "ls":
        Es1_H = Es1.conj().T
        Phi = np.linalg.solve(Es1_H @ Es1, Es1_H @ Es2)
    else:
        raise ValueError("Formulation must be either 'ls' or 'tls'.")
    z = np.linalg.eigvals(Phi)
    with np.errstate(invalid="ignore"):
        return True, _from_z(z, wavelength, d0 * displacement)


# --------------------------------------------------------------------------- preprocessing, source number
def spatial_smooth(R, l, fb: bool = False):
    """Spatial smoothing with ``l`` sub-arrays (doatools ``spatial_smooth``; Pillai & Kwon 1989).

    Note the parameter: ``l`` is the number of sub-arrays (doatools), so the result is
    ``(M - l + 1) x (M - l + 1)``. RadarBench's :func:`radarbench.angle.spatial_smoothing` takes the
    sub-array *length* ``L = M - l + 1`` instead.
    """
    m = R.shape[0]
    if l < 1 or l > m:
        raise ValueError(f"The number of subarrays must be within [1, {m}].")
    Rf = R[: m - l + 1, : m - l + 1].copy()
    for i in range(1, l):
        Rf += R[i : i + m - l + 1, i : i + m - l + 1]
    Rf /= l
    if not fb:
        return Rf
    if np.iscomplexobj(Rf):
        return 0.5 * (Rf + np.flip(Rf).conj())
    return 0.5 * (Rf + np.flip(Rf))


def ld_stat(l, n_sources, n_snapshots):
    """MDL/AIC log-likelihood statistic (doatools ``ld_stat``); ``l`` ascending eigenvalues."""
    from math import log

    n_sensors = l.size
    diff = n_sensors - n_sources
    l = l[:diff]
    return n_snapshots * diff * log(np.sum(l) / diff / (np.prod(l) ** (1.0 / diff)))


def aic(x, n_snapshots):
    """Number of sources by AIC (doatools ``aic``); ``x`` eigenvalues (ascending) or a covariance."""
    if x.ndim > 1:
        x = np.linalg.eigvalsh(x)
    n = x.size
    ld = np.zeros((n, 1))
    for i in range(n):
        ld[i] = ld_stat(x, i, n_snapshots) + i * (2 * n - i)
    return int(np.argmin(ld))


def mdl(x, n_snapshots):
    """Number of sources by MDL (doatools ``mdl``); ``x`` eigenvalues (ascending) or a covariance."""
    from math import log

    if x.ndim > 1:
        x = np.linalg.eigvalsh(x)
    n = x.size
    ld = np.zeros((n, 1))
    for i in range(n):
        ld[i] = ld_stat(x, i, n_snapshots) + 0.5 * (i * (2 * n - i) + 1) * log(n_snapshots)
    return int(np.argmin(ld))


# --------------------------------------------------------------------------- maximum likelihood
def projm(A, use_pinv: bool = False):
    """Projection onto the columns of ``A`` (doatools ``projm``)."""
    if use_pinv:
        return A @ np.linalg.pinv(A)
    if np.iscomplexobj(A):
        A_H = A.conj().T
        return A @ np.linalg.solve(A_H @ A, A_H)
    return A @ np.linalg.solve(A.T @ A, A.T)


def cml_objective(x, R, positions, wavelength):
    """CML cost ``tr(P_A_perp R)`` (doatools ``CMLEstimator._eval_nll``; Van Trees 8.5.2)."""
    A = steering_matrix(positions, wavelength, x)
    PPA = np.eye(R.shape[0]) - projm(A, True)
    return np.real(np.trace(PPA @ R))


def aml_objective(x, R, positions, wavelength):
    """AML cost ``log det(P_A R P_A + tr(P_A_perp R) P_A_perp / (M - K))`` (doatools
    ``AMLEstimator._eval_nll``; Van Trees 8.6.1)."""
    m, k = R.shape[0], len(x)
    A = steering_matrix(positions, wavelength, x)
    PA = projm(A, True)
    PPA = np.eye(m) - PA
    H = PA @ R @ PA + np.trace(PPA @ R) / (m - k) * PPA
    H += H.conj().T
    H *= 0.5
    sgn, nll_val = np.linalg.slogdet(H)
    if sgn <= 0:
        return np.inf
    return nll_val


def wsf_weight_matrix(R, k):
    """``M = E_s diag(w) E_s^H`` with WSF's asymptotically optimal weights (doatools
    ``WSFEstimator._prepare_m``; Viberg & Ottersten 1991)."""
    v, E = np.linalg.eigh(R)
    Es = E[:, -k:]
    vs = v[-k:]
    sigma_est = np.sum(v[:-k]) / (R.shape[0] - k)
    vt = vs - sigma_est
    w = vt * vt / vs
    return (Es * w) @ Es.conj().T


def wsf_objective(x, M, positions, wavelength):
    """WSF cost ``tr(P_A_perp M)`` (doatools ``WSFEstimator._eval_nll``; Van Trees 8.5.3)."""
    A = steering_matrix(positions, wavelength, x)
    PPA = np.eye(M.shape[0]) - projm(A, True)
    return np.real(np.trace(PPA @ M))


def ml_estimate(objective, R, x0_rad, positions, wavelength, **kwargs):
    """Minimise ``objective(x, R, positions, wavelength)`` from ``x0_rad`` by SciPy's L-BFGS-B with
    the bounds ``[-pi/2, pi/2]`` per angle (doatools ``CovarianceBasedMLEstimator.estimate``).
    Returns ``(resolved, angles_rad)`` (in the order of ``x0_rad``, not sorted, as doatools)."""
    from scipy.optimize import minimize

    x0 = np.asarray(x0_rad, dtype=float).copy().flatten()
    k = x0.size
    if k > R.shape[0] - 1:
        raise ValueError(f"Too many sources. Maximum number of resolvable sources is {R.shape[0] - 1}")
    res = minimize(
        lambda x: objective(x, R, positions, wavelength), x0, method="L-BFGS-B", bounds=[VALID_RANGE] * k, **kwargs
    )
    if res.success:
        return True, res.x.copy()
    return False, None


def cml_estimate(R, x0_rad, positions, wavelength, **kwargs):
    """Conditional (deterministic) maximum likelihood (doatools ``CMLEstimator``)."""
    return ml_estimate(cml_objective, R, x0_rad, positions, wavelength, **kwargs)


def aml_estimate(R, x0_rad, positions, wavelength, **kwargs):
    """Asymptotic (stochastic) maximum likelihood (doatools ``AMLEstimator``)."""
    return ml_estimate(aml_objective, R, x0_rad, positions, wavelength, **kwargs)


def wsf_estimate(R, x0_rad, positions, wavelength, **kwargs):
    """Weighted subspace fitting (doatools ``WSFEstimator``)."""
    k = np.asarray(x0_rad).size
    M = wsf_weight_matrix(R, k)
    return ml_estimate(lambda x, _R, p, w: wsf_objective(x, M, p, w), R, x0_rad, positions, wavelength, **kwargs)


# --------------------------------------------------------------------------- Cramer-Rao bounds
def _p_matrix(p, k):
    if np.isscalar(p):
        P = np.zeros((k, k))
        np.fill_diagonal(P, p)
        return P
    p = np.asarray(p)
    if p.ndim == 1:
        if len(p) != k:
            raise ValueError("The length of the input vector does not match the number of sources.")
        return np.diag(p)
    if p.shape != (k, k):
        raise ValueError("The shape of the input matrix does not match the number of sources.")
    return p


def _p_vector(p, k):
    if np.isscalar(p):
        return np.full((k,), p)
    p = np.asarray(p)
    if p.ndim == 1:
        if len(p) != k:
            raise ValueError("The length of the input vector does not match the number of sources.")
        return np.array(p)
    return np.diag(p)


def crb_sto_farfield_1d(positions, angles_rad, wavelength, p, sigma, n_snapshots: int = 1):
    """Stochastic CRB matrix for the angles (rad^2) (doatools ``crb_sto_farfield_1d``; Stoica &
    Nehorai 1990). ``p``: source power(s) or source covariance; ``sigma``: noise variance."""
    k = np.asarray(angles_rad).size
    P = _p_matrix(p, k)
    A, D = steering_matrix(positions, wavelength, angles_rad, True)
    m = A.shape[0]
    A_H = A.T.conj()
    I = np.eye(m)
    R = A @ P @ A_H + sigma * I
    P_A = A @ np.linalg.solve(A_H @ A, A_H)
    H = D.T.conj() @ (I - P_A) @ D
    CRB = (H * ((P @ (A_H @ np.linalg.solve(R, A)) @ P).T)).real
    CRB = np.linalg.inv(CRB) * (sigma / n_snapshots / 2)
    return 0.5 * (CRB + CRB.T)


def crb_det_farfield_1d(positions, angles_rad, wavelength, P, sigma, n_snapshots: int = 1):
    """Deterministic (conditional) CRB matrix (doatools ``crb_det_farfield_1d``). ``P`` is the
    sample covariance of the source signals (``K x K``)."""
    P = np.asarray(P)
    k = np.asarray(angles_rad).size
    if P.ndim != 2 or P.shape != (k, k):
        raise ValueError("The sample covariance matrix of the source signals must be a K x K matrix.")
    A, D = steering_matrix(positions, wavelength, angles_rad, True)
    m = A.shape[0]
    P_A = projm(A)
    H = D.conj().T @ (np.eye(m) - P_A) @ D
    CRB = np.linalg.inv((H * P.T).real) * (sigma / n_snapshots / 2)
    return 0.5 * (CRB + CRB.T)


def crb_stouc_farfield_1d(positions, angles_rad, wavelength, p, sigma, n_snapshots: int = 1):
    """Stochastic CRB with uncorrelated sources known to be uncorrelated (doatools
    ``crb_stouc_farfield_1d``)."""
    k = np.asarray(angles_rad).size
    p = _p_vector(p, k)
    A, DA = steering_matrix(positions, wavelength, angles_rad, True)
    m = A.shape[0]
    A_H = A.conj().T
    DA_H = DA.conj().T
    R = (A * p) @ A_H + sigma * np.eye(m)
    R_inv = np.linalg.inv(R)
    R_inv = 0.5 * (R_inv + R_inv.conj().T)
    DRD = DA_H @ R_inv @ DA
    DRA = DA_H @ R_inv @ A
    ARD = A_H @ R_inv @ DA
    ARA = A_H @ R_inv @ A
    PP = np.outer(p, p)
    FIM_tt = 2.0 * ((DRD.T * ARA + DRA.conj() * ARD) * PP).real
    FIM_pp = (ARA.conj().T * ARA).real
    R_inv2 = R_inv @ R_inv
    FIM_ss = np.trace(R_inv2).real
    FIM_tp = 2.0 * (DRA.conj() * (p[:, np.newaxis] * ARA)).real
    FIM_ts = 2.0 * (p * np.sum(DA.conj() * (R_inv2 @ A), axis=0)).real[:, np.newaxis]
    FIM_ps = np.sum(A.conj() * (R_inv2 @ A), axis=0).real[:, np.newaxis]
    FIM = np.block(
        [
            [FIM_tt, FIM_tp, FIM_ts],
            [FIM_tp.conj().T, FIM_pp, FIM_ps],
            [FIM_ts.conj().T, FIM_ps.conj().T, FIM_ss],
        ]
    )
    CRB = np.linalg.inv(FIM)[:k, :k] / n_snapshots
    return 0.5 * (CRB + CRB.T)
