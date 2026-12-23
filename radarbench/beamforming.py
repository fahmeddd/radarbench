"""Beamforming: designing array weights, adaptive interference rejection, array geometry.

:mod:`radarbench.angle` answers "where did this echo come from?" (Bartlett, MVDR,
MUSIC, ESPRIT, IAA spectra). This module answers the other half of array
processing: "how do I *combine* the channels so that I hear one direction and not
another?". Everything here builds on :mod:`radarbench.angle` (steering vectors,
covariance, diagonal loading) and :mod:`radarbench.processing` (tapers).

First principles
----------------
An array of ``N`` receivers sees a plane wave from direction ``theta`` as the same
signal with a different phase on each element: the **steering vector**
``a(theta)`` (see :func:`radarbench.angle.array_steering`). A **beamformer** is a
weight vector ``w``: it multiplies each channel by a complex number and adds them,

    y = w^H x = sum_n conj(w_n) x_n .

The **beam pattern** is how strongly a unit wave from ``theta`` comes out:
``|w^H a(theta)|^2``. Every design below is a recipe for choosing ``w``:

* *steering* (``w = a(theta0)``): line up the phases toward ``theta0`` (delay-and-sum);
* *tapers* (Taylor, Dolph-Chebyshev, Kaiser): shrink the edge elements to trade a
  slightly wider beam for much lower sidelobes, exactly like an FFT window;
* *nulls*: the smallest change to ``w`` that makes the pattern zero (or a chosen
  depth) toward named directions;
* *adaptive* (MVDR / SMI, LCMV, GSC, sidelobe canceller): measure the
  interference with the covariance ``R`` and let algebra place the nulls:
  ``w = R^-1 a / (a^H R^-1 a)`` keeps gain 1 toward ``a`` and minimises
  everything else;
* *robust* versions (diagonal loading, robust Capon, eigenspace) that stay sane
  when ``R`` comes from few snapshots or ``a`` is slightly wrong.

Conventions: the beam output is ``y = w^H x``; a constraint matrix ``C`` (columns
are steering vectors) and response vector ``f`` mean ``C^H w = f``; positions are
``(n, 2)`` arrays of (horizontal, vertical) metres, as in :mod:`radarbench.angle`.
Every formula is the textbook one (Van Trees, *Optimum Array Processing*, 2002;
Monzingo, Haupt & Miller, *Introduction to Adaptive Arrays*, 2011; Mailloux,
*Phased Array Antenna Handbook*; Li & Stoica, *Robust Adaptive Beamforming*, 2006);
docs/beamforming.md explains each one for beginners.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .angle import _ula_order, _ura_layout, array_steering, covariance, diagonal_loading, golden_max
from .processing import get_window
from .waveforms.base import C as SPEED_OF_LIGHT

__all__ = [
    "beam_pattern",
    "pattern_db",
    "steering_weights",
    "taper",
    "taylor_distribution",
    "peak_sidelobe_db",
    "half_power_beamwidth_deg",
    "beamwidth_formula_deg",
    "directivity",
    "directivity_db",
    "null_weights",
    "constrained_least_change",
    "mvdr_weights",
    "lcmv_weights",
    "blocking_matrix",
    "GSC",
    "gsc_weights",
    "smi_weights",
    "sinr",
    "optimum_sinr",
    "rmb_mean_loss",
    "rmb_cdf",
    "snapshots_for_loss",
    "lsmi_mean_loss",
    "loaded_null_depth_db",
    "cox_mismatch_sinr",
    "robust_capon_weights",
    "eigenspace_weights",
    "slc_weights",
    "slc_output",
    "slc_residual_power",
    "slc_cancellation_ratio",
    "slc_mean_residual_factor",
    "ula_positions",
    "ura_positions",
    "uca_positions",
    "nested_array",
    "coprime_array",
    "minimum_redundancy_array",
    "MRA_TABLE",
    "difference_coarray",
    "contiguous_lag_extent",
    "mimo_virtual_positions",
    "grating_lobe_angles",
    "max_spacing_no_grating",
    "squint_angle_deg",
    "max_squint_deg",
    "channel_errors",
    "expected_sidelobe_floor_db",
    "mutual_coupling_matrix",
    "apply_beamformer",
    "whiten",
    "estimate_interference_covariance",
    "interference_projector",
    "adaptive_angle",
    "BeamformResult",
    "beamform_stage",
    "DirectionalNoise",
    "BEAMFORM_METHODS",
]


# ==========================================================================
# 1. patterns, steering and tapers
# ==========================================================================


def _pos(positions) -> np.ndarray:
    p = np.asarray(positions, dtype=float)
    if p.ndim == 1:
        p = np.column_stack([p, np.zeros(len(p))])
    return p.reshape(-1, 2)


def steering_weights(
    positions, steer_deg: float, f0: float, f: float | None = None, el_deg: float = 0.0, mode: str = "phase"
) -> np.ndarray:
    """Weights that point a beam at ``steer_deg``, as an array would really apply them.

    ``mode="phase"``: **phase shifters** set once for the design frequency ``f0``.
    A phase shifter adds a fixed phase, the same at every frequency, so a signal
    at another frequency ``f`` gets the wrong phase gradient and the beam points
    somewhere else (beam squint, :func:`squint_angle_deg`). ``f`` is ignored.

    ``mode="ttd"``: **true time delay**. Each element is delayed by the extra
    path ``(h sin az cos el + v sin el) / c``; a delay is a phase that grows in
    proportion to frequency, so at frequency ``f`` the weights equal the
    steering vector *at f* and the beam points at ``steer_deg`` for every ``f``.

    Returns ``w`` (N,) with ``w^H a = N`` toward the steered direction at ``f0``.
    """
    p = _pos(positions)
    if mode == "phase":
        freq = f0
    elif mode == "ttd":
        freq = f0 if f is None else f
    else:
        raise ValueError("mode must be 'phase' or 'ttd'")
    return array_steering(p, SPEED_OF_LIGHT / freq, steer_deg, el_deg)[0]


def beam_pattern(w, positions, wavelength: float, az_deg, el_deg=0.0) -> np.ndarray:
    """Linear power pattern ``|w^H a(az, el)|^2`` of weights ``w`` (not normalised)."""
    a = array_steering(_pos(positions), wavelength, az_deg, el_deg)
    return np.abs(a @ np.conj(np.asarray(w))) ** 2


def pattern_db(w, positions, wavelength: float, az_deg, el_deg=0.0, reference: float | None = None) -> np.ndarray:
    """Beam pattern in dB relative to ``reference`` (linear power; default: the pattern's maximum)."""
    p = beam_pattern(w, positions, wavelength, az_deg, el_deg)
    ref = float(np.max(p)) if reference is None else float(reference)
    return 10 * np.log10(np.maximum(p / ref, 1e-30))


def _taylor_coefficients(nbar: int, sll_db: float) -> np.ndarray:
    """``F_m`` (m = 1..nbar-1) of Taylor's line-source distribution (Taylor 1955)."""
    a = np.arccosh(10 ** (sll_db / 20)) / np.pi
    s2 = nbar**2 / (a**2 + (nbar - 0.5) ** 2)
    ma = np.arange(1, nbar)
    fm = np.zeros(nbar - 1)
    for i, m in enumerate(ma):
        num = (-1) ** (m + 1) * np.prod(1 - m**2 / s2 / (a**2 + (ma - 0.5) ** 2))
        den = 2 * np.prod(1 - m**2 / np.delete(ma, i) ** 2)
        fm[i] = num / den
    return fm


def taylor_distribution(p, nbar: int = 4, sll_db: float = 30.0) -> np.ndarray:
    """Taylor's continuous aperture illumination at normalised positions ``p`` in [-1, 1].

    ``g(p) = 1 + 2 sum_m F_m cos(m pi p)``: the illumination of a continuous
    line source whose ``nbar - 1`` nearest sidelobes sit at ``-sll_db`` and the
    rest fall off like a uniform aperture's. Sampling it at each element's
    position gives a taper for *any* element layout, which is how tapers are put
    on arrays whose elements are not evenly spaced. For an evenly spaced array it
    equals :func:`radarbench.processing.taylor_window` (up to scale).
    """
    fm = _taylor_coefficients(int(nbar), float(sll_db))
    p = np.asarray(p, dtype=float)
    m = np.arange(1, int(nbar))
    return 1 + 2 * np.sum(fm[:, None] * np.cos(np.pi * m[:, None] * p.ravel()[None, :]), axis=0).reshape(p.shape)


def _window_1d(kind, n: int, sll_db, nbar, beta) -> np.ndarray:
    k = (kind or "rect").lower()
    if k in ("uniform", "rect"):
        return np.ones(n)
    if k == "taylor":
        return get_window(("taylor", nbar, sll_db), n)
    if k in ("chebyshev", "dolph", "dolph-chebyshev"):
        return get_window(("chebyshev", sll_db), n)
    if k == "kaiser":
        return get_window(("kaiser", beta), n)
    return get_window(k, n)


def _norm_coord(x: np.ndarray) -> np.ndarray:
    """Positions -> p in (-1, 1): the element's place along an aperture one spacing longer
    than the array (as each element 'owns' half a spacing either side)."""
    u = np.unique(np.round(x, 12))
    if len(u) < 2:
        return np.zeros_like(x)
    step = float(np.mean(np.diff(u)))
    length = float(np.ptp(x)) + step
    return 2 * (x - (x.min() + x.max()) / 2) / length


def taper(
    positions,
    kind: str = "taylor",
    sll_db: float = 30.0,
    nbar: int = 4,
    beta: float = 6.0,
    sll_v_db: float | None = None,
) -> np.ndarray:
    """Amplitude taper (real, peak 1) for an array of any layout, in element order.

    * **uniform linear** layout: the 1-D window from :mod:`radarbench.processing`
      (``"taylor"``, ``"chebyshev"`` = Dolph-Chebyshev, ``"kaiser"``, ``"hann"``,
      ``"uniform"``...), placed left to right;
    * **full rectangular grid**: the product of a horizontal and a vertical 1-D
      window (``sll_v_db`` sets the vertical sidelobe level, default the same).
      A separable taper gives each principal cut exactly the 1-D sidelobe level;
    * **any other layout** (``"taylor"`` only): Taylor's continuous distribution
      sampled at each element (:func:`taylor_distribution`), separable in h and v.
      Dolph-Chebyshev is defined only for evenly spaced elements.
    """
    p = _pos(positions)
    n = len(p)
    sll_v = sll_db if sll_v_db is None else sll_v_db
    ula = _ula_order(p)
    if ula is not None:
        order = ula[0]
        w = np.empty(n)
        w[order] = _window_1d(kind, n, sll_db, nbar, beta)
        return w / w.max()
    flat_v = np.ptp(p[:, 1]) == 0
    flat_h = np.ptp(p[:, 0]) == 0
    lay = None if (flat_v or flat_h) else _ura_layout(p)
    if lay is not None:
        order, n_h, n_v, _, _ = lay
        g = np.kron(_window_1d(kind, n_h, sll_db, nbar, beta), _window_1d(kind, n_v, sll_v, nbar, beta))
        w = np.empty(n)
        w[order] = g
        return w / w.max()
    k = (kind or "").lower()
    if k in ("uniform", "rect"):
        return np.ones(n)
    if k != "taylor":
        raise ValueError(f"taper {kind!r} needs evenly spaced elements; use 'taylor' for this layout")
    w = np.ones(n)
    if not flat_h:
        w = w * taylor_distribution(_norm_coord(p[:, 0]), nbar, sll_db)
    if not flat_v:
        w = w * taylor_distribution(_norm_coord(p[:, 1]), nbar, sll_v)
    return w / w.max()


def _u_pattern(w, positions, wavelength, u0: float = 0.0, n_grid: int = 1 << 15, axis: int = 0):
    """Pattern along one principal axis, in direction cosine ``u`` over [-1, 1]."""
    p = _pos(positions)
    u = np.linspace(-1.0, 1.0, n_grid)
    a = np.exp(1j * 2 * np.pi * np.outer(u, p[:, axis]) / wavelength)
    pw = np.abs(a @ np.conj(np.asarray(w))) ** 2
    return u, 10 * np.log10(np.maximum(pw / pw.max(), 1e-30))


def peak_sidelobe_db(w, positions, wavelength: float, axis: int = 0, n_grid: int = 1 << 15) -> float:
    """Highest sidelobe (dB below the main-lobe peak, negative) along one principal axis.

    The pattern is evaluated in direction-cosine space ``u = sin(angle)`` over the
    visible region; the main lobe is the region around the peak down to the first
    minimum on each side, and everything else is sidelobe.
    """
    _, pdb = _u_pattern(w, positions, wavelength, n_grid=n_grid, axis=axis)
    i = int(np.argmax(pdb))
    r = i
    while r + 1 < len(pdb) and pdb[r + 1] <= pdb[r]:
        r += 1
    left = i
    while left - 1 >= 0 and pdb[left - 1] <= pdb[left]:
        left -= 1
    side = np.r_[pdb[:left], pdb[r + 1 :]]
    return float(side.max()) if len(side) else -np.inf


def half_power_beamwidth_deg(w, positions, wavelength: float, steer_deg: float = 0.0, el_deg: float = 0.0) -> float:
    """Measured -3 dB (half power) beamwidth in azimuth, degrees, of weights ``w``.

    Found by root-finding on the pattern itself: from the steered direction, bisect
    each side for the angle where the power is half the peak.
    """
    p = _pos(positions)
    peak = float(beam_pattern(w, p, wavelength, steer_deg, el_deg)[0])
    f = lambda t: float(beam_pattern(w, p, wavelength, t, el_deg)[0]) - 0.5 * peak  # noqa: E731
    est = beamwidth_formula_deg(
        len(p), np.ptp(p[:, 0]) / max(len(np.unique(np.round(p[:, 0], 12))) - 1, 1), wavelength, steer_deg
    )
    edges = []
    for sgn in (-1.0, 1.0):
        lo, hi = steer_deg, steer_deg + sgn * 0.3 * est
        while f(hi) > 0:
            lo, hi = hi, hi + sgn * 0.3 * est
            if abs(hi) >= 90:
                hi = sgn * 90.0
                break
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        edges.append(0.5 * (lo + hi))
    return float(edges[1] - edges[0])


def beamwidth_formula_deg(
    n: int, spacing: float, wavelength: float, steer_deg: float = 0.0, broadening: float = 1.0
) -> float:
    """Textbook half-power beamwidth of a uniform linear array (degrees).

    ``theta_3dB = 0.8859 * broadening * lambda / (N d cos(theta0))`` radians. 0.8859
    is where ``|sin(N x)/(N sin x)|^2`` falls to one half; the aperture ``N d`` shrinks
    to ``N d cos(theta0)`` when seen from a steered angle, so beams broaden as they
    scan. ``broadening`` > 1 accounts for a taper (about 1.2-1.4 for 30-40 dB tapers).
    """
    return float(np.degrees(0.8859 * broadening * wavelength / (n * spacing * np.cos(np.radians(steer_deg)))))


def directivity(w, positions, wavelength: float, steer_deg: float = 0.0, el_deg: float = 0.0) -> float:
    """Directivity (linear) of an array of isotropic elements with weights ``w``.

    Directivity = power density toward the beam / power density averaged over all
    directions. For isotropic elements the average can be done in closed form:
    two elements a distance ``d`` apart contribute ``sin(k d)/(k d)`` to it, so

        D = |w^H a0|^2 / (w^H B w),   B_mn = sinc(2 |r_m - r_n| / lambda)

    (numpy's sinc(x) = sin(pi x)/(pi x)). With half-wavelength spacing ``B = I``
    and a uniform array has ``D = N`` exactly; a taper gives
    ``D = |sum w|^2 / sum |w|^2`` (the taper efficiency times N).
    """
    p = _pos(positions)
    w = np.asarray(w, dtype=complex)
    a0 = array_steering(p, wavelength, steer_deg, el_deg)[0]
    dist = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))
    b = np.sinc(2 * dist / wavelength)
    return float(np.abs(np.vdot(w, a0)) ** 2 / np.real(np.conj(w) @ b @ w))


def directivity_db(w, positions, wavelength: float, steer_deg: float = 0.0, el_deg: float = 0.0) -> float:
    """:func:`directivity` in dBi."""
    return 10 * math.log10(directivity(w, positions, wavelength, steer_deg, el_deg))


# ==========================================================================
# 2. pattern synthesis with nulls
# ==========================================================================


def constrained_least_change(w0, cons, f) -> np.ndarray:
    """The weights closest to ``w0`` (least squares) that satisfy ``cons^H w = f`` exactly.

    ``w = w0 + C (C^H C)^-1 (f - C^H w0)``: project the required correction onto
    the span of the constraint vectors (Van Trees 2002, sec. 3.7). Changing ``w0``
    as little as possible keeps the rest of the pattern (its taper, its sidelobes)
    almost as it was.
    """
    cmat = np.asarray(cons, dtype=complex)
    if cmat.ndim == 1:
        cmat = cmat[:, None]
    w0 = np.asarray(w0, dtype=complex)
    f = np.atleast_1d(np.asarray(f, dtype=complex))
    return w0 + cmat @ np.linalg.solve(cmat.conj().T @ cmat, f - cmat.conj().T @ w0)


def null_weights(
    positions,
    wavelength: float,
    steer_deg: float,
    null_deg,
    taper_w=None,
    depth_db=None,
    el_deg: float = 0.0,
    null_el_deg=0.0,
) -> np.ndarray:
    """Steered (optionally tapered) beam with nulls placed toward ``null_deg``.

    ``depth_db`` (scalar or one per null; None = perfect nulls) is the pattern
    level wanted in each null direction **relative to the gain in the steered
    direction**, e.g. -60. The gain toward ``steer_deg`` is held exactly, and the
    weights move as little as possible from the quiescent (un-nulled) beam, so the
    pattern elsewhere barely changes (:func:`constrained_least_change`).
    """
    p = _pos(positions)
    a0 = array_steering(p, wavelength, steer_deg, el_deg)[0]
    t = np.ones(len(p)) if taper_w is None else np.asarray(taper_w)
    w0 = t * a0
    nulls = np.atleast_1d(np.asarray(null_deg, dtype=float))
    an = array_steering(p, wavelength, nulls, null_el_deg)  # (L, N)
    g0 = np.vdot(a0, w0)  # a0^H w0
    if depth_db is None:
        tgt = np.zeros(len(nulls), dtype=complex)
    else:
        depth = np.broadcast_to(np.asarray(depth_db, dtype=float), (len(nulls),))
        resp = an.conj() @ w0
        ph = np.where(np.abs(resp) > 0, resp / np.maximum(np.abs(resp), 1e-300), 1.0)
        tgt = 10 ** (depth / 20) * abs(g0) * ph
    cons = np.column_stack([a0, an.T])
    return constrained_least_change(w0, cons, np.r_[g0, tgt])


# ==========================================================================
# 3. optimum and adaptive beamformers
# ==========================================================================


def _loaded(r, loading):
    r = np.asarray(r, dtype=complex)
    if isinstance(loading, (str, tuple)) or loading:
        return diagonal_loading(r, loading)
    return r


def mvdr_weights(R, a, loading=0.0) -> np.ndarray:
    """MVDR (Capon) weights ``w = R^-1 a / (a^H R^-1 a)``.

    Minimum variance, distortionless response: of all weights that pass the look
    direction with gain exactly 1 (``w^H a = 1``), these let through the least total
    power, so every interferer is suppressed as much as the noise allows. When ``R``
    is the interference-plus-noise covariance they maximise the output SINR.
    ``a`` may be ``(N,)`` or ``(B, N)`` (one beam per row); ``loading`` as in
    :func:`radarbench.angle.diagonal_loading` (0 = none).
    """
    r = _loaded(R, loading)
    a = np.asarray(a, dtype=complex)
    a2 = np.atleast_2d(a)
    ria = np.linalg.solve(r, a2.T)  # (N, B)
    den = np.einsum("nb,nb->b", a2.T.conj(), ria)
    w = (ria / den).T
    return w[0] if a.ndim == 1 else w


def lcmv_weights(R, C, f, loading=0.0) -> np.ndarray:
    """LCMV weights ``w = R^-1 C (C^H R^-1 C)^-1 f``: minimum output power with ``C^H w = f``.

    Linearly constrained minimum variance: each column of ``C`` is a direction
    (or a derivative of one) and ``f`` the response wanted there: 1 to pass, 0 for
    a fixed null, a few columns of 1 to widen the main beam so a slightly wrong
    look direction is not cancelled. With one constraint ``(a, 1)`` it is MVDR.
    """
    r = _loaded(R, loading)
    cmat = np.asarray(C, dtype=complex)
    if cmat.ndim == 1:
        cmat = cmat[:, None]
    f = np.atleast_1d(np.asarray(f, dtype=complex))
    ric = np.linalg.solve(r, cmat)
    return ric @ np.linalg.solve(cmat.conj().T @ ric, f)


def blocking_matrix(C) -> np.ndarray:
    """``B`` (N, N - L) with orthonormal columns and ``C^H B = 0``: it blocks every constrained direction."""
    cmat = np.asarray(C, dtype=complex)
    if cmat.ndim == 1:
        cmat = cmat[:, None]
    u, _, _ = np.linalg.svd(cmat, full_matrices=True)
    return u[:, cmat.shape[1] :]


@dataclass
class GSC:
    """Generalised sidelobe canceller (Griffiths & Jim 1982) in closed form.

    ``w_q`` is the fixed *quiescent* beam that meets the constraints on its own;
    ``B`` the blocking matrix, whose outputs contain no look-direction signal; ``w_a``
    the adaptive weights that cancel from the quiescent output whatever the blocked
    channels can predict. Total weights ``w = w_q - B w_a``.
    """

    w: np.ndarray
    w_q: np.ndarray
    B: np.ndarray
    w_a: np.ndarray


def gsc_weights(R, C, f) -> GSC:
    """Closed-form GSC: ``w_q = C (C^H C)^-1 f``, ``w_a = (B^H R B)^-1 B^H R w_q``.

    Why it equals LCMV (and MVDR for one constraint): any ``w`` meeting
    ``C^H w = f`` can be written ``w_q - B v``; minimising the output power over
    the free part ``v`` is an ordinary (unconstrained) Wiener problem, whose answer
    is ``w_a``. Same optimum, but the constraint is now built into the structure,
    so ``w_a`` can be adapted by any unconstrained method (LMS, RLS, ...).
    """
    cmat = np.asarray(C, dtype=complex)
    if cmat.ndim == 1:
        cmat = cmat[:, None]
    f = np.atleast_1d(np.asarray(f, dtype=complex))
    r = np.asarray(R, dtype=complex)
    w_q = cmat @ np.linalg.solve(cmat.conj().T @ cmat, f)
    b = blocking_matrix(cmat)
    w_a = np.linalg.solve(b.conj().T @ r @ b, b.conj().T @ r @ w_q)
    return GSC(w_q - b @ w_a, w_q, b, w_a)


def smi_weights(snapshots, a, loading=0.0) -> np.ndarray:
    """Sample matrix inversion: MVDR weights from the sample covariance of ``snapshots`` (K, N)."""
    return mvdr_weights(covariance(snapshots), a, loading)


def sinr(w, a, R_in, signal_power: float = 1.0) -> float:
    """Output signal-to-interference-plus-noise ratio ``p |w^H a|^2 / (w^H R_in w)`` (linear)."""
    w = np.asarray(w, dtype=complex)
    return float(signal_power * np.abs(np.vdot(w, a)) ** 2 / np.real(np.vdot(w, np.asarray(R_in) @ w)))


def optimum_sinr(a, R_in, signal_power: float = 1.0) -> float:
    """Best achievable SINR, ``p a^H R_in^-1 a`` (reached by MVDR with the true ``R_in``)."""
    a = np.asarray(a, dtype=complex)
    return float(signal_power * np.real(np.vdot(a, np.linalg.solve(R_in, a))))


def rmb_mean_loss(n_snapshots: int, n_elements: int) -> float:
    """Reed-Mallett-Brennan: mean SINR loss of SMI/MVDR from ``K`` snapshots, ``(K + 2 - N) / (K + 1)``.

    With ``K`` independent, signal-free snapshots of complex Gaussian interference
    plus noise, the ratio ``rho = SINR(SMI) / SINR(optimum)`` follows a
    Beta(K - N + 2, N - 1) distribution, whatever the interference is (Reed,
    Mallett & Brennan 1974). ``K = 2N - 3`` snapshots give a mean loss of 3 dB.
    """
    k, n = int(n_snapshots), int(n_elements)
    if k < n:
        raise ValueError("SMI without loading needs at least N snapshots")
    return (k + 2 - n) / (k + 1)


def rmb_cdf(rho, n_snapshots: int, n_elements: int) -> np.ndarray:
    """CDF of the RMB SINR-loss ratio: Beta(K - N + 2, N - 1), exact for integer parameters.

    Uses the identity ``I_x(a, b) = P(Binomial(a + b - 1, x) >= a)``.
    """
    a, b = int(n_snapshots) - int(n_elements) + 2, int(n_elements) - 1
    x = np.clip(np.asarray(rho, dtype=float), 0.0, 1.0)
    m = a + b - 1
    j = np.arange(a, m + 1)
    logc = np.array([math.lgamma(m + 1) - math.lgamma(k + 1) - math.lgamma(m - k + 1) for k in j])
    with np.errstate(divide="ignore"):
        lx, l1x = np.log(x)[..., None], np.log1p(-x)[..., None]
        terms = np.exp(logc + j * lx + (m - j) * l1x)
    out = np.sum(np.nan_to_num(terms), axis=-1)
    return np.where(x >= 1.0, 1.0, out)


def snapshots_for_loss(n_elements: int, loss_db: float = 3.0) -> int:
    """Smallest ``K`` whose RMB mean loss is no worse than ``loss_db`` (3 dB -> ``2N - 3``)."""
    target = 10 ** (-loss_db / 10) * (1 - 5e-3)  # "3 dB" means a factor of 2 (3.01 dB)
    k = int(n_elements)
    while rmb_mean_loss(k, n_elements) < target:
        k += 1
    return k


def lsmi_mean_loss(n_snapshots: int, n_interferers: int) -> float:
    """Approximate mean SINR loss of *loaded* SMI with ``L`` strong interferers, ``(K - L + 1)/(K + 1)``.

    Diagonal loading (a little above the noise power, far below the interferers)
    makes SMI converge as if the array had only ``L + 1`` degrees of freedom: the
    loading hides the random noise eigenvalues, so only the ``L`` interference
    directions have to be learned from data (Cheremisin 1982; Gierull 1997).
    The famous rule of thumb: ``K = 2L`` snapshots for 3 dB, however many elements.
    """
    k, l_ = int(n_snapshots), int(n_interferers)
    return (k - l_ + 1) / (k + 1)


def loaded_null_depth_db(
    n_elements: int, interferer_power: float, noise_power: float = 1.0, loading: float = 0.0
) -> float:
    """How deep MVDR (with loading ``delta``) nulls a single interferer, relative to the quiescent beam.

    With ``R = sigma^2 I + J v v^H`` (``|v|^2 = N``), the matrix inversion lemma gives the
    weights ``(sigma^2 + delta) (R + delta I)^-1 a = a - J v (v^H a) / (sigma^2 + delta + N J)``,
    so their response toward ``v`` is the quiescent (conventional) one times
    ``(sigma^2 + delta) / (sigma^2 + delta + N J)``. Loading ``delta`` therefore
    makes every null shallower: a null is only as deep as the interferer stands
    above noise **plus loading**.
    """
    s = noise_power + loading
    return float(20 * np.log10(s / (s + n_elements * interferer_power)))


def cox_mismatch_sinr(a_true, a_assumed, Q, signal_power: float) -> float:
    """Output SINR of MVDR built from ``R = Q + p a a^H`` but steered to a slightly wrong ``a_assumed``.

    Cox (1973): ``SINR = SINR0 cos^2 / (1 + (2 SINR0 + SINR0^2) sin^2)``, with
    ``SINR0 = p a^H Q^-1 a`` and ``cos^2`` the squared cosine between ``a`` and
    ``a_assumed`` in the ``Q^-1`` inner product. When the wanted signal is in the
    covariance, MVDR treats it as interference unless the steering is exact: a
    strong signal (large SINR0) is *cancelled* by even a tiny pointing error.
    """
    a = np.asarray(a_true, dtype=complex)
    b = np.asarray(a_assumed, dtype=complex)
    qa, qb = np.linalg.solve(Q, a), np.linalg.solve(Q, b)
    aqa, bqb, bqa = np.real(np.vdot(a, qa)), np.real(np.vdot(b, qb)), np.vdot(b, qa)
    cos2 = float(np.abs(bqa) ** 2 / (aqa * bqb))
    s0 = signal_power * aqa
    return float(s0 * cos2 / (1 + (2 * s0 + s0**2) * (1 - cos2)))


def robust_capon_weights(R, a_assumed, epsilon: float, return_details: bool = False):
    """Robust Capon beamformer (Li, Stoica & Wang 2003): MVDR that tolerates a wrong steering vector.

    Assume the true steering vector lies somewhere in a ball ``||a - a_assumed||^2 <= epsilon``.
    RCB finds the ``a`` in that ball that explains the *most* power (the
    Capon power ``1 / (a^H R^-1 a)`` is largest), then steers MVDR at it. Solving
    with a Lagrange multiplier ``lambda`` gives ``a_hat = a_assumed - (I + lambda R)^-1 a_assumed``,
    with ``lambda`` from the scalar equation ``sum |z_i|^2 / (1 + lambda g_i)^2 = epsilon``
    (``g_i``, ``z`` = eigenvalues of ``R`` and ``a_assumed`` in its eigenbasis). The resulting
    weights are exactly diagonally loaded MVDR, ``(R + I / lambda)^-1 a_assumed``: RCB is a
    rule that *chooses* the loading level from how uncertain the steering is.
    (The worst-case beamformer of Vorobyov, Gershman & Luo 2003 gives the same weights
    up to scale.) Weights are scaled for unit gain toward ``a_hat`` rescaled to norm sqrt(N).

    Returns ``w``, or ``(w, a_hat, lambda)`` with ``return_details``.
    """
    r = np.asarray(R, dtype=complex)
    a = np.asarray(a_assumed, dtype=complex)
    n = len(a)
    if not 0 < epsilon < np.real(np.vdot(a, a)):
        raise ValueError("need 0 < epsilon < ||a_assumed||^2")
    g, u = np.linalg.eigh(r)
    g = np.maximum(g, 0.0)
    z2 = np.abs(u.conj().T @ a) ** 2

    def h(lam):
        return float(np.sum(z2 / (1 + lam * g) ** 2) - epsilon)

    lo, hi = 0.0, 1.0 / max(g.max(), 1e-300)
    while h(hi) > 0:
        hi *= 4.0
    for _ in range(200):
        mid = math.sqrt(lo * hi) if lo > 0 else 0.5 * hi
        lo, hi = (mid, hi) if h(mid) > 0 else (lo, mid)
        if hi - lo <= 1e-14 * hi:
            break
    lam = 0.5 * (lo + hi)
    a_hat = a - u @ ((u.conj().T @ a) / (1 + lam * g))
    w = np.linalg.solve(r + np.eye(n) / lam, a)  # = lambda R^-1 a_hat
    a_n = a_hat * math.sqrt(n) / np.linalg.norm(a_hat)
    w = w / np.conj(np.vdot(w, a_n))  # w^H a_n = 1
    return (w, a_hat, lam) if return_details else w


def eigenspace_weights(R, a, n_sources: int, loading=0.0) -> np.ndarray:
    """Eigenspace-based beamformer (Feldman & Griffiths 1994).

    The true steering vector of the wanted signal lies in the *signal-plus-
    interference subspace*: the span of the ``n_sources`` largest eigenvectors
    ``E_s`` of ``R``. Projecting the MVDR weights onto it, ``w = E_s E_s^H w_mvdr``,
    removes the part of ``w`` that a steering error leaves in the noise subspace,
    which is what makes plain MVDR cancel a slightly mis-pointed signal. Needs the
    number of sources (e.g. from :func:`radarbench.angle.estimate_n_sources`).
    Scaled for unit gain toward ``a``.
    """
    r = _loaded(R, loading)
    _, vecs = np.linalg.eigh(r)
    es = vecs[:, -int(n_sources) :]
    w = es @ (es.conj().T @ mvdr_weights(r, a))
    return w / np.conj(np.vdot(w, a))


# ---- sidelobe canceller ----------------------------------------------------


def slc_weights(main, aux, loading=0.0) -> np.ndarray:
    """Sidelobe canceller (Howells-Applebaum) auxiliary weights from training data.

    ``main`` (K,) is the main (high-gain) channel, ``aux`` (K, M) a few low-gain
    auxiliary channels. An interferer entering the main beam through a sidelobe
    also reaches the auxiliaries, which see almost none of the wanted signal (it
    sits in the main beam). The weights that best *predict* the main channel from
    the auxiliaries (least squares, ``w = R_aa^-1 r_am``) predict exactly the
    interference, and subtracting that prediction cancels it.
    """
    aux = np.atleast_2d(np.asarray(aux))
    m = np.asarray(main).ravel()
    raa = aux.T @ aux.conj() / len(m)
    r_am = aux.T @ m.conj() / len(m)
    return np.linalg.solve(_loaded(raa, loading), r_am)


def slc_output(main, aux, w) -> np.ndarray:
    """Canceller output ``e = main - w^H aux`` (per snapshot)."""
    return np.asarray(main).ravel() - np.atleast_2d(np.asarray(aux)) @ np.conj(w)


def slc_residual_power(R_full) -> float:
    """Optimum (infinite-data) residual power of a sidelobe canceller from the joint covariance.

    ``R_full`` is the covariance of ``[main, aux_1..aux_M]`` (main first). The
    Wiener residual is ``P_main - r^H R_aa^-1 r``: what of the main channel the
    auxiliaries cannot predict.
    """
    r = np.asarray(R_full, dtype=complex)
    pm, rr, raa = np.real(r[0, 0]), r[1:, 0], r[1:, 1:]
    return float(pm - np.real(np.vdot(rr, np.linalg.solve(raa, rr))))


def slc_cancellation_ratio(
    main_interference: float, main_noise: float, aux_interference: float, aux_noise: float, n_aux: int
) -> float:
    """Cancellation ratio (input / output power of the main channel) for ONE interferer, in closed form.

    Main channel: interference power ``G J`` (sidelobe gain times interferer power) plus
    noise ``sigma_m^2``. Each of ``M`` auxiliaries: interference ``J`` plus noise ``sigma^2``.
    The matrix inversion lemma gives the optimum residual
    ``sigma_m^2 + G J sigma^2 / (sigma^2 + M J)``: the interference left over shrinks
    as the auxiliaries' combined INR ``M J / sigma^2`` grows.
    """
    gj, sm2, j, s2, m = main_interference, main_noise, aux_interference, aux_noise, n_aux
    return float((gj + sm2) / (sm2 + gj * s2 / (s2 + m * j)))


def slc_mean_residual_factor(n_snapshots: int, n_aux: int) -> float:
    """Mean residual of an SLC trained on ``K`` snapshots, relative to the optimum: ``K / (K - M)``.

    The weights estimated from ``K`` samples fit ``M`` complex numbers; on new data
    the residual is larger than the Wiener optimum by this factor (complex Gaussian
    data; the same law as RMB). ``K = 2M`` costs 3 dB of cancellation.
    """
    k, m = int(n_snapshots), int(n_aux)
    if k <= m:
        raise ValueError("need more snapshots than auxiliaries")
    return k / (k - m)


# ==========================================================================
# 4. array geometry: layouts, coarrays, MIMO virtual arrays, grating lobes
# ==========================================================================


def ula_positions(n: int, spacing: float) -> np.ndarray:
    """``(n, 2)`` positions of a horizontal uniform linear array."""
    return np.column_stack([np.arange(n) * float(spacing), np.zeros(n)])


def ura_positions(n_h: int, n_v: int, spacing_h: float, spacing_v: float | None = None) -> np.ndarray:
    """``(n_h n_v, 2)`` positions of a uniform rectangular array (horizontal index fastest)."""
    from .waveforms import ura

    return np.asarray(ura(n_h, n_v, spacing_h, spacing_v), dtype=float)


def uca_positions(n: int, radius: float) -> np.ndarray:
    """``(n, 2)`` positions of a uniform circular array in the aperture plane (h, v), centred on 0."""
    phi = 2 * np.pi * np.arange(n) / n
    return np.column_stack([radius * np.cos(phi), radius * np.sin(phi)])


def nested_array(n1: int, n2: int, spacing: float = 1.0) -> np.ndarray:
    """Two-level nested array (Pal & Vaidyanathan 2010): integer slots times ``spacing``, 1-D.

    A dense inner ULA ``{0, 1, ..., N1 - 1}`` plus a sparse outer one
    ``{N1, 2 N1 + 1, ..., N2 (N1 + 1) - 1}`` (step ``N1 + 1``). Its *difference
    coarray* (every pairwise separation) is gap-free from ``-(N2 (N1 + 1) - 1)`` to
    ``+(N2 (N1 + 1) - 1)``: ``N1 + N2`` real elements behave like a
    ``N2 (N1 + 1)``-element filled array for covariance-based methods.
    """
    inner = np.arange(n1)
    outer = (n1 + 1) * np.arange(1, n2 + 1) - 1
    return np.r_[inner, outer].astype(float) * spacing


def coprime_array(m: int, n: int, spacing: float = 1.0) -> np.ndarray:
    """Extended coprime array (Pal & Vaidyanathan 2011), 1-D positions.

    Sub-array 1: ``N`` elements at multiples of ``M``; sub-array 2: ``2M`` elements
    at multiples of ``N`` (``M < N`` coprime), sharing the element at 0: ``2M + N - 1``
    elements. Because ``M`` and ``N`` share no factor, the cross differences
    ``M a - N b`` hit every integer from ``-(MN + M - 1)`` to ``MN + M - 1``.
    """
    if math.gcd(m, n) != 1 or not m < n:
        raise ValueError("need M < N and gcd(M, N) = 1")
    s = np.union1d(m * np.arange(n), n * np.arange(2 * m))
    return s.astype(float) * spacing


MRA_TABLE: dict[int, tuple[int, ...]] = {
    2: (0, 1),
    3: (0, 1, 3),
    4: (0, 1, 4, 6),
    5: (0, 1, 4, 7, 9),
    6: (0, 1, 6, 9, 11, 13),
    7: (0, 1, 4, 10, 12, 15, 17),
    8: (0, 1, 4, 10, 16, 18, 21, 23),
    9: (0, 1, 4, 10, 16, 22, 24, 27, 29),
    10: (0, 1, 3, 6, 13, 20, 27, 31, 35, 36),
}
"""Minimum-redundancy linear arrays (Moffet 1968): element slots whose differences cover
every lag 0..aperture with the longest possible aperture for that many elements."""


def minimum_redundancy_array(n: int, spacing: float = 1.0) -> np.ndarray:
    """Minimum-redundancy linear array of ``n`` elements (2..10) from :data:`MRA_TABLE`, 1-D positions."""
    if n not in MRA_TABLE:
        raise ValueError(f"minimum-redundancy layouts tabulated for n in {sorted(MRA_TABLE)}")
    return np.asarray(MRA_TABLE[n], dtype=float) * spacing


def difference_coarray(positions, spacing: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Lags (in units of ``spacing``) and how many element pairs give each: ``(lags, weights)``.

    The covariance entry ``R_mn`` only depends on ``x_m - x_n``, so a covariance-
    based method effectively "sees" one virtual element per distinct difference.
    """
    p = np.asarray(positions, dtype=float)
    x = p[:, 0] if p.ndim == 2 else p
    d = np.rint((x[:, None] - x[None, :]) / spacing).astype(int).ravel()
    lags, counts = np.unique(d, return_counts=True)
    return lags, counts


def contiguous_lag_extent(lags) -> int:
    """Largest ``L`` such that every integer lag from ``-L`` to ``L`` is present."""
    s = set(int(v) for v in np.asarray(lags).ravel())
    k = 0
    while (k + 1) in s and -(k + 1) in s:
        k += 1
    return k


def mimo_virtual_positions(tx_positions, rx_positions) -> np.ndarray:
    """Virtual array of a MIMO radar: every ``tx + rx`` position sum, index = ``tx * n_rx + rx``.

    First principles: the echo's phase depends on the path out (transmitter to
    target) plus the path back (target to receiver), so the pair (t, r) acts like
    one receive element at ``x_t + x_r`` (the *sum coarray*). With receivers spaced
    ``d`` and transmitters spaced ``N_rx d`` the sums fill a gap-free ULA of
    ``N_tx N_rx`` elements.
    """
    t, r = _pos(tx_positions), _pos(rx_positions)
    return (t[:, None, :] + r[None, :, :]).reshape(-1, 2)


def grating_lobe_angles(spacing: float, wavelength: float, steer_deg: float = 0.0) -> np.ndarray:
    """Directions (deg) of grating lobes of a uniform linear array steered to ``steer_deg``.

    The array's phase pattern repeats every time ``sin(theta)`` moves by
    ``lambda / d``, so full-strength copies of the main beam appear at
    ``sin(theta_k) = sin(theta0) + k lambda / d`` for every nonzero integer ``k``
    that lands in the visible region ``|sin| <= 1``.
    """
    u0 = math.sin(math.radians(steer_deg))
    step = wavelength / spacing
    ks = np.arange(-int(np.ceil(2 / step)) - 1, int(np.ceil(2 / step)) + 2)
    u = u0 + ks * step
    keep = (ks != 0) & (np.abs(u) <= 1 + 1e-12)
    return np.sort(np.degrees(np.arcsin(np.clip(u[keep], -1, 1))))


def max_spacing_no_grating(wavelength: float, max_scan_deg: float) -> float:
    """Widest element spacing with no grating lobe while scanning to ``+-max_scan_deg``: ``lambda / (1 + sin)``."""
    return wavelength / (1 + abs(math.sin(math.radians(max_scan_deg))))


# ==========================================================================
# 5. wideband effects: beam squint
# ==========================================================================


def squint_angle_deg(steer_deg: float, f0: float, f) -> np.ndarray:
    """Where a phase-shifter beam set for ``steer_deg`` at ``f0`` really points at frequency ``f``.

    Phase shifters apply the phase gradient ``k0 d sin(theta0)``. A wave at
    frequency ``f`` arriving from ``theta`` has gradient ``k d sin(theta)``; the beam
    peaks where they match: ``sin(theta) = (f0 / f) sin(theta0)``. Higher
    frequencies swing toward boresight, lower ones away from it. True time delay
    has no squint.
    """
    s = (f0 / np.asarray(f, dtype=float)) * math.sin(math.radians(steer_deg))
    return np.degrees(np.arcsin(np.clip(s, -1, 1)))


def max_squint_deg(steer_deg: float, fc: float, bandwidth: float) -> float:
    """Total beam swing (deg) across a band ``fc +- bandwidth/2`` for phase-shift steering (~ B/fc tan(theta0) rad)."""
    lo = squint_angle_deg(steer_deg, fc, fc - bandwidth / 2)
    hi = squint_angle_deg(steer_deg, fc, fc + bandwidth / 2)
    return float(abs(lo - hi))


# ==========================================================================
# 6. calibration errors and mutual coupling
# ==========================================================================


def channel_errors(n: int, gain_std: float = 0.0, phase_std_deg: float = 0.0, rng=None) -> np.ndarray:
    """Random per-channel complex errors ``(1 + da) exp(j dphi)``, ``da ~ N(0, gain_std^2)``, ``dphi ~ N(0, phase_std^2)``."""
    rng = np.random.default_rng(rng)
    return (1 + gain_std * rng.standard_normal(n)) * np.exp(1j * np.radians(phase_std_deg) * rng.standard_normal(n))


def expected_sidelobe_floor_db(w, gain_std: float, phase_std_deg: float) -> float:
    """Average sidelobe level (dB re. the peak) that random channel errors add to a pattern.

    With errors ``g_n = (1 + da) exp(j dphi)``, the *mean* pattern is
    ``|E g|^2 |AF(theta)|^2 + (E|g|^2 - |E g|^2) sum |w_n|^2``: the designed pattern
    (slightly lower) plus a flat floor. ``E g = exp(-s_phi^2 / 2)`` and
    ``E|g|^2 = 1 + s_a^2``. Relative to the peak ``|E g|^2 |sum w|^2`` the floor is

        ((1 + s_a^2) e^{s_phi^2} - 1) * sum |w|^2 / |sum w|^2 .

    A low-sidelobe taper is only as good as the channels are matched: for a -50 dB
    design on 64 elements, 5 % / 3 deg errors fill the sidelobes up to about -40 dB.
    """
    w = np.asarray(w)
    sp = math.radians(phase_std_deg)
    var_ratio = (1 + gain_std**2) * math.exp(sp**2) - 1
    return float(10 * np.log10(var_ratio * np.sum(np.abs(w) ** 2) / np.abs(np.sum(w)) ** 2))


def mutual_coupling_matrix(n: int, coefficients) -> np.ndarray:
    """Banded symmetric Toeplitz coupling matrix: ``M_mn = c_|m-n|`` (``c_0 = 1``) for a uniform linear array.

    Neighbouring elements leak a little of what they receive into each other, so
    the array really measures ``M a(theta)`` instead of ``a(theta)``. Pass
    ``coefficients = [c_1, c_2, ...]`` (complex), e.g. ``[0.1 * exp(j 1.0)]``.
    Knowing ``M``, weights ``M^-H w`` undo it exactly (``(M^-H w)^H M a = w^H a``).
    """
    c = np.r_[1.0, np.asarray(coefficients, dtype=complex).ravel()]
    m = np.zeros((n, n), dtype=complex)
    for k, ck in enumerate(c[:n]):
        idx = np.arange(n - k)
        m[idx, idx + k] = ck
        m[idx + k, idx] = ck
    return m


# ==========================================================================
# 7. applying beamformers to radar data, and the pipeline stage
# ==========================================================================


def apply_beamformer(cube, w) -> np.ndarray:
    """Beam output ``y = w^H x`` along the channel axis (axis 0) of any cube.

    ``cube`` is ``(N, ...)`` (raw or range-Doppler data); ``w`` ``(N,)`` gives one
    beam shaped ``(...)``, ``w`` ``(B, N)`` gives ``B`` beams shaped ``(B, ...)``.
    """
    return np.tensordot(np.conj(np.asarray(w)), np.asarray(cube), axes=([-1], [0]))


def estimate_interference_covariance(rd_cube, exclude_quantile: float = 0.98, exclude=None) -> np.ndarray:
    """Interference-plus-noise covariance across channels from range-Doppler cells.

    Every range-Doppler cell is one snapshot (``N`` channel values). Interference
    from a noise-like or sweeping source lands in nearly every cell, while targets
    occupy a handful. Before averaging ``x x^H``, the strongest cells (above the
    ``exclude_quantile`` of total power) and any cells flagged in ``exclude``
    (bool ``(n_doppler, n_range)``, e.g. the notched zero-velocity rows) are left
    out, so targets do not train the beamformer to null themselves ("censored"
    or "target-free" training).
    """
    x = np.asarray(rd_cube)
    n = x.shape[0]
    snaps = x.reshape(n, -1)
    pw = np.sum(np.abs(snaps) ** 2, axis=0)
    keep = np.ones(pw.shape, bool)
    if exclude is not None:
        keep &= ~np.broadcast_to(np.asarray(exclude, bool), x.shape[1:]).ravel()
    if exclude_quantile is not None and exclude_quantile < 1:
        keep &= pw <= np.quantile(pw[keep], exclude_quantile)
    s = snaps[:, keep]
    return s @ s.conj().T / s.shape[1]


def whiten(cube, R, loading: float = 1e-9) -> np.ndarray:
    """Spatial whitening ``R^-1/2 x`` along the channel axis.

    After it, the interference plus noise is white again: equal power on every
    output channel and no correlation between them, so an interferer that was 40 dB
    above noise no longer stands out. A target ``s a`` becomes ``s R^-1/2 a``; the
    energy summed over channels is ``|s|^2 a^H R^-1 a``, the optimum (MVDR) SINR
    for *its* direction, for every direction at once.
    """
    r = _loaded(R, loading)
    g, u = np.linalg.eigh(r)
    t = (u / np.sqrt(np.maximum(g, 1e-300))) @ u.conj().T
    return np.tensordot(t, np.asarray(cube), axes=([1], [0]))


def interference_projector(R, n_interferers: int | None = None, threshold_db: float = 6.0) -> np.ndarray:
    """``T`` (N - L, N): orthonormal rows spanning the space *orthogonal* to the ``L`` strongest eigenvectors of ``R``.

    Applying ``T`` removes the interference subspace completely while leaving white
    noise white (unit-norm orthogonal rows). ``n_interferers`` defaults to the number
    of eigenvalues more than ``threshold_db`` above the median eigenvalue (the noise
    level when fewer than half the dimensions hold interference).
    """
    g, u = np.linalg.eigh(np.asarray(R, dtype=complex))
    if n_interferers is None:
        noise = float(np.median(g))
        n_interferers = int(np.sum(g > noise * 10 ** (threshold_db / 10)))
    n_interferers = int(min(max(n_interferers, 0), len(g) - 1))
    return u[:, : len(g) - n_interferers].conj().T


def adaptive_angle(x, positions, wavelength: float, R, grid_deg=None, el_deg: float = 0.0) -> float:
    """Azimuth from one channel vector in interference: maximise ``|a^H R^-1 x|^2 / (a^H R^-1 a)``.

    This is the adaptive matched filter scan: for each direction, form the MVDR
    beam (interference nulled, gain 1 toward that direction) and measure its
    output. Plain Bartlett would point at the strong interferer instead.
    """
    p = _pos(positions)
    grid = np.arange(-89.5, 89.6, 0.5) if grid_deg is None else np.asarray(grid_deg, dtype=float)
    ri = np.linalg.inv(_loaded(R, 1e-9))
    rix = ri @ np.asarray(x)

    def score(az):
        a = array_steering(p, wavelength, az, el_deg)
        num = np.abs(a.conj() @ rix) ** 2
        den = np.real(np.einsum("an,nm,am->a", a.conj(), ri, a))
        return num / den

    s = score(grid)
    i = int(np.argmax(s))
    step = float(grid[1] - grid[0]) if len(grid) > 1 else 0.0
    if step == 0.0:
        return float(grid[i])
    lo, hi = max(grid[i] - step, grid[0]), min(grid[i] + step, grid[-1])
    return golden_max(lambda t: float(score(t)[0]), lo, hi, tol=1e-4 * step)


@dataclass
class BeamformResult:
    """What a ``beamform`` stage hands back to the pipeline.

    ``cube``: ``(n_out, n_doppler, n_range)``, the data the power map and CFAR use;
    ``covariance``: the interference-plus-noise covariance it was built from (the
    ``adaptive`` angle stage uses it); ``transform``: ``(n_out, N)`` matrix applied
    to the channels (None when not linear); ``info``: anything else worth showing.
    """

    cube: np.ndarray
    covariance: np.ndarray | None = None
    transform: np.ndarray | None = None
    info: dict = field(default_factory=dict)


BEAMFORM_METHODS = ("none", "whiten", "project")
"""Names accepted by :func:`beamform_stage`."""


def _stage_exclude(ctx):
    ex = getattr(ctx, "exclude", None)
    if ex is not None:
        return ex
    rows = None
    for nb in (getattr(ctx, "notch_bins", None), getattr(ctx, "invalid_bins", None)):
        if nb is not None:
            rows = np.asarray(nb, bool) if rows is None else rows | np.asarray(nb, bool)
    return rows[:, None] if rows is not None else None


def beamform_stage(
    method: str = "whiten",
    *,
    exclude_quantile: float = 0.98,
    n_interferers: int | None = None,
    threshold_db: float = 6.0,
):
    """Make a ``beamform`` pipeline stage: ``f(rd_cube, ctx) -> BeamformResult``.

    It runs after range and Doppler processing and before the power map, so CFAR
    detects on interference-free data:

    * ``"whiten"``: estimate the interference covariance from the range-Doppler
      cells (:func:`estimate_interference_covariance`) and multiply every cell by
      ``R^-1/2`` (:func:`whiten`). Summing power over the whitened channels is the
      MVDR output power maximised over direction: every direction gets its
      optimum adaptive beam. Noise stays white with ``N`` channels, so the CFAR's
      Gamma(N) threshold still holds.
    * ``"project"``: remove the ``L`` interference eigen-directions
      (:func:`interference_projector`), keeping ``N - L`` channels of white noise.
      A target near an interferer loses the part of its steering vector that lies
      in that subspace.
    * ``"none"``: pass the data through (for A/B comparisons).

    The ``adaptive`` angle stage reads the covariance this stage stores.
    """
    if method not in BEAMFORM_METHODS:
        raise ValueError(f"method must be one of {BEAMFORM_METHODS}")

    def stage(rd_cube, ctx):
        x = np.asarray(rd_cube)
        if method == "none":
            return BeamformResult(x, None, None, {"method": "none"})
        r = estimate_interference_covariance(x, exclude_quantile, _stage_exclude(ctx))
        if method == "whiten":
            out = whiten(x, r)
            g, u = np.linalg.eigh(_loaded(r, 1e-9))
            t = (u / np.sqrt(np.maximum(g, 1e-300))) @ u.conj().T
            return BeamformResult(out, r, t, {"method": "whiten"})
        t = interference_projector(r, n_interferers, threshold_db)
        return BeamformResult(
            np.tensordot(t, x, axes=([1], [0])), r, t, {"method": "project", "n_interferers": x.shape[0] - t.shape[0]}
        )

    stage.__name__ = f"beamform_{method}"
    stage.__doc__ = f"Beamform stage {method!r} (built by radarbench.beamforming.beamform_stage)."
    return stage


def _angle_adaptive(x, ctx):
    """Angle stage: adaptive matched-filter scan using the beamform stage's covariance."""
    wf = ctx.wf
    bf = getattr(ctx, "beamform", None)
    r = getattr(bf, "covariance", None)
    if r is None:
        cache = getattr(ctx, "_bf_cov", None)
        if cache is None or cache[0] is not id(ctx.rd_cube):
            cache = (id(ctx.rd_cube), estimate_interference_covariance(ctx.rd_cube, 0.98, _stage_exclude(ctx)))
            try:
                ctx._bf_cov = cache
            except AttributeError:  # pragma: no cover - slotted context
                pass
        r = cache[1]
    lim = wf.unambiguous_angle_deg
    grid = ctx.settings.angle_grid_deg
    grid = np.arange(-lim, lim + 1e-9, 0.5) if grid is None else grid
    return adaptive_angle(x, wf.positions, wf.wavelength, r, grid), 0.0


def _register_builtin_stages():
    from . import registry

    if "beamform" in registry.KINDS:
        descr = {
            "none": "No spatial processing: CFAR on the plain sum of channel powers",
            "whiten": "Adaptive (MVDR) whitening: interference covariance from censored range-Doppler cells",
            "project": "Remove the interference eigen-directions; keeps N - L channels of white noise",
        }
        for name, d in descr.items():
            if name not in dict(registry.available("beamform")):
                registry._builtin("beamform", name, d)(beamform_stage(name))
    if "adaptive" not in dict(registry.available("angle")):
        registry._builtin(
            "angle", "adaptive", "Adaptive matched-filter scan (MVDR beam per direction): angles in interference"
        )(_angle_adaptive)


_register_builtin_stages()


# ==========================================================================
# 8. a generic interfering source for the simulator (effect hook)
# ==========================================================================


@dataclass
class DirectionalNoise:
    """Simulator effect: a noise-like source arriving as a plane wave from one direction.

    A textbook "barrage" interferer: complex Gaussian noise of power ``inr_db``
    (per element and per sample, relative to the receiver noise) that reaches
    every receive element with the plane-wave phase of ``azimuth_deg`` /
    ``elevation_deg``. It fills every range and Doppler cell, raising the noise
    floor, but it is perfectly correlated across the array: rank one in the
    channel covariance, which is exactly what an adaptive beamformer can null.
    It is one-way (it is not an echo), so on a TDM-MIMO radar it is seen by the
    *physical* receivers only, not by the virtual array.

    Use with ``simulate_frame(..., effects=[DirectionalNoise(40, -30)])``. Complex
    (I/Q) receivers only.
    """

    inr_db: float
    azimuth_deg: float
    elevation_deg: float = 0.0

    def echo(self, wf, t0, targets, hardware, rng):
        from .simulate import _native_sign

        if not wf.complex_adc:
            raise ValueError("DirectionalNoise needs a complex (I/Q) receiver")
        mimo = hasattr(wf, "tx_pos") and hasattr(wf, "base")
        pos = wf.base.positions if mimo else wf.positions
        lam = wf.base.wavelength if mimo else wf.wavelength
        a = array_steering(pos, lam, self.azimuth_deg, self.elevation_deg)[0]
        # raw-domain phase: FMCW dechirped data records exp(+j 2 pi f tau) (conjugate of the
        # canonical steering vector); directly sampled carriers record the canonical phase.
        ph = np.conj(a) if _native_sign(wf) > 0 else a
        shape = tuple(wf.raw_shape)
        s = (rng.standard_normal(shape[1:]) + 1j * rng.standard_normal(shape[1:])) / math.sqrt(2)
        return math.sqrt(10 ** (self.inr_db / 10)) * ph[:, None, None] * s[None]
