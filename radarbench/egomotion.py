"""Ego-motion from Doppler: how fast is the radar itself moving, and which
detections are really moving?

First principles
----------------
A Doppler radar measures *radial velocity*: how fast the distance between the
radar and an object is changing (positive = the distance grows). The radar
cannot tell who is moving. If the radar drives forward at ``v_ego`` past a
parked car, the distance to the car shrinks exactly as if the radar were parked
and the car drove backwards at ``-v_ego``. Projected on the line of sight (the
unit vector ``u`` from the radar towards the object) that gives the single most
useful equation of a moving radar::

    stationary object:   v_r = -v_ego . u

In the plane, with azimuth ``theta`` measured from boresight (positive to the
right) and the radar moving at ``(vx, vy)`` in its own frame (``x`` right, ``y``
along boresight), ``u = (sin theta, cos theta)`` and::

    v_r = -(vx sin theta + vy cos theta)

A radar driving straight ahead (``vx = 0``) sees every stationary object on a
cosine curve, ``v_r = -|v| cos theta``: dead ahead they approach at the full
speed, off to the side slower, and straight abeam not at all. Everything that
is *not* on that curve is moving in the world.

Turning it round: one frame with several stationary objects seen at different
angles is a set of linear equations in the unknown ``v_ego``. Two angles are
enough in the plane (three in 3-D); more average out the noise. Least squares
gives the estimate and its covariance (:func:`estimate_ego_velocity`). Moving
objects break the equations, so the fit must ignore them: RANSAC (random sample
consensus) tries many small random subsets, keeps the velocity most detections
agree with, and refits on those "inliers" only.

Once ``v_ego`` is known, adding ``v_ego . u`` back to each Doppler gives the
*ground-relative* (world-frame) radial velocity, ``v_r + v_ego . u``
(:func:`ego_compensated_doppler`): about 0 for a parked car, the object's own
speed along the line of sight for a moving one. :func:`classify_stationary`
tests each detection against that.

Limitations (honest ones)
-------------------------
* Doppler sees only the component along the line of sight. An object moving at
  right angles to it (e.g. a pedestrian crossing straight across at the same
  angle the radar looks) has the Doppler of a stationary object and is labelled
  stationary in that frame; a tracker resolves it over time.
* One radar at one point measures *translation*. A yaw rate (turning) is not
  observable from one frame of one radar at the rotation centre; with a lever
  arm it shows up as an extra velocity at the mounting point (which is what
  :func:`estimate_ego_velocity` estimates). Several radars on one vehicle give
  it: :func:`estimate_ego_motion`.
* Velocities beyond the radar's unambiguous Doppler fold over (alias); they
  are not unwrapped here.
* The ego-velocity error is common to every detection of a frame; trackers
  that add it to each measurement independently (as :class:`~radarbench.tracking.Tracker`
  does) ignore that correlation.

Methods and references (see docs/egomotion.md and docs/references.md)
---------------------------------------------------------------------
* Doppler ego-motion from stationary targets, RANSAC + least squares:
  Kellner, Barjenbruch, Klappstein, Dickmann & Dietmayer, "Instantaneous
  ego-motion estimation using Doppler radar", IEEE ITSC 2013.
* RANSAC: Fischler & Bolles, Comm. ACM 24(6), 1981; MSAC (truncated-quadratic
  scoring) and the number-of-samples formula: Torr & Zisserman, CVIU 78, 2000;
  Hartley & Zisserman, *Multiple View Geometry*, 2nd ed. 2004, sec. 4.7.
* Weighted least squares, its covariance (the Cramer-Rao bound of the linear
  Gaussian model) and chi-square tests: Kay, *Fundamentals of Statistical Signal
  Processing: Estimation Theory* (1993), ch. 3-4 and 8; Bar-Shalom, Li &
  Kirubarajan (2001), ch. 3.
* Angle noise in the regressors, "effective variance": Orear, "Least squares
  when both variables have uncertainties", Am. J. Phys. 50, 1982.
* Several radars, velocity and yaw rate: Kellner et al., "Instantaneous
  ego-motion estimation using multiple Doppler radars", IEEE ICRA 2014.
* Honest covariance on real data: unit-weight variance (Kay 1993, ch. 8), LMedS
  scale (Rousseeuw & Leroy, *Robust Regression and Outlier Detection*,
  1987), sandwich / HC3 covariance (White, Econometrica 48, 1980; MacKinnon &
  White, J. Econometrics 29, 1985).
* Scan-to-scan prior: Kalman filter and NIS gate, Bar-Shalom, Li & Kirubarajan
  (2001), ch. 5-6.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "EgoMotionEstimate",
    "EgoTrackerStep",
    "EgoVelocityTracker",
    "SensorMount",
    "estimate_ego_motion",
    "EgoVelocityEstimate",
    "StationaryTest",
    "EgoState",
    "estimate_ego_velocity",
    "classify_stationary",
    "ego_compensated_doppler",
    "line_of_sight",
    "rotation_world_from_body",
    "ego_state_from_platform",
    "as_ego_state",
    "stationary_doppler",
    "WorldTrackScorer",
]


def _chi2_ppf(p: float, dof: int) -> float:
    from .tracking import chi2_ppf

    return chi2_ppf(p, dof)


# ===========================================================================
# reading detections
# ===========================================================================


def _get(obj, name, default=float("nan")):
    v = obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)
    return default if v is None else v


def _arrays(detections, velocity_std: float | None, angle_std_deg: float | None):
    """(azimuth rad, elevation rad, Doppler m/s, Doppler std, azimuth std rad) as arrays.

    ``detections`` is a sequence of :class:`~radarbench.detection.Detection`-like
    objects (``angle_deg``, ``velocity``, optional ``elevation_deg``,
    ``velocity_std``, ``angle_std_deg``) or a dict of equal-length arrays with
    those keys. ``velocity_std`` / ``angle_std_deg`` given here are used where a
    detection carries none (velocity) or always (angle, if given).
    """
    if isinstance(detections, dict):
        n = len(np.atleast_1d(detections["velocity"]))

        def col(k, d):
            v = detections.get(k)
            return np.full(n, d, float) if v is None else np.asarray(v, float).reshape(n)

        az, vr = col("angle_deg", np.nan), col("velocity", np.nan)
        el, sv, sa = col("elevation_deg", 0.0), col("velocity_std", np.nan), col("angle_std_deg", np.nan)
    else:
        dets = list(detections)
        az = np.array([_get(d, "angle_deg") for d in dets], float)
        vr = np.array([_get(d, "velocity") for d in dets], float)
        el = np.array([_get(d, "elevation_deg", 0.0) for d in dets], float)
        sv = np.array([_get(d, "velocity_std") for d in dets], float)
        sa = np.array([_get(d, "angle_std_deg") for d in dets], float)
    el = np.where(np.isfinite(el), el, 0.0)
    fallback_v = 0.1 if velocity_std is None else float(velocity_std)
    sv = np.where(np.isfinite(sv) & (sv > 0), sv, fallback_v)
    if angle_std_deg is not None:
        sa = np.full_like(az, float(angle_std_deg))
    sa = np.where(np.isfinite(sa) & (sa >= 0), sa, 0.0)
    return np.radians(az), np.radians(el), vr, sv, np.radians(sa)


def line_of_sight(azimuth_rad, elevation_rad=0.0, dims: int = 3) -> np.ndarray:
    """Unit vector(s) from the radar towards the object, radar frame (x right,
    y boresight, z up). ``dims = 2`` returns the horizontal part only
    ``(sin az cos el, cos az cos el)``. Shape ``(n, dims)``."""
    az = np.atleast_1d(np.asarray(azimuth_rad, float))
    el = np.broadcast_to(np.asarray(elevation_rad, float), az.shape)
    u = np.stack([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)], axis=-1)
    return u[:, :dims]


def _dlos_daz(az, el, dims):
    """d(line of sight)/d(azimuth)."""
    d = np.stack([np.cos(az) * np.cos(el), -np.sin(az) * np.cos(el), np.zeros_like(az)], axis=-1)
    return d[:, :dims]


def stationary_doppler(v_ego, angle_deg, elevation_deg=0.0) -> np.ndarray:
    """Doppler (m/s) a stationary object at these angles shows to a radar moving
    at ``v_ego`` (its own frame, 2 or 3 components): ``-v_ego . u``."""
    v = np.asarray(v_ego, float)
    u = line_of_sight(np.radians(angle_deg), np.radians(elevation_deg), len(v))
    return -(u @ v)


# ===========================================================================
# ego-velocity estimate
# ===========================================================================


@dataclass
class EgoVelocityEstimate:
    """Result of :func:`estimate_ego_velocity`.

    ``velocity``: the radar's own velocity in the radar frame (x right, y along
    boresight[, z up]), m/s; NaN if it could not be estimated. ``cov``: its
    covariance: the Cramer-Rao bound of the linear model from the inliers'
    Doppler (and angle) standard deviations, multiplied by ``residual_scale^2``
    when the inliers scatter more than those stds claim (real data). ``inliers``:
    boolean mask over the input detections (True = used as a stationary object).
    ``quality``:

    * ``"ok"``;
    * ``"no_data"``: fewer usable detections than unknowns;
    * ``"too_few_points"``: fewer than ``min_inliers`` stationary objects;
    * ``"poor_geometry"``: some velocity component's std exceeds ``max_std``
      m/s (the stationary objects span too small a range of angles, so that
      direction, ``weak_axis``, is barely measured);
    * ``"low_consensus"``: the agreeing set is a small fraction of the
      detections, so it may not be the stationary world (not used when a prior
      picked the consensus).

    The estimate is still returned for every flag except ``"no_data"``; check
    ``ok`` before trusting it. ``prior_conflict``: a prior was given and the
    data on their own preferred a different consensus outside the prior's gate
    (e.g. a large vehicle filling the view); the prior-consistent one was used.
    """

    velocity: np.ndarray
    cov: np.ndarray
    inliers: np.ndarray
    quality: str
    dims: int
    n_detections: int
    n_inliers: int
    residual_rms: float  # m/s, inlier Doppler residuals
    nis: float  # mean normalised residual^2 of inliers (about 1 if the stated stds are honest)
    min_eigenvalue: float  # smallest eigenvalue of (sum u u^T) / n over inliers; 0 = degenerate geometry
    weak_axis: np.ndarray  # direction (radar frame) of that eigenvalue: the worst-measured velocity direction
    azimuth_spread_deg: float  # rms azimuth spread of the inliers
    elevation_spread_deg: float
    hypotheses: int  # RANSAC hypotheses tried
    effective_std: np.ndarray = field(repr=False, default=None)  # per-detection std used (before scaling), m/s
    residual_scale: float = 1.0  # >= 1: robust (MAD) inlier spread / stated spread; cov is scaled by its square
    prior_conflict: bool = False

    @property
    def ok(self) -> bool:
        return self.quality == "ok"

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov), 0, None))

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))

    def stationary_doppler(self, angle_deg, elevation_deg=0.0) -> np.ndarray:
        return stationary_doppler(self.velocity, angle_deg, elevation_deg)


_HUGE_VAR = 1e12  # variance (units^2) given to a direction the data do not measure at all


def _safe_inv(info: np.ndarray) -> np.ndarray:
    """Inverse of a symmetric information matrix that never raises: directions with
    (numerically) no information get variance ``_HUGE_VAR`` instead of a garbage
    tiny or infinite one, so the max-std quality test flags them."""
    info = 0.5 * (info + info.T)
    if not np.all(np.isfinite(info)):
        return np.full(info.shape, np.nan)
    lam, vec = np.linalg.eigh(info)
    floor = max(float(lam.max()), 0.0) * 1e-12
    inv_lam = np.where(lam > floor, 1.0 / np.where(lam > floor, lam, 1.0), _HUGE_VAR)
    return (vec * inv_lam) @ vec.T


def _wls(a, b, w):
    """Weighted least squares b ~ a v with weights w = 1/variance: (v, cov).
    Unmeasured directions get the minimum-norm solution and variance ``_HUGE_VAR``."""
    atw = a.T * w
    info = 0.5 * ((atw @ a) + (atw @ a).T)
    cov = _safe_inv(info)
    lam, vec = np.linalg.eigh(info)
    good = lam > max(float(lam.max()), 0.0) * 1e-12
    pinv = (vec[:, good] / lam[good]) @ vec[:, good].T
    return pinv @ (atw @ b), 0.5 * (cov + cov.T)


def _robust_fit(
    a_all,
    da_all,
    vr,
    base_var,
    sa,
    usable,
    *,
    method,
    inlier_probability,
    refine_iterations,
    prior=None,
    **sampling,
):
    """RANSAC (MSAC scoring, optional Gaussian prior) + iterated weighted least squares
    for ``vr ~ a v`` with stationary rows. Returns a dict (see the callers).

    ``sampling`` goes to :func:`_sample_consensus`."""
    n_all, p = a_all.shape
    thr = _chi2_ppf(inlier_probability, 1)
    out = {
        "v": np.full(p, np.nan),
        "cov": np.full((p, p), np.nan),
        "mask": np.zeros(n_all, bool),
        "hyps": 0,
        "var": base_var,
        "prior_conflict": False,
        "scale": 1.0,
        "status": "no_data",
    }
    if np.count_nonzero(usable) < p:
        return out

    def eff_var(v):  # Doppler variance + the Doppler an angle error causes at this velocity
        return base_var + (da_all @ v) ** 2 * sa**2

    try:
        if method == "lstsq":
            v, mask = None, usable.copy()
        else:
            v, mask, out["hyps"], out["prior_conflict"] = _sample_consensus(
                a_all, vr, eff_var, usable, thr, prior=prior, **sampling
            )
        if (
            v is None
        ):  # asked for, or every sample was degenerate (all objects at nearly one angle; the caller flags it)
            v, _ = _wls(a_all[mask], vr[mask], 1 / base_var[mask])
    except np.linalg.LinAlgError:
        if method == "lstsq":
            raise
        out["status"] = "poor_geometry"
        return out
    v, cov, mask, var, scale = _refine(a_all, vr, eff_var, usable, thr, v, mask, method, refine_iterations)
    cov, scale = _honest_covariance(a_all, vr, v, cov, mask, var, scale)
    ok = mask.sum() >= p and np.all(np.isfinite(cov))
    out.update(
        v=np.asarray(v, float), cov=cov, mask=mask, var=var, scale=scale, status="ok" if ok else "too_few_points"
    )
    return out


def _sample_consensus(
    a_all,
    vr,
    eff_var,
    usable,
    thr,
    *,
    prior,
    success_probability,
    min_iterations,
    max_iterations,
    min_sample_det,
    max_sample_cond,
    rng,
):
    """The velocity that most objects agree on, as if they stood still: solve for a few of them at a time and see how many
    others fit. Returns ``(v or None, inliers, samples drawn, whether the data disagree with the prior)``."""
    p = a_all.shape[1]
    idx_u = np.flatnonzero(usable)
    nan_v, conflict, hyps = np.full(p, np.nan), False, 0
    if prior is not None:
        pv, pp = np.asarray(prior[0], float), np.asarray(prior[1], float)
        pinv = _safe_inv(pp)
        gate = _chi2_ppf(0.9999, p)
    rng = np.random.default_rng(rng)
    best_cost, v, n_needed = np.inf, nan_v, max_iterations
    best_free, v_free = np.inf, nan_v
    m_u = len(idx_u)
    while hyps < min(max(n_needed, min_iterations), max_iterations):
        k = min(64, max_iterations - hyps)
        samp = np.array([rng.choice(idx_u, p, replace=False) for _ in range(k)])
        hyps += k
        a_s = a_all[samp]  # (k, p, p)
        det = np.abs(np.linalg.det(a_s))
        # objects at (nearly) the same angle say nothing new: |det| = |sin(angle between them)| in 2-D
        good = (det > min_sample_det) & (np.linalg.cond(a_s) < max_sample_cond)
        if not good.any():
            continue
        a_s, samp = a_s[good], samp[good]
        vh = np.linalg.solve(a_s, vr[samp][..., None])[..., 0]  # (k, p)
        # Score with each point's own spread only. (Adding the hypothesis' own
        # uncertainty would reward badly conditioned samples: their huge spread
        # makes every point look like an inlier.)
        e = vr[None, idx_u] - vh @ a_all[idx_u].T  # (k, m_u)
        var = np.stack([eff_var(vv)[idx_u] for vv in vh])
        d2 = e**2 / var
        cost = np.minimum(d2, thr).sum(axis=1)
        jf = int(np.argmin(cost))
        if cost[jf] < best_free:
            best_free, v_free = cost[jf], vh[jf]
        if prior is not None:
            # Gate: a candidate further from the prior than the prior's spread plus the
            # candidate's own noise (A^-1 diag(var) A^-T) allow is not considered at all,
            # however many detections agree with it (a vehicle filling the view).
            # Inside the gate, MAP: the prior is one more Gaussian measurement of v.
            dv = vh - pv
            ainv = np.linalg.inv(a_s)
            vs = np.array([eff_var(vv)[sm] for vv, sm in zip(vh, samp)])
            ph = np.einsum("kij,kj,klj->kil", ainv, vs, ainv)
            d2p = np.einsum("ki,ki->k", dv, np.linalg.solve(pp[None] + ph, dv[..., None])[..., 0])
            cost = np.where(d2p < gate, cost + np.einsum("ki,ij,kj->k", dv, pinv, dv), np.inf)
        j = int(np.argmin(cost))
        if cost[j] < best_cost:
            best_cost, v = cost[j], vh[j]
            w = max(int((d2[j] < thr).sum()), p) / m_u
            n_needed = 0 if w >= 1 else math.ceil(math.log(1 - success_probability) / math.log(max(1 - w**p, 1e-12)))
            if prior is not None and (v - pv) @ pinv @ (v - pv) > gate:
                # the best so far disagrees with the prior: its (large) consensus says
                # nothing about how rare the prior-consistent one is, so keep sampling
                n_needed = max_iterations
    if prior is not None and np.all(np.isfinite(v_free)):
        dv = v_free - pv
        conflict = bool(dv @ pinv @ dv > gate and np.linalg.norm(v_free - v) > 1e-9)
    if prior is not None and not np.all(np.isfinite(v)) and np.all(np.isfinite(v_free)):
        v = v_free  # nothing near the prior: report what the data say (flagged as a conflict)
        conflict = True
    if not np.all(np.isfinite(v)):
        return None, usable.copy(), hyps, conflict
    return v, usable & ((vr - a_all @ v) ** 2 / eff_var(v) < thr), hyps, conflict


def _refine(a_all, vr, eff_var, usable, thr, v, mask, method: str, iterations: int):
    """Fit all inliers, test every object against the fit, and repeat until the inliers stay the same.
    Returns ``(v, covariance, inliers, variance per object, scale)``."""
    p = a_all.shape[1]
    idx_u = np.flatnonzero(usable)
    # Refine: weighted least squares on the inliers, re-test, repeat. Robust residual
    # scale: if the inliers scatter more than their stated stds (real data: unmodelled
    # micro-motion, multipath, angle bias), every variance is multiplied by scale^2
    # (never shrunk) - in the inlier test too, so a too-small stated std does not
    # throw away half the stationary world. It starts from a robust (LMedS) value and is
    # re-estimated each pass from the inliers (see below).
    cov = np.full((p, p), np.nan)
    var = eff_var(v)
    scale = 1.0
    if method == "ransac" and len(idx_u) > p:
        # Starting scale, LMedS style (Rousseeuw & Leroy 1987), from the detections
        # within a wide gate (10 stated sigma) of the RANSAC solution: unlike the
        # inlier set it cannot be fooled by a chance subset that agrees too well, and
        # the gate keeps a mover that supplies most of the detections (residuals of
        # metres per second) out of the median.
        z_all = np.abs(vr[idx_u] - a_all[idx_u] @ v) / np.sqrt(var[idx_u])
        z_all = z_all[z_all < 10.0]
        if len(z_all) > p:
            scale = max(1.0, 1.4826 * (1 + 5 / (len(z_all) - p)) * float(np.median(z_all)))
        mask = usable & ((vr - a_all @ v) ** 2 / (var * scale**2) < thr)
    for _ in range(max(1, iterations)):
        if mask.sum() < p:
            break
        a_m = a_all[mask]
        try:
            v_new, cov = _wls(a_m, vr[mask], 1 / var[mask])
            var = eff_var(v_new)
            _, cov = _wls(a_m, vr[mask], 1 / var[mask])  # covariance at the refined velocity
        except np.linalg.LinAlgError:
            break
        v = v_new
        n_in = int(mask.sum())
        if n_in > p:
            z = (vr[mask] - a_all[mask] @ v) / np.sqrt(var[mask])
            # Only inflate when the residuals really are over-dispersed: a chi-square
            # goodness-of-fit test at 99 % (n - p degrees of freedom). Honest stds then
            # keep the exact Cramer-Rao covariance instead of a max(1, noisy) bias.
            # The size of the inflation: the unit-weight variance sum(z^2) / (n - p) (Kay
            # 1993, ch. 8; far less noisy than the MAD once outliers are gone), divided by
            # the variance a Gaussian keeps when the inlier test cuts it at +-2.576 sigma
            # (kappa = 1 - 2 c phi(c) / (2 Phi(c) - 1) = 0.9247).
            chi2 = float(z @ z)
            if chi2 > _chi2_ppf(0.99, n_in - p):
                kappa = 0.9247 if method == "ransac" else 1.0
                scale = max(1.0, math.sqrt(chi2 / ((n_in - p) * kappa)))
            else:
                scale = 1.0
        if method == "lstsq":
            break
        pred_var = var * scale**2 + np.einsum("ni,ij,nj->n", a_all, cov * scale**2, a_all)
        new = usable & ((vr - a_all @ v) ** 2 / pred_var < thr)
        if np.array_equal(new, mask):
            break
        mask = new
    return v, cov, mask, var, scale


def _honest_covariance(a_all, vr, v, cov, mask, var, scale: float):
    """Widen the covariance for what the fit itself reveals: noise estimated from few points, and points that disagree
    more than their stated noise allows. Returns ``(covariance, scale)``."""
    p = a_all.shape[1]
    n_in = int(mask.sum())
    if scale > 1 and n_in > p + 2:
        # sigma itself was estimated from n - p residuals: error / std then follows a
        # Student t law with variance dof / (dof - 2), so widen by that much.
        scale *= math.sqrt((n_in - p) / (n_in - p - 2))
    cov = cov * scale**2
    if n_in > p + 1 and np.all(np.isfinite(cov)):
        # Sandwich (heteroscedasticity-consistent, HC3) covariance: built from the actual
        # residuals rather than the stated noise, so it notices when a few points at
        # extreme angles (high leverage) disagree, e.g. slow movers accepted as
        # stationary (White 1980; MacKinnon & White 1985). The model covariance is
        # inflated (never shrunk) until each diagonal entry covers it, when that is significant.
        a_m, w_m = a_all[mask], 1 / var[mask]
        bread = _safe_inv((a_m.T * w_m) @ a_m)
        e = vr[mask] - a_m @ v
        h = np.einsum("ni,ij,nj->n", a_m, bread, a_m) * w_m  # leverage
        meat = (a_m.T * (w_m * e / np.maximum(1 - h, 0.05)) ** 2) @ a_m
        sand = bread @ meat @ bread
        f = float(np.max(np.diag(sand) / np.maximum(np.diag(cov), 1e-300)))
        # The sandwich is itself noisy (it is a weighted sum of n - p squared residuals):
        # inflate only beyond the 99 % point of its spread under honest noise.
        # Once over-dispersion has been shown (scale > 1) the stated stds are known to be
        # wrong, so the sandwich, which does not rely on them, is used without a second test.
        if f > 1 and (scale > 1 or f > _chi2_ppf(0.99, n_in - p) / (n_in - p)):
            cov, scale = cov * f, scale * math.sqrt(f)
    return cov, scale


def estimate_ego_velocity(
    detections,
    *,
    dims: int = 2,
    method: str = "ransac",
    velocity_std: float | None = None,
    angle_std_deg: float | None = None,
    extra_velocity_std: float = 0.0,
    inlier_probability: float = 0.99,
    min_inliers: int | None = None,
    max_std: float = 0.2,
    min_eigenvalue: float = 0.0,
    min_inlier_fraction: float = 0.2,
    prior=None,
    success_probability: float = 0.999,
    max_iterations: int = 1000,
    refine_iterations: int = 20,
    min_sample_det: float = 0.1,
    max_sample_cond: float = 20.0,
    min_iterations: int = 64,
    rng=0,
) -> EgoVelocityEstimate:
    """Estimate the radar's own velocity from ONE frame of detections.

    Every stationary object obeys ``v_r = -v_ego . u`` (see the module notes), a
    linear equation in ``v_ego``. With ``method="ransac"`` (default):

    1. *Hypothesise.* Pick ``dims`` detections at random and solve their
       equations exactly: a candidate ``v_ego``. Samples whose lines of sight
       are nearly parallel (``|det| < min_sample_det``, i.e. under ~6 deg apart
       in 2-D, or condition number above ``max_sample_cond``) are skipped: they
       amplify noise into a wild candidate.
    2. *Score* (MSAC, Torr & Zisserman 2000). Every detection's misfit to the
       candidate, divided by the spread expected for a stationary object (its
       own Doppler noise), squared and capped at the chi-square
       ``inlier_probability`` threshold, summed. Moving objects cost the cap;
       stationary ones cost little. Lowest total wins. With a ``prior``
       ``(v, P)`` (e.g. the previous scan's estimate, predicted forward: see
       :class:`EgoVelocityTracker`) each candidate also pays its Mahalanobis
       distance to the prior, ``(v - v_p)^T P^-1 (v - v_p)``: the maximum a
       posteriori choice. That picks the stationary world even when a big
       moving vehicle supplies most of the detections and so forms the largest
       consensus (a single scan cannot tell those apart).
    3. Repeat until, with probability ``success_probability``, at least one
       sample held only stationary objects (``log(1-p) / log(1-w^dims)``
       samples for an inlier fraction ``w``, counted with the same variances the
       refit uses; Fischler & Bolles 1981), never fewer than ``min_iterations``
       and at most ``max_iterations``.
    4. *Refine.* Weighted least squares on the inliers (the prior is NOT used
       here, so the result stays an independent measurement), re-test every
       detection against the refined velocity, repeat until the inlier set
       stops changing.
    5. *Honest covariance.* If the inliers scatter more than their stated stds
       (measured robustly: 1.4826 x median absolute normalised residual), the
       covariance is multiplied by that factor squared (never shrunk).

    ``method="lstsq"`` skips 1-3 and fits all detections (only right when they
    are all stationary).

    Weights. Each detection's variance is its Doppler variance
    (``velocity_std``, the detection's own one first) plus
    ``extra_velocity_std^2`` (e.g. swaying vegetation) plus the Doppler that its
    angle error would cause, ``(v_ego . du/dtheta)^2 sigma_theta^2`` (the
    "effective variance" of Orear 1982; uses ``angle_std_deg``, the detection's
    own one if not given). At 10 m/s a 0.5 deg angle error moves the expected
    Doppler by up to 9 cm/s, often more than the Doppler noise itself.

    Quality. ``max_std`` (m/s): if the (scaled) std of any velocity component
    exceeds it, the result is flagged ``"poor_geometry"``: typically the
    stationary objects span only a few degrees, so the sideways velocity is
    barely measured. (``min_eigenvalue`` is the older, unit-less version of the
    same test; 0 = off.)

    ``dims=2``: azimuth-only arrays (estimates ``vx, vy``; vertical motion is
    assumed zero; elevation, if known, scales the horizontal line of sight).
    ``dims=3``: azimuth + elevation arrays (``vx, vy, vz``); needs stationary
    objects spread in elevation too, or it is flagged ``"poor_geometry"``.

    Returns an :class:`EgoVelocityEstimate`.
    """
    if dims not in (2, 3):
        raise ValueError("dims must be 2 (azimuth only) or 3 (azimuth + elevation)")
    if method not in ("ransac", "lstsq"):
        raise ValueError("method must be 'ransac' or 'lstsq'")
    az, el, vr, sv, sa = _arrays(detections, velocity_std, angle_std_deg)
    n_all = len(vr)
    usable = np.isfinite(az) & np.isfinite(vr)
    idx_u = np.flatnonzero(usable)
    a_all = np.zeros((n_all, dims))
    a_all[idx_u] = -line_of_sight(az[idx_u], el[idx_u], dims)
    da_all = np.zeros((n_all, dims))
    da_all[idx_u] = -_dlos_daz(az[idx_u], el[idx_u], dims)
    base_var = sv**2 + extra_velocity_std**2
    min_inliers = dims + 3 if min_inliers is None else int(min_inliers)
    if prior is not None:
        pv, pp = prior
        prior = (np.asarray(pv, float).reshape(-1)[:dims], np.asarray(pp, float)[:dims, :dims])
    fit = _robust_fit(
        a_all,
        da_all,
        vr,
        base_var,
        sa,
        usable,
        method=method,
        inlier_probability=inlier_probability,
        success_probability=success_probability,
        min_iterations=min_iterations,
        max_iterations=max_iterations,
        refine_iterations=refine_iterations,
        min_sample_det=min_sample_det,
        max_sample_cond=max_sample_cond,
        rng=rng,
        prior=prior,
    )
    v, cov, mask, var = fit["v"], fit["cov"], fit["mask"] & usable, fit["var"]
    k = int(mask.sum())
    if k and np.all(np.isfinite(v)):
        e = vr[mask] - a_all[mask] @ v
        rms, nis = float(np.sqrt(np.mean(e**2))), float(np.mean(e**2 / var[mask]))
        lam, vec = np.linalg.eigh(a_all[mask].T @ a_all[mask] / k)
        lmin, weak = float(lam[0]), vec[:, 0]
        azs = float(np.degrees(np.std(az[mask]))) if k > 1 else 0.0
        els = float(np.degrees(np.std(el[mask]))) if k > 1 else 0.0
    else:
        rms = nis = lmin = azs = els = float("nan")
        weak = np.full(dims, np.nan)
    res = EgoVelocityEstimate(
        np.asarray(v, float),
        np.asarray(cov, float),
        mask,
        fit["status"],
        dims,
        n_all,
        k,
        rms,
        nis,
        lmin,
        weak,
        azs,
        els,
        fit["hyps"],
        np.sqrt(var),
        fit["scale"],
        fit["prior_conflict"],
    )
    if res.quality == "ok":
        if k < min_inliers:
            res.quality = "too_few_points"
        elif np.any(res.std > max_std) or lmin < min_eigenvalue:
            res.quality = "poor_geometry"
            if np.all(np.isfinite(cov)):  # weakest direction of the actual covariance
                weak = np.linalg.eigh(cov)[1][:, -1]
                res.weak_axis = weak * np.sign(weak[np.argmax(np.abs(weak))])
        elif prior is None and k < min_inlier_fraction * len(idx_u):
            res.quality = "low_consensus"
    return res


# ===========================================================================
# several radars on one rigid vehicle: velocity AND yaw rate
# ===========================================================================


@dataclass
class SensorMount:
    """Where a radar sits on the vehicle (vehicle frame: x right, y forward, z up).

    ``x, y``: mounting position, m, from the vehicle's reference point (e.g. the
    rear-axle centre). ``yaw``: rotation of the radar's boresight from the
    vehicle's forward axis, rad, counter-clockwise (a front-left corner radar
    looking 45 deg to the left has ``yaw = +pi/4``), the same convention as
    :func:`rotation_world_from_body` and ``radarbench.platform``.
    """

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


@dataclass
class EgoMotionEstimate:
    """Result of :func:`estimate_ego_motion`: the vehicle's ``velocity`` (vx, vy)
    at its reference point in the vehicle frame, m/s, its ``yaw_rate`` (rad/s,
    counter-clockwise), ``cov`` (3x3 over vx, vy, yaw rate, scaled like
    :class:`EgoVelocityEstimate`), ``inliers`` (one mask per sensor),
    ``quality`` (as for :class:`EgoVelocityEstimate`; ``"poor_geometry"`` also
    when the yaw-rate std exceeds ``max_yaw_rate_std``, e.g. two radars mounted
    nearly in line) and ``prior_conflict``.

    With detections from only ONE radar the yaw rate is not measured
    (``yaw_rate_observed = False``): the result is that radar's own 2-D
    velocity (``sensor_measurement``), turned into the vehicle's velocity with
    the prior's yaw rate (or 0 with variance ``1e12`` and quality
    ``"poor_geometry"`` when there is no prior)."""

    velocity: np.ndarray
    yaw_rate: float
    cov: np.ndarray
    inliers: list
    quality: str
    n_detections: int
    n_inliers: int
    residual_scale: float
    prior_conflict: bool
    hypotheses: int
    mounts: list = field(repr=False, default_factory=list)
    yaw_rate_observed: bool = True  # False: only one radar had detections; see sensor_measurement
    sensor_measurement: tuple | None = field(repr=False, default=None)  # (mount, v_sensor (2,), cov (2x2))

    @property
    def ok(self) -> bool:
        return self.quality == "ok"

    @property
    def state(self) -> np.ndarray:
        return np.array([self.velocity[0], self.velocity[1], self.yaw_rate])

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov), 0, None))

    def sensor_velocity(self, mount: SensorMount) -> np.ndarray:
        """Velocity of the radar at ``mount`` in that radar's own frame: v + omega z x r, rotated."""
        return _sensor_velocity(self.state, mount)


def _sensor_velocity(state, mount: SensorMount) -> np.ndarray:
    vx, vy, w = state
    v_vehicle = np.array([vx - w * mount.y, vy + w * mount.x])
    c, s_ = math.cos(mount.yaw), math.sin(mount.yaw)
    return np.array([c * v_vehicle[0] + s_ * v_vehicle[1], -s_ * v_vehicle[0] + c * v_vehicle[1]])


def estimate_ego_motion(
    scans,
    mounts,
    *,
    velocity_std: float | None = None,
    angle_std_deg: float | None = None,
    extra_velocity_std: float = 0.0,
    inlier_probability: float = 0.99,
    min_inliers: int = 6,
    max_std: float = 0.2,
    max_yaw_rate_std: float = 0.05,
    min_inlier_fraction: float = 0.2,
    prior=None,
    success_probability: float = 0.999,
    max_iterations: int = 800,
    refine_iterations: int = 20,
    min_sample_det: float = 1e-3,
    max_sample_cond: float = 50.0,
    min_iterations: int = 128,
    rng=0,
) -> EgoMotionEstimate:
    """Joint ego-motion from several radars on one rigid vehicle (one scan each).

    All radars share the vehicle's velocity ``v`` and yaw rate ``omega``. A radar
    mounted at ``r`` moves at ``v + omega z x r = (vx - omega y_r, vy + omega x_r)``,
    expressed in its own frame by rotating by minus its mounting yaw. So every
    stationary detection of every radar gives one linear equation in the three
    unknowns ``(vx, vy, omega)``::

        v_r = -[u_x, u_y, u_y x_r - u_x y_r] . (vx, vy, omega)

    with ``u`` the line of sight rotated into the vehicle frame (Kellner et al.
    2014 use the same model for several radars). Solved by the same RANSAC +
    weighted least squares as :func:`estimate_ego_velocity` (minimal samples of
    three detections, from any radars). Radars looking in different directions
    pin each other down: a vehicle passing one radar cannot outvote the stationary
    world seen by the others, and the yaw rate becomes observable (it is not
    with one radar at one point).

    ``scans``: one detection list per radar (same order as ``mounts``), or a dict
    keyed like ``mounts`` (dict of :class:`SensorMount`). ``prior``: ``(state, P)``
    over ``(vx, vy, omega)``. Returns an :class:`EgoMotionEstimate`.
    """
    if isinstance(mounts, dict):
        keys = list(mounts)
        mounts_l = [mounts[k] for k in keys]
        scans_l = [scans.get(k, []) for k in keys] if isinstance(scans, dict) else list(scans)
    else:
        mounts_l, scans_l = list(mounts), list(scans)
    if len(scans_l) != len(mounts_l):
        raise ValueError("need one detection list per mount")
    # Work with omega * L (L = largest lever arm) so the three columns have comparable size.
    lever = max([math.hypot(m.x, m.y) for m in mounts_l] + [1.0])
    rows, drows, vrs, svs, sas, use, sizes = [], [], [], [], [], [], []
    for dets, m in zip(scans_l, mounts_l):
        az, el, vr, sv, sa = _arrays(dets, velocity_std, angle_std_deg)
        ok = np.isfinite(az) & np.isfinite(vr)
        # azimuth in the vehicle frame: azimuth is clockwise-positive and the mount yaw
        # counter-clockwise, so a radar turned left by yaw sees vehicle azimuth theta - yaw
        azv = np.where(ok, az - m.yaw, 0.0)
        u = line_of_sight(azv, el, 2)
        du = _dlos_daz(azv, el, 2)
        rows.append(-np.column_stack([u[:, 0], u[:, 1], (u[:, 1] * m.x - u[:, 0] * m.y) / lever]))
        drows.append(-np.column_stack([du[:, 0], du[:, 1], (du[:, 1] * m.x - du[:, 0] * m.y) / lever]))
        vrs.append(vr)
        svs.append(sv)
        sas.append(sa)
        use.append(ok)
        sizes.append(len(vr))
    n_active = sum(int(u.sum()) >= 2 for u in use)
    if n_active <= 1:  # one radar (or none): its 2-D velocity only, yaw rate unmeasured
        return _single_sensor_motion(
            scans_l,
            mounts_l,
            use,
            prior,
            velocity_std=velocity_std,
            angle_std_deg=angle_std_deg,
            extra_velocity_std=extra_velocity_std,
            inlier_probability=inlier_probability,
            max_std=max_std,
            rng=rng,
        )
    a_all = np.concatenate(rows) if rows else np.zeros((0, 3))
    da_all = np.concatenate(drows) if drows else np.zeros((0, 3))
    vr, sv, sa, usable = (np.concatenate(x) if x else np.zeros(0) for x in (vrs, svs, sas, use))
    usable = usable.astype(bool)
    tr = np.diag([1.0, 1.0, lever])  # scaled -> physical (vx, vy, omega)
    tinv = np.diag([1.0, 1.0, 1.0 / lever])
    if prior is not None:
        prior = (tr @ np.asarray(prior[0], float), tr @ np.asarray(prior[1], float) @ tr)
    fit = _robust_fit(
        a_all,
        da_all,
        vr,
        sv**2 + extra_velocity_std**2,
        sa,
        usable,
        method="ransac",
        inlier_probability=inlier_probability,
        success_probability=success_probability,
        min_iterations=min_iterations,
        max_iterations=max_iterations,
        refine_iterations=refine_iterations,
        min_sample_det=min_sample_det,
        max_sample_cond=max_sample_cond,
        rng=rng,
        prior=prior,
    )
    x = tinv @ fit["v"]
    cov = tinv @ fit["cov"] @ tinv
    mask = fit["mask"] & usable
    splits = np.cumsum(sizes)[:-1]
    est = EgoMotionEstimate(
        x[:2],
        float(x[2]),
        cov,
        list(np.split(mask, splits)),
        fit["status"],
        len(vr),
        int(mask.sum()),
        fit["scale"],
        fit["prior_conflict"],
        fit["hyps"],
        mounts_l,
    )
    if est.quality == "ok":
        sd = est.std
        if est.n_inliers < min_inliers:
            est.quality = "too_few_points"
        elif np.any(sd[:2] > max_std) or sd[2] > max_yaw_rate_std:
            est.quality = "poor_geometry"
        elif prior is None and est.n_inliers < min_inlier_fraction * int(usable.sum()):
            est.quality = "low_consensus"
    return est


def _mount_h(m: SensorMount) -> np.ndarray:
    """2x3 map from the vehicle state (vx, vy, omega) to that radar's own velocity."""
    c, s_ = math.cos(m.yaw), math.sin(m.yaw)
    rot_t = np.array([[c, s_], [-s_, c]])  # vehicle -> radar frame
    return rot_t @ np.array([[1.0, 0.0, -m.y], [0.0, 1.0, m.x]])


def _single_sensor_motion(scans_l, mounts_l, use, prior, *, max_std, **kw) -> EgoMotionEstimate:
    """Only one radar saw anything: its own 2-D ego velocity, mapped to the vehicle
    with the prior's yaw rate (unmeasured here)."""
    sizes = [len(u) for u in use]
    active = [i for i, u in enumerate(use) if u.sum() >= 1]
    i = max(active, key=lambda j: use[j].sum()) if active else 0
    m = mounts_l[i] if mounts_l else SensorMount()
    p2 = None
    if prior is not None:  # the prior in this radar's frame
        hm = _mount_h(m)
        p2 = (hm @ np.asarray(prior[0], float), hm @ np.asarray(prior[1], float) @ hm.T)
    est2 = estimate_ego_velocity(scans_l[i] if scans_l else [], dims=2, prior=p2, max_std=max_std, **kw)
    w, w_var = (float(prior[0][2]), float(prior[1][2, 2])) if prior is not None else (0.0, _HUGE_VAR)
    c, s_ = math.cos(m.yaw), math.sin(m.yaw)
    rot = np.array([[c, -s_], [s_, c]])  # radar -> vehicle frame
    lever = np.array([-m.y, m.x])  # omega z x r = omega * lever
    vs = np.where(np.isfinite(est2.velocity), est2.velocity, 0.0)
    v = rot @ vs - w * lever
    cs = est2.cov if np.all(np.isfinite(est2.cov)) else np.eye(2) * _HUGE_VAR
    cov = np.zeros((3, 3))
    cov[:2, :2] = rot @ cs @ rot.T + w_var * np.outer(lever, lever)
    cov[:2, 2] = cov[2, :2] = -lever * w_var
    cov[2, 2] = w_var
    masks = [np.zeros(n, bool) for n in sizes]
    if masks and len(est2.inliers) == sizes[i]:
        masks[i] = est2.inliers
    quality = est2.quality if (est2.quality != "ok" or prior is not None) else "poor_geometry"
    return EgoMotionEstimate(
        v,
        w,
        cov,
        masks,
        quality,
        int(sum(sizes)),
        est2.n_inliers,
        est2.residual_scale,
        est2.prior_conflict,
        est2.hypotheses,
        mounts_l,
        False,
        (m, vs, cs),
    )


# ===========================================================================
# scan-to-scan: a small Kalman filter on the ego-motion
# ===========================================================================


@dataclass
class EgoTrackerStep:
    """One :meth:`EgoVelocityTracker.update`: the filtered ``velocity`` (and
    ``yaw_rate`` with mounts), its ``cov``, the scan's own ``estimate`` and the
    ``status``:

    * ``"init"`` / ``"ok"``: the scan's estimate was accepted;
    * ``"partial"``: the scan had too few (or badly spread) stationary objects
      for an estimate of its own, but its detections that agree with the
      prediction were used one by one (each pins down the velocity along its
      line of sight);
    * ``"coast"``: nothing usable: prediction only, with a covariance that grows
      like an unknown sustained acceleration (``accel_std`` x time since the
      last update), so ``std`` honestly covers a car speeding up meanwhile;
    * ``"jump_rejected"``: the scan's estimate disagreed with the prediction
      beyond the gate (prediction only, as for coasting);
    * ``"reinit"``: several rejections in a row: restarted from the scan.
    """

    t: float
    velocity: np.ndarray
    yaw_rate: float
    cov: np.ndarray
    status: str
    estimate: object
    nis: float = float("nan")
    n_partial: int = 0  # detections used by a partial update

    @property
    def ok(self) -> bool:
        return self.status in ("init", "ok", "reinit", "partial")

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov), 0, None))


class EgoVelocityTracker:
    """Ego-motion over scans: RANSAC per scan, guided by a Kalman filter.

    Why: one scan cannot tell "the stationary world" from "a large vehicle that
    fills most of the view" if the vehicle's detections outnumber the world's.
    But the radar's own velocity changes slowly (a car cannot change speed by
    3 m/s in 50 ms). So:

    1. *Predict* the ego-motion: constant velocity, with an uncertainty that
       grows with the time ``T`` since the last accepted measurement as
       ``(accel_std * T)^2`` (and ``(yaw_accel_std * T)^2`` for the yaw rate):
       the spread of an unknown but *sustained* acceleration. (Adding
       ``(accel_std * dt)^2`` per scan instead would grow only like
       ``sqrt(T)``, and a car that keeps accelerating while the radar sees
       nothing would leave the error bars behind.)
    2. Give the prediction to RANSAC as a prior (:func:`estimate_ego_velocity`):
       candidates outside it are not considered, so a big moving consensus far
       from it cannot win.
    3. *Gate* the scan's estimate against the prediction (normalised innovation
       squared, chi-square ``gate_probability``). Inside: Kalman update. Outside:
       flagged ``"jump_rejected"`` and ignored; after ``max_rejections`` in a row
       the filter restarts from the scans (the prediction itself was wrong).
    4. *Partial update.* A scan with too few stationary objects for an estimate
       of its own (1-3 detections, or all at one angle) still carries
       information: each stationary detection says ``v_r = -u . v`` along its own
       line of sight. Each detection whose Doppler agrees with the prediction
       (scalar chi-square test, ``partial_probability``) is applied as a scalar
       Kalman update; those that disagree (movers) are ignored.

    Without ``mounts`` the state is the radar's velocity in its own frame (2-D).
    With ``mounts`` (list or dict of :class:`SensorMount`) ``update`` takes one
    detection list per radar and the state is the vehicle's ``(vx, vy, yaw
    rate)`` from :func:`estimate_ego_motion`; when only one radar has detections
    its 2-D velocity updates the state through that radar's mounting (the yaw
    rate is then carried by the prediction).

    References: Kalman filter, NIS gate, sequential scalar updates, Bar-Shalom,
    Li & Kirubarajan (2001), ch. 5-6; prior-guided RANSAC, maximum a posteriori
    scoring in Torr & Zisserman (2000).
    """

    def __init__(
        self,
        mounts=None,
        *,
        accel_std: float = 3.0,
        yaw_accel_std: float = 1.0,
        gate_probability: float = 0.9999,
        partial_probability: float = 0.99,
        max_rejections: int = 5,
        initial_yaw_rate_std: float = 1.0,
        estimator: dict | None = None,
    ):
        self.mounts = mounts
        self.accel_std, self.yaw_accel_std = float(accel_std), float(yaw_accel_std)
        self.gate_probability = gate_probability
        self.partial_probability = partial_probability
        self.max_rejections = int(max_rejections)
        self.initial_yaw_rate_std = float(initial_yaw_rate_std)
        self.estimator = dict(estimator or {})
        self.x: np.ndarray | None = None  # state after the last accepted measurement
        self.p: np.ndarray | None = None
        self.t: float | None = None  # time of the last accepted measurement
        self.rejections = 0
        self.history: list[EgoTrackerStep] = []

    @property
    def _n(self) -> int:
        return 2 if self.mounts is None else 3

    @property
    def _mounts_list(self) -> list:
        if self.mounts is None:
            return [SensorMount()]
        return list(self.mounts.values()) if isinstance(self.mounts, dict) else list(self.mounts)

    def _q(self, dt: float) -> np.ndarray:
        q = [(self.accel_std * dt) ** 2] * 2 + ([(self.yaw_accel_std * dt) ** 2] if self._n == 3 else [])
        return np.diag(q)

    def _estimate(self, detections, prior, seed):
        kw = {"rng": seed, **self.estimator}
        if self.mounts is None:
            return estimate_ego_velocity(detections, dims=2, prior=prior, **kw)
        return estimate_ego_motion(detections, self.mounts, prior=prior, **kw)

    def _measurement(self, est):
        """(z, H, R) of an accepted scan estimate in the state space."""
        n = self._n
        if n == 2:
            return est.velocity, np.eye(2), est.cov
        if est.yaw_rate_observed:
            return est.state, np.eye(3), est.cov
        m, vs, cs = est.sensor_measurement
        return vs, _mount_h(m), cs

    def _kalman(self, x, p, z, h, r):
        s = h @ p @ h.T + r
        s_inv = _safe_inv(s)
        y = z - h @ x
        k = p @ h.T @ s_inv
        i_k = np.eye(len(x)) - k @ h
        return x + k @ y, i_k @ p @ i_k.T + k @ r @ k.T, float(y @ s_inv @ y)

    def _partial(self, detections, x, p):
        """Sequential scalar updates from single detections that agree with the prediction."""
        scans = (
            [detections]
            if self.mounts is None
            else (
                [detections.get(k, []) for k in self.mounts]
                if isinstance(detections, dict) and isinstance(self.mounts, dict)
                else list(detections)
            )
        )
        thr = _chi2_ppf(self.partial_probability, 1)
        used = 0
        for dets, m in zip(scans, self._mounts_list):
            az, el, vr, sv, sa = _arrays(dets, self.estimator.get("velocity_std"), self.estimator.get("angle_std_deg"))
            for k in np.flatnonzero(np.isfinite(az) & np.isfinite(vr)):
                azv = az[k] - m.yaw
                u = line_of_sight(azv, el[k], 2)[0]
                du = _dlos_daz(np.atleast_1d(azv), np.atleast_1d(el[k]), 2)[0]
                row = -np.array([u[0], u[1], u[1] * m.x - u[0] * m.y])[: self._n]
                drow = -np.array([du[0], du[1], du[1] * m.x - du[0] * m.y])[: self._n]
                var = sv[k] ** 2 + (drow @ x) ** 2 * sa[k] ** 2
                s_ = float(row @ p @ row) + var
                y = vr[k] - float(row @ x)
                if y * y / s_ > thr:
                    continue  # a mover (or a bad prediction): not used
                kk = p @ row / s_
                x = x + kk * y
                i_k = np.eye(len(x)) - np.outer(kk, row)
                p = i_k @ p @ i_k.T + np.outer(kk, kk) * var
                used += 1
        return x, p, used

    def update(self, detections, t: float) -> EgoTrackerStep:
        """Process one scan at time ``t`` (s): returns an :class:`EgoTrackerStep`."""
        n = self._n
        seed = len(self.history)
        if self.x is not None:  # prediction from the last accepted measurement
            x_pred, p_pred = self.x.copy(), self.p + self._q(max(t - self.t, 0.0))
        else:
            x_pred = p_pred = None
        prior = None if x_pred is None else (x_pred, p_pred)
        est = self._estimate(detections, prior, seed)
        nis, used = float("nan"), 0
        x_out, p_out = x_pred, p_pred
        if est.ok:
            z, h, r = self._measurement(est)
            if self.x is None:
                if n == 3 and not est.yaw_rate_observed:
                    r_init = est.cov.copy()
                    r_init[2, 2] = min(r_init[2, 2], self.initial_yaw_rate_std**2)
                    self.x, self.p = est.state.copy(), r_init
                else:
                    self.x, self.p = (est.velocity if n == 2 else est.state).copy(), est.cov.copy()
                self.t, status = t, "init"
                x_out, p_out = self.x, self.p
            else:
                x_new, p_new, nis = self._kalman(x_pred, p_pred, z, h, r)
                if nis > _chi2_ppf(self.gate_probability, len(z)):
                    self.rejections += 1
                    if self.rejections >= self.max_rejections:
                        self.x = (est.velocity if n == 2 else est.state).copy()
                        self.p, self.t, status, self.rejections = est.cov.copy(), t, "reinit", 0
                        x_out, p_out = self.x, self.p
                    else:
                        status = "jump_rejected"
                else:
                    self.x, self.p, self.t, self.rejections, status = x_new, p_new, t, 0, "ok"
                    x_out, p_out = x_new, p_new
        elif x_pred is not None:
            x_new, p_new, used = self._partial(detections, x_pred, p_pred)
            if used:
                self.x, self.p, self.t, status = x_new, p_new, t, "partial"
                x_out, p_out = x_new, p_new
            else:
                status = "coast"
        else:
            status = "coast"
        if x_out is None:
            step = EgoTrackerStep(t, np.full(2, np.nan), float("nan"), np.full((n, n), np.nan), status, est, nis)
        else:
            step = EgoTrackerStep(
                t,
                x_out[:2].copy(),
                float(x_out[2]) if n == 3 else float("nan"),
                0.5 * (p_out + p_out.T),
                status,
                est,
                nis,
                used,
            )
        self.history.append(step)
        return step


# ===========================================================================
# per-detection: compensated Doppler and the stationary test
# ===========================================================================


def _ego_vec_cov(v_ego, cov):
    """(velocity, covariance, residual scale) from any ego description."""
    if isinstance(v_ego, EgoVelocityEstimate):
        return (
            np.asarray(v_ego.velocity, float),
            (np.asarray(v_ego.cov, float) if cov is None else cov),
            v_ego.residual_scale,
        )
    if isinstance(v_ego, EgoState):
        return v_ego.velocity_body, (v_ego.cov_body if cov is None else cov), 1.0
    return np.asarray(v_ego, float).reshape(-1), cov, 1.0


def ego_compensated_doppler(
    detections, v_ego, cov=None, *, velocity_std: float | None = None, angle_std_deg: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Ground-relative (world-frame) radial velocity of each detection.

    ``v_r + v_ego . u``: the measured Doppler with the radar's own motion added
    back. About 0 for a stationary object; the object's own velocity along the
    line of sight for a moving one. ``v_ego`` is the radar velocity in its own
    frame (2 or 3 components, an :class:`EgoVelocityEstimate` or an
    :class:`EgoState`); ``cov`` its covariance (taken from the estimate if not given).

    Returns ``(ground_radial_velocity, std)`` in m/s, where ``std`` combines the
    detection's Doppler std, the Doppler its angle error causes, and the ego
    uncertainty projected on its line of sight (``u^T P u``). NaN for detections
    without an angle. Given an :class:`EgoVelocityEstimate` whose inliers
    scattered more than their stated stds (``residual_scale`` > 1), the
    detection terms are scaled up by the same factor.
    """
    v, p, scale = _ego_vec_cov(v_ego, cov)
    dims = len(v)
    az, el, vr, sv, sa = _arrays(detections, velocity_std, angle_std_deg)
    u = line_of_sight(np.nan_to_num(az), el, dims)
    du = _dlos_daz(np.nan_to_num(az), el, dims)
    vg = vr + u @ v
    var = (sv**2 + (du @ v) ** 2 * sa**2) * scale**2
    if p is not None:
        p = np.asarray(p, float)[:dims, :dims]
        var = var + np.einsum("ni,ij,nj->n", u, p, u)
    vg[~np.isfinite(az)] = np.nan
    return vg, np.sqrt(var)


@dataclass
class StationaryTest:
    """Per-detection result of :func:`classify_stationary` (arrays, one entry per detection).

    ``stationary``: True if the Doppler agrees with a stationary object.
    ``ground_radial_velocity``: ego-compensated Doppler, m/s. ``expected_doppler``:
    what a stationary object at that angle would show. ``std``: spread of the
    difference expected for a stationary object. ``d2``: normalised squared
    difference (chi-square, 1 degree of freedom, for a stationary object).
    ``threshold``: the d2 limit used.
    """

    stationary: np.ndarray
    ground_radial_velocity: np.ndarray
    expected_doppler: np.ndarray
    std: np.ndarray
    d2: np.ndarray
    threshold: float

    @property
    def moving(self) -> np.ndarray:
        return ~self.stationary & np.isfinite(self.d2)


def classify_stationary(
    detections,
    v_ego,
    cov=None,
    *,
    probability: float = 0.99,
    min_speed: float = 0.0,
    velocity_std: float | None = None,
    angle_std_deg: float | None = None,
) -> StationaryTest:
    """Is each detection a stationary object? A per-detection hypothesis test.

    A stationary object should show ``-v_ego . u``. The difference between the
    measured Doppler and that is the ego-compensated Doppler; for a stationary
    object it is zero-mean noise with variance = Doppler variance + angle-error
    term + ``u^T P u`` (uncertainty of ``v_ego``). ``d2 = difference^2 / variance``
    is then chi-square with 1 degree of freedom, so ``d2 < chi2_ppf(probability, 1)``
    keeps ``probability`` of the stationary objects (6.63 for 0.99, i.e. 2.58 sigma).
    ``min_speed`` (m/s) additionally calls anything slower than that along the
    line of sight stationary (e.g. to ignore swaying trees). Detections without
    an angle get ``stationary = False`` and ``d2 = NaN``.

    Note: only the line-of-sight part of an object's motion is visible; an object
    moving exactly across the line of sight passes this test as stationary.
    """
    vg, std = ego_compensated_doppler(detections, v_ego, cov, velocity_std=velocity_std, angle_std_deg=angle_std_deg)
    az, el, vr, _, _ = _arrays(detections, velocity_std, angle_std_deg)
    expected = vr - vg
    d2 = vg**2 / std**2
    thr = _chi2_ppf(probability, 1)
    stat = np.isfinite(d2) & ((d2 < thr) | (np.abs(vg) < min_speed))
    return StationaryTest(stat, vg, expected, std, d2, thr)


# ===========================================================================
# platform state for world-frame tracking
# ===========================================================================


def rotation_world_from_body(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """3x3 rotation taking radar-frame vectors (x right, y boresight, z up) to the
    world frame (x east, y north, z up).

    ``R = Rz(yaw) Rx(pitch) Ry(roll)``: roll about the boresight axis (positive =
    right side down), then pitch about the right axis (positive = nose up), then
    yaw about up (positive = counter-clockwise seen from above, i.e. turning
    left; yaw 0 = boresight pointing north, +y). Angles in radians.
    """
    cy, sy, cp, sp, cr, sr = (
        math.cos(yaw),
        math.sin(yaw),
        math.cos(pitch),
        math.sin(pitch),
        math.cos(roll),
        math.sin(roll),
    )
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    rx = np.array([[1.0, 0, 0], [0, cp, -sp], [0, sp, cp]])
    ry = np.array([[cr, 0, sr], [0, 1.0, 0], [-sr, 0, cr]])
    return rz @ rx @ ry


def _pad3(v) -> np.ndarray:
    v = np.asarray(v, float).reshape(-1)
    return np.concatenate([v, np.zeros(3 - len(v))]) if len(v) < 3 else v[:3]


def _pad3cov(c) -> np.ndarray | None:
    if c is None:
        return None
    c = np.asarray(c, float)
    out = np.zeros((3, 3))
    k = min(3, c.shape[0])
    out[:k, :k] = c[:k, :k]
    return out


@dataclass
class EgoState:
    """Where the radar is and how it moves at one instant, for world-frame work.

    ``velocity_body``: radar velocity in its own frame (x right, y boresight,
    z up), m/s (2 entries = no vertical motion). ``rotation``: 3x3
    world-from-radar rotation (see :func:`rotation_world_from_body`); None =
    unknown (a tracker then holds the previous one, or identity at the start).
    ``position``: radar position in the world (east, north, up), m; None =
    unknown (a tracker dead-reckons it from the velocity). ``cov_body``: 3x3
    covariance of ``velocity_body`` (None = exact).
    """

    velocity_body: np.ndarray
    rotation: np.ndarray | None = None
    position: np.ndarray | None = None
    cov_body: np.ndarray | None = None
    t: float = float("nan")

    def __post_init__(self):
        self.velocity_body = _pad3(self.velocity_body)
        self.cov_body = _pad3cov(self.cov_body)
        if self.position is not None:
            self.position = _pad3(self.position)
        if self.rotation is not None:
            self.rotation = np.asarray(self.rotation, float)

    @classmethod
    def from_attitude(
        cls,
        velocity_body,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        position=None,
        cov=None,
        t: float = float("nan"),
    ) -> "EgoState":
        return cls(velocity_body, rotation_world_from_body(yaw, pitch, roll), position, cov, t)

    @classmethod
    def from_world(
        cls,
        velocity_world,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        position=None,
        cov_world=None,
        t: float = float("nan"),
    ) -> "EgoState":
        """Build from a world-frame velocity (what a GNSS/INS gives)."""
        r = rotation_world_from_body(yaw, pitch, roll)
        cb = None if cov_world is None else r.T @ _pad3cov(cov_world) @ r
        return cls(r.T @ _pad3(velocity_world), r, position, cb, t)

    @property
    def velocity_world(self) -> np.ndarray:
        r = np.eye(3) if self.rotation is None else self.rotation
        return r @ self.velocity_body


def _call_or_attr(obj, name, t):
    v = getattr(obj, name, None)
    if v is None:
        return None
    return v(t) if callable(v) else v


def ego_state_from_platform(platform, t: float) -> EgoState:
    """Read a Platform-like object at time ``t`` into an :class:`EgoState`.

    Duck-typed so it works with ``radarbench.platform.Platform`` and anything
    similar. Tried in order: ``platform.state(t)`` returning an object with
    ``position``, ``velocity`` (world) and ``rotation`` / ``R`` / ``R_world_from_body``
    or ``yaw``/``pitch``/``roll``; or the methods ``position(t)``, ``velocity(t)``
    (world) and ``attitude(t)`` -> ``(yaw, pitch, roll)`` / ``rotation(t)``.
    The antenna's own ``antenna_position`` / ``antenna_velocity`` /
    ``antenna_rotation`` (lever arm and mounting angles included, as
    ``radarbench.platform.PlatformState`` provides) are preferred over the
    vehicle body's: the Doppler equation holds at the antenna, in its frame.
    """
    st = platform.state(t) if callable(getattr(platform, "state", None)) else platform
    pos = None
    for n in ("antenna_position", "radar_position", "position"):
        pos = _call_or_attr(st, n, t)
        if pos is not None:
            break
    vel = None
    for n in ("antenna_velocity", "radar_velocity", "velocity"):
        vel = _call_or_attr(st, n, t)
        if vel is not None:
            break
    rot = None
    for n in ("antenna_rotation", "rotation", "R_world_from_body", "R", "world_from_body"):
        rot = _call_or_attr(st, n, t)
        if rot is not None:
            break
    if rot is None:
        att = _call_or_attr(st, "attitude", t)
        if att is None:
            att = tuple(float(_call_or_attr(st, n, t) or 0.0) for n in ("yaw", "pitch", "roll"))
        rot = rotation_world_from_body(*att)
    rot = np.asarray(rot, float)
    if vel is None:
        raise ValueError("platform gives no velocity at t")
    return EgoState(rot.T @ _pad3(vel), rot, None if pos is None else _pad3(pos), None, t)


def as_ego_state(src: Any, t: float = float("nan")) -> EgoState:
    """Turn anything describing the radar's own motion into an :class:`EgoState`:
    an EgoState, an :class:`EgoVelocityEstimate` (velocity and covariance, no
    attitude/position), a plain velocity vector in the radar frame (2 or 3
    entries), or a Platform-like object (see :func:`ego_state_from_platform`)."""
    if isinstance(src, EgoState):
        return src
    if isinstance(src, EgoVelocityEstimate):
        return EgoState(src.velocity, None, None, src.cov, t)
    if isinstance(src, (list, tuple, np.ndarray)):
        return EgoState(np.asarray(src, float), None, None, None, t)
    return ego_state_from_platform(src, t)


def world_measurement_model(x: np.ndarray, ego: EgoState, height: float = 0.0):
    """Predicted [range, azimuth (rad, radar frame), radial velocity] of a world
    state ``x = [x, y, vx, vy, ...]`` (east, north) seen from a radar at
    ``ego.position`` with attitude ``ego.rotation`` moving at ``ego.velocity_world``,
    and its Jacobian.

    The object is taken at height ``ego.position[2] + height``. Radial velocity
    is the range rate ``d . (v_target - v_radar) / r`` with ``d`` the radar-to-
    object vector: it is the same in any frame, so the attitude only enters the
    azimuth. With the radar at the origin, at rest and unrotated this equals
    :func:`radarbench.tracking.measurement_model`.
    """
    r_wb = np.eye(3) if ego.rotation is None else ego.rotation
    p = np.zeros(3) if ego.position is None else ego.position
    ve = ego.velocity_world
    d = np.array([x[0] - p[0], x[1] - p[1], height])
    w = np.array([x[2] - ve[0], x[3] - ve[1], -ve[2]])
    r = max(float(np.linalg.norm(d)), 1e-6)
    vr = float(d @ w) / r
    ex, ey = r_wb[:, 0], r_wb[:, 1]  # radar right and boresight axes in the world
    a, b = float(ex @ d), float(ey @ d)
    q = max(a * a + b * b, 1e-12)
    z = np.array([r, math.atan2(a, b), vr])
    h = np.zeros((3, len(x)))
    h[0, :2] = d[0] / r, d[1] / r
    h[1, :2] = (b * ex[0] - a * ey[0]) / q, (b * ex[1] - a * ey[1]) / q
    h[2, :4] = (w[0] - vr * d[0] / r) / r, (w[1] - vr * d[1] / r) / r, d[0] / r, d[1] / r
    return z, h


# ===========================================================================
# metrics: range, radial velocity AND ground velocity vs truth
# ===========================================================================


def _tracking():
    from . import tracking

    return tracking


class WorldTrackScorer:
    """Score world-frame tracks against world-frame truth, with the radar moving.

    Per frame call :meth:`add` with the confirmed tracks, the true objects
    (:class:`~radarbench.tracking.TruthPoint` in world coordinates: east, north,
    world velocity) and the TRUE radar state (:class:`EgoState` with position,
    rotation, velocity). Pairing is done by world position (Hungarian, within
    ``max_distance``) by the ordinary :class:`~radarbench.tracking.TrackScorer`;
    every pair then gets, estimate minus truth:

    * ``range_error``: range from the radar, m;
    * ``radial_velocity_error``: radial velocity RELATIVE to the radar (what the
      Doppler measures), m/s;
    * ``ground_velocity_error``: 2-D world velocity error magnitude, m/s;
    * ``ground_radial_velocity_error``: world velocity along the line of sight, m/s;
    * ``ground_speed_error``: |v| estimate - |v| truth, m/s.

    :meth:`summary` gives RMS values per truth label and overall.
    """

    def __init__(self, max_distance: float = 5.0, **kw):
        self._sc = _tracking().TrackScorer(max_distance=max_distance, **kw)
        self.records: list[dict] = []

    def add(self, t: float, tracks, truth, ego_truth: EgoState) -> dict:
        tracks = [tr for tr in tracks if tr.kind == "xy"]
        rec = self._sc.add(t, tracks, truth)
        by_id = {tr.id: tr for tr in tracks}
        tps = {tp.label: tp for tp in (_tracking().truth_point(o, t, i) for i, o in enumerate(truth))}
        for pr in rec["pairs"]:
            tr, tp = by_id[pr["track"]], tps[pr["truth"]]
            zt = world_measurement_model(np.array([tp.x, tp.y, tp.vx, tp.vy]), ego_truth)[0]
            ze = world_measurement_model(np.asarray(tr.state, float), ego_truth)[0]
            u = np.array([tp.x, tp.y]) - (np.zeros(2) if ego_truth.position is None else ego_truth.position[:2])
            u = u / max(np.linalg.norm(u), 1e-9)
            pr.update(
                range_error=ze[0] - zt[0],
                radial_velocity_error=ze[2] - zt[2],
                ground_velocity_error=float(math.hypot(tr.state[2] - tp.vx, tr.state[3] - tp.vy)),
                ground_radial_velocity_error=float(u @ (tr.state[2:4] - np.array([tp.vx, tp.vy]))),
                ground_speed_error=float(math.hypot(*tr.state[2:4]) - math.hypot(tp.vx, tp.vy)),
            )
        self.records.append(rec)
        return rec

    def summary(self) -> dict:
        keys = (
            "position_error",
            "range_error",
            "radial_velocity_error",
            "ground_velocity_error",
            "ground_radial_velocity_error",
            "ground_speed_error",
        )

        def rms(lst, k):
            a = np.array([p[k] for p in lst if math.isfinite(p[k])], float)
            return float(np.sqrt(np.mean(a**2))) if a.size else float("nan")

        pairs = [p for r in self.records for p in r["pairs"]]
        labels = sorted({p["truth"] for p in pairs})
        out = {"overall": {k.replace("_error", "_rmse"): rms(pairs, k) for k in keys}, "per_truth": {}}
        for lab in labels:
            lst = [p for p in pairs if p["truth"] == lab]
            n_frames = sum(lab in r["truth"] for r in self.records)
            out["per_truth"][lab] = {
                "n": len(lst),
                "coverage": len(lst) / max(n_frames, 1),
                **{k.replace("_error", "_rmse"): rms(lst, k) for k in keys},
            }
        base = self._sc.summary()
        out.update(
            id_switches=base["id_switches"], n_false_tracks=base["n_false_tracks"], track_purity=base["track_purity"]
        )
        return out

    def report(self) -> str:
        s = self.summary()
        lines = [f"{'truth':<12}{'cover':>6}{'range':>9}{'v_r rel':>10}{'v ground':>10}{'v_r ground':>11}"]
        for lab, d in s["per_truth"].items():
            lines.append(
                f"{lab:<12}{d['coverage']:>6.2f}{d['range_rmse']:>8.3f}m{d['radial_velocity_rmse']:>8.3f}"
                f"m/s{d['ground_velocity_rmse']:>7.3f}m/s{d['ground_radial_velocity_rmse']:>7.3f}m/s"
            )
        return "\n".join(lines)
