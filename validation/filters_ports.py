"""Checks that the FilterPy port (:mod:`radarbench.filters_filterpy`) gives FilterPy's answers, and that
RadarBench's own filters (:mod:`radarbench.tracking`) equal FilterPy where they are the same maths.

The port claims one thing: *fed the same inputs, every step of every filter returns what FilterPy 2.0.0
returns*. This module makes that check repeatable:

* :func:`make_scenarios` draws, from a seed, one input set per family: 1-D and 2-D linear Kalman filters
  (with missed measurements), an EKF and a UKF on radar measurements [range, azimuth, radial velocity],
  IMMs of a straight (CV) and a turning (CT) EKF with two and three models, g-h and g-h-k filters, the
  process-noise matrices, the gain helpers, Gaussian log-likelihoods and NEES. Every matrix the filters
  use (F, Q, R, H's function, start) is part of the inputs, so the two sides cannot differ in set-up.
* :func:`run` runs one family with either library: ``run(sc, port)`` needs only RadarBench,
  ``run(sc, filterpy)`` needs FilterPy. FilterPy's EKF predicts linearly; for the turning model its
  documented route (override ``predict_x``) is taken, which is what the port's ``fx``/``FJacobian`` do.
* :func:`compare` applies the tolerances of ``tests/evidence/filters_filterpy/bar.json``.
* :func:`ours_vs_filterpy` drives RadarBench's own Tracker filter steps (plain EKF and IMM), its
  AlphaBetaFilter, ``_cv_q`` and ``nees`` against FilterPy on the same inputs.

``tests/evidence/filters_filterpy/golden.json`` (written by ``benchmarks/filters_filterpy_golden.py``) stores the
inputs and FilterPy's outputs for :data:`GOLDEN_SEEDS`, so ``tests/test_filters_filterpy.py`` checks the
port without FilterPy. A separate check runs :func:`lockstep` with seeds of its own: the
untouched test of the port claim.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from radarbench import filters_filterpy as port
from radarbench import tracking as trk

#: Same-machine tolerances (tests/evidence/filters_filterpy/bar.json, section 1).
TOL = {"state": 1e-9, "cov": 1e-9, "loglik": 1e-9, "mu": 1e-9, "gh": 1e-12, "Q": 1e-15}
#: Cross-platform tolerances of the golden-file test (stored reference written on another machine).
PORTABLE_TOL = {"state": 1e-6, "cov": 1e-6, "loglik": 1e-6, "mu": 1e-6, "gh": 1e-9, "Q": 1e-12}
GOLDEN_SEEDS = (1, 2)
GOLDEN_STEPS = 25
GOLDEN_PATH = Path(__file__).resolve().parents[1] / "tests" / "evidence/filters_filterpy/golden.json"
SIGMA_RADAR = (0.1, math.radians(1.0), 0.1)  # range m, azimuth rad, radial velocity m/s


# ---------------------------------------------------------------------------------------- models


def radar_hx(x) -> np.ndarray:
    """[range, azimuth (rad), radial velocity] of state ``[x, y, vx, vy, ...]`` (RadarBench's convention:
    ``y`` along boresight, azimuth ``atan2(x, y)``)."""
    return trk.measurement_model(np.asarray(x, dtype=float))[0]


def radar_H(x) -> np.ndarray:
    return trk.measurement_model(np.asarray(x, dtype=float))[1]


def radar_residual(a, b) -> np.ndarray:
    y = np.subtract(a, b)
    y[1] = (y[1] + math.pi) % (2 * math.pi) - math.pi
    return y


def cv_F(dt: float, n: int = 4) -> np.ndarray:
    f = np.eye(n)
    f[0, 2] = f[1, 3] = dt
    return f


def ct_fx(x, dt: float) -> np.ndarray:
    """Coordinated turn (:class:`radarbench.tracking.ConstantTurn`), state ``[x, y, vx, vy, omega]``."""
    px, py, vx, vy, w = x
    sw, cw, _, _ = trk._ct_terms(w, dt)
    s, c = math.sin(w * dt), math.cos(w * dt)
    return np.array([px + sw * vx - cw * vy, py + cw * vx + sw * vy, c * vx - s * vy, s * vx + c * vy, w])


def ct_F(x, dt: float) -> np.ndarray:
    px, py, vx, vy, w = x
    sw, cw, dsw, dcw = trk._ct_terms(w, dt)
    s, c = math.sin(w * dt), math.cos(w * dt)
    return np.array(
        [
            [1, 0, sw, -cw, dsw * vx - dcw * vy],
            [0, 1, cw, sw, dcw * vx + dsw * vy],
            [0, 0, c, -s, -dt * s * vx - dt * c * vy],
            [0, 0, s, c, dt * c * vx - dt * s * vy],
            [0, 0, 0, 0, 1.0],
        ]
    )


def model_Q(model, dt: float) -> np.ndarray:
    """The process noise a RadarBench motion model adds in one step (its predict from P = 0)."""
    return model.predict(np.array([0.0, 10.0, 0.0, 1.0, 0.0]), np.zeros((5, 5)), dt)[1]


# ---------------------------------------------------------------------------------------- scenarios


def _radar_path(rng, n, dt, turn=0.0):
    """A target path [x, y, vx, vy] with optional turn segment, and noisy radar measurements."""
    x = np.array([rng.uniform(-15, 15), rng.uniform(20, 40), rng.uniform(-4, 4), rng.uniform(-4, 4), 0.0])
    xs, zs = [], []
    for k in range(n):
        w = turn if (n // 3 <= k < 2 * n // 3) else 0.0
        x[4] = w
        x = ct_fx(x, dt) + np.r_[0, 0, rng.normal(0, 0.05, 2), 0]
        xs.append(x[:4].copy())
        z = radar_hx(x) + rng.normal(0, 1, 3) * np.array(SIGMA_RADAR)
        zs.append(None if rng.random() < 0.08 else z)
    return np.array(xs), zs


def _start(z, n=4, cross=5.0):
    """Start state from a radar measurement, as Tracker._new_track does (position from range and angle,
    velocity along the line of sight from Doppler, the cross-range part 0 +- ``cross``)."""
    r, th, v = z
    u, w = np.array([math.sin(th), math.cos(th)]), np.array([math.cos(th), -math.sin(th)])
    x = np.zeros(n)
    x[:4] = [r * u[0], r * u[1], v * u[0], v * u[1]]
    j = np.column_stack([u, r * w])
    b = np.column_stack([u, w])
    p = np.zeros((n, n))
    p[:2, :2] = j @ np.diag([SIGMA_RADAR[0] ** 2, SIGMA_RADAR[1] ** 2]) @ j.T
    p[2:4, 2:4] = b @ np.diag([SIGMA_RADAR[2] ** 2, cross**2]) @ b.T
    if n == 5:
        p[4, 4] = 0.2**2
    return x, p


def make_scenarios(seed: int, n_steps: int = 200) -> dict:
    """One input set per family, drawn from ``seed``. Plain lists/floats (JSON-ready); ``None`` = no
    measurement in that step."""
    rng = np.random.default_rng(seed)
    dt = float(rng.choice([0.05, 0.1, 1.0 / 30]))
    sc = {"seed": seed, "dt": dt}
    # 1-D CV Kalman filter, position measurements, discrete white noise
    var = float(rng.uniform(0.1, 4.0))
    truth = np.cumsum(np.full(n_steps, rng.uniform(-3, 3) * dt)) + rng.normal(0, 1, n_steps).cumsum() * 0.01
    zs = [None if rng.random() < 0.1 else float(t + rng.normal(0, 0.5)) for t in truth]
    sc["kf1"] = {
        "F": [[1.0, dt], [0.0, 1.0]],
        "H": [[1.0, 0.0]],
        "R": [[0.25]],
        "Q": port.Q_discrete_white_noise(2, dt, var).tolist(),
        "x0": [0.0, 0.0],
        "P0": [[100.0, 0], [0, 10.0]],
        "zs": [None if z is None else [z] for z in zs],
    }
    # 2-D CV, continuous white noise, interleaved ordering
    q = port.Q_continuous_white_noise(2, dt, float(rng.uniform(0.5, 5)), block_size=2, order_by_dim=False)
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    pos = np.cumsum(rng.normal(0, 0.2, (n_steps, 2)), axis=0) + rng.uniform(-10, 10, 2)
    sc["kf2"] = {
        "F": F.tolist(),
        "H": [[1.0, 0, 0, 0], [0, 1.0, 0, 0]],
        "R": [[0.3, 0.05], [0.05, 0.2]],
        "Q": q.tolist(),
        "x0": [float(pos[0, 0]), float(pos[0, 1]), 0.0, 0.0],
        "P0": (np.eye(4) * 5.0).tolist(),
        "zs": [None if rng.random() < 0.1 else (p + rng.normal(0, 0.5, 2)).tolist() for p in pos],
    }
    # EKF and UKF on radar measurements (CV, 4 states)
    _, zr = _radar_path(rng, n_steps, dt)
    zr[0] = zr[0] if zr[0] is not None else radar_hx(np.r_[0.0, 30.0, 0.0, 1.0, 0.0])
    x0, p0 = _start(zr[0])
    q4 = model_Q(trk.ConstantVelocity(float(rng.uniform(0.5, 3))), dt)[:4, :4]
    R = np.diag(np.square(SIGMA_RADAR))
    base = {
        "F": cv_F(dt).tolist(),
        "Q": q4.tolist(),
        "R": R.tolist(),
        "x0": x0.tolist(),
        "P0": p0.tolist(),
        "zs": [None if z is None else np.asarray(z).tolist() for z in zr[1:]],
    }
    sc["ekf"] = dict(base)
    sc["ukf"] = dict(base, alpha=float(rng.choice([1.0, 0.5])), beta=2.0, kappa=float(rng.choice([0.0, -1.0])))
    # IMM: CV + CT EKFs (5 states) on a path with a turn; and a 3-model "adaptive"-like set
    _, zi = _radar_path(rng, n_steps, dt, turn=float(rng.choice([-0.3, 0.3])))
    zi[0] = zi[0] if zi[0] is not None else radar_hx(np.r_[0.0, 30.0, 0.0, 1.0, 0.0])
    x0, p0 = _start(zi[0], n=5)
    sa = float(rng.uniform(1, 3))
    models = [("cv", model_Q(trk.ConstantVelocity(sa), dt)), ("ct", model_Q(trk.ConstantTurn(sa, 0.2), dt))]
    sc["imm2"] = {
        "models": [[m, q.tolist()] for m, q in models],
        "M": [[0.95, 0.05], [0.05, 0.95]],
        "mu0": [0.5, 0.5],
        "R": R.tolist(),
        "x0": x0.tolist(),
        "P0": p0.tolist(),
        "zs": [None if z is None else np.asarray(z).tolist() for z in zi[1:]],
    }
    models3 = [
        ("cv", model_Q(trk.ConstantVelocity(sa / 30), dt)),
        ("cv", model_Q(trk.ConstantVelocity(sa), dt)),
        ("ct", model_Q(trk.ConstantTurn(sa / 3, 0.2), dt)),
    ]
    M3 = np.full((3, 3), 0.025)
    np.fill_diagonal(M3, 0.95)
    sc["imm3"] = dict(sc["imm2"], models=[[m, q.tolist()] for m, q in models3], M=M3.tolist(), mu0=[1 / 3] * 3)
    # g-h and g-h-k filters
    t = np.arange(n_steps) * dt
    ramp = 2.0 + 1.5 * t + rng.normal(0, 0.3, n_steps)
    para = 1.0 + 0.5 * t + 0.4 * t * t + rng.normal(0, 0.3, n_steps)
    g = float(rng.uniform(0.1, 0.9))
    sc["gh"] = {
        "x0": float(ramp[0]),
        "dx0": 0.0,
        "g": g,
        "h": float(port.benedict_bornder_constants(g)[1]),
        "zs": ramp.tolist(),
    }
    sc["ghk"] = dict(
        zip(("g", "h", "k"), map(float, port.optimal_noise_smoothing(g))),
        x0=float(para[0]),
        dx0=0.0,
        ddx0=0.0,
        zs=para.tolist(),
    )
    # Q helpers, gain helpers, log-likelihoods, NEES
    sc["Q"] = [
        [d, float(rng.uniform(0.01, 2)), float(rng.uniform(0.1, 9)), b, o]
        for d in (2, 3, 4)
        for b in (1, 2, 3)
        for o in (True, False)
    ]
    sc["gains"] = {
        "g": rng.uniform(0.05, 0.95, 8).tolist(),
        "n": list(range(12)),
        "theta": rng.uniform(0, 1, 8).tolist(),
    }
    ll = []
    for _ in range(10):
        m = int(rng.integers(1, 5))
        a = rng.normal(0, 1, (m, m))
        ll.append([rng.normal(0, 1, m).tolist(), (a @ a.T + 0.1 * np.eye(m)).tolist()])
    sc["logpdf"] = ll
    xs = rng.normal(0, 1, (20, 4))
    ps = [(lambda a: a @ a.T + 0.5 * np.eye(4))(rng.normal(0, 1, (4, 4))) for _ in range(20)]
    sc["nees"] = {"xs": xs.tolist(), "est": (xs + rng.normal(0, 0.5, (20, 4))).tolist(), "ps": [p.tolist() for p in ps]}
    return sc


# ---------------------------------------------------------------------------------------- running


def filterpy_lib():
    """The live FilterPy as a namespace with the port's names (raises ImportError without FilterPy)."""
    import types

    import filterpy
    from filterpy.common import Q_continuous_white_noise, Q_discrete_white_noise
    from filterpy.gh import (
        GHFilter,
        GHKFilter,
        benedict_bornder_constants,
        critical_damping_parameters,
        least_squares_parameters,
        optimal_noise_smoothing,
    )
    from filterpy.kalman import (
        ExtendedKalmanFilter,
        IMMEstimator,
        KalmanFilter,
        MerweScaledSigmaPoints,
        UnscentedKalmanFilter,
    )
    from filterpy.stats import NEES, logpdf

    return types.SimpleNamespace(
        __name__="filterpy",
        version=filterpy.__version__,
        KalmanFilter=KalmanFilter,
        ExtendedKalmanFilter=ExtendedKalmanFilter,
        UnscentedKalmanFilter=UnscentedKalmanFilter,
        MerweScaledSigmaPoints=MerweScaledSigmaPoints,
        IMMEstimator=IMMEstimator,
        GHFilter=GHFilter,
        GHKFilter=GHKFilter,
        Q_discrete_white_noise=Q_discrete_white_noise,
        Q_continuous_white_noise=Q_continuous_white_noise,
        optimal_noise_smoothing=optimal_noise_smoothing,
        least_squares_parameters=least_squares_parameters,
        critical_damping_parameters=critical_damping_parameters,
        benedict_bornder_constants=benedict_bornder_constants,
        logpdf=logpdf,
        NEES=NEES,
    )


def reference_available() -> bool:
    try:
        filterpy_lib()
        return True
    except ImportError:
        return False


def _ekf(lib, n, dz, hj=radar_H, hx=radar_hx, residual=radar_residual, fx=None, FJ=None):
    """An EKF of ``lib`` with default measurement functions (so ``IMMEstimator.update(z)`` works) and,
    for a turning model, a non-linear predict: the port's ``fx``/``FJacobian`` attributes, or for FilterPy
    the ``predict_x`` override its documentation describes."""
    base = lib.ExtendedKalmanFilter

    class EKF(base):
        def update(self, z, HJacobian=hj, Hx=hx, R=None, args=(), hx_args=(), residual=residual):
            return base.update(self, z, HJacobian, Hx, R=R, args=args, hx_args=hx_args, residual=residual)

        if lib is not port:

            def predict_x(self, u=0):
                if fx is not None:
                    self.F = FJ(self.x)
                    self.x = fx(self.x)
                    return
                base.predict_x(self, 0 if u is None else u)

    f = EKF(n, dz)
    if lib is port and fx is not None:
        f.fx, f.FJacobian = fx, FJ
    return f


def _arr(v):
    return None if v is None else np.asarray(v, dtype=float)


def _steps(f, zs, out, extra=()):
    for z in zs:
        f.predict()
        out["x_prior"].append(np.array(f.x, float).ravel())
        out["P_prior"].append(np.array(f.P, float))
        f.update(_arr(z))
        out["x_post"].append(np.array(f.x, float).ravel())
        out["P_post"].append(np.array(f.P, float))
        if z is not None:
            out["S"].append(np.array(f.S, float))
            out["K"].append(np.array(f.K, float))
            out["loglik"].append(float(f.log_likelihood))
        for name, get in extra:
            out[name].append(get(f))


def run(sc: dict, lib, families=None) -> dict:
    """Run every family of scenario ``sc`` with ``lib`` (:mod:`radarbench.filters_filterpy` or
    :func:`filterpy_lib`); returns ``{"family/output": array}`` (every step stacked)."""
    fams = families or [
        k for k in ("kf1", "kf2", "ekf", "ukf", "imm2", "imm3", "gh", "ghk", "Q", "gains", "logpdf", "nees") if k in sc
    ]
    res = {}
    dt = sc["dt"]

    def collect(prefix, out):
        for k, v in out.items():
            res[f"{prefix}/{k}"] = np.array(v, dtype=float)

    for fam in fams:
        d = sc[fam]
        keys = ("x_prior", "P_prior", "x_post", "P_post", "S", "K", "loglik")
        if fam in ("kf1", "kf2"):
            n, m = np.shape(d["F"])[0], np.shape(d["H"])[0]
            f = lib.KalmanFilter(n, m)
            f.x, f.P = np.array(d["x0"], float), np.array(d["P0"], float)
            f.F, f.H, f.R, f.Q = (np.array(d[k], float) for k in ("F", "H", "R", "Q"))
            out = {k: [] for k in keys}
            _steps(f, d["zs"], out)
            collect(fam, out)
        elif fam == "ekf":
            f = _ekf(lib, 4, 3)
            f.x, f.P = np.array(d["x0"], float), np.array(d["P0"], float)
            f.F, f.R, f.Q = (np.array(d[k], float) for k in ("F", "R", "Q"))
            out = {k: [] for k in keys}
            _steps(f, d["zs"], out)
            collect(fam, out)
        elif fam == "ukf":
            F = np.array(d["F"], float)
            pts = lib.MerweScaledSigmaPoints(4, d["alpha"], d["beta"], d["kappa"])
            f = lib.UnscentedKalmanFilter(
                4, 3, dt, hx=radar_hx, fx=lambda x, _dt, F=F: F @ x, points=pts, residual_z=radar_residual
            )
            f.x, f.P = np.array(d["x0"], float), np.array(d["P0"], float)
            f.R, f.Q = np.array(d["R"], float), np.array(d["Q"], float)
            out = {k: [] for k in keys}
            _steps(f, d["zs"], out)
            collect(fam, out)
        elif fam in ("imm2", "imm3"):
            filters = []
            for kind, q in d["models"]:
                if kind == "cv":
                    f = _ekf(lib, 5, 3)
                    f.F = cv_F(dt, 5)
                else:
                    f = _ekf(lib, 5, 3, fx=lambda x: ct_fx(x, dt), FJ=lambda x: ct_F(x, dt))
                f.x, f.P = np.array(d["x0"], float), np.array(d["P0"], float)
                f.Q, f.R = np.array(q, float), np.array(d["R"], float)
                filters.append(f)
            imm = lib.IMMEstimator(filters, np.array(d["mu0"], float), np.array(d["M"], float))
            out = {k: [] for k in ("x_prior", "P_prior", "x_post", "P_post", "mu", "xs", "Ps")}
            for z in d["zs"]:
                imm.predict()
                out["x_prior"].append(imm.x.copy())
                out["P_prior"].append(imm.P.copy())
                imm.update(_arr(z)) if z is not None else None
                out["x_post"].append(imm.x.copy())
                out["P_post"].append(imm.P.copy())
                out["mu"].append(np.array(imm.mu, float))
                out["xs"].append(np.concatenate([f.x for f in filters]))
                out["Ps"].append(np.vstack([f.P for f in filters]))
            collect(fam, out)
        elif fam == "gh":
            f = lib.GHFilter(d["x0"], d["dx0"], dt, d["g"], d["h"])
            res["gh/xdx"] = np.array([f.update(z) for z in d["zs"]], float)
        elif fam == "ghk":
            f = lib.GHKFilter(d["x0"], d["dx0"], d["ddx0"], dt, d["g"], d["h"], d["k"])
            res["ghk/xdx"] = np.array([f.update(z) for z in d["zs"]], float)
        elif fam == "Q":
            for i, (dim, ddt, var, b, o) in enumerate(d):
                res[f"Q/disc{i}"] = np.asarray(lib.Q_discrete_white_noise(dim, ddt, var, b, o), float)
                res[f"Q/cont{i}"] = np.asarray(lib.Q_continuous_white_noise(dim, ddt, var, b, o), float)
        elif fam == "gains":
            res["gains/ons"] = np.array([lib.optimal_noise_smoothing(g) for g in d["g"]], float)
            res["gains/bb"] = np.array([lib.benedict_bornder_constants(g) for g in d["g"]], float)
            res["gains/bbc"] = np.array([lib.benedict_bornder_constants(g, True) for g in d["g"]], float)
            res["gains/ls"] = np.array([lib.least_squares_parameters(n) for n in d["n"]], float)
            res["gains/cd2"] = np.array([lib.critical_damping_parameters(t) for t in d["theta"]], float)
            res["gains/cd3"] = np.array([lib.critical_damping_parameters(t, 3) for t in d["theta"]], float)
        elif fam == "logpdf":
            res["logpdf/ll"] = np.array([lib.logpdf(np.array(y), cov=np.array(c)) for y, c in d], float)
        elif fam == "nees":
            res["nees/nees"] = np.array(
                lib.NEES(np.array(d["xs"]), np.array(d["est"]), [np.array(p) for p in d["ps"]]), float
            ).ravel()
    return res


# ---------------------------------------------------------------------------------------- comparing


def _kind(key: str) -> str:
    name = key.split("/")[1]
    fam = key.split("/")[0]
    if fam == "Q":
        return "Q"
    if fam in ("gh", "ghk", "gains"):
        return "gh"
    if name in ("loglik", "ll", "nees"):
        return "loglik"
    if name == "mu":
        return "mu"
    if name.startswith("P") or name in ("S", "K"):
        return "cov"
    return "state"


def difference(a, b, kind: str) -> float:
    """The bar's error measure, worst step: states ``max|d| / max(1, max|ref|)`` per step; covariances
    (and S, K) ``max|d| / max|ref|`` per step; log-likelihoods ``|d| / max(1, |ref|)``; mode
    probabilities ``max|d|``; g-h outputs, gains and Q ``max|d| / max|ref|`` over the whole output."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    if kind in ("gh", "Q"):
        den = np.max(np.abs(b))
        return float(np.max(np.abs(a - b)) / den) if den > 0 else float(np.max(np.abs(a - b)))
    if kind == "mu":
        return float(np.max(np.abs(a - b)))
    if kind == "loglik":
        return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))
    a2, b2 = a.reshape(len(a), -1), b.reshape(len(b), -1)
    d = np.max(np.abs(a2 - b2), axis=1)
    s = np.max(np.abs(b2), axis=1)
    s = np.maximum(1.0, s) if kind == "state" else np.where(s > 0, s, 1.0)
    return float(np.max(d / s))


def compare(port_out: dict, ref_out: dict, portable: bool = False) -> dict:
    """``{key: (difference, tolerance, ok)}`` for every output both sides have."""
    tol = PORTABLE_TOL if portable else TOL
    res = {}
    for key, rv in ref_out.items():
        if key not in port_out:
            res[key] = (float("inf"), 0.0, False)
            continue
        k = _kind(key)
        d = difference(port_out[key], rv, k)
        res[key] = (d, tol[k], bool(d <= tol[k]))
    return res


def lockstep(seed: int, n_steps: int = 200) -> dict:
    """Port against live FilterPy on fresh scenarios: ``{"mismatches", "checked", "results"}``."""
    sc = make_scenarios(seed, n_steps)
    res = compare(run(sc, port), run(sc, filterpy_lib()))
    return {"mismatches": [k for k, v in res.items() if not v[2]], "checked": len(res), "results": res}


# ------------------------------------------------------------------------- RadarBench's own filters


def _det(z):
    from radarbench.detection import Detection

    return Detection(float(z[0]), float(z[2]), math.degrees(z[1]), 20.0, 1.0, 0, 0)


def ours_vs_filterpy(sc: dict, lib=None) -> dict:
    """RadarBench's own filters against ``lib`` (default: live FilterPy) on the inputs of ``sc``.

    * ``ekf``: ``Tracker(second_order=False, iterations=1, motion="cv")`` filter steps (predict, Joseph
      update) against ``ExtendedKalmanFilter`` with the same F, Q (the Tracker's 5x5), R, start and an
      angle-wrapping residual; likelihood against FilterPy's.
    * ``imm``: ``Tracker(motion="imm", second_order=False, iterations=1)`` against ``IMMEstimator`` of a
      CV and a CT EKF with the Tracker's own Q matrices: per-model states and covariances, mode
      probabilities, combined posterior. The combined *prior* differs by design (RadarBench weights it
      with the predicted probabilities ``cbar``, FilterPy with the previous ``mu``): reported as
      ``imm/x_prior_design``, not compared.
    * ``alphabeta``: ``AlphaBetaFilter(alpha, beta)`` against ``GHFilter(z0, 0, dt, alpha, beta)``.
    * ``cv_q``: ``tracking._cv_q(dt, sigma_a)`` against ``Q_continuous_white_noise(2, dt, sigma_a**2 dt)``.
    * ``nees``: ``tracking.nees`` against ``stats.NEES``.

    Returns ``{"ours": {...}, "ref": {...}}`` with the same keys (compare with :func:`compare`).
    """
    lib = filterpy_lib() if lib is None else lib
    dt = sc["dt"]
    ours, ref = {}, {}
    zs = sc["ekf"]["zs"]
    r_std, a_std, v_std = SIGMA_RADAR
    kw = dict(
        range_std=r_std,
        angle_std_deg=math.degrees(a_std),
        velocity_std=v_std,
        second_order=False,
        iterations=1,
        confirm_hits=1,
        cross_velocity_std=3.0,
    )
    i0 = next(i for i, z in enumerate(zs) if z is not None)  # start from the first measurement
    first, rest = np.array(zs[i0], float), zs[i0 + 1 :]
    for fam, motion in (("ekf", "cv"), ("imm", "imm")):
        sa = 2.0
        t = trk.Tracker(sigma_a=sa, motion=motion, **kw)
        tr = t._new_track(_det(first), 0.0)
        R = np.diag(np.square(SIGMA_RADAR))
        if fam == "ekf":
            f = _ekf(lib, 5, 3)
            f.x, f.P = tr._xs[0].copy(), tr._ps[0].copy()
            f.F, f.Q, f.R = cv_F(dt, 5), model_Q(t.imm.models[0], dt), R
            o = {k: [] for k in ("x_prior", "P_prior", "x_post", "P_post", "loglik")}
            r = {k: [] for k in o}
            for k, z in enumerate(rest):
                t._predict(tr, dt)
                f.predict()
                o["x_prior"].append(tr._xs[0].copy())
                o["P_prior"].append(tr._ps[0].copy())
                r["x_prior"].append(f.x.copy())
                r["P_prior"].append(f.P.copy())
                if z is not None:
                    det = _det(z)
                    y, h, s = t._innov("xy", tr._xs[0], tr._ps[0], det, ("r", "a", "v"))
                    # log of the likelihood the Tracker uses (tracking._gauss), without its underflow to 0
                    o["loglik"].append(
                        -0.5 * float(y @ np.linalg.solve(s, y)) - 0.5 * math.log(np.linalg.det(2 * math.pi * s))
                    )
                    t._update_track(tr, [(1.0, det, ("r", "a", "v"))])
                    f.update(np.asarray(z, float))
                    r["loglik"].append(f.log_likelihood)
                o["x_post"].append(tr._xs[0].copy())
                o["P_post"].append(tr._ps[0].copy())
                r["x_post"].append(f.x.copy())
                r["P_post"].append(f.P.copy())
        else:
            # without misses: on a missed frame RadarBench keeps the predicted mode probabilities cbar
            # (Bar-Shalom: no measurement, no re-weighting); FilterPy's IMMEstimator has no missed-frame
            # step (skipping update keeps the previous posterior mu). A documented difference.
            rest = [z for z in rest if z is not None]
            filters = []
            for m in t.imm.models:
                if m.name == "CV":
                    f = _ekf(lib, 5, 3)
                    f.F = cv_F(dt, 5)
                else:
                    f = _ekf(lib, 5, 3, fx=lambda x: ct_fx(x, dt), FJ=lambda x: ct_F(x, dt))
                f.x, f.P, f.Q, f.R = tr._xs[0].copy(), tr._ps[0].copy(), model_Q(m, dt), R
                filters.append(f)
            imm = lib.IMMEstimator(filters, tr.model_probs.copy(), t.imm.transition.copy())
            o = {k: [] for k in ("xs", "Ps", "mu", "x_post", "P_post", "x_prior_design")}
            r = {k: [] for k in o}
            for z in rest:
                t._predict(tr, dt)
                imm.predict()
                o["x_prior_design"].append(tr.filter_state.copy())
                r["x_prior_design"].append(imm.x.copy())
                if z is not None:
                    t._update_track(tr, [(1.0, _det(z), ("r", "a", "v"))])
                    imm.update(np.asarray(z, float))
                    if min(f.log_likelihood for f in filters) < math.log(sys.float_info.min):
                        # A model's likelihood underflowed: FilterPy floors it at the smallest float
                        # (2.2e-308), RadarBench's _gauss lets it be 0. Both say "this model is
                        # impossible" but the probabilities then differ; equivalence is claimed only
                        # while every likelihood is representable, so the comparison stops here.
                        ours["imm/underflow_at"] = ref["imm/underflow_at"] = np.array([len(o["mu"])], float)
                        break
                    o["mu"].append(tr.model_probs.copy())
                    r["mu"].append(imm.mu.copy())
                    o["x_post"].append(tr.filter_state.copy())
                    o["P_post"].append(tr.filter_cov.copy())
                    r["x_post"].append(imm.x.copy())
                    r["P_post"].append(imm.P.copy())
                o["xs"].append(np.concatenate(tr._xs))
                o["Ps"].append(np.vstack(tr._ps))
                r["xs"].append(np.concatenate([f.x for f in filters]))
                r["Ps"].append(np.vstack([f.P for f in filters]))
        for k in o:
            ours[f"{fam}/{k}"] = np.array(o[k], float)
            ref[f"{fam}/{k}"] = np.array(r[k], float)
    # alpha-beta
    d = sc["gh"]
    ab = trk.AlphaBetaFilter(d["g"], d["h"])
    ab.update(d["zs"][0], 0.0)
    gh = lib.GHFilter(d["zs"][0], 0.0, dt, d["g"], d["h"])
    ours["alphabeta/xdx"] = np.array([ab.update(z, (k + 1) * dt) for k, z in enumerate(d["zs"][1:])], float)
    ref["alphabeta/xdx"] = np.array([gh.update(z) for z in d["zs"][1:]], float)
    # process noise, NEES
    for i, sa in enumerate((0.3, 2.0, 7.5)):
        ours[f"cv_q/q{i}"] = trk._cv_q(dt, sa)
        ref[f"cv_q/q{i}"] = np.asarray(lib.Q_continuous_white_noise(2, dt, sa**2 * dt), float)
    n = sc["nees"]
    tracks = [trk.Track(0, np.array(e, float), np.array(p, float)) for e, p in zip(n["est"], n["ps"])]
    ours["nees/nees"] = np.array([trk.nees(tt, x) for tt, x in zip(tracks, n["xs"])], float)
    ref["nees/nees"] = np.array(
        lib.NEES(np.array(n["xs"]), np.array(n["est"]), [np.array(p) for p in n["ps"]]), float
    ).ravel()
    return {"ours": ours, "ref": ref}


def compare_ours(out: dict, portable: bool = False) -> dict:
    """:func:`compare` for :func:`ours_vs_filterpy`, without the by-design ``x_prior_design`` key, and
    with the alpha-beta check at the state tolerance (its time step is ``t_k - t_(k-1)``, rounded
    differently from FilterPy's fixed ``dt``) and ``_cv_q`` at the g-h tolerance (the same products in
    another order)."""
    tol = PORTABLE_TOL if portable else TOL
    res = {}
    for key, rv in out["ref"].items():
        if key.endswith("x_prior_design") or key.endswith("underflow_at"):
            continue
        kind = _kind(key)
        if key.startswith("alphabeta"):
            kind = "state"
        elif key.startswith("cv_q"):
            kind = "gh"
        d = difference(out["ours"][key], rv, kind)
        res[key] = (d, tol[kind], bool(d <= tol[kind]))
    return res


# ---------------------------------------------------------------------------------------- golden file


def to_json(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: to_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_json(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def load_golden(path=GOLDEN_PATH) -> dict:
    return json.loads(Path(path).read_text())
