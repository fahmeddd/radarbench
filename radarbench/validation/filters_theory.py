"""Theory checks for the single-target filters, in simulation (``tests/evidence/filters_filterpy/bar.json``, section 2).

* :func:`kalata_check`: a Kalman filter for the discretised white-noise-acceleration model settles to
  fixed gains ``[alpha, beta / T]``; Kalata's tracking index predicts them in closed form
  (Bar-Shalom, Li and Kirubarajan 2001, sec. 6.5).
* :func:`kf_consistency`: is the filter's own uncertainty honest? Over many Monte Carlo runs the
  average NEES (the squared error in units of the filter's covariance) and NIS (the squared
  measurement miss in units of its predicted spread) must fall inside chi-square bounds (sec. 5.4).
* :func:`radar_consistency`: the same for the non-linear filters on radar measurements (reported).
* :func:`imm_switching`: does an IMM's model probability move to the turning model when the target
  turns, and back when it flies straight again?

Everything is seeded; each function returns plain numbers so tests and docs can quote them.
"""

from __future__ import annotations

import math

import numpy as np

from .. import filters_filterpy as port
from .. import tracking as trk
from .filters_ports import SIGMA_RADAR, _ekf, _start, ct_F, ct_fx, cv_F, model_Q, radar_hx, radar_residual

# ---------------------------------------------------------------------------------------- alpha-beta


def steady_state_gains(lam: float, T: float, sigma_w: float = 1.0, max_iter: int = 200000) -> tuple[float, float]:
    """Run the ported KalmanFilter (F = [[1, T], [0, 1]], H = [1, 0], R = sigma_w^2,
    Q = Q_discrete_white_noise(2, T, sigma_v^2) with sigma_v = lam sigma_w / T^2) until its gain stops
    changing; return ``(alpha, beta) = (K[0], K[1] T)``."""
    sigma_v = lam * sigma_w / T**2
    f = port.KalmanFilter(2, 1)
    f.F = np.array([[1.0, T], [0.0, 1.0]])
    f.H = np.array([[1.0, 0.0]])
    f.R = np.array([[sigma_w**2]])
    f.Q = port.Q_discrete_white_noise(2, T, sigma_v**2)
    f.P = np.eye(2) * 1e3
    k_old = np.zeros(2)
    for _ in range(max_iter):
        f.predict()
        f.update(np.array([0.0]))
        k = f.K[:, 0].copy()
        if np.all(np.abs(k - k_old) <= 4 * np.finfo(float).eps * np.abs(k)):  # settled to the last bits
            break
        k_old = k
    return float(k[0]), float(k[1] * T)


def kalata_check(lams=(0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100), Ts=(0.1, 1.0)) -> list[dict]:
    """Steady-state Kalman gains against Kalata's closed form, and Kalata's beta(alpha) relation (the
    default beta of :class:`radarbench.tracking.AlphaBetaFilter`)."""
    rows = []
    for T in Ts:
        for lam in lams:
            a, b = steady_state_gains(lam, T)
            ac, bc = port.kalata_gains(lam)
            b_rel = 2 * (2 - a) - 4 * math.sqrt(1 - a)
            rows.append(
                {
                    "T": T,
                    "lambda": lam,
                    "alpha_kf": a,
                    "beta_kf": b,
                    "alpha_closed": ac,
                    "beta_closed": bc,
                    "alpha_rel_err": abs(a - ac) / ac,
                    "beta_rel_err": abs(b - bc) / bc,
                    "kalata_relation_rel_err": abs(b - b_rel) / b,
                    "alphabeta_default_beta_rel_err": abs(trk.AlphaBetaFilter(a).beta - b) / b,
                }
            )
    return rows


def gh_equals_steady_state_kf(lam: float = 0.5, T: float = 0.1, n: int = 500, seed: int = 0) -> float:
    """Largest relative difference between the ported GHFilter with Kalata's gains and a Kalman filter
    started at its steady state, on a 500-step noisy ramp."""
    a, b = port.kalata_gains(lam)
    sigma_v = lam / T**2
    f = port.KalmanFilter(2, 1)
    f.F, f.H, f.R = np.array([[1.0, T], [0.0, 1.0]]), np.array([[1.0, 0.0]]), np.array([[1.0]])
    f.Q = port.Q_discrete_white_noise(2, T, sigma_v**2)
    f.P = np.eye(2) * 1e3
    for _ in range(5000):  # settle P (no data: x stays 0)
        f.predict()
        f.update(np.array([0.0]))
    rng = np.random.default_rng(seed)
    z = 3.0 + 2.0 * np.arange(n) * T + rng.normal(0, 1, n)
    f.x = np.array([z[0], 0.0])
    gh = port.GHFilter(z[0], 0.0, T, a, b)
    worst = 0.0
    for zk in z[1:]:
        f.predict()
        f.update(np.array([zk]))
        x, dx = gh.update(zk)
        worst = max(worst, abs(x - f.x[0]) / max(1.0, abs(f.x[0])), abs(dx - f.x[1]) / max(1.0, abs(f.x[1])))
    return worst


def ghk_steady_state(lams=(0.1, 1.0, 10.0), T: float = 0.1) -> list[dict]:
    """Reported only: steady-state gains of the 3-state (Wiener-process acceleration) Kalman filter,
    as FilterPy's g-h-k constants (``g = K0``, ``h = K1 T``, ``k = K2 T^2 / 2``)."""
    out = []
    for lam in lams:
        sigma_v = lam / T**2
        f = port.KalmanFilter(3, 1)
        f.F = np.array([[1.0, T, T * T / 2], [0.0, 1.0, T], [0.0, 0.0, 1.0]])
        f.H, f.R = np.array([[1.0, 0.0, 0.0]]), np.array([[1.0]])
        f.Q = port.Q_discrete_white_noise(3, T, (sigma_v / T) ** 2)
        f.P = np.eye(3) * 1e3
        for _ in range(20000):
            f.predict()
            f.update(np.array([0.0]))
        g, h, k = f.K[0, 0], f.K[1, 0] * T, f.K[2, 0] * T * T / 2
        out.append(
            {"lambda": lam, "g": g, "h": h, "k": k, "h_from_kalata_relation": 2 * (2 - g) - 4 * math.sqrt(1 - g)}
        )
    return out


# ---------------------------------------------------------------------------------------- consistency


def _fractions(values, lo, hi):
    v = np.asarray(values)
    return float(np.mean((v >= lo) & (v <= hi)))


def kf_consistency(n_runs: int = 100, n_steps: int = 100, seed: int = 0, q_scale: float = 1.0) -> dict:
    """ANEES / ANIS of the ported KalmanFilter on the 2-D constant-velocity model it assumes (the bar's
    set-up). ``q_scale`` < 1 makes the filter overconfident (the power check)."""
    T, sa, sz = 0.1, 2.0, 0.5
    F1 = np.array([[1.0, T], [0.0, 1.0]])
    F = port.block_diag(F1, F1)
    Q = port.Q_discrete_white_noise(2, T, sa**2, block_size=2)
    G = np.array([T * T / 2, T])
    H = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0]])
    R = np.eye(2) * sz**2
    P0 = np.diag([25.0, 4.0, 25.0, 4.0])
    m0 = np.array([0.0, 3.0, 50.0, -2.0])
    rng = np.random.default_rng(seed)
    nees = np.zeros((n_runs, n_steps))
    nis = np.zeros((n_runs, n_steps))
    for r in range(n_runs):
        x = m0 + rng.multivariate_normal(np.zeros(4), P0)
        f = port.KalmanFilter(4, 2)
        f.F, f.H, f.R, f.Q, f.x, f.P = F, H, R, Q * q_scale, m0.copy(), P0.copy()
        for k in range(n_steps):
            x = F @ x + np.r_[G * rng.normal(0, sa), G * rng.normal(0, sa)]
            z = H @ x + rng.normal(0, sz, 2)
            f.predict()
            f.update(z)
            e = x - f.x
            nees[r, k] = e @ np.linalg.solve(f.P, e)
            nis[r, k] = f.y @ np.linalg.solve(f.S, f.y)
    lo4, hi4 = trk.chi2_interval(4, n_runs)
    lo2, hi2 = trk.chi2_interval(2, n_runs)
    an, ai = nees.mean(axis=0), nis.mean(axis=0)
    return {
        "runs": n_runs,
        "steps": n_steps,
        "anees": an.tolist(),
        "anis": ai.tolist(),
        "nees_bounds": (lo4, hi4),
        "nis_bounds": (lo2, hi2),
        "nees_inside": _fractions(an, lo4, hi4),
        "nis_inside": _fractions(ai, lo2, hi2),
        "anees_mean": float(an.mean()),
        "anis_mean": float(ai.mean()),
    }


def _radar_truth(rng, n_steps, T, sa):
    """A crossing target with continuous white-noise acceleration (RadarBench's _cv_q)."""
    x = np.array([-12.0, 30.0, 4.0, -1.0]) + np.r_[rng.normal(0, 1, 2), rng.normal(0, 1, 2)]
    q = trk._cv_q(T, sa)
    L = np.linalg.cholesky(q)
    xs, zs = [], []
    F = cv_F(T)
    for _ in range(n_steps):
        x = F @ x
        x[[0, 2]] += L @ rng.normal(0, 1, 2)
        x[[1, 3]] += L @ rng.normal(0, 1, 2)
        xs.append(x.copy())
        zs.append(radar_hx(x) + rng.normal(0, 1, 3) * np.array(SIGMA_RADAR))
    return np.array(xs), zs


def radar_consistency(n_runs: int = 100, n_steps: int = 100, seed: int = 0, cross: float = 5.0) -> dict:
    """Reported only: ANEES (dof 4) / ANIS (dof 3) of the ported EKF and UKF and of RadarBench's Tracker
    filter (cv, second-order, iterated) on a crossing target measured in range, azimuth and radial
    velocity (0.1 m, 1 deg, 0.1 m/s), process noise _cv_q(T, 2) for truth and filters."""
    T, sa = 0.1, 2.0
    R = np.diag(np.square(SIGMA_RADAR))
    Q4 = model_Q(trk.ConstantVelocity(sa), T)[:4, :4]
    rng = np.random.default_rng(seed)
    names = ("filterpy_ekf", "filterpy_ukf", "radarbench_ekf")
    nees = {k: np.zeros((n_runs, n_steps)) for k in names}
    nis = {k: np.zeros((n_runs, n_steps)) for k in names}
    for r in range(n_runs):
        xs, zs = _radar_truth(rng, n_steps + 1, T, sa)
        x0, p0 = _start(zs[0], 4, cross)
        ekf = _ekf(port, 4, 3)
        ekf.F, ekf.Q, ekf.R, ekf.x, ekf.P = cv_F(T), Q4, R, x0.copy(), p0.copy()
        F = cv_F(T)
        ukf = port.UnscentedKalmanFilter(
            4,
            3,
            T,
            hx=radar_hx,
            fx=lambda x, _dt, F=F: F @ x,
            points=port.MerweScaledSigmaPoints(4, 1.0, 2.0, 0.0),
            residual_z=radar_residual,
        )
        ukf.Q, ukf.R, ukf.x, ukf.P = Q4, R, x0.copy(), p0.copy()
        tk = trk.Tracker(
            sigma_a=sa,
            range_std=SIGMA_RADAR[0],
            angle_std_deg=math.degrees(SIGMA_RADAR[1]),
            velocity_std=SIGMA_RADAR[2],
            cross_velocity_std=cross,
            confirm_hits=1,
        )
        from .filters_ports import _det

        tr = tk._new_track(_det(zs[0]), 0.0)
        for k in range(n_steps):
            z, x = zs[k + 1], xs[k + 1]
            for name, f in (("filterpy_ekf", ekf), ("filterpy_ukf", ukf)):
                f.predict()
                f.update(z)
                e = x - f.x
                nees[name][r, k] = e @ np.linalg.solve(f.P, e)
                nis[name][r, k] = f.y @ np.linalg.solve(f.S, f.y)
            tk._predict(tr, T)
            det = _det(z)
            y, _, s = tk._innov("xy", tr._xs[0], tr._ps[0], det, ("r", "a", "v"))
            tk._update_track(tr, [(1.0, det, ("r", "a", "v"))])
            e = x - tr.state
            nees["radarbench_ekf"][r, k] = e @ np.linalg.solve(tr.cov, e)
            nis["radarbench_ekf"][r, k] = y @ np.linalg.solve(s, y)
    lo4, hi4 = trk.chi2_interval(4, n_runs)
    lo3, hi3 = trk.chi2_interval(3, n_runs)
    out = {"runs": n_runs, "steps": n_steps, "nees_bounds": (lo4, hi4), "nis_bounds": (lo3, hi3)}
    for k in names:
        an, ai = nees[k].mean(axis=0), nis[k].mean(axis=0)
        out[k] = {
            "nees_inside": _fractions(an, lo4, hi4),
            "nis_inside": _fractions(ai, lo3, hi3),
            "anees_median": float(np.median(an)),
            "anis_median": float(np.median(ai)),
            "anees_first10": float(an[:10].mean()),
            "anees_last50": float(an[50:].mean()),
        }
    return out


# ---------------------------------------------------------------------------------------- IMM

IMM_SCENARIO = {
    "T": 0.1,
    "speed": 5.0,
    "start": (-25.0, 40.0),
    "straight1": 10.0,
    "turn": 6.0,
    "omega": 0.3,
    "straight2": 10.0,
}


def _imm_truth():
    s = IMM_SCENARIO
    T = s["T"]
    x = np.array([s["start"][0], s["start"][1], s["speed"], 0.0, 0.0])
    n1, n2, n3 = (round(s[k] / T) for k in ("straight1", "turn", "straight2"))
    xs = []
    for k in range(n1 + n2 + n3):
        x[4] = s["omega"] if n1 <= k < n1 + n2 else 0.0
        x = ct_fx(x, T)
        xs.append(x.copy())
    return np.array(xs), (n1, n2, n3)


def imm_switching(n_runs: int = 50, seed: int = 0, sigma_cv: float | None = None) -> dict:
    """Averaged model probabilities of the ported IMMEstimator (CV + CT EKF) and of RadarBench's
    ``Tracker(motion="imm")`` through straight - turn - straight, and the bar's three numbers each.

    ``sigma_cv`` (exploratory, not the bar): a quieter straight model (its sigma_a, m/s^2) in both IMMs."""
    s = IMM_SCENARIO
    T = s["T"]
    truth, (n1, n2, n3) = _imm_truth()
    n = len(truth)
    rng = np.random.default_rng(seed)
    R = np.diag(np.square(SIGMA_RADAR))
    sa, sw = 2.0, 0.2
    p_ct = {"filterpy_imm": np.zeros((n_runs, n - 1)), "radarbench_imm": np.zeros((n_runs, n - 1))}
    from .filters_ports import _det

    for r in range(n_runs):
        zs = [radar_hx(x) + rng.normal(0, 1, 3) * np.array(SIGMA_RADAR) for x in truth]
        x0, p0 = _start(zs[0], 5, 15.0)
        cv = _ekf(port, 5, 3)
        cv.F, cv.Q = cv_F(T, 5), model_Q(trk.ConstantVelocity(sa if sigma_cv is None else sigma_cv), T)
        ct = _ekf(port, 5, 3, fx=lambda x: ct_fx(x, T), FJ=lambda x: ct_F(x, T))
        ct.Q = model_Q(trk.ConstantTurn(sa, sw), T)
        for f in (cv, ct):
            f.x, f.P, f.R = x0.copy(), p0.copy(), R
        imm = port.IMMEstimator([cv, ct], np.array([0.5, 0.5]), np.array([[0.95, 0.05], [0.05, 0.95]]))
        motion = "imm" if sigma_cv is None else trk.IMM([trk.ConstantVelocity(sigma_cv), trk.ConstantTurn(sa, sw)])
        tk = trk.Tracker(
            sigma_a=sa,
            turn_rate_std=sw,
            motion=motion,
            range_std=SIGMA_RADAR[0],
            angle_std_deg=math.degrees(SIGMA_RADAR[1]),
            velocity_std=SIGMA_RADAR[2],
            confirm_hits=1,
        )
        tr = tk._new_track(_det(zs[0]), 0.0)
        for k in range(1, n):
            imm.predict()
            imm.update(zs[k])
            p_ct["filterpy_imm"][r, k - 1] = imm.mu[1]
            tk._predict(tr, T)
            tk._update_track(tr, [(1.0, _det(zs[k]), ("r", "a", "v"))])
            p_ct["radarbench_imm"][r, k - 1] = tr.model_probs[1]
    t = np.arange(1, n) * T
    t_turn, t_back = n1 * T, (n1 + n2) * T
    out = {"runs": n_runs, "t": t.tolist()}
    for name, p in p_ct.items():
        m = p.mean(axis=0)
        above = np.nonzero((t >= t_turn) & (m > 0.5))[0]
        switch = float(t[above[0]] - t_turn) if len(above) else float("inf")
        turn = (t >= t_turn + 2) & (t < t_back)
        leg1 = (t >= 2) & (t < t_turn)
        leg2 = t >= t_back + 2
        out[name] = {
            "mean_p_ct": m.tolist(),
            "switch_time_s": switch,
            "turn_p_ct": float(m[turn].mean()),
            "leg1_p_cv": float(1 - m[leg1].mean()),
            "leg2_p_cv": float(1 - m[leg2].mean()),
        }
    return out
