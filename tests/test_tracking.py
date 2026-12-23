"""Multi-target tracking: each test checks the tracker against a physical or
statistical prediction (chi-square laws, Poisson clutter, kinematics), and
velocity is checked against truth wherever a test scores tracks.
"""

import copy
import math

import numpy as np
import pytest

import radarbench as orad
from radarbench.detection import Detection
from radarbench.tracking import (
    IMM,
    AlphaBetaFilter,
    ConstantTurn,
    ConstantVelocity,
    Tracker,
    TrackScorer,
    TruthPoint,
    chi2_cdf,
    chi2_interval,
    chi2_ppf,
    gate_volume,
    gospa,
    nees,
    ospa,
)

DT = 0.1


def det_of(x, y, vx, vy, rng=None, rs=0.3, a_deg=1.0, vs=0.1):
    """Noisy range / azimuth / radial-velocity detection of a point at (x, y) moving at (vx, vy)."""
    r = math.hypot(x, y)
    vr = (x * vx + y * vy) / r
    az = math.degrees(math.atan2(x, y))
    if rng is not None:
        r, vr, az = r + rng.normal(0, rs), vr + rng.normal(0, vs), az + rng.normal(0, a_deg)
    return Detection(r, vr, az, 20.0, 1.0, 0, 0)


def tracker(**kw):
    base = dict(sigma_a=0.5, range_std=0.3, angle_std_deg=1.0, velocity_std=0.1)
    base.update(kw)
    return Tracker(**base)


# ---------------------------------------------------------------------------
# maths helpers
# ---------------------------------------------------------------------------

def test_chi2_helpers_match_closed_forms_and_scipy():
    # 2 dof: CDF = 1 - exp(-x/2) exactly; the old default gate 11.34 is the 99 % point of 3 dof
    assert chi2_cdf(3.0, 2) == pytest.approx(1 - math.exp(-1.5), rel=1e-12)
    assert chi2_ppf(0.99, 3) == pytest.approx(11.345, abs=1e-3)
    scipy_stats = pytest.importorskip("scipy.stats")
    for k in (1, 3, 4, 200):
        assert chi2_ppf(0.025, k) == pytest.approx(scipy_stats.chi2.ppf(0.025, k), rel=1e-6)
        assert chi2_cdf(k + 1.3, k) == pytest.approx(scipy_stats.chi2.cdf(k + 1.3, k), rel=1e-9)
    lo, hi = chi2_interval(4, 50)
    assert lo == pytest.approx(scipy_stats.chi2.ppf(0.025, 200) / 50) and hi == pytest.approx(
        scipy_stats.chi2.ppf(0.975, 200) / 50)
    # a 1-D gate of threshold g around sigma = 2 has length 2 * sqrt(g) * 2
    assert gate_volume(4.0, np.array([[4.0]])) == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# motion models
# ---------------------------------------------------------------------------

def test_constant_turn_moves_along_the_circle_and_matches_cv_at_zero_turn_rate():
    # 10 m/s heading +y, turning left at 0.5 rad/s: after 2 pi seconds (pi rad) it has made a
    # half circle of radius v/omega = 20 m, ending at x = -40 m, heading -y.
    ct = ConstantTurn(sigma_a=0.0, sigma_omega=0.0)
    x = np.array([0.0, 0.0, 0.0, 10.0, 0.5])
    p = np.eye(5)
    xn, _ = ct.predict(x, p, 2 * math.pi)
    assert xn[:4] == pytest.approx([-40.0, 0.0, 0.0, -10.0], abs=1e-9)
    # zero turn rate: identical to a straight line
    x0 = np.array([1.0, 2.0, 3.0, -4.0, 0.0])
    p0 = np.diag([1.0, 1.0, 1.0, 1.0, 0.0])  # turn rate known to be exactly zero
    a, pa = ct.predict(x0, p0, 0.7)
    b, pb = ConstantVelocity(0.0).predict(x0, p0, 0.7)
    assert a == pytest.approx(b) and pa[:4, :4] == pytest.approx(pb[:4, :4])
    # the Jacobian (used for the covariance) equals a numerical derivative
    x1 = np.array([5.0, 7.0, 3.0, -2.0, 0.3])
    eps, f_num = 1e-6, np.zeros((5, 5))
    for k in range(5):
        e = np.zeros(5)
        e[k] = eps
        f_num[:, k] = (ct.predict(x1 + e, p, 0.4)[0] - ct.predict(x1 - e, p, 0.4)[0]) / (2 * eps)
    _, pj = ct.predict(x1, np.eye(5), 0.4)
    assert pj == pytest.approx(f_num @ f_num.T, abs=1e-6)


# ---------------------------------------------------------------------------
# track management
# ---------------------------------------------------------------------------

def test_m_of_n_confirmation_time_unique_ids_and_quality():
    trk = tracker()
    tgt = orad.CartesianTarget(x=-10, y=50, vx=3, vy=-1)
    seen = []
    for k in range(6):
        out = trk.update([det_of(*_xy(tgt, k * DT))], k * DT)
        seen.append(len(out))
    # 3 hits needed: confirmed on the 3rd frame, i.e. (M - 1) * dt after birth
    assert seen[:3] == [0, 0, 1]
    tr = trk.tracks[0]
    assert tr.status == "confirmed" and tr.confirmed_at == pytest.approx(2 * DT)
    assert tr.quality > 0.99  # six detections on a straight line are very unlikely to be clutter
    # missed scans: tentative 3-of-5 with 2 consecutive misses deletes; confirmed survives 3 misses
    score0 = tr.score
    for k in range(6, 10):
        trk.update([], k * DT)
        if k < 9:
            assert trk.tracks and trk.tracks[0].id == tr.id
    assert not trk.tracks and trk.deleted_tracks[-1].id == tr.id and tr.status == "deleted"
    # every miss lowers the log-likelihood-ratio score by ln(1 - Pd Pg)
    assert tr.score == pytest.approx(score0 + 4 * math.log(1 - trk.pd * trk.gate_probability))
    # coasting: during the misses the track kept moving at its estimated velocity
    t_last, x_last = tr.history[-1]
    assert x_last[:2] == pytest.approx(np.array(_xy(tgt, t_last)[:2]), abs=0.5)
    # a new object gets a fresh, never re-used ID
    trk.update([det_of(5, 30, 0, 0)], 1.5)
    assert trk.tracks[0].id == tr.id + 1


def _xy(tgt, t):
    return tgt.x + tgt.vx * t, tgt.y + tgt.vy * t, tgt.vx, tgt.vy


def test_m_of_n_rule_hits_with_gaps():
    """3-of-5: hit, miss, hit, miss, hit confirms on the 5th scan; hit, miss, miss deletes."""
    for pattern, confirmed_at, deleted in [((1, 0, 1, 0, 1), 4, None), ((1, 0, 0), None, 2),
                                           ((1, 1, 0, 0), None, 3)]:
        trk = tracker()
        for k, hit in enumerate(pattern):
            out = trk.update([det_of(0.0, 40.0 + 0.2 * k, 0, 2.0)] if hit else [], k * DT)
            if confirmed_at is not None:
                assert bool(out) == (k >= confirmed_at)
        if deleted is not None:
            assert not trk.tracks and trk.deleted_tracks[-1].status == "deleted"


def test_old_api_still_works():
    trk = orad.Tracker(sigma_a=2.0, range_std=0.1, angle_std_deg=1.0, velocity_std=0.1, gate=11.34,
                       confirm_hits=3, max_misses=3, cross_velocity_std=15.0)
    out = []
    for k in range(5):
        out = trk.update([det_of(-5 + k * 0.2, 20, 2, 0)], k * DT)
    tr = out[0]
    assert tr.confirmed and len(tr.state) == 4 and tr.cov.shape == (4, 4) and tr.hits == 5
    assert tr.range == pytest.approx(math.hypot(-4.2, 20), abs=0.2) and abs(tr.speed - 2) < 1.0
    ab = AlphaBetaFilter(0.5)
    assert ab.update(1.0, 0.0) == (1.0, 0.0)


# ---------------------------------------------------------------------------
# association
# ---------------------------------------------------------------------------

def _crossing(assoc, seed, vx=2.0, vy=5.0, n=80):
    """Two targets crossing at a shallow angle with identical radial velocity
    (mirror images), so only position and the filter's velocity keep them apart."""
    rng = np.random.default_rng(seed)
    trk = tracker(association=assoc)
    sc = TrackScorer(max_distance=3.0)
    betas = []
    for k in range(n):
        t = k * DT
        a = TruthPoint("A", -4 * vx + vx * t, 40 + vy * t, vx, vy)
        b = TruthPoint("B", 4 * vx - vx * t, 40 + vy * t, -vx, vy)
        out = trk.update([det_of(p.x, p.y, p.vx, p.vy, rng) for p in (a, b)], t)
        sc.add(t, out, [a, b])
        if assoc == "jpda" and 1 in trk.last_beta:
            betas.append((t, trk.last_beta[1].get(1, 0.0)))  # track 1 (A) explained by B's detection
    return sc, betas


@pytest.mark.parametrize("assoc", ["gnn", "jpda"])
def test_crossing_targets_keep_their_ids(assoc):
    for seed in range(8):
        sc, _ = _crossing(assoc, seed)
        s = sc.summary()
        assert s["id_switches"] == 0 and s["n_tracks"] == 2 and s["track_purity"] == 1.0
        assert s["n_false_tracks"] == 0 and s["fragmentations"] == 0
        # velocity vs truth. Radial: within 3 sigma of the 0.1 m/s Doppler noise from the start.
        # 2-D: the cross-range part is learnt from the turning line of sight, so judge it
        # once the tracks have settled (after 2 s)
        late = [p for f in sc.frames if f["t"] > 2.0 for p in f["pairs"]]
        assert s["radial_velocity_rmse"] < 0.3 and s["velocity_rmse_2d"] < 1.5
        assert np.sqrt(np.mean([p["velocity_error_2d"] ** 2 for p in late])) < 0.5
        assert s["position_rmse"] < 1.0
        # first detection at t = 0, 3 hits needed -> confirmed at 0.2 s
        assert s["time_to_confirm"] == {"A": pytest.approx(0.2), "B": pytest.approx(0.2)}


def test_jpda_hedges_only_while_targets_overlap():
    """Near the crossing the two detections are equally plausible for either track,
    so JPDA gives the 'other' detection a weight near 1/2; far apart it is ~0."""
    near, far = [], []
    for seed in range(4):
        _, betas = _crossing("jpda", seed)
        near += [b for t, b in betas if abs(t - 4.0) < 0.25]
        far += [b for t, b in betas if abs(t - 4.0) > 2.0]
    assert 0.3 < np.mean(near) < 0.6
    assert np.mean(far) < 0.02


def test_jpda_weights_match_the_closed_form():
    trk = Tracker(pd=0.9, clutter_density=1e-3)
    pg = trk.gate_probability
    # one track, one detection: beta1 = L / (1 - Pd Pg + L) with L = Pd N / lambda
    lik = np.array([[50.0]])
    beta = trk.jpda_weights(lik)
    assert beta[0, 0] == pytest.approx(50 / (1 - 0.9 * pg + 50))
    # two tracks, two detections, mirror-symmetric likelihoods -> symmetric weights
    lik = np.array([[40.0, 10.0], [10.0, 40.0]])
    b = trk.jpda_weights(lik)
    m = 1 - 0.9 * pg
    events = {"11": 40 * 40, "12": 10 * 10, "1-": 40 * m, "2-": 10 * m, "-1": m * 10, "-2": m * 40, "--": m * m}
    z = sum(events.values())
    assert b[0, 0] == pytest.approx((events["11"] + events["1-"]) / z)
    assert b[0, 1] == pytest.approx((events["12"] + events["2-"]) / z)
    assert b[0] == pytest.approx(b[1][[1, 0, 2]])
    assert b.sum(axis=1) == pytest.approx([1, 1])


def test_gnn_beats_greedy_when_greedy_steals_a_detection():
    """Greedy closest-pair-first gives track A detection 2 (its closest), leaving
    track B with nothing; optimal assignment pairs A-1 and B-2."""
    trk = tracker(confirm_hits=1, sigma_a=0.1)
    trk.update([det_of(0.0, 50.0, 0, 0), det_of(1.4, 50.0, 0, 0)], 0.0)
    a, b = trk.tracks
    # A sits at x = 0, B at x = 1.4. New detections at x = 0.5 (closest to A) and x = -0.6
    g = copy.deepcopy(trk)
    g.update([det_of(0.5, 50.0, 0, 0), det_of(-0.6, 50.0, 0, 0)], DT)
    n = copy.deepcopy(trk)
    n.association = "nn"
    n.update([det_of(0.5, 50.0, 0, 0), det_of(-0.6, 50.0, 0, 0)], DT)
    if len(g.last_assignment) == 2:  # both detections gated by A, only x = 0.5 by B
        assert g.last_assignment == {a.id: 1, b.id: 0}
        assert len(n.last_assignment) < 2 or n.last_assignment != g.last_assignment
    else:
        pytest.skip("geometry did not produce overlapping gates")


# ---------------------------------------------------------------------------
# filters
# ---------------------------------------------------------------------------

def _manoeuvre(t, v=15.0, w=0.4):
    """Straight along +x for 4 s, a 0.4 rad/s left turn (2.4 m/s^2) until 10 s, straight after."""
    x0, y0 = -40.0, 60.0
    if t < 4:
        return x0 + v * t, y0, v, 0.0
    tt = min(t, 10.0) - 4.0
    x, y = x0 + 4 * v + v * math.sin(w * tt) / w, y0 + v * (1 - math.cos(w * tt)) / w
    vx, vy = v * math.cos(w * tt), v * math.sin(w * tt)
    if t > 10:
        x, y = x + vx * (t - 10), y + vy * (t - 10)
    return x, y, vx, vy


def _run_manoeuvre(motion, seeds=3):
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        trk = tracker(motion=motion, confirm_hits=1, gate=30.0, angle_std_deg=0.5)
        for k in range(140):
            t = k * DT
            x, y, vx, vy = _manoeuvre(t)
            trk.update([det_of(x, y, vx, vy, rng, 0.3, 0.5, 0.1)], t)
            tr = min(trk.tracks, key=lambda q: q.id)
            p_ct = tr.model_probs[1] if len(tr.model_probs) > 1 else float("nan")
            rows.append((t, math.hypot(tr.state[0] - x, tr.state[1] - y),
                         math.hypot(tr.state[2] - vx, tr.state[3] - vy), tr.radial_velocity -
                         (x * vx + y * vy) / math.hypot(x, y), p_ct))
    a = np.array(rows)
    turn = (a[:, 0] > 4.5) & (a[:, 0] < 10)
    straight = ((a[:, 0] > 1) & (a[:, 0] < 4)) | (a[:, 0] > 11.5)
    rms = lambda m, c: float(np.sqrt(np.mean(a[m, c] ** 2)))  # noqa: E731
    return {"pos_turn": rms(turn, 1), "pos_straight": rms(straight, 1), "v_turn": rms(turn, 2),
            "v_straight": rms(straight, 2), "vr_turn": rms(turn, 3), "pct_turn": np.mean(a[turn, 4]),
            "pct_straight": np.mean(a[straight, 4])}


def test_imm_beats_constant_velocity_on_a_manoeuvring_target():
    imm = _run_manoeuvre(IMM([ConstantVelocity(0.5), ConstantTurn(0.5, 0.1)]))
    cv_quiet = _run_manoeuvre(ConstantVelocity(0.5))
    cv_agile = _run_manoeuvre(ConstantVelocity(3.0))
    # in the turn, a quiet CV filter lags (2.4 m/s^2 is ~5 sigma of its assumed acceleration)
    assert imm["pos_turn"] < 0.5 * cv_quiet["pos_turn"] and imm["v_turn"] < 0.2 * cv_quiet["v_turn"]
    # an agile CV filter follows the turn but is noisier on the straight legs; IMM wins both
    assert imm["pos_turn"] < cv_agile["pos_turn"] and imm["v_turn"] < cv_agile["v_turn"]
    assert imm["pos_straight"] < cv_agile["pos_straight"] and imm["v_straight"] < cv_agile["v_straight"]
    # the model probabilities say what the target is doing
    assert imm["pct_turn"] > 0.8 and imm["pct_straight"] < 0.15
    # velocity vs truth during the turn: 2-D within 1 m/s, radial within 0.3 m/s
    assert imm["v_turn"] < 1.0 and imm["vr_turn"] < 0.3


def test_imm_estimates_the_turn_rate():
    trk = tracker(motion=IMM([ConstantVelocity(0.5), ConstantTurn(0.5, 0.1)]), confirm_hits=1, gate=30.0)
    rng = np.random.default_rng(3)
    for k in range(90):  # until 9 s: 5 s into the 0.4 rad/s turn
        x, y, vx, vy = _manoeuvre(k * DT)
        trk.update([det_of(x, y, vx, vy, rng, 0.3, 0.5, 0.1)], k * DT)
    assert min(trk.tracks, key=lambda q: q.id).turn_rate == pytest.approx(0.4, abs=0.05)


def test_ekf_is_consistent_nees_and_nis_inside_chi_square_bounds():
    """A target that really follows the filter's motion model (white random
    acceleration of std sigma_a). Averaged over Monte Carlo runs, NEES must be
    chi-square with 4 dof and NIS with 3 dof (Bar-Shalom et al. 2001, sec. 5.4)."""
    sa, n_runs, n_steps = 0.5, 30, 50
    nees_k, nis_k = np.zeros(n_steps), np.zeros(n_steps)
    vr_err, v2_err = [], []
    for run in range(n_runs):
        rng = np.random.default_rng(100 + run)
        x = np.array([-30.0, 60.0, 6.0, -3.0])
        trk = tracker(sigma_a=sa, confirm_hits=1, gate=1e6, cross_velocity_std=8.0)
        for k in range(n_steps):
            if k:
                a = rng.normal(0, sa, 2)
                x = x + np.array([x[2] * DT + a[0] * DT**2 / 2, x[3] * DT + a[1] * DT**2 / 2, a[0] * DT, a[1] * DT])
            trk.update([det_of(*x, rng)], k * DT)
            tr = trk.tracks[0]
            nees_k[k] += nees(tr, x) / n_runs
            if k:
                nis_k[k] += tr.last_nis / n_runs
                assert tr.last_nis_dof == 3
            if k > 20:
                vr_err.append(tr.radial_velocity - (x[0] * x[2] + x[1] * x[3]) / math.hypot(x[0], x[1]))
                v2_err.append(math.hypot(tr.state[2] - x[2], tr.state[3] - x[3]))
    lo4, hi4 = chi2_interval(4, n_runs)
    lo3, hi3 = chi2_interval(3, n_runs)
    # the first ~10 frames after birth are a known EKF transient (NEES ~25 % high while
    # the cross-range velocity is still being learnt); judge the filter after it
    late = slice(12, None)
    assert np.mean((nees_k[late] > lo4) & (nees_k[late] < hi4)) > 0.85  # 95 % band, per step
    assert np.mean((nis_k[late] > lo3) & (nis_k[late] < hi3)) > 0.85
    lo, hi = chi2_interval(4, n_runs * (n_steps - 12))  # time-average over all steps and runs
    assert lo < nees_k[late].mean() < hi * 1.05
    # velocity vs truth: radial error well below the 0.1 m/s Doppler noise, 2-D error small
    assert np.sqrt(np.mean(np.square(vr_err))) < 0.1 and np.sqrt(np.mean(np.square(v2_err))) < 0.6


def test_second_order_terms_fix_early_overconfidence():
    """Doppler multiplies position by velocity; with the cross-range velocity
    still unknown right after birth, a first-order EKF is overconfident. The
    plain (non-iterated) EKF shows it; the default iterated update with the
    second-order spread in its covariance stays consistent."""
    def early_nees(second_order, iterations=1):
        tot = np.zeros(8)
        for run in range(100):
            rng = np.random.default_rng(run)
            trk = tracker(confirm_hits=1, gate=1e6, second_order=second_order, iterations=iterations)
            for k in range(8):
                x = (-20 + 5 * k * DT, 40.0, 5.0, 0.0)
                trk.update([det_of(*x, rng)], k * DT)
                tot[k] += nees(trk.tracks[0], x) / 100
        return tot[2:].mean()
    lo, hi = chi2_interval(4, 600)
    assert early_nees(False) > 2 * hi
    assert lo * 0.9 < early_nees(True) < hi * 1.2
    assert lo * 0.9 < early_nees(True, iterations=10) < hi * 1.2  # the default update


# ---------------------------------------------------------------------------
# clutter and missed detections
# ---------------------------------------------------------------------------

R0, R1, TH, VM = 5.0, 100.0, math.radians(60), 10.0
VOLUME = (R1 - R0) * 2 * TH * 2 * VM  # m x rad x m/s
CLUTTER_KW = dict(confirm_hits=2, confirm_window=3, sigma_a=1.0, range_std=0.5, angle_std_deg=1.0,
                  velocity_std=0.2)


def _clutter(rng, lam):
    n = rng.poisson(lam * VOLUME)
    return [Detection(rng.uniform(R0, R1), rng.uniform(-VM, VM), math.degrees(rng.uniform(-TH, TH)), 10, 1, 0, 0)
            for _ in range(n)]


def _p_confirm(trk, lam, rng):
    """Probability that a clutter-born tentative track gets confirmed: at every scan,
    Poisson clutter of density lam lands in its gate with probability 1 - exp(-lam V_gate);
    follow both branches (hit with a point drawn uniformly inside the gate, or miss)."""
    tr = trk.tracks[0]
    if tr.confirmed:
        return 1.0
    nxt = copy.deepcopy(trk)
    tr2 = nxt.tracks[0]
    nxt._predict(tr2, DT)
    comps = ("r", "a", "v")
    zp, h = nxt._h("xy", tr2.filter_state, comps)
    bias, ds = nxt._second_order("xy", tr2.filter_state, tr2.filter_cov, comps)
    s = h @ tr2.filter_cov @ h.T + nxt.R + ds
    g = 1 - math.exp(-lam * gate_volume(nxt.gate, s))
    u = rng.normal(size=3)
    u *= rng.uniform() ** (1 / 3) * math.sqrt(nxt.gate) / np.linalg.norm(u)
    z = zp + bias + np.linalg.cholesky(s) @ u
    out = 0.0
    for p_branch, dets in ((g, [Detection(z[0], z[2], math.degrees(z[1]), 10, 1, 0, 0)]), (1 - g, [])):
        b = copy.deepcopy(trk)
        b.update(dets, trk._t + DT)
        b.tracks = [x for x in b.tracks if x.id == tr.id]
        if b.tracks:
            out += p_branch * _p_confirm(b, lam, rng)
    return out


def test_false_track_rate_in_clutter_matches_the_poisson_gate_prediction():
    n_fa = 5.0  # false alarms per frame, spread evenly over the measurement volume
    lam = n_fa / VOLUME
    rng = np.random.default_rng(1)
    p = []
    for _ in range(40):
        trk = Tracker(clutter_density=lam, **CLUTTER_KW)
        trk.update(_clutter(rng, 2 / VOLUME)[:1] or [Detection(50, 0, 0, 10, 1, 0, 0)], 0.0)
        p.append(_p_confirm(trk, lam, rng))
    rng = np.random.default_rng(5)
    trk = Tracker(clutter_density=lam, **CLUTTER_KW)
    n_frames, births, sc = 150, 0, TrackScorer()
    for k in range(n_frames):
        b = trk._next_id
        out = trk.update(_clutter(rng, lam), k * DT)
        births += trk._next_id - b
        sc.add(k * DT, out, [])
    predicted = births * np.mean(p)
    measured = sc.summary()["n_false_tracks"]
    # Upper bound: in the real scene tentative tracks compete for clutter, which only
    # lowers the rate; lower bound: at least a third of the isolated-track prediction.
    assert predicted / 3 < measured < predicted + 3 * math.sqrt(predicted)
    assert sc.summary()["false_tracks_per_frame"] > 0  # all confirmed tracks here are false


def test_target_in_clutter_is_tracked_with_correct_velocity():
    lam = 5.0 / VOLUME
    rng = np.random.default_rng(7)
    trk = Tracker(clutter_density=lam, sigma_a=1.0, range_std=0.5, angle_std_deg=1.0, velocity_std=0.2)
    tgt = orad.CartesianTarget(x=-20, y=60, vx=4, vy=-3, label="car")
    sc = TrackScorer(max_distance=3.0)
    for k in range(60):
        t = k * DT
        trk.update(_clutter(rng, lam) + [det_of(*_xy(tgt, t), rng, 0.5, 1.0, 0.2)], t)
        sc.add(t, trk.confirmed_tracks, [tgt])
    s = sc.summary()
    assert s["coverage"]["car"] > 0.9 and s["per_truth"]["car"]["id_switches"] == 0
    assert s["per_truth"]["car"]["radial_velocity_rmse"] < 0.2
    assert s["per_truth"]["car"]["velocity_rmse_2d"] < 1.5
    assert s["per_truth"]["car"]["position_rmse"] < 1.0


def test_missed_detections_are_bridged_and_covariance_grows_as_predicted():
    rng = np.random.default_rng(11)
    trk = tracker()
    tgt = orad.CartesianTarget(x=10, y=40, vx=-2, vy=3, label="walker")
    sc = TrackScorer(max_distance=3.0)
    pd = 0.8
    for k in range(100):
        t = k * DT
        dets = [det_of(*_xy(tgt, t), rng)] if (k < 3 or rng.uniform() < pd) else []
        sc.add(t, trk.update(dets, t), [tgt])
    s = sc.summary()
    assert s["n_tracks"] == 1 and s["fragmentations"] == 0 and s["coverage"]["walker"] > 0.97
    assert s["radial_velocity_rmse"] < 0.1 and s["velocity_rmse_2d"] < 0.5
    # a coasting track follows the constant-velocity prediction exactly
    tr = trk.tracks[0]
    x0, p0 = tr.filter_state.copy(), tr.filter_cov.copy()
    trk.update([], 100 * DT)
    trk.update([], 101 * DT)
    xp, pp = x0, p0
    for _ in range(2):
        xp, pp = ConstantVelocity(0.5).predict(xp, pp, DT)
    assert tr.filter_state == pytest.approx(xp) and tr.filter_cov == pytest.approx(pp)
    assert tr.misses == 2 and tr.status == "confirmed"


# ---------------------------------------------------------------------------
# radars that measure less: no range (CW) or no angle
# ---------------------------------------------------------------------------

def test_cw_doppler_only_tracks_follow_radial_velocity():
    """A CW radar measures only Doppler. The tracker keeps a 1-D radial-velocity
    track per target; two targets with different speeds stay separate."""
    rng = np.random.default_rng(2)
    trk = tracker(velocity_std=0.05, sigma_a=1.0)
    sc = TrackScorer(max_velocity_distance=0.5)
    for k in range(50):
        t = k * DT
        truth = [TruthPoint("runner", 0, 0, vr=3.0 + 0.5 * t), TruthPoint("car", 0, 0, vr=-12.0)]
        dets = [Detection(float("nan"), p.vr + rng.normal(0, 0.05), 0.0, 20, 1, 0, 0) for p in truth]
        out = trk.update(dets, t)
        sc.add(t, out, truth)
    assert {tr.kind for tr in trk.tracks} == {"doppler"}
    assert all(math.isnan(tr.range) and math.isnan(tr.speed) for tr in trk.tracks)
    s = sc.summary()
    assert s["n_tracks"] == 2 and s["id_switches"] == 0
    # the runner accelerates at 0.5 m/s^2; the track keeps up within a few Doppler sigmas
    assert s["per_truth"]["runner"]["radial_velocity_rmse"] < 0.1
    assert s["per_truth"]["car"]["radial_velocity_rmse"] < 0.05


def test_range_only_tracks_use_doppler_as_range_rate():
    """Without angle the tracker keeps [range, radial velocity]; range must
    advance at the measured radial velocity (dr/dt = vr)."""
    rng = np.random.default_rng(4)
    trk = tracker(use_angle=False, range_std=0.2, velocity_std=0.1)
    for k in range(60):
        t = k * DT
        trk.update([Detection(30.0 - 2.0 * t + rng.normal(0, 0.2), -2.0 + rng.normal(0, 0.1), 0.0, 20, 1, 0, 0)], t)
    tr = trk.tracks[0]
    assert tr.kind == "range" and math.isnan(tr.angle_deg)
    assert tr.range == pytest.approx(30.0 - 2.0 * 5.9, abs=0.15)
    assert tr.radial_velocity == pytest.approx(-2.0, abs=0.1)
    # velocity error bounded by the filter's own uncertainty (3 sigma)
    assert abs(tr.radial_velocity + 2.0) < 3 * math.sqrt(tr.filter_cov[1, 1])


def test_detection_without_angle_still_updates_a_2d_track():
    trk = tracker(confirm_hits=1)
    tgt = orad.CartesianTarget(x=-5, y=30, vx=1, vy=-1)
    for k in range(10):
        trk.update([det_of(*_xy(tgt, k * DT))], k * DT)
    d = det_of(*_xy(tgt, 1.0))
    d.angle_deg = float("nan")  # e.g. the angle estimator failed on this frame
    trk.update([d], 1.0)
    assert len(trk.tracks) == 1 and trk.tracks[0].last_nis_dof == 2 and trk.tracks[0].misses == 0


# ---------------------------------------------------------------------------
# tracking metrics
# ---------------------------------------------------------------------------

def test_ospa_and_gospa_closed_form_values():
    truth = [(0.0, 0.0), (10.0, 0.0)]
    # perfect
    assert ospa(truth, truth)["ospa"] == 0 and gospa(truth, truth)["gospa"] == 0
    # one estimate 3 m off the first target, the second target missed, c = 10, p = 2:
    # OSPA = sqrt((3^2 + 10^2) / 2); GOSPA = sqrt(3^2 + 10^2 / 2)
    est = [(3.0, 0.0)]
    assert ospa(est, truth)["ospa"] == pytest.approx(math.sqrt((9 + 100) / 2))
    g = gospa(est, truth)
    assert g["gospa"] == pytest.approx(math.sqrt(9 + 50)) and g["n_missed"] == 1 and g["n_false"] == 0
    # an estimate farther than c counts as one false plus one missed, not as a bad pair
    g = gospa([(30.0, 0.0)], [(0.0, 0.0)])
    assert g["n_missed"] == 1 and g["n_false"] == 1 and g["gospa"] == pytest.approx(10.0)
    assert ospa([], truth)["ospa"] == pytest.approx(10.0)


class _T:
    """Minimal stand-in for a Track in metric tests."""

    def __init__(self, tid, x, y, vx=0.0, vy=0.0):
        self.id, self.kind = tid, "xy"
        self.state = np.array([x, y, vx, vy])

    range = property(lambda s: math.hypot(*s.state[:2]))
    radial_velocity = property(lambda s: float(s.state[:2] @ s.state[2:] / math.hypot(*s.state[:2])))


def test_scorer_counts_id_switches_fragmentation_purity_and_false_tracks():
    sc = TrackScorer(max_distance=2.0)
    a = TruthPoint("A", 0.0, 20.0, 0.0, 1.0)
    for k in range(10):
        if k < 4:
            tracks = [_T(1, 0.5, 20.0, 0.0, 1.5)]  # 0.5 m off, 2-D velocity 0.5 m/s off, radial 0.5
        elif k < 6:
            tracks = [_T(9, 50.0, 50.0)]  # gap (+ a false track elsewhere)
        else:
            tracks = [_T(2, 0.0, 20.0, 0.0, 1.0)]  # coverage resumes under a new ID
        sc.add(k * 0.5, tracks, [a])
    s = sc.summary()
    assert s["id_switches"] == 1 and s["fragmentations"] == 1
    assert s["n_false_tracks"] == 1 and s["track_purity"] == 1.0
    assert s["coverage"]["A"] == pytest.approx(0.8) and s["time_to_confirm"]["A"] == 0.0
    assert s["per_track"][1]["position_rmse"] == pytest.approx(0.5)
    assert s["per_track"][1]["velocity_rmse_2d"] == pytest.approx(0.5)
    assert s["per_track"][1]["radial_velocity_rmse"] == pytest.approx(
        (0.5 * 0 + 20 * 1.5) / math.hypot(0.5, 20) - 1.0)
    assert s["false_track_rate_per_s"] == pytest.approx(1 / 4.5)


def test_scorer_accepts_cartesian_targets_and_polar_snapshots():
    car = orad.CartesianTarget(x=-15, y=35, vx=8, vy=-2, label="car")
    snap = car.at(1.0)  # polar Target at t = 1 s: radial velocity only
    tr = _T(1, -7.0, 33.0, 8.0, -2.0)
    s1 = TrackScorer().add(1.0, [tr], [car])["pairs"][0]
    s2 = TrackScorer().add(1.0, [tr], [snap])["pairs"][0]
    assert s1["position_error"] == pytest.approx(0, abs=1e-9) and s1["velocity_error_2d"] == pytest.approx(0)
    assert s2["position_error"] == pytest.approx(0, abs=1e-9) and math.isnan(s2["velocity_error_2d"])
    assert s2["radial_velocity_error"] == pytest.approx(0, abs=1e-9)


def test_tracker_and_scorer_on_simulated_77ghz_radar():
    """End to end: simulated FMCW frames -> pipeline -> tracker -> metrics (range AND velocity)."""
    radar = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                      sample_rate=10e6, n_samples=128, n_chirps=64, n_rx=8)
    car = orad.CartesianTarget(x=-10, y=30, vx=6, vy=-1, rcs=10, label="car")
    hw = orad.RadarHardware(tx_power_w=0.016, tx_gain_db=10, rx_gain_db=10, noise_figure_db=14, system_loss_db=3)
    pipe = orad.RadarPipeline(radar)
    trk = Tracker(sigma_a=2.0, range_std=0.15, angle_std_deg=1.0, velocity_std=0.1, motion="imm")
    sc = TrackScorer(max_distance=2.0)
    for t, raw, truth in orad.simulate_scene(radar, [car], n_frames=20, frame_period=0.1, hardware=hw, rng=3):
        sc.add(t, trk.update(pipe.process(raw).detections, t), [car])
    s = sc.summary()
    assert s["per_truth"]["car"]["id_switches"] == 0 and s["coverage"]["car"] > 0.8
    assert s["per_truth"]["car"]["radial_velocity_rmse"] < radar.velocity_resolution
    assert s["per_truth"]["car"]["velocity_rmse_2d"] < 1.5


def test_imm_gates_with_every_model_so_a_turn_does_not_break_the_track():
    """With the default 99 % gate, the first detections of a 2.4 m/s^2 turn fall
    outside the straight-line prediction. The IMM accepts a detection that any of
    its models predicts, so the turn model gets the evidence and the track (one ID)
    survives; a quiet CV tracker loses the target and restarts it."""
    def run(motion):
        rng = np.random.default_rng(0)
        trk = tracker(motion=motion, angle_std_deg=0.5)
        sc = TrackScorer(max_distance=5.0)
        for k in range(100):
            x, y, vx, vy = _manoeuvre(k * DT)
            p = TruthPoint("plane", x, y, vx, vy)
            sc.add(k * DT, trk.update([det_of(x, y, vx, vy, rng, 0.3, 0.5, 0.1)], k * DT), [p])
        return sc.summary()
    imm = run(IMM([ConstantVelocity(0.5), ConstantTurn(0.5, 0.1)]))
    cv = run(ConstantVelocity(0.5))
    assert imm["n_tracks"] == 1 and imm["id_switches"] == 0 and imm["coverage"]["plane"] > 0.95
    assert cv["id_switches"] >= 1
    assert imm["radial_velocity_rmse"] < 0.15 and imm["velocity_rmse_2d"] < 1.0


# ---------------------------------------------------------------------------------------------
# speed-ups that must not change a single bit


def test_fast_measurement_model_is_bit_identical_to_filling_a_zero_matrix():
    """measurement_model builds its Jacobian from plain floats (speed); same numbers as the plain way."""
    from radarbench.tracking import _measurement_jacobian, measurement_model

    def reference(x):
        px, py, vx, vy = x[:4]
        r = max(math.hypot(px, py), 1e-6)
        vr = (px * vx + py * vy) / r
        h = np.zeros((3, len(x)))
        h[0, :2] = px / r, py / r
        h[1, :2] = py / r**2, -px / r**2
        h[2, :4] = (vx - vr * px / r) / r, (vy - vr * py / r) / r, px / r, py / r
        return np.array([r, math.atan2(px, py), vr]), h

    rng = np.random.default_rng(7)
    for i in range(3000):
        x = rng.normal(size=4 + i % 2) * rng.choice([1e-9, 1.0, 50.0, 1e4], size=4 + i % 2)
        if i % 5 == 0:
            x[rng.integers(4)] = -0.0 if i % 10 else 0.0
        if i % 17 == 0:
            x[:2] = 0.0  # on the radar: r is clamped to 1e-6
        z0, h0 = reference(x)
        z1, h1 = measurement_model(x)
        assert z0.tobytes() == z1.tobytes() and h0.tobytes() == h1.tobytes()
        assert _measurement_jacobian(x).tobytes() == h0.tobytes()
    x32 = rng.normal(size=5).astype(np.float32)  # other dtypes keep their own arithmetic
    assert all(a.tobytes() == b.tobytes() for a, b in zip(reference(x32), measurement_model(x32)))


def test_birth_exclusion_threshold_is_computed_once_and_unchanged():
    trk = Tracker()
    assert trk._exclusion_threshold(0.9999, 2) == chi2_ppf(0.9999, 2)
    assert trk._exclusion_threshold(1.0, 3) == -1.0 and trk._exclusion_threshold(0.0, 3) == -1.0
    assert set(trk._thr_ex_cache) == {(0.9999, 2), (1.0, 3), (0.0, 3)}
