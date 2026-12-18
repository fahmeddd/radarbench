"""The divergence guard on the Tracker's iterated update (docs/tracking.md section 10b; docs/validation.md
section 13).

A walking object measured with error bars far smaller than its real scatter (0.3 m and 0.3 m/s of scatter,
reported as 3 mm and 1 mm/s: what the pipeline's per-peak error bars did on real people) and fed to the
filter with no gate. Without the guard the iterated update's Gauss-Newton passes overshoot and run away
(tens of metres to kilometres); with it they stay within a few metres, no worse than the plain EKF. With
honest error bars the guard changes nothing.
"""
import math

import numpy as np
import pytest

import radarbench as rb
from radarbench.detection import Detection

COMPS = ("r", "a", "v")


def _walk(seed, rs, vs, **kw):
    """Median and worst position error of one ungated single-object run (60 frames at 30 Hz)."""
    rng = np.random.default_rng(seed)
    trk = rb.Tracker(sigma_a=2.0, range_std=0.1, angle_std_deg=1.0, velocity_std=0.1, confirm_hits=1, **kw)
    tr, errs = None, []
    for k in range(60):
        t = k / 30
        px, py, vx, vy = t, 10.0 - t, 1.0, -1.0
        r = math.hypot(px, py)
        d = Detection(r + 0.3 * rng.standard_normal(), (px * vx + py * vy) / r + 0.3 * rng.standard_normal(),
                      math.degrees(math.atan2(px, py)) + rng.standard_normal(), 20.0, 1.0, 0, 0,
                      range_std=rs, velocity_std=vs)
        if tr is None:
            tr = trk._new_track(d, t)
            continue
        trk._predict(tr, 1 / 30)
        trk._update_track(tr, [(1.0, d, COMPS)])
        errs.append(math.hypot(tr.state[0] - px, tr.state[1] - py))
    return float(np.median(errs)), float(np.max(errs)), tr


def test_guard_is_on_by_default_and_can_be_switched_off():
    assert rb.Tracker().iteration_guard is True
    assert rb.Tracker(iteration_guard=False).iteration_guard is False


@pytest.mark.parametrize("seed", range(4))
def test_guard_stops_the_runaway_with_overconfident_error_bars(seed):
    old_med, old_max, _ = _walk(seed, 0.003, 0.001, iteration_guard=False)
    new_med, new_max, _ = _walk(seed, 0.003, 0.001)
    plain_med, _, _ = _walk(seed, 0.003, 0.001, second_order=False, iterations=1)
    assert old_max > 1000.0                      # the old update runs away (reproduced)
    assert new_max < 10.0 and new_med < 4.0      # the guarded one stays with the object
    assert new_med <= 2.0 * plain_med            # and is no worse than twice the plain EKF


@pytest.mark.parametrize("seed", range(3))
def test_guard_changes_nothing_with_honest_error_bars(seed):
    a = _walk(seed, 0.3, 0.3, iteration_guard=False)[2]
    b = _walk(seed, 0.3, 0.3)[2]
    assert np.array_equal(a.filter_state, b.filter_state) and np.array_equal(a.filter_cov, b.filter_cov)


def test_guarded_update_never_ends_with_a_higher_cost_than_either_old_answer():
    """The sanity cap, checked update by update on the runaway walk (overconfident error bars): the
    guarded result's cost is at most that of the plain EKF and of the unguarded passes, including the
    updates where damped passes stall or the line search gives up after 8 halvings (before 18 Dec 2026 the
    guard could then end worse than the unguarded passes)."""
    acted = 0
    for seed in range(4):
        rng = np.random.default_rng(seed)
        trk = rb.Tracker(sigma_a=2.0, range_std=0.1, angle_std_deg=1.0, velocity_std=0.1, confirm_hits=1)
        old = rb.Tracker(sigma_a=2.0, range_std=0.1, angle_std_deg=1.0, velocity_std=0.1, confirm_hits=1,
                         iteration_guard=False)
        tr = None
        for k in range(60):
            t = k / 30
            px, py, vx, vy = t, 10.0 - t, 1.0, -1.0
            r_ = math.hypot(px, py)
            d = Detection(r_ + 0.3 * rng.standard_normal(), (px * vx + py * vy) / r_ + 0.3 * rng.standard_normal(),
                          math.degrees(math.atan2(px, py)) + rng.standard_normal(), 20.0, 1.0, 0, 0,
                          range_std=0.003, velocity_std=0.001)
            if tr is None:
                tr = trk._new_track(d, t)
                continue
            trk._predict(tr, 1 / 30)
            x, p = tr._xs[0], tr._ps[0]
            z, r = trk._z(d, COMPS), trk._r(d, COMPS)
            cost = trk._update_cost(x, p, z, r, COMPS, 1)
            xi = trk._iterated_update(x, p, d, COMPS)[0]
            acted += trk._gauss_newton(x, p, z, r, COMPS, 1, cost)[3]
            x_unguarded = old._iterated_update(x, p, d, COMPS)[0]
            _, h = trk._h("xy", x, COMPS)
            y = z - trk._h("xy", x, COMPS)[0]
            y[1] = (y[1] + math.pi) % (2 * math.pi) - math.pi
            x_plain = x + p @ h.T @ np.linalg.solve(h @ p @ h.T + r, y)
            assert cost(xi) <= min(cost(x_plain), cost(x_unguarded)) * (1 + 1e-12)
            trk._update_track(tr, [(1.0, d, COMPS)])
    assert acted > 0  # the case that needed the fix does occur here


def test_when_the_plain_ekf_wins_its_gain_and_covariance_come_with_it(monkeypatch):
    """Sanity cap: if the plain-EKF state is chosen, the gain, Jacobian and noise used for the covariance
    are that pass's (linearised at the prediction), so state and covariance are the plain EKF's: exactly
    Tracker(iterations=1) without second-order terms, and with them H taken at the prediction."""
    det0 = Detection(10.0, -0.5, 5.0, 20.0, 1.0, 0, 0, range_std=0.05, velocity_std=0.05)
    det1 = Detection(10.1, -0.7, 6.0, 20.0, 1.0, 0, 0, range_std=0.05, velocity_std=0.05)
    kw = dict(sigma_a=2.0, range_std=0.1, angle_std_deg=1.0, velocity_std=0.1, confirm_hits=1, second_order=False)

    def bad_passes(self, x, p, z, r, comps, ia, cost):  # force a guarded answer far worse than the plain EKF
        xb = x + 50.0
        h = self._h("xy", xb, comps)[1]
        return xb, p @ h.T @ np.linalg.inv(h @ p @ h.T + r), h, False
    guarded, plain = rb.Tracker(**kw), rb.Tracker(**kw, iterations=1)
    tg, tp = guarded._new_track(det0, 0.0), plain._new_track(det0, 0.0)
    for trk, tr in ((guarded, tg), (plain, tp)):
        trk._predict(tr, 0.1)
    monkeypatch.setattr(rb.Tracker, "_gauss_newton", bad_passes)
    guarded._update_track(tg, [(1.0, det1, COMPS)])
    plain._update_track(tp, [(1.0, det1, COMPS)])
    assert guarded.last_update_choice == "plain"
    assert np.allclose(tg._xs[0], tp._xs[0], rtol=0, atol=1e-12)
    assert np.allclose(tg._ps[0], tp._ps[0], rtol=1e-10, atol=1e-14)
    # with second-order terms: the returned Jacobian is the one at the prediction, not at the new state
    so = rb.Tracker(**{**kw, "second_order": True})
    tr = so._new_track(det0, 0.0)
    so._predict(tr, 0.1)
    x, p = tr._xs[0], tr._ps[0]
    xi, k, h, r = so._iterated_update(x, p, det1, COMPS)
    assert so.last_update_choice == "plain"
    assert np.array_equal(h, so._h("xy", x, COMPS)[1]) and not np.allclose(xi, x)
    assert np.allclose(k, p @ h.T @ np.linalg.inv(h @ p @ h.T + r))
