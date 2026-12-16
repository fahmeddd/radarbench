"""The optional Stone Soup backend (radarbench.tracking_stonesoup) on simulated detections.

Skipped unless Stone Soup is installed (pip install radarbench[stonesoup]).
"""
import math

import numpy as np
import pytest

pytest.importorskip("stonesoup")

from radarbench.detection import Detection  # noqa: E402
from radarbench.tracking_stonesoup import StoneSoupTracker  # noqa: E402

TARGETS = [np.array([5.0, 20.0, 0.0, -3.0]), np.array([-8.0, 30.0, 2.0, 1.0])]  # x, y, vx, vy


def _truth(s, t):
    p = s[:2] + s[2:] * t
    r = float(np.hypot(*p))
    return r, float(p @ s[2:] / r), math.degrees(math.atan2(p[0], p[1]))


def _run(association, use_angle, frames=40, seed=0):
    rng = np.random.default_rng(seed)
    trk = StoneSoupTracker(sigma_a=1.0, range_std=0.2, angle_std_deg=1.0, velocity_std=0.1,
                           association=association, use_angle=use_angle)
    out = []
    for k in range(frames):
        t = 0.1 * k
        dets = []
        for s in TARGETS:
            r, v, a = _truth(s, t)
            if rng.random() < 0.9:
                dets.append(Detection(r + rng.normal(0, 0.2), v + rng.normal(0, 0.1), a + rng.normal(0, 1.0), 20, 1, 0, 0))
        for _ in range(2):  # clutter
            dets.append(Detection(rng.uniform(1, 50), rng.uniform(-10, 10), rng.uniform(-60, 60), 10, 1, 0, 0))
        out = trk.update(dets, t)
    return out, 0.1 * (frames - 1)


@pytest.mark.parametrize("association", ["gnn", "jpda"])
@pytest.mark.parametrize("use_angle", [True, False])
def test_two_targets_one_track_each(association, use_angle):
    tracks, t = _run(association, use_angle)
    assert len(tracks) == 2
    for s in TARGETS:
        r, v, a = _truth(s, t)
        best = min(tracks, key=lambda tr: abs(tr.range - r))
        assert abs(best.range - r) < 0.5 and abs(best.radial_velocity - v) < 0.3
        if use_angle:
            assert abs(best.angle_deg - a) < 2.0
            # RadarBench conventions: state = [x (side), y (boresight), vx, vy]
            assert math.hypot(best.state[0], best.state[1]) == pytest.approx(best.range)
            assert math.degrees(math.atan2(best.state[0], best.state[1])) == pytest.approx(best.angle_deg)
        else:
            assert math.isnan(best.angle_deg)


def test_clutter_alone_confirms_nothing():
    rng = np.random.default_rng(1)
    trk = StoneSoupTracker(range_std=0.2, velocity_std=0.1, min_points=3)
    n = 0
    for k in range(50):
        dets = [Detection(rng.uniform(1, 50), rng.uniform(-10, 10), rng.uniform(-60, 60), 10, 1, 0, 0) for _ in range(3)]
        n += len(trk.update(dets, 0.1 * k))
    assert n == 0


def test_bad_arguments():
    with pytest.raises(ValueError):
        StoneSoupTracker(association="mht")
    with pytest.raises(ValueError):
        StoneSoupTracker(filter="particle")


def test_track_ids_are_deterministic():
    """Ids follow the first timestamp and state, not the memory addresses that order a set."""
    runs = [[(t.id, round(t.range, 9)) for t in _run("gnn", True)[0]] for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]
    assert [i for i, _ in runs[0]] == sorted(i for i, _ in runs[0])


@pytest.mark.parametrize("p", [1.0, 2.0])
def test_gospa_matches_stone_soups_gospa_metric(p):
    """radarbench.tracking.gospa (alpha = 2) against Stone Soup's own GOSPAMetric on 300 random cases
    (Stone Soup needs at least one state on each side to find the time)."""
    import datetime as dt

    from stonesoup.measures import Euclidean
    from stonesoup.metricgenerator.ospametric import GOSPAMetric
    from stonesoup.types.state import State

    from radarbench.tracking import gospa

    rng = np.random.default_rng(1)
    t = dt.datetime(2020, 1, 1)
    worst = 0.0
    for _ in range(150):
        n, m = rng.integers(1, 6), rng.integers(1, 7)
        X, Y = rng.uniform(0, 6, (n, 2)), rng.uniform(0, 6, (m, 2))
        for c in (2.0, 3.0):
            ours = gospa(Y, X, c=c, p=p)["gospa"]
            theirs = GOSPAMetric(p=p, c=c, measure=Euclidean()).compute_gospa_metric(
                [State(y.reshape(2, 1), timestamp=t) for y in Y],
                [State(x.reshape(2, 1), timestamp=t) for x in X])[0].value["distance"]
            worst = max(worst, abs(ours - theirs))
    assert worst < 1e-9, worst
