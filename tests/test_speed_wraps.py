"""Tracking objects faster than the radar's speed limit, against ``tests/evidence/speed_wraps/bar.json``."""

import math
import warnings

import numpy as np
import pytest

import radarbench as rb
from radarbench.tracking_gnn import GNNTracker

LIMIT, PERIOD = 8.0, 0.05
C = 299792458.0
_PRI = C / 77.25e9 / (4 * LIMIT)
RADAR = rb.FMCW(77e9, 500e6, 40e-6, 6.4e6, 256, 64, _PRI - 40e-6, 4)
PIPE = rb.RadarPipeline(RADAR)


def frames(rng, motion, n):
    """``(time, detections, true range and radial speed)`` of one object, from raw echoes; it is where ``motion`` says."""
    for k in range(n):
        t = k * PERIOD
        (x, y), (vx, vy) = motion(t)
        r = math.hypot(x, y)
        v = (x * vx + y * vy) / r
        with pytest.warns(UserWarning) if abs(v) > RADAR.max_velocity else _nothing():
            raw = rb.simulate_frame(RADAR, [rb.Target(r, v, math.degrees(math.atan2(x, y)), snr_db=-3)], rng=rng)
        yield t, PIPE.process(raw).detections, (r + v * RADAR.dwell_time / 2, v)


class _nothing:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def straight(rng, speed):
    """A straight path whose speed along the line of sight is ``speed`` halfway through one second."""
    r, a = (rng.uniform(12, 30) if speed > 0 else rng.uniform(28, 40)), math.radians(rng.uniform(-25, 25))
    u, w = np.array([math.sin(a), math.cos(a)]), np.array([math.cos(a), -math.sin(a)])
    v = speed * u + rng.uniform(-3, 3) * w
    return lambda t: (r * u + v * (t - 0.5), v)


def right(tracker, seen) -> bool:
    for t, dets, (_, v) in seen:
        tracks = tracker.update(dets, t)
    return len(tracks) == 1 and abs(tracks[0].radial_velocity - v) < 0.5


def score(lowest, highest, seed):
    rng = np.random.default_rng(seed)
    new = old = lost = 0
    for _ in range(40):
        speed = rng.uniform(lowest, highest) * LIMIT * rng.choice([-1, 1])
        seen = list(frames(rng, straight(rng, speed), 21))
        a, b = right(GNNTracker(v_max=RADAR.max_velocity), seen), right(GNNTracker(), seen)
        new, old, lost = new + a, old + b, lost + (b and not a)
    return new, old, lost


def test_the_radar_is_what_the_marks_say():
    assert RADAR.max_velocity == pytest.approx(LIMIT, rel=0.02)


def test_objects_beyond_the_limit():
    new, old, _ = score(1.1, 2.8, 1)
    assert new >= 38 and old <= 8, (new, old)


def test_slow_objects_lose_nothing():
    new, old, lost = score(0.05, 0.9, 2)
    assert new >= 39 and lost == 0, (new, old, lost)


@pytest.mark.parametrize("sign", [1, -1])
def test_speeding_up_through_the_limit(sign):
    rng = np.random.default_rng(3)
    start, a = (15.0 if sign > 0 else 45.0), 2.0  # 4 to 12 m/s in 4 s

    def motion(t):
        return (0.0, start + sign * (0.5 * LIMIT * t + 0.5 * a * t * t)), (0.0, sign * (0.5 * LIMIT + a * t))

    tracker, ids, wraps = GNNTracker(v_max=RADAR.max_velocity), set(), []
    for t, dets, (r, v) in frames(rng, motion, 80):
        if r > RADAR.max_range * 0.95 or r < 2:
            break
        for tr in tracker.update(dets, t):
            ids.add(tr.id)
            wraps.append(tr.wraps)
            assert abs(tr.radial_velocity - v) < 1.0 and abs(tr.range - r) < 0.5, (t, tr, r, v)
    assert len(ids) == 1 and wraps[0] == 0 and wraps[-1] == sign


def test_false_tracks_at_most_double():
    rng = np.random.default_rng(4)
    count = {}
    clutter = []
    for _ in range(250):
        n = rng.poisson(40)  # dense enough for both to make some
        clutter.append(
            [
                rb.Detection(r, v, a, 12, 1, 0, 0, velocity_std=0.8, range_std=0.35, angle_std_deg=2.2)
                for r, v, a in zip(rng.uniform(2, 60, n), rng.uniform(-LIMIT, LIMIT, n), rng.uniform(-60, 60, n))
            ]
        )
    for name, tracker in (("off", GNNTracker()), ("on", GNNTracker(v_max=LIMIT))):
        ids = set()
        for k, dets in enumerate(clutter):
            ids |= {tr.id for tr in tracker.update(dets, k * PERIOD)}
        count[name] = len(ids)
    assert 0 < count["on"] <= 2 * max(count["off"], 1) + 2, count


def test_bad_settings_are_refused():
    for bad in ({"v_max": -1}, {"v_max": 0}, {"max_speed": 20}, {"v_max": 8, "max_speed": 5}, {"v_max": 8, "part_range": 2}):
        with pytest.raises(ValueError):
            GNNTracker(**bad)


# ---------------------------------------------------------------- transmitters that take turns: the angle wraps as well
def mimo(n_tx):
    """The same speed limit with ``n_tx`` transmitters in turn, each a receive array's width further to the right."""
    base = rb.FMCW(77e9, 500e6, 22e-6, 12.8e6, 256, 64 * n_tx, _PRI / n_tx - 22e-6, 4)
    h = base.wavelength / 2
    return rb.TDMMIMO(base=base, tx_positions=tuple((4 * m * h, 0.0) for m in range(n_tx)))


def angle_score(n_tx, lowest, highest, seed, n=20):
    rng = np.random.default_rng(seed)
    wf = mimo(n_tx)
    assert wf.max_velocity == pytest.approx(LIMIT, rel=0.03)
    pipes = [rb.RadarPipeline(wf, rb.PipelineSettings(wrapped_angles=w)) for w in (True, False)]
    good = [0, 0]
    for _ in range(n):
        speed = rng.uniform(lowest, highest) * LIMIT * rng.choice([-1, 1])
        motion, trackers = straight(rng, speed), [GNNTracker(v_max=wf.max_velocity) for _ in pipes]
        for k in range(21):
            t = k * PERIOD
            (x, y), (vx, vy) = motion(t)
            r = math.hypot(x, y)
            v, a = (x * vx + y * vy) / r, math.degrees(math.atan2(x, y))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # "faster than the limit": that is the point here
                raw = rb.simulate_frame(wf, [rb.Target(r, v, a, snr_db=-3)], rng=rng)
            out = [tr.update(p.process(raw).detections, t) for tr, p in zip(trackers, pipes)]
        for i, tracks in enumerate(out):
            good[i] += len(tracks) == 1 and abs(tracks[0].radial_velocity - v) < 0.5 and abs(tracks[0].angle_deg - a) < 1.5
    return good


@pytest.mark.parametrize("n_tx", [2, 3])
def test_angle_of_fast_objects(n_tx):
    new, old = angle_score(n_tx, 1.1, 2.5, n_tx)
    assert new >= 19 and old <= 10, (new, old)


@pytest.mark.parametrize("n_tx", [2, 3])
def test_angle_of_slow_objects_is_untouched(n_tx):
    assert angle_score(n_tx, 0.05, 0.9, 10 + n_tx) == [20, 20]
