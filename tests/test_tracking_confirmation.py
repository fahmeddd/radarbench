"""Track confirmation by track score and the weak-part rule, in simulation (docs/tracking.md section 8;
real-data evidence in docs/validation.md section 14 and tests/test_validation_confirmation_retune.py).

* A hit inside a huge gate is weak evidence: a chance echo whose error bars are metres wide can still
  collect M hits in N frames, but its track score (Blackman and Popoli's log-likelihood ratio) stays low,
  so ``confirm_score`` does not report it, while a precise real target passes both tests.
* A much weaker echo at the same place as a confirmed object (a swinging limb, with its own Doppler) is a
  part of that object: ``part_range`` keeps it from becoming a second track.
* The GNN port takes the same tests as opt-in options; with them off it is unchanged.
"""
import math

import numpy as np

import radarbench as rb
from radarbench.detection import Detection
from radarbench.tracking_gnn import GNNTracker

DT = 0.1


def det(r, v, power=1.0, rs=0.05, vs=0.1, angle=float("nan"), astd=None):
    return Detection(range=float(r), velocity=float(v), angle_deg=angle, snr_db=20.0, power=power,
                     range_bin=0, doppler_bin=0, range_std=rs, velocity_std=vs, angle_std_deg=astd)


def range_tracker(**kw):
    return rb.Tracker(**{"sigma_a": 2.0, "range_std": 0.1, "velocity_std": 0.2, "use_angle": False,
                         "confirm_score": None, "delete_score": None, "part_range": None, **kw})


def run(trk, frames):
    return [[(t.id, t.range, t.radial_velocity) for t in trk.update(d, k * DT)] for k, d in enumerate(frames)]


def vague_scene(n=40, seed=3):
    """A precise target closing at 1 m/s from 20 m, and a vague echo near 8 m whose error bars are 10 m and
    10 m/s: every gate around it is huge, so it gathers hits easily but each says almost nothing."""
    rng = np.random.default_rng(seed)
    return [[det(20 - k * DT + rng.normal(0, 0.05), -1.0 + rng.normal(0, 0.1)),
             det(8 + rng.normal(0, 1.0), rng.normal(0, 1.0), rs=10.0, vs=10.0, power=0.5)] for k in range(n)]


def test_track_score_keeps_a_vague_echo_unconfirmed_and_confirms_the_target():
    old = run(range_tracker(), vague_scene())
    new = run(range_tracker(confirm_score=13.7, delete_score=-2.3), vague_scene())
    near = lambda fr: [t for t in fr if abs(t[1] - 8) < 6 and abs(t[1] - (20 - 1)) > 2]  # noqa: E731
    assert sum(len(near(f)) for f in old) > 10              # M-of-N reports the vague echo
    assert sum(len(near(f)) for f in new) == 0              # the score never reaches the threshold
    first = lambda runs: next(k for k, f in enumerate(runs) if any(abs(t[2] + 1) < 0.5 for t in f))  # noqa: E731
    assert first(new) <= first(old) + 2                     # the real target is not delayed
    assert all(any(abs(t[2] + 1) < 0.5 for t in f) for f in new[10:])


def test_delete_score_drops_a_tentative_track_that_keeps_missing():
    trk = range_tracker(confirm_hits=5, confirm_window=None, tentative_max_misses=10, delete_score=-2.3)
    trk.update([det(10, 0)], 0.0)
    for k in range(1, 4):
        trk.update([], k * DT)
    # each miss costs ln(1 - pd * pg) = -2.2: two misses take the score below -2.3
    assert trk.tracks == [] and trk.deleted_tracks[-1].score < -2.3


def limb_scene(n=60, seed=5):
    """A person walking in at 1 m/s from 15 m (strong echo) and a limb 0.3 m away whose echo is 13 dB
    weaker and whose Doppler is 2 m/s faster (an arm or leg on its forward swing). Its range follows the body,
    not its own Doppler, so a track on it keeps drifting ahead and being re-started."""
    rng = np.random.default_rng(seed)
    return [[det(15 - k * DT + rng.normal(0, 0.05), -1.0 + rng.normal(0, 0.1), power=1.0),
             det(15.3 - k * DT + rng.normal(0, 0.2), -3.0 + rng.normal(0, 0.2), power=0.05, rs=0.3, vs=0.5)]
            for k in range(n)]


def test_part_range_keeps_a_weak_limb_echo_from_becoming_a_second_track():
    old = run(range_tracker(), limb_scene())
    new = run(range_tracker(part_range=1.0, part_db=6.0), limb_scene())
    dup = lambda runs: sum(len([t for t in f if abs(t[1] - (15 - k * DT)) < 1.5]) > 1  # noqa: E731
                           for k, f in enumerate(runs))
    assert dup(old) > 20 and dup(new) <= dup(old) / 4
    assert all(any(abs(t[1] - (15 - k * DT)) < 1.5 for t in f) for k, f in enumerate(new) if k >= 6)


def test_part_range_leaves_an_equally_strong_neighbour_alone():
    """Two people 0.6 m apart walking together, echoes 1 dB apart: two objects, two tracks."""
    rng = np.random.default_rng(7)
    frames = [[det(15 - k * DT + rng.normal(0, 0.05), -1.0 + rng.normal(0, 0.1), power=1.0),
               det(15.6 - k * DT + rng.normal(0, 0.05), -1.0 + rng.normal(0, 0.1), power=0.8)] for k in range(40)]
    out = run(range_tracker(part_range=1.0, part_db=6.0), frames)
    assert all(len(f) == 2 for f in out[10:])


def _xy_scene(n=50, seed=11):
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(n):
        d = [det(12 - 0.8 * k * DT + rng.normal(0, 0.1), -0.8 + rng.normal(0, 0.1), angle=10 + rng.normal(0, 1), astd=1.0,
                 rs=0.1, vs=0.1, power=1.0),
             det(12.2 - 0.8 * k * DT + rng.normal(0, 0.1), -2.8 + rng.normal(0, 0.2), angle=10.5 + rng.normal(0, 1),
                 astd=1.0, rs=0.2, vs=0.3, power=0.05)]
        d += [det(rng.uniform(2, 25), rng.uniform(-5, 5), angle=rng.uniform(-50, 50), astd=1.0, power=0.1)
              for _ in range(rng.poisson(2))]
        frames.append(d)
    return frames


def test_gnn_options_off_is_the_verified_port_bit_for_bit():
    a, b = GNNTracker(), GNNTracker(confirm_score=None, delete_score=None, part_range=None)
    for k, d in enumerate(_xy_scene()):
        a.update(d, k * DT)
        b.update(d, k * DT)
        sa, sb = a.snapshot(), b.snapshot()
        assert [(s["birth"], s["confirmed"], s["det"]) for s in sa] == [(s["birth"], s["confirmed"], s["det"]) for s in sb]
        for x, y in zip(sa, sb):
            assert np.array_equal(x["x"], y["x"]) and np.array_equal(x["P"], y["P"])


def test_gnn_opt_in_part_rule_keeps_the_limb_echo_held():
    def dup_frames(trk):
        n = 0
        for k, d in enumerate(_xy_scene()):
            tr = trk.update(d, k * DT)
            r = 12 - 0.8 * k * DT
            n += len([t for t in tr if abs(t.range - r) < 1.5 and abs(t.angle_deg - 10) < 10]) > 1
        return n
    base = dup_frames(GNNTracker())
    assert base > 10
    assert dup_frames(GNNTracker(confirm_score=13.7, delete_score=-2.3, part_range=1.0)) <= base / 5


def test_sprt_thresholds_are_walds():
    assert math.isclose(13.7, math.log(0.9 / 1e-6), abs_tol=0.02)
    assert math.isclose(-2.3, math.log(0.1 / (1 - 1e-6)), abs_tol=0.01)
