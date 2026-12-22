"""Track confirmation by track score and the weak-part rule, in simulation (docs/tracking.md section 8;
real-data evidence in docs/validation.md section 14 and tests/test_validation_confirmation_retune.py).

* A hit inside a huge gate is weak evidence: a chance echo whose error bars are metres wide can still
  collect M hits in N frames, but its track score (Blackman and Popoli's log-likelihood ratio) stays low,
  so ``confirm_score`` does not report it, while a precise real target passes both tests.
* ``part_range`` takes a much weaker echo close to a confirmed object (a swinging limb, with its own Doppler)
  as a part of that object and keeps it from becoming a second track. The same rule swallows a real, weaker
  object beside a stronger one: a test here documents that loss. Without angle the rule does nothing.
* The GNN port takes the same tests as opt-in options; with them off it is unchanged.
"""
import math

import numpy as np
import pytest

import radarbench as rb
from radarbench.detection import Detection
from radarbench.tracking_gnn import GNNTracker
from radarbench.validation import raw_adc_awr1843 as G

DT = 0.1


def det(r, v, power=1.0, rs=0.05, vs=0.1, angle=float("nan"), astd=None):
    return Detection(range=float(r), velocity=float(v), angle_deg=angle, snr_db=20.0, power=power,
                     range_bin=0, doppler_bin=0, range_std=rs, velocity_std=vs, angle_std_deg=astd)


def range_tracker(**kw):
    return rb.Tracker(**{"sigma_a": 2.0, "range_std": 0.1, "velocity_std": 0.2, "use_angle": False,
                         "confirm_score": None, "delete_score": None, "part_range": None, **kw})


def xy_tracker(**kw):
    return rb.Tracker(**{"sigma_a": 2.0, "range_std": 0.1, "angle_std_deg": 1.0, "velocity_std": 0.1, **kw})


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
    return [[det(15 - k * DT + rng.normal(0, 0.05), -1.0 + rng.normal(0, 0.1), power=1.0, angle=rng.normal(0, 0.3), astd=0.5),
             det(15.3 - k * DT + rng.normal(0, 0.2), -3.0 + rng.normal(0, 0.2), power=0.05, rs=0.3, vs=0.5,
                 angle=rng.normal(0, 0.3), astd=0.5)] for k in range(n)]


def test_part_range_keeps_a_weak_limb_echo_from_becoming_a_second_track():
    old = run(xy_tracker(), limb_scene())
    new = run(xy_tracker(part_range=1.0, part_db=6.0), limb_scene())
    dup = lambda runs: sum(len([t for t in f if abs(t[1] - (15 - k * DT)) < 1.5]) > 1  # noqa: E731
                           for k, f in enumerate(runs))
    assert dup(old) > 20 and dup(new) <= dup(old) / 4
    assert all(any(abs(t[1] - (15 - k * DT)) < 1.5 for t in f) for k, f in enumerate(new) if k >= 6)


def test_part_range_leaves_an_equally_strong_neighbour_alone():
    """Two people 0.6 m apart in range, walking together, echoes 1 dB apart: two objects, two tracks."""
    rng = np.random.default_rng(7)
    frames = [[det(r0 - k * DT + rng.normal(0, 0.05), -1.0 + rng.normal(0, 0.1), power=p, angle=rng.normal(0, 0.3), astd=0.5)
               for r0, p in ((15.0, 1.0), (15.6, 0.8))] for k in range(40)]
    out = run(xy_tracker(part_range=1.0, part_db=6.0), frames)
    assert all(len(f) == 2 for f in out[10:])


def two_people(seed, weaker_db, dv, n=90, side=0.8):
    """Two real people, ``side`` m apart across the beam: the first walks in from 10 m at 1.2 m/s, the second
    walks ``dv`` m/s faster and passes it halfway through, with an echo ``weaker_db`` dB weaker. 30 frames/s.
    Returns the frames and, per frame, the two true positions."""
    rng = np.random.default_rng(seed)
    frames, where = [], []
    for k in range(n):
        t = k / 30
        y1 = 10 - 1.2 * t
        y2 = y1 - dv * (t - n / 60)
        f = []
        for x, y, v, p in ((0.0, y1, -1.2, 1.0), (side, y2, -1.2 - dv, 10 ** (-weaker_db / 10))):
            r = math.hypot(x, y)
            if rng.random() < 0.95:
                f.append(det(r + rng.normal(0, 0.08), v * y / r + rng.normal(0, 0.1), power=p, rs=0.35, vs=0.8,
                             angle=math.degrees(math.atan2(x, y)) + rng.normal(0, 0.7), astd=2.2))
        frames.append(f)
        where.append(((0.0, y1), (side, y2)))
    return frames, where


def both_tracked(make, weaker_db, dv):
    """Share of frames (after the first 15) in which each person has a track of their own within 1 m."""
    ok = n = 0
    for seed in range(8):
        trk = make()
        frames, where = two_people(seed, weaker_db, dv)
        for k, (f, (a, b)) in enumerate(zip(frames, where)):
            out = trk.update(f, k / 30)
            if k < 15:
                continue
            n += 1
            d = [[math.dist(t.state[:2], q) for t in out] for q in (a, b)]
            ok += any(d[0][i] < 1 and d[1][j] < 1 for i in range(len(out)) for j in range(len(out)) if i != j)
    return ok / n


def test_part_range_swallows_a_real_weaker_person_beside_a_stronger_one():
    """Documents a known loss, not a wish: someone overtaking 0.8 m aside with a 15 dB weaker echo is a real
    person, but the part rule takes them for a limb while they are close, so their own track goes missing.
    An echo only 3 dB weaker is left alone, and so is everyone when only the score test is on."""
    robust = lambda **kw: (lambda: xy_tracker(**G.ROBUST_TRACKER, **kw))  # noqa: E731
    assert both_tracked(robust(), 15, 1.5) > 0.98
    assert both_tracked(robust(confirm_score=13.7, delete_score=-2.3), 15, 1.5) > 0.98
    assert 0.5 < both_tracked(robust(confirm_score=13.7, delete_score=-2.3, part_range=1.0), 15, 1.5) < 0.9
    assert both_tracked(robust(part_range=1.0), 3, 1.5) > 0.98


def test_gnn_part_rule_swallows_a_real_weaker_person_too():
    """Side by side at the same speed (an adult and a child), 20 dB apart: the port tracks both, the opt-in
    part rule loses the weaker one in many frames."""
    assert both_tracked(GNNTracker, 20, 0.0) > 0.98
    assert both_tracked(lambda: GNNTracker(part_range=1.0), 20, 0.0) < 0.9


def _same_range_no_angle(n=90, seed=1):
    """Range-Doppler only: a parked car at 15 m, and a 15 dB weaker pedestrian walking in from 16 m on the other
    side of the beam. Their ranges come within 1 m, but they may be many metres apart."""
    rng = np.random.default_rng(seed)
    return [[det(15 + rng.normal(0, 0.08), rng.normal(0, 0.05), power=1.0, rs=0.1),
             det(16 - 0.6 * k / 30 + rng.normal(0, 0.08), -0.6 + rng.normal(0, 0.05), power=0.03, rs=0.1)] for k in range(n)]


@pytest.mark.parametrize("make", [lambda **kw: range_tracker(**kw), lambda **kw: GNNTracker(use_angle=False, **kw),
                                  lambda **kw: GNNTracker(use_angle="auto", **kw)], ids=["Tracker", "gnn", "gnn_auto"])
def test_part_rule_does_nothing_without_angle(make):
    a, b = make(), make(part_range=1.0, part_db=6.0)
    for k, f in enumerate(_same_range_no_angle()):
        ta, tb = a.update(f, k / 30), b.update(f, k / 30)
        assert [(t.id, t.range, t.radial_velocity) for t in ta] == [(t.id, t.range, t.radial_velocity) for t in tb]
    assert len(tb) == 2 and any(abs(t.radial_velocity + 0.6) < 0.3 for t in tb)


def test_part_rule_does_nothing_between_a_track_with_angle_and_one_without():
    """An angle-capable tracker fed one echo without angle (a range-only track): no position to compare."""
    frames = [[det(15, 0.0, power=1.0, angle=0.0, astd=1.0), det(15.3, 0.0, power=0.03, rs=0.1)] for _ in range(20)]
    a, b = run(xy_tracker(), frames), run(xy_tracker(part_range=1.0), frames)
    assert a == b and len(b[-1]) == 2


def test_confirm_score_holds_with_confirm_hits_1():
    """One hit has a starting score of 0: with ``confirm_score`` it must not be reported at birth."""
    trk = xy_tracker(confirm_hits=1, confirm_score=13.7)
    out = [trk.update([det(10, 0.0, angle=0.0, astd=1.0)], k * DT) for k in range(8)]
    assert out[0] == [] and trk.tracks[0].confirmed and trk.tracks[0].score >= 13.7
    first = next(k for k, o in enumerate(out) if o)
    assert first >= 1 and len(xy_tracker(confirm_hits=1).update([det(10, 0.0, angle=0.0)], 0.0)) == 1


def test_part_rule_holds_with_confirm_hits_1():
    trk = xy_tracker(confirm_hits=1, part_range=1.0)
    trk.update([det(10, 0.0, angle=0.0, astd=1.0)], 0.0)
    weak = det(10.4, -3.0, power=0.01, angle=0.0, astd=1.0)
    assert len(trk.update([det(10, 0.0, angle=0.0, astd=1.0), weak], DT)) == 1


def test_birth_score_below_delete_score_is_refused():
    with pytest.raises(ValueError, match="deleted at birth"):
        rb.Tracker(birth_density=1e-5, clutter_density=1e-3, delete_score=-2.3)
    assert rb.Tracker(birth_density=5e-4, clutter_density=1e-3, delete_score=-2.3).delete_score == -2.3
    assert rb.Tracker(birth_density=1e-5, clutter_density=1e-3).delete_score is None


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
