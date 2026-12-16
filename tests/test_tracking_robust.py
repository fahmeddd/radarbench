"""The tracker's three tests against things that are not new objects, in simulation.

Each failure mode was found on real data (CARRADA and TI AWR1843 recordings, see
tests/test_validation_tracking.py); here each is rebuilt from its physics, and the test checks
that the old tracker fails on it and the new option fixes it without losing the real object:

* a spur: an echo at a fixed range with a non-zero Doppler (a real object's range changes at the
  speed its Doppler says, so this one cannot be an object) -> ``range_rate_check``;
* an extended object: a car's front, middle and rear echo separately, all at one radial velocity
  -> ``merge_range`` (and grouping with ``uncertainty="spread"``);
* a ghost at the same Doppler as a strong echo, moving with it at a fixed range offset, much weaker
  -> ``sidelobe_db``.
"""
import math

import numpy as np
import pytest

import radarbench as rb
from radarbench.detection import Detection

DT = 0.1


def det(r, v, power=1.0, rs=0.05, angle=float("nan")):
    return Detection(range=float(r), velocity=float(v), angle_deg=angle, snr_db=20.0, power=power,
                     range_bin=0, doppler_bin=0, range_std=rs, velocity_std=0.1)


def range_tracker(**kw):
    return rb.Tracker(**{"sigma_a": 2.0, "range_std": 0.1, "velocity_std": 0.2, "use_angle": False, **kw})


def run(trk, frames):
    """frames: list of detection lists, one per frame. Returns the confirmed tracks per frame."""
    return [[(t.id, t.range, t.radial_velocity) for t in trk.update(d, k * DT)] for k, d in enumerate(frames)]


def on(tracks, r, v, dr=1.5, dv=0.8):
    return [t for t in tracks if abs(t[1] - r) < dr and abs(t[2] - v) < dv]


# ---------------------------------------------------------------------------------------- spur

def spur_scene(n=60, seed=1):
    """A real target walking in at 2 m/s from 30 m, and a spur: a smeared, poorly localised echo
    (range +-0.5 m) that stays at 12 m but carries a Doppler of -8 m/s."""
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(n):
        r = 30 - 2.0 * k * DT
        frames.append([det(r + rng.normal(0, 0.05), -2.0 + rng.normal(0, 0.1)),
                       det(12 + rng.normal(0, 0.5), -8.0 + rng.normal(0, 0.1), rs=0.5)])
    return frames


def test_range_rate_check_rejects_a_spur_and_keeps_the_target():
    old = run(range_tracker(), spur_scene())
    new = run(range_tracker(range_rate_check=1.0), spur_scene())
    # the old tracker reports the spur for some frames (its range drifts toward where the Doppler says)
    assert sum(bool(on(f, 12, -8, dr=4, dv=1.5)) for f in old) > 5
    assert sum(bool(on(f, 12, -8, dr=4, dv=1.5)) for f in new) == 0
    # the real target: confirmed within ~0.5 s and followed to the end, with the right velocity
    hits = [on(f, 30 - 2.0 * k * DT, -2.0) for k, f in enumerate(new)]
    assert sum(bool(h) for h in hits[8:]) == len(hits) - 8
    assert abs(np.median([h[0][2] for h in hits[8:]]) + 2.0) < 0.1


def test_range_rate_test_does_not_starve_tracks_at_a_high_frame_rate():
    """At 30 frames/s the test waits 12 frames; a target missing 1 frame in 4 still gets confirmed
    (the M-of-N rule used to count those extra frames against it and delete it)."""
    rng = np.random.default_rng(3)
    trk = range_tracker(range_rate_check=1.0)
    got = []
    for k in range(90):
        t = k / 30
        d = [det(10 + 1.5 * t + rng.normal(0, 0.05), 1.5 + rng.normal(0, 0.1))] if k % 4 else []
        got.append(bool(trk.update(d, t)))
    assert all(got[20:])


def test_range_rate_consistency_reports_slope_and_doppler():
    trk = range_tracker(range_rate_check=1.0)
    for k in range(6):
        trk.update([det(20 + 3.0 * k * DT, 3.0)], k * DT)
    tr = trk.tracks[0]
    assert tr.confirmed
    trk2 = range_tracker(range_rate_check=1.0, range_rate_span=1.0)  # not confirmed before 1 s
    for k in range(4):
        trk2.update([det(20 + 3.0 * k * DT, 3.0)], k * DT)
    slope, vel, sigma = trk2.range_rate_consistency(trk2.tracks[0])
    assert abs(slope - 3.0) < 1e-6 and abs(vel - 3.0) < 1e-9 and sigma < 0.5


# ------------------------------------------------------------------------------ extended objects

def car_frames(n=80, seed=2, speed=-8.0, start=40.0, parts=(0.0, 2.0, 4.0), p_det=0.8):
    """A 4.5 m car approaching; front, middle and rear each detected with probability p_det."""
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(n):
        r0 = start + speed * k * DT
        frames.append([det(r0 + off + rng.normal(0, 0.05), speed + rng.normal(0, 0.1), power=10 ** (-i))
                       for i, off in enumerate(parts) if rng.random() < p_det])
    return frames


def test_merging_gives_one_track_per_car():
    frames = car_frames(n=45)
    truth = [40.0 - 8.0 * k * DT + 2.0 for k in range(45)]
    old = run(range_tracker(), frames)
    new = run(range_tracker(merge_range=5.0, merge_velocity=1.0), frames)

    def per_obj(res):
        n = [len(on(f, r, -8.0, dr=3.5)) for f, r in zip(res, truth)]
        return np.mean([x for x in n if x]), np.mean([x >= 1 for x in n[5:]])

    old_n, _ = per_obj(old)
    new_n, cov = per_obj(new)
    assert old_n > 2.0
    assert new_n < 1.15 and cov > 0.95
    # the track kept is the strongest echo's (the front, power 1), not a weaker part
    assert abs(np.median([on(f, r, -8.0, dr=3.5)[0][1] - (r - 2.0) for f, r in zip(new[10:], truth[10:])])) < 0.5


def test_merging_keeps_two_objects_apart():
    """Two cars 12 m apart at the same speed stay two tracks; two objects side by side in range but
    0.5 m/s ... 3 m/s apart in radial velocity (more than merge_velocity) stay two tracks."""
    a, b = car_frames(seed=4, parts=(0.0,), p_det=1.0), car_frames(seed=5, start=52.0, parts=(0.0,), p_det=1.0)
    res = run(range_tracker(merge_range=5.0, merge_velocity=1.0), [x + y for x, y in zip(a, b)])
    assert all(len(f) == 2 for f in res[10:])
    c, d = car_frames(seed=6, parts=(0.0,), p_det=1.0), car_frames(seed=7, speed=-11.0, start=41.0, parts=(0.0,),
                                                                    p_det=1.0)
    res = run(range_tracker(merge_range=5.0, merge_velocity=1.0), [x + y for x, y in zip(c, d)])
    assert all(len(f) == 2 for f in res[5:20])  # while within 5 m of each other


def test_merging_uses_2d_velocity_when_angle_is_known():
    """A car crossing at 8 m/s past a parked car 3 m away: both have near-zero radial velocity, but
    their 2-D velocities differ, so with angles they are not merged."""
    rng = np.random.default_rng(8)
    trk = rb.Tracker(sigma_a=2.0, range_std=0.1, angle_std_deg=1.0, velocity_std=0.1, merge_range=5.0,
                     merge_velocity=1.0)
    counts = []
    for k in range(60):
        t = k * DT
        dets = []
        for x, y, vx in ((-12 + 8 * t, 20.0, 8.0), (0.0, 23.0, 0.0)):
            r = math.hypot(x, y)
            vr = x * vx / r
            dets.append(Detection(r + rng.normal(0, 0.05), vr + rng.normal(0, 0.05),
                                  math.degrees(math.atan2(x, y)) + rng.normal(0, 0.5), 20.0, 1.0, 0, 0))
        counts.append(len(trk.update(dets, t)))
    assert min(counts[25:]) == 2  # the crossing car passes within 5 m of the parked one around t = 1.5 s


def test_spread_uncertainty_of_a_group():
    parts = [det(20.0, -3.0, power=1.0), det(22.0, -3.1, power=1.0), det(24.0, -2.9, power=1.0)]
    g_old = rb.cluster_detections(parts, range_gap=3.0, angle_gap_deg=None, method="chain", uncertainty="member")
    g_new = rb.cluster_detections(parts, range_gap=3.0, angle_gap_deg=None, method="chain")  # "spread" is the default
    assert len(g_old) == len(g_new) == 1
    assert g_old[0].range_std == 0.05  # the strongest member's (the default before December 2026)
    spread = math.sqrt(np.var([20.0, 22.0, 24.0]))
    assert g_new[0].range_std == pytest.approx(math.hypot(0.05, spread))
    assert g_new[0].velocity_std > 0.1
    with pytest.raises(ValueError):
        rb.cluster_detections(parts, uncertainty="bad")


# ------------------------------------------------------------------------------- sidelobe ghosts

def test_sidelobe_blanking_stops_ghost_births_only():
    """A strong car and a ghost 15 m nearer at its Doppler, 12 dB weaker, moving with it; plus a weak
    pedestrian at another Doppler. The ghost passes every motion test (it moves as the car does),
    so only its power gives it away."""
    rng = np.random.default_rng(9)
    frames = []
    for k in range(60):
        r = 40 - 6.0 * k * DT
        frames.append([det(r + rng.normal(0, 0.05), -6.0 + rng.normal(0, 0.05), power=1.0),
                       det(r - 15 + rng.normal(0, 0.05), -6.0 + rng.normal(0, 0.05), power=10 ** -1.2),
                       det(15 + 1.2 * k * DT + rng.normal(0, 0.05), 1.2 + rng.normal(0, 0.05), power=10 ** -2.5)])
    for kw, ghost_expected in (({}, True), ({"sidelobe_db": 6.0}, False)):
        res = run(range_tracker(range_rate_check=1.0, **kw), frames)
        ghost = sum(bool(on(f, 40 - 6.0 * k * DT - 15, -6.0)) for k, f in enumerate(res))
        assert (ghost > 20) == ghost_expected
        assert sum(bool(on(f, 40 - 6.0 * k * DT, -6.0)) for k, f in enumerate(res[10:], 10)) == 50
        assert sum(bool(on(f, 15 + 1.2 * k * DT, 1.2)) for k, f in enumerate(res[10:], 10)) == 50


def test_defaults_are_unchanged():
    t = rb.Tracker()
    assert t.range_rate_check is None and t.merge_range is None and t.sidelobe_db is None
    assert t.confirmed_first is False and t.report_misses is None


def _duplicate_steals(**kw):
    """A confirmed track on an object; in frame 8 a weaker second echo of the object 0.25 m behind it
    starts a tentative track; in frame 9 the object's only echo lies between the two, closer to the
    tentative track's (looser) prediction. Returns which track id got frame 9's detection."""
    trk = range_tracker(confirm_hits=3, confirm_window=5, **kw)
    for k in range(12):
        r = 30 - 3.0 * k * DT
        d = [det(r, -3.0)]
        if k == 8:
            d.append(det(r + 0.25, -3.0, power=0.5))
        if k == 9:
            d = [det(r + 0.15, -3.0)]
        trk.update(d, k * DT)
        if k == 9:
            got = [tid for tid, di in trk.last_assignment.items() if di == 0]
    return got


def test_confirmed_first_keeps_the_detection_on_the_confirmed_track():
    assert _duplicate_steals() == [2]                       # old rule: the young duplicate wins
    assert _duplicate_steals(confirmed_first=True) == [1]   # priority: the confirmed track keeps it


def test_confirmed_first_same_as_gnn_without_tentative_tracks():
    rng = np.random.default_rng(3)
    frames = [[det(20 - 2 * k * DT + rng.normal(0, 0.05), -2 + rng.normal(0, 0.1)),
               det(35 + 1 * k * DT + rng.normal(0, 0.05), 1 + rng.normal(0, 0.1))] for k in range(30)]
    a = run(range_tracker(), frames)
    b = run(range_tracker(confirmed_first=True), frames)
    assert a == b


def test_report_misses_hides_coasting_tracks_but_keeps_them():
    frames = [[det(30 - 3 * k * DT, -3.0)] for k in range(10)] + [[]] * 3 + \
             [[det(30 - 3 * k * DT, -3.0)] for k in range(13, 18)]
    old = run(range_tracker(), frames)
    new = run(range_tracker(report_misses=1), frames)
    assert [len(f) for f in old[10:13]] == [1, 1, 1]   # coasted and reported for 3 frames
    assert [len(f) for f in new[10:13]] == [1, 0, 0]   # reported for 1 missed frame only
    assert {f[0][0] for f in new[13:] if f} == {old[9][0][0]}  # same id when the echoes come back
    assert old[:10] == new[:10] and old[13:] == new[13:]


def test_hand_over_deletes_the_weaker_partner_once():
    """Regression: a stronger new track that takes over from a coasting confirmed one (merging on)
    used to leave the removed partner in the track list for the rest of that update, so the same
    track could be recorded in deleted_tracks twice (once merged, once for its misses)."""
    from collections import Counter

    from radarbench.detection import Detection
    trk = rb.Tracker(sigma_a=1.0, range_std=0.1, velocity_std=0.1, angle_std_deg=1.0,
                     merge_range=5.0, merge_velocity=1.0)
    for k in range(25):
        t = 0.1 * k
        dets = []
        if k < 10:   # a weak part of an object, then it fades and its track coasts
            dets.append(Detection(10 + t, 1.0, 0.0, 20.0, 10.0, 0, 0))
        if k >= 11:  # the object's strong main echo, 3 m away at the same speed
            dets.append(Detection(13 + t, 1.0, 0.0, 30.0, 100.0, 0, 0))
        trk.update(dets, t)
    assert trk.merged, "the hand-over should have happened"
    counts = Counter(tr.id for tr in trk.deleted_tracks)
    assert max(counts.values()) == 1, counts
    assert all(tr.status == "deleted" for tr in trk.deleted_tracks)


def test_confirm_window_none_keeps_a_flickering_object():
    """An object detected in frames 0,1,3,4,6 (two scattered misses): 5-of-6 drops its track at the second
    miss and starts again; with no window it is confirmed at its 5th hit. Two misses in a row still end it."""
    seen = [0, 1, 3, 4, 6, 7, 9, 10]
    frames = [[det(30 - 3.0 * k * DT, -3.0)] if k in seen else [] for k in range(12)]
    old = run(range_tracker(confirm_hits=5, confirm_window=6), frames)
    new = run(range_tracker(confirm_hits=5, confirm_window=None), frames)
    assert not any(old[:8]) and new[6]               # confirmed at the 5th hit (frame 6) only without a window
    noise = [[det(10.0, 1.0)], [det(10.1, 1.0)], [], [], [det(10.4, 1.0)]]   # two misses in a row: gone
    trk = range_tracker(confirm_hits=3, confirm_window=None)
    run(trk, noise)
    assert all(t.hits < 3 for t in trk.tracks) and not trk.confirmed_tracks
    assert rb.Tracker().confirm_window == 5
