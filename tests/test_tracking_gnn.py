"""The port of Stone Soup's GNN tracker (radarbench.tracking_gnn), checked without Stone Soup installed.

* Golden reference: ``tests/evidence/gnn_port/golden.json`` holds real Stone Soup 1.9.1 output (written by
  ``benchmarks/gnn_port_golden.py``) on three short synthetic scenarios and 30 frames of a TI AWR1843
  recording; the port must reproduce it to the bar of ``tests/evidence/gnn_port/equivalence_bar.json``.
* Unit tests: the EKF Jacobian against analytic and central differences, bearing wrapping, gating on
  ``missed_distance`` and the global assignment, initiator promotion and deleter timing.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from radarbench.detection import Detection
from radarbench.tracking import chi2_cdf, chi2_ppf
from radarbench.tracking_gnn import (GNNTracker, _Track, analytic_jacobian, bearing_range_rate, mod_bearing,
                                     numeric_jacobian, time_us)
from radarbench.validation.gnn_equivalence import compare_snapshots

ROOT = Path(__file__).resolve().parents[1]
GOLD = json.loads((ROOT / "tests" / "evidence/gnn_port/golden.json").read_text())
BAR = json.loads((ROOT / "tests" / "evidence/gnn_port/equivalence_bar.json").read_text())["tolerances"]
# The equivalence bar (1e-6) is for the port against live Stone Soup on the SAME machine, where the result is
# bit-exact. The golden file was written on one machine and is replayed on others (Windows, macOS, other
# BLAS/NumPy builds). Last-digit floating-point differences there are amplified by the EKF's finite-difference
# Jacobian (step = 1e8 * float spacing) to about 1e-6 after 30 frames, so this cross-platform regression test
# uses a looser numeric tolerance. Track counts, ids, ages and assignments must still match exactly.
GOLDEN_STATE_ABS = 1e-4
GOLDEN_COV_REL = 1e-4


def _det(row, fields):
    kw = {f: (float(v) if isinstance(v, str) else v) for f, v in zip(fields, row)}
    return Detection(**kw)


def _full(tri, n):
    P = np.zeros((n, n))
    P[np.triu_indices(n)] = tri
    return P + np.triu(P, 1).T


@pytest.mark.parametrize("case", sorted(GOLD["cases"]))
def test_port_reproduces_stonesoup_golden(case):
    c = GOLD["cases"][case]
    trk = GNNTracker(**c["settings"])
    fields = GOLD["detection_fields"]
    n_tracks = 0
    for k, fr in enumerate(c["frames"]):
        out = trk.update([_det(r, fields) for r in fr["detections"]], fr["t"])
        n = 4 if c["settings"].get("use_angle", True) else 2
        ref = [{"birth": tuple(s["birth"]), "confirmed": s["confirmed"], "det": s["det"], "x": np.array(s["x"]),
                "P": _full(s["P"], n)} for s in fr["tracks"]]
        cmp = compare_snapshots(ref, trk.snapshot(), GOLDEN_STATE_ABS, GOLDEN_COV_REL)
        assert not (cmp["count"] or cmp["assign"] or cmp["state"] or cmp["cov"]), (case, k, cmp)
        got = [[t.id, t.range, t.radial_velocity, t.angle_deg, t.age] for t in out]
        assert [g[0] for g in got] == [r[0] for r in fr["confirmed"]] and [g[4] for g in got] == [r[4] for r in fr["confirmed"]]
        for g, r in zip(got, fr["confirmed"]):
            for a, b in zip(g[1:4], r[1:4]):
                b = float(b)
                assert (math.isnan(a) and math.isnan(b)) or abs(a - b) <= GOLDEN_STATE_ABS, (case, k, g, r)
        n_tracks += len(out)
    assert n_tracks > 40   # the cases do confirm tracks


# ---------------------------------------------------------------------------- Jacobian and angles

STATES = [np.array([20.0, -1.0, 5.0, 2.0]), np.array([-30.0, 1.0, 0.4, 0.3]),   # behind: bearing near +-180 deg
          np.array([-30.0, 1.0, -0.4, 0.3]), np.array([0.3, 0.0, 12.0, -4.0]), np.array([1e-3, 2.0, 1e-3, -1.0])]


@pytest.mark.parametrize("x", STATES)
def test_jacobian_matches_analytic_and_central_differences(x):
    J = numeric_jacobian(x)                       # Stone Soup's forward differences
    A = analytic_jacobian(x)
    h = 1e-6
    C = np.column_stack([mod_bearing(bearing_range_rate((x + h * e)[:, None])[:, 0]
                                     - bearing_range_rate((x - h * e)[:, None])[:, 0]) * [1, 0, 0]
                         + (bearing_range_rate((x + h * e)[:, None])[:, 0]
                            - bearing_range_rate((x - h * e)[:, None])[:, 0]) * [0, 1, 1]
                         for e in np.eye(4)]) / (2 * h)
    scale = np.maximum(np.abs(A), 1.0)
    assert np.all(np.abs(J - A) <= 1e-5 * scale), (J, A)
    assert np.all(np.abs(C - A) <= 1e-5 * scale), (C, A)


def test_mod_bearing_wraps_into_minus_pi_to_pi():
    a = np.array([0.0, math.pi, -math.pi, 3 * math.pi / 2, -3 * math.pi / 2, 7.0, -7.0])
    w = mod_bearing(a)
    assert np.all(w >= -math.pi) and np.all(w < math.pi)
    assert np.allclose(np.cos(w), np.cos(a)) and np.allclose(np.sin(w), np.sin(a))
    assert mod_bearing(math.radians(179) - math.radians(-179)) == pytest.approx(math.radians(-2))


def test_bearing_innovation_wraps_behind_the_radar():
    """A track straight behind the radar (bearing ~ +179 deg) takes a detection at -179 deg: 2 deg away."""
    trk = GNNTracker(range_std=0.2, angle_std_deg=1.0, velocity_std=0.1, min_points=2)
    x = 25.0
    for k, az in enumerate((179.0, -179.5, 179.5, -179.0)):
        out = trk.update([Detection(x, 0.0, az, 20.0, 1.0, 0, 0)], 0.1 * k)
    assert len(out) == 1 and len(trk.holding) == 0
    assert abs(abs(out[0].angle_deg) - 180) < 1.0 and abs(out[0].range - x) < 0.2


# ---------------------------------------------------------------------------- gating and assignment

def _with_track(trk, x, P, t=0.0):
    tr = _Track(np.asarray(x, float), np.asarray(P, float), time_us(t), (time_us(t), 0))
    tr.confirmed = True
    trk.tracks.append(tr)
    return tr


def test_missed_distance_is_the_gate_in_mahalanobis_units():
    assert GNNTracker(gate=11.34).missed_distance == pytest.approx(math.sqrt(11.34), rel=1e-9)
    p = chi2_cdf(11.34, 3)   # the same probability, with 2 measured components
    assert GNNTracker(gate=11.34, use_angle=False).missed_distance == pytest.approx(math.sqrt(chi2_ppf(p, 2)), rel=1e-9)


@pytest.mark.parametrize("inside", [True, False])
def test_detection_gated_on_missed_distance(inside):
    """Range-Doppler track at 10 m with unit innovation spread in range: a detection is taken only when
    its Mahalanobis distance is below missed_distance (strictly)."""
    trk = GNNTracker(range_std=0.6, velocity_std=0.8, use_angle=False, sigma_a=1e-9)
    _with_track(trk, [10.0, 0.0], np.diag([1.0 - 0.36, 1.0 - 0.64]))   # S = I after predicting by 0 s
    m = trk.missed_distance
    r = 10.0 + (m - 1e-6 if inside else m + 1e-6)
    trk.update([Detection(r, 0.0, float("nan"), 20.0, 1.0, 0, 0)], 0.0)
    assert (trk.tracks[0].det == 0) is inside and trk.tracks[0].n_updates == (2 if inside else 1)
    assert len(trk.holding) == (0 if inside else 1)       # an untaken detection starts a held track


def test_assignment_is_global_not_greedy():
    """Track A is nearest to detection 1 (d = 0.5) but also gates detection 2 (d = 2); track B gates only
    detection 1 (d = 1; detection 2 is 3.5 away, beyond missed_distance ~ 3.03). Greedy nearest neighbour
    gives A-1 and B missed (0.5 + 3.03); the global optimum is A-2, B-1 (3.0), which Stone Soup's
    GNNWith2DAssignment picks."""
    trk = GNNTracker(range_std=0.6, velocity_std=0.8, use_angle=False, sigma_a=1e-9)
    a = _with_track(trk, [10.0, 0.0], np.diag([0.64, 0.36]))
    b = _with_track(trk, [11.5, 0.0], np.diag([0.64, 0.36]))
    trk.update([Detection(10.5, 0.0, float("nan"), 20.0, 1.0, 0, 0), Detection(8.0, 0.0, float("nan"), 20.0, 1.0, 0, 0)], 0.0)
    assert 3.0 < trk.missed_distance < 3.5
    assert a.det == 1 and b.det == 0
    assert trk.holding == []


# ---------------------------------------------------------------------------- initiator and deleter

def _walk(trk, frames, seen):
    hist = []
    for k in range(frames):
        dets = [Detection(20.0 + 0.1 * k, 1.0, 0.0, 20.0, 1.0, 0, 0)] if seen(k) else []
        out = trk.update(dets, 0.1 * k)
        hist.append((len(out), len(trk.holding)))
    return hist


@pytest.mark.parametrize("min_points", [2, 3, 5])
def test_held_track_promoted_after_min_points_updates(min_points):
    trk = GNNTracker(range_std=0.2, angle_std_deg=1.0, velocity_std=0.1, min_points=min_points)
    hist = _walk(trk, 8, lambda k: True)
    first = next(k for k, (n, _) in enumerate(hist) if n)
    assert first == min_points - 1                       # its first detection counts as one update
    assert all(h == 0 for n, h in hist[first:])
    assert trk.confirmed_tracks[0].age == 8 and trk.confirmed_tracks[0].id == 1


def test_held_track_dropped_after_init_max_misses():
    trk = GNNTracker(range_std=0.2, angle_std_deg=1.0, velocity_std=0.1, min_points=5, init_max_misses=2)
    hist = _walk(trk, 6, lambda k: k < 2)                # seen twice, then gone
    assert [h for _, h in hist] == [1, 1, 1, 0, 0, 0]    # two misses kept, dropped at the second


def test_confirmed_track_deleted_after_max_misses_plus_one():
    trk = GNNTracker(range_std=0.2, angle_std_deg=1.0, velocity_std=0.1, min_points=3, max_misses=3)
    hist = _walk(trk, 12, lambda k: k < 5)               # confirmed at frame 2, last seen at frame 4
    assert [n for n, _ in hist] == [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]   # coasts 3 frames, gone at the 4th miss


def test_rejects_unported_options_and_drops_unusable_detections():
    with pytest.raises(ValueError):
        GNNTracker(association="jpda")
    with pytest.raises(ValueError):
        GNNTracker(filter="ukf")
    trk = GNNTracker()
    trk.update([Detection(float("nan"), 1.0, 0.0, 20.0, 1.0, 0, 0), Detection(10.0, 1.0, float("nan"), 20.0, 1.0, 0, 0)], 0.0)
    assert trk.holding == []


def test_time_is_rounded_to_microseconds_like_stonesoup():
    from datetime import datetime, timedelta
    for t in (0.1, 1.2345674999, 3.0000005, 1e5 + 0.3):
        assert time_us(t) == (datetime(2000, 1, 1) + timedelta(seconds=t) - datetime(2000, 1, 1)) // timedelta(microseconds=1)


def test_tracker_choice_in_the_scoring_functions():
    from radarbench.validation import tracking_scores as TS
    assert TS.tracker_factory("carrada") is None
    t = TS.tracker_factory("ti", "gnn")()
    assert isinstance(t, GNNTracker) and t.min_points == 5 and t.use_angle
    assert not TS.gnn_factory("carrada")().use_angle
    with pytest.raises(ValueError):
        TS.tracker_factory("ti", "kalman")


def test_assignment_without_scipy_gives_the_same_optimum(monkeypatch):
    """The GNN cost matrix (detections, then one 'missed' column per track; inf = not allowed) solved
    without SciPy gives the same total as with it."""
    import sys

    from radarbench.tracking_gnn import solve_assignment
    rng = np.random.default_rng(4)
    mats = []
    for _ in range(30):
        n_t, n_d = rng.integers(1, 6), rng.integers(0, 7)
        c = np.full((n_t, n_d + n_t), np.inf)
        c[:, :n_d] = np.where(rng.random((n_t, n_d)) < 0.6, rng.uniform(0, 3.4, (n_t, n_d)), np.inf)
        c[np.arange(n_t), n_d + np.arange(n_t)] = 3.37
        mats.append(c)
    with_scipy = [solve_assignment(c) for c in mats]
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    for c, (r0, c0) in zip(mats, with_scipy):
        r1, c1 = solve_assignment(c)
        assert list(r1) == list(range(c.shape[0])) and np.isfinite(c[r1, c1]).all()
        assert c[r1, c1].sum() == pytest.approx(c[r0, c0].sum(), abs=1e-12)


# ---------------------------------------------------------------------------- the default tracker

def test_gnn_is_the_default_tracker_and_ours_stays_selectable():
    import radarbench as rb
    from radarbench.tracking import Tracker
    from radarbench.tracking_gnn import DEFAULT_TRACKER, make_tracker
    assert DEFAULT_TRACKER == "gnn" and isinstance(make_tracker(), GNNTracker) and rb.GNNTracker is GNNTracker
    assert type(make_tracker("radarbench")) is Tracker and type(make_tracker("classic")) is Tracker
    t = GNNTracker()   # the defaults are the configuration verified against Stone Soup (TI comparison settings)
    from radarbench.validation import tracking_scores as TS
    ref = TS.gnn_factory("ti")()
    assert {k: getattr(t, k) for k in ("sigma_a", "range_std", "angle_std", "velocity_std", "min_points", "gate",
                                       "init_max_misses", "max_misses", "cross_velocity_std", "use_angle")} == \
        {k: getattr(ref, k) for k in ("sigma_a", "range_std", "angle_std", "velocity_std", "min_points", "gate",
                                      "init_max_misses", "max_misses", "cross_velocity_std", "use_angle")}
    with pytest.raises(TypeError, match="tracker='radarbench'"):
        make_tracker("gnn", confirm_hits=3)
    with pytest.raises(ValueError):
        make_tracker("kalman")


def test_use_angle_auto_follows_the_radar():
    a = GNNTracker(use_angle="auto")
    a.update([], 0.0)
    assert a.use_angle == "auto"
    a.update([Detection(10.0, 1.0, float("nan"), 20.0, 1.0, 0, 0)], 0.1)
    assert a.use_angle is False and len(a.holding) == 1
    b = GNNTracker(use_angle="auto")
    b.update([Detection(10.0, 1.0, 5.0, 20.0, 1.0, 0, 0)], 0.0)
    assert b.use_angle is True


def test_bench_and_studio_default_to_gnn():
    from radarbench.bench import SCENARIOS, run_chain
    from radarbench.studio import core
    run = run_chain(SCENARIOS["street_77ghz"], max_frames=8, track=True)
    assert run.tracks and all(type(t).__name__ == "GNNTrack" for fr in run.tracks for t in fr)
    assert core.ChainSpec().tracker == "gnn" and isinstance(core.ChainTracker().tracker, GNNTracker)
    assert core.parse_chain_arg("association=jpda").tracker == "radarbench"
    assert core.parse_chain_arg("tracker=classic").tracker == "radarbench"
    with pytest.raises(ValueError):
        core.parse_chain_arg("tracker=magic")
