"""The pooling and bootstrap helpers behind the tracking tables (validation.tracking_scores)."""
import math

import numpy as np

from validation import tracking_scores as TS


def test_bootstrap_ratio_value_and_interval():
    # ten units, each 8 of 10 frames tracked: the ratio is exact and every resample gives the same
    v, lo, hi = TS.bootstrap_ratio([8] * 10, [10] * 10)
    assert v == lo == hi == 0.8
    # units that disagree give an interval that contains the value and is not degenerate
    rng = np.random.default_rng(3)
    den = rng.integers(20, 60, 30)
    num = np.round(den * rng.uniform(0.3, 1.0, 30))
    v, lo, hi = TS.bootstrap_ratio(num, den)
    assert lo < v < hi and v == num.sum() / den.sum()
    # it is a cluster bootstrap: treating every frame as independent would claim a narrower interval
    frames = np.concatenate([[1] * int(n) + [0] * int(d - n) for n, d in zip(num, den)])
    _, lo2, hi2 = TS.bootstrap_ratio(frames, np.ones(len(frames)))
    assert hi2 - lo2 < (hi - lo) / 2
    assert all(math.isnan(x) for x in TS.bootstrap_ratio([], []))


def test_object_passes_split_on_gaps():
    p = TS.object_passes([1, 2, 3, 20, 21, 50], gap=10)
    assert [p[k] for k in (1, 2, 3, 20, 21, 50)] == [0, 0, 0, 1, 1, 2]


def test_blocked_mean_per_frame():
    v, lo, hi = TS._blocked([1, 1, 0, 0, 2, 2], [0, 0, 1, 1, 2, 2], 500, 0)
    assert v == 1.0 and lo <= v <= hi


def test_final_exam_settings_match_the_committed_scoring():
    """The frozen final-exam file names the committed scoring function, and that function's defaults
    are the frozen scoring and tracker settings."""
    import importlib
    import inspect
    import json
    from pathlib import Path

    from validation import carrada as CA

    cfg = json.loads((Path(__file__).parent / "evidence/tracking/settings.json").read_text())
    # the frozen file keeps the name the module had before validation/ became its own folder
    mod, _, fn = cfg["scoring_function"].removeprefix("radarbench.").rpartition(".")
    f = getattr(importlib.import_module(mod), fn)
    assert f is TS.radarscenes_track_scores
    d = {k: v.default for k, v in inspect.signature(f).parameters.items()}
    sc = cfg["scoring"]
    assert (d["moving_mps"], d["on_m"], d["on_mps"], d["static_m"], d["gospa_cutoff"], d["chance_shift"]) == (
        sc["moving_mps"], sc["on_m"], sc["on_mps"], sc["static_m"], sc["gospa_cutoff_m"], sc["chance_shift"])
    assert {**TS.RS_TRACKER_BASE, **CA.ROBUST_TRACKING["tracker"]} == cfg["tracker"]
    assert CA.ROBUST_TRACKING["cluster"] == cfg["cluster"]


def test_ti_chance_shift_is_capped_for_short_recordings():
    """A recording shorter than the 210-frame shift is shifted by half its length, not round to itself."""
    from validation import raw_adc_awr1843 as G
    off, xs = G.CONVENTIONS["frame_offset"], G.CONVENTIONS["x_sign"]
    labels = {k: [(1, 0, xs * 0.0, 2.0 + 0.5 * k)] for k in range(21)}   # 21 frames: 210 % 21 == 0
    tr = G.truth(labels, xs)
    dets = {k + off: np.array([[r, 0.0, az, 20.0]]) for k, (r, az, _) in tr.items()}
    tracks = {k + off: np.array([[r, 0.0, az, 5.0]]) for k, (r, az, _) in tr.items()}
    res = G.tracked_where_detected(dets, tracks, labels)
    assert res["tracked"] == 1.0
    assert res["tracked_chance"] == 0.0      # shifted 10 frames = 5 m: never in the 1.5 m gate
    one = {0: labels[0]}
    assert math.isnan(G.tracked_where_detected(dets, tracks, one)["tracked_chance"])
