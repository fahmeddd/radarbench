"""Real-data evidence for 3-D point clouds (docs/validation.md, section 17; bar in
``tests/point_cloud_coloradar_bar.json``): ColoRadar, raw AWR1843 samples beside a lidar, the rig's poses and the
board's own points.

Needs ``coloradar/<sequence>.zip`` and ``coloradar/calib/`` under ``RADARBENCH_DATA_DIR``. The quick test scores a third of
the blocks of one held-out recording; ``RADARBENCH_RUN_LONG=1`` re-runs all tuning and held-out recordings (about 13
minutes) and must give the numbers of ``tests/point_cloud_coloradar_results.json``, the missed rule included.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from radarbench.validation import point_cloud_coloradar as cr

ROUNDS = json.loads((Path(__file__).parent / "point_cloud_coloradar_results.json").read_text())["rounds"]
RESULTS = ROUNDS["1"]
LONG = os.environ.get("RADARBENCH_RUN_LONG") == "1"


def _need(names):
    paths = [cr.find(n) for n in names]
    if any(p is None for p in paths):
        pytest.skip(f"needs coloradar/{names} under RADARBENCH_DATA_DIR")
    return paths


@pytest.mark.realdata
def test_one_held_out_recording():
    """edgar_classroom_run0, every third block: the points agree with the lidar and with the rig's motion far above
    chance, no worse than the board's own, and the TI-style chain gives back the board's list."""
    (path,) = _need(["2_23_2021_edgar_classroom_run0"])
    rec = cr.Recording(path)
    lag = cr.board_lag(rec, step=12)
    assert max(lag, key=lag.get) == cr.BOARD_LAG and lag[cr.BOARD_LAG] > 0.9 > 0.5 > lag[0]
    c = cr.collect(path, every=3)
    mine = cr.Table([c], "radarbench", cr.candidate_quality_db())
    s = cr.summary(mine, n_boot=100)
    assert s["support"]["value"] > 0.8 > 0.5 > s["support"]["chance"]
    assert s["velocity_median_abs"]["value"] < 0.1 < 0.25 < s["velocity_median_abs"]["chance"]
    for h in ("height_up", "height_down"):
        assert s[h]["minus_mirrored"]["value"] > 0.1
        assert s[h]["minus_level"]["value"] > 0.0
    assert s["side"]["minus_mirrored"]["value"] > 0.4
    v = cr.versus(mine, cr.Table([c], "board"), n_boot=100)
    assert v["unsupported_share_difference"]["value"] < 0.0
    assert v["supported_cells_ratio"]["value"] > 0.85
    assert v["velocity_median_difference"]["value"] < 0.01
    a = cr.agreement([c], n_boot=100)
    assert a["board_cells_found"]["value"] > 0.98 and a["board_points_found"]["value"] > 0.85 > 0.2 > a["chance"]


def same(a, b, where):
    if isinstance(b, dict):
        assert set(a) == set(b), where
        for k in b:
            same(a[k], b[k], f"{where}/{k}")
    elif isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    elif isinstance(b, (int, float)) and not isinstance(b, bool):
        assert a == pytest.approx(b, abs=max(2e-3, 2e-3 * abs(b)), nan_ok=True), where
    else:
        assert a == b, where


@pytest.mark.realdata
@pytest.mark.skipif(not LONG, reason="set RADARBENCH_RUN_LONG=1 (about 13 minutes)")
@pytest.mark.parametrize("role", ["tuning", "held_out"])
def test_every_stored_number(role):
    paths = _need(cr.split()["roles"][role])
    got = cr.evaluate([cr.collect(p, rec_index=i) for i, p in enumerate(paths)])

    same(got, RESULTS[role]["scores"], role)
    failed = [v[0] for v in cr.judge(got) if not v[1]]
    assert failed == [f[0] for f in RESULTS[role]["failed"]]


@pytest.mark.realdata
@pytest.mark.skipif(not LONG, reason="set RADARBENCH_RUN_LONG=1 (about a minute per recording)")
def test_the_speed_check_of_heights_and_the_other_after_the_fact_numbers():
    """Held-out: the bar's checks of the truth, the range error with and without the 0.4 m cut, and the two speed rules taken
    apart, as stored; and most of the speed error is common to all points of a frame."""
    paths = _need(cr.split()["roles"]["held_out"])
    recs = [cr.Recording(p) for p in paths]
    c = [cr.collect(p, rec_index=i) for i, p in enumerate(paths)]
    want = RESULTS["held_out_after_scoring"]
    same(cr.prechecks(paths), want["prechecks"], "prechecks")
    same(cr.range_error_medians(c), want["range_error_medians"], "range")
    same(cr.speed_check_of_heights(recs, c), want["speed_check_of_heights"], "speed")
    for rec, one in zip(recs, c):
        s = cr.self_fitted_speed(rec, one)
        assert s["median_abs_self_fitted_mps"] < 0.03 < 0.05 < s["median_abs_pose_mps"]


@pytest.mark.parametrize("role, missed", [("held_out_round_2", 0), ("exam", 4)])
def test_round_2_verdict_follows_from_the_stored_scores(role, missed):
    """No data needed: the stored scores against the committed second bar give the stored verdict."""
    got = cr.judge_round2(ROUNDS["2"][role]["scores"])
    assert len(got) == ROUNDS["2"][role]["rules"]
    assert [v[0] for v in got if not v[1]] == [f[0] for f in ROUNDS["2"][role]["failed"]]
    assert sum(not v[1] for v in got) == missed


@pytest.mark.realdata
@pytest.mark.skipif(not LONG, reason="set RADARBENCH_RUN_LONG=1 (about 5 minutes per recording)")
@pytest.mark.parametrize("role", ["held_out_round_2", "exam"])
def test_round_2_every_stored_number(role):
    same(cr.evaluate_round2(_need(cr.split()["roles"][role])), ROUNDS["2"][role]["scores"], role)


@pytest.mark.parametrize("role", ["held_out_round_3", "exam_round_3"])
def test_round_3_verdict_follows_from_the_stored_scores(role):
    got = cr.judge_round3(ROUNDS["3"][role]["scores"])
    assert len(got) == ROUNDS["3"][role]["rules"] == 124 and not ROUNDS["3"][role]["failed"]
    assert all(v[1] for v in got), [v for v in got if not v[1]]


def test_the_third_bar_loosens_nothing():
    first, second, third = cr.bar(), cr.bar(Path(cr.__file__).parents[2] / cr.BAR2_FILE), cr.bar(Path(cr.__file__).parents[2] / cr.BAR3_FILE)
    assert third["added_rules"] == second["added_rules"] and third["dropped_rules"] == second["dropped_rules"]
    assert third["tightened_rules"]["pooled"]["support_low"] > first["rules"]["pooled"]["support_low"]
    k = "unsupported_share_difference_high"
    assert third["tightened_rules"]["against_the_board"][k] < first["rules"]["against_the_board"][k]


@pytest.mark.realdata
@pytest.mark.skipif(not LONG, reason="set RADARBENCH_RUN_LONG=1 (about 3 minutes per recording)")
@pytest.mark.parametrize("role", ["held_out_round_3", "exam_round_3"])
def test_round_3_every_stored_number(role):
    same(cr.evaluate_round3(_need(cr.split()["roles_round_3"][role])), ROUNDS["3"][role]["scores"], role)
