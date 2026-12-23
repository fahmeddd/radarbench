"""Evidence for the confirmation re-tune (docs/validation.md section 14; bar tests/evidence/track_confirmation/bar.json,
frozen candidate tests/evidence/track_confirmation/frozen.json, results tests/evidence/track_confirmation/results.json).

Without data: the bar's split is section 12's, the stored results give the recorded decision when the bar's
rule is applied to them (passed on tuning, failed on held-out on P1 only), and because it failed, the
defaults of both trackers are unchanged. With the TI AWR1843 recordings under ``RADARBENCH_DATA_DIR`` the
shortest held-out recording (cm1s000, 88 frames) is re-scored with today's defaults and the candidate.
"""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

import pytest

import radarbench as rb
from radarbench.tracking_gnn import GNNTracker, make_tracker
from radarbench.validation import confirmation_retune as CR
from radarbench.validation import filters_real as fr

HERE = Path(__file__).parent
BAR = json.loads((HERE / "evidence/track_confirmation/bar.json").read_text())
FROZEN = json.loads((HERE / "evidence/track_confirmation/frozen.json").read_text())
RES = json.loads((HERE / "evidence/track_confirmation/results.json").read_text())
ROOT = os.environ.get("RADARBENCH_DATA_DIR", "")
CLOSE = json.loads((HERE / "evidence/track_confirmation/close_pairs.json").read_text())
OPTIONS = ("confirm_score", "delete_score", "part_range")


def test_split_is_section_12s_and_the_bar_came_first():
    sp = BAR["data"]["ti"]["split"]
    assert sp["tuning (diagnosis and every iteration)"] == list(fr.DEVELOPMENT)
    assert sp["held_out (the decision, scored once after the candidate is frozen)"] == list(fr.HELD_OUT)
    assert sp["exam (scored once, after the decision)"] == list(fr.FINAL_EXAM)
    assert BAR["set"] < FROZEN["frozen"]            # same day, ISO times: the bar before the freeze


def test_stored_results_give_the_recorded_decision():
    for split, want in (("tuning", True), ("held_out", False), ("exam", False)):
        t = RES["ti"][split]
        got = CR.passes(t["radarbench_candidate"], t["radarbench_today"], BAR)
        assert got["all"] is want, split
        assert got == {k: v for k, v in RES["pass_rule"][split].items() if k != "G5_carrada"}, split
    held = RES["pass_rule"]["held_out"]
    assert [k for k, v in held.items() if not v and k != "all"] == ["P1_off_moving_short"]
    t = RES["ti"]["held_out"]
    drop = 1 - t["radarbench_candidate"]["off_moving_short"][0] / t["radarbench_today"]["off_moving_short"][0]
    assert 0.25 < drop < BAR["pass_rule"]["numbers"]["drop"]          # -30 %, the bar asked for -40 %
    assert RES["pass_rule"]["exam"]["P1_off_moving_short"] and not RES["pass_rule"]["exam"]["P2_duplicates"]


def test_failed_bar_leaves_both_defaults_unchanged_and_the_candidate_reachable():
    sig = inspect.signature(rb.Tracker)
    assert all(sig.parameters[o].default is None for o in OPTIONS)
    gsig = inspect.signature(GNNTracker)
    assert all(gsig.parameters[o].default is None for o in OPTIONS)
    assert make_tracker("gnn")._scored is False
    kw = FROZEN["radarbench_tracker"]["candidate_options"]
    t = rb.Tracker(**kw)
    assert (t.confirm_score, t.delete_score, t.part_range, t.part_db) == (13.7, -2.3, 1.0, 6.0)
    assert GNNTracker(**FROZEN["gnn_opt_in"]["candidate_options"])._scored


def test_static_scenery_is_reported_not_counted_as_false():
    """The off-object tracks are stored split four ways, and the static persistent ones are not in the rule."""
    for split in ("tuning", "held_out", "exam"):
        p = RES["ti"][split]["radarbench_today"]
        parts = sum(p[k][0] for k in ("off_static_short", "off_static_persistent", "off_moving_short",
                                      "off_moving_persistent"))
        assert abs(parts - p["off_object"][0]) < 1e-3
    assert "static" not in BAR["pass_rule"]["P1"].lower().replace("moving", "")


def test_gnn_opt_in_never_costs_coverage():
    for split in ("tuning", "held_out", "exam"):
        t = RES["ti"][split]
        for c in ("person", "cyclist", "car"):
            assert t["gnn_opt_in"][c]["coverage"][0] >= t["gnn_today"][c]["coverage"][0] - 0.005, (split, c)
        assert t["gnn_opt_in"]["all"]["duplicates_per_object"][0] < t["gnn_today"]["all"]["duplicates_per_object"][0]


def test_close_pairs_counts_one_track_for_one_object():
    """Two people 0.8 m apart, a third far away: one track near the pair covers both by 'any track near', but
    only one of them has a track of their own."""
    row = lambda i, x: (i, "person", x, 10.0, 0.0, 0.0, 0.0)  # noqa: E731
    objs = {0: [row(1, 0.0), row(2, 0.8), row(3, 8.0)]}
    one, two = [(1, 0.1, 10.0)], [(1, 0.1, 10.0), (2, 0.9, 10.0)]
    assert CR.close_pairs({2: []}, {2: one}, objs) == (1, 2)
    assert CR.close_pairs({2: []}, {2: two}, objs) == (2, 2)
    assert CR.close_pairs({2: []}, {2: []}, objs) == (0, 2)


def test_stored_close_pairs_show_the_part_rule_loss_and_not_the_score_test():
    t = CLOSE["radarbench"]["tuning"]
    assert (t["today"], t["score_test_only"], t["part_rule_only"]) == ([434, 516], [433, 516], [283, 516])
    assert CLOSE["gnn"]["tuning"]["today"][0] - CLOSE["gnn"]["tuning"]["part_rule_only"][0] > 100
    h = CLOSE["separate_rules_radarbench"]["held_out"]
    assert h["frozen_candidate"]["off_moving_short"] == pytest.approx(
        RES["ti"]["held_out"]["radarbench_candidate"]["off_moving_short"][0], abs=1e-3)


def test_the_decision_does_not_hang_on_rounding():
    """Stored runs with +-2e-5 deg of angle jitter: P1 fails and everything else passes, for every seed."""
    runs = json.loads((HERE / "evidence/track_confirmation/sensitivity.json").read_text())["runs"]
    assert [r["seed"] for r in runs] == [None, 0, 1, 2, 3, 4]
    recorded = RES["ti"]["held_out"]
    for name, key in (("today", "radarbench_today"), ("candidate", "radarbench_candidate")):
        assert runs[0][name]["P1"] == pytest.approx(recorded[key]["off_moving_short"][0], abs=1e-3)
        assert runs[0][name]["P2"] == pytest.approx(recorded[key]["all"]["duplicates_per_object"][0], abs=1e-3)
    for r in runs:
        assert r["failed"] == ["P1_off_moving_short"]
        assert -0.32 < r["P1_change"] < -0.28 and -0.45 < r["P2_change"] < -0.42


@pytest.mark.realdata
@pytest.mark.slow
def test_close_pairs_reproduce_on_the_recording_with_the_loss():
    name = "2019_05_09_mlms003"
    if not ROOT or fr.find_sequence(name) is None:
        pytest.skip(f"needs {name} under RADARBENCH_DATA_DIR")
    from radarbench.validation import raw_adc_awr1843 as G
    d, objs = CR.detections(name), CR.truth(name)
    for key, kw in (("today", {}), ("part_rule_only", {"part_range": 1.0, "part_db": 6.0})):
        tracks = CR.run(d, rb.Tracker(**CR.TI_NOISE, **G.ROBUST_TRACKER, **kw))
        assert list(CR.close_pairs(d, tracks, objs)) == CLOSE["per_recording_mlms003"]["radarbench"][key], key


@pytest.mark.realdata
def test_rescore_the_short_held_out_recording():
    name = "2019_04_30_cm1s000"
    if not ROOT or fr.find_sequence(name) is None:
        pytest.skip(f"needs {name} under RADARBENCH_DATA_DIR")
    from radarbench.validation import raw_adc_awr1843 as G
    d = CR.detections(name)
    for key, kw in (("radarbench_today", {}),
                    ("radarbench_candidate", FROZEN["radarbench_tracker"]["candidate_options"])):
        rec = CR.records(name, d, CR.run(d, rb.Tracker(**CR.TI_NOISE, **G.ROBUST_TRACKER, **kw)), CR.truth(name))
        p = CR.pooled([rec], n_boot=200)
        want = RES["recheck_cm1s000"][key]
        assert p["off_object"][0] == pytest.approx(want["off_object"], abs=1e-3), key
        assert p["off_moving_short"][0] == pytest.approx(want["off_moving_short"], abs=1e-3), key
        assert p["all"]["coverage"][0] == pytest.approx(want["coverage_all"], abs=1e-3), key
        assert p["all"]["duplicates_per_object"][0] == pytest.approx(want["duplicates_all"], abs=1e-3), key
        assert p["gospa"][0] == pytest.approx(want["gospa"], abs=1e-3), key
