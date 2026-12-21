"""Evidence for the confirmation re-tune (docs/validation.md section 14; bar tests/confirmation_retune_bar.json,
frozen candidate tests/confirmation_retune_frozen.json, results tests/confirmation_retune_results.json).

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
BAR = json.loads((HERE / "confirmation_retune_bar.json").read_text())
FROZEN = json.loads((HERE / "confirmation_retune_frozen.json").read_text())
RES = json.loads((HERE / "confirmation_retune_results.json").read_text())
ROOT = os.environ.get("RADARBENCH_DATA_DIR", "")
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
