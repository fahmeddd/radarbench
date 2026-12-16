"""Round 3: the people coverage gap to Stone Soup GNN (docs/validation.md, section 10, round 3).

Re-runs: the cause table and component swaps on the 12 CARRADA tuning sequences
(``benchmarks/tracking_gap_study.py``), the tuning parity of the frozen candidate
(``carrada.ANYWINDOW_TRACKING``, tests/tracking_final_exam_settings_r3.json), and its single scoring on the
untouched round-3 CARRADA exam set and the TI held-out recordings. The round-3 CARRADA sequences are looked
up by name under $RADARBENCH_DATA_DIR/carrada/Carrada and, if set, $RADARBENCH_CARRADA_EXTRA_DIR/carrada/Carrada.
Skipped without Stone Soup or the data. The RadarScenes parts (Stone Soup takes about an hour) are in
tests/test_validation_tracking_parity.py behind RADARBENCH_RUN_LONG=1.
"""
import importlib.util
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("stonesoup")

from radarbench.validation import carrada as CA  # noqa: E402
from radarbench.validation import raw_adc_awr1843 as G  # noqa: E402
from radarbench.validation import tracking_scores as TS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R3 = json.loads((ROOT / "tests" / "tracking_final_exam_settings_r3.json").read_text())
CAND = {"tracker": R3["tracker"], "cluster": R3["cluster"]}
_roots = [None] + [r for r in (os.environ.get("RADARBENCH_CARRADA_EXTRA_DIR"),) if r]
SEQ = {p.name: p for root in _roots for p in CA.sequences(root)}
TUNE = [SEQ[n] for n in CA.TUNING_SEQUENCES + CA.ROUND3_TUNING_SEQUENCES if n in SEQ]
EXAM = [SEQ[n] for n in CA.ROUND3_EXAM_SEQUENCES if n in SEQ]
GSEQ = {p.name: p for p in G.sequences()}
need_tune = pytest.mark.skipif(len(TUNE) < 12, reason="the 12 CARRADA tuning sequences of round 3 are not present")


def failures(ours, theirs):
    return sorted((r["metric"], r["cls"]) for r in TS.parity_check(ours, theirs) if not r["passed"])


def _study():
    spec = importlib.util.spec_from_file_location("tracking_gap_study", ROOT / "benchmarks" / "tracking_gap_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_round3_settings_match_the_constant():
    assert R3["tracker"] == CA.ANYWINDOW_TRACKING["tracker"] and R3["cluster"] == CA.ANYWINDOW_TRACKING["cluster"]
    assert list(CA.ROUND3_EXAM_SEQUENCES) == R3["exam"]["carrada"]
    assert not set(CA.ROUND3_EXAM_SEQUENCES) & set(CA.ROUND3_TUNING_SEQUENCES + CA.TUNING_SEQUENCES + CA.HELD_OUT_SEQUENCES)


@pytest.mark.realdata
@pytest.mark.slow
@need_tune
def test_cause_table_and_swaps_on_tuning():
    st = _study()
    cnt, tot = st.causes(TUNE)
    assert tot[("pedestrian", False, True)] == 34 and tot[("cyclist", False, True)] == 32
    assert cnt[("pedestrian", "d")] == 30 and cnt[("cyclist", "d")] == 32 and cnt[("pedestrian", "a")] == 0
    sw = st.swaps(TUNE)
    r = sw["Stone Soup confirmation (5 hits in any window, confirmed first)"]
    assert [round(r[c]["coverage"][0], 3) for c in ("pedestrian", "cyclist")] == [0.939, 0.909]
    assert [round(sw["Stone Soup GNN"][c]["coverage"][0], 3) for c in ("pedestrian", "cyclist")] == [0.953, 0.919]


@pytest.mark.realdata
@pytest.mark.slow
@need_tune
def test_candidate_passes_parity_on_carrada_tuning():
    ss = TS.carrada_scores(TUNE, CA.ROBUST_TRACKING, tracker_factory=TS.stonesoup_factory("carrada"))
    assert failures(TS.carrada_scores(TUNE, CAND), ss) == []
    assert failures(TS.carrada_scores(TUNE, CA.ROBUST_TRACKING), ss) == [
        ("coverage", "car"), ("coverage", "cyclist"), ("coverage", "pedestrian")]


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(len(EXAM) < 4, reason="the round-3 CARRADA exam sequences are not present")
def test_single_scoring_on_the_round3_carrada_exam():
    default = TS.carrada_scores(EXAM, CA.ROBUST_TRACKING)
    cand = TS.carrada_scores(EXAM, CAND)
    ss = TS.carrada_scores(EXAM, CA.ROBUST_TRACKING, tracker_factory=TS.stonesoup_factory("carrada"))
    assert [round(cand[c]["coverage"][0], 3) for c in ("pedestrian", "cyclist", "car")] == [0.813, 0.894, 0.901]
    assert [round(ss[c]["coverage"][0], 3) for c in ("pedestrian", "cyclist", "car")] == [0.877, 0.894, 0.944]
    assert failures(cand, ss) == [("coverage", "car"), ("coverage", "pedestrian")]
    assert failures(default, ss) == [("coverage", "car"), ("coverage", "cyclist"), ("coverage", "pedestrian")]
    assert round(cand["false_per_frame"][0], 3) == 0.233 and round(ss["false_per_frame"][0], 3) == 0.333
    for res in (default, cand, ss):
        for c in ("pedestrian", "cyclist", "car"):
            assert res[c]["coverage"][0] > res[c]["chance"] + 0.4, (c, res[c])


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(not all(n in GSEQ for n in ("2019_04_09_pms1000", "2019_04_09_bms1000", "2019_04_09_cms1000")),
                    reason="Gao et al. raw ADC recordings not present")
def test_single_scoring_on_ti():
    want = {"2019_04_09_pms1000": (0.997, []), "2019_04_09_bms1000": (0.974, [("tracks_per_object", "")]),
            "2019_04_09_cms1000": (0.535, [("tracks_per_object", "")])}
    for rec, (cov, fails) in want.items():
        cand = TS.ti_scores(GSEQ[rec], dict(CAND["tracker"]))
        ss = TS.ti_scores(GSEQ[rec], TS.stonesoup_factory("ti")())
        assert round(cand["coverage"][0], 3) == cov and failures(cand, ss) == fails, (rec, cand)
