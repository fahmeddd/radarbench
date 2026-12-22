"""Parity with Stone Soup GNN on held-out data (the tracking bar for stable, docs/validation.md section 10).

Re-runs the parity tables: the default tracker (frozen in tests/tracking_final_exam_settings.json), the
candidate ``carrada.PARITY_TRACKING`` (frozen in tests/tracking_final_exam_settings_parity.json) and Stone
Soup GNN, on identical detections, then applies ``tracking_scores.parity_check``. Also the ground-plane
grouping (``cluster_detections(space="xy")``) fed to both trackers on the TI recordings.

Stone Soup on RadarScenes takes about an hour per configuration on 2 CPU cores, so that test runs only with
RADARBENCH_RUN_LONG=1. Everything is skipped without Stone Soup or the data under $RADARBENCH_DATA_DIR.
"""
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("stonesoup")

from radarbench.validation import carrada as CA  # noqa: E402
from radarbench.validation import raw_adc_awr1843 as G  # noqa: E402
from radarbench.validation import tracking_scores as TS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FROZEN = json.loads((ROOT / "tests" / "tracking_final_exam_settings.json").read_text())
HELD = [p for p in CA.sequences() if p.name in CA.HELD_OUT_SEQUENCES]
GSEQ = {p.name: p for p in G.sequences()}
XY = {"uncertainty": "spread", "space": "xy", "method": "seeded", "xy_gap": 3.0}


def failures(ours, theirs):
    return sorted((r["metric"], r["cls"]) for r in TS.parity_check(ours, theirs) if not r["passed"])


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(len(HELD) < 5, reason="CARRADA held-out sequences not under RADARBENCH_DATA_DIR/carrada")
def test_carrada_parity_fails_on_people_coverage():
    tune = [p for p in CA.sequences() if p.name in CA.TUNING_SEQUENCES]
    ss_t = TS.carrada_scores(tune, CA.ROBUST_TRACKING, tracker_factory=TS.stonesoup_factory("carrada"))
    assert [round(ss_t[c]["coverage"][0], 3) for c in ("pedestrian", "cyclist", "car")] == [0.979, 0.975, 0.933]
    assert failures(TS.carrada_scores(tune, CA.PARITY_TRACKING), ss_t) == []   # the candidate, on tuning
    ours = TS.carrada_scores(HELD, CA.ROBUST_TRACKING)
    cand = TS.carrada_scores(HELD, CA.PARITY_TRACKING)
    ss = TS.carrada_scores(HELD, CA.ROBUST_TRACKING, tracker_factory=TS.stonesoup_factory("carrada"))
    assert round(ss["pedestrian"]["coverage"][0], 3) == 0.887 and round(ss["false_per_frame"][0], 3) == 0.278
    assert failures(ours, ss) == [("coverage", "car"), ("coverage", "cyclist"), ("coverage", "pedestrian")]
    assert failures(cand, ss) == [("coverage", "cyclist"), ("coverage", "pedestrian")]
    assert round(cand["pedestrian"]["coverage"][0], 3) == 0.781
    for res in (ours, cand, ss):
        for c in ("pedestrian", "cyclist", "car"):
            assert res[c]["coverage"][0] > res[c]["chance"] + 0.4


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(not all(n in GSEQ for n in ("2019_04_09_pms1000", "2019_04_09_bms1000", "2019_04_09_cms1000")),
                    reason="Gao et al. raw ADC recordings not present")
def test_ti_parity_and_ground_plane_grouping():
    want_cov = {"2019_04_09_pms1000": (0.987, 0.607, 0.987, 0.998), "2019_04_09_bms1000": (0.957, 0.343, 0.964, 0.979),
                "2019_04_09_cms1000": (0.297, 0.049, 0.670, 0.809)}
    # bms1000: 0.958 before the antenna order was corrected; rounding alone gives either (section 18)
    for rec, (c_ours, c_ss, c_ours_xy, c_ss_xy) in want_cov.items():
        sd = GSEQ[rec]
        ours = TS.ti_scores(sd, G.ROBUST_TRACKER)
        ss = TS.ti_scores(sd, TS.stonesoup_factory("ti")())
        ours_xy = TS.ti_scores(sd, G.ROBUST_TRACKER, cluster=XY)
        ss_xy = TS.ti_scores(sd, TS.stonesoup_factory("ti")(), cluster=XY)
        got = tuple(round(r["coverage"][0], 3) for r in (ours, ss, ours_xy, ss_xy))
        assert got == (c_ours, c_ss, c_ours_xy, c_ss_xy), (rec, got)
        assert failures(ours, ss) == [], rec           # default passes parity on every TI recording
        assert ours_xy["gospa"] < ours["gospa"], rec    # ground-plane grouping lowers GOSPA
        want_xy = [("coverage", "")] if rec == "2019_04_09_cms1000" else []
        assert failures(ours_xy, ss_xy) == want_xy, rec


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("RADARBENCH_RUN_LONG") != "1", reason="about 2 hours: set RADARBENCH_RUN_LONG=1")
@pytest.mark.skipif(not all((TS.radarscenes_dir(s) / "radar_data.h5").is_file() for s in ("sequence_10", "sequence_100")),
                    reason="RadarScenes sequences 10 and 100 not present")
def test_radarscenes_parity():
    seqs = [TS.radarscenes_dir(s) for s in ("sequence_10", "sequence_100")]
    default = {"tracker": FROZEN["tracker"], "cluster": FROZEN["cluster"]}
    ours = TS.radarscenes_track_scores(seqs, default)
    cand = TS.radarscenes_track_scores(seqs, CA.PARITY_TRACKING)
    ss = TS.radarscenes_track_scores(seqs, default, tracker_factory=TS.stonesoup_factory("radarscenes"))
    assert failures(ours, ss) == RS_OURS_FAIL
    assert failures(cand, ss) == RS_CAND_FAIL
    r3 = TS.radarscenes_track_scores(seqs, CA.ANYWINDOW_TRACKING)   # round 3, scored once
    assert round(r3["pedestrian"]["coverage"][0], 3) == 0.671 and round(r3["false_per_scan"][0], 3) == 0.922
    assert failures(r3, ss) == [("coverage", "pedestrian"), ("coverage", "pedestrian_group")]
    xy = {"tracker": FROZEN["tracker"], "cluster": XY}
    ours_xy = TS.radarscenes_track_scores(seqs, xy)
    ss_xy = TS.radarscenes_track_scores(seqs, xy, tracker_factory=TS.stonesoup_factory("radarscenes"))
    assert round(ss_xy["false_per_scan"][0], 3) == 0.775 and round(ss_xy["gospa"][0], 3) == 3.868
    assert ("false_tracks", "") not in failures(ours_xy, ss_xy) and ("gospa", "") not in failures(ours_xy, ss_xy)
    # the choice of the candidate, on the tuning sequence only (docs: "A parity candidate")
    tune = TS.radarscenes_dir("sequence_1")
    c_t = TS.radarscenes_track_scores(tune, CA.PARITY_TRACKING)
    s_t = TS.radarscenes_track_scores(tune, default, tracker_factory=TS.stonesoup_factory("radarscenes"))
    assert failures(c_t, s_t) == [("coverage", "other")] and s_t["other"]["objects"] == 3
    assert round(c_t["other"]["coverage"][0], 3) == 0.839


RS_OURS_FAIL = [("coverage", c) for c in ("car", "large_vehicle", "other", "pedestrian", "pedestrian_group",
                                          "two_wheeler")]
RS_CAND_FAIL = [("coverage", "pedestrian")]


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(not (TS.radarscenes_dir("sequence_1") / "radar_data.h5").is_file(), reason="RadarScenes sequence_1 not present")
def test_radarscenes_tuning_ground_plane_grouping():
    """Tuning sequence: grouping on the ground (seeded, 3 m) gives fewer tracks per object, fewer false tracks
    and a lower GOSPA, at a few points of large-vehicle coverage."""
    seq = TS.radarscenes_dir("sequence_1")
    old = TS.radarscenes_track_scores(seq, CA.ROBUST_TRACKING)
    new = TS.radarscenes_track_scores(seq, {"tracker": CA.ROBUST_TRACKING["tracker"], "cluster": XY})
    assert round(new["car"]["coverage"][0], 3) == 0.809 and round(new["large_vehicle"]["coverage"][0], 3) == 0.669
    assert round(new["large_vehicle"]["tracks_per_object"][0], 2) == 1.50 < old["large_vehicle"]["tracks_per_object"][0]
    assert round(new["false_per_scan"][0], 3) == 0.295 and round(new["gospa"][0], 3) == 1.658
