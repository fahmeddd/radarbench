"""RadarBench's tracker against Stone Soup's on the SAME real detections (cross-check).

Stone Soup is an open-source tracking framework (Dstl, MIT licence), used here through the
optional backend :mod:`radarbench.tracking_stonesoup`. Both trackers get identical grouped
detections, so any difference comes from the tracker, not the detector. Scored with GOSPA
(localisation, missed objects and false tracks in one number) and against chance (tracks held
against the truth of another time). Held-out data only: the RadarBench settings were chosen on
``carrada.TUNING_SEQUENCES``. Skipped without Stone Soup or without the data under
$RADARBENCH_DATA_DIR (see docs/validation.md).
"""
import pytest

pytest.importorskip("stonesoup")

import radarbench as rbm  # noqa: E402
from radarbench.tracking_stonesoup import StoneSoupTracker  # noqa: E402
from radarbench.validation import carrada as CA  # noqa: E402
from radarbench.validation import raw_adc_awr1843 as G  # noqa: E402

CSEQ = {p.name: p for p in CA.sequences()}
HELD_OUT = "2020-02-28-12-17-57"  # one pedestrian and one cyclist
CAR = "2019-09-16-12-55-51"
GSEQ = {p.name: p for p in G.sequences()}
CYCLIST = "2019_04_09_bms1000"


def _ss_carrada():
    return StoneSoupTracker(sigma_a=2.0, range_std=0.1, velocity_std=0.2, use_angle=False, association="gnn",
                            min_points=5)


@pytest.mark.realdata
@pytest.mark.skipif(HELD_OUT not in CSEQ, reason="CARRADA held-out sequence not under RADARBENCH_DATA_DIR/carrada")
def test_carrada_people_radarbench_vs_stonesoup_same_detections():
    """People: both trackers about equal (GOSPA 0.85 vs 0.84); Stone Soup's initiation (5 updates in any
    window) covers the intermittently seen pedestrian a little better, at the price of more false tracks."""
    rb = CA.track_quality(CSEQ[HELD_OUT])
    ss = CA.track_quality(CSEQ[HELD_OUT], tracker=_ss_carrada())
    for res in (rb, ss):
        for cls in ("pedestrian", "cyclist"):
            assert res[cls]["tracked"] > res[cls]["tracked_chance"] + 0.3, (cls, res[cls])
    assert rb["false_per_frame_complete"] < ss["false_per_frame_complete"], (rb, ss)
    assert abs(rb["gospa"] - ss["gospa"]) < 0.1, (rb["gospa"], ss["gospa"])
    for cls in ("pedestrian", "cyclist"):
        assert rb[cls]["tracks_per_object"] <= 1.2, rb[cls]


@pytest.mark.realdata
@pytest.mark.skipif(CAR not in CSEQ, reason="CARRADA held-out car sequence not under RADARBENCH_DATA_DIR/carrada")
def test_carrada_car_radarbench_vs_stonesoup_same_detections():
    """A car echoes from several parts: Stone Soup has no extended-object merging or sidelobe blanking, so
    it carries more tracks per car and more false tracks; RadarBench's GOSPA is lower."""
    rb = CA.track_quality(CSEQ[CAR])
    ss = CA.track_quality(CSEQ[CAR], tracker=_ss_carrada())
    assert rb["car"]["tracks_per_object"] <= 1.2 < ss["car"]["tracks_per_object"], (rb["car"], ss["car"])
    assert rb["false_per_frame_complete"] < ss["false_per_frame_complete"]
    assert rb["gospa"] < ss["gospa"], (rb["gospa"], ss["gospa"])


@pytest.mark.realdata
@pytest.mark.skipif(CYCLIST not in GSEQ, reason="Gao et al. raw ADC cyclist sequence not present")
def test_gao_cyclist_radarbench_vs_stonesoup_same_detections():
    """Camera truth (independent). Measured: RadarBench covers 0.96 of the frames where the detector saw
    the cyclist, Stone Soup GNN 0.34; GOSPA 2.1 vs 5.8 m (it counts tracks on unlabelled things too)."""
    lab = G.read_labels(GSEQ[CYCLIST])
    # The record (section 10) was made with the chain's old per-peak error bars and the unguarded Tracker;
    # both are pinned here. With today's error bars Stone Soup GNN covers 0.98 and RadarBench 0.91
    # (docs/validation.md section 13): the old Stone Soup number was mostly its gate choking on them.
    old = rbm.PipelineSettings(uncertainty_model="crb")
    rb = G.run_chain(GSEQ[CYCLIST], cluster={"uncertainty": "spread"}, tracker=dict(G.ROBUST_TRACKER, iteration_guard=False),
                     settings=old)
    ss = G.run_chain(GSEQ[CYCLIST], cluster={"uncertainty": "spread"}, tracker=StoneSoupTracker(
        sigma_a=2.0, range_std=0.1, angle_std_deg=1.0, velocity_std=0.1, association="gnn", min_points=5), settings=old)
    t_rb = G.tracked_where_detected(rb.detections, rb.tracks, lab)
    t_ss = G.tracked_where_detected(ss.detections, ss.tracks, lab)
    assert t_rb["tracked"] >= 0.9 and t_rb["tracked"] > t_ss["tracked"], (t_rb, t_ss)
    assert t_rb["tracked_chance"] < 0.05
    assert G.track_gospa(rb.tracks, lab)["gospa"] < G.track_gospa(ss.tracks, lab)["gospa"]
    s = G.score(rb.tracks, lab, kind="tracks")
    assert abs(s["velocity_error_median"]) < 0.15 and s["velocity_sign_agrees"] > 0.9, s
