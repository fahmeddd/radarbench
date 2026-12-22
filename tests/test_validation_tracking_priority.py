"""Track-priority association and coasting-report limit (``carrada.PRIORITY_TRACKING``) on real data.

These tests re-run the numbers in docs/validation.md, section 10 ("Confirmation and reporting rules"):
the candidate settings against the current ones (``carrada.ROBUST_TRACKING``), on the same detections.
The candidate was chosen on the tuning data only (``benchmarks/tracking_confirmation_study.py``) and
scored once on the held-out data. Each dataset is skipped when it is not under $RADARBENCH_DATA_DIR.

Also checked here: the velocity of the tracks against the truth, pooled with 95 % cluster-bootstrap
intervals (``tracking_scores``), for every dataset.
"""
from pathlib import Path

import pytest

from radarbench.validation import carrada as CA
from radarbench.validation import raw_adc_awr1843 as G
from radarbench.validation import tracking_scores as TS

CSEQ = {p.name: p for p in CA.sequences()}
TUNE = [CSEQ[n] for n in CA.TUNING_SEQUENCES if n in CSEQ]
HELD = [p for n, p in sorted(CSEQ.items()) if n in CA.HELD_OUT_SEQUENCES]
RS_TUNE = TS.radarscenes_dir("sequence_1")
RS_HELD = [TS.radarscenes_dir(s) for s in ("sequence_10", "sequence_100")]
GSEQ = {p.name: p for p in G.sequences()}
TI = ("2019_04_09_pms1000", "2019_04_09_bms1000", "2019_04_09_cms1000")
approx = pytest.approx


def cov(res, cls):
    return res[cls]["coverage"][0]


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(len(TUNE) < 3, reason="CARRADA tuning sequences not under RADARBENCH_DATA_DIR/carrada")
def test_carrada_tuning_priority_vs_robust():
    old = TS.carrada_scores(TUNE, CA.ROBUST_TRACKING)
    new = TS.carrada_scores(TUNE, CA.PRIORITY_TRACKING)
    assert [round(cov(old, c), 3) for c in ("pedestrian", "cyclist", "car")] == [0.964, 0.961, 0.907]
    assert [round(cov(new, c), 3) for c in ("pedestrian", "cyclist", "car")] == [0.970, 0.966, 0.896]
    assert old["false_per_frame"][0] == approx(0.102, abs=5e-4) and new["false_per_frame"][0] == approx(0.097, abs=5e-4)
    assert new["gospa"][0] == approx(0.983, abs=5e-4) and new["gospa"][0] < old["gospa"][0]


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(len(HELD) < 5, reason="CARRADA held-out sequences not under RADARBENCH_DATA_DIR/carrada")
def test_carrada_held_out_priority_vs_robust_and_velocity():
    old = TS.carrada_scores(HELD, CA.ROBUST_TRACKING)
    new = TS.carrada_scores(HELD, CA.PRIORITY_TRACKING)
    assert [round(cov(old, c), 3) for c in ("pedestrian", "cyclist", "car")] == [0.661, 0.863, 0.908]
    assert [round(cov(new, c), 3) for c in ("pedestrian", "cyclist", "car")] == [0.696, 0.878, 0.928]
    assert old["false_per_frame"][0] == approx(0.119, abs=5e-4) and new["false_per_frame"][0] == approx(0.122, abs=5e-4)
    assert new["gospa"][0] == approx(1.004, abs=5e-4) and old["gospa"][0] == approx(1.003, abs=5e-4)
    for res in (old, new):
        for c in ("pedestrian", "cyclist", "car"):
            assert cov(res, c) > res[c]["chance"] + 0.4, (c, res[c])
            assert res[c]["tracks_per_object"][0] <= 1.1
            # radial velocity against the boxes' Doppler centre (labels made partly with the radar)
            med, lo, hi = res[c]["velocity_error_median"]
            assert lo <= med <= hi and abs(med) < 0.15 and res[c]["velocity_sign_agrees"] > 0.99, (c, res[c])
            assert res[c]["velocity_frames"] > 200


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(not all((p / "radar_data.h5").is_file() for p in RS_HELD),
                    reason="RadarScenes sequences 10 and 100 not present")
def test_radarscenes_held_out_priority_vs_robust():
    old = TS.radarscenes_track_scores(RS_HELD, CA.ROBUST_TRACKING)
    new = TS.radarscenes_track_scores(RS_HELD, CA.PRIORITY_TRACKING)
    assert round(cov(old, "car"), 3) == 0.684 and round(cov(new, "car"), 3) == 0.713
    for c in ("car", "large_vehicle", "pedestrian", "pedestrian_group", "two_wheeler", "other"):
        assert cov(new, c) > cov(old, c), c
        med, lo, hi = new[c]["velocity_error_ci"]
        assert abs(med) < 0.05 and new[c]["velocity_sign_agrees"] > 0.99, (c, new[c])
    assert old["false_per_scan"][0] == approx(0.619, abs=5e-4) and new["false_per_scan"][0] == approx(0.478, abs=5e-4)
    assert new["gospa"][0] == approx(3.462, abs=5e-4) and new["gospa"][0] < old["gospa"][0]


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(not (Path(RS_TUNE) / "radar_data.h5").is_file(), reason="RadarScenes sequence_1 not present")
def test_radarscenes_tuning_priority():
    new = TS.radarscenes_track_scores(RS_TUNE, CA.PRIORITY_TRACKING)
    assert round(cov(new, "car"), 3) == 0.830 and round(cov(new, "pedestrian"), 3) == 0.400
    assert new["false_per_scan"][0] == approx(0.282, abs=5e-4) and new["gospa"][0] == approx(1.694, abs=5e-4)


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(not all(n in GSEQ for n in TI), reason="Gao et al. raw ADC recordings not present")
def test_ti_priority_vs_robust_camera_velocity():
    want = {"2019_04_09_pms1000": (0.987, 0.985), "2019_04_09_bms1000": (0.957, 0.967),
            "2019_04_09_cms1000": (0.297, 0.384)}
    # before the antenna order was corrected: bms1000 0.958, cms1000 0.383; rounding alone gives either (section 18)
    for rec, (c_old, c_new) in want.items():
        old = TS.ti_scores(GSEQ[rec], G.ROBUST_TRACKER)
        new = TS.ti_scores(GSEQ[rec], CA.PRIORITY_TRACKING["tracker"])
        assert round(old["coverage"][0], 3) == c_old and round(new["coverage"][0], 3) == c_new, (rec, old, new)
        if rec != "2019_04_09_cms1000":  # the car moves radially in only 6-7 frames
            for res in (old, new):
                med, lo, hi = res["velocity_error_ci"]
                # against the camera's range rate: independent truth
                assert abs(med) < 0.06 and lo <= med <= hi and res["velocity_sign_agrees"] > 0.94, (rec, res)
                assert res["velocity_frames"] > 400


def _study():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "tracking_confirmation_study.py"
    spec = importlib.util.spec_from_file_location("tracking_confirmation_study", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(len(TUNE) < 3 or not (Path(RS_TUNE) / "radar_data.h5").is_file(),
                    reason="CARRADA tuning sequences or RadarScenes sequence_1 not present")
def test_confirmation_study_rows_reproduce():
    """Rows of the study table in docs/validation.md (tuning data): RadarScenes car coverage and false
    tracks per scan for M-of-N 4/5, 5/6 and 6/7 and the two limits."""
    st = _study()
    got = {label: (round(rs["car"]["coverage"][0], 3), round(rs["false_per_scan"][0], 3))
           for label, _, rs in st.study(quick=True) + st.study(only="limit")}
    assert got == {"M-of-N 4/5": (0.836, 0.529), "M-of-N 5/6": (0.810, 0.331), "M-of-N 6/7": (0.784, 0.218),
                   "limit: report from the 2nd hit": (0.889, 1.077),
                   "limit: report from the 1st detection": (0.955, 3.399)}
