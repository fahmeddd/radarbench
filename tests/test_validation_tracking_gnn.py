"""The Stone Soup GNN port on real data (docs/validation.md, section 10, "A port of Stone Soup's GNN tracker").

* ``test_port_scores_*`` re-run the port's real-data numbers (CARRADA held-out and round-3 exam, TI
  AWR1843). They need the data only, not Stone Soup.
* ``test_port_equals_stonesoup_*`` run the port and real Stone Soup in lockstep on identical detections
  (validation.gnn_equivalence) and require the bar of tests/evidence/gnn_port/equivalence_bar.json:
  no frame with a different track count, assignment, state or covariance. They need Stone Soup and the
  data; the full sweep (all 21 CARRADA sequences, 3 TI recordings x 2 groupings, RadarScenes 1, 10 and
  100, about 3 hours on 2 CPU cores) runs with RADARBENCH_RUN_LONG=1.
"""
import importlib.util
import os
import warnings

import pytest

from validation import carrada as CA
from validation import raw_adc_awr1843 as G
from validation import tracking_scores as TS

_EXTRA = os.environ.get("RADARBENCH_CARRADA_EXTRA_DIR")
_roots = [None] + [r for r in (_EXTRA,) if r]
SEQ = {p.name: p for root in _roots for p in CA.sequences(root)}
EXTRA_NOTE = ""
if _EXTRA and not CA.sequences(_EXTRA):
    EXTRA_NOTE = (f" RADARBENCH_CARRADA_EXTRA_DIR={_EXTRA!r} is set but has no CARRADA sequences: it must point at "
                  "the folder that contains carrada/ (i.e. <dir>/carrada/Carrada/<sequence>).")
    warnings.warn(EXTRA_NOTE.strip(), stacklevel=1)
HELD = [SEQ[n] for n in CA.HELD_OUT_SEQUENCES if n in SEQ]
EXAM = [SEQ[n] for n in CA.ROUND3_EXAM_SEQUENCES if n in SEQ]
GSEQ = {p.name: p for p in G.sequences()}
TI = ("2019_04_09_pms1000", "2019_04_09_bms1000", "2019_04_09_cms1000")
XY = {"uncertainty": "spread", "space": "xy", "method": "seeded", "xy_gap": 3.0}
HAVE_SS = importlib.util.find_spec("stonesoup") is not None
need_ss = pytest.mark.skipif(not HAVE_SS, reason="needs the optional stonesoup package")
need_ti = pytest.mark.skipif(not all(n in GSEQ for n in TI), reason="TI AWR1843 recordings not present")


def r3(x):
    return round(float(x), 3)


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(len(HELD) < 5 or len(EXAM) < 4,
                    reason="CARRADA held-out and round-3 exam sequences not present." + EXTRA_NOTE)
def test_port_scores_carrada():
    held = TS.carrada_scores(HELD, CA.ROBUST_TRACKING, tracker_factory="gnn")
    assert [r3(held[c]["coverage"][0]) for c in ("pedestrian", "cyclist", "car")] == [0.887, 0.935, 0.930]
    assert r3(held["false_per_frame"][0]) == 0.288 and r3(held["gospa"][0]) == 1.354
    assert round(held["car"]["tracks_per_object"][0], 2) == 1.57
    # scored before CARRADA was read the right way round (docs/validation/10_tracking.md): may move by about 0.01
    exam = TS.carrada_scores(EXAM, CA.ROBUST_TRACKING, tracker_factory="gnn")
    assert [r3(exam[c]["coverage"][0]) for c in ("pedestrian", "cyclist", "car")] == [0.877, 0.894, 0.944]
    assert r3(exam["false_per_frame"][0]) == 0.333 and r3(exam["gospa"][0]) == 1.188
    for res in (held, exam):
        for c in ("pedestrian", "cyclist", "car"):
            assert res[c]["coverage"][0] > res[c]["chance"] + 0.6
        assert res["false_per_frame"][0] > 0.1      # the absolute bar is not met


@pytest.mark.realdata
@pytest.mark.slow
@need_ti
def test_port_scores_ti():
    want = {"2019_04_09_pms1000": (0.607, 0.998), "2019_04_09_bms1000": (0.343, 0.979),
            "2019_04_09_cms1000": (0.049, 0.809)}
    for rec, (spread, xy) in want.items():
        a = TS.ti_scores(GSEQ[rec], "gnn")
        b = TS.ti_scores(GSEQ[rec], "gnn", cluster=XY)
        assert (r3(a["coverage"][0]), r3(b["coverage"][0])) == (spread, xy), rec
    pm = TS.ti_scores(GSEQ["2019_04_09_pms1000"], "gnn", cluster=XY)
    assert abs(pm["velocity_error_ci"][0]) < 0.1 and pm["velocity_error_ci"][1] < 0 < pm["velocity_error_ci"][2]


def _lockstep(dataset):
    from radarbench.tracking_gnn import GNNTracker
    from radarbench.tracking_stonesoup import StoneSoupTracker
    from validation.gnn_equivalence import Lockstep
    kw = TS._comparison_settings(dataset)
    made = []

    def make():
        made.append(Lockstep(StoneSoupTracker(**kw, min_points=5), GNNTracker(**kw, min_points=5)))
        return made[-1]
    return make, made


def _assert_equal(made):
    from validation.gnn_equivalence import merge_stats
    st = merge_stats([m.stats for m in made])
    assert st["frames"] > 0 and st["tracks_compared"] > 0
    assert {k: st[k] for k in ("count", "assign", "state", "cov", "outputs")} == dict.fromkeys(
        ("count", "assign", "state", "cov", "outputs"), 0), st["first"]
    return st


@pytest.mark.realdata
@pytest.mark.slow
@need_ss
@pytest.mark.skipif("2019-09-16-13-11-12" not in SEQ, reason="CARRADA sequence 2019-09-16-13-11-12 not present")
def test_port_equals_stonesoup_carrada_one_sequence():
    make, made = _lockstep("carrada")
    ss = TS.carrada_scores([SEQ["2019-09-16-13-11-12"]], CA.ROBUST_TRACKING, tracker_factory=make)
    _assert_equal(made)
    port = TS.carrada_scores([SEQ["2019-09-16-13-11-12"]], CA.ROBUST_TRACKING, tracker_factory="gnn")
    assert port == ss


@pytest.mark.realdata
@pytest.mark.slow
@need_ss
@need_ti
def test_port_equals_stonesoup_ti_one_recording():
    make, made = _lockstep("ti")
    ss = TS.ti_scores(GSEQ["2019_04_09_pms1000"], make())
    _assert_equal(made)
    assert TS.ti_scores(GSEQ["2019_04_09_pms1000"], "gnn") == ss


@pytest.mark.realdata
@pytest.mark.slow
@need_ss
@pytest.mark.skipif(os.environ.get("RADARBENCH_RUN_LONG") != "1", reason="about 3 hours: set RADARBENCH_RUN_LONG=1")
def test_port_equals_stonesoup_everywhere():
    names = CA.TUNING_SEQUENCES + CA.HELD_OUT_SEQUENCES + CA.ROUND3_TUNING_SEQUENCES + CA.ROUND3_EXAM_SEQUENCES
    make, made = _lockstep("carrada")
    TS.carrada_scores([SEQ[n] for n in names if n in SEQ], CA.ROBUST_TRACKING, tracker_factory=make)
    _assert_equal(made)
    for rec in (r for r in TI if r in GSEQ):
        for cl in (None, XY):
            make, made = _lockstep("ti")
            TS.ti_scores(GSEQ[rec], make(), cluster=cl)
            _assert_equal(made)
    import json
    from pathlib import Path
    frozen = json.loads((Path(__file__).parent / "evidence/tracking/settings.json").read_text())
    for seqs, cl in ((["sequence_1"], frozen["cluster"]), (["sequence_10", "sequence_100"], frozen["cluster"]),
                     (["sequence_10", "sequence_100"], XY)):
        dirs = [TS.radarscenes_dir(s) for s in seqs]
        if not all((d / "radar_data.h5").is_file() for d in dirs):
            continue
        make, made = _lockstep("radarscenes")
        TS.radarscenes_track_scores(dirs, {"tracker": frozen["tracker"], "cluster": cl}, tracker_factory=make)
        _assert_equal(made)
