"""Real-data evidence for the single-target filters (docs/validation.md, section 12; bar in
tests/evidence/filters_filterpy/bar.json, with amendment 1): TI AWR1843 raw ADC with camera truth.

Needs the Gao et al. recordings under ``RADARBENCH_DATA_DIR``. The quick tests use the two short held-out
recordings (cm1s000, cm1s014); ``RADARBENCH_RUN_LONG=1`` re-runs the full held-out comparison (A and B)
and checks the headline numbers and the decision in ``tests/evidence/filters_filterpy/results.json``. With FilterPy
importable, the port is also compared with FilterPy on the real measurement sequences.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from radarbench.validation import filters_ports as fp
from radarbench.validation import filters_real as fr

ROOT = os.environ.get("RADARBENCH_DATA_DIR", "")
HERE = Path(__file__).parent
RESULTS = json.loads((HERE / "evidence/filters_filterpy/results.json").read_text())
BAR = json.loads((HERE / "evidence/filters_filterpy/bar.json").read_text())
LONG = os.environ.get("RADARBENCH_RUN_LONG") == "1"
SHORT = ("2019_04_30_cm1s000", "2019_05_29_cm1s014")


def _need(*names):
    if not ROOT or any(fr.find_sequence(n) is None for n in names):
        pytest.skip(f"needs {names} under RADARBENCH_DATA_DIR")


def test_results_file_matches_the_bar():
    split = BAR["3_real_data"]["split"]
    assert list(fr.HELD_OUT) == split["held_out (decision)"] == RESULTS["real_data"]["held_out"]["recordings"]
    assert (
        list(fr.FINAL_EXAM)
        == split["final_exam (scored once, after the decision, for the chosen default and the old default)"]
    )
    assert fr.DEFAULT == "radarbench_ekf" and set(fr.CANDIDATES) == {"filterpy_ekf", "filterpy_ukf", "filterpy_imm"}
    d = RESULTS["real_data"]["decision"]
    assert d["default_stays"] is True and d["new_default"] is None
    assert d["A"]["new_default"] == "filterpy_ekf" and d["B"]["new_default"] is None and d["A_and_B_disagree"]
    assert "amendment_1" in BAR


def test_decision_follows_from_the_stored_scores():
    held = RESULTS["real_data"]["held_out"]
    tup = {k: {n: {m: (dict(v, ci=tuple(v["ci"])) if isinstance(v, dict) else v) for m, v in s.items()}
               for n, s in held[k].items()} for k in ("A", "B")}
    d = fr.decide_both(tup["A"], tup["B"])
    assert d["new_default"] is None and d["A"]["new_default"] == "filterpy_ekf" and d["B"]["new_default"] is None


@pytest.fixture(scope="module")
def short_dets():
    _need(*SHORT)
    return {s: fr.pipeline_detections(s) for s in SHORT}


@pytest.mark.realdata
def test_short_recordings_fixed_noise(short_dets):
    """Comparison B on the two short held-out recordings (cars): the numbers in the results file
    reproduce, RadarBench's plain EKF equals the FilterPy port sample by sample, and positions are far
    better than chance. (Cars are the hard case here: about 1 m/s radial-velocity error, as in section 11.)"""
    names = ("radarbench_ekf", "radarbench_ekf_plain", "filterpy_ekf", "filterpy_ukf", "filterpy_imm")
    samples = fr.collect(SHORT, short_dets.__getitem__, names=names, fixed_noise=True)
    by = {n: [s for s in samples if s["filter"] == n] for n in names}
    a = np.array([s["est"][:5] for s in by["radarbench_ekf_plain"]], float)
    b = np.array([s["est"][:5] for s in by["filterpy_ekf"]], float)
    assert np.max(np.abs(a - b)) <= 1e-9 * max(1.0, np.max(np.abs(b)))
    sc = fr.score(samples)
    want = RESULTS["real_data"]["quick_short_B"]["scores"]
    for n in names:
        for m in fr.METRICS:
            # rel=1e-3, not tighter: a CFAR decision that flips on another platform changes the detection set
            assert sc[n][m]["median"] == pytest.approx(want[n][m], rel=1e-3), (n, m)
            assert sc[n][m]["median"] < sc[n][m]["chance"], (n, m)
        assert sc[n]["position_error"]["median"] < 0.2 * sc[n]["position_error"]["chance"]


@pytest.mark.realdata
@pytest.mark.skipif(not fp.reference_available(), reason="FilterPy not importable")
def test_port_matches_filterpy_on_real_sequences(short_dets):
    out = fr.real_lockstep(SHORT, short_dets.__getitem__, fixed_noise=True)
    assert out["steps"] > 100 and not out["mismatches"], out


@pytest.mark.realdata
@pytest.mark.skipif(not LONG, reason="set RADARBENCH_RUN_LONG=1 for the full held-out re-run (minutes)")
def test_full_held_out_reproduces_the_results_file():
    _need(*fr.HELD_OUT)
    stored = RESULTS["real_data"]["held_out"]
    scores = {}
    for key, fixed in (("A", False), ("B", True)):
        s = fr.score(fr.collect(fr.HELD_OUT, fr.pipeline_detections, fixed_noise=fixed))
        scores[key] = s
        # Comparison A is chaotic for the default and the IMMs (ill-conditioned updates and likelihood
        # underflow amplify last-bit differences), so only its EKF and UKF medians are checked, and its decision.
        names = fr.FILTERS if key == "B" else ("filterpy_ekf", "filterpy_ukf", "radarbench_ekf_plain")
        for n in names:
            for m in fr.METRICS:
                assert s[n][m]["median"] == pytest.approx(stored[key][n][m]["median"], rel=1e-3), (key, n, m)
    d = fr.decide_both(scores["A"], scores["B"])
    assert d["new_default"] is None and d["A"]["new_default"] == RESULTS["real_data"]["decision"]["A"]["new_default"]
