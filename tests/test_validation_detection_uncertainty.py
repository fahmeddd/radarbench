"""Evidence for the per-detection error bars (docs/validation.md section 13; bar in
tests/evidence/detection_uncertainty/bar.json, results in tests/evidence/detection_uncertainty/results.json).

The first tests need no data: the stored results satisfy the bar, the floors in the pipeline are the ones
fitted on the tuning recordings, and the split is section 12's. With the TI AWR1843 recordings under
``RADARBENCH_DATA_DIR`` the two short held-out recordings are re-scored; ``RADARBENCH_RUN_LONG=1`` re-runs the
whole held-out calibration (about 8 minutes on 2 cores).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

import radarbench as rb
from radarbench import pipeline as P
from radarbench.validation import detection_uncertainty as du
from radarbench.validation import filters_real as fr

HERE = Path(__file__).parent
BAR = json.loads((HERE / "evidence/detection_uncertainty/bar.json").read_text())
RES = json.loads((HERE / "evidence/detection_uncertainty/results.json").read_text())
ROOT = os.environ.get("RADARBENCH_DATA_DIR", "")
LONG = os.environ.get("RADARBENCH_RUN_LONG") == "1"
FLOORS = {"range": P.RANGE_STD_FLOOR, "velocity": P.VELOCITY_STD_FLOOR, "angle": P.ANGLE_STD_FLOOR_DEG}


def _need(*names):
    if not ROOT or any(fr.find_sequence(n) is None for n in names):
        pytest.skip(f"needs {names} under RADARBENCH_DATA_DIR")


def test_split_is_section_12s():
    sp = BAR["data"]["split"]
    assert sp["tuning (floors fitted here only)"] == list(fr.DEVELOPMENT)
    assert sp["held_out (decision)"] == list(fr.HELD_OUT)
    assert sp["exam (scored once, after the decision)"] == list(fr.FINAL_EXAM)


def test_pipeline_floors_are_the_tuned_ones_rounded_up():
    used = RES["floors"]["used"]
    assert (used["range_m"], used["velocity_mps"], used["angle_deg"]) == tuple(FLOORS.values())
    for q, f in RES["floors"]["fitted_exact"].items():
        assert f <= FLOORS[q] < f * 1.1 + 1e-9, q          # rounded up, to two significant figures
        assert float(f"{FLOORS[q]:.2g}") == FLOORS[q]
    s = rb.PipelineSettings()
    assert s.uncertainty_model == "extended"
    assert (s.range_std_floor, s.velocity_std_floor, s.angle_std_floor_deg) == tuple(FLOORS.values())


def test_stored_results_meet_the_bar():
    """Held-out (the decision) and exam, range and velocity: RMS of error / error bar in [0.7, 1.5] and
    90-99 % within two error bars; the old per-peak values far outside."""
    for split in ("held_out", "exam"):
        c = RES["calibration"][split]
        assert du.passes(c["new"])["all"], split
        assert not du.passes(c["old"])["range"] and not du.passes(c["old"])["velocity"], split
        for q in ("range", "velocity"):
            assert c["old"][q]["rms"] > 100 and c["new"][q]["objects"] >= 26
    # the robustness bar: ungated, the default (guarded) filter within 2x the FilterPy EKF, new and old error bars
    for split in ("held_out", "exam"):
        for comp in ("A_new", "A_old"):
            s = RES["ungated_filters"][split][comp]
            for m in ("position_error", "radial_velocity_error"):
                assert s["radarbench_ekf_guarded"][m]["median"] <= 2 * s["filterpy_ekf"][m]["median"], (split, comp, m)
        assert RES["ungated_filters"][split]["A_old"]["radarbench_ekf"]["position_error"]["median"] > 10  # the old runaway
    # gated: coverage not worse beyond interval overlap on any held-out recording
    for rec, v in RES["gated_tracker_ti_held_out"]["per_recording"].items():
        assert v["rb_new"]["coverage"][2] >= v["rb_old"]["coverage"][1], rec


def test_calibration_helpers_on_a_worked_example():
    """Two objects, errors exactly +-1 error bar: RMS 1, all within 2; a floor widens the bar."""
    smp = [{"seq": "s", "obj": f"s/{o}", "cls": "person", "frame": k, "e_range": e, "e_velocity": e,
            "e_angle": e, "s_range": 1.0, "s_velocity": 1.0, "s_angle": 1.0, "t_range": 10.0 + k,
            "t_velocity": 1.0, "t_angle": 0.0} for o in (1, 2) for k, e in enumerate((1.0, -1.0, 1.0, -1.0))]
    c = du.calibration(smp)
    assert c["range"]["rms"] == pytest.approx(1.0) and c["range"]["within_2"] == 1.0 and c["range"]["objects"] == 2
    w = du.calibration(smp, {"range": math.sqrt(3.0)})
    assert w["range"]["rms"] == pytest.approx(0.5)
    assert du.tuned_floors(smp)["range"]["exact"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.realdata
def test_short_held_out_recordings_reproduce():
    """The two short held-out recordings (cars): the stored numbers reproduce. Cars wander more than
    people (one floor for every object), so these two alone are outside the bar: the bar is pooled."""
    q = RES["calibration"]["quick_short_held_out"]
    _need(*q["recordings"])
    c = du.calibration(du.samples(q["recordings"]), FLOORS)
    for k in ("range", "velocity"):
        assert c[k]["n"] == q["new"][k]["n"]
        assert c[k]["rms"] == pytest.approx(q["new"][k]["rms"], rel=1e-3)
        assert c[k]["within_2"] == pytest.approx(q["new"][k]["within_2"], abs=0.01)


@pytest.mark.realdata
@pytest.mark.slow
@pytest.mark.skipif(not LONG, reason="set RADARBENCH_RUN_LONG=1 for the full held-out re-run (minutes)")
def test_full_held_out_calibration_reproduces_and_passes():
    _need(*fr.HELD_OUT)
    c = du.calibration(du.samples(fr.HELD_OUT), FLOORS)
    want = RES["calibration"]["held_out"]["new"]
    for k in ("range", "velocity"):
        assert c[k]["rms"] == pytest.approx(want[k]["rms"], rel=1e-3)
        assert c[k]["within_2"] == pytest.approx(want[k]["within_2"], abs=0.005)
    assert du.passes(c)["all"]
