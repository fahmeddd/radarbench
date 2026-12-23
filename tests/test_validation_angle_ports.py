"""Real-data evidence for the ported angle methods (docs/validation.md, section 11; bar in
tests/evidence/beamforming/bar.json): TI AWR1843 raw ADC with camera truth.

Needs the Gao et al. recordings under ``RADARBENCH_DATA_DIR`` (``gao_rawadc``, ``gao_exam2``,
``gao_exam3``). The quick tests use the shortest recordings; ``RADARBENCH_RUN_LONG=1`` re-runs the full
held-out comparison and the a29ca90 pairs and checks the headline numbers in
``tests/evidence/angle_ports/results.json``. With the reference libraries importable (doatools.py, Acoular,
pyroomacoustics), the ports are also compared with them on real pair snapshots.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from radarbench.validation import angle_ports as ap
from radarbench.validation import angle_real as ar
from radarbench.validation import two_target_angle as tta

ROOT = os.environ.get("RADARBENCH_DATA_DIR", "")
RESULTS = json.loads((Path(__file__).parent / "evidence/angle_ports/results.json").read_text())
LONG = os.environ.get("RADARBENCH_RUN_LONG") == "1"


def _seq(name):
    for sub in ("gao_rawadc", "gao_exam", "gao_exam2", "gao_exam3"):
        p = Path(ROOT, sub, "Automotive", name)
        if (p / "radar_raw_frame").is_dir():
            return p
    return None


def _need(*names):
    paths = [_seq(n) for n in names]
    if not ROOT or any(p is None for p in paths):
        pytest.skip(f"needs {names} under RADARBENCH_DATA_DIR")
    return paths


@pytest.fixture(scope="module")
def cal():
    (p,) = _need(tta.CALIBRATION_SEQUENCE)
    return tta.calibration_from_sequence(p)


def test_results_file_matches_the_bar():
    bar = json.loads((Path(__file__).parent / "evidence/beamforming/bar.json").read_text())
    assert RESULTS["held_out"]["recordings"] == bar["3_real_data"]["held_out"]
    assert RESULTS["final_exam"]["recordings"] == bar["3_real_data"]["final_exam"]
    assert RESULTS["decision"]["switched"] is False


@pytest.mark.realdata
def test_short_held_out_recordings_singles(cal):
    """One held-out recording (mlms000: 9 people and cyclists) and the two short car recordings, against
    the per-recording numbers in docs/validation.md (section 11): the default and its doatools port agree
    to rounding; people within 1.3 deg median and 0.35 m/s; the cars (large objects, the camera marks
    one point) several degrees and -0.7 m/s off, still far below chance."""
    people = [ar.collect_singles(p, cal) for p in _need("2019_04_30_mlms000")]
    cars = [ar.collect_singles(p, cal) for p in _need("2019_05_29_cm1s014", "2019_04_30_cm1s000")]
    meth = {"default": dict(method="root_music"), "port": dict(method="doatools_root_music")}
    s = ar.score_singles(people, meth)
    d, p = s["methods"]["default"], s["methods"]["port"]
    assert d["median_abs_err"] == pytest.approx(p["median_abs_err"], abs=1e-9)  # same method, two codes
    assert d["false_peak"] == p["false_peak"]
    assert d["median_abs_err"] < 1.3 and d["chance_median_abs_err"] > 10
    assert abs(s["velocity"]["median_err"]) < 0.05 and s["velocity"]["median_abs_err"] < 0.35
    c = ar.score_singles(cars, {"default": dict(method="root_music")})
    assert 3.0 < c["methods"]["default"]["median_abs_err"] < 0.5 * c["methods"]["default"]["chance_median_abs_err"]
    assert c["velocity"]["median_err"] < -0.5  # reported failure: cars' strongest cell is slower than the label


@pytest.mark.realdata
def test_small_pair_recordings(cal):
    """pms2000 and pbms007 (40 of the 246 a29ca90 pair frames): separation above chance, per-object speed
    within 0.5 m/s."""
    paths = _need("2019_04_09_pms2000", "2019_05_29_pbms007")
    col = [ar.collect_pairs(p, cal) for p in paths]
    s = ar.score_pairs(col, {"default": dict(method="root_music")})
    m = s["methods"]["default"]
    assert s["n_frames"] == 40
    assert m["separation"] > m["chance"] + 0.1
    assert m["velocity_median_abs_err"] < 0.5


@pytest.mark.realdata
@pytest.mark.skipif(not all(ap.reference_available().values()), reason="reference libraries not importable")
def test_ports_match_libraries_on_real_pair_snapshots(cal):
    import warnings

    (p,) = _need("2019_04_09_pms2000")
    col = ar.collect_pairs(p, cal)
    b, a = col["map"]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for pr, x in zip(col["pairs"], col["snapshots"]):
            sc = ap.scenario_from_snapshots(x, 2, [b * pr["az"][0] + a, b * pr["az"][1] + a])
            res = ap.compare(ap.port_outputs(sc), ap.reference_outputs(sc))
            assert not [k for k, v in res.items() if not v[2]]


@pytest.mark.realdata
@pytest.mark.skipif(not LONG, reason="full held-out and pair re-run (about 10 minutes): RADARBENCH_RUN_LONG=1")
def test_full_held_out_and_pairs_reproduce_the_headline_numbers(cal):
    held = [ar.collect_singles(p, cal) for p in _need(*RESULTS["held_out"]["recordings"])]
    pairs = [ar.collect_pairs(p, cal) for p in _need(*tta.PAIR_SEQUENCES)]
    methods = {k: ar.ALL_METHODS[k] for k in RESULTS["held_out"]["methods"]}
    sh = ar.score_singles(held, methods)
    sp = ar.score_pairs(pairs, methods)
    for k in methods:
        assert sh["methods"][k]["median_abs_err"] == pytest.approx(RESULTS["held_out"]["methods"][k]["median_abs_err"], abs=1e-4)
        assert sp["methods"][k]["separation"] == pytest.approx(RESULTS["pairs"]["methods"][k]["separation"], abs=1e-4)
    assert sh["velocity"]["median_err"] == pytest.approx(RESULTS["held_out"]["velocity"]["median_err"], abs=1e-4)
