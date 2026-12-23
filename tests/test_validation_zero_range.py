"""Real-data evidence for removing the false points at 0 m (docs/validation.md, section 16; bar in
``tests/evidence/zero_range/bar.json``): TI AWR1843 raw samples with camera truth.

Needs the Gao et al. recordings under ``RADARBENCH_DATA_DIR``. The quick tests use one tuning and two short held-out
recordings; ``RADARBENCH_RUN_LONG=1`` re-runs every held-out and exam recording and checks
``tests/evidence/zero_range/results.json`` (about half an hour each).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from radarbench.validation import filters_real as fr
from radarbench.validation import zero_range as zr

HERE = Path(__file__).parent
RESULTS = json.loads((HERE / "evidence/zero_range/results.json").read_text())
LONG = os.environ.get("RADARBENCH_RUN_LONG") == "1"
PAIR = ("base", "mean+half_bin")


def _need(*names):
    if any(fr.find_sequence(n) is None for n in names):
        pytest.skip(f"needs {names} under RADARBENCH_DATA_DIR")


@pytest.mark.realdata
def test_the_residue_is_made_in_the_receivers():
    """The same receiver shows the same slow fluctuation during both transmitters' turns, different receivers do not,
    and it is equally strong whether the channel's steady offset is large or small."""
    _need("2019_04_09_pms1000")
    c = zr.receiver_correlation("2019_04_09_pms1000")
    assert c["same_receiver"] > 0.6 > 0.25 > c["different_receiver"]
    assert c["steady_ratio"] > 4 and c["fluctuation_ratio"] < 1.5


@pytest.mark.realdata
def test_points_in_the_last_bin_are_the_same_residue():
    """Ratio of the last bin to bin 0: -1/2 for an offset seen through a Hann window, -2 for an echo in the last bin."""
    _need("2019_04_09_pms1000")
    r = zr.last_bin_ratio("2019_04_09_pms1000")
    assert r["points_per_frame"] > 1.5
    assert -0.65 < r["ratio"] < -0.45


@pytest.mark.realdata
def test_short_held_out_recordings():
    """bm1s007 and cm1s014: the points at 0 m and in the last bin go; the object, its range, azimuth and radial
    velocity stay."""
    names = ("2019_05_09_bm1s007", "2019_05_29_cm1s014")
    _need(*names)
    runs = [zr.run(n, PAIR) for n in names]
    s = zr.point_scores(runs, PAIR, n_boot=50)
    p = s["points"]
    assert p["base"]["bin_0"] > 2 and p["mean+half_bin"]["bin_0"] <= 0.1
    assert p["mean+half_bin"]["last_bin"] < 0.5 * p["base"]["last_bin"]
    assert p["mean+half_bin"]["bin_1"] <= p["base"]["bin_1"] + 0.1
    a, b = s["score"]["mean+half_bin"], s["score"]["base"]
    assert a["found"]["value"] >= b["found"]["value"] - 0.01
    assert a["range"]["value"] <= b["range"]["value"] + 0.02
    assert a["azimuth"]["value"] <= b["azimuth"]["value"] + 0.2
    assert a["velocity"]["value"] <= b["velocity"]["value"] + 0.02
    assert zr.kept(runs, "mean+half_bin")["kept"] >= 0.97


@pytest.mark.realdata
@pytest.mark.parametrize("part", ("held_out", "exam"))
def test_full_comparison(part):
    if not LONG:
        pytest.skip("set RADARBENCH_RUN_LONG=1 to re-run every held-out and exam recording")
    seqs = {"held_out": fr.HELD_OUT, "exam": fr.FINAL_EXAM}[part]
    _need(*seqs)
    want = RESULTS[part]
    s = zr.point_scores([zr.run(n, PAIR) for n in seqs], PAIR, n_boot=10)
    for n in PAIR:
        for q, v in want["points"]["points"][n].items():
            assert s["points"][n][q] == pytest.approx(v, abs=2e-3), (n, q)
        for q in ("found", "range", "azimuth", "velocity"):
            assert s["score"][n][q]["value"] == pytest.approx(want["points"]["score"][n][q]["value"], abs=2e-3), (n, q)
