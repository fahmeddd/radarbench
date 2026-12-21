"""Real-data evidence for the point-cloud chain (docs/validation.md, section 14; bar in
``tests/point_cloud_bar.json``): TI AWR1843 raw samples with camera truth.

Needs the Gao et al. recordings under ``RADARBENCH_DATA_DIR``. The quick tests use the shortest held-out
recordings; ``RADARBENCH_RUN_LONG=1`` re-runs all held-out and exam recordings (about half an hour) and checks
``tests/point_cloud_results.json``. The reference is OpenRadar when ``RADARBENCH_OPENRADAR_DIR`` names a clone, else
RadarBench's own version of the same chain, which gives the same points.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from radarbench.validation import filters_real as fr
from radarbench.validation import point_cloud_chain as pc
from radarbench.validation import raw_adc_awr1843 as gao

RESULTS = json.loads((Path(__file__).parent / "point_cloud_results.json").read_text())
LONG = os.environ.get("RADARBENCH_RUN_LONG") == "1"


def _need(*names):
    paths = [fr.find_sequence(n) for n in names]
    if any(p is None for p in paths):
        pytest.skip(f"needs {names} under RADARBENCH_DATA_DIR")
    return paths


def _chains():
    op = pc.load_openradar() if pc.openradar_dir() is not None else None
    chains = pc.make_chains(gao.waveform(), op)
    chains.pop("shipped", None)
    return chains


@pytest.mark.realdata
def test_short_held_out_recordings():
    """bm1s007 and cm1s014: both chains find the object far above chance and agree with the camera's range rate (no
    chance level for speed here: in clips this short the "other" frame shows the same motion); RadarBench gives several times more points; most TI-style points have a partner
    in RadarBench's, few the other way round."""
    names = ("2019_05_09_bm1s007", "2019_05_29_cm1s014")
    _need(*names)
    col = [pc.collect(n, _chains()) for n in names]
    table = pc.hit_table(col, ("radarbench", "reference"))
    s = pc.score(table, ("radarbench", "reference"), n_boot=50)
    for chain in ("radarbench", "reference"):
        assert s[chain]["found"]["value"] > 0.85 > 2 * s[chain]["found"]["chance"]
        assert s[chain]["range"]["value"] < 0.8
        assert s[chain]["velocity"]["value"] < 1.0
    assert s["radarbench"]["points_elsewhere"]["value"] > 3 * s["reference"]["points_elsewhere"]["value"]
    # range bin 0 ("0 m"): several points per frame from the default chain, next to none from the TI-style one
    assert s["radarbench"]["points_in_bin_0"]["value"] > 2 > 0.1 > s["reference"]["points_in_bin_0"]["value"]
    there = pc.partner_share(col, "radarbench", "reference", n_boot=50)
    back = pc.partner_share(col, "reference", "radarbench", n_boot=50)
    assert there["share"] < 0.4 and back["share"] > 0.7
    assert max(there["chance"], back["chance"]) < 0.05


@pytest.mark.realdata
def test_label_x_axis_is_positive_to_the_right():
    """The camera pictures show the pedestrian of pms1000 on the left where the label x is negative (frame 150) and
    on the right where it is positive (frame 300). With TI's right-to-left antenna numbering RadarBench then gives
    the same side as the label; the older check's left-to-right waveform mirrors it."""
    from dataclasses import replace

    import radarbench as rb

    (path,) = _need("2019_04_09_pms1000")
    old = gao.waveform()
    h = old.wavelength / 2
    ti = rb.TDMMIMO(base=replace(old.base, rx_positions=tuple((-i * h, 0.0) for i in range(4))),
                    tx_positions=((0.0, 0.0), (-4 * h, 0.0)))
    labels = gao.read_labels(path)
    files = {int(f.stem): f for f in Path(path, "radar_raw_frame").glob("*.mat")}
    for k, side in ((150, -1), (300, 1)):
        _uid, _cls, px, py = labels[k][0]
        assert np.sign(px) == side
        raw = gao.read_frame(files[k + gao.CONVENTIONS["frame_offset"]])
        for wf, sign in ((ti, 1), (old, -1)):
            near = [d for d in rb.RadarPipeline(wf).process(raw).detections if abs(d.range - np.hypot(px, py)) < 1.0]
            best = max(near, key=lambda d: d.power)
            assert abs(sign * best.angle_deg - np.degrees(np.arctan2(px, py))) < 5.0


@pytest.mark.realdata
def test_live_openradar_on_recorded_frames():
    """Every deterministic stage within the bar on recorded frames, and the same points from RadarBench's TI-style
    chain, including frames whose detections sit in the last Doppler bin."""
    if pc.openradar_dir() is None:
        pytest.skip("needs a clone of OpenRadar (RADARBENCH_OPENRADAR_DIR)")
    from radarbench.ti_style import ti_style_points

    tol = json.loads((Path(__file__).parent / "point_cloud_bar.json").read_text())["a_deterministic_stages"]["tolerances"]
    op, wf = pc.load_openradar(), gao.waveform()
    for name in ("2019_04_09_pms1000", "2019_04_30_mlms001"):
        (path,) = _need(name)
        files = {int(f.stem): f for f in Path(path, "radar_raw_frame").glob("*.mat")}
        for k in (200, 443, 451, 600):
            raw = gao.read_frame(files[k])
            d = pc.stage_differences(raw, wf, op)
            assert d["virtual_order_identical"] and d["angle_bins_identical"]
            assert max(d["range_fft"], d["doppler_fft"], d["angle_fft"]) <= tol["range_fft"]
            assert d["tdm_compensation"] <= tol["tdm_phase_compensation"] and d["xyz_m"] <= 1e-9
            assert pc.same_points(pc.rows_from_detections(ti_style_points(raw, wf).detections),
                                  pc.reference_points(raw, wf, op))


@pytest.mark.realdata
@pytest.mark.parametrize("part", ("held_out", "final_exam"))
def test_full_comparison(part):
    if not LONG:
        pytest.skip("set RADARBENCH_RUN_LONG=1 to re-run every held-out and exam recording")
    names = RESULTS["recordings"][part]
    _need(*names)
    col = [pc.collect(n, _chains()) for n in names]
    s = pc.score(pc.hit_table(col, ("radarbench", "reference")), ("radarbench", "reference"))
    want = RESULTS[part]
    assert s["frames"] == want["score"]["all"]["frames"] and s["objects"] == want["score"]["all"]["objects"]
    for chain in ("radarbench", "reference"):
        for q, v in s[chain].items():
            assert v["value"] == pytest.approx(want["score"]["all"][chain][q]["value"], abs=2e-3), (chain, q)
    for a, b in (("radarbench", "reference"), ("reference", "radarbench")):
        assert pc.partner_share(col, a, b, n_boot=10)["share"] == pytest.approx(
            want["partners"][f"{a}->{b}"]["share"], abs=2e-3)
