"""Tests for plot_range_doppler truth overlay and CW truth markers."""

from __future__ import annotations

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import radarbench as orad  # noqa: E402
from radarbench.plotting import plot_range_doppler  # noqa: E402


def test_plot_range_doppler_marks_truth_and_match_lines():
    radar = orad.FMCW(
        fc=77e9,
        bandwidth=1.2e9,
        chirp_duration=40e-6,
        idle_time=10e-6,
        sample_rate=10e6,
        n_samples=256,
        n_chirps=128,
        n_rx=1,
    )
    targets = [
        orad.Target(range=15.0, velocity=3.2, snr_db=20.0, label="car"),
        orad.Target(range=28.0, velocity=-4.5, snr_db=18.0, label="cyclist"),
    ]
    raw = orad.simulate_frame(radar, targets, rng=0)
    result = orad.RadarPipeline(radar).process(raw)
    truth = [t.at(radar.dwell_time / 2) for t in targets]

    ax = plot_range_doppler(result, truth=truth)
    try:
        truth_pts = [(float(ln.get_ydata()[0]), float(ln.get_xdata()[0]))  # velocity along the bottom, range up the side
                     for ln in ax.lines if ln.get_marker() == "x"]
        assert truth_pts == [(pytest.approx(t.range), pytest.approx(t.velocity)) for t in truth]

        labels = {txt.get_text() for txt in ax.texts}
        assert {"car", "cyclist"} <= labels
        assert ax.get_legend() is not None

        # Match lines connect each truth point to the detection reported by the pipeline.
        match_lines = [ln for ln in ax.lines if ln.get_marker() in ("None", None, "") and len(ln.get_xdata()) == 2]
        assert len(match_lines) == 2

        det_coords = [(d.range, d.velocity) for d in result.detections]
        for t in truth:
            line = min(match_lines, key=lambda ln: abs(float(ln.get_ydata()[0]) - t.range))
            rs, vs = np.asarray(line.get_ydata(), float), np.asarray(line.get_xdata(), float)
            assert rs[0] == pytest.approx(t.range)
            assert vs[0] == pytest.approx(t.velocity)
            nearest_det = min(det_coords, key=lambda p: (p[0] - rs[1]) ** 2 + (p[1] - vs[1]) ** 2)
            assert rs[1] == pytest.approx(nearest_det[0])
            assert vs[1] == pytest.approx(nearest_det[1])
    finally:
        plt.close(ax.figure)


def test_plot_range_doppler_cw_truth_line_and_default_unchanged():
    cw = orad.CWDoppler(fc=24e9, sample_rate=4000.0, n_samples=256)
    tgt = orad.Target(range=10.0, velocity=4.0, snr_db=20.0, label="runner")
    raw = orad.simulate_frame(cw, [tgt], rng=0)
    res_cw = orad.RadarPipeline(cw).process(raw)

    ax_cw = plot_range_doppler(res_cw, truth=[tgt])
    try:
        vlines = [ln for ln in ax_cw.lines
                  if len(ln.get_xdata()) == 2 and np.isclose(ln.get_xdata()[0], ln.get_xdata()[1])]
        assert any(float(ln.get_xdata()[0]) == pytest.approx(tgt.velocity) for ln in vlines)
        assert "runner" in {txt.get_text() for txt in ax_cw.texts}
    finally:
        plt.close(ax_cw.figure)

    # Without truth, existing behaviour has no legend and no cross markers on 2-D RD maps.
    fmcw = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                     sample_rate=10e6, n_samples=256, n_chirps=128)
    res_fmcw = orad.RadarPipeline(fmcw).process(orad.simulate_frame(fmcw, [tgt], rng=0))
    ax_default = plot_range_doppler(res_fmcw)
    try:
        assert ax_default.get_legend() is None
        assert not [ln for ln in ax_default.lines if ln.get_marker() == "x"]
    finally:
        plt.close(ax_default.figure)
