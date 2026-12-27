"""What Studio puts on screen against the library called directly (marks: ``tests/evidence/readers/bar.json``).

Every built-in scene with known truth is run in the real window, off screen. Then the points, the map, its axes and
the score table are read back from the widgets and compared with the library's own answer for the same raw data.
"""

import os
import re

import numpy as np
import pytest

import radarbench as rb
from radarbench.bench import SCENARIOS, run_chain

FRAMES = 2


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")
    return widgets.QApplication.instance() or widgets.QApplication([])


def run_window(app, name, folder):
    from PySide6 import QtCore

    from radarbench.studio import app as studio

    win = studio.build_window(scenario=name, n_frames=FRAMES, plugin_dir=folder)
    win.run()
    loop = QtCore.QEventLoop()
    win.worker.finished.connect(loop.quit)
    QtCore.QTimer.singleShot(120_000, loop.quit)
    if win.worker.isRunning():
        loop.exec()
    app.processEvents()
    return win


def shown(item):
    x, y = item.getData()
    return np.array([[] if x is None else x, [] if y is None else y], float)


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_screen_equals_library(qapp, tmp_path, name):
    from PySide6 import QtCore

    win = run_window(qapp, name, tmp_path)
    try:
        settings = win.chain_a.spec().to_settings()
        scene = SCENARIOS[name]
        pipe = rb.RadarPipeline(scene.waveform, settings)
        for k, (_, raw, _truth) in zip(range(FRAMES), scene.frames()):
            res = pipe.process(raw)
            win.goto(k)
            on_map, above = shown(win.rd_a.dets), shown(win.top_a)
            v = np.array([d.velocity for d in res.detections])
            r = np.array([d.range for d in res.detections]) if scene.waveform.measures_range else np.full(len(v), 0.5)
            np.testing.assert_allclose(on_map, [v, r] if len(v) else np.zeros((2, 0)), atol=1e-9)
            if scene.waveform.measures_range:
                np.testing.assert_allclose(above, np.array([[d.x, d.y] for d in res.detections]).reshape(-1, 2).T, atol=1e-9)
            # the map: every pixel's strength, and where on the axes the brightest one is drawn
            order = np.argsort(res.velocity_axis)
            db = 10 * np.log10(np.maximum(res.power[order], 1e-30))
            image = np.asarray(win.rd_a.img.image).T  # drawn with velocity along the bottom, range up the side
            np.testing.assert_allclose(image, np.maximum(db, db.max() - 60), atol=1e-3)
            row, col = np.unravel_index(np.argmax(image), image.shape)
            at = win.rd_a.img.mapToParent(QtCore.QPointF(row + 0.5, col + 0.5))
            axis_v = np.sort(res.velocity_axis)
            assert abs(at.x() - axis_v[row]) < 0.5 * (axis_v[1] - axis_v[0])
            if scene.waveform.measures_range:
                assert abs(at.y() - res.range_axis[col]) < 0.5 * (res.range_axis[1] - res.range_axis[0])
        # the score table, to the last digit it shows
        assert "range_rmse" in win.table.verticalHeaderItem(2).text()
        summary = run_chain(scene, settings, max_frames=FRAMES).summary
        for i in range(win.table.rowCount()):
            row = win.table.verticalHeaderItem(i).text().split(" ")[0]
            text = win.table.item(i, 0).text()
            if row == "mean_ms" or row not in summary:  # run time differs from run to run
                continue
            want = summary[row]
            if text in ("", "n/a"):
                assert want is None or not np.isfinite(want), (row, text, want)
                continue
            number = re.match(r"-?[\d.]+(e-?\d+)?", text).group()
            digit = 10.0 ** -len(number.partition(".")[2])
            assert abs(float(number) - want) <= 0.51 * digit, (row, text, want)
    finally:
        win.close()
