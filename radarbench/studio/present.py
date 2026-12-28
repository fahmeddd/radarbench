"""Present mode: one plot on the whole screen, in letters that can be read from the back row.

The Studio window compares two chains, so it shows a lot at once, and small. In front of a class or a meeting one question is
enough: what does the radar see, and is it right? So here is one picture at a time, and every object says what it is, how
far away, and how fast.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from ..metrics import match_detections
from . import core, theme

KEYS = "Space play/pause   ←/→ frame   M other view   C other chain   Esc close"


def captions(detections, truth, most: int = 12) -> list[tuple]:
    """``(distance, speed, angle, text)`` of the objects worth naming: with known truth those that were found, else the
    strongest. All of it is what the radar *measured*, never the truth: the crosses show that."""
    if truth:
        seen = [
            (
                t.range + m.range_error,
                t.velocity + m.velocity_error,
                t.angle_deg + m.angle_error_deg,
                f"{t.label}  ".lstrip(),
            )
            for m, t in zip(match_detections(detections, truth), truth)
            if m.matched
        ]
    else:
        strongest = sorted(detections, key=lambda d: -d.snr_db)
        seen = [(d.range, d.velocity, d.angle_deg, "") for d in strongest]
    out = []
    for r, v, angle, name in seen[:most]:
        out.append((r, v, angle, name + (f"{r:.1f} m, " if np.isfinite(r) else "") + f"{v:+.1f} m/s"))
    return out


class PresentWindow(QtWidgets.QWidget):
    """Shows what the Studio window ``studio`` shows, larger. The two stay on the same frame."""

    def __init__(self, studio, map_view):
        super().__init__(None, QtCore.Qt.Window)
        self.studio, self.chain, self.above = studio, "A", False
        self.setWindowTitle("RadarBench Studio - present")
        self.title, self.keys = QtWidgets.QLabel(), QtWidgets.QLabel(KEYS)
        self.map = map_view("#ffb454")
        self.top = pg.PlotWidget()
        self.top.setAspectLocked(True)
        self.top.setLabel("bottom", "left / right", units="m")
        self.top.setLabel("left", "ahead", units="m")
        self.top.plot([0], [0], pen=None, symbol="t1", symbolSize=22, symbolBrush="#9aa0aa")
        self.top_truth = pg.ScatterPlotItem(size=24, brush=None, symbol="x")
        self.top_dets = pg.ScatterPlotItem(size=24, pen=pg.mkPen("#ffb454", width=3), brush=None, symbol="o")
        self.top.addItem(self.top_truth)
        self.top.addItem(self.top_dets)
        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self.map)
        self.stack.addWidget(self.top)
        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(24, 16, 24, 12)
        for w in (self.title, self.stack, self.keys):
            box.addWidget(w, int(w is self.stack))
        self.labels = []
        shortcuts = {
            "Space": studio.b_play.toggle,
            "Left": lambda: studio.goto(studio.cur - 1),
            "Right": lambda: studio.goto(studio.cur + 1),
            "M": self.other_view,
            "C": self.other_chain,
            "Escape": self.close,
        }
        for key, action in shortcuts.items():
            QtGui.QShortcut(QtGui.QKeySequence(key), self, activated=action)

    def other_view(self):
        self.above = not self.above
        self.show_frame()

    def other_chain(self):
        self.chain = "B" if self.chain == "A" else "A"
        self.show_frame()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.restyle()
        self.show_frame()

    def restyle(self):
        """Letters in proportion to the window: about 1/40 of its height, as a slide would have."""
        self.size_px = max(16, self.height() // 40)
        font = QtGui.QFont(self.font())
        font.setPixelSize(self.size_px)
        self.label_font = font
        self.setStyleSheet(f"PresentWindow, QWidget {{ background: {theme.PLOT_BG}; color: {theme.TEXT}; }}")
        self.title.setStyleSheet(f"font-size: {int(1.3 * self.size_px)}px; font-weight: 600;")
        self.keys.setStyleSheet(f"font-size: {int(0.65 * self.size_px)}px; color: {theme.PLOT_FG};")
        for plot in (self.map, self.top):
            theme.style_plot(plot, grid=plot is self.top)
            for side in ("bottom", "left"):
                axis = plot.getAxis(side)
                axis.setTickFont(font)
                axis.label.setFont(font)
                axis.setStyle(tickTextOffset=self.size_px // 2, autoExpandTextSpace=True)
                axis.setHeight(int(3.2 * self.size_px)) if side == "bottom" else axis.setWidth(int(4.5 * self.size_px))
        self.map.dets.setSize(int(1.3 * self.size_px))
        self.map.dets.setPen(pg.mkPen("#ffb454", width=3))
        self.map.truth.setSize(int(1.1 * self.size_px))
        self.map.img.setColorMap(theme.colormap("rd"))
        self.top_truth.setPen(pg.mkPen(theme.TEXT, width=3))
        self.map.cut.setPen(pg.mkPen(None))  # the line belongs to a plot that is not here

    def show_frame(self, *_):
        s, i = self.studio, self.studio.cur
        frame = s.frames[self.chain].get(i)
        for plot, label in self.labels:
            plot.removeItem(label)
        self.labels = []
        if frame is None:
            self.title.setText("Nothing to show yet: run a scenario or a recording in Studio first")
            self.map.show_frame(None, None, None)
            self.top_dets.clear()
            self.top_truth.clear()
            return
        truth = s.truth.get(i) or []
        speed_only = frame.has_map and len(frame.range_axis) < 2
        above = self.above and not speed_only
        self.stack.setCurrentWidget(self.top if above else self.map)
        name = (
            "from above"
            if above
            else "speed only: this radar measures no distance"
            if speed_only
            else "distance and speed"
        )
        n = max(len(s.frames["A"]), len(s.frames["B"]))
        key = "○ found   × really there" if truth else "○ found"
        self.title.setText(f"Chain {self.chain}, {name}     {key}     frame {i + 1} of {n}")
        self.map.show_frame(frame, truth, None)
        _, _, x, y = core.detection_points(frame.detections)
        ok = np.isfinite(x) & np.isfinite(y)
        self.top_dets.setData(x[ok], y[ok])
        _, _, tx, ty = core.truth_points(truth)
        self.top_truth.setData(tx, ty)
        if above:
            self.top.setRange(self.studio.top.viewRect(), padding=0)
        self._write(captions(frame.detections, truth), above, speed_only)

    def _write(self, words, above: bool, speed_only: bool):
        """A caption beside each object; where two would cover each other, one goes to the other side or moves up."""
        plot = self.top if above else self.map
        view = plot.getViewBox()
        per_x, per_y = view.viewPixelSize()
        area, taken, metrics = view.viewRect(), [], QtGui.QFontMetrics(self.label_font)
        mark = self.size_px
        for item in (
            (self.top_dets, self.top_truth) if above else (self.map.dets, self.map.truth)
        ):  # do not write over a marker either
            for x, y in zip(*item.getData()):
                taken.append((x / per_x - mark / 2, y / per_y, mark))
        for r, v, angle, text in words:
            x, y = (v, 0.5 if speed_only else r)
            if above:
                x, y = r * np.sin(np.radians(angle)), r * np.cos(np.radians(angle))
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            wide, high = metrics.horizontalAdvance(text) + 12, metrics.height() + 6
            px, py = x / per_x, y / per_y  # in pixels from here on
            right, left = px + self.size_px, px - self.size_px - wide
            fits = right + wide <= area.right() / per_x
            free = lambda a, b: all(abs(b - q) >= high or a >= p + w or p >= a + wide for p, q, w in taken)  # noqa: E731,B023
            spots = [(right, py)] * int(fits) + [(left, py)] * int(left >= area.left() / per_x)
            spots += [(right if fits else left, py + k * high) for k in range(1, 20)]
            left, low = next((q for q in spots if free(*q)), spots[0])
            if low != py:  # moved away: a thin line says whose it is
                line = pg.PlotDataItem([x, left * per_x], [y, low * per_y], pen=pg.mkPen(theme.TEXT, width=1))
                plot.addItem(line, ignoreBounds=True)
                self.labels.append((plot, line))
            taken.append((left, low, wide))
            label = pg.TextItem(text, color=theme.TEXT, anchor=(0, 0.5), fill=pg.mkBrush(theme.PLOT_BG))
            label.setFont(self.label_font)
            label.setPos(left * per_x, low * per_y)
            plot.addItem(label, ignoreBounds=True)
            self.labels.append((plot, label))
