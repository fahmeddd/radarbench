"""The plots: range-Doppler map, SAR image, and the axis and screen effects they need."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from . import core, theme
from .worker import SlimFrame

COLOR_A = "#4c9be8"  # blue
COLOR_B = "#f28e2b"  # orange
COLOR_TRUTH = "#ffffff"


class IntAxis(pg.AxisItem):
    """Axis that only labels whole numbers (frame 2.5 does not exist)."""

    def tickValues(self, minVal, maxVal, size):
        out = []
        for spacing, vals in super().tickValues(minVal, maxVal, size):
            if spacing < 1:
                continue
            out.append((spacing, [v for v in vals if abs(v - round(v)) < 1e-9]))
        if not out:
            lo, hi = math.ceil(minVal), math.floor(maxVal)
            out = [(1.0, [float(v) for v in range(lo, hi + 1)])] if hi - lo < 50 else []
        return out


class RDView(pg.PlotWidget):
    """Range-Doppler map with detection circles, truth crosses and the CFAR-cut range marker."""

    def __init__(self, color: str):
        super().__init__()
        self.setLabel("bottom", "radial velocity", units="m/s")
        self.setLabel("left", "range", units="m")
        self.img = pg.ImageItem()
        self.img.setColorMap(theme.colormap("rd"))
        self.img.setProperty("cmap_kind", "rd")
        self.addItem(self.img)
        self.dets = pg.ScatterPlotItem(size=12, pen=pg.mkPen(color, width=2), brush=None, symbol="o")
        self.truth = pg.ScatterPlotItem(size=12, pen=pg.mkPen(COLOR_TRUTH, width=2), brush=None, symbol="x")
        self.other = pg.ScatterPlotItem(size=10, pen=pg.mkPen("#9aa0aa", width=1.5), brush=None, symbol="x")
        self.fpga = pg.ScatterPlotItem(size=14, pen=pg.mkPen("#e05cff", width=1.5), brush=None, symbol="d")
        self.cut = pg.InfiniteLine(angle=0, pen=pg.mkPen("#ff5c8a", style=QtCore.Qt.DashLine))
        for it in (self.dets, self.other, self.truth, self.fpga, self.cut):
            self.addItem(it)
        self._rect = None
        self.zoom_v = None  # (v_lo, v_hi) when the view was zoomed to the occupied velocities
        self.msg = QtWidgets.QLabel(self)
        self.msg.setAlignment(QtCore.Qt.AlignCenter)
        self.msg.setStyleSheet(theme.overlay_css(10) + " font-size: 11pt;")
        self.msg.setProperty("overlay", 10)
        self.set_message("Press 'Run A vs B' to process the data")

    def reset_axes(self):
        """Forget the previous source's axes (e.g. a CW recording's 'no range' label)."""
        self._rect = None
        self.zoom_v = None
        self.setLabel("left", "range", units="m")
        self.getAxis("left").setTicks(None)

    def set_message(self, text: str | None):
        """Centered note over the plot (empty state, failure); None hides it."""
        if text:
            self.msg.setText(text)
            self.msg.adjustSize()
            self._place_msg()
            self.msg.show()
            self.msg.raise_()
        else:
            self.msg.hide()

    def _place_msg(self):
        self.msg.move(max((self.width() - self.msg.width()) // 2, 0), max((self.height() - self.msg.height()) // 2, 0))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if hasattr(self, "msg"):
            self._place_msg()

    # A velocity axis wider than this is far beyond anything on the ground (e.g. a CW audio radar
    # sampled at 44.1 kHz spans +-1.4 km/s); then the view zooms to where the echoes are.
    WIDE_VELOCITY_SPAN = 200.0

    @staticmethod
    def occupied_velocities(f: SlimFrame, truth=None) -> tuple[float, float] | None:
        """Velocity window holding the detections / truth / strongest echo, with margin, or None."""
        va = np.asarray(f.velocity_axis, float)
        if len(va) < 2 or float(np.ptp(va)) <= RDView.WIDE_VELOCITY_SPAN:
            return None
        v = [d.velocity for d in (f.detections or [])] + [float(t.velocity) for t in (truth or [])]
        if not v and f.has_map:
            v = [float(va[np.unravel_index(np.argmax(f.power), f.power.shape)[0]])]
        if not v:
            return None
        lo, hi = min(min(v), 0.0), max(max(v), 0.0)
        m = max(10.0, 0.5 * (hi - lo))
        return max(lo - m, float(va.min())), min(hi + m, float(va.max()))

    def show_frame(self, f: SlimFrame | None, truth, cut_range: float | None, others=None):
        if f is None:
            self.img.clear()
            self.dets.clear()
            self.truth.clear()
            self.other.clear()
            self.fpga.clear()
            return
        self.set_message(None)
        if not f.has_map:  # detection-only recording: velocity-range scatter, no map
            self.img.clear()
            self.cut.hide()
            self.truth.clear()
            self.other.clear()
            r, v, _, _ = core.detection_points(f.detections)
            self.dets.setData(v, r)
            fr_, fv_, _, _ = core.detection_points(f.device)
            self.fpga.setData(fv_, fr_)
            self._rect = None
            self.enableAutoRange()
            return
        db = core.rd_db(f)
        ra = f.range_axis
        va = np.sort(f.velocity_axis)
        cw = len(ra) < 2 or not np.all(np.isfinite(ra))
        r0, r1 = (0.0, 1.0) if cw else (float(ra[0]), float(ra[-1]))
        dr = 1.0 if cw else (r1 - r0) / max(len(ra) - 1, 1)
        dv = (va[-1] - va[0]) / max(len(va) - 1, 1) if len(va) > 1 else 1.0
        if cw:  # one range bin: draw the single row across y = 0..1, detections at its centre
            rect = QtCore.QRectF(va[0] - dv / 2, 0.0, (va[-1] - va[0]) + dv, 1.0)
        else:
            rect = QtCore.QRectF(va[0] - dv / 2, r0 - dr / 2, (va[-1] - va[0]) + dv, (r1 - r0) + dr)
        # Colour scale: from just below the typical noise floor (median) to the peak,
        # so noise is dark and every echo above it is visible.
        self.img.setImage(db.T, levels=(float(np.median(db)) - 3.0, float(db.max())))
        self.img.setRect(rect)
        if self._rect != (rect.x(), rect.y(), rect.width(), rect.height()):
            self._rect = (rect.x(), rect.y(), rect.width(), rect.height())
            self.setRange(rect, padding=0)
            self.zoom_v = self.occupied_velocities(f, truth)
            if self.zoom_v is not None:
                self.setXRange(*self.zoom_v, padding=0)
            if cw:
                self.setLabel("left", "CW radar: no range (speed only)", units=None)
                self.getAxis("left").setTicks([[]])
            else:
                self.setLabel("left", "range", units="m")
                self.getAxis("left").setTicks(None)
        r, v, _, _ = core.detection_points(f.detections)
        tr, tv, _, _ = core.truth_points(truth)
        orr, ov, _, _ = core.truth_points(others)
        if cw:
            r = np.full_like(v, 0.5)
            tr = np.full_like(tv, 0.5)
            orr = np.full_like(ov, 0.5)
        self.dets.setData(v, r)
        self.truth.setData(tv, tr)
        self.other.setData(ov, orr)
        fr_, fv_, _, _ = core.detection_points(f.device)
        self.fpga.setData(fv_, fr_)
        if cut_range is not None and not cw:
            self.cut.setPos(cut_range)
            self.cut.show()
        else:
            self.cut.setPos(0.5 if cw else 0)
            self.cut.setVisible(cw)


class SARImageView(pg.PlotWidget):
    """A SAR image in dB (re its own peak): x = along the rail, y = distance in front of it."""

    def __init__(self, color: str):
        super().__init__()
        self.setLabel("bottom", "x (along the rail, cross-range)", units="m")
        self.setLabel("left", "y (range, boresight)", units="m")
        self.setAspectLocked(True)
        self.img = pg.ImageItem()
        self.img.setColorMap(theme.colormap("sar"))
        self.img.setProperty("cmap_kind", "sar")
        self.addItem(self.img)
        self.truth = pg.ScatterPlotItem(size=14, pen=pg.mkPen("#4cd6ff", width=2), brush=None, symbol="x")
        self.sel = pg.ScatterPlotItem(size=22, pen=pg.mkPen(color, width=2), brush=None, symbol="o")
        self.addItem(self.truth)
        self.addItem(self.sel)
        self.msg = QtWidgets.QLabel(self)
        self.msg.setStyleSheet(theme.overlay_css(10))
        self.msg.setProperty("overlay", 10)
        self.set_message("Press 'Run A vs B' to form the images")

    def set_message(self, text):
        if text:
            self.msg.setText(text)
            self.msg.adjustSize()
            self.msg.move(10, 10)
            self.msg.show()
        else:
            self.msg.hide()

    def show_image(self, img, x, y, truth, sel=None, dynamic_range_db: float = 40.0):
        from .. import sar

        if img is None:
            self.img.clear()
            self.truth.clear()
            self.sel.clear()
            return
        self.set_message(None)
        self.img.setImage(
            np.asarray(sar.image_db(img, dynamic_range_db), dtype=np.float32), levels=(-dynamic_range_db, 0.0)
        )
        dx = (x[-1] - x[0]) / max(len(x) - 1, 1)
        dy = (y[-1] - y[0]) / max(len(y) - 1, 1)
        self.img.setRect(QtCore.QRectF(x[0] - dx / 2, y[0] - dy / 2, (x[-1] - x[0]) + dx, (y[-1] - y[0]) + dy))
        self.truth.setData([t[0] for t in truth or []], [t[1] for t in truth or []])
        self.sel.setData([sel[0]], [sel[1]]) if sel is not None else self.sel.clear()


class Scanlines(QtWidgets.QWidget):
    """Faint horizontal lines over the window, like the raster of an old CRT monitor.

    Purely decorative: it lets every mouse click through and is drawn light enough that plots
    stay readable. Shown only in the Apple II look, and only while View > Theme > CRT scanlines
    is ticked.
    """

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(QtCore.Qt.WA_NoSystemBackground, True)
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.setGeometry(parent.rect())
        self.hide()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        pen = QtGui.QPen(QtGui.QColor(0, 0, 0, 70))
        pen.setWidth(1)
        p.setPen(pen)
        for y in range(0, self.height(), 3):
            p.drawLine(0, y, self.width(), y)
        p.end()
