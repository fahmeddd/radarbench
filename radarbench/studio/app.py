"""RadarBench Studio main window (PySide6 + pyqtgraph).

Layout
------
left column : Source, Chain A, Chain B, Plugins, Run/Stop
centre      : range-Doppler A | range-Doppler B
              CFAR cut        | top-down view
              metrics table   | per-frame detections / false alarms
bottom      : playback bar (play, pause, step, frame slider) and log panel

Processing runs in a :class:`ABWorker` thread so the window never freezes;
every finished frame is streamed back to the GUI through a Qt signal.
"""

from __future__ import annotations

import os
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from . import blip as blipmod
from . import core, theme
from .chain_panel import ChainPanel
from .help import ABOUT_HTML, MATURITY_HELP, VIEW_HELP
from .layout import ResponsiveGrid, fit_to_screen, pin_combo_widths, scrolling, sidebar_need, table_rows, titled
from .open_dialog import FileDialog, reader_is_alpha
from .views import COLOR_A, COLOR_B, COLOR_TRUTH, IntAxis, RDView, SARImageView, Scanlines
from .worker import ABWorker, SARWorker, SlimFrame

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True, background=theme.PLOT_BG, foreground=theme.PLOT_FG)


def _settings_bool(key: str, default: bool) -> bool:
    try:
        v = blipmod.settings().value(key)
    except Exception:
        return default
    if v is None:
        return default
    return v.lower() in ("1", "true", "yes") if isinstance(v, str) else bool(v)


def _settings_get(key: str, default=None):
    try:
        v = blipmod.settings().value(key)
    except Exception:
        return default
    return default if v is None else v


def _settings_set(key: str, value) -> None:
    try:
        blipmod.settings().setValue(key, value)
    except Exception:  # remembering a preference must never break the app
        pass


class StudioWindow(QtWidgets.QMainWindow):
    def __init__(self, plugin_dir: Path | None = None):
        super().__init__()
        self.setWindowTitle("RadarBench Studio - A/B test your radar processing chain")
        self.resize(1600, 1000)
        self.setMinimumSize(900, 560)
        self.plugins = core.PluginManager(plugin_dir)
        self.worker: ABWorker | None = None
        self.source = None
        self.file_params: core.FileParams | None = None
        self._recording_is_real = False
        self.present = None  # the Present window, once it was opened
        self._reset_results()

        self.setCentralWidget(self._central_widget())
        self._build_menus()
        self._watch_plugins()
        for line in getattr(self, "_pending_log", []):
            self.log(line)
        self._update_plugin_label()
        self.reload_plugins()
        self._scenario_changed()

    # ---------------- building the window, from the outside in ----------------
    def _central_widget(self):
        """The settings on the left; the views, the playback bar and the log on the right."""
        self.main_split = main = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        main.setObjectName("mainSplit")
        main.setChildrenCollapsible(False)
        main.setHandleWidth(6)
        main.addWidget(self._sidebar())
        main.addWidget(self._views_and_log())
        main.setStretchFactor(0, 0)
        main.setStretchFactor(1, 1)
        main.setSizes([360, 1200])
        return main

    def _views_and_log(self):
        centre = QtWidgets.QWidget()
        cvl = QtWidgets.QVBoxLayout(centre)
        cvl.setContentsMargins(4, 12, 4, 4)
        cvl.setSpacing(10)
        self.amb_banner = QtWidgets.QLabel()
        self.amb_banner.setWordWrap(True)
        self.amb_banner.setObjectName("warn")
        self.amb_banner.setToolTip(core.AMBIGUITY_HELP)
        self.amb_banner.hide()
        cvl.addWidget(self.amb_banner)
        cvl.addWidget(self._views(), 1)
        cvl.addLayout(self._playback_row())

        self.logbox = QtWidgets.QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumBlockCount(5000)
        self.logbox.setToolTip(
            "Messages: plugin loading, errors explained in plain words (file, line, what it "
            "usually means), and the final A/B table."
        )
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(centre)
        split.addWidget(self.logbox)
        self.logbox.setMinimumHeight(48)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(0, 8)
        split.setStretchFactor(1, 1)
        split.setSizes([940, 84])
        return split

    def _sidebar(self):
        """Source, plug-ins and the two chains, which scroll; Run, Stop and the progress stay below."""
        left = QtWidgets.QWidget()
        left.setObjectName("sidebar")
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(12, 12, 8, 12)
        lv.setSpacing(10)
        head = QtWidgets.QVBoxLayout()
        head.setSpacing(0)
        t1 = QtWidgets.QLabel(theme.TITLE)
        t1.setObjectName("appTitle")
        t2 = QtWidgets.QLabel(theme.SUBTITLE)
        t2.setObjectName("appSubtitle")
        self.title_lab, self.subtitle_lab = t1, t2
        head.addWidget(t1)
        head.addWidget(t2)
        lv.addLayout(head)

        lv.addWidget(self._source_box())
        lv.addWidget(self._plugin_box())
        self.chain_a = ChainPanel("Chain A - baseline", COLOR_A)
        self.chain_b = ChainPanel("Chain B - candidate", COLOR_B)
        self.chain_a.setToolTip(
            "Chain A is the reference: usually the stock settings. Same data as B.\n\n" + MATURITY_HELP
        )
        self.chain_b.setToolTip(
            "Chain B is the candidate: change one thing here (e.g. pick your plugin as the "
            "CFAR detector) so any difference in the results comes from that change alone.\n\n" + MATURITY_HELP
        )
        lv.addWidget(self.chain_a)
        lv.addWidget(self.chain_b)
        lv.addStretch(1)
        self.sidebar_inner = left
        # drop-downs ask for a modest width instead of their longest entry (which can be very long with
        # plugin names, or with wider system fonts on Windows); the full text shows in the open list
        for cb in left.findChildren(QtWidgets.QComboBox):
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            # 8 characters: with Linux and macOS CI fonts, 10 squeezed the boxes 4-6 px below their minimum
            # at 1280x800; longer entries elide in the closed box and show in full in the open list
            cb.setMinimumContentsLength(8)
            cb.view().setTextElideMode(QtCore.Qt.ElideNone)
        pin_combo_widths(left)
        scroll_area = scrolling(left, "sidebarScroll", sideways=True)
        # Run / Stop / progress stay visible below the scrolling settings
        scroll = QtWidgets.QWidget()
        scroll.setObjectName("sidebar")
        sv = QtWidgets.QVBoxLayout(scroll)
        sv.setContentsMargins(0, 0, 0, 10)
        sv.setSpacing(8)
        sv.addWidget(scroll_area, 1)
        rw = QtWidgets.QWidget()
        rwl = QtWidgets.QVBoxLayout(rw)
        rwl.setContentsMargins(12, 0, 8, 0)
        rwl.setSpacing(8)
        rwl.addLayout(self._run_row())
        rwl.addWidget(self.progress)
        sv.addWidget(rw)
        # Opens as wide as the settings need (up to 400 px), but may be dragged down to 300 px: anything
        # wider then scrolls sideways instead of being clipped or forcing the whole window wider.
        self._sidebar_min = 300
        self._sidebar_pref = sidebar_need(left)
        scroll.setMinimumWidth(self._sidebar_min)
        scroll.setMaximumWidth(560)
        self.sidebar = scroll
        return scroll

    def _source_box(self):
        src = QtWidgets.QGroupBox("Source")
        sf = QtWidgets.QFormLayout(src)
        sf.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        self.src_scn = QtWidgets.QRadioButton("Scenario")
        self.src_file = QtWidgets.QRadioButton("Recording")
        self.src_scn.setChecked(True)
        self.src_scn.setToolTip(
            "A simulated scene: the true position and speed of every target is known, so "
            "detection rate and range / velocity / angle errors can be scored."
        )
        self.src_file.setToolTip(
            "A real recording from disk. There is no truth, so only detection counts and processing time are compared."
        )
        self.src_sar = QtWidgets.QRadioButton("SAR")
        self.src_sar.setToolTip(
            "Synthetic aperture radar: the radar moves along a rail and the echoes from every "
            "position are combined into a sharp 2-D image (x along the rail, y in front of it). "
            "Chains A and B then differ in how the image is formed."
        )
        seg = QtWidgets.QWidget()
        seg.setObjectName("segmented")
        seg.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        hb = QtWidgets.QHBoxLayout(seg)
        hb.setContentsMargins(3, 3, 3, 3)
        hb.setSpacing(2)
        for rb in (self.src_scn, self.src_file, self.src_sar):
            rb.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            hb.addWidget(rb)
        sf.addRow(seg)
        self.scenario = QtWidgets.QComboBox()
        self.scn_desc = QtWidgets.QLabel()
        self.scn_desc.setWordWrap(True)
        self.scn_desc.setObjectName("sectionHint")
        try:
            for name, desc in core.scenario_names():
                self.scenario.addItem(name, name)
                self.scenario.setItemData(self.scenario.count() - 1, desc, QtCore.Qt.ToolTipRole)
        except Exception as exc:
            self._pending_log = [f"could not list scenarios: {exc}"]
        self.scenario.currentIndexChanged.connect(self._scenario_changed)
        self.scenario.setToolTip(
            "A simulated scene. Because it is simulated, the true range, velocity and angle "
            "of every target are known, so each chain's answers can be checked against the "
            "truth. Hover over an entry to read what is in that scene."
        )
        sf.addRow("Scenario", self.scenario)
        sf.addRow(self.scn_desc)
        self.n_frames = QtWidgets.QSpinBox()
        self.n_frames.setRange(0, 10000)
        self.n_frames.setSpecialValueText("scenario default")
        self.n_frames.setToolTip(
            "How many frames to process. One frame = one dwell: the burst of chirps/pulses "
            "that becomes one range-Doppler map. Noise is random, so a single frame can be "
            "lucky or unlucky; averaging over more frames gives more trustworthy pd and "
            "error numbers, at the cost of time. 0 = the scenario's own default."
        )
        sf.addRow("Frames", self.n_frames)
        self.open_rec = QtWidgets.QPushButton("Open recording...")
        self.open_rec.setToolTip(
            "Load real data from disk: any radar with a radarbench device adapter (TI, "
            "Infineon, Acconeer, AERIS-10, SDR/SigMF, datasets ...), a raw binary file, or a "
            "coffee-can radar .wav. A recording has no truth, so pd and errors cannot be "
            "scored; only detection counts and run time are compared."
        )
        self.open_rec.clicked.connect(self.open_recording)
        self.rec_label = QtWidgets.QLabel("(no recording)")
        self.rec_label.setWordWrap(True)
        sf.addRow(self.open_rec)
        sf.addRow(self.rec_label)
        self.sar_scene = QtWidgets.QComboBox()
        try:
            for name, desc in core.sar_scene_names():
                self.sar_scene.addItem(name, name)
                self.sar_scene.setItemData(self.sar_scene.count() - 1, desc, QtCore.Qt.ToolTipRole)
        except Exception as exc:
            self._pending_log = getattr(self, "_pending_log", []) + [f"SAR scenes unavailable: {exc}"]
        self.sar_scene.setToolTip(
            "A simulated SAR scene: point reflectors at known positions, so each chain's "
            "image can be scored (resolution, sidelobes, position error)."
        )
        self.sar_scene.currentIndexChanged.connect(
            lambda *_: (self.src_sar.setChecked(True), setattr(self, "sar_file", None), self._sar_label())
        )
        sf.addRow("SAR scene", self.sar_scene)
        self.open_sar = QtWidgets.QPushButton("Open SAR recording (.wav)...")
        self.open_sar.setToolTip(
            "A coffee-can radar recording made in SAR mode (the radar stepped along a rail, "
            "2 inches per step). It has no truth: the images can be compared by eye and by time."
        )
        self.open_sar.clicked.connect(self.open_sar_recording)
        sf.addRow(self.open_sar)
        self.sar_label = QtWidgets.QLabel()
        self.sar_label.setWordWrap(True)
        sf.addRow(self.sar_label)
        self.sar_file = None
        self.src_sar.toggled.connect(self._sar_mode_changed)
        self.src_scn.toggled.connect(self._source_mode_changed)
        return src

    def _plugin_box(self):
        plg = QtWidgets.QGroupBox("Plugins (your own stages)")
        pv = QtWidgets.QVBoxLayout(plg)
        self.plugin_dir_label = QtWidgets.QLabel()
        self.plugin_dir_label.setWordWrap(True)
        self.plugin_dir_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        pv.addWidget(self.plugin_dir_label)
        ph = QtWidgets.QHBoxLayout()
        b_open = QtWidgets.QPushButton("Open plugin...")
        b_open.setToolTip(
            "Load one plugin .py file from anywhere. A plugin is a Python function marked with "
            "@register(kind, name); once loaded, its name appears in the stage dropdowns."
        )
        b_open.clicked.connect(self.open_plugin)
        b_dir = QtWidgets.QPushButton("Folder...")
        b_dir.setToolTip("Choose the folder whose .py files are loaded as plugins (default ~/.radarbench/plugins).")
        b_dir.clicked.connect(self.choose_plugin_dir)
        self.b_reload = QtWidgets.QPushButton("Reload")
        self.b_reload.setToolTip(
            "Re-import every plugin file after you edit it. Errors go to the log; the app keeps running."
        )
        self.b_reload.clicked.connect(self.reload_plugins)
        for b in (b_open, b_dir, self.b_reload):
            ph.addWidget(b)
        pv.addLayout(ph)
        self.auto_reload = QtWidgets.QCheckBox("Auto-reload when a plugin file is saved")
        self.auto_reload.setChecked(True)
        self.auto_reload.setToolTip(
            "Hot reload: Studio watches your plugin files; when you save one in your "
            "editor it is re-imported at once (the new version replaces the old one), "
            "so you can edit and re-run without restarting. During a run the reload "
            "waits until the run ends."
        )
        pv.addWidget(self.auto_reload)
        self.plugin_problem = QtWidgets.QLabel()
        self.plugin_problem.setWordWrap(True)
        self.plugin_problem.setObjectName("error")
        self.plugin_problem.setToolTip(
            "The full explanation (file, line, what it usually means) is in the log panel at the bottom."
        )
        self.plugin_problem.hide()
        pv.addWidget(self.plugin_problem)
        return plg

    def _run_row(self):
        rh = QtWidgets.QHBoxLayout()
        self.b_run = QtWidgets.QPushButton("Run A vs B")
        self.b_run.setObjectName("primary")
        self.b_run.setMinimumHeight(38)
        self.b_run.setToolTip(
            "Process every frame of the source with both chains and score them. Each frame is "
            "simulated (or read) once and handed to A and to B, so both see exactly the same "
            "numbers, noise included. Processing runs in the background; the window stays usable."
        )
        self.b_run.clicked.connect(self.run)
        self.b_stop = QtWidgets.QPushButton("Stop")
        self.b_stop.setEnabled(False)
        self.b_stop.setToolTip("Stop after the current frame. The metrics then cover only the frames processed so far.")
        self.b_stop.clicked.connect(self.stop)
        rh.addWidget(self.b_run, 2)
        rh.addWidget(self.b_stop, 1)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setFormat("%v / %m frames")
        self.progress.setToolTip("Frames processed so far (both chains).")
        return rh

    def _views(self):
        """The two sets of plots; only the one that fits the source shows."""
        self.views_stack = QtWidgets.QStackedWidget()
        self.views_stack.addWidget(self._radar_views())
        self.views_stack.addWidget(self._sar_views())
        return self.views_stack

    def _radar_views(self):
        self.rd_a, self.rd_b = RDView(COLOR_A), RDView(COLOR_B)
        cutbox, top_box, tbox = self._cut_box(), self._topdown_box(), self._metrics_box()
        self._build_perframe()
        metrics_h = self.table.minimumHeight() + 70
        self.radar_grid = ResponsiveGrid(
            [
                titled(self.rd_a, "Range-Doppler · chain A", VIEW_HELP["rd"], 240),
                titled(self.rd_b, "Range-Doppler · chain B", VIEW_HELP["rd"], 240),
                titled(cutbox, "CFAR cut (both thresholds)", VIEW_HELP["cut"], 210),
                titled(top_box, "Top-down view", VIEW_HELP["topdown"], 210),
                titled(tbox, "Metrics A vs B (all frames)", VIEW_HELP["metrics"], metrics_h),
                titled(self.pf, "Per-frame detections / false alarms", VIEW_HELP["perframe"], 210),
            ],
            weights=[5, 5, 4, 4, 4, 3],
            full=(4, 5),
        )
        return scrolling(self.radar_grid, "viewsScroll")

    def _cut_box(self):
        """The slice through both maps at one range, with both CFAR thresholds."""
        self.cut = pg.PlotWidget()
        self.cut.setLabel("bottom", "radial velocity", units="m/s")
        self.cut.setLabel("left", "power", units="dB")
        self.cut.addLegend(offset=(-5, 5), brush=theme.legend_brush())
        self.cut_pa = self.cut.plot(pen=pg.mkPen("#c8ccd4", width=1.5), name="power (A)")
        self.cut_pb = self.cut.plot(pen=pg.mkPen("#7a7f8a", width=1), name="power (B)")
        self.cut_ta = self.cut.plot(pen=pg.mkPen(COLOR_A, width=2, style=QtCore.Qt.DashLine), name="threshold A")
        self.cut_tb = self.cut.plot(pen=pg.mkPen(COLOR_B, width=2, style=QtCore.Qt.DashLine), name="threshold B")
        self.cut_truth = pg.ScatterPlotItem(size=10, pen=pg.mkPen(COLOR_TRUTH, width=2), brush=None, symbol="x")
        self.cut.addItem(self.cut_truth)
        self.cut_bin = QtWidgets.QSpinBox()
        self.cut_bin.setRange(0, 0)
        self.cut_bin.setPrefix("range bin ")
        self.cut_bin.setToolTip(
            "Which range bin to slice. A range bin is one column of the range-Doppler map: all "
            "echoes from one distance, spread out by velocity. The slice shows the power there "
            "and each chain's CFAR threshold. It is the pink dashed line on the maps; it starts "
            "on the first true target (or the strongest echo)."
        )
        self.cut_bin.valueChanged.connect(lambda _: self.show_frame(self.cur))
        self.cut_range_lab = QtWidgets.QLabel()
        cutbox = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(cutbox)
        cv.setContentsMargins(0, 0, 0, 0)
        ch = QtWidgets.QHBoxLayout()
        ch.addWidget(self.cut_bin)
        ch.addWidget(self.cut_range_lab)
        ch.addStretch(1)
        cv.addLayout(ch)
        cv.addWidget(self.cut, 1)
        return cutbox

    def _topdown_box(self):
        self.top = pg.PlotWidget()
        # not aspect-locked: the panel is wide and short, and 1 m = 1 m on both axes would squeeze a
        # street scene into a sliver. Read distances from the axis labels (the axes may differ in scale).
        self.top.setAspectLocked(False)
        self.top.setLabel("bottom", "x (cross-range)", units="m")
        self.top.setLabel("left", "y (along boresight)", units="m")
        # A drawn bigger than B so a detection made by both chains shows both markers
        self.top_a = pg.ScatterPlotItem(size=15, pen=pg.mkPen(COLOR_A, width=2), brush=None, symbol="o", name="A")
        self.top_b = pg.ScatterPlotItem(size=8, pen=pg.mkPen(COLOR_B, width=2), brush=None, symbol="s", name="B")
        self.top_t = pg.ScatterPlotItem(
            size=12, pen=pg.mkPen(COLOR_TRUTH, width=2), brush=None, symbol="x", name="truth"
        )
        self.top_o = pg.ScatterPlotItem(
            size=10, pen=pg.mkPen("#9aa0aa", width=1.5), brush=None, symbol="x", name="not scored (e.g. parked)"
        )
        self.trk_a = pg.ScatterPlotItem(size=16, pen=pg.mkPen(COLOR_A, width=2), brush=None, symbol="+")
        self.trk_b = pg.ScatterPlotItem(size=16, pen=pg.mkPen(COLOR_B, width=2), brush=None, symbol="+")
        # per chain: trails, velocity arrows (1 s ahead), 2-sigma ellipses, tentative tracks, ID labels
        self.trk_art = {}
        for c, col in (("A", COLOR_A), ("B", COLOR_B)):
            self.trk_art[c] = {
                "trail": pg.PlotCurveItem(pen=pg.mkPen(col, width=1.5), connect="finite"),
                "vel": pg.PlotCurveItem(pen=pg.mkPen(col, width=2.5), connect="finite"),
                "ell": pg.PlotCurveItem(pen=pg.mkPen(col, width=1, style=QtCore.Qt.DotLine), connect="finite"),
                "tent": pg.ScatterPlotItem(
                    size=10, pen=pg.mkPen(col, width=1, style=QtCore.Qt.DashLine), brush=None, symbol="+"
                ),
                "labels": [],
                "color": col,
            }
        self.trk_dev = pg.ScatterPlotItem(size=14, pen=pg.mkPen("#e05cff", width=1.5), brush=None, symbol="d")
        self.top_dev = pg.ScatterPlotItem(size=6, pen=None, brush=pg.mkBrush(120, 120, 130, 160), symbol="o")
        for it in (self.top_dev, self.top_a, self.top_b, self.top_o, self.top_t, self.trk_a, self.trk_b, self.trk_dev):
            self.top.addItem(it)
        for art in self.trk_art.values():
            for key in ("trail", "vel", "ell", "tent"):
                self.top.addItem(art[key])
        self.top.plot([0], [0], symbol="t1", symbolBrush="#aaa", pen=None)
        # the key stands above the plot: inside it, it would cover the far objects
        key = QtWidgets.QLabel(
            f'<span style="color:{COLOR_A}">\u25cb A</span> &nbsp; <span style="color:{COLOR_B}">\u25a1 B</span> &nbsp; '
            f'<span style="color:{COLOR_TRUTH}">\u2715 truth</span> &nbsp; '
            '<span style="color:#9aa0aa">\u2715 not scored (e.g. parked)</span>'
        )
        top_box = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(top_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addWidget(key)
        box.addWidget(self.top, 1)
        self.top_msg = QtWidgets.QLabel(
            "CW radar: speed only.\nNo range, so detections\nhave no position to plot.", self.top
        )
        self.top_msg.setStyleSheet(theme.overlay_css(8))
        self.top_msg.setProperty("overlay", 8)
        self.top_msg.adjustSize()
        self.top_msg.move(8, 8)
        self.top_msg.hide()
        return top_box

    def _metrics_box(self):
        self.table = QtWidgets.QTableWidget(len(core.SUMMARY_ROWS), 3)
        self.table.setHorizontalHeaderLabels(["A", "B", "Better"])
        self.table.setVerticalHeaderLabels([r for r, *_ in core.summary_rows({}, {})])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table_rows(self.table)
        tips = {
            "pd": "Probability of detection: fraction of true targets found (higher is better).",
            "false_per_frame": "Detections that match no real target, per frame (lower is better).",
            "range_rmse": "Root-mean-square range error of matched detections vs truth.",
            "velocity_rmse": "Root-mean-square radial-velocity error: Doppler measurement vs true speed.",
            "angle_rmse": "Root-mean-square azimuth error vs truth.",
            "detections_per_frame": "Average number of detections per frame (the only accuracy-free count "
            "available for recordings, which have no truth).",
            "mean_ms": "Processing time per frame in milliseconds.",
            "n_frames": "Number of frames scored.",
        }
        for i, k in enumerate(core.SUMMARY_ROWS):
            self.table.verticalHeaderItem(i).setToolTip(tips[k])
        self.verdict = QtWidgets.QLabel("Press 'Run A vs B'.")
        self.verdict.setObjectName("verdict")
        self.verdict.setWordWrap(True)
        detbox = QtWidgets.QWidget()
        tv = QtWidgets.QVBoxLayout(detbox)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.addWidget(self.table, 1)
        tv.addWidget(self.verdict)
        self.track_table = QtWidgets.QTableWidget(len(core.TRACK_ROWS), 3)
        self.track_table.setHorizontalHeaderLabels(["A", "B", "Better"])
        self.track_table.setVerticalHeaderLabels([r for r, *_ in core.track_rows({}, {})])
        table_rows(self.track_table)
        self.track_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for i, k in enumerate(core.TRACK_ROWS):
            self.track_table.verticalHeaderItem(i).setToolTip(core.TRACK_HELP[k])
        self.track_note = QtWidgets.QLabel("Tracks follow each chain's detections over time (see the top-down view).")
        self.track_note.setWordWrap(True)
        trbox = QtWidgets.QWidget()
        trl = QtWidgets.QVBoxLayout(trbox)
        trl.setContentsMargins(0, 0, 0, 0)
        trl.addWidget(self.track_table, 1)
        trl.addWidget(self.track_note)
        tbox = QtWidgets.QTabWidget()
        tbox.addTab(detbox, "Detections")
        tbox.addTab(trbox, "Tracking")
        tbox.setTabToolTip(
            1,
            "A tracker links each chain's detections into objects over time. Better detections "
            "should give fewer false tracks and ID mix-ups and smaller position and velocity errors.",
        )
        return tbox

    def _build_perframe(self):
        self.pf = pg.PlotWidget(axisItems={"bottom": IntAxis("bottom")})
        self.pf.setLabel("bottom", "frame")
        self.pf.setLabel("left", "count")
        self.pf.addLegend(offset=(-5, 5), brush=theme.legend_brush())
        self.pf_da = self.pf.plot(pen=pg.mkPen(COLOR_A, width=2), name="detections A")
        self.pf_db = self.pf.plot(pen=pg.mkPen(COLOR_B, width=2), name="detections B")
        self.pf_fa = self.pf.plot(pen=pg.mkPen(COLOR_A, width=1.5, style=QtCore.Qt.DashLine), name="false A")
        self.pf_fb = self.pf.plot(pen=pg.mkPen(COLOR_B, width=1.5, style=QtCore.Qt.DashLine), name="false B")
        self.pf_nt = self.pf.plot(pen=pg.mkPen("#ffffff", width=1, style=QtCore.Qt.DotLine), name="true targets")
        self.pf_cur = pg.InfiniteLine(angle=90, pen=pg.mkPen("#ff5c8a"))
        self.pf.addItem(self.pf_cur)

    def _sar_views(self):
        self.sar_a, self.sar_b = SARImageView(COLOR_A), SARImageView(COLOR_B)
        self.sar_xcut = pg.PlotWidget()
        self.sar_xcut.setLabel("bottom", "x (cross-range)", units="m")
        self.sar_xcut.setLabel("left", "level re peak", units="dB")
        self.sar_xcut.addLegend(offset=(-5, 5), brush=theme.legend_brush())
        self.sar_rcut = pg.PlotWidget()
        self.sar_rcut.setLabel("bottom", "y (range)", units="m")
        self.sar_rcut.setLabel("left", "level re peak", units="dB")
        self.sar_rcut.addLegend(offset=(-5, 5), brush=theme.legend_brush())
        self.sar_curves = {}
        for plot, key in ((self.sar_xcut, "x"), (self.sar_rcut, "r")):
            self.sar_curves[key + "A"] = plot.plot(pen=pg.mkPen(COLOR_A, width=2), name="A")
            self.sar_curves[key + "B"] = plot.plot(pen=pg.mkPen(COLOR_B, width=2), name="B")
            plot.addItem(pg.InfiniteLine(pos=-3.0, angle=0, pen=pg.mkPen("#888", style=QtCore.Qt.DotLine)))
            self.sar_curves[key + "T1"] = pg.InfiniteLine(angle=90, pen=pg.mkPen("#4cd6ff", style=QtCore.Qt.DashLine))
            self.sar_curves[key + "T2"] = pg.InfiniteLine(angle=90, pen=pg.mkPen("#4cd6ff", style=QtCore.Qt.DashLine))
            plot.addItem(self.sar_curves[key + "T1"])
            plot.addItem(self.sar_curves[key + "T2"])
        self.sar_target = QtWidgets.QComboBox()
        self.sar_target.setToolTip(
            "Which reflector the two cuts go through. The dashed cyan lines mark the "
            "theoretical -3 dB width (resolution) around its true position; the dotted grey "
            "line is -3 dB. A peak narrower at -3 dB = finer resolution."
        )
        self.sar_target.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.sar_target.currentIndexChanged.connect(lambda *_: self._show_sar())
        cuts = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(cuts)
        cl.setContentsMargins(0, 0, 0, 0)
        th = QtWidgets.QHBoxLayout()
        th.addWidget(QtWidgets.QLabel("cut through"))
        th.addWidget(self.sar_target)
        th.addStretch(1)
        cl.addLayout(th)
        ch2 = QtWidgets.QHBoxLayout()
        ch2.addWidget(self.sar_xcut)
        ch2.addWidget(self.sar_rcut)
        cl.addLayout(ch2, 1)
        self.sar_table = QtWidgets.QTableWidget(len(core.SAR_ROWS), 3)
        self.sar_table.setHorizontalHeaderLabels(["A", "B", "Better"])
        self.sar_table.setVerticalHeaderLabels([r for r, *_ in core.sar_rows({}, {})])
        table_rows(self.sar_table)
        self.sar_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for i, k in enumerate(core.SAR_ROWS):
            self.sar_table.verticalHeaderItem(i).setToolTip(core.SAR_HELP[k])
        self.sar_verdict = QtWidgets.QLabel("Press 'Run A vs B'.")
        self.sar_verdict.setObjectName("verdict")
        self.sar_verdict.setWordWrap(True)
        sbox = QtWidgets.QWidget()
        sv2 = QtWidgets.QVBoxLayout(sbox)
        sv2.setContentsMargins(0, 0, 0, 0)
        sv2.addWidget(self.sar_table, 1)
        sv2.addWidget(self.sar_verdict)
        for v in (self.sar_a, self.sar_b):
            v.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.sar_grid = ResponsiveGrid(
            [
                titled(self.sar_a, "SAR image · chain A", VIEW_HELP["sar_image"], 300),
                titled(self.sar_b, "SAR image · chain B", VIEW_HELP["sar_image"], 300),
                titled(cuts, "Cuts through one reflector (cross-range | range)", VIEW_HELP["sar_cut"], 260),
                titled(sbox, "Image quality A vs B", VIEW_HELP["sar_metrics"], self.sar_table.minimumHeight() + 70),
            ],
            weights=[3, 3, 2, 2],
            full=(2, 3),
        )
        return scrolling(self.sar_grid, "viewsScroll")

    def _playback_row(self):
        pb = QtWidgets.QHBoxLayout()
        # compact media-player buttons: their width does not depend on the font, so the row stays
        # narrow on any screen (the tooltips say what each one does)
        self.b_play = QtWidgets.QPushButton("▶")
        self.b_play.setCheckable(True)
        self.b_play.setToolTip(
            "Play / pause: step through the processed frames automatically (4 per second), like a video of the "
            "scene: watch targets move in range and keep (or lose) their detections."
        )
        self.b_play.toggled.connect(self._toggle_play)
        b_prev = QtWidgets.QPushButton("‹")
        b_next = QtWidgets.QPushButton("›")
        b_prev.setToolTip("Step back: show the previous frame (one dwell earlier in time).")
        b_next.setToolTip("Step forward: show the next frame (one dwell later in time).")
        for b in (self.b_play, b_prev, b_next):
            b.setFixedWidth(40)
        self.b_play.setAccessibleName("Play")
        b_prev.setAccessibleName("Previous frame")
        b_next.setAccessibleName("Next frame")
        b_prev.clicked.connect(lambda: self.goto(self.cur - 1))
        b_next.clicked.connect(lambda: self.goto(self.cur + 1))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setToolTip(
            "Drag to pick a frame. Every view (maps, cut, top-down) shows that frame; the "
            "metrics table always covers all frames."
        )
        self.slider.valueChanged.connect(self.goto)
        self.frame_lab = QtWidgets.QLabel("frame - / -")
        for w in (self.b_play, b_prev, b_next):
            pb.addWidget(w)
        pb.addWidget(self.slider, 1)
        pb.addWidget(self.frame_lab)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self._tick)
        return pb

    def _build_menus(self):
        m_file = self.menuBar().addMenu("&File")
        m_file.addAction("Open recording...", self.open_recording)
        m_file.addAction("Open plugin...", self.open_plugin)
        m_file.addAction("Save scenario as recording (.orad.npz)...", self.export_scenario)
        m_file.addAction("Copy metrics table", self.copy_table)
        m_file.addSeparator()
        m_file.addAction("Quit", self.close)
        # ---------------- Blip, the tutorial guide (dock panel, View menu toggle) ----------------
        self.blip = blipmod.BlipDock(self)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.blip)
        self.blip.setVisible(self.blip.remembered_visible())
        self.set_proportions(1600)
        for pw in self.findChildren(pg.PlotWidget):
            theme.style_plot(pw, grid=not isinstance(pw, (RDView, SARImageView)))
        m_view = self.menuBar().addMenu("&View")
        act = m_view.addAction("Present on the whole screen", self.open_present)
        act.setShortcut("F5")
        act.setToolTip(
            "One plot in large letters, with every object's distance and speed beside it: for a class or a meeting"
        )
        m_view.addSeparator()
        m_view.addAction(self.blip.toggleViewAction())
        m_view.addAction(self.blip.reduce_motion_action)
        m_view.addSeparator()
        m_theme = m_view.addMenu("Theme")
        self.theme_group = QtGui.QActionGroup(self)
        self.theme_actions = {}
        for key, tok in theme.THEMES.items():
            act = m_theme.addAction(tok["LABEL"])
            act.setCheckable(True)
            act.setData(key)
            self.theme_group.addAction(act)
            act.triggered.connect(lambda _=False, k=key: self.apply_theme(k))
            self.theme_actions[key] = act
        self.theme_actions[theme.CURRENT].setChecked(True)
        m_theme.addSeparator()
        self.scanlines_action = m_theme.addAction("CRT scanlines (Apple II look)")
        self.scanlines_action.setCheckable(True)
        self.scanlines_action.setChecked(_settings_bool("studio/scanlines", True))
        self.scanlines_action.toggled.connect(self._scanlines_toggled)
        self.scanlines = Scanlines(self)
        self._cursor_on = True
        self.cursor_timer = QtCore.QTimer(self)
        self.cursor_timer.setInterval(530)  # the Apple II flashing-cursor rate, about twice a second
        self.cursor_timer.timeout.connect(self._blink_cursor)
        self.blip.reduce_motion_action.toggled.connect(self._update_cursor)
        for chain, panel in (("A", self.chain_a), ("B", self.chain_b)):
            blipmod.connect_chain_panel(panel, chain, self.blip_event)
        QtCore.QTimer.singleShot(0, self.blip.arm)  # react only after start-up settings are applied
        m_help = self.menuBar().addMenu("&Help")
        m_help.addAction("How A/B testing works...", self.show_help)
        m_help.addAction("About RadarBench Studio", self.show_about)

    def _watch_plugins(self):
        """Hot reload: watch the plug-in folder and files, and wait a moment, because editors save in several steps."""
        self.watcher = QtCore.QFileSystemWatcher(self)
        self.watcher.fileChanged.connect(self._plugin_file_changed)
        self.watcher.directoryChanged.connect(self._plugin_file_changed)
        self._reload_timer = QtCore.QTimer(self)
        self._reload_timer.setSingleShot(True)
        self._reload_timer.setInterval(300)
        self._reload_timer.timeout.connect(self._auto_reload)
        self._reload_pending = False

    # ---------------- helpers ----------------
    # ------------------------------------------------------------ themes
    def apply_theme(self, name: str, remember: bool = True):
        """Switch the whole window to a look from :data:`theme.THEMES` while it is running."""
        theme.use(name)
        app = QtWidgets.QApplication.instance()
        if app is not None and not app.styleSheet():
            theme.apply(app)  # an app that was never themed (e.g. built from a script)
        # Restyle this window only, not the whole app: an app-wide stylesheet change re-polishes every
        # widget of every window, which grows slow when several windows exist. The app keeps the look
        # it started with; the window overrides it when the two differ.
        css = theme.stylesheet()
        target = "" if app is not None and app.styleSheet() == css else css
        if self.styleSheet() != target:
            self.setStyleSheet(target)
        self.setPalette(theme.palette())
        QtWidgets.QToolTip.setPalette(theme.palette())
        pg.setConfigOptions(background=theme.PLOT_BG, foreground=theme.PLOT_FG)
        for pw in self.findChildren(pg.PlotWidget):
            theme.style_plot(pw, grid=not isinstance(pw, (RDView, SARImageView)))
            leg = pw.getPlotItem().legend
            if leg is not None:
                leg.setBrush(theme.legend_brush())
                leg.setPen(pg.mkPen(theme.BORDER_STRONG))
                leg.setLabelTextColor(theme.TEXT)
                for _, label in leg.items:  # the colour above only counts from the next change of text
                    label.setText(label.text, color=theme.TEXT)
        for v in (self.rd_a, self.rd_b, self.sar_a, self.sar_b):
            v.img.setColorMap(theme.colormap(v.img.property("cmap_kind") or "rd"))
        for lab in self.findChildren(QtWidgets.QLabel):
            pad = lab.property("overlay")
            if pad is not None:
                extra = " font-size: 11pt;" if "11pt" in lab.styleSheet() else ""
                lab.setStyleSheet(theme.overlay_css(int(pad)) + extra)
        for panel in (self.chain_a, self.chain_b):
            panel.setStyleSheet(theme.chain_css(panel.color))
        for table in (self.table, self.track_table, self.sar_table):
            for r in range(table.rowCount()):
                for c in range(table.columnCount()):
                    it = table.item(r, c)
                    if it is not None and it.background().style() != QtCore.Qt.NoBrush:
                        it.setBackground(QtGui.QColor(theme.GOOD_BG))
                        it.setForeground(QtGui.QColor(theme.GOOD_TEXT))
        self.subtitle_lab.setText(theme.SUBTITLE)
        self._cursor_on = True
        self.blip.apply_theme()
        self._update_cursor()
        self._update_scanlines()
        self._refit_sidebar()
        if name in self.theme_actions:
            self.theme_actions[name].setChecked(True)
        if remember:
            _settings_set("studio/theme", name)

    def _refit_sidebar(self):
        """Fonts differ between looks (a terminal font is wider), so re-measure the settings."""
        if getattr(self, "_fitted_for", None) == theme.CURRENT:
            return
        self._fitted_for = theme.CURRENT
        for w in [self.sidebar_inner, *self.sidebar_inner.findChildren(QtWidgets.QWidget)]:
            w.style().unpolish(w)
            w.style().polish(w)
        pin_combo_widths(self.sidebar_inner)
        self.sidebar_inner.updateGeometry()
        need = min(400, sidebar_need(self.sidebar_inner))
        self._sidebar_pref = need
        sizes = self.main_split.sizes()
        if sizes and sizes[0] < need and sum(sizes) - need >= 400:
            self.main_split.setSizes([need, sum(sizes) - need])

    def _update_cursor(self, *_):
        """Blink the prompt cursor only in a look that has one, on a real screen, without Reduce motion."""
        blink = (
            bool(theme.CURSOR) and QtGui.QGuiApplication.platformName() != "offscreen" and not self.blip.reduce_motion()
        )
        if blink:
            self.cursor_timer.start()
        else:
            self.cursor_timer.stop()
            self._cursor_on = True
        self._show_title()

    def _show_title(self):
        cur = theme.CURSOR if (theme.CURSOR and self._cursor_on) else (" " if theme.CURSOR else "")
        self.title_lab.setText(theme.TITLE + cur)

    def _blink_cursor(self):
        self._cursor_on = not self._cursor_on
        self._show_title()

    def _scanlines_toggled(self, on: bool):
        _settings_set("studio/scanlines", bool(on))
        self._update_scanlines()

    def _update_scanlines(self):
        show = bool(theme.SCANLINES and self.scanlines_action.isChecked())
        self.scanlines.setVisible(show)
        if show:
            self.scanlines.raise_()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if hasattr(self, "scanlines"):
            self.scanlines.setGeometry(self.rect())

    def set_proportions(self, width: int):
        """Split a window of this width between settings, views and Blip: generous on big
        screens, leaving the plots most of the room on small laptops."""
        # as wide as the settings need (so nothing scrolls sideways), but never more than ~28 % of the window
        need = self._sidebar_pref
        side = int(min(400, max(self._sidebar_min, min(need, width * 0.3), width * 0.2)))
        blip = int(min(260, max(190, width * 0.13)))
        self.main_split.setSizes([side, max(400, width - side - blip)])
        self.resizeDocks([self.blip], [blip], QtCore.Qt.Horizontal)

    def _reset_results(self):
        self.frames = {"A": {}, "B": {}}
        self.scores = {"A": {}, "B": {}}
        self.truth: dict[int, object] = {}  # scored targets per frame
        self.all_truth: dict[int, object] = {}  # every object (incl. parked cars etc.), known after the run
        self.summary = {"A": {}, "B": {}}
        self.full_scores = {"A": None, "B": None}
        self.track_summary = {"A": {}, "B": {}}
        self.failed_chains: set = set()
        self.cur = 0
        self.n_total = 0

    def blip_event(self, event: str, **ctx):
        """Tell Blip what just happened (no-op until the window is fully built)."""
        if getattr(self, "blip", None) is not None:
            self.blip.on_event(event, **ctx)

    def log(self, text: str):
        if hasattr(self, "logbox"):
            self.logbox.appendPlainText(text)
        else:
            self._pending_log = getattr(self, "_pending_log", []) + [text]

    def _update_plugin_label(self):
        folder = str(self.plugins.folder)
        fm = self.plugin_dir_label.fontMetrics()
        self.plugin_dir_label.setText("Folder: " + fm.elidedText(folder, QtCore.Qt.ElideMiddle, 240))
        self.plugin_dir_label.setToolTip(f"Plugins are loaded from: {folder}")
        self.plugin_dir_label.setToolTip(str(self.plugins.folder))

    def _scenario_changed(self, *_):
        i = self.scenario.currentIndex()
        if i >= 0:
            self.scn_desc.setText(self.scenario.itemData(i, QtCore.Qt.ToolTipRole) or "")
            self.src_scn.setChecked(True)
            if self.frames["A"] and not self.is_running():  # old results must not stand under the new scene's name
                self._reset_results()
                self._clear_views("press Run")
            self.blip_event(
                "scenario",
                name=self.scenario.currentData(),
                desc=self.scenario.itemData(i, QtCore.Qt.ToolTipRole) or "",
            )

    # ---------------- SAR ----------------
    def _sar_mode_changed(self, on: bool):
        self.views_stack.setCurrentIndex(1 if on else 0)
        for panel in (self.chain_a, self.chain_b):
            panel.set_sar_mode(on)
        self.sar_scene.setEnabled(on or self.sar_file is None)
        for w in (self.slider, self.b_play):
            w.setEnabled(not on)
        self._sar_label()
        if on:
            self.blip_event("sar_mode")

    def _sar_label(self):
        if self.sar_file is not None:
            self.sar_label.setText(f"{Path(self.sar_file).name} (coffee-can SAR recording, no truth)")
        else:
            i = self.sar_scene.currentIndex()
            self.sar_label.setText(self.sar_scene.itemData(i, QtCore.Qt.ToolTipRole) or "" if i >= 0 else "")

    def open_sar_recording(self, path: str | None = None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open SAR recording", str(Path.home()), "Coffee-can audio (*.wav)"
            )
        if not path:
            return
        self.sar_file = str(path)
        self.src_sar.setChecked(True)
        self._sar_label()
        self.log(f"SAR recording selected: {path}")
        self.blip_event("sar_recording", name=Path(path).name)

    def _make_sar_scene(self):
        from .. import sar

        if self.sar_file is not None:
            return sar.load_coffeecan_sar(self.sar_file)
        name = self.sar_scene.currentData()
        if not name:
            raise ValueError("no SAR scene available")
        return core.get_sar_scene(name)

    def run_sar(self):
        try:
            scene = self._make_sar_scene()
        except Exception as exc:
            self.log("ERROR opening the SAR data:\n" + core.explain_error(exc, []))
            self.blip_event("error", error=f"{type(exc).__name__}: {exc}")
            return
        self.sar_scene_obj = scene
        self.sar_res = {"a": {}, "b": {}}
        self.sar_imgs = {}
        sa, sb = self.chain_a.sar_spec(), self.chain_b.sar_spec()
        self.log(f"SAR run on {scene.name}: A = {sa.label()}\n     B = {sb.label()}")
        self.sar_target.blockSignals(True)
        self.sar_target.clear()
        for t in scene.truth or []:
            self.sar_target.addItem(f"{t[2] if len(t) > 2 else ''} (x {t[0]:.2f} m, y {t[1]:.2f} m)", (t[0], t[1]))
        if not scene.truth:
            self.sar_target.addItem("brightest point", None)
        self.sar_target.blockSignals(False)
        for v in (self.sar_a, self.sar_b):
            v.show_image(None, None, None, None)
            v.set_message("forming the image...")
        self.sar_table.clearContents()
        self.sar_verdict.setText("running...")
        self.worker = SARWorker(scene, sa, sb, plugin_files=self.plugins.files())
        self.worker.image.connect(self._on_sar_image)
        self.worker.failed.connect(self._on_sar_failed)
        self.worker.done.connect(self._on_sar_done)
        self.worker.finished.connect(self._on_finished)
        self.b_run.setEnabled(False)
        self.b_reload.setEnabled(False)
        self.progress.setRange(0, 2)
        self.progress.setValue(0)
        self.progress.setFormat("%v / %m images")
        self.worker.start()

    def _on_sar_image(self, chain, img, metrics):
        self.sar_imgs[chain] = img
        self.sar_res[chain.lower()] = metrics
        self.progress.setValue(len(self.sar_imgs))
        self._show_sar()
        self._update_sar_table()

    def _on_sar_failed(self, msg):
        self.log("ERROR forming the SAR image:\n" + msg)
        self._chain_problem = "SAR image failed: " + msg.split("\n")[0]
        self._show_problems()
        self.blip_event("sar_failed", error=msg)
        for c, v in (("A", self.sar_a), ("B", self.sar_b)):
            if c not in self.sar_imgs:
                v.set_message(f"chain {c} failed - see the log")

    def _on_sar_done(self, res):
        self.log("\n" + core.format_sar_table(res["a"], res["b"]))
        self.log(core.sar_verdict(res["a"], res["b"]))
        self.blip_event("sar_done", sa=res["a"], sb=res["b"])

    def _update_sar_table(self):
        sa, sb = self.sar_res.get("a", {}), self.sar_res.get("b", {})
        for r, (_, a, b, win) in enumerate(core.sar_rows(sa, sb)):
            for c, text in enumerate((a, b, win)):
                it = QtWidgets.QTableWidgetItem(text)
                it.setTextAlignment(QtCore.Qt.AlignCenter)
                if (c == 0 and win == "A") or (c == 1 and win == "B"):
                    it.setBackground(QtGui.QColor(theme.GOOD_BG))
                    it.setForeground(QtGui.QColor(theme.GOOD_TEXT))
                self.sar_table.setItem(r, c, it)
        if sa and sb:
            th = core.format_sar_table(sa, sb).splitlines()[-1]
            text = core.sar_verdict(sa, sb) + ("\n" + th if th.startswith("theoretical") else "")
            self.sar_verdict.setText(text)
            self.sar_verdict.setStyleSheet("" if sa.get("has_truth") else f"color: {theme.WARN_TEXT};")

    def _show_sar(self):
        scene = getattr(self, "sar_scene_obj", None)
        if scene is None:
            return
        x, y = np.asarray(scene.x_grid), np.asarray(scene.y_grid)
        sel = self.sar_target.currentData()
        if sel is None:
            ref = self.sar_imgs.get("A", self.sar_imgs.get("B"))
            if ref is not None:
                iy, ix = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
                sel = (float(x[ix]), float(y[iy]))
        for c, view in (("A", self.sar_a), ("B", self.sar_b)):
            if c in self.sar_imgs:
                view.show_image(self.sar_imgs[c], x, y, scene.truth, sel)
        if sel is None:
            return
        for c in ("A", "B"):
            img = self.sar_imgs.get(c)
            if img is None:
                self.sar_curves["x" + c].setData([], [])
                self.sar_curves["r" + c].setData([], [])
                continue
            xs, xc, ys, rc = core.sar_cut(img, x, y, *sel)
            self.sar_curves["x" + c].setData(xs, xc)
            self.sar_curves["r" + c].setData(ys, rc)
        m = self.sar_res.get("a") or self.sar_res.get("b") or {}
        for key, centre, w in (
            ("x", sel[0], m.get("cross_range_res_theory_m")),
            ("r", sel[1], m.get("range_res_theory_m")),
        ):
            ok = w is not None and np.isfinite(w)
            for i, sgn in ((1, -1), (2, 1)):
                line = self.sar_curves[f"{key}T{i}"]
                line.setVisible(bool(ok))
                if ok:
                    line.setPos(centre + sgn * w / 2)
        if sel is not None and scene.truth:
            span_x = 6 * float(m.get("cross_range_res_theory_m") or 1.0)
            span_r = 6 * float(m.get("range_res_theory_m") or 1.0)
            self.sar_xcut.setXRange(sel[0] - span_x, sel[0] + span_x, padding=0)
            self.sar_rcut.setXRange(sel[1] - span_r, sel[1] + span_r, padding=0)

    def _source_mode_changed(self, scenario_on: bool):
        """Grey out whichever source is not in use, so it is obvious what A and B will process."""
        for w in (self.scenario, self.scn_desc, self.n_frames):
            w.setEnabled(scenario_on)
        self.rec_label.setEnabled(not scenario_on)
        for panel in (self.chain_a, self.chain_b):
            panel.real_data.setChecked(self._recording_is_real and not scenario_on)

    # ---------------- plugins ----------------
    def _after_plugin_change(self):
        self.chain_a.refresh_stages()
        self.chain_b.refresh_stages()
        self._update_watch()
        self._show_problems()

    def _show_problems(self):
        """Red box: plugin files that failed to load, and a chain that failed in the last run."""
        parts = []
        errs = self.plugins.errors
        if errs:
            first = next(iter(errs))
            parts.append(
                f"Plugin problem in {Path(first).name}: {errs[first]}"
                + (f"  (+{len(errs) - 1} more)" if len(errs) > 1 else "")
            )
        if getattr(self, "_chain_problem", ""):
            parts.append(self._chain_problem)
        if parts:
            self.plugin_problem.setText("\n".join(parts) + "\nSee the log for where, why and how to fix it.")
            self.plugin_problem.show()
        else:
            self.plugin_problem.hide()

    def reload_plugins(self):
        lines = self.plugins.reload()
        for line in lines:
            self.log(line)
        self._after_plugin_change()
        self._blip_plugins(lines)

    def _blip_plugins(self, lines):
        """Blip: a plugin problem first (kindly), otherwise which stages were loaded."""
        errors = [ln for ln in lines if ln.lstrip().startswith("ERROR")]
        if errors:
            self.blip_event("plugin_error", error=errors[0].strip())
            return
        stages = [m.group(1) for m in (re.search(r"loaded \S+: (.+)$", ln) for ln in lines) if m]
        if stages:
            self.blip_event("plugin_loaded", stages=", ".join(stages))

    def open_plugin(self, path: str | None = None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open plugin", str(self.plugins.folder), "Python (*.py)"
            )
        if path:
            lines = self.plugins.add(path)
            for line in lines:
                self.log(line)
            self._after_plugin_change()
            self._blip_plugins(lines)

    def _update_watch(self):
        if not hasattr(self, "watcher"):
            return
        want = [str(p) for p in self.plugins.files() if p.is_file()]
        if self.plugins.folder.is_dir():
            want.append(str(self.plugins.folder))
        have = self.watcher.files() + self.watcher.directories()
        gone = [w for w in have if w not in want]
        if gone:
            self.watcher.removePaths(gone)
        new = [w for w in want if w not in have]
        if new:
            self.watcher.addPaths(new)

    def _plugin_file_changed(self, *_):
        if self.auto_reload.isChecked():
            self._reload_timer.start()

    def _auto_reload(self):
        if self.is_running():
            self._reload_pending = True  # never swap code under a running chain
            return
        self.log("plugin file changed on disk: reloading...")
        self.reload_plugins()

    def choose_plugin_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Plugin folder", str(self.plugins.folder))
        if d:
            self.plugins.folder = Path(d)
            self._update_plugin_label()
            self.reload_plugins()

    # ---------------- source ----------------
    def open_recording(self):
        dlg = FileDialog(self, self.file_params)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        try:
            p = dlg.params()
            self.source_file = core.make_file_source(p)
        except Exception as exc:
            self.log(f"ERROR opening recording: {type(exc).__name__}: {exc}")
            self.blip_event("error", error=f"{type(exc).__name__}: {exc}")
            QtWidgets.QMessageBox.warning(self, "Could not open recording", str(exc))
            return
        self.set_recording(p, self.source_file)

    def set_recording(self, p: core.FileParams, source=None):
        """Make ``p`` the current recording; the label always names the file actually used."""
        source = source if source is not None else core.make_file_source(p)
        self.file_params = p
        kind = getattr(source, "kind", "raw")
        stages = {"raw": "full chains", "rd": "CFAR onward (map is pre-processed)"}.get(
            kind, "detection filter + tracker (detections only)"
        )
        dev = p.extra.get("device") if p.kind == "device" else ""
        sign = "  (Doppler sign flipped)" if int(p.doppler_sign) == -1 else ""
        beta = reader_is_alpha(p, dev)
        self.rec_label.setText(
            f"{Path(p.path).name}\n{FileDialog.KIND_LABELS[p.kind]}"
            f"{' - ' + dev if dev else ''} - {stages}{sign}"
            + ("\nAlpha reader: not yet checked on a real file from this radar" if beta else "")
        )
        self._recording_is_real = core.is_real(source)
        self.src_file.setChecked(True)
        self._source_mode_changed(False)
        self.log(f"recording ready: {p.path}")
        if beta:
            self.log(
                "note: this device reader is alpha - it was tested on files built from the vendor's "
                "documents, not yet on a real recording. Check range and velocity (and its sign) on a "
                "known target before trusting it. See docs/maturity.md."
            )
        self.blip_event("recording", name=Path(p.path).name)

    def _make_source(self):
        if self.src_file.isChecked():
            if self.file_params is None:
                raise ValueError("no recording opened yet (use 'Open recording...')")
            return core.make_file_source(self.file_params)  # fresh source each run
        name = self.scenario.currentData()
        if not name:
            raise ValueError("no scenario available")
        return core.get_scenario(name, self.n_frames.value() or None)

    # ---------------- running ----------------
    def run(self):
        if self.worker is not None and self.worker.isRunning():
            return
        if self.src_sar.isChecked():
            self._clear_views()
            self.run_sar()
            return
        try:
            source = self._make_source()
        except Exception as exc:
            self.log(f"ERROR: {exc}")
            self.blip_event("error", error=str(exc))
            return
        self._reset_results()
        self.source = source
        self.n_total = int(getattr(source, "n_frames", 0) or 0)
        self.progress.setRange(0, self.n_total)  # (0, 0) = busy indicator when the length is unknown
        self.progress.setValue(0)
        self.progress.setFormat("%v / %m frames")
        self.spec_a, self.spec_b = self.chain_a.spec(), self.chain_b.spec()
        self.log(f"run: A = {self.spec_a.label()}\n     B = {self.spec_b.label()}")
        self._clear_views()
        self.worker = ABWorker(source, self.spec_a, self.spec_b, plugin_files=self.plugins.files())
        self.worker.chain_scores.connect(self._on_chain_scores)
        self.worker.tracking.connect(self._on_tracking)
        self.worker.frame.connect(self._on_frame)
        self.worker.chain_done.connect(self._on_chain_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.all_truth.connect(self._on_all_truth)
        self.worker.log.connect(self.log)
        self.worker.finished.connect(self._on_finished)
        self.b_run.setEnabled(False)
        self.b_reload.setEnabled(False)
        self.b_stop.setEnabled(True)
        self._stopped = False
        self.blip_event("run_started")
        self.worker.start()

    def stop(self):
        if self.worker is not None:
            self.worker.stop()
            self._stopped = True
            self.log("stopping after the current frame...")

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _on_frame(self, chain, i, n, slim, score, truth):
        self.frames[chain][i] = slim
        self.scores[chain][i] = score
        if truth is not None:
            self.truth[i] = truth
        if n and n > self.n_total:
            self.n_total = n
            self.progress.setRange(0, n)
        if self.n_total:
            self.progress.setValue(max(len(self.frames["A"]), len(self.frames["B"])))
        n_av = max(len(self.frames["A"]), len(self.frames["B"]))
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(n_av - 1, 0))
        self.slider.blockSignals(False)
        if len(self.frames["A"]) == 1 and chain == "A" and slim.has_map:
            self.cut_bin.setRange(0, slim.power.shape[1] - 1)
            self.cut_bin.setValue(self._default_cut_bin(slim, truth))
        if chain == "A" or i == self.cur:
            if chain == "A" and not self.b_play.isChecked():
                self.cur = i
                self.slider.blockSignals(True)
                self.slider.setValue(i)
                self.slider.blockSignals(False)
            self.show_frame(self.cur)
        self._update_perframe()

    def _default_cut_bin(self, f: SlimFrame, truth) -> int:
        ra = f.range_axis
        if len(ra) < 2 or not np.all(np.isfinite(ra)):
            return 0
        if truth:
            return int(np.argmin(np.abs(ra - float(truth[0].range))))
        return int(np.unravel_index(np.argmax(f.power), f.power.shape)[1])

    def _on_chain_done(self, chain, summary):
        self.summary[chain] = summary
        self.log(
            f"chain {chain} done: pd={core.fmt('pd', summary.get('pd'))}, "
            f"false/frame={core.fmt('false_per_frame', summary.get('false_per_frame'))}, "
            f"range_rmse={core.fmt('range_rmse', summary.get('range_rmse'))} m, "
            f"velocity_rmse={core.fmt('velocity_rmse', summary.get('velocity_rmse'))} m/s, "
            f"{core.fmt('mean_ms', summary.get('mean_ms'))} ms/frame"
        )
        self._update_table()

    def _on_all_truth(self, all_truth):
        self.all_truth = {i: t for i, t in enumerate(all_truth or []) if t is not None}
        self.show_frame(self.cur)

    def _on_chain_scores(self, chain, scores):
        self.full_scores[chain] = scores

    def _on_failed(self, chain, msg):
        other = "" if chain == "A+B" else " (the other chain still runs)"
        self.log(
            f"ERROR in chain {chain}{other}:\n{msg}\n  Fix the plugin, save it (auto-reload) or press "
            "Reload, then Run again."
        )
        self.summary[chain] = {}
        self.failed_chains.add(chain)
        first = msg.split("\n")[1] if "\n" in msg else msg
        self._chain_problem = f"Chain {chain} failed: {first}"
        self._show_problems()
        self.blip_event("chain_failed", chain=chain, error=first)
        for c, view in (("A", self.rd_a), ("B", self.rd_b)):
            if c in chain:
                view.set_message(f"chain {c} failed - see the log")
        self._update_table()

    def _on_finished(self):
        if isinstance(self.worker, SARWorker):
            self.progress.setRange(0, 2)
            self.progress.setValue(len(getattr(self, "sar_imgs", {})))
            self.b_run.setEnabled(True)
            self.b_reload.setEnabled(True)
            if self._reload_pending:
                self._reload_pending = False
                self._auto_reload()
            return
        n_av = max(len(self.frames["A"]), len(self.frames["B"]))
        self.progress.setRange(0, max(n_av, 1))
        self.progress.setValue(n_av)
        self.b_run.setEnabled(True)
        self.b_reload.setEnabled(True)
        self.b_stop.setEnabled(False)
        self.show_frame(self.cur)
        self._zoom_topdown()
        self._update_table()
        if self.summary["A"] and self.summary["B"]:
            self.log(
                "\n" + core.format_table(self.summary["A"], self.summary["B"], paired=getattr(self, "_paired", None))
            )
            self.log(self.verdict.text())
            truth = core.has_truth(self.summary["A"]) or core.has_truth(self.summary["B"])
            self.blip_event(
                "run_done" if truth else "run_no_truth",
                sa=self.summary["A"],
                sb=self.summary["B"],
                paired=getattr(self, "_paired", None),
                stopped=getattr(self, "_stopped", False),
            )
        if self._reload_pending:
            self._reload_pending = False
            self._auto_reload()

    # ---------------- views ----------------
    def _clear_views(self, message="processing..."):
        for v in (self.rd_a, self.rd_b):
            v.show_frame(None, None, None)
            v.set_message(message)
            v.reset_axes()
        for c in (
            self.cut_pa,
            self.cut_pb,
            self.cut_ta,
            self.cut_tb,
            self.pf_da,
            self.pf_db,
            self.pf_fa,
            self.pf_fb,
            self.pf_nt,
        ):
            c.setData([], [])
        for s in (
            self.top_a,
            self.top_b,
            self.top_t,
            self.top_o,
            self.cut_truth,
            self.trk_a,
            self.trk_b,
            self.trk_dev,
            self.top_dev,
        ):
            s.clear()
        self.table.clearContents()
        self.track_table.clearContents()
        for c in ("A", "B"):
            self._draw_tracks(c, self.trk_a if c == "A" else self.trk_b, [])
        self.verdict.setText("" if message == "press Run" else "running...")
        self.verdict.setStyleSheet("")
        self._chain_problem = ""
        self._show_problems()
        if self.present is not None and self.present.isVisible():
            self.present.show_frame()

    def goto(self, i: int):
        n_av = max(len(self.frames["A"]), len(self.frames["B"]))
        if n_av == 0:
            return
        i = int(np.clip(i, 0, n_av - 1))
        self.cur = i
        if self.slider.value() != i:
            self.slider.blockSignals(True)
            self.slider.setValue(i)
            self.slider.blockSignals(False)
        self.show_frame(i)

    def _toggle_play(self, on):
        self.b_play.setText("❚❚" if on else "▶")
        self.b_play.setAccessibleName("Pause" if on else "Play")
        self.timer.start() if on else self.timer.stop()

    def _tick(self):
        n_av = max(len(self.frames["A"]), len(self.frames["B"]))
        if n_av:
            self.goto((self.cur + 1) % n_av)

    def show_frame(self, i: int):
        fa, fb = self.frames["A"].get(i), self.frames["B"].get(i)
        truth = self.truth.get(i)
        scored = {getattr(t, "label", None) for t in (truth or [])}
        others = [t for t in (self.all_truth.get(i) or []) if getattr(t, "label", None) not in scored]
        n_av = max(len(self.frames["A"]), len(self.frames["B"]))
        self.frame_lab.setText(f"frame {i + 1} / {max(n_av, self.n_total)}" if n_av else "frame - / -")
        ref = fa or fb
        if ref is not None and not ref.has_map:
            ref = None  # detection-only data: no map, no CFAR cut
        cut_r = None
        if ref is not None and len(ref.range_axis) > 1:
            rb = min(self.cut_bin.value(), len(ref.range_axis) - 1)
            cut_r = float(ref.range_axis[rb])
            self.cut_range_lab.setText(f"= {cut_r:.2f} m")
        elif ref is not None:
            self.cut_range_lab.setText("(CW: single range bin)")
        self.rd_a.show_frame(fa, truth, cut_r, others)
        self.rd_b.show_frame(fb, truth, cut_r, others)
        note = None
        if ref is not None and len(ref.velocity_axis) > 1:
            note = core.ambiguity_note(
                ref.velocity_axis, list((fa.detections if fa else []) or []) + list((fb.detections if fb else []) or [])
            )
        if note:
            self.amb_banner.setText(note + "  (hover for why)")
            if note != getattr(self, "_amb_logged", None) and "Speed limit" in note and "detection(s)" not in note:
                self._amb_logged = note
                self.log("NOTE: " + note)
        self.amb_banner.setVisible(bool(note) and not self.src_sar.isChecked())
        zoom = self.rd_a.zoom_v or self.rd_b.zoom_v
        if zoom != getattr(self, "_cut_zoom", None):
            self._cut_zoom = zoom
            if zoom is not None:
                self.cut.setXRange(*zoom, padding=0)
                self.log(
                    f"velocity axis spans {np.ptp(ref.velocity_axis) if ref is not None else 0:.0f} m/s; "
                    f"views zoomed to {zoom[0]:.0f}..{zoom[1]:.0f} m/s where the echoes are "
                    "(scroll or drag on a plot to see everything; right-click > View All)."
                )
            else:
                self.cut.enableAutoRange()
        # CFAR cut
        for f, cp, ct in ((fa, self.cut_pa, self.cut_ta), (fb, self.cut_pb, self.cut_tb)):
            if f is None or not f.has_map:
                cp.setData([], [])
                ct.setData([], [])
                continue
            v, p, t = core.cfar_cut(f, self.cut_bin.value())
            cp.setData(v, p)
            ok = np.isfinite(t)
            ct.setData(v[ok], t[ok]) if ok.any() else ct.setData([], [])
        if fa is not None and fb is not None and fa.has_map and fb.has_map and np.array_equal(fa.power, fb.power):
            self.cut_pb.setData([], [])  # identical power maps: show one curve
        if ref is not None and truth and cut_r is not None:
            dr = abs(ref.range_axis[1] - ref.range_axis[0])
            tr, tv, _, _ = core.truth_points(truth)
            near = np.abs(tr - cut_r) <= 1.5 * dr
            v, p, _ = core.cfar_cut(ref, self.cut_bin.value())
            self.cut_truth.setData(tv[near], np.interp(tv[near], v, p) if near.any() else [])
        else:
            self.cut_truth.clear()
        # top-down
        for f, sc in ((fa, self.top_a), (fb, self.top_b)):
            if f is None:
                sc.clear()
            else:
                _, _, x, y = core.detection_points(f.detections)
                ok = np.isfinite(x) & np.isfinite(y)
                sc.setData(x[ok], y[ok])
        cw_ref = fa or fb
        is_cw = (
            cw_ref is not None
            and cw_ref.has_map
            and (len(cw_ref.range_axis) < 2 or not np.all(np.isfinite(cw_ref.range_axis)))
        )
        self.top_msg.setVisible(bool(is_cw))
        if is_cw:  # truth would sit at a position the radar cannot measure: do not suggest otherwise
            truth_xy, others_xy = None, None
        else:
            truth_xy, others_xy = truth, others
        _, _, tx, ty = core.truth_points(truth_xy)
        self.top_t.setData(tx, ty)
        _, _, ox, oy = core.truth_points(others_xy)
        self.top_o.setData(ox, oy)
        for c, f, it in (("A", fa, self.trk_a), ("B", fb, self.trk_b)):
            self._draw_tracks(c, it, (f.tracks if f is not None else None) or [], hide=bool(is_cw))
        dtr = (ref_any.device_tracks if (ref_any := fa or fb) is not None else None) or []
        self.trk_dev.setData([float(t.get("x", np.nan)) for t in dtr], [float(t.get("y", np.nan)) for t in dtr])
        dd = (ref_any.device if ref_any is not None else None) or []
        if dd and not ref_any.has_map:
            _, _, dx, dy = core.detection_points(dd)
            self.top_dev.setData(dx, dy)
        else:
            self.top_dev.clear()
        self.pf_cur.setPos(i)
        if self.present is not None and self.present.isVisible():
            self.present.show_frame()

    def open_present(self, full_screen: bool = True):
        """One large plot that follows this window (see :mod:`radarbench.studio.present`)."""
        if self.present is None:
            from .present import PresentWindow

            self.present = PresentWindow(self, RDView)
        self.present.showFullScreen() if full_screen else self.present.show()
        self.present.restyle()  # the look may have changed since last time
        self.present.show_frame()

    def _zoom_topdown(self):
        """Fit the top-down view to everything that happened (truth, detections, tracks) plus a margin,
        so trails and labels are readable instead of crammed into the middle."""
        xs, ys = [0.0], [0.0]  # always keep the radar in view
        for i, t in self.truth.items():
            _, _, x, y = core.truth_points(t)
            xs += list(x)
            ys += list(y)
        for c in ("A", "B"):
            for f in self.frames[c].values():
                _, _, x, y = core.detection_points(f.detections)
                xs += list(x)
                ys += list(y)
                for t in f.tracks or []:
                    if isinstance(t, dict):
                        xs.append(t.get("x", np.nan))
                        ys.append(t.get("y", np.nan))
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        ok = np.isfinite(xs) & np.isfinite(ys)
        if ok.sum() < 2:
            return
        x0, x1, y0, y1 = xs[ok].min(), xs[ok].max(), ys[ok].min(), ys[ok].max()
        m = max(3.0, 0.1 * max(x1 - x0, y1 - y0))
        self.top.setRange(xRange=(x0 - m, x1 + m), yRange=(y0 - m, y1 + m), padding=0)

    def _draw_tracks(self, chain, marker, snaps, hide=False, max_labels: int = 30):
        """Confirmed tracks: '+', trail of the last positions, velocity arrow to where the object will be in
        1 s, dotted 2-sigma position ellipse and the track number. Tentative tracks: small dashed '+'."""
        art = self.trk_art[chain]
        for lab in art["labels"]:
            self.top.removeItem(lab)
        art["labels"] = []
        snaps = (
            [
                t
                for t in snaps
                if t.get("kind", "xy") == "xy" and np.isfinite(t.get("x", np.nan)) and np.isfinite(t.get("y", np.nan))
            ]
            if not hide
            else []
        )
        conf = [t for t in snaps if t["confirmed"]]
        tent = [t for t in snaps if not t["confirmed"]]
        marker.setData([t["x"] for t in conf], [t["y"] for t in conf])
        art["tent"].setData([t["x"] for t in tent], [t["y"] for t in tent])

        def joined(parts):
            parts = [np.asarray(p, float) for p in parts if len(p)]
            if not parts:
                return np.zeros(0), np.zeros(0)
            seq = np.vstack([np.vstack([p, [[np.nan, np.nan]]]) for p in parts])
            return seq[:, 0], seq[:, 1]

        art["trail"].setData(*joined([np.vstack([t["trail"], [[t["x"], t["y"]]]]) for t in conf]))
        vel = [
            np.array([[t["x"], t["y"]], [t["x"] + t["vx"], t["y"] + t["vy"]]])
            for t in conf
            if np.isfinite(t["vx"]) and np.isfinite(t["vy"])
        ]
        art["vel"].setData(*joined(vel))
        art["ell"].setData(*joined([core.ellipse_points(t["x"], t["y"], t["cov"]) for t in conf]))
        for t in conf[:max_labels]:
            lab = pg.TextItem(f"#{t['id']}", color=art["color"], anchor=(0, 1))
            lab.setPos(t["x"], t["y"])
            self.top.addItem(lab)
            art["labels"].append(lab)

    def _on_tracking(self, chain, summary):
        self.track_summary[chain] = summary or {}
        ta, tb = self.track_summary.get("A", {}), self.track_summary.get("B", {})
        for r, (_, a, b, win) in enumerate(core.track_rows(ta, tb)):
            for c, text in enumerate((a, b, win)):
                it = QtWidgets.QTableWidgetItem(text)
                it.setTextAlignment(QtCore.Qt.AlignCenter)
                if (c == 0 and win == "A") or (c == 1 and win == "B"):
                    it.setBackground(QtGui.QColor(theme.GOOD_BG))
                    it.setForeground(QtGui.QColor(theme.GOOD_TEXT))
                self.track_table.setItem(r, c, it)
        if not (ta or tb) and chain == "B":
            self.track_note.setText(
                "No truth available: the tracks are drawn in the top-down view, but they "
                "cannot be scored without knowing where the real objects were."
            )
        elif ta and tb:
            note = (
                "Tracks follow each chain's detections over time (top-down view: trail, velocity arrow = where "
                "the object will be in 1 s, dotted 2-sigma ellipse)."
            )
            pt = core.paired_track_errors(ta, tb)
            if pt["n_pairs"] and (pt["n_a"] != pt["n_pairs"] or pt["n_b"] != pt["n_pairs"]):
                note += (
                    " The chains tracked different objects, so the error marks compare them like for like. "
                    + core.paired_track_text(pt)
                )
            self.track_note.setText(note)
            self.log(core.format_track_table(ta, tb))

    def _update_perframe(self):
        for chain, cd, cf in (("A", self.pf_da, self.pf_fa), ("B", self.pf_db, self.pf_fb)):
            idx = sorted(self.scores[chain])
            if not idx:
                continue
            counts = [core.score_counts(self.scores[chain][k]) for k in idx]
            cd.setData(idx, [c[0] for c in counts])
            if not self.truth:  # no ground truth (recording): false alarms are unknown, do not draw 0
                cf.setData([], [])
                continue
            fx = [k for k, c in zip(idx, counts) if c[1] >= 0]
            cf.setData(fx, [c[1] for c in counts if c[1] >= 0])
        if self.truth:
            ti = sorted(self.truth)
            self.pf_nt.setData(ti, [len(self.truth[k] or []) for k in ti])

    def _update_table(self):
        paired = None
        if self.full_scores["A"] is not None and self.full_scores["B"] is not None:
            paired = core.paired_errors(self.full_scores["A"], self.full_scores["B"])
        self._paired = paired
        rows = core.summary_rows(self.summary["A"], self.summary["B"], paired)
        self.table.setRowCount(len(rows))  # a radar that moves has one row more
        self.table.setVerticalHeaderLabels([name for name, *_ in rows])
        for r, (_, a, b, win) in enumerate(rows):
            for c, text in enumerate((a, b, win)):
                it = QtWidgets.QTableWidgetItem(text)
                it.setTextAlignment(QtCore.Qt.AlignCenter)
                if (c == 0 and win == "A") or (c == 1 and win == "B"):
                    it.setBackground(QtGui.QColor(theme.GOOD_BG))
                    it.setForeground(QtGui.QColor(theme.GOOD_TEXT))
                self.table.setItem(r, c, it)
        sa, sb = self.summary["A"], self.summary["B"]
        if sa and sb:
            if self.spec_a == self.spec_b:
                text = "A and B have the same settings, so they find the same. Change one in B and run again."
                truth = core.has_truth(sa) or core.has_truth(sb)
                self.verdict.setText(text if truth else f"{text} {core.NO_TRUTH_TEXT}")
            else:
                self.verdict.setText(core.verdict(sa, sb, paired))
            no_truth = not (core.has_truth(sa) or core.has_truth(sb))
            self.verdict.setStyleSheet(f"color: {theme.WARN_TEXT};" if no_truth else "")
        elif self.failed_chains and not self.is_running():
            self.verdict.setText(
                f"Chain {' and '.join(sorted(self.failed_chains))} failed: no comparison. "
                "See the red box on the left and the log."
            )
        elif sa or sb:
            self.verdict.setText("waiting for the other chain...")

    def export_scenario(self):
        name = self.scenario.currentData()
        if not name:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save scenario as recording",
            str(Path.home() / f"{name}.orad.npz"),
            "radarbench recording (*.orad.npz)",
        )
        if not path:
            return
        try:
            n = core.export_scenario(name, path, self.n_frames.value() or None)
        except Exception as exc:
            self.log(f"ERROR saving recording: {type(exc).__name__}: {exc}")
            return
        self.log(
            f"saved {n} frames of {name} (raw data + truth) to {path}; open it with "
            "'Any radar (device adapters)' -> radarbench to compare chains on it with full scoring"
        )

    def copy_table(self):
        QtWidgets.QApplication.clipboard().setText(
            core.format_table(self.summary["A"], self.summary["B"], paired=getattr(self, "_paired", None))
        )
        self.log("metrics table copied to the clipboard")

    # ---------------- help ----------------
    def show_help(self):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("How A/B testing works")
        dlg.resize(680, 640)
        v = QtWidgets.QVBoxLayout(dlg)
        tb = QtWidgets.QTextBrowser()
        tb.setHtml(ABOUT_HTML)
        v.addWidget(tb)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        dlg.exec()

    def show_about(self):
        from .. import __version__

        QtWidgets.QMessageBox.about(
            self,
            "About RadarBench Studio",
            f"<b>RadarBench Studio</b> (radarbench {__version__})<br>"
            "Compare two radar processing chains on the same data.<br>"
            "MIT licence. Pure NumPy processing; PySide6 + pyqtgraph interface.",
        )

    def closeEvent(self, ev):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(5000)
        if self.present is not None:
            self.present.close()
        super().closeEvent(ev)


def apply_dark_palette(app: QtWidgets.QApplication):
    """Apply Studio's theme (kept under this name for existing callers; see :mod:`.theme`)."""
    theme.apply(app)


def _qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        theme.configure_high_dpi()
        app = QtWidgets.QApplication(sys.argv[:1])
    return app


def _install_excepthook(win: StudioWindow):
    """Unexpected exceptions in GUI callbacks go to the log panel instead of killing the app."""

    def hook(etype, value, tb):
        win.log("UNEXPECTED ERROR (please report):\n" + "".join(traceback.format_exception(etype, value, tb)))

    sys.excepthook = hook


def build_window(
    scenario=None,
    plugins=(),
    spec_a=None,
    spec_b=None,
    n_frames=None,
    plugin_dir=None,
    recording: core.FileParams | None = None,
    sar: dict | None = None,
    ui_theme: str | None = None,
):
    """The main window, set up from command-line style arguments.

    ``recording`` (a :class:`core.FileParams`) makes that recording the source instead of a
    scenario; opening it raises if the file cannot be read, so callers never silently get a
    different source than they asked for.
    """
    win = StudioWindow(plugin_dir)
    _install_excepthook(win)
    win.apply_theme(ui_theme or "modern", remember=False)
    for p in plugins:
        win.open_plugin(str(p))
    if scenario:
        i = win.scenario.findData(scenario)
        if i < 0:
            win.log(f"ERROR: unknown scenario {scenario!r}")
        else:
            win.scenario.setCurrentIndex(i)
    if n_frames:
        win.n_frames.setValue(int(n_frames))
    if recording is not None:
        if n_frames and not recording.max_frames:
            recording.max_frames = int(n_frames)
        win.set_recording(recording)  # raises with a plain message if it cannot be opened
    if spec_a is not None:
        win.chain_a.set_spec(spec_a)
    if spec_b is not None:
        win.chain_b.set_spec(spec_b)
    if sar:  # {"scene": name | None, "file": wav | None, "spec_a": SARSpec, "spec_b": SARSpec}
        if sar.get("file"):
            if not Path(sar["file"]).is_file():
                raise FileNotFoundError(f"no such file: {sar['file']}")
            win.open_sar_recording(sar["file"])
        else:
            i = win.sar_scene.findData(sar.get("scene"))
            if i < 0:
                raise KeyError(f"unknown SAR scene {sar.get('scene')!r}")
            win.sar_scene.setCurrentIndex(i)
            win.src_sar.setChecked(True)
        win.chain_a.set_sar_spec(sar.get("spec_a") or core.SARSpec())
        win.chain_b.set_sar_spec(sar.get("spec_b") or core.SARSpec())
    return win


def screenshot(path, frame=None, timeout_s: float = 600.0, hard_exit: bool = False, size=(1680, 1050), **kw) -> int:
    """Run A vs B offscreen, show a frame, save the window (``size`` = width, height) as PNG. Returns an exit code."""
    app = _qapp()
    apply_dark_palette(app)
    try:
        win = build_window(**kw)
    except Exception as exc:
        print(f"error: could not open the recording or scene: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    win.resize(*size)
    win.show()
    win.set_proportions(int(size[0]))
    app.processEvents()
    win.run()
    loop = QtCore.QEventLoop()
    if win.worker is not None:
        win.worker.finished.connect(loop.quit)
        QtCore.QTimer.singleShot(int(timeout_s * 1000), loop.quit)
        if win.worker.isRunning():
            loop.exec()
    app.processEvents()
    n_av = max(len(win.frames["A"]), len(win.frames["B"]))
    if n_av:
        win.goto(n_av // 2 if frame is None else frame)
    app.processEvents()
    ok = win.grab().save(str(path))
    print(("saved " if ok else "FAILED to save ") + str(path), flush=True)
    code = 0 if ok else 1
    if hard_exit:
        # Command-line one-shot: the PNG is written and flushed. Leave immediately so no
        # Qt object (worker thread, Blip's animation timer) is torn down at exit; that
        # teardown can crash on Windows even though the screenshot succeeded.
        sys.stderr.flush()
        os._exit(code)
    win.close()
    return code


def run_gui(**kw) -> int:
    app = _qapp()
    app.setApplicationName("RadarBench Studio")
    icon = blipmod.pixmap("blip_head.png")
    if not icon.isNull():  # Blip's head in the title bar and task bar (the installers use it too)
        app.setWindowIcon(QtGui.QIcon(icon))
    apply_dark_palette(app)
    try:
        win = build_window(**kw)
    except Exception as exc:
        print(f"error: could not open the recording: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if not kw.get("ui_theme"):
        saved = _settings_get("studio/theme", "modern")
        if saved in theme.THEMES and saved != "modern":
            win.apply_theme(saved, remember=False)
    fit_to_screen(win)
    win.show()
    QtCore.QTimer.singleShot(400, win.blip.maybe_welcome)  # non-modal hello from Blip (first runs only)
    return app.exec()
