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

import math
import os
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from radarbench.studio import theme  # noqa: E402

from . import blip as blipmod
from . import core
from .help import ABOUT_HTML, MATURITY_HELP, SAR_HELP_UI, STAGE_HELP, TRACKER_FILTER_NOTE, VIEW_HELP, WINDOW_HELP

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True, background=theme.PLOT_BG, foreground=theme.PLOT_FG)

COLOR_A = "#4c9be8"  # blue
COLOR_B = "#f28e2b"  # orange
COLOR_TRUTH = "#ffffff"
GOOD = theme.GOOD_BG


# --------------------------------------------------------------------------
# lightweight per-frame record (the full FrameResult holds the complex cube: too big to keep)
# --------------------------------------------------------------------------


@dataclass
class SlimFrame:
    power: np.ndarray
    threshold: np.ndarray | None
    detections: list
    range_axis: np.ndarray
    velocity_axis: np.ndarray
    device: list | None = None  # pre-processed recordings: the radar's own detections
    tracks: list | None = None  # detection-only recordings: radarbench tracker output for this chain
    device_tracks: list | None = None  # tracks the radar itself reported (dicts with x, y)

    @classmethod
    def from_result(cls, fr) -> "SlimFrame":
        thr = getattr(fr, "threshold", None)
        thr = None if thr is None else np.asarray(thr, dtype=np.float32)
        extras = getattr(fr, "extras", None) or {}
        f32 = lambda a: None if a is None else np.asarray(a, dtype=np.float32)
        flt = lambda a: None if a is None else np.asarray(a, dtype=float)
        return cls(
            f32(fr.power),
            thr,
            list(fr.detections),
            flt(fr.range_axis),
            flt(fr.velocity_axis),
            extras.get("device_detections"),
            extras.get("tracks"),
            extras.get("device_tracks"),
        )

    @property
    def has_map(self) -> bool:
        return self.power is not None


# --------------------------------------------------------------------------
# worker thread
# --------------------------------------------------------------------------


class ABWorker(QtCore.QThread):
    """Runs chains A and B on the same source in one pass, streaming frames back.

    Each dwell is simulated (or read) once and handed to both chains, so A and B
    see exactly the same numbers. If a chain raises (e.g. a buggy plugin), the
    chains are re-run one at a time so the healthy one still produces results.
    """

    frame = QtCore.Signal(str, int, int, object, object, object)  # chain, i, n (0 = unknown), SlimFrame, score, truth
    chain_done = QtCore.Signal(str, object)  # chain, summary dict
    all_truth = QtCore.Signal(object)  # list (per frame) of every object incl. unscored ones
    failed = QtCore.Signal(str, str)  # chain ("A", "B" or "A+B"), message
    log = QtCore.Signal(str)
    chain_scores = QtCore.Signal(str, object)  # chain, list[FrameScore] (for like-for-like errors)
    tracking = QtCore.Signal(str, object)  # chain, tracking summary dict (empty without truth)

    def __init__(
        self, source, spec_a: core.ChainSpec, spec_b: core.ChainSpec, max_frames=None, parent=None, plugin_files=()
    ):
        super().__init__(parent)
        self.source, self.specs, self.max_frames = source, {"A": spec_a, "B": spec_b}, max_frames
        self.plugin_files = list(plugin_files)
        self._stop = False
        period = float(getattr(source, "frame_period", 0.0) or 0.0) or 0.1
        self.period = period
        self.dwell = float(getattr(getattr(source, "waveform", None), "dwell_time", 0.0) or 0.0)
        self.targets = getattr(source, "targets", None)
        self.trackers = {
            c: core.ChainTracker(sp.association, sp.motion, tracker=sp.tracker) for c, sp in self.specs.items()
        }

    def _explain(self, exc, chain) -> str:
        kinds = (
            core.custom_kinds(self.specs[chain])
            if chain in self.specs
            else core.custom_kinds(self.specs["A"]) + core.custom_kinds(self.specs["B"])
        )
        head = (
            ("plugin stages in this chain: " + ", ".join(f"{k}={n}" for k, n in kinds))
            if kinds
            else "only built-in stages in this chain (please report this as a bug)"
        )
        return head + "\n" + core.explain_error(exc, self.plugin_files, kinds[0][0] if len(kinds) == 1 else None)

    def stop(self):
        self._stop = True

    def _emit(self, chain, i, n, fr, score, truth):
        slim = SlimFrame.from_result(fr)
        if slim.tracks is None and slim.has_map:  # map sources track inside run_map_compare
            try:
                tc = i * self.period + self.dwell / 2
                tv = core.truth_with_velocity(truth, self.targets, tc) if truth is not None else None
                slim.tracks = self.trackers[chain].step(fr.detections, tc, tv)
            except Exception as exc:  # tracking is a bonus view: never let it stop the comparison
                self.log.emit(f"tracker ({chain}) skipped this frame: {type(exc).__name__}: {exc}")
        self.frame.emit(chain, int(i), int(n or 0), slim, score, truth)

    def run(self):  # Qt entry point, runs in the worker thread
        from ..bench import compare

        def progress(i, n, frs, scores, truth):
            for chain, fr, sc in zip(("A", "B"), frs, scores):
                self._emit(chain, i, n, fr, sc, truth)

        if getattr(self.source, "is_map_source", False):  # AERIS-10: maps arrive already processed
            try:
                res = core.run_map_compare(
                    self.source, self.specs["A"], self.specs["B"], progress=progress, stop=lambda: self._stop
                )
            except Exception as exc:
                self.failed.emit("A+B", self._explain(exc, "A+B"))
                return
            self.chain_done.emit("A", dict(res["a"]))
            self.chain_done.emit("B", dict(res["b"]))
            return
        try:
            res = compare(
                self.source,
                self.specs["A"].to_settings(self.source),
                self.specs["B"].to_settings(self.source),
                max_frames=self.max_frames,
                keep_frames="none",
                progress=progress,
                stop=lambda: self._stop,
            )
        except Exception:
            self.log.emit("a chain raised an error; re-running A and B separately to find which one...")
            self._run_separately()
            return
        self.chain_scores.emit("A", list(res["runs"][0].scores))
        self.chain_scores.emit("B", list(res["runs"][1].scores))
        for c, key in (("A", "a"), ("B", "b")):
            self.tracking.emit(c, core.tracking_summary(res[key], self.trackers[c].summary()))
        self.chain_done.emit("A", dict(res["a"]))
        self.chain_done.emit("B", dict(res["b"]))
        self.all_truth.emit(list(res["runs"][0].all_truth))

    def _run_separately(self):
        self.trackers = {
            c: core.ChainTracker(sp.association, sp.motion, tracker=sp.tracker) for c, sp in self.specs.items()
        }
        for chain in ("A", "B"):
            if self._stop:
                return
            source = self.source
            if hasattr(source, "_src") and not isinstance(source._src, (list, tuple)) and not callable(source._src):
                self.failed.emit(chain, "cannot re-read this recording a second time")
                return
            try:
                run = core.run_one(
                    source,
                    self.specs[chain],
                    max_frames=self.max_frames,
                    progress=lambda i, n, fr, sc, truth, _c=chain: self._emit(_c, i, n, fr, sc, truth),
                    stop=lambda: self._stop,
                )
            except Exception as exc:  # a plugin raised: report it, keep the app alive
                self.failed.emit(chain, self._explain(exc, chain))
                continue
            self.chain_done.emit(chain, dict(run.summary))
            self.chain_scores.emit(chain, list(run.scores))
            self.tracking.emit(chain, core.tracking_summary(run.summary, self.trackers[chain].summary()))


# --------------------------------------------------------------------------
# chain panel
# --------------------------------------------------------------------------


def _fmt_pfa(p: float) -> str:
    """1e-06 -> '1e-6' (how people write it)."""
    m, _, e = f"{p:.3g}".partition("e")
    return f"{m}e{int(e)}" if e else m


class ChainPanel(QtWidgets.QGroupBox):
    """Dropdown per stage + key parameters for one chain (A or B)."""

    changed = QtCore.Signal()

    def __init__(self, title: str, color: str, parent=None):
        super().__init__(title, parent)
        self.color = color
        self.setStyleSheet(theme.chain_css(color))
        form = QtWidgets.QFormLayout(self)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)  # label above its box when narrow
        self.combos: dict[str, QtWidgets.QComboBox] = {}
        self._help: dict = {}  # widget -> its help text (the tooltip adds a maturity line for the choice)
        self._labels: dict = {}  # widget -> its row label
        for kind, label in (
            ("clutter", "Clutter removal"),
            ("cfar", "CFAR detector"),
            ("angle", "Angle estimator"),
            ("detections", "Detection filter"),
        ):
            cb = QtWidgets.QComboBox()
            cb.setToolTip(STAGE_HELP[kind])
            self._help[cb] = STAGE_HELP[kind]
            cb.currentIndexChanged.connect(self.changed)
            cb.currentIndexChanged.connect(self._refresh_badges)
            self.combos[kind] = cb
            lab = QtWidgets.QLabel(label)
            lab.setToolTip(STAGE_HELP[kind])
            self._labels[cb] = lab
            form.addRow(lab, cb)

        self.pfa = QtWidgets.QLineEdit("1e-6")
        self.pfa.setValidator(QtGui.QDoubleValidator(1e-15, 0.5, 15))
        self._row(form, "Pfa", self.pfa, "pfa")
        self.pfa.textChanged.connect(self._refresh_badges)

        def pair(lo, hi, a, b, key):
            w = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            sa, sb = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
            for s, v, nm in ((sa, a, "velocity"), (sb, b, "range")):
                s.setRange(lo, hi)
                s.setValue(v)
                s.setPrefix(f"{nm[0]}: ")
                s.setToolTip(STAGE_HELP[key])
                s.valueChanged.connect(self.changed)
                h.addWidget(s)
            return w, sa, sb

        w, self.guard_d, self.guard_r = pair(0, 16, 2, 2, "guard")
        self._row(form, "Guard cells", w, "guard")
        w, self.train_d, self.train_r = pair(0, 64, 4, 8, "train")
        self._row(form, "Training cells", w, "train")
        self.os_k = QtWidgets.QDoubleSpinBox()
        self.os_k.setRange(0.05, 1.0)
        self.os_k.setSingleStep(0.05)
        self.os_k.setValue(0.75)
        self._row(form, "OS rank", self.os_k, "os_k")
        self.rwin, self.dwin = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.rwin.addItems(core.WINDOWS)
        self.dwin.addItems([w for w in core.WINDOWS if w != "default"])
        self.dwin.setCurrentText("hann")
        self._row(form, "Range window", self.rwin, "range_window")
        self._row(form, "Doppler window", self.dwin, "doppler_window")
        for cb, key in ((self.rwin, "range_window"), (self.dwin, "doppler_window")):
            self._item_tips(cb, key, {n: WINDOW_HELP.get(n, n) for n in core.WINDOWS})
        # ---- CFAR options (16 Dec 2026): defaults reproduce the stock chain exactly ----
        self.equalise = QtWidgets.QCheckBox("flatten noise across range")
        self.equalise.toggled.connect(self.changed)
        self.equalise.toggled.connect(self._refresh_badges)
        self._row(form, "CFAR equalise", self.equalise, "equalise")
        self.real_data = QtWidgets.QCheckBox("leave out the radar's own leakage")
        self.real_data.toggled.connect(self.changed)
        self._row(form, "Real radar", self.real_data, "real_data")
        self.looks = QtWidgets.QComboBox()
        self.looks.addItems(["channels", "measured", "balanced"])
        self._item_tips(
            self.looks,
            "looks",
            {
                "channels": "channels: K = number of channels (as always)",
                "measured": "measured: measure each range column's looks",
                "balanced": "balanced: balance the channels, then measure",
            },
        )
        self.looks.currentIndexChanged.connect(self._looks_changed)
        self._row(form, "CFAR looks", self.looks, "looks")
        self.neighbours = QtWidgets.QSpinBox()
        self.neighbours.setRange(0, 4)
        self.neighbours.setSuffix(" each side")
        self.neighbours.valueChanged.connect(self._refresh_badges)
        self._row(form, "Balance neighbours", self.neighbours, "neighbours")
        self.signal_gate = QtWidgets.QDoubleSpinBox()
        self.signal_gate.setRange(0.0, 1.0)
        self.signal_gate.setSingleStep(0.05)
        self.signal_gate.setDecimals(2)
        self.signal_gate.setSpecialValueText("off")  # 0 = no gate
        self.signal_gate.valueChanged.connect(self._refresh_badges)
        self._row(form, "Signal gate", self.signal_gate, "signal_gate")
        # ---- detection error bars (PipelineSettings.uncertainty_model, 17 Dec 2026) ----
        self.uncertainty = QtWidgets.QComboBox()
        self.uncertainty.addItems(["extended", "crb"])
        self.uncertainty.currentIndexChanged.connect(self.changed)
        self._row(form, "Uncertainty", self.uncertainty, "uncertainty")
        # ---- angle: methods ported from published libraries (angle.PORTED_METHODS) ----
        self.angle_method = QtWidgets.QComboBox()
        for name in ("default",) + core.ported_methods():
            self.angle_method.addItem(name, name)
        self._item_tips(self.angle_method, "angle_method", core.ANGLE_METHOD_HELP)
        self.angle_method.currentIndexChanged.connect(self._refresh_badges)
        self._row(form, "Angle method (ported)", self.angle_method, "angle_method")
        self.tracker_kind = QtWidgets.QComboBox()
        self.tracker_kind.addItems(["gnn", "radarbench"])
        self.assoc, self.motion = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.assoc.addItems(["gnn", "jpda", "nn"])
        self.motion.addItems(["cv", "ct", "imm", "adaptive"])
        self._labels: dict = getattr(self, "_labels", {})
        for label, wdg, key in (
            ("Tracker", self.tracker_kind, "tracker"),
            ("Tracker association", self.assoc, "association"),
            ("Tracker motion", self.motion, "motion"),
        ):
            tip = core.TRACKER_HELP[key] + (TRACKER_FILTER_NOTE if key == "motion" else "")
            self._help[wdg] = tip
            wdg.setToolTip(tip)
            lab = QtWidgets.QLabel(label)
            lab.setToolTip(tip)
            self._labels[wdg] = lab
            form.addRow(lab, wdg)
        self._item_tips(
            self.tracker_kind,
            "tracker",
            {"gnn": "gnn: Stone Soup GNN port (default)", "radarbench": "radarbench: RadarBench's own tracker"},
        )
        self._item_tips(self.motion, "motion", {})
        self._item_tips(self.assoc, "association", {})
        self.tracker_kind.currentIndexChanged.connect(self._refresh_badges)
        self._form = form
        self._radar_widgets = [
            *self.combos.values(),
            self.pfa,
            w,
            self.os_k,
            self.rwin,
            self.dwin,
            self.guard_d.parentWidget(),
            self.equalise,
            self.real_data,
            self.looks,
            self.neighbours,
            self.signal_gate,
            self.uncertainty,
            self.angle_method,
            self.tracker_kind,
            self.assoc,
            self.motion,
        ]
        # ---- SAR imaging controls (shown only in SAR mode) ----
        self.sar_method = QtWidgets.QComboBox()
        self.sar_method.setToolTip(SAR_HELP_UI["method"])
        self.sar_window = QtWidgets.QComboBox()
        self.sar_window.addItems([x for x in core.WINDOWS if x != "default"])
        self.sar_window.setCurrentText("hann")
        self.sar_window.setToolTip(SAR_HELP_UI["window"])
        self.sar_aperture = QtWidgets.QComboBox()
        self.sar_aperture.addItems([x for x in core.WINDOWS if x != "default"])
        self.sar_aperture.setCurrentText("rect")
        self.sar_aperture.setToolTip(SAR_HELP_UI["aperture"])
        self.sar_upsample = QtWidgets.QSpinBox()
        self.sar_upsample.setRange(1, 32)
        self.sar_upsample.setValue(8)
        self.sar_upsample.setToolTip(SAR_HELP_UI["upsample"])
        self.sar_autofocus = QtWidgets.QCheckBox("on")
        self.sar_autofocus.setToolTip(SAR_HELP_UI["autofocus"])
        self._sar_widgets = []
        for label, wdg in (
            ("Image former", self.sar_method),
            ("Range window", self.sar_window),
            ("Aperture window", self.sar_aperture),
            ("Upsample", self.sar_upsample),
            ("Autofocus", self.sar_autofocus),
        ):
            lab = QtWidgets.QLabel(label)
            lab.setToolTip(wdg.toolTip())
            form.addRow(lab, wdg)
            self._sar_widgets.append(wdg)
        for wdg in (self.rwin, self.dwin, self.assoc, self.motion):
            wdg.currentIndexChanged.connect(self._refresh_badges)
        self.refresh_stages()
        self.set_sar_mode(False)
        self._looks_changed()

    # maturity (radarbench.maturity) of the current choice, appended to each control's tooltip
    _BADGE_KEYS = {
        "pfa": "pfa",
        "range_window": "rwin",
        "doppler_window": "dwin",
        "equalise": "equalise",
        "looks": "looks",
        "neighbours": "neighbours",
        "signal_gate": "signal_gate",
        "angle_method": "angle_method",
        "tracker": "tracker_kind",
        "association": "assoc",
        "motion": "motion",
    }

    def _value(self, key: str):
        if key in self.combos:
            return self.combos[key].currentData()
        w = getattr(self, self._BADGE_KEYS[key])
        if isinstance(w, QtWidgets.QComboBox):
            return w.currentData() if w.currentData() is not None else w.currentText()
        if isinstance(w, QtWidgets.QCheckBox):
            return w.isChecked()
        if w is self.signal_gate:
            return None if w.value() <= 0 else float(w.value())
        return w.value()

    def _refresh_badges(self, *_):
        """Re-write every tooltip as help text + one line of maturity for the current choice.

        The CFAR options are judged together with the rest of the chain (Pfa included), as the chain
        will actually run (core.cfar_claim), so a tooltip never says "within the stable claim" for a
        combination that was not proven."""
        if not hasattr(self, "angle_method"):
            return  # still building the panel
        sp = self.spec()
        for key in (*self.combos, *self._BADGE_KEYS):
            w = self.combos[key] if key in self.combos else getattr(self, self._BADGE_KEYS[key], None)
            if w is None or w not in self._help:
                continue
            value = getattr(sp, key) if key in core._CFAR_OPTIONS else self._value(key)
            tip = self._help[w] + "\n\n" + core.maturity_note(key, value, sp)
            w.setToolTip(tip)
            if w in self._labels:
                self._labels[w].setToolTip(tip)
        for cb, (key, texts) in self._item_texts.items():  # open drop-downs: each entry in this chain
            self._item_tips(cb, key, texts, sp)

    def _item_tips(self, cb: QtWidgets.QComboBox, key: str, texts: dict, spec=None):
        """Per-entry tooltips in an open drop-down: what the choice is + its maturity line."""
        if not hasattr(self, "_item_texts"):
            self._item_texts = {}
        self._item_texts[cb] = (key, texts)
        for i in range(cb.count()):
            name = cb.itemData(i) if cb.itemData(i) is not None else cb.itemText(i)
            cb.setItemData(i, f"{texts.get(name, name)}\n{core.maturity_note(key, name, spec)}", QtCore.Qt.ToolTipRole)

    def _looks_changed(self, *_):
        """Neighbours act only with looks=balanced, the signal gate only with measured looks: grey them out."""
        looks = self.looks.currentText()
        self.neighbours.setEnabled(looks == "balanced")
        self.signal_gate.setEnabled(looks != "channels")
        self.changed.emit()
        self._refresh_badges()

    def set_sar_mode(self, on: bool):
        """Show the SAR image-formation controls instead of the detection-chain controls."""
        for wdg in self._radar_widgets:
            self._form.setRowVisible(wdg, not on)
        for wdg in self._sar_widgets:
            self._form.setRowVisible(wdg, on)

    def sar_spec(self) -> core.SARSpec:
        return core.SARSpec(
            method=self.sar_method.currentData() or "backprojection",
            window=self.sar_window.currentText(),
            upsample=int(self.sar_upsample.value()),
            autofocus=self.sar_autofocus.isChecked(),
            aperture_window=self.sar_aperture.currentText(),
        )

    def set_sar_spec(self, spec: core.SARSpec):
        i = self.sar_method.findData(spec.method)
        if i >= 0:
            self.sar_method.setCurrentIndex(i)
        self.sar_window.setCurrentText(spec.window)
        self.sar_aperture.setCurrentText(spec.aperture_window)
        self.sar_upsample.setValue(int(spec.upsample))
        self.sar_autofocus.setChecked(bool(spec.autofocus))

    def _row(self, form, label, widget, key):
        widget.setToolTip(STAGE_HELP[key])
        lab = QtWidgets.QLabel(label)
        lab.setToolTip(STAGE_HELP[key])
        if hasattr(self, "_help"):
            self._help[widget] = STAGE_HELP[key]
            self._labels[widget] = lab
        form.addRow(lab, widget)

    def refresh_stages(self):
        """Repopulate dropdowns from the registry (after a plugin Reload), keeping the selection."""
        defaults = core.ChainSpec()
        for kind, cb in self.combos.items():
            cur = cb.currentData() or getattr(defaults, kind)
            cb.blockSignals(True)
            cb.clear()
            descs = {}
            for name, desc in core.available(kind):
                cb.addItem(name, name)
                descs[name] = desc or name
            self._item_tips(cb, kind, descs)
            i = cb.findData(cur)
            cb.setCurrentIndex(i if i >= 0 else 0)
            cb.blockSignals(False)
        if hasattr(self, "angle_method"):
            self._refresh_badges()
        if hasattr(self, "sar_method"):
            cur = self.sar_method.currentData() or "backprojection"
            self.sar_method.clear()
            for name, desc in core.sar_methods():
                self.sar_method.addItem(name, name)
                self.sar_method.setItemData(self.sar_method.count() - 1, desc or name, QtCore.Qt.ToolTipRole)
            i = self.sar_method.findData(cur)
            self.sar_method.setCurrentIndex(max(i, 0))

    def spec(self) -> core.ChainSpec:
        try:
            pfa = float(self.pfa.text())
        except ValueError:
            pfa = 1e-6
        if not 0 < pfa < 1:
            pfa = 1e-6
        return core.ChainSpec(
            clutter=self.combos["clutter"].currentData() or "notch",
            cfar=self.combos["cfar"].currentData() or "ca",
            angle=self.combos["angle"].currentData() or "bartlett",
            detections=self.combos["detections"].currentData() or "none",
            pfa=pfa,
            guard=(self.guard_d.value(), self.guard_r.value()),
            train=(self.train_d.value(), self.train_r.value()),
            os_k_frac=self.os_k.value(),
            range_window=self.rwin.currentText(),
            doppler_window=self.dwin.currentText(),
            association=self.assoc.currentText(),
            motion=self.motion.currentText(),
            tracker=self.tracker_kind.currentText(),
            angle_method=self.angle_method.currentData() or "default",
            equalise=self.equalise.isChecked(),
            looks=self.looks.currentText(),
            neighbours=self.neighbours.value() if self.looks.currentText() == "balanced" else 0,
            signal_gate=self._value("signal_gate") if self.looks.currentText() != "channels" else None,
            uncertainty=self.uncertainty.currentText(),
            real_data=self.real_data.isChecked(),
        )

    def set_spec(self, spec: core.ChainSpec):
        for kind, cb in self.combos.items():
            i = cb.findData(getattr(spec, kind))
            if i >= 0:
                cb.setCurrentIndex(i)
        self.pfa.setText(_fmt_pfa(spec.pfa))
        self.guard_d.setValue(spec.guard[0])
        self.guard_r.setValue(spec.guard[1])
        self.train_d.setValue(spec.train[0])
        self.train_r.setValue(spec.train[1])
        self.os_k.setValue(spec.os_k_frac)
        self.rwin.setCurrentText(spec.range_window)
        self.dwin.setCurrentText(spec.doppler_window)
        self.tracker_kind.setCurrentText(spec.tracker)
        self.assoc.setCurrentText(spec.association)
        self.motion.setCurrentText(spec.motion)
        i = self.angle_method.findData(spec.angle_method)
        self.angle_method.setCurrentIndex(max(i, 0))
        self.equalise.setChecked(bool(spec.equalise))
        self.looks.setCurrentText(spec.looks)
        self.neighbours.setValue(int(spec.neighbours))
        self.signal_gate.setValue(0.0 if spec.signal_gate is None else float(spec.signal_gate))
        self.uncertainty.setCurrentText(spec.uncertainty)
        if spec.real_data is not None:
            self.real_data.setChecked(spec.real_data)
        self._looks_changed()


# --------------------------------------------------------------------------
# open-recording dialog
# --------------------------------------------------------------------------


class FileDialog(QtWidgets.QDialog):
    """Pick a recording and describe the waveform it was captured with."""

    KIND_LABELS = {
        "device": "Any radar (device adapters)",
        "raw": "Raw binary (FMCW cube)",
        "dca1000": "TI DCA1000 adc_data.bin",
        "wav_doppler": "Coffee-can .wav - Doppler (CW) mode",
        "wav_ranging": "Coffee-can .wav - ranging (FMCW) mode",
        "aeris10": "AERIS-10 capture (.bin / .h5)",
    }

    def __init__(self, parent=None, params: core.FileParams | None = None):
        super().__init__(parent)
        self.setWindowTitle("Open recording")
        p = params or core.FileParams()
        first_kind = p.kind if p.path else "device"  # nothing chosen yet: the kind that reads the settings itself
        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "A recording is just numbers; to turn them into range and velocity the program must know how the "
            "radar transmitted (its waveform). Fill in the values from your radar's configuration. Recordings "
            "have no 'truth', so only detections and timing are compared."
        )
        intro.setWordWrap(True)
        lay.addWidget(intro)
        form = QtWidgets.QFormLayout()
        lay.addLayout(form)
        self.kind = QtWidgets.QComboBox()
        for k, lab in self.KIND_LABELS.items():
            self.kind.addItem(lab, k)
        self.kind.setCurrentIndex(max(0, self.kind.findData(first_kind)))
        self.kind.setToolTip(
            "How the numbers in the file are laid out. 'Any radar' uses radarbench's device "
            "adapters (one per product or dataset format) and is the easiest choice; the other "
            "types let you describe a plain binary or audio file yourself."
        )
        form.addRow("File type", self.kind)
        hp = QtWidgets.QHBoxLayout()
        self.path = QtWidgets.QLineEdit(p.path)
        self.path.setToolTip("Full path of the recording on disk (use Browse... to pick it).")
        browse = QtWidgets.QPushButton("Browse...")
        browse.setToolTip(
            "Pick the recording file; for 'Any radar' the matching adapter is chosen from the "
            "file name when only one fits."
        )
        browse.clicked.connect(self._browse)
        hp.addWidget(self.path)
        hp.addWidget(browse)
        form.addRow("File", hp)
        self.rows = {}

        def num(key, label, val, scale, tip, kinds, decimals=3):
            w = QtWidgets.QDoubleSpinBox()
            w.setDecimals(decimals)
            w.setRange(0, 1e9)
            w.setValue(val / scale)
            w.setToolTip(tip)
            form.addRow(label, w)
            self.rows[key] = (w, scale, kinds, form.labelForField(w))

        def integer(key, label, val, tip, kinds):
            w = QtWidgets.QSpinBox()
            w.setRange(0, 1 << 24)
            w.setValue(val)
            w.setToolTip(tip)
            form.addRow(label, w)
            self.rows[key] = (w, None, kinds, form.labelForField(w))

        fm = ("raw", "dca1000")
        num(
            "fc",
            "Start frequency [GHz]",
            p.fc,
            1e9,
            "Carrier (chirp start) frequency. Sets the wavelength, "
            "which converts Doppler shift to velocity: v = f_D * wavelength / 2.",
            fm,
        )
        num(
            "bandwidth",
            "Chirp bandwidth [MHz]",
            p.bandwidth,
            1e6,
            "How far the frequency sweeps in one chirp. Range resolution = c / (2 * bandwidth).",
            fm,
        )
        num(
            "chirp_duration",
            "Chirp duration [us]",
            p.chirp_duration,
            1e-6,
            "Length of the frequency ramp. Together with the bandwidth it sets the slope "
            "(Hz per second); an echo delayed by tau then beats at slope * tau, which is how distance becomes a "
            "frequency.",
            fm,
        )
        num(
            "idle_time",
            "Idle time [us]",
            p.idle_time,
            1e-6,
            "Pause between chirps. Chirp + idle = repetition "
            "period, which sets the largest velocity measurable without ambiguity.",
            fm,
        )
        num(
            "sample_rate",
            "ADC sample rate [MHz]",
            p.sample_rate,
            1e6,
            "Samples per second of the receiver ADC. The highest beat frequency it can "
            "capture (half this rate for real samples) sets the farthest range the file can show.",
            fm,
        )
        integer(
            "n_rx",
            "Receive channels",
            p.n_rx,
            "Number of receive antennas in the file. Comparing the echo's phase across them is what gives the angle.",
            fm,
        )
        integer("n_tx", "Transmitters (TDM)", p.n_tx, "TI only: transmitters taking turns (TDM-MIMO).", ("dca1000",))
        integer(
            "n_pulses",
            "Chirps per frame",
            p.n_pulses,
            "Chirps per frame (per transmitter for TI). More chirps = a longer look = finer "
            "velocity resolution (wavelength / (2 x frame duration)).",
            fm,
        )
        integer(
            "n_fast",
            "Samples per chirp",
            p.n_fast,
            "ADC samples recorded during each chirp. With the sample rate this fixes how much "
            "of the ramp is used, and so the bandwidth that really sets range resolution.",
            fm,
        )
        self.fmt = QtWidgets.QComboBox()
        self.fmt.addItems(["complex64", "complex128", "int16_iq", "float32_iq", "int16_real", "float32_real"])
        self.fmt.setCurrentText(p.sample_format)
        self.fmt.setToolTip(
            "How each sample is stored. '_iq' = interleaved I and Q numbers (complex); "
            "'_real' = a single real ADC channel."
        )
        form.addRow("Sample format", self.fmt)
        self.order = QtWidgets.QComboBox()
        self.order.addItems(["pulse,rx,fast", "rx,pulse,fast", "pulse,fast,rx", "rx,fast,pulse"])
        self.order.setEditable(True)
        self.order.setCurrentText(p.order)
        self.order.setToolTip(
            "Storage order of the three axes, slowest first. 'pulse,rx,fast' = for each chirp, "
            "for each receiver, all samples."
        )
        form.addRow("Axis order", self.order)
        self.rows["sample_format"] = (self.fmt, None, ("raw",), form.labelForField(self.fmt))
        self.rows["order"] = (self.order, None, ("raw",), form.labelForField(self.order))
        integer(
            "wav_block",
            "Audio samples per frame",
            p.wav_block,
            "Doppler mode: samples per velocity "
            "spectrum. 4410 at 44.1 kHz = 0.1 s; longer = finer velocity resolution but slower updates.",
            ("wav_doppler",),
        )
        integer(
            "ramps_per_frame",
            "Ramps per frame",
            p.ramps_per_frame,
            "Ranging mode: up-ramps (20 ms each) grouped into one frame for the Doppler FFT.",
            ("wav_ranging",),
        )
        self.device = QtWidgets.QComboBox()
        self.device.addItem("auto-detect from file name", "")
        for name, kind, desc in core.device_names():
            self.device.addItem(f"{name}  [{kind}]", name)
            self.device.setItemData(self.device.count() - 1, desc, QtCore.Qt.ToolTipRole)
        if self.device.count() == 1:
            self.device.addItem("(no device adapters installed)", "")
        i = self.device.findData(p.extra.get("device", ""))
        self.device.setCurrentIndex(max(i, 0))
        self.device.setToolTip(
            "Which radar recorded the file. Each adapter knows one product's file format and what it contains:\n"
            "raw = ADC samples (both chains run in full); rd = ready-made range-Doppler maps (CFAR onward);\n"
            "points / speed / tracks = detections only (detection filter + tracker; nothing to detect)."
        )
        form.addRow("Device", self.device)
        self.dev_params = QtWidgets.QLineEdit(", ".join(f"{k}={v}" for k, v in (p.extra.get("params") or {}).items()))
        self.dev_params.setPlaceholderText("e.g. cfg=C:/captures/profile.cfg (only if the adapter asks)")
        self.dev_params.setToolTip(
            "Extra settings for the adapter as key=value pairs, comma separated. "
            'See the adapter\'s documentation (python -c "import radarbench.devices").'
        )
        form.addRow("Device settings", self.dev_params)
        self.rows["device"] = (self.device, None, ("device",), form.labelForField(self.device))
        self.rows["dev_params"] = (self.dev_params, None, ("device",), form.labelForField(self.dev_params))
        integer(
            "subframe",
            "Sub-frame (0 or 1)",
            int(p.extra.get("subframe", 0)),
            "AERIS-10 sends two "
            "16-chirp sub-frames with different pulse spacing (167 us and 175 us). Its FPGA has already "
            "done the range and Doppler FFTs, so only the CFAR and detection filter of A and B run, on "
            "this sub-frame's map. Magenta diamonds show the radar's own CFAR detections.",
            ("aeris10",),
        )
        integer(
            "max_frames",
            "Max frames (0 = all)",
            p.max_frames or 0,
            "Stop after this many frames "
            "(0 = read the whole file). Useful to try settings quickly on a long recording.",
            tuple(core.FILE_KINDS),
        )
        self.sign = QtWidgets.QComboBox()
        self.sign.addItem("+1  (as recorded)", 1)
        self.sign.addItem("-1  (flip: receding <-> approaching)", -1)
        self.sign.setCurrentIndex(0 if int(getattr(p, "doppler_sign", 1)) == 1 else 1)
        form.addRow("Doppler sign", self.sign)
        self.sign_lab = form.labelForField(self.sign)
        self.rows["doppler_sign"] = (self.sign, None, tuple(core.FILE_KINDS), self.sign_lab)
        self.kind.currentIndexChanged.connect(self._update_rows)
        self.device.currentIndexChanged.connect(self._update_sign)
        self._update_rows()
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _browse(self):
        k = self.kind.currentData()
        flt = (
            "All files (*)"
            if k == "device"
            else "Coffee-can audio (*.wav)"
            if k.startswith("wav")
            else "AERIS-10 capture (*.bin *.h5 *.hdf5);;All files (*)"
            if k == "aeris10"
            else "Binary (*.bin *.dat *.raw);;All files (*)"
        )
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open recording", str(Path.home()), flt)
        if path:
            self.path.setText(path)
            p = Path(path)
            if k in ("raw", "dca1000") and p.with_name(re.sub(r"_Raw_0$", "", p.stem) + "_LogFile.txt").is_file():
                k = "device"  # the capture's own log beside it holds the radar's settings: read them, do not ask
                self.kind.setCurrentIndex(self.kind.findData(k))
                self.device.setCurrentIndex(max(self.device.findData("ti-dca1000"), 0))
            elif k == "device":  # suggest the adapter whose file pattern matches
                try:
                    from ..devices import guess_device

                    cands = guess_device(path)
                except Exception:
                    cands = []
                if len(cands) == 1:
                    self.device.setCurrentIndex(max(self.device.findData(cands[0]), 0))

    SIGN_HELP = (
        "Doppler sign - which way is 'moving away'?\n\n"
        "Velocity comes from the direction the echo's phase turns from one chirp to the next. If a "
        "receiver's mixer swaps its I and Q outputs (a wiring or firmware convention), the spectrum is "
        "mirrored and every object moving away reads as approaching.\n"
        "radarbench's convention: + = moving away (receding). Check once: record someone walking AWAY from "
        "the radar; if their velocity reads negative, choose -1. It flips only the sign of velocity; "
        "range is unchanged."
    )

    def _update_sign(self):
        k = self.kind.currentData()
        ok, why = core.doppler_sign_support(k, self.device.currentData() or None if k == "device" else None)
        self.sign.setEnabled(ok)
        if not ok:
            self.sign.setCurrentIndex(0)
        tip = self.SIGN_HELP + ("" if ok else "\n\nNot available here: " + why)
        self.sign.setToolTip(tip)
        if self.sign_lab is not None:
            self.sign_lab.setToolTip(tip)

    def _update_rows(self):
        k = self.kind.currentData()
        for w, _, kinds, lab in self.rows.values():
            vis = k in kinds
            w.setVisible(vis)
            if lab is not None:
                lab.setVisible(vis)
        self._update_sign()

    def params(self) -> core.FileParams:
        p = core.FileParams(kind=self.kind.currentData(), path=self.path.text().strip())
        for key, (w, scale, _, _) in self.rows.items():
            if key == "device":
                p.extra["device"] = w.currentData() or ""
            elif key == "dev_params":
                p.extra["params"] = core.parse_params(w.text())
            elif key == "subframe":
                p.extra["subframe"] = int(w.value())
            elif key == "doppler_sign":
                p.doppler_sign = int(w.currentData()) if w.isEnabled() else 1
            elif key == "sample_format":
                p.sample_format = w.currentText()
            elif key == "order":
                p.order = w.currentText()
            elif scale is None:
                setattr(p, key, int(w.value()))
            else:
                setattr(p, key, float(w.value()) * scale)
        p.max_frames = p.max_frames or None
        return p


# --------------------------------------------------------------------------
# views
# --------------------------------------------------------------------------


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


def _titled(widget: QtWidgets.QWidget, title: str, tip: str, min_h: int = 0) -> QtWidgets.QWidget:
    """A card: rounded panel with a title row (hover the title or the "?" for help) above ``widget``."""
    box = _Card(min_h)
    box.setObjectName("card")
    v = QtWidgets.QVBoxLayout(box)
    v.setContentsMargins(12, 10, 12, 10)
    v.setSpacing(6)
    row = QtWidgets.QHBoxLayout()
    row.setSpacing(6)
    lab = QtWidgets.QLabel(title)
    lab.setObjectName("cardTitle")
    lab.setToolTip(tip)
    hlp = QtWidgets.QLabel("?")
    hlp.setObjectName("cardHelp")
    hlp.setToolTip(tip)
    hlp.setCursor(QtCore.Qt.WhatsThisCursor)
    row.addWidget(lab)
    row.addWidget(hlp)
    row.addStretch(1)
    widget.setToolTip(tip)
    v.addLayout(row)
    v.addWidget(widget, 1)
    if min_h:
        box.setMinimumHeight(min_h)
    return box


class _Card(QtWidgets.QFrame):
    """A card that asks for a comfortable height (a bit above its minimum) instead of the whole screen."""

    def __init__(self, min_h: int = 0, parent=None):
        super().__init__(parent)
        self._pref_h = int(min_h * 1.1) if min_h else 0

    def sizeHint(self):
        hint = super().sizeHint()
        if self._pref_h:
            hint.setHeight(self._pref_h)
        return hint


class ResponsiveGrid(QtWidgets.QWidget):
    """Plot cards laid out for the space available, in three steps.

    * **wide** (a big monitor): two columns, cards side by side in pairs;
    * **medium** (a laptop, e.g. a Dell XPS 13 at 150 % scaling): two columns for the plots,
      but tables and wide charts (``full`` cards) get a whole row, so no column is cut off;
    * **narrow** (a half-screen window): one column, every card full width.

    The area scrolls instead of squeezing plots into slivers.
    """

    def __init__(self, cards, weights, full=(), breakpoint: int = 640, wide: int = 1100, parent=None):
        super().__init__(parent)
        self._cards, self._weights, self._bp, self._wide_bp = list(cards), list(weights), breakpoint, wide
        self._full = set(full)  # indexes of cards that get a full row on medium screens
        self._grid = QtWidgets.QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(10)
        self._mode = None
        self._rows_used = 0
        self._place("wide")

    def _rows(self, mode: str) -> list[list[int]]:
        idx = list(range(len(self._cards)))
        if mode == "narrow":
            return [[i] for i in idx]
        rows, pending = [], []
        for i in idx:
            if mode == "medium" and i in self._full:
                if pending:
                    rows.append(pending)
                    pending = []
                rows.append([i])
                continue
            pending.append(i)
            if len(pending) == 2:
                rows.append(pending)
                pending = []
        if pending:
            rows.append(pending)
        return rows

    def sizeHint(self):
        # ask the scroll area for the cards' comfortable heights, not their preferred plot sizes
        rows = self._rows(self._mode or "wide")
        h = sum(max(self._cards[i].sizeHint().height() for i in row) for row in rows) + self._grid.spacing() * (
            len(rows) - 1
        )
        return QtCore.QSize(super().sizeHint().width(), h)

    @property
    def columns(self) -> int:
        return 1 if self._mode == "narrow" else 2

    @property
    def mode(self) -> str:
        return self._mode or "wide"

    def _place(self, mode: str):
        if mode == self._mode:
            return
        for r in range(self._rows_used):
            self._grid.setRowStretch(r, 0)
        while self._grid.count():
            self._grid.takeAt(0)
        rows = self._rows(mode)
        for r, row in enumerate(rows):
            if len(row) == 1:
                self._grid.addWidget(self._cards[row[0]], r, 0, 1, 2)
            else:
                for c, i in enumerate(row):
                    self._grid.addWidget(self._cards[i], r, c)
            self._grid.setRowStretch(r, max(self._weights[i] for i in row))
        for c in range(2):
            self._grid.setColumnStretch(c, 1)
        self._rows_used, self._mode = len(rows), mode

    def resizeEvent(self, ev):
        w = ev.size().width()
        # a little hysteresis so the layout does not flip back and forth at a breakpoint
        cur = self._mode
        if w < self._bp - (20 if cur != "narrow" else -20):
            new = "narrow"
        elif w < self._wide_bp - (20 if cur == "wide" else -20):
            new = "medium"
        else:
            new = "wide"
        self._place(new)
        super().resizeEvent(ev)


def _pin_combo_widths(inner: QtWidgets.QWidget) -> None:
    """Make each drop-down's minimum width explicit.

    The settings form wraps a row (label above its box) only when the box's explicit minimum does not
    fit beside the label; with just a size hint, Qt squeezed the boxes a few pixels below it instead.
    Re-run after a theme change, because the font (and so the hint) changes."""
    for cb in inner.findChildren(QtWidgets.QComboBox):
        cb.setMinimumWidth(0)
        cb.setMinimumWidth(cb.minimumSizeHint().width())


def _sidebar_need(inner: QtWidgets.QWidget) -> int:
    """Width the settings column needs: its contents' minimum plus the vertical scroll bar beside them.

    The scroll bar's width depends on the style (wider on some Linux styles), so it is measured rather
    than assumed; with a fixed allowance the drop-downs were squeezed a few pixels on Linux CI."""
    bar = inner.style().pixelMetric(QtWidgets.QStyle.PM_ScrollBarExtent)
    return inner.minimumSizeHint().width() + bar + 8


def _scrolling(widget: QtWidgets.QWidget, name: str, sideways: bool = False) -> QtWidgets.QScrollArea:
    sa = QtWidgets.QScrollArea()
    sa.setObjectName(name)
    sa.setWidget(widget)
    sa.setWidgetResizable(True)
    sa.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded if sideways else QtCore.Qt.ScrollBarAlwaysOff)
    sa.setFrameShape(QtWidgets.QFrame.NoFrame)
    return sa


def _table_rows(table: QtWidgets.QTableWidget, stretch: bool = True):
    """Row heights from the font (crisp at any DPI), row names never cut off, honest minimum height."""
    for c, tip in enumerate(
        (
            "Chain A, the baseline (left settings card with the blue stripe).",
            "Chain B, the candidate (settings card with the orange stripe).",
            "Which chain did better on this row, if the difference is bigger than noise.",
        )
    ):
        it = table.horizontalHeaderItem(c)
        if it is not None:
            it.setToolTip(tip)
    fm = table.fontMetrics()
    row_h = fm.height() + 8
    table.verticalHeader().setDefaultSectionSize(row_h)
    table.verticalHeader().setSectionResizeMode(
        QtWidgets.QHeaderView.Stretch if stretch else QtWidgets.QHeaderView.Fixed
    )
    table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
    table.horizontalHeader().setMinimumSectionSize(fm.horizontalAdvance("0.00000") + 12)
    table.setShowGrid(False)
    table.setFrameShape(QtWidgets.QFrame.NoFrame)
    table.setMinimumHeight(table.rowCount() * row_h + fm.height() + 16)


def fit_to_screen(win: QtWidgets.QWidget, pref=(1680, 1050), frac: float = 0.92):
    """Open at a comfortable size that never exceeds the screen it is on, centred."""
    scr = win.screen() or QtGui.QGuiApplication.primaryScreen()
    if scr is None:
        win.resize(*pref)
        return
    av = scr.availableGeometry()
    w = max(min(pref[0], int(av.width() * frac)), min(win.minimumWidth(), av.width()))
    h = max(min(pref[1], int(av.height() * frac)), min(win.minimumHeight(), av.height()))
    win.resize(w, h)
    win.move(av.x() + (av.width() - w) // 2, av.y() + (av.height() - h) // 2)
    if hasattr(win, "set_proportions"):
        win.set_proportions(w)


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


class SARWorker(QtCore.QThread):
    """Forms the SAR image with chain A and chain B off the GUI thread."""

    image = QtCore.Signal(str, object, object)  # chain, complex image, metrics
    failed = QtCore.Signal(str)
    done = QtCore.Signal(object)

    def __init__(self, scene, spec_a, spec_b, plugin_files=(), parent=None):
        super().__init__(parent)
        self.scene, self.spec_a, self.spec_b, self.plugin_files = scene, spec_a, spec_b, list(plugin_files)

    def run(self):
        try:
            res = core.run_sar_compare(
                self.scene, self.spec_a, self.spec_b, progress=lambda c, img, m: self.image.emit(c, img, m)
            )
        except Exception as exc:
            self.failed.emit(core.explain_error(exc, self.plugin_files))
            return
        self.done.emit(res)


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


def _reader_is_beta(p, dev: str) -> bool:
    """True when the recording is read by a device reader not yet verified on a real file."""
    if p.kind != "device":
        return False
    try:
        from radarbench.devices import get_device, guess_device

        guesses = [] if dev else guess_device(p.path)
        name = dev or (guesses[0] if guesses else "")
        return bool(name) and not getattr(get_device(name), "hardware_verified", False)
    except Exception:
        return False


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


class _Scanlines(QtWidgets.QWidget):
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

        # ---------------- left column ----------------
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
        lv.addWidget(src)

        self.chain_a = ChainPanel("Chain A - baseline", COLOR_A)
        self.chain_b = ChainPanel("Chain B - candidate", COLOR_B)
        self.chain_a.setToolTip(
            "Chain A is the reference: usually the stock settings. Same data as B.\n\n" + MATURITY_HELP
        )
        self.chain_b.setToolTip(
            "Chain B is the candidate: change one thing here (e.g. pick your plugin as the "
            "CFAR detector) so any difference in the results comes from that change alone.\n\n" + MATURITY_HELP
        )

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
        lv.addWidget(plg)
        lv.addWidget(self.chain_a)
        lv.addWidget(self.chain_b)

        lv.addStretch(1)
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
        self.sidebar_inner = left
        # drop-downs ask for a modest width instead of their longest entry (which can be very long with
        # plugin names, or with wider system fonts on Windows); the full text shows in the open list
        for cb in left.findChildren(QtWidgets.QComboBox):
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            # 8 characters: with Linux and macOS CI fonts, 10 squeezed the boxes 4-6 px below their minimum
            # at 1280x800; longer entries elide in the closed box and show in full in the open list
            cb.setMinimumContentsLength(8)
            cb.view().setTextElideMode(QtCore.Qt.ElideNone)
        _pin_combo_widths(left)
        scroll_area = _scrolling(left, "sidebarScroll", sideways=True)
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
        rwl.addLayout(rh)
        rwl.addWidget(self.progress)
        sv.addWidget(rw)
        # Opens as wide as the settings need (up to 400 px), but may be dragged down to 300 px: anything
        # wider then scrolls sideways instead of being clipped or forcing the whole window wider.
        self._sidebar_min = 300
        self._sidebar_pref = _sidebar_need(left)
        scroll.setMinimumWidth(self._sidebar_min)
        scroll.setMaximumWidth(560)
        self.sidebar = scroll

        # ---------------- views ----------------
        self.rd_a, self.rd_b = RDView(COLOR_A), RDView(COLOR_B)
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
        self.top_box = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(self.top_box)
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

        self.table = QtWidgets.QTableWidget(len(core.SUMMARY_ROWS), 3)
        self.table.setHorizontalHeaderLabels(["A", "B", "Better"])
        self.table.setVerticalHeaderLabels([r for r, *_ in core.summary_rows({}, {})])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        _table_rows(self.table)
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
        _table_rows(self.track_table)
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
        self.metrics_tabs = tbox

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

        metrics_h = self.table.minimumHeight() + 70
        self.radar_grid = ResponsiveGrid(
            [
                _titled(self.rd_a, "Range-Doppler · chain A", VIEW_HELP["rd"], 240),
                _titled(self.rd_b, "Range-Doppler · chain B", VIEW_HELP["rd"], 240),
                _titled(cutbox, "CFAR cut (both thresholds)", VIEW_HELP["cut"], 210),
                _titled(self.top_box, "Top-down view", VIEW_HELP["topdown"], 210),
                _titled(tbox, "Metrics A vs B (all frames)", VIEW_HELP["metrics"], metrics_h),
                _titled(self.pf, "Per-frame detections / false alarms", VIEW_HELP["perframe"], 210),
            ],
            weights=[5, 5, 4, 4, 4, 3],
            full=(4, 5),
        )
        radar_views = _scrolling(self.radar_grid, "viewsScroll")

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
        _table_rows(self.sar_table)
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
                _titled(self.sar_a, "SAR image · chain A", VIEW_HELP["sar_image"], 300),
                _titled(self.sar_b, "SAR image · chain B", VIEW_HELP["sar_image"], 300),
                _titled(cuts, "Cuts through one reflector (cross-range | range)", VIEW_HELP["sar_cut"], 260),
                _titled(sbox, "Image quality A vs B", VIEW_HELP["sar_metrics"], self.sar_table.minimumHeight() + 70),
            ],
            weights=[3, 3, 2, 2],
            full=(2, 3),
        )
        sar_views = _scrolling(self.sar_grid, "viewsScroll")
        self.views_stack = QtWidgets.QStackedWidget()
        self.views_stack.addWidget(radar_views)
        self.views_stack.addWidget(sar_views)
        views = self.views_stack

        # ---------------- playback ----------------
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
        cvl.addWidget(views, 1)
        cvl.addLayout(pb)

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

        main = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        main.setObjectName("mainSplit")
        main.setChildrenCollapsible(False)
        main.setHandleWidth(6)
        main.addWidget(scroll)
        main.addWidget(split)
        main.setStretchFactor(0, 0)
        main.setStretchFactor(1, 1)
        main.setSizes([360, 1200])
        self.main_split = main
        self.setCentralWidget(main)

        # ---------------- menus ----------------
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
        self.scanlines = _Scanlines(self)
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

        # hot reload: watch the plugin folder and files; debounce (editors save in several steps)
        self.watcher = QtCore.QFileSystemWatcher(self)
        self.watcher.fileChanged.connect(self._plugin_file_changed)
        self.watcher.directoryChanged.connect(self._plugin_file_changed)
        self._reload_timer = QtCore.QTimer(self)
        self._reload_timer.setSingleShot(True)
        self._reload_timer.setInterval(300)
        self._reload_timer.timeout.connect(self._auto_reload)
        self._reload_pending = False

        for line in getattr(self, "_pending_log", []):
            self.log(line)
        self._update_plugin_label()
        self.reload_plugins()
        self._scenario_changed()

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
        _pin_combo_widths(self.sidebar_inner)
        self.sidebar_inner.updateGeometry()
        need = min(400, _sidebar_need(self.sidebar_inner))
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
        beta = _reader_is_beta(p, dev)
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


# --------------------------------------------------------------------------
# entry helpers
# --------------------------------------------------------------------------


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
