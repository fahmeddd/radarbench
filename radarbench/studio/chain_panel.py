"""The box with one chain's choices: a drop-down per stage and its settings."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from . import core, theme
from .help import SAR_HELP_UI, STAGE_HELP, TRACKER_FILTER_NOTE, WINDOW_HELP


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
            value = getattr(sp, key) if key in core.CFAR_OPTIONS else self._value(key)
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
