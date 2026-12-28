"""The dialog that opens a recording: which radar made it, and how it was set."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from . import core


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


def reader_is_alpha(p, dev: str) -> bool:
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
