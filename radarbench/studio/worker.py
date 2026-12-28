"""The background threads that run chains A and B, so that the window never freezes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6 import QtCore

from . import core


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
