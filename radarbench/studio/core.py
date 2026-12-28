"""GUI-free logic of RadarBench Studio: chain specs, plugins, file sources, A/B runs, tables.

Everything here works without Qt, so it is unit-tested and also drives
``radarbench-studio --batch`` on machines without a display (CI servers).

Vocabulary
----------
* **chain** - the ordered processing stages that turn raw echoes into
  detections: clutter removal -> range/Doppler FFTs -> CFAR -> angle ->
  detection filter. A :class:`ChainSpec` names which implementation each stage
  uses plus its key knobs, and turns into :class:`radarbench.pipeline.PipelineSettings`.
* **A / B** - the baseline chain and the candidate chain, run on identical data.
* **source** - where frames come from: a simulated scenario (truth known, so
  everything is scored) or a recording (no truth: detections and timing only).
"""

from __future__ import annotations

import math
import traceback
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Iterable

import numpy as np

from ..pipeline import PipelineSettings

STAGE_KINDS = ("clutter", "cfar", "angle", "detections")
WINDOWS = (
    "default",
    "rect",
    "hann",
    "hamming",
    "blackman",
    "blackmanharris",
    "nuttall",
    "taylor",
    "chebyshev",
    "kaiser",
)
SUMMARY_ROWS = (
    "pd",
    "false_per_frame",
    "range_rmse",
    "velocity_rmse",
    "angle_rmse",
    "detections_per_frame",
    "mean_ms",
    "n_frames",
)
TRUTH_ROWS = ("pd", "false_per_frame", "range_rmse", "velocity_rmse", "angle_rmse")  # need ground truth
# For each row: does a larger value mean better (True), worse (False) or neither (None)?
HIGHER_IS_BETTER = {
    "pd": True,
    "false_per_frame": False,
    "range_rmse": False,
    "velocity_rmse": False,
    "angle_rmse": False,
    "detections_per_frame": None,
    "mean_ms": False,
    "n_frames": None,
    "ground_velocity_rmse": False,
}
UNITS = {
    "pd": "",
    "false_per_frame": "",
    "range_rmse": "m",
    "velocity_rmse": "m/s",
    "angle_rmse": "deg",
    "detections_per_frame": "",
    "mean_ms": "ms",
    "n_frames": "",
    "ground_velocity_rmse": "m/s",
}
# Shown after velocity_rmse only when a summary has it (a radar on a moving platform, radarbench.platform):
# the ego-compensated, world-frame velocity error. Other tables stay exactly as they were.
GROUND_ROW = "ground_velocity_rmse"


def _rows_for(sa: dict, sb: dict) -> tuple:
    """SUMMARY_ROWS, plus the ground-velocity row right after velocity_rmse when either side has it."""
    if not any(GROUND_ROW in (s or {}) for s in (sa, sb)):
        return SUMMARY_ROWS
    i = SUMMARY_ROWS.index("velocity_rmse") + 1
    return SUMMARY_ROWS[:i] + (GROUND_ROW,) + SUMMARY_ROWS[i:]


# Fallback stage names if the registry is unavailable (keeps the GUI usable for layout work).
_BUILTIN = {
    "clutter": ["none", "notch", "mti1", "mti2"],
    "cfar": ["ca", "os"],
    "angle": ["bartlett", "mvdr", "music", "fft"],
    "detections": ["none"],
}


# --------------------------------------------------------------------------
# registry access (thin wrappers so the GUI and tests have one place to look)
# --------------------------------------------------------------------------


def available(kind: str) -> list[tuple[str, str]]:
    """``[(name, description)]`` for a stage kind, from :mod:`radarbench.registry`."""
    try:
        from .. import registry

        return list(registry.available(kind))
    except Exception:  # registry missing or broken: still show the built-ins
        return [(n, "") for n in _BUILTIN.get(kind, [])]


def default_plugin_dir() -> Path:
    """``~/.radarbench/plugins`` (``C:\\Users\\<you>\\.radarbench\\plugins`` on Windows)."""
    return Path.home() / ".radarbench" / "plugins"


_STAGE_SHAPES = {
    "clutter": "a raw cube shaped (n_rx, n_pulses, n_fast) and must return a cube with the same n_rx and n_fast",
    "cfar": "a 2-D power map shaped (n_doppler, n_range) and must return a CFARResult or a bool mask of the same shape",
    "angle": "a 1-D vector of n_rx complex numbers (one per antenna) and must return (azimuth_deg, elevation_deg)",
    "detections": "a list of Detection objects and must return a list of Detection objects",
}

_HINTS = {
    "SyntaxError": "Python could not read the file. Look at that line (and the one above it): usually a missing "
    "':' at the end of a 'def' or 'if' line, an unclosed bracket or quote, or wrong indentation.",
    "IndentationError": "The spaces at the start of a line do not line up. Python uses indentation to know which "
    "lines belong to a function; use 4 spaces per level and do not mix tabs and spaces.",
    "ModuleNotFoundError": "The plugin imports a package that is not installed. Install it with "
    "'pip install <name>', or remove the import.",
    "ImportError": "An import failed: check the spelling of what you import (e.g. 'from radarbench.registry import "
    "register').",
    "NameError": "A name is used before it is defined: usually a typo, or a missing import (e.g. 'import numpy "
    "as np').",
    "IndexError": "An index is outside the array, or the array has fewer dimensions than you indexed. "
    "Print power.shape to see what you really received.",
    "ValueError": "A value has the wrong size or shape: often two arrays that should match do not. "
    "Print the shapes of the arrays on that line.",
    "TypeError": "Something got the wrong kind of object: check what the function receives and returns, and the "
    "number of arguments (every stage function takes (data, ctx)).",
    "AttributeError": "The object has no attribute of that name: a typo, or the object is not what you think "
    "(e.g. a mask returned where a CFARResult was expected). ctx fields: settings, guard, train, "
    "exclude, range_axis, velocity_axis, rd_cube, frame_index, wf.",
    "ZeroDivisionError": "A division by zero: guard against empty training windows or zero noise, e.g. "
    "np.maximum(noise, 1e-30).",
    "KeyError": "A dictionary key that does not exist: check the spelling.",
    "MemoryError": "The plugin tried to allocate too much memory: avoid building huge arrays per cell.",
}


def explain_error(exc: BaseException, plugin_files: Iterable = (), kind: str | None = None) -> str:
    """A beginner-friendly account of an exception raised by (or while loading) a plugin.

    Says *where* (file and line inside the user's plugin, if the error happened there),
    *what* (the exception) and *what it usually means*, plus what the stage
    receives and must return. Never raises.
    """
    try:
        root = exc.__cause__ or exc
        names = {Path(p).name for p in plugin_files}
        where = ""
        if isinstance(root, SyntaxError) and root.lineno:
            where = f"{Path(root.filename or '').name or 'plugin'}, line {root.lineno}"
        else:
            for fr in reversed(traceback.extract_tb(root.__traceback__)):
                if Path(fr.filename).name in names:
                    where = f"{Path(fr.filename).name}, line {fr.lineno}: {(fr.line or '').strip()}"
                    break
        name = type(root).__name__
        lines = [f"{name}: {root}"]
        if where:
            lines.append(f"  where: {where}")
        text = str(root)
        if "choose from" in text or "Available" in text:
            hint = None  # Studio's own message already lists the valid names
        elif "got NoneType" in text or "returned None" in text:
            # radarbench's own check caught a missing 'return': say exactly that, nothing generic
            hint = (
                "Your function returned nothing (None). In Python a function without a 'return' line "
                "gives back None: add 'return ...' with the result at the end of the function."
            )
        elif "must return" in text:
            hint = (
                "radarbench checked what your stage returned and it is not what this stage must give back (see above)."
            )
        else:
            hint = _HINTS.get(name) or next(
                (h for n, h in _HINTS.items() if any(c.__name__ == n for c in type(root).__mro__)), None
            )
        if hint:
            lines.append(f"  what it usually means: {hint}")
        if kind in _STAGE_SHAPES:
            lines.append(f"  reminder: a '{kind}' stage receives {_STAGE_SHAPES[kind]}.")
        return "\n".join(lines)
    except Exception:  # pragma: no cover - explaining must never fail
        return f"{type(exc).__name__}: {exc}"


def custom_kinds(spec: "ChainSpec") -> list[tuple[str, str]]:
    """``[(kind, name)]`` of the stages in ``spec`` that are not built-in (i.e. come from plugins)."""
    return [(k, getattr(spec, k)) for k in STAGE_KINDS if getattr(spec, k) not in _BUILTIN.get(k, [])]


class PluginRunError(RuntimeError):
    """A plugin stage raised while processing; the message is already beginner-friendly."""


class PluginManager:
    """Loads plugin files and remembers every problem as a readable log line.

    Nothing here raises: a broken plugin produces an error message, the rest load.
    """

    def __init__(self, folder: Path | None = None, extra: Iterable[Path] = ()):
        self.folder = Path(folder) if folder is not None else default_plugin_dir()
        self.extra: list[Path] = [Path(p) for p in extra]
        self.loaded: dict[str, list[tuple[str, str]]] = {}  # file -> [(kind, name)]
        self.errors: dict[str, str] = {}  # file -> short error
        self._ever: dict[str, bool] = {}  # file -> loaded successfully at least once

    def add(self, path) -> list[str]:
        """Add a plugin file (e.g. from "Open plugin...") and load it now."""
        p = Path(path)
        if p not in self.extra:
            self.extra.append(p)
        return self._load(p)

    def files(self) -> list[Path]:
        out = []
        if self.folder.is_dir():
            out = sorted(p for p in self.folder.glob("*.py") if not p.name.startswith("_"))
        out += [p for p in self.extra if p not in out]
        return out

    def reload(self) -> list[str]:
        """Re-import every plugin file; return log lines (one per file)."""
        self.loaded.clear()
        self.errors.clear()
        log = []
        if not self.folder.is_dir():
            log.append(f"plugin folder {self.folder} does not exist yet (create it and put .py files there)")
        for p in self.files():
            log += self._load(p)
        return log

    def _load(self, p: Path) -> list[str]:
        try:
            from .. import registry

            got = list(registry.load_plugin(str(p)) or [])
        except BaseException as exc:  # SyntaxError, ImportError, SystemExit in a plugin ... never crash
            if isinstance(exc, KeyboardInterrupt):
                raise
            root = exc.__cause__ or exc  # registry.PluginError wraps the plugin's own exception
            tb = traceback.extract_tb(root.__traceback__)
            where = ""
            for fr in reversed(tb):
                if Path(fr.filename).name == p.name:
                    where = f" (line {fr.lineno})"
                    break
            if isinstance(root, SyntaxError) and root.lineno:
                where = "" if f"line {root.lineno}" in str(root) else f" (line {root.lineno})"
            msg = f"{type(root).__name__}: {root}{where}"
            self.errors[str(p)] = msg
            detail = explain_error(exc, [p]).split("\n", 1)
            extra = ("\n" + detail[1]) if len(detail) > 1 else ""
            kept = [f"{k}/{n}" for k, n in self.loaded.get(str(p), [])]
            keep = " The previous working version stays registered." if kept or self._ever.get(str(p)) else ""
            return [
                f"ERROR loading {p.name}: {msg}{extra}\n  Fix the file and press Reload (or save it again "
                f"with auto-reload on); the app keeps running.{keep}"
            ]
        self._ever[str(p)] = True
        self.loaded[str(p)] = got
        if not got:
            return [f"loaded {p.name}: no stages registered (did you forget @register?)"]
        return [f"loaded {p.name}: " + ", ".join(f"{k}/{n}" for k, n in got)]


# --------------------------------------------------------------------------
# chain specification
# --------------------------------------------------------------------------


def is_real(source) -> bool:
    """Whether ``source`` holds raw data of a real radar (and not of a simulation, whose truth is known)."""
    from ..bench import FileSource

    return isinstance(source, FileSource) and not isinstance(source, TruthRecording)


@dataclass
class ChainSpec:
    """What the A or B panel shows: one implementation per stage + key knobs."""

    clutter: str = "notch"
    cfar: str = "ca"
    angle: str = "bartlett"
    detections: str = "none"
    pfa: float = 1e-6
    guard: tuple[int, int] = (2, 2)  # (doppler, range) cells each side
    train: tuple[int, int] = (4, 8)
    os_k_frac: float = 0.75
    range_window: str = "default"
    doppler_window: str = "hann"
    association: str = "gnn"  # RadarBench tracker: how detections are assigned to tracks (gnn / jpda / nn)
    motion: str = "cv"  # RadarBench tracker: motion model (cv / ct / imm / adaptive)
    tracker: str = "gnn"  # "gnn" (Stone Soup GNN port, the default) or "radarbench" (beta, fewer false tracks)
    # ---- options added 16 Dec 2026 (each default reproduces the chain exactly as before) ----
    angle_method: str = "default"  # "default" = the angle stage above; else one of angle.PORTED_METHODS
    equalise: bool = False  # CFAR: flatten the noise floor across range first (PipelineSettings.cfar_equalise)
    looks: str = "channels"  # CFAR: "channels", "measured" or "balanced" (PipelineSettings.cfar_looks)
    neighbours: int = 0  # looks="balanced" only: also balance this many range columns each side
    signal_gate: float | None = None  # looks="measured"/"balanced": keep K where no channel dominates
    # ---- added 17 Dec 2026 ----
    uncertainty: str = "extended"  # detection error bars: "extended" (default) or "crb" (per-peak only, the old)
    # leave out what a real radar hears of itself (PipelineSettings.for_recordings); None = only for real recordings
    real_data: bool | None = None

    def to_settings(self, source=None) -> PipelineSettings:
        """Translate to :class:`PipelineSettings` (registry names are passed through) for running on ``source``."""
        kw = dict(
            range_window=self.range_window,
            doppler_window=self.doppler_window,
            cfar_method=self.cfar,
            cfar_guard=tuple(int(v) for v in self.guard),
            cfar_train=tuple(int(v) for v in self.train),
            pfa=float(self.pfa),
            os_k_frac=float(self.os_k_frac),
            angle_method=self.angle,
            cfar_looks=self.looks,
            cfar_balance_neighbours=int(self.neighbours),
            cfar_signal_gate=None if self.signal_gate is None else float(self.signal_gate),
            clutter=self.clutter,
            detection_filter=None if self.detections in ("none", "", None) else self.detections,
            uncertainty_model=self.uncertainty,
        )
        if self.angle_method not in ("default", "", None):
            kw["angle_method"] = ported_angle_stage(self.angle_method, self.angle)
        if self.equalise:  # off here must not undo what real_data turns on
            kw["cfar_equalise"] = True
        if self.range_window == "rect":
            kw["range_window"] = None
        if self.doppler_window == "rect":
            kw["doppler_window"] = None
        if is_real(source) if self.real_data is None else self.real_data and source is not None:
            return PipelineSettings.for_recordings(source.waveform, **kw)
        return PipelineSettings(**kw)

    def label(self) -> str:
        out = f"clutter={self.clutter}, cfar={self.cfar}, angle={self.angle}, detections={self.detections}"
        extra = [f"{k}={v}" for k, v in self.options_changed().items()]
        if extra:
            out += ", " + ", ".join(extra)
        if self.tracker != "gnn":
            out += f", tracker={self.tracker}, association={self.association}, motion={self.motion}"
        return out

    def options_changed(self) -> dict:
        """The options added on 16 Dec 2026 that differ from their defaults (for labels and logs)."""
        d = ChainSpec()
        out = {}
        for k in ("angle_method", "equalise", "looks", "neighbours", "signal_gate", "uncertainty", "real_data"):
            v = getattr(self, k)
            if v != getattr(d, k):
                out[k] = ("on" if v else "off") if isinstance(v, bool) else v
        return out


# --------------------------------------------------------------------------
# angle: the ported methods (angle.PORTED_METHODS) as a pipeline angle stage
# --------------------------------------------------------------------------


def ported_methods() -> tuple:
    """``angle.PORTED_METHODS`` (doatools, CLEAN-SC and SRP-PHAT ports), or () if unavailable."""
    try:
        from ..angle import PORTED_METHODS

        return tuple(PORTED_METHODS)
    except Exception:
        return ()


ANGLE_METHOD_HELP = {
    "default": "default: use the Angle estimator chosen above (nothing changes).",
    "doatools_bartlett": "doatools_bartlett: delay-and-sum beam scan, as doatools.py computes it.",
    "doatools_mvdr": "doatools_mvdr: Capon / MVDR beam scan, as doatools.py computes it.",
    "doatools_music": "doatools_music: MUSIC pseudo-spectrum scan, as doatools.py computes it.",
    "min_norm": "min_norm: Min-Norm subspace scan (doatools.py): like MUSIC with one weighted noise vector.",
    "doatools_root_music": "doatools_root_music: root-MUSIC as polynomial roots, no grid (doatools.py).",
    "doatools_esprit": "doatools_esprit: least-squares ESPRIT with row weights (doatools.py; its weighting bug fixed).",
    "esprit_tls": "esprit_tls: total-least-squares ESPRIT (doatools.py).",
    "cml": "cml: conditional maximum likelihood search started from root-MUSIC (doatools.py).",
    "aml": "aml: approximate maximum likelihood search started from root-MUSIC (doatools.py).",
    "wsf": "wsf: weighted subspace fitting search started from root-MUSIC (doatools.py).",
    "clean_sc": "clean_sc: CLEAN-SC deconvolution of the beam map (Acoular).",
    "srp_phat": "srp_phat: steered response power with phase transform (pyroomacoustics).",
}


def ported_angle_stage(method: str, fallback: str = "bartlett"):
    """An angle stage that calls ``angle.estimate_angles(snapshots, wf, 1, method=method)``.

    First principles: every ported method needs several *snapshots* (looks at the same echo) to
    build a covariance, and a uniform linear array. The snapshots are the detected cell and its 3x3
    range-Doppler neighbours (they hold the same object), as for the built-in covariance methods.
    A radar with a single antenna (or no horizontal spread) has no angle: the ``fallback`` stage
    answers (0 degrees). A 2-D or non-uniform array is an error, explained in plain words. If a
    method returns no angle for one detection (an optimiser that did not converge, as CML / AML /
    WSF sometimes do), that detection's angle comes from ``fallback``; ``stage.fallbacks`` counts them.
    """
    ported = ported_methods()
    if method not in ported:
        raise ValueError(f"angle_method must be 'default' or one of {ported}, not {method!r}")
    from .. import registry

    fb = registry.resolve("angle", fallback)

    def stage(x, ctx):
        from .. import angle as _angle

        wf = ctx.wf
        if wf.n_rx < 2 or np.ptp(wf.positions[:, 0]) == 0:
            return fb(x, ctx)
        if _angle._ula_order(wf.positions) is None:
            raise ValueError(
                f"angle method {method!r} (a ported method) needs a uniform linear array (antennas "
                "evenly spaced on one horizontal line); this radar's antennas are not. Set the angle "
                "method back to 'default'."
            )
        snaps = registry._snapshots(ctx)
        est = _angle.estimate_angles(np.asarray(x)[None, :] if snaps is None else snaps, wf, 1, method=method)
        if len(est):
            return float(est[0]), 0.0
        stage.fallbacks += 1
        return fb(x, ctx)

    stage.fallbacks = 0
    stage.method = method
    stage.__name__ = f"angle_{method}"
    stage.__doc__ = f"Ported angle method {method!r} via angle.estimate_angles (Studio)."
    return stage


# --------------------------------------------------------------------------
# maturity of each selectable option (one line for tooltips and help)
# --------------------------------------------------------------------------

_MATURITY_ENTRY = {  # option group -> start of the radarbench.maturity entry name
    "clutter": "Signal processing (windows",
    "window": "Signal processing (windows",
    "cfar": "CFAR detectors",
    "angle": "Angle finding",
    "angle_method": "Angle: verified ports",
    "detections": "Processing chain",
    "gnn": "GNN tracker",
    "radarbench": "Multi-target tracker",
}
# What CFAR's stable claim covers, in ONE place. The facts come from the "CFAR detectors" entry of
# radarbench.maturity (its ``scope``); tests/test_studio.py checks every phrase in ``phrases`` still
# appears there, and cfar_stable_scope() re-reads the Pfa range from that text, so the two cannot drift
# apart silently. A Studio chain is inside the claim only when EVERY item holds at once.
CFAR_STABLE_SCOPE = {
    "methods": ("ca", "os", "log"),  # scope: "for CA, OS and log-CFAR"
    "equalise": True,  # scope: "with equalise=True"
    "looks": "balanced",  # scope: "measured looks and balanced channels"
    "neighbours": 0,  # scope: "neighbours=0"
    "signal_gate": None,  # the scored configuration had no signal gate
    "pfa": (1e-5, 1e-3),  # scope: "False-alarm control at 1e-3 to 1e-5"
    "reported_pfa": (1e-6,),  # scope: "1e-6 reported, not validated"
    "radar": "the TI AWR1843",  # scope: "on the TI AWR1843"
    "phrases": (
        "1e-3 to 1e-5",
        "CA, OS and log-CFAR",
        "equalise=True",
        "balanced channels",
        "neighbours=0",
        "1e-6 reported, not validated",
        "TI AWR1843",
    ),
}
_CFAR_OPTIONS = ("cfar", "pfa", "equalise", "looks", "neighbours", "signal_gate")


def _maturity_entry(prefix: str):
    try:
        from .. import maturity

        return next((e for e in maturity.all_entries() if e.name.startswith(prefix)), None)
    except Exception:
        return None


def _entry_level(prefix: str) -> str:
    """ "stable", "stable, re-audit pending", "beta" or "alpha" for the maturity entry named ``prefix...``."""
    e = _maturity_entry(prefix)
    if e is None:
        return "unrated"
    if e.status == "stable" and getattr(e, "pending_reaudit", False):
        return "stable, re-audit pending"
    return e.status


def cfar_stable_scope() -> dict:
    """:data:`CFAR_STABLE_SCOPE`, with the validated Pfa range re-read from the registry's CFAR scope text."""
    import re

    out = dict(CFAR_STABLE_SCOPE)
    e = _maturity_entry(_MATURITY_ENTRY["cfar"])
    m = re.search(r"at (\d(?:\.\d+)?e-\d+) to (\d(?:\.\d+)?e-\d+)", getattr(e, "scope", "") or "")
    if m:
        hi, lo = float(m.group(1)), float(m.group(2))
        out["pfa"] = (min(hi, lo), max(hi, lo))
    return out


def _fmt_p(p: float) -> str:
    """1e-06 -> "1e-6", 0.001 -> "1e-3", 2.5e-05 -> "2.5e-5" (how Pfa is written in the docs)."""
    m, e = f"{float(p):.3e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return f"{m}e{int(e)}"


def _close(a: float, b: float) -> bool:
    return abs(math.log10(a) - math.log10(b)) < 0.01


def cfar_claim(spec: "ChainSpec") -> tuple[bool, list[str]]:
    """Is this chain's CFAR inside CFAR's stable claim? ``(inside, reasons it is not)``.

    Inside means every fact of :func:`cfar_stable_scope` holds at once: a built-in CFAR, equalise on,
    looks balanced, neighbours 0, no signal gate and a Pfa inside the validated range.
    """
    sc = cfar_stable_scope()
    why = []
    if spec.cfar not in sc["methods"]:
        why.append(f"cfar={spec.cfar}: outside the stable claim")
    lo, hi = sc["pfa"]
    p = float(spec.pfa)
    if not (lo * (1 - 1e-9) <= p <= hi * (1 + 1e-9)):
        if any(_close(p, r) for r in sc["reported_pfa"]):
            why.append(f"Pfa {_fmt_p(p)}: reported, not validated")
        else:
            why.append(f"Pfa {_fmt_p(p)}: outside the validated {_fmt_p(hi)} to {_fmt_p(lo)}")
    if bool(spec.equalise) != sc["equalise"]:
        why.append("equalise off: outside the stable claim")
    if spec.looks != sc["looks"]:
        why.append(f"looks={spec.looks}: outside the stable claim")
    if int(spec.neighbours) != sc["neighbours"]:
        why.append(f"neighbours={spec.neighbours}: opt-in, outside the stable claim")
    if spec.signal_gate != sc["signal_gate"]:
        why.append(f"signal_gate={spec.signal_gate:g}: opt-in, outside the stable claim")
    return not why, why


def maturity_note(option: str, value=None, spec: "ChainSpec | None" = None) -> str:
    """One line saying how far an option's numbers can be trusted, from :mod:`radarbench.maturity`.

    ``option`` is a ChainSpec field (``"cfar"``, ``"pfa"``, ``"angle_method"``, ``"looks"`` ...), ``value``
    the choice, and ``spec`` the rest of the chain (default: the stock chain). Levels: stable (proven on
    real data within a stated scope), stable, re-audit pending (some evidence boxes still open), beta
    (matches theory), alpha (runs). The CFAR options are judged as a whole (:func:`cfar_claim`): a chain is
    "within" CFAR's stable claim only when the full combination, Pfa included, is the one that was proven.
    """
    builtin = lambda kind: value in {n for n, e in _builtin_names(kind)}  # noqa: E731
    if option in ("clutter", "cfar", "angle", "detections") and not builtin(option):
        return "Maturity: your plugin - not rated (Studio cannot know how well it works)."
    if option in _CFAR_OPTIONS:
        s = replace(spec if spec is not None else ChainSpec(), **{option: value})
        level = _entry_level(_MATURITY_ENTRY["cfar"])
        inside, why = cfar_claim(s)
        if inside:
            sc = cfar_stable_scope()
            return (
                f"Maturity: CFAR is {level}, and this combination is within its stable claim (Pfa "
                f"{_fmt_p(sc['pfa'][1])} to {_fmt_p(sc['pfa'][0])}, on {sc['radar']})."
            )
        return f"Maturity: CFAR is {level}, but not this combination: {'; '.join(why)}."
    if option == "angle_method" and value in ("default", None, ""):
        return "Maturity: as the Angle estimator above."
    if option == "angle_method":
        return (
            f"Maturity: {_entry_level(_MATURITY_ENTRY['angle_method'])} (verified port; real-data accuracy "
            "reported, not claimed)."
        )
    if option in ("range_window", "doppler_window"):
        return f"Maturity: {_entry_level(_MATURITY_ENTRY['window'])} (signal processing)."
    if option in ("clutter", "angle", "detections"):
        return f"Maturity: {_entry_level(_MATURITY_ENTRY[option])}."
    if option == "tracker":
        return f"Maturity: {_entry_level(_MATURITY_ENTRY.get(value, 'GNN tracker'))}."
    if option in ("association", "motion"):
        return f"Maturity: {_entry_level(_MATURITY_ENTRY['radarbench'])} (RadarBench's own tracker)."
    return ""


def _builtin_names(kind: str):
    try:
        from .. import registry

        return [(n, e) for n, e in registry._BUILTINS.get(kind, {}).items()]
    except Exception:
        return [(n, None) for n in _BUILTIN.get(kind, [])]


def parse_params(text: str | None) -> dict:
    """``"n_rx=4, fc=77e9, layout=virtual"`` -> ``{"n_rx": 4, "fc": 77e9, "layout": "virtual"}``."""
    out = {}
    for part in filter(None, (q.strip() for q in (text or "").split(","))):
        if "=" not in part:
            raise ValueError(f"expected key=value, got {part!r}")
        k, v = (x.strip() for x in part.split("=", 1))
        for conv in (int, float):
            try:
                out[k] = conv(v)
                break
            except ValueError:
                continue
        else:
            out[k] = {"true": True, "false": False, "none": None}.get(v.lower(), v)
    return out


def parse_chain_arg(text: str | None, base: ChainSpec | None = None) -> ChainSpec:
    """Parse ``"cfar=trimmed_mean,angle=mvdr,pfa=1e-5,guard=2x2,train=4x8"`` into a ChainSpec.

    Unknown keys raise ``ValueError`` with the list of valid keys.
    """
    spec = replace(base) if base is not None else ChainSpec()
    if not text:
        return spec
    valid = {f.name for f in fields(ChainSpec)}
    keys = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"expected key=value, got {part!r}")
        key, val = (s.strip() for s in part.split("=", 1))
        if key in ("filter", "det"):
            key = "detections"
        if key not in valid:
            raise ValueError(f"unknown chain key {key!r}; valid keys: {sorted(valid)}")
        keys.add(key)
        if key == "tracker":
            val = {"classic": "radarbench"}.get(val, val)
            if val not in ("gnn", "radarbench"):
                raise ValueError("tracker must be gnn or radarbench")
        if key == "association" and val not in ("gnn", "jpda", "nn"):
            raise ValueError("association must be gnn, jpda or nn")
        if key == "motion" and val not in ("cv", "ct", "imm", "adaptive"):
            raise ValueError("motion must be cv, ct, imm or adaptive")
        if key == "angle_method" and val not in ("default",) + ported_methods():
            raise ValueError(f"angle_method must be default or one of: {', '.join(ported_methods())}")
        if key == "uncertainty" and val not in ("extended", "crb"):
            raise ValueError("uncertainty must be extended or crb")
        if key == "looks" and val not in ("channels", "measured", "balanced"):
            raise ValueError("looks must be channels, measured or balanced")
        if key in ("equalise", "real_data"):
            b = {
                "on": True,
                "true": True,
                "1": True,
                "yes": True,
                "off": False,
                "false": False,
                "0": False,
                "no": False,
            }.get(val.lower())
            if b is None:
                raise ValueError(f"{key} must be on or off")
            setattr(spec, key, b)
        elif key == "neighbours":
            if not val.isdigit():
                raise ValueError("neighbours must be a whole number, 0 or more (2 matches a Hann range window)")
            spec.neighbours = int(val)
        elif key == "signal_gate":
            if val.lower() in ("off", "none", ""):
                spec.signal_gate = None
            else:
                g = float(val)
                if not 0 < g <= 1:
                    raise ValueError("signal_gate must be off or a fraction in (0, 1], e.g. 0.5")
                spec.signal_gate = g
        elif key in ("pfa", "os_k_frac"):
            setattr(spec, key, float(val))
        elif key in ("guard", "train"):
            a, b = val.lower().replace(":", "x").split("x")
            setattr(spec, key, (int(a), int(b)))
        else:
            setattr(spec, key, val)
    if keys & {"association", "motion"} and "tracker" not in keys:
        spec.tracker = "radarbench"  # association and motion are RadarBench-tracker settings
    check_cfar_options(spec)
    return spec


def check_cfar_options(spec: ChainSpec) -> None:
    """Refuse CFAR options that would silently do nothing (they only act together with ``looks``)."""
    if spec.neighbours and spec.looks != "balanced":
        raise ValueError("neighbours only acts with looks=balanced (it widens the channel balancing)")
    if spec.signal_gate is not None and spec.looks == "channels":
        raise ValueError("signal_gate only acts with looks=measured or looks=balanced")


# --------------------------------------------------------------------------
# recordings as sources
# --------------------------------------------------------------------------


class _Reiterable:
    """An iterable that opens a fresh reader every time it is iterated, so the
    recording can be read more than once (e.g. A and B run one after the other)."""

    def __init__(self, make):
        self._make = make

    def __iter__(self):
        return iter(self._make())


FILE_KINDS = ("device", "raw", "dca1000", "wav_doppler", "wav_ranging", "aeris10")


@dataclass
class FileParams:
    """Everything needed to read a recording and describe its waveform.

    * ``raw``: flat binary, frames of ``(n_rx, n_pulses, n_fast)``.
    * ``dca1000``: TI mmWave + DCA1000 ``adc_data.bin`` (complex, 2 LVDS lanes).
    * ``wav_doppler`` / ``wav_ranging``: MIT coffee-can radar audio recording
      (left = sync, right = video) in Doppler (CW) or ranging (FMCW) mode.
    * ``aeris10``: AERIS-10 capture (raw USB stream ``.bin`` or GUI ``.h5``);
      frames are already range-Doppler maps (see :class:`MapSource`).
    * ``device``: any radar with an adapter in :mod:`radarbench.devices`;
      ``extra["device"]`` names the adapter ("" = auto-detect from the file
      name) and ``extra["params"]`` holds its keyword parameters.
    """

    kind: str = "raw"
    path: str = ""
    # FMCW waveform (raw / dca1000)
    fc: float = 77e9
    bandwidth: float = 1.0e9
    chirp_duration: float = 40e-6
    idle_time: float = 10e-6
    sample_rate: float = 10e6
    n_rx: int = 4
    n_pulses: int = 128  # chirps per frame (per transmitter for dca1000)
    n_fast: int = 256  # ADC samples per chirp
    n_tx: int = 1
    sample_format: str = "complex64"
    order: str = "pulse,rx,fast"
    offset_bytes: int = 0
    # coffee-can
    wav_block: int = 4410  # Doppler mode: audio samples per frame (0.1 s at 44.1 kHz)
    ramps_per_frame: int = 16  # ranging mode
    max_frames: int | None = None
    # +1 = trust the file's velocity sign; -1 = flip it (for receivers whose mixer mirrors the
    # spectrum, so an object walking away reads as approaching). See doppler_sign_support().
    doppler_sign: int = 1
    extra: dict = field(default_factory=dict)


def make_file_source(p: FileParams):
    """Build a :class:`radarbench.bench.FileSource` (truth = None) from :class:`FileParams`."""
    from .. import coffeecan, datasets
    from ..bench import FileSource
    from ..waveforms import FMCW

    path = str(Path(p.path))
    if not Path(path).is_file():
        raise FileNotFoundError(f"no such file: {path}")
    sign = _check_sign(p.doppler_sign)
    if sign == -1 and p.kind not in ("aeris10", "device", "raw"):
        raise ValueError(doppler_sign_support(p.kind)[1])
    if p.kind == "aeris10":
        return aeris10_source(
            path, subframe=int(p.extra.get("subframe", 0)), max_frames=p.max_frames, doppler_sign=sign
        )
    if p.kind == "device":
        return make_device_source(
            path, p.extra.get("device") or None, p.extra.get("params"), p.max_frames, doppler_sign=sign
        )
    if p.kind == "raw":
        real = p.sample_format.endswith("_real")
        wf = FMCW(
            fc=p.fc,
            bandwidth=p.bandwidth,
            chirp_duration=p.chirp_duration,
            idle_time=p.idle_time,
            sample_rate=p.sample_rate,
            n_samples=p.n_fast,
            n_chirps=p.n_pulses,
            n_rx=p.n_rx,
            complex_adc=not real,
            chirps_reversed=sign == -1,
        )  # see _flip_slow_time
        frames = _Reiterable(
            lambda: (
                _flip_slow_time(c, sign)
                for c in datasets.read_raw_cube(
                    path, p.n_rx, p.n_pulses, p.n_fast, p.sample_format, p.order, p.offset_bytes, p.max_frames
                )
            )
        )
    elif p.kind == "dca1000":
        wf = FMCW(
            fc=p.fc,
            bandwidth=p.bandwidth,
            chirp_duration=p.chirp_duration,
            idle_time=p.idle_time,
            sample_rate=p.sample_rate,
            n_samples=p.n_fast,
            n_chirps=p.n_pulses,
            n_rx=p.n_rx * p.n_tx,
        )
        frames = _Reiterable(
            lambda: datasets.read_ti_dca1000(path, p.n_fast, p.n_pulses, p.n_rx, p.n_tx, p.max_frames, "virtual")
        )
    elif p.kind == "wav_doppler":
        fs, data = coffeecan.read_wav(path)
        # which channel is the video? coffeecan.split_channels decides from the signals themselves
        # (sync = the square wave; with sync off, video = the louder channel), so swapped cables work
        _, video = coffeecan.split_channels(data, fs=fs)
        # A single real audio channel has a mirror-symmetric spectrum: every target appears at
        # +f_D AND -f_D, so speed is measured but its sign (towards / away) is not - a one-channel
        # radar cannot tell. The real samples go to the pipeline unchanged (complex_adc=False):
        # radarbench's CW waveform keeps one half of the spectrum, which reads as positive speeds,
        # and marks the emptied half (Waveform.invalid_doppler_bins) so the CFAR neither trains
        # on those near-zero cells (they would drag its noise estimate down and cause false
        # alarms at the edges) nor reports detections there.
        wf = coffeecan.coffee_can_doppler(fs=fs, block=p.wav_block)
        n = p.wav_block

        def gen():
            k = 0
            for s in range(0, len(video) - n + 1, n):
                if p.max_frames is not None and k >= p.max_frames:
                    return
                blk = video[s : s + n] - np.mean(video[s : s + n])
                yield blk.astype(float).reshape(1, n, 1)
                k += 1

        frames = _Reiterable(gen)
    elif p.kind == "wav_ranging":
        fs, data = coffeecan.read_wav(path)
        sync, video = coffeecan.split_channels(data, fs=fs)
        _, prof = coffeecan.ranging_profiles(sync, video, fs)
        m = p.ramps_per_frame
        wf = coffeecan.coffee_can_fmcw(fs=fs, n_ramps=m)
        if len(prof) < m:
            raise ValueError(
                f"only {len(prof)} ramps found in {Path(path).name}; need {m} per frame "
                "(is the sync channel on the left?)"
            )

        def gen():
            for k, s in enumerate(range(0, len(prof) - m + 1, m)):
                if p.max_frames is not None and k >= p.max_frames:
                    return
                yield prof[s : s + m][None]

        frames = _Reiterable(gen)
    else:
        raise ValueError(f"unknown file kind {p.kind!r}; choose from {FILE_KINDS}")
    # re-iterable: every pass opens a fresh reader
    return FileSource(frames, wf, name=Path(path).name, description=f"recording ({p.kind})")


# --------------------------------------------------------------------------
# sources that are already (partly) processed: maps, point lists
# --------------------------------------------------------------------------


@dataclass
class MapFrame:
    """One already-processed frame. ``power`` is None for detection-only data (points/speed/tracks)."""

    t: float
    power: np.ndarray | None = None  # (n_doppler, n_range) linear power, velocity ascending
    range_axis: np.ndarray | None = None
    velocity_axis: np.ndarray | None = None
    detections: list | None = None  # detections the *device* made (shown for comparison / used as input)
    tracks: list | None = None  # tracks the device made: dicts with x, y (+ vx, vy, id ...)


class MapSource:
    """Frames that arrive *already processed* (range-Doppler maps, or detections).

    Some radars do the FFTs on board and only send results. Then the stages
    before CFAR (clutter removal, windows, range/Doppler FFTs) cannot be
    changed, so only the later stages of chains A and B run:

    * ``kind == "rd"`` (a map per frame, e.g. AERIS-10): **CFAR** + peak
      grouping + **detection filter**. The device's own detections, if any, are
      drawn as magenta diamonds for comparison.
    * ``kind == "points"`` / ``"speed"`` / ``"tracks"`` (only detections or
      tracks): the **detection filter** of A and B runs on the device's
      detections, and radarbench's tracker follows each chain's output.

    ``make_frames`` is a zero-argument function returning an iterator of
    :class:`MapFrame` (called afresh for every run).
    """

    is_map_source = True

    def __init__(
        self,
        make_frames,
        kind: str = "rd",
        name: str = "recording",
        description: str = "",
        waveform=None,
        frame_period: float = 0.1,
    ):
        self._make = make_frames
        self.kind = kind
        self.name = name
        self.description = description
        self.waveform = waveform
        self.n_frames = None
        self.frame_period = frame_period

    def maps(self):
        return iter(self._make())


def aeris10_source(path, subframe: int = 0, max_frames: int | None = None, doppler_sign: int = 1) -> MapSource:
    """AERIS-10 capture (raw USB stream ``.bin`` or GUI ``.h5``) as a :class:`MapSource`.

    The AERIS-10 radar's FPGA does range compression and the Doppler FFT itself
    and streams 64-range x 32-Doppler maps (two staggered-PRF sub-frames of 16
    Doppler bins). Chains A and B run their CFAR on sub-frame ``subframe``;
    the FPGA's own CFAR flags (velocity unwrapped across the two PRFs by
    :func:`radarbench.aeris10.detections`) are shown for comparison.
    """
    from .. import aeris10

    path = str(path)

    def make():
        reader = (
            aeris10.read_hdf5(path) if Path(path).suffix.lower() in (".h5", ".hdf5") else aeris10.read_capture(path)
        )
        for i, fr in enumerate(reader):
            if max_frames is not None and i >= max_frames:
                return
            power, ra, va = fr.to_radarbench_power(subframe, doppler_sign)
            order = np.argsort(va)  # keep velocity ascending whichever sign was chosen
            yield MapFrame(
                i * 32 * aeris10.PRI_LONG,
                power[order],
                ra,
                va[order],
                aeris10.detections(fr, doppler_sign=doppler_sign),
            )

    return MapSource(
        make,
        "rd",
        Path(path).name,
        "AERIS-10 capture (already range-Doppler processed)",
        aeris10.aeris10_waveform("long", subframe),
        32 * aeris10.PRI_LONG,
    )


def _points_to_detections(points) -> list:
    """radarbench PointCloud -> list of Detection (no range/Doppler bins: -1)."""
    from ..detection import Detection

    if points is None:
        return []
    n = len(np.atleast_1d(points.range))
    snr = np.atleast_1d(points.snr_db) if len(np.atleast_1d(points.snr_db)) == n else np.zeros(n)
    el = np.atleast_1d(points.elevation_deg) if len(np.atleast_1d(points.elevation_deg)) == n else np.zeros(n)
    return [
        Detection(
            float(points.range[k]),
            float(points.velocity[k]),
            float(points.azimuth_deg[k]),
            float(snr[k]),
            0.0,
            -1,
            -1,
            float(el[k]),
        )
        for k in range(n)
    ]


def _rd_to_power(rd, axes: dict | None):
    """Device map -> (power[doppler, range], range_axis, velocity_axis) with velocity ascending."""
    rd = np.asarray(rd)
    power = np.abs(rd) ** 2 if np.iscomplexobj(rd) else rd.astype(float)
    axes = axes or {}
    dims = tuple(axes.get("dims", ("doppler", "range")))
    if dims == ("range", "doppler"):
        power = power.T
    elif dims != ("doppler", "range"):
        raise ValueError(f"Studio can show range-Doppler maps only; this device's map has dims {dims}")
    ra = np.asarray(axes.get("range", np.arange(power.shape[1])), dtype=float)
    va = np.asarray(axes.get("velocity", np.arange(power.shape[0])), dtype=float)
    order = np.argsort(va)
    return power[order], ra, va[order]


def device_names() -> list[tuple[str, str, str]]:
    """``[(name, kind, description)]`` of the device adapters in :mod:`radarbench.devices` (may be empty)."""
    try:
        from .. import devices

        return list(devices.list_devices())
    except Exception:
        return []


def _check_sign(sign) -> int:
    try:
        sign = int(sign)
    except (TypeError, ValueError):
        sign = 0
    if sign not in (1, -1):
        raise ValueError(f"doppler_sign must be +1 or -1, got {sign!r}")
    return sign


def _flip_slow_time(cube, sign: int):
    """Negate every velocity in a raw cube ``(n_rx, n_pulses, n_fast)`` by reversing the pulse order.

    Why this works: a target at radial speed v advances the echo phase by the same step
    -4*pi*v*T/lambda from one pulse to the next (T = pulse spacing). Reading the pulses
    backwards turns every step into its opposite, exactly what a target at -v would give;
    range (which lives in fast time) is untouched. The waveform must then say
    ``chirps_reversed=True``: the beat tone still carries the Doppler shift of the velocity
    as recorded, and the pipeline needs that sign to remove the range-Doppler coupling.
    """
    return cube if sign == 1 else np.ascontiguousarray(np.asarray(cube)[:, ::-1, :])


def doppler_sign_support(kind: str, device: str | None = None) -> tuple[bool, str]:
    """Can Studio flip the velocity sign for this source? ``(ok, plain-language reason)``.

    A receiver measures velocity from the direction the echo phase turns, chirp to chirp.
    If its mixer swaps I and Q (or uses -sin instead of +sin), the spectrum is mirrored and
    every object moving away reads as approaching. Documentation cannot always prove which
    way a given board is wired, so adapters accept ``doppler_sign=-1``; check once with
    someone walking *away* from the radar: their velocity must read positive.
    """
    if kind == "wav_doppler":
        return False, (
            "A coffee-can recording in Doppler mode has a single real audio channel. A real signal "
            "cannot tell +f from -f, so the direction (towards / away) is unknowable and there is "
            "nothing to flip: only the speed is measured."
        )
    if kind == "wav_ranging":
        return False, (
            "The coffee-can ranging decoder follows the published design, whose sign is fixed by the "
            "ramp direction; no flip is needed."
        )
    if kind == "dca1000":
        return False, (
            "For TI DCA1000 captures use File type 'Any radar (device adapters)' with device "
            "ti-dca1000, which has its own documented doppler_sign switch (it also handles TDM-MIMO "
            "phase correction consistently)."
        )
    if kind in ("raw", "aeris10"):
        return True, "flip by reversing the order of the pulses (raw) or the velocity axis (AERIS-10)"
    if kind == "device":
        if not device:
            return True, "applies once the device is known (auto-detected from the file name)"
        try:
            import inspect

            from .. import devices

            adapter = devices.get_device(device)
            if "doppler_sign" in inspect.signature(adapter.open).parameters:
                return True, f"{device} accepts doppler_sign"
            src = inspect.getsource(type(adapter))
        except Exception:
            return False, f"unknown device {device!r}"
        if "doppler_sign" in src:
            return True, f"{device} accepts doppler_sign"
        return False, (
            f"The {device} adapter has no doppler_sign option: its velocity sign is fixed by its "
            "format documentation, so there is nothing to flip."
        )
    return False, f"no Doppler-sign switch for file kind {kind!r}"


def make_device_source(
    path, device: str | None = None, params: dict | None = None, max_frames=None, doppler_sign: int = 1
):
    """Open any radar's recording through the :mod:`radarbench.devices` adapter registry.

    Routing by the adapter's ``kind``:

    * ``raw`` -> :class:`radarbench.bench.FileSource`: the **full** chains A and B run.
    * ``rd`` -> :class:`MapSource`: CFAR onward.
    * ``points`` / ``speed`` / ``tracks`` -> :class:`MapSource`: detection filter + tracker, display.
    """
    from .. import devices
    from ..bench import FileSource

    path = str(path)
    if not Path(path).exists():
        raise FileNotFoundError(f"no such file: {path}")
    params = dict(params or {})
    if not device:
        cands = devices.guess_device(path)
        if len(cands) != 1:
            names = [n for n, _, _ in device_names()]
            raise ValueError(
                f"cannot tell which device recorded {Path(path).name}: matching adapters "
                f"{cands or 'none'}. Pick one from the list (installed: {names or 'none yet'})."
            )
        device = cands[0]
    adapter = devices.get_device(device)
    kind = adapter.kind
    sign = _check_sign(doppler_sign)
    if sign == -1:
        ok, why = doppler_sign_support("device", device)
        if not ok:
            raise ValueError(why)
        if int(params.get("doppler_sign", 1)) == -1:
            raise ValueError(
                "doppler_sign=-1 given twice (Studio switch and device settings): the two flips "
                "would cancel. Use only one."
            )
        params["doppler_sign"] = -1
    name = f"{Path(path).name} [{device}]"

    def frames():
        for k, fr in enumerate(devices.open_recording(path, device, **params)):
            if max_frames is not None and k >= max_frames:
                return
            yield fr

    if kind == "raw":
        first = next(iter(frames()), None)
        if first is None or first.raw is None:
            raise ValueError(f"{device}: the recording contains no raw frames")
        if first.waveform is None:
            raise ValueError(
                f"{device}: the adapter could not describe the waveform; give its parameters "
                "(see the adapter's documentation)"
            )
        if (first.meta or {}).get("truth") is not None:  # e.g. a radarbench .orad.npz saved from a simulation
            return TruthRecording(frames, first.waveform, name, adapter.description + " (with ground truth)")
        return FileSource(
            _Reiterable(lambda: (f.raw for f in frames())), first.waveform, name=name, description=adapter.description
        )

    def make():
        for k, fr in enumerate(frames()):
            dets = list(fr.detections) if fr.detections is not None else _points_to_detections(fr.points)
            if kind == "rd" and fr.rd is not None:
                power, ra, va = _rd_to_power(fr.rd, fr.rd_axes)
                yield MapFrame(fr.t, power, ra, va, dets or None, fr.tracks)
            else:
                yield MapFrame(fr.t, None, None, None, dets, fr.tracks)

    return MapSource(make, kind, name, adapter.description, None)


class TruthRecording:
    """A recording of raw frames that also stores the true targets of every frame.

    radarbench's native format (``.orad.npz``) can save a simulation together with
    its truth. Then a recording can be scored exactly like a scenario: pd,
    false alarms and range / velocity / angle errors. Moving targets are
    scored; stationary ones are real objects that count neither as hits nor as
    false alarms (as in :class:`radarbench.bench.Scenario`).

    Implements the source protocol of :mod:`radarbench.bench`: ``.waveform``,
    ``.n_frames``, ``.frames()`` and ``.frames_full()``.
    """

    def __init__(self, make_frames, waveform, name="recording", description=""):
        self._make = make_frames
        self.waveform = waveform
        self.name = name
        self.description = description
        self.n_frames = None
        self.frame_period = waveform.dwell_time

    @staticmethod
    def _polar(t):
        return t.at(0.0) if not hasattr(t, "velocity") else t  # CartesianTarget -> polar Target now

    def frames_full(self, n_frames=None):
        """Yield ``(t, raw, scored_truth, all_truth)`` (bench's source protocol)."""
        for k, fr in enumerate(self._make()):
            if n_frames is not None and k >= n_frames:
                return
            all_truth = [self._polar(t) for t in (fr.meta or {}).get("truth") or []]
            scored = [t for t in all_truth if abs(t.velocity) > 0]
            yield fr.t, np.asarray(fr.raw), scored, all_truth

    def frames(self, n_frames=None):
        for t, raw, scored, _ in self.frames_full(n_frames):
            yield t, raw, scored

    _frames_full = frames_full  # older name, kept for compatibility


def export_scenario(name: str, path, n_frames: int | None = None) -> int:
    """Save a scenario's raw frames *with truth* as a radarbench native recording (``.orad.npz``).

    Useful to share exactly the data a comparison ran on, or to try the
    recording-reading path with known answers. Returns the number of frames.
    """
    from ..devices import Frame, native

    sc = get_scenario(name, n_frames)
    frames, truth = [], []
    for t, raw, _, all_truth in sc.frames_full():
        frames.append(Frame(t=t, raw=raw, waveform=sc.waveform))
        truth.append(all_truth)
    native.write_recording(
        str(path), frames, waveform=sc.waveform, truth=truth, attrs={"scenario": name, "description": sc.description}
    )
    return len(frames)


def _map_detections(power, mask, noise, ra, va, max_detections):
    """Detections from CFAR hits on a ready-made map (no channels: angle 0), with sub-bin interpolation."""
    from ..detection import Detection, parabolic_offset

    n_d, n_r = power.shape
    db = 10 * np.log10(np.maximum(power, 1e-30))
    dr = ra[1] - ra[0] if len(ra) > 1 else 0.0
    dv = va[1] - va[0] if len(va) > 1 else 0.0
    idx = np.argwhere(mask)
    idx = idx[np.argsort(power[mask])[::-1]]
    if max_detections is not None:
        idx = idx[:max_detections]
    out = []
    for d, r in idx:
        d, r = int(d), int(r)
        r_off = parabolic_offset(db[d, r - 1], db[d, r], db[d, r + 1]) if 0 < r < n_r - 1 else 0.0
        v_off = parabolic_offset(db[(d - 1) % n_d, r], db[d, r], db[(d + 1) % n_d, r]) if n_d > 2 else 0.0
        snr = float(10 * np.log10(max(power[d, r], 1e-30) / max(float(noise[d, r]), 1e-30)))
        out.append(
            Detection(float(ra[r] + r_off * dr), float(va[d] + v_off * dv), 0.0, snr, float(power[d, r]), r, d, 0.0)
        )
    return out


def run_map_compare(source: MapSource, spec_a: ChainSpec, spec_b: ChainSpec, progress=None, stop=None) -> dict:
    """Run the stages of A and B that still apply to a :class:`MapSource`.

    ``progress(i, None, (frame_a, frame_b), (score_a, score_b), None)`` like
    :func:`radarbench.bench.compare`; frames are :class:`radarbench.pipeline.FrameResult`
    with ``power`` None for detection-only data and ``extras["device_detections"]``,
    ``extras["device_tracks"]`` and ``extras["tracks"]`` (radarbench tracker, per chain).
    Returns ``{"a": summary, "b": summary}`` (no truth: detections and timing only).
    """
    import time

    from .. import registry
    from ..bench import FrameScore, summarize
    from ..cfar import CFARResult
    from ..detection import local_maxima
    from ..pipeline import FrameResult

    settings = [sp.to_settings() for sp in (spec_a, spec_b)]
    fns = [
        (
            registry.resolve("cfar", s.cfar_method),
            None if s.detection_filter is None else registry.resolve("detections", s.detection_filter),
        )
        for s in settings
    ]
    trackers = [ChainTracker(sp.association, sp.motion, tracker=sp.tracker) for sp in (spec_a, spec_b)]
    scores = ([], [])
    for i, mf in enumerate(source.maps()):
        if stop is not None and stop():
            break
        frames, scs = [], []
        for k, (s, (cfar_fn, filt_fn)) in enumerate(zip(settings, fns)):
            t0 = time.perf_counter()
            extras = {"device_detections": mf.detections, "device_tracks": mf.tracks}
            if mf.power is not None:
                power, ra, va = np.asarray(mf.power, float), np.asarray(mf.range_axis), np.asarray(mf.velocity_axis)
                guard, train = tuple(s.cfar_guard), tuple(s.cfar_train)
                if power.shape[1] == 1:
                    guard, train = (guard[0], 0), (max(train[0], 8), 0)
                ctx = registry.StageContext(source.waveform, s, ra, va, 1, None, None, i, guard, train, None, None)
                out = cfar_fn(power, ctx)
                if isinstance(out, CFARResult):
                    mask, thr, noise = np.asarray(out.mask, bool), np.asarray(out.threshold, float), out.noise
                else:
                    mask = np.asarray(out, bool)
                    thr = np.full(power.shape, np.nan)
                    noise = np.full(power.shape, max(float(np.median(power)), 1e-30))
                mask = local_maxima(power, mask)
                dets = _map_detections(power, mask, np.asarray(noise, float), ra, va, s.max_detections)
            else:  # detection-only data: nothing to detect, start from the device's detections
                ctx = registry.StageContext(source.waveform, s, np.zeros(0), np.zeros(0), 1, frame_index=i)
                power = thr = noise = mask = ra = va = None
                dets = list(mf.detections or [])
            if filt_fn is not None:
                dets = list(filt_fn(dets, ctx))
            extras["tracks"] = trackers[k].step(dets, mf.t)  # drawable snapshots (dicts)
            ms = 1e3 * (time.perf_counter() - t0)
            frames.append(FrameResult(None, power, thr, noise, mask, dets, ra, va, extras))
            sc = FrameScore(i, mf.t, len(dets), 0, 0, 0, 0, {}, ms)
            scs.append(sc)
            scores[k].append(sc)
        if progress is not None:
            progress(i, None, tuple(frames), tuple(scs), None)
    return {"a": summarize(scores[0]), "b": summarize(scores[1])}


# --------------------------------------------------------------------------
# results -> tables
# --------------------------------------------------------------------------


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


# A measurement cannot be judged finer than a small fraction of its resolution cell: an
# FFT bin is the smallest step the radar can separate, and peak interpolation refines
# it to roughly a twentieth at good SNR. Error differences below that are noise.
BIN_FRACTION = 0.05
_BIN_KEY = {"range_rmse": "range_bin", "velocity_rmse": "velocity_bin", "ground_velocity_rmse": "velocity_bin"}


def better(key: str, a, b, bin_size: float | None = None) -> str | None:
    """'a', 'b' or None (tie / not comparable) for one summary row.

    ``bin_size`` (range or velocity resolution, from the summary's ``range_bin`` /
    ``velocity_bin``) adds an absolute tolerance of :data:`BIN_FRACTION` of a bin to
    the error rows, so two chains that both measure to a hundredth of a bin are a tie.
    """
    hib = HIGHER_IS_BETTER.get(key)
    a, b = _num(a), _num(b)
    if hib is None or math.isnan(a) or math.isnan(b):
        return None
    # Small differences are noise, not evidence: errors must differ by >5 %, timing by >20 %
    # (CPU load varies), pd / false alarms by any visible amount.
    rel = {
        "mean_ms": 0.20,
        "range_rmse": 0.05,
        "velocity_rmse": 0.05,
        "angle_rmse": 0.05,
        "ground_velocity_rmse": 0.05,
    }.get(key, 0.0)
    tol = max(1e-9, rel * max(abs(a), abs(b)))
    bs = _num(bin_size)
    if key in _BIN_KEY and math.isfinite(bs) and bs > 0:
        tol = max(tol, BIN_FRACTION * bs)
    if abs(a - b) <= tol:
        return None
    return ("a" if a > b else "b") if hib else ("a" if a < b else "b")


def _bin(key: str, sa: dict, sb: dict) -> float | None:
    bk = _BIN_KEY.get(key)
    if bk is None:
        return None
    vals = [_num((s or {}).get(bk)) for s in (sa, sb)]
    vals = [v for v in vals if math.isfinite(v) and v > 0]
    return max(vals) if vals else None


def has_truth(s: dict) -> bool:
    """False for recordings without ground truth (bench sets ``has_truth``; map sources score nothing)."""
    if not s:
        return False
    if "has_truth" in s:
        return bool(s["has_truth"])
    return math.isfinite(_num(s.get("pd")))


NO_TRUTH_TEXT = (
    "No truth available: this is a recording, so nobody knows where the real targets were. "
    "Detection rate (pd), false alarms and range / velocity / angle errors cannot be measured; "
    "only detection counts and run time are compared. More detections is NOT automatically "
    "better - they may be false alarms. To score a chain, use a simulated scenario or a "
    "recording saved with truth (.orad.npz)."
)


def fmt(key: str, v) -> str:
    v = _num(v)
    if math.isnan(v):
        return "n/a"
    if key == "n_frames":
        return str(int(v))
    if key == "pd":
        return f"{v:.3f}"
    return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"


def _no_truth(s: dict) -> dict:
    """Recordings have no ground truth: blank the rows that need it (bench reports 0 false alarms there)."""
    if s and s.get("has_truth") is False:
        return {k: (math.nan if k in TRUTH_ROWS or k == GROUND_ROW else v) for k, v in s.items()}
    return s


def summary_rows(sa: dict, sb: dict, paired: dict | None = None) -> list[tuple[str, str, str, str]]:
    """``[(row label with unit, A text, B text, winner 'A'/'B'/'')]`` for the metrics table.

    Rows that need ground truth read "n/a" for recordings. With ``paired`` the pd
    cells also show hits / total, and the winner marks follow :func:`_winners`.
    """
    sa, sb = _no_truth(sa or {}), _no_truth(sb or {})
    if not (has_truth(sa) or has_truth(sb)):
        paired = None
    win = _winners(sa, sb, paired)
    out = []
    for k in _rows_for(sa, sb):
        unit = f" [{UNITS[k]}]" if UNITS[k] else ""
        ta, tb = fmt(k, sa.get(k)), fmt(k, sb.get(k))
        if k == "pd" and paired and paired.get("n_scored"):
            n = paired["n_scored"]
            ta, tb = f"{ta} ({paired['hits'][0]}/{n})", f"{tb} ({paired['hits'][1]}/{n})"
        out.append((k + unit, ta, tb, (win[k] or "").upper()))
    return out


def format_table(
    sa: dict, sb: dict, label_a: str = "A (baseline)", label_b: str = "B (candidate)", paired: dict | None = None
) -> str:
    """Plain-text A vs B table (batch mode and the GUI's copy)."""
    rows = summary_rows(sa, sb, paired)
    w0 = max(len(r[0]) for r in rows)
    w1 = max(len(label_a), *(len(r[1]) for r in rows))
    w2 = max(len(label_b), *(len(r[2]) for r in rows))
    lines = [
        f"{'metric':<{w0}}  {label_a:>{w1}}  {label_b:>{w2}}  better",
        f"{'-' * w0}  {'-' * w1}  {'-' * w2}  ------",
    ]
    for name, a, b, win in rows:
        lines.append(f"{name:<{w0}}  {a:>{w1}}  {b:>{w2}}  {win}")
    return "\n".join(lines)


def verdict(sa: dict, sb: dict, paired: dict | None = None) -> str:
    """Plain-language sentences on which chain did better (detection first, then errors).

    Says honestly when there is no truth, and warns that error RMSEs of chains with
    different pd are not like for like (a chain that also finds the hard, weak
    targets measures them less precisely).
    """
    truth = has_truth(sa) or has_truth(sb)
    sa_, sb_ = _no_truth(sa or {}), _no_truth(sb or {})
    wins = {"a": [], "b": []}
    if not truth:
        paired = None
    for k, w in _winners(sa_, sb_, paired).items():
        if w:
            wins[w].append(k)
    if not wins["a"] and not wins["b"]:
        text = "A and B performed the same on this data."
    else:
        parts = []
        for side, name in (("b", "B (candidate)"), ("a", "A (baseline)")):
            if wins[side]:
                parts.append(f"{name} is better on {', '.join(wins[side])}")
        text = "; ".join(parts) + "."
    if not truth:
        return text + " " + NO_TRUTH_TEXT
    if paired and paired.get("n_scored"):
        a_only, b_only = paired["discordant"]
        if (a_only or b_only) and pd_better(paired) is None:
            text += (
                f" The pd difference ({a_only} target-frames found only by A, {b_only} only by B) is within "
                "what chance alone produces; run more frames to tell."
            )
        if paired["hits"][0] != paired["hits"][1] and paired.get("n_pairs"):
            text += (
                " The chains found different targets, so the error marks compare them on the targets both "
                "found. " + paired_text(paired)
            )
    elif better("pd", sa_.get("pd"), sb_.get("pd")) and any(
        k in wins["a"] + wins["b"] for k in ("range_rmse", "velocity_rmse", "angle_rmse")
    ):
        text += (
            " Note: the errors are averaged over the targets each chain found; the chain with the higher "
            "pd also measured weaker targets, whose estimates are noisier."
        )
    return text


# --------------------------------------------------------------------------
# regression gate (batch mode / CI)
# --------------------------------------------------------------------------

GATE_ROWS = ("pd", "false_per_frame", "range_rmse", "velocity_rmse", "angle_rmse")


@dataclass
class GateResult:
    """Outcome of :func:`regression_check`.

    ``status``: "pass", "fail" or "skipped" (no truth: nothing objective to compare).
    ``lines``: one human-readable line per checked metric.
    """

    status: str
    lines: list
    failures: list

    @property
    def failed(self) -> bool:
        return self.status == "fail"


def paired_errors(scores_a, scores_b) -> dict:
    """Like-for-like error comparison: RMSE over the (frame, target) pairs that **both** chains found.

    Why: each chain's overall RMSE averages over the targets *it* detected. If B also
    finds a weak target hiding next to a strong one, that target's position is
    measured less precisely (lower SNR), so B's overall RMSE rises even though B is
    no worse on any target A also found. Comparing on the common pairs removes that bias.

    Returns ``{"range_rmse": (a, b), "velocity_rmse": (a, b), "angle_rmse": (a, b), "n_pairs": n}``
    (NaN where there are no common pairs).
    """
    by_a = {getattr(s, "frame_index", i): s for i, s in enumerate(scores_a or [])}
    by_b = {getattr(s, "frame_index", i): s for i, s in enumerate(scores_b or [])}
    acc = {k: ([], []) for k in ("range", "velocity", "angle")}
    n = n_scored = a_only = b_only = hits_a = hits_b = 0
    for fi in sorted(set(by_a) & set(by_b)):
        ea, eb = getattr(by_a[fi], "errors", None) or {}, getattr(by_b[fi], "errors", None) or {}
        for label in set(ea) & set(eb):
            fa, fb = _hit(ea[label]), _hit(eb[label])
            n_scored += 1
            hits_a += fa
            hits_b += fb
            a_only += fa and not fb
            b_only += fb and not fa
            if not (fa and fb):
                continue  # missed by one of the chains: not a common pair
            n += 1
            for k in acc:
                a, b = (
                    _num(getattr(ea[label], f"{k}_error", math.nan)),
                    _num(getattr(eb[label], f"{k}_error", math.nan)),
                )
                if math.isfinite(a) and math.isfinite(b):
                    acc[k][0].append(a)
                    acc[k][1].append(b)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if v else math.nan
    out = {f"{k}_rmse": (rms(a), rms(b)) for k, (a, b) in acc.items()}
    out["n_pairs"] = n
    out["n_scored"] = n_scored  # (frame, target) cases scored for both chains
    out["hits"] = (hits_a, hits_b)
    out["discordant"] = (a_only, b_only)  # found only by A, only by B
    return out


def _hit(err) -> bool:
    """Was this target found? Use the matcher's flag; a CW radar has no range error, so a
    finite *range* error cannot be the test (velocity is the one quantity every radar measures)."""
    m = getattr(err, "matched", None)
    if m is not None:
        return bool(m)
    return any(math.isfinite(_num(getattr(err, f"{k}_error", math.nan))) for k in ("range", "velocity"))


def pd_better(paired: dict | None) -> str | None:
    """'a', 'b' or None: is the difference in targets found more than chance? (McNemar's test)

    Only the (frame, target) cases where exactly one chain succeeded say anything about
    which is better: a_only (A found it, B missed) and b_only. If the chains were
    equally good, each such case would be a coin toss, so b_only - a_only would
    scatter by about sqrt(a_only + b_only). A winner is declared only when the
    difference exceeds two of those standard deviations (about 95 % confidence)
    and is at least 2 cases - 1 of 33 is not evidence.
    """
    if not paired or not paired.get("n_scored"):
        return None
    a_only, b_only = paired["discordant"]
    d = b_only - a_only
    if abs(d) < 2 or abs(d) <= 2.0 * math.sqrt(a_only + b_only):
        return None
    return "b" if d > 0 else "a"


def false_alarm_better(sa: dict, sb: dict) -> str | None:
    """'a', 'b' or None: is the difference in false-alarm *counts* more than chance?

    False alarms are rare, independent events, so their count over a run follows a
    Poisson law: a count n scatters by about sqrt(n). Two chains with equal false-alarm
    rates would give counts nA, nB whose difference scatters by sqrt(nA + nB). A
    winner is declared only when |nA - nB| >= 2 and exceeds two of those standard
    deviations: one false alarm in 3 frames versus none is not evidence.
    """
    fa, fb = _num(sa.get("false_per_frame")), _num(sb.get("false_per_frame"))
    na_f, nb_f = _num(sa.get("n_frames")), _num(sb.get("n_frames"))
    if not all(math.isfinite(v) for v in (fa, fb, na_f, nb_f)):
        return better("false_per_frame", fa, fb)
    na, nb = round(fa * na_f), round(fb * nb_f)
    if abs(na - nb) < 2 or abs(na - nb) <= 2.0 * math.sqrt(na + nb):
        return None
    return "a" if na < nb else "b"


def _winners(sa: dict, sb: dict, paired: dict | None = None) -> dict:
    """Winner ('a'/'b'/None) per summary row. With ``paired`` (from :func:`paired_errors`):
    pd uses McNemar significance, and when the chains found different targets the
    error rows are judged on the targets both found (like for like)."""
    out = {}
    use = bool(paired and paired.get("n_scored"))
    differ = use and paired["hits"][0] != paired["hits"][1]
    for k in _rows_for(sa, sb):
        if use and k == "pd":
            out[k] = pd_better(paired)
        elif k == "false_per_frame" and has_truth(sa) and has_truth(sb):
            out[k] = false_alarm_better(sa, sb)
        elif differ and k in ("range_rmse", "velocity_rmse", "angle_rmse"):
            a, b = paired.get(k, (math.nan, math.nan)) if paired.get("n_pairs") else (math.nan, math.nan)
            out[k] = better(k, a, b, _bin(k, sa, sb))
        else:
            out[k] = better(k, sa.get(k), sb.get(k), _bin(k, sa, sb))
    return out


def paired_text(paired: dict | None) -> str:
    """One line for the GUI / batch output describing :func:`paired_errors`."""
    if not paired or not paired.get("n_pairs"):
        return ""
    parts = []
    for k, unit in (("range_rmse", "m"), ("velocity_rmse", "m/s"), ("angle_rmse", "deg")):
        a, b = paired[k]
        parts.append(f"{k.split('_')[0]} A {fmt(k, a)} / B {fmt(k, b)} {unit}")
    return (
        f"Like-for-like errors on the {paired['n_pairs']} (frame, target) pairs both chains found: "
        + "; ".join(parts)
        + "."
    )


def regression_check(
    sa: dict,
    sb: dict,
    max_regression: float = 0.05,
    fa_margin: float = 0.1,
    max_slowdown: float | None = None,
    paired: dict | None = None,
) -> GateResult:
    """Is chain B worse than chain A by more than the allowed margin? (for CI)

    Physics of the margins (from first principles):

    * ``pd`` (fraction of targets found): fail if B finds a smaller fraction than
      A by more than ``max_regression`` *relative* (5 % of A's pd by default).
    * ``false_per_frame``: false alarms are rare random events, so a few frames
      can show 0 vs 0.2 just by chance. Fail only if B exceeds
      ``A * (1 + max_regression) + fa_margin`` (``fa_margin`` false alarms per frame).
    * range / velocity / angle RMSE: fail if B's error is larger than A's by more than
      ``max_regression`` relative **and** by more than :data:`BIN_FRACTION` of a
      resolution bin (differences far below a bin are measurement noise).
    * run time: only checked when ``max_slowdown`` is given (timing depends on what else
      the computer is doing, so it is off by default).

    If ``paired`` (from :func:`paired_errors`) is given and has common pairs, the
    error rows compare A and B on the targets **both** found (like for like), so a
    chain is not punished for also detecting harder, weaker targets.

    Without ground truth (a recording) the check is ``skipped``: detection counts
    alone cannot say which chain is better.
    """
    if not (has_truth(sa) and has_truth(sb)):
        return GateResult("skipped", ["quality gate skipped: " + NO_TRUTH_TEXT.split(":", 1)[1].strip()], [])
    lines, fails = [], []
    m = float(max_regression)
    use_pairs = bool(paired and paired.get("n_pairs"))
    for k in GATE_ROWS:
        a, b = _num(sa.get(k)), _num(sb.get(k))
        note = ""
        if use_pairs and k in paired and all(math.isfinite(_num(x)) for x in paired[k]):
            a, b = (_num(x) for x in paired[k])
            note = f" [same {paired['n_pairs']} target-frames]"
        if not (math.isfinite(a) and math.isfinite(b)):
            if math.isfinite(a) and not math.isfinite(b) and k == "pd":
                fails.append(k)
                lines.append(f"FAIL {k}: B produced no value (A {fmt(k, a)})")
            elif math.isfinite(a) and not math.isfinite(b):
                lines.append(f"  -- {k}: B matched nothing, error undefined (see pd)")
            continue
        if k == "pd":
            limit = a * (1 - m)
            bad = b < limit - 1e-12
            rule = f"B >= {limit:.3f}"
        elif k == "false_per_frame":
            limit = a * (1 + m) + fa_margin
            bad = b > limit + 1e-12
            rule = f"B <= {limit:.3g}"
        else:
            bs = _bin(k, sa, sb) or 0.0
            limit = max(a * (1 + m), a + BIN_FRACTION * bs)
            bad = b > limit + 1e-12
            rule = f"B <= {limit:.3g}"
        unit = f" {UNITS[k]}" if UNITS[k] else ""
        lines.append(
            f"{'FAIL' if bad else 'ok  '} {k}: A {fmt(k, a)}{unit}, B {fmt(k, b)}{unit} (allowed: {rule}){note}"
        )
        if bad:
            fails.append(k)
    if max_slowdown is not None:
        a, b = _num(sa.get("mean_ms")), _num(sb.get("mean_ms"))
        if math.isfinite(a) and math.isfinite(b):
            limit = a * (1 + float(max_slowdown))
            bad = b > limit
            lines.append(f"{'FAIL' if bad else 'ok  '} mean_ms: A {a:.3g} ms, B {b:.3g} ms (allowed: B <= {limit:.3g})")
            if bad:
                fails.append("mean_ms")
    return GateResult("fail" if fails else "pass", lines, fails)


# --------------------------------------------------------------------------
# frame helpers for the views (GUI-free so they can be tested)
# --------------------------------------------------------------------------


def truth_points(truth) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(range, velocity, x, y) arrays for a list of truth targets (may be None/empty)."""
    if not truth:
        z = np.zeros(0)
        return z, z, z, z
    r = np.array([float(t.range) for t in truth])
    v = np.array([float(t.velocity) for t in truth])
    az = np.radians([float(getattr(t, "angle_deg", 0.0)) for t in truth])
    el = np.radians([float(getattr(t, "elevation_deg", 0.0)) for t in truth])
    return r, v, r * np.cos(el) * np.sin(az), r * np.cos(el) * np.cos(az)


def detection_points(dets) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(range, velocity, x, y) arrays for a list of :class:`~radarbench.detection.Detection`."""
    if not dets:
        z = np.zeros(0)
        return z, z, z, z
    r = np.array([d.range for d in dets], dtype=float)
    v = np.array([d.velocity for d in dets], dtype=float)
    x = np.array([d.x for d in dets], dtype=float)
    y = np.array([d.y for d in dets], dtype=float)
    return r, v, x, y


def cfar_cut(frame, range_bin: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(velocity axis, power dB, threshold dB) at one range bin of a FrameResult.

    The threshold is NaN where a plugin returned only a mask (no threshold to show).
    """
    p = np.asarray(frame.power)
    rb = int(np.clip(range_bin, 0, p.shape[1] - 1))
    pw = 10 * np.log10(np.maximum(p[:, rb], 1e-30))
    # Rows emptied by clutter removal sit hundreds of dB down and would squash the plot:
    # clip power and threshold at 40 dB below the median (typical noise) of this cut.
    floor = float(np.median(pw)) - 40.0
    pw = np.maximum(pw, floor)
    thr = getattr(frame, "threshold", None)
    if thr is None or np.shape(thr) != p.shape:
        th = np.full(p.shape[0], np.nan)
    else:
        t = np.asarray(thr, dtype=float)[:, rb]
        with np.errstate(divide="ignore", invalid="ignore"):
            th = np.where(np.isfinite(t) & (t > 0), np.maximum(10 * np.log10(np.maximum(t, 1e-30)), floor), np.nan)
    order = np.argsort(frame.velocity_axis)
    return np.asarray(frame.velocity_axis)[order], pw[order], th[order]


def rd_db(frame, dynamic_range_db: float = 60.0) -> np.ndarray:
    """Range-Doppler power in dB, clipped to ``dynamic_range_db`` below the peak, rows sorted by velocity."""
    p = 10 * np.log10(np.maximum(np.asarray(frame.power, dtype=float), 1e-30))
    order = np.argsort(frame.velocity_axis)
    p = p[order]
    return np.maximum(p, p.max() - dynamic_range_db)


def score_counts(score) -> tuple[int, int]:
    """(detections, false alarms) of one FrameScore (false = -1 when unknown, i.e. no truth)."""
    if score is None:
        return 0, -1
    nd = int(getattr(score, "n_detections", 0) or 0)
    nf = getattr(score, "n_false", None)
    try:
        nf = -1 if nf is None or (isinstance(nf, float) and math.isnan(nf)) else int(nf)
    except (TypeError, ValueError):
        nf = -1
    return nd, nf


# --------------------------------------------------------------------------
# running A and B
# --------------------------------------------------------------------------


def scenario_names() -> list[tuple[str, str]]:
    from ..bench import SCENARIOS

    return [(k, getattr(v, "description", "")) for k, v in SCENARIOS.items()]


def get_scenario(name: str, n_frames: int | None = None):
    """A scenario by name, optionally with a different number of frames."""
    from ..bench import SCENARIOS

    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}")
    sc = SCENARIOS[name]
    if n_frames:
        sc = sc.with_(n_frames=int(n_frames))
    return sc


def run_one(source, spec: ChainSpec, progress=None, stop=None, max_frames: int | None = None):
    """Run one chain with :func:`radarbench.bench.run_chain` (frames not kept: the caller streams them)."""
    from ..bench import run_chain

    return run_chain(
        source, spec.to_settings(source), max_frames=max_frames, keep_frames="none", progress=progress, stop=stop
    )


def run_batch(
    scenario: str | None,
    spec_a: ChainSpec,
    spec_b: ChainSpec,
    plugins: Iterable[str] = (),
    n_frames: int | None = None,
    plugin_dir: Path | None = None,
    out=print,
    source=None,
) -> dict:
    """Headless A/B comparison: load plugins, run both chains, print the table. Returns compare()'s dict.

    ``source`` (e.g. from :func:`make_device_source`) replaces the scenario for recordings.
    """
    from ..bench import compare

    pm = PluginManager(plugin_dir if plugin_dir is not None else default_plugin_dir(), plugins)
    for line in pm.reload():
        if "does not exist yet" in line and plugin_dir is None:
            continue
        out(line)
    if pm.errors and any(str(Path(p)) in pm.errors for p in plugins):
        raise RuntimeError("a plugin given with --plugin failed to load (see message above)")
    for spec in (spec_a, spec_b):
        for kind, name in custom_kinds(spec):
            names = [n for n, _ in available(kind)]
            if name not in names:
                raise ValueError(
                    f"no {kind} stage called {name!r}. Available {kind} stages: {', '.join(names)}. "
                    "If it comes from a plugin, pass the file with --plugin FILE (or put it in the "
                    "plugin folder) and check above that it loaded."
                )
    sc = source if source is not None else get_scenario(scenario, n_frames)
    out(
        f"{'source' if source is not None else 'scenario'}:{getattr(sc, 'name', scenario)} - "
        f"{getattr(sc, 'description', '')}"
    )
    out(f"A (baseline):  {spec_a.label()}")
    out(f"B (candidate): {spec_b.label()}")
    try:
        if getattr(sc, "is_map_source", False):
            out("(pre-processed recording: only the stages after the device's own processing run)")
            res = run_map_compare(sc, spec_a, spec_b)
        else:
            period = float(getattr(sc, "frame_period", 0.0) or 0.0) or 0.1
            trk = (
                ChainTracker(spec_a.association, spec_a.motion, tracker=spec_a.tracker),
                ChainTracker(spec_b.association, spec_b.motion, tracker=spec_b.tracker),
            )

            dwell = float(getattr(getattr(sc, "waveform", None), "dwell_time", 0.0) or 0.0)
            targets = getattr(sc, "targets", None)

            def _track(i, n, frs, scores, truth):
                tc = i * period + dwell / 2  # truth is taken at mid-dwell
                tv = truth_with_velocity(truth, targets, tc) if truth is not None else None
                for ct, fr in zip(trk, frs):
                    ct.step(fr.detections, tc, tv)

            res = compare(
                sc,
                spec_a.to_settings(sc),
                spec_b.to_settings(sc),
                keep_frames="none",
                max_frames=n_frames if source is not None else None,
                progress=_track,
            )
            res["tracking"] = (
                tracking_summary(res["a"], trk[0].summary()),
                tracking_summary(res["b"], trk[1].summary()),
            )
    except Exception as exc:
        kinds = custom_kinds(spec_a) + custom_kinds(spec_b)
        if not kinds:
            raise
        raise PluginRunError(
            "a chain raised an error while processing (plugin stages in use: "
            + ", ".join(f"{k}={n}" for k, n in kinds)
            + ")\n"
            + explain_error(exc, pm.files(), kinds[0][0] if len(kinds) == 1 else None)
        ) from exc
    runs = res.get("runs") or []
    paired = paired_errors(runs[0].scores, runs[1].scores) if len(runs) == 2 else None
    res["paired"] = paired
    out("")
    out(format_table(res["a"], res["b"], paired=paired))
    pa, pb = res["a"].get("pd_per_target") or {}, res["b"].get("pd_per_target") or {}
    if pa or pb:
        out("")
        out("pd per target (fraction of frames in which it was found):")
        for label in sorted(set(pa) | set(pb), key=str):
            out(f"  {str(label):<24s} A {fmt('pd', pa.get(label))}   B {fmt('pd', pb.get(label))}")
    if res.get("tracking") and all(res["tracking"]):
        out("")
        out(format_track_table(*res["tracking"]))
    out("")
    out(verdict(res["a"], res["b"], paired))
    va = getattr(getattr(sc, "waveform", None), "velocity_axis", None)
    try:
        note = ambiguity_note(va()) if callable(va) else None
    except Exception:
        note = None
    if note:
        out("")
        out("NOTE: " + note)
        out(
            "  why: the radar looks once every T seconds and reads speed from how far the echo phase turns "
            "between looks; a turn of more than half a circle cannot be told from a smaller turn the other way, "
            "so speeds beyond wavelength / (4T) wrap around."
        )
    return res


# --------------------------------------------------------------------------
# SAR imaging A/B (radarbench.sar)
# --------------------------------------------------------------------------
#
# First principles: a small antenna cannot separate two objects at the same range.
# SAR moves the radar along a line (a rail) and combines the echoes from every
# position, so the image is as sharp as an antenna as long as the rail:
# cross-range resolution ~ wavelength * range / (2 * rail length). Range
# resolution is still c / (2 * bandwidth). A/B here compares two ways of
# *forming the image* (method, window, upsampling, autofocus) on the same raw data.
# A SAR image is of a stationary scene: it does not measure velocity (an object
# that moves shows up displaced in cross-range instead), so there is no velocity row.

SAR_ROWS = (
    "n_found",
    "range_error_m",
    "cross_range_error_m",
    "range_res_m",
    "cross_range_res_m",
    "pslr_db",
    "islr_db",
    "ms",
)
SAR_HIGHER_IS_BETTER = {
    "n_found": True,
    "range_error_m": False,
    "cross_range_error_m": False,
    "range_res_m": False,
    "cross_range_res_m": False,
    "pslr_db": False,
    "islr_db": False,
    "ms": False,
}
SAR_UNITS = {
    "n_found": "",
    "range_error_m": "m",
    "cross_range_error_m": "m",
    "range_res_m": "m",
    "cross_range_res_m": "m",
    "pslr_db": "dB",
    "islr_db": "dB",
    "ms": "ms",
}
SAR_TRUTH_ROWS = (
    "n_found",
    "range_error_m",
    "cross_range_error_m",
    "range_res_m",
    "cross_range_res_m",
    "pslr_db",
    "islr_db",
)
SAR_HELP = {
    "n_found": "Point targets whose image peak lies within about 2 resolution cells of the truth (higher is better).",
    "range_error_m": "RMS distance between each target's image peak and its true position, along range (lower is better).",
    "cross_range_error_m": "RMS peak-position error along the rail direction (cross-range).",
    "range_res_m": "Measured -3 dB width of a target's peak along range. Theory: about c / (2 x bandwidth), "
    "widened by the window. Smaller = two nearby objects can be told apart.",
    "cross_range_res_m": "Measured -3 dB width along cross-range. Theory: wavelength x range / (2 x rail length).",
    "pslr_db": "Peak sidelobe ratio: the strongest sidelobe relative to the peak. -13.3 dB for no window (sinc); "
    "a Hann window lowers it to about -31 dB but widens the peak. More negative = a strong target hides "
    "fewer weak neighbours. This row is the WORST of the range and cross-range cuts, so a range window "
    "alone does not lower it while the cross-range sidelobes (no taper along the rail) stay at -13 dB.",
    "islr_db": "Integrated sidelobe ratio: all sidelobe energy relative to the main lobe (more negative is better).",
    "ms": "Time to form the image, in milliseconds.",
}


@dataclass
class SARSpec:
    """How one chain forms its SAR image."""

    method: str = "backprojection"  # registry kind "sar_image" (or radarbench.sar.IMAGE_FORMERS)
    window: str = "hann"  # range window (taper before the range FFT)
    upsample: int = 8  # zero-padding factor of the range FFT (finer interpolation grid)
    autofocus: bool = False
    aperture_window: str = "rect"  # taper along the rail (cross-range); "rect" = none

    def label(self) -> str:
        return (
            f"sar_image={self.method}, window={self.window}, aperture_window={self.aperture_window}, "
            f"upsample={self.upsample}, autofocus={'on' if self.autofocus else 'off'}"
        )

    @property
    def aperture(self):
        """The value radarbench.sar expects: None for no taper."""
        return None if self.aperture_window in ("rect", "none", "", None) else self.aperture_window


def parse_sar_arg(text: str | None, base: SARSpec | None = None) -> SARSpec:
    """``"sar_image=omega_k,window=rect,upsample=4,autofocus=on"`` -> :class:`SARSpec`."""
    spec = replace(base) if base is not None else SARSpec()
    for part in filter(None, (q.strip() for q in (text or "").split(","))):
        if "=" not in part:
            raise ValueError(f"expected key=value, got {part!r}")
        k, v = (x.strip() for x in part.split("=", 1))
        if k in ("sar_image", "method", "sar"):
            spec.method = v
        elif k == "window":
            spec.window = v
        elif k in ("aperture_window", "aperture"):
            spec.aperture_window = v
        elif k == "upsample":
            spec.upsample = int(v)
        elif k == "autofocus":
            spec.autofocus = v.lower() in ("1", "on", "true", "yes")
        else:
            raise ValueError(
                f"unknown SAR key {k!r}; valid keys: sar_image, window, aperture_window, upsample, autofocus"
            )
    if spec.upsample < 1:
        raise ValueError("upsample must be >= 1")
    return spec


def sar_methods() -> list[tuple[str, str]]:
    """``[(name, description)]`` of the SAR image formers (registry kind ``sar_image``)."""
    try:
        from .. import registry

        got = list(registry.available("sar_image"))
        if got:
            return got
    except Exception:
        pass
    try:
        from .. import sar

        return [(n, (getattr(f, "__doc__", "") or "").strip().split("\n")[0]) for n, f in sar.IMAGE_FORMERS.items()]
    except Exception:
        return []


def sar_scene_names() -> list[tuple[str, str]]:
    from .. import sar

    out = []
    for name, make in sar.SAR_SCENES.items():
        doc = (getattr(make, "__doc__", "") or "").strip().split("\n")[0]
        out.append((name, doc))
    return out


def get_sar_scene(name: str):
    from .. import sar

    if name not in sar.SAR_SCENES:
        raise KeyError(f"unknown SAR scene {name!r}; choose from {sorted(sar.SAR_SCENES)}")
    return sar.SAR_SCENES[name]()


def _resolve_sar(method: str):
    from .. import sar

    try:
        from .. import registry

        return registry.get("sar_image", method)
    except Exception:
        if method in sar.IMAGE_FORMERS:
            return sar.IMAGE_FORMERS[method]
    names = [n for n, _ in sar_methods()]
    raise ValueError(
        f"no sar_image stage called {method!r}. Available: {', '.join(names)}. If it comes from a "
        "plugin, load the file (--plugin FILE) and check that it loaded."
    )


def form_sar_image(scene, spec: SARSpec):
    """``(complex image, milliseconds)`` for one chain. Plugins get the same ``(raw, ctx)`` call."""
    import time

    from .. import sar

    fn = _resolve_sar(spec.method)
    t0 = time.perf_counter()
    if spec.method in getattr(sar, "IMAGE_FORMERS", {}) and fn is sar.IMAGE_FORMERS.get(spec.method):
        img = sar.form_image(
            scene,
            method=spec.method,
            window=spec.window,
            upsample=spec.upsample,
            autofocus=spec.autofocus,
            aperture_window=spec.aperture,
        )
    else:
        img = fn(scene.raw, scene.context(spec.window, spec.upsample, spec.aperture))
        img = np.asarray(img)
        want = (len(scene.y_grid), len(scene.x_grid))
        if img.shape != want:
            raise ValueError(
                f"sar_image stage {spec.method!r} must return a complex image shaped "
                f"(len(y_grid), len(x_grid)) = {want}; got shape {img.shape}"
            )
    return img, 1e3 * (time.perf_counter() - t0)


def sar_metrics(scene, img, spec: SARSpec, ms: float) -> dict:
    """Point-target quality of one image (or only timing when the scene has no truth)."""
    from .. import sar

    out = {k: math.nan for k in SAR_ROWS}
    out.update(ms=float(ms), has_truth=bool(scene.truth))
    if scene.truth:
        win = None if spec.window == "rect" else spec.window
        try:
            m = sar.point_target_metrics(
                img,
                scene.x_grid,
                scene.y_grid,
                scene.truth,
                scene.wf,
                scene.aperture_m,
                window=win if win is not None else "rect",
                aperture_window=spec.aperture,
            )
        except TypeError:  # older signature without window=
            m = sar.point_target_metrics(img, scene.x_grid, scene.y_grid, scene.truth, scene.wf, scene.aperture_m)
        out.update({k: float(v) for k, v in m.items() if isinstance(v, (int, float, np.floating, np.integer))})
    return out


def run_sar_compare(scene, spec_a: SARSpec, spec_b: SARSpec, progress=None) -> dict:
    """Form the image of ``scene`` with chain A and chain B (same raw data) and score both.

    ``progress(chain, image, metrics)`` is called after each chain. Returns
    ``{"a": metrics, "b": metrics, "img_a": ..., "img_b": ...}``.
    """
    res = {}
    for key, spec in (("a", spec_a), ("b", spec_b)):
        img, ms = form_sar_image(scene, spec)
        m = sar_metrics(scene, img, spec, ms)
        res[key], res["img_" + key] = m, img
        if progress is not None:
            progress(key.upper(), img, m)
    return res


def sar_better(key: str, a, b, res_scale: float | None = None) -> str | None:
    """Winner of one SAR row; differences that are noise are ties.

    Errors and widths must differ by >5 % and by more than 1/20 of the theoretical
    resolution (a peak position or width cannot be read finer than that); sidelobe
    ratios by more than 1 dB; time by more than 20 %; n_found by any amount.
    """
    hib = SAR_HIGHER_IS_BETTER.get(key)
    a, b = _num(a), _num(b)
    if hib is None or math.isnan(a) or math.isnan(b):
        return None
    if key in ("pslr_db", "islr_db"):
        tol = 1.0
    elif key == "ms":
        tol = 0.20 * max(abs(a), abs(b))
    elif key == "n_found":
        tol = 0.5
    else:
        tol = 0.05 * max(abs(a), abs(b))
        if res_scale and math.isfinite(res_scale):
            tol = max(tol, BIN_FRACTION * res_scale)
    if abs(a - b) <= max(tol, 1e-12):
        return None
    return ("a" if a > b else "b") if hib else ("a" if a < b else "b")


def _sar_scale(key: str, sa: dict, sb: dict) -> float | None:
    k = "range_res_theory_m" if key.startswith("range") else "cross_range_res_theory_m"
    vals = [_num(s.get(k)) for s in (sa, sb)]
    vals = [v for v in vals if math.isfinite(v)]
    return max(vals) if vals else None


def sar_rows(sa: dict, sb: dict) -> list[tuple[str, str, str, str]]:
    """``[(label, A text, B text, winner)]`` for the SAR metrics table (n/a without truth)."""
    out = []
    truth = (sa or {}).get("has_truth") or (sb or {}).get("has_truth")
    for k in SAR_ROWS:
        a, b = (sa or {}).get(k), (sb or {}).get(k)
        if not truth and k in SAR_TRUTH_ROWS:
            a = b = math.nan
        w = sar_better(k, a, b, _sar_scale(k, sa or {}, sb or {}))
        unit = f" [{SAR_UNITS[k]}]" if SAR_UNITS[k] else ""
        fa = "n/a" if not math.isfinite(_num(a)) else (str(int(a)) if k == "n_found" else f"{_num(a):.3g}")
        fb = "n/a" if not math.isfinite(_num(b)) else (str(int(b)) if k == "n_found" else f"{_num(b):.3g}")
        out.append((k + unit, fa, fb, (w or "").upper()))
    return out


def format_sar_table(sa: dict, sb: dict) -> str:
    rows = sar_rows(sa, sb)
    th = []
    for k, lab in (("range_res_theory_m", "range"), ("cross_range_res_theory_m", "cross-range")):
        va, vb = _num((sa or {}).get(k)), _num((sb or {}).get(k))
        if math.isfinite(va) or math.isfinite(vb):
            th.append(f"{lab} A {va:.3g} m / B {vb:.3g} m")
    w0 = max(len(r[0]) for r in rows)
    lines = [
        f"{'metric':<{w0}}  {'A (baseline)':>14}  {'B (candidate)':>14}  better",
        f"{'-' * w0}  {'-' * 14}  {'-' * 14}  ------",
    ]
    lines += [f"{n:<{w0}}  {a:>14}  {b:>14}  {w}" for n, a, b, w in rows]
    if th:
        lines.append(f"theoretical -3 dB resolution for each chain's window: {'; '.join(th)}")
    return "\n".join(lines)


def sar_verdict(sa: dict, sb: dict) -> str:
    wins = {"a": [], "b": []}
    truth = (sa or {}).get("has_truth") or (sb or {}).get("has_truth")
    for name, a, b, w in sar_rows(sa, sb):
        if w:
            wins[w.lower()].append(name.split(" [")[0])
    if not wins["a"] and not wins["b"]:
        text = "A and B formed equally good images on this data."
    else:
        text = (
            "; ".join(
                f"{nm} is better on {', '.join(wins[s])}"
                for s, nm in (("b", "B (candidate)"), ("a", "A (baseline)"))
                if wins[s]
            )
            + "."
        )
    if not truth:
        text += (
            " No truth available: this is a recording, so nobody knows where the real reflectors were; "
            "resolution, sidelobes and position errors cannot be measured, only time is compared. Judge "
            "the images by eye, or use a simulated SAR scene."
        )
    text += " (A SAR image is of a stationary scene: velocity is not measured.)"
    return text


def sar_regression_check(
    sa: dict, sb: dict, max_regression: float = 0.05, max_slowdown: float | None = None, db_margin: float = 1.0
) -> GateResult:
    """CI gate for SAR: B fails if it finds fewer targets, places them worse, blurs them more,
    or has sidelobes more than ``db_margin`` dB higher than A. Skipped without truth."""
    if not (sa.get("has_truth") and sb.get("has_truth")):
        return GateResult("skipped", ["quality gate skipped: no truth (a recording); only time can be compared"], [])
    lines, fails = [], []
    m = float(max_regression)
    for k in SAR_TRUTH_ROWS:
        a, b = _num(sa.get(k)), _num(sb.get(k))
        if not (math.isfinite(a) and math.isfinite(b)):
            continue
        if k == "n_found":
            bad, rule = b < a, f"B >= {int(a)}"
        elif k in ("pslr_db", "islr_db"):
            bad, rule = b > a + db_margin, f"B <= {a + db_margin:.3g} dB"
        else:
            sc = _sar_scale(k, sa, sb) or 0.0
            limit = max(a * (1 + m), a + BIN_FRACTION * sc)
            bad, rule = b > limit, f"B <= {limit:.3g} m"
        lines.append(f"{'FAIL' if bad else 'ok  '} {k}: A {a:.4g}, B {b:.4g} (allowed: {rule})")
        if bad:
            fails.append(k)
    if max_slowdown is not None:
        a, b = _num(sa.get("ms")), _num(sb.get("ms"))
        bad = b > a * (1 + max_slowdown)
        lines.append(f"{'FAIL' if bad else 'ok  '} ms: A {a:.3g}, B {b:.3g}")
        if bad:
            fails.append("ms")
    return GateResult("fail" if fails else "pass", lines, fails)


def sar_cut(img, x_grid, y_grid, x0: float, y0: float, dynamic_range_db: float = 50.0):
    """Cross-range and range cuts (dB re the image peak) through the pixel nearest (x0, y0).

    Returns ``(x, cross_cut_db, y, range_cut_db)``. Each image is referenced to its own
    peak, so two image formers with different amplitude scales compare fairly.
    """
    a = np.abs(np.asarray(img))
    peak = max(float(a.max()), 1e-30)
    db = 20 * np.log10(np.maximum(a / peak, 1e-30))
    db = np.maximum(db, -dynamic_range_db)
    ix = int(np.argmin(np.abs(np.asarray(x_grid) - x0)))
    iy = int(np.argmin(np.abs(np.asarray(y_grid) - y0)))
    # follow the local peak (the target may sit a pixel off its true position)
    y_lo, y_hi = max(iy - 2, 0), min(iy + 3, a.shape[0])
    x_lo, x_hi = max(ix - 2, 0), min(ix + 3, a.shape[1])
    sub = a[y_lo:y_hi, x_lo:x_hi]
    dy, dx = np.unravel_index(np.argmax(sub), sub.shape)
    iy, ix = y_lo + dy, x_lo + dx
    return np.asarray(x_grid), db[iy, :], np.asarray(y_grid), db[:, ix]


# --------------------------------------------------------------------------
# velocity ambiguity (aliasing) warning
# --------------------------------------------------------------------------

LOW_UNAMBIGUOUS_SPEED = 3.0  # m/s: below this, ordinary walkers / cyclists can exceed the limit


def unambiguous_speed(velocity_axis) -> float:
    """Largest speed (m/s) the Doppler axis can show without wrapping: about wavelength / (4 T).

    The axis of an N-point Doppler FFT spans exactly one ambiguity interval, from -v_max to
    +v_max (minus one bin), so v_max = (span + one bin) / 2.
    """
    va = np.sort(np.asarray(velocity_axis, float))
    if len(va) < 2:
        return math.nan
    dv = float(np.median(np.diff(va)))
    return (float(va[-1] - va[0]) + dv) / 2.0


def wrap_speed(v: float, v_max: float) -> float:
    """Where a true radial speed ``v`` appears on an axis that wraps at +-``v_max``."""
    return (v + v_max) % (2 * v_max) - v_max


AMBIGUITY_HELP = (
    "Why speeds can wrap around (aliasing), from first principles:\n"
    "The radar measures speed from how much the echo's phase turns between two looks spaced T seconds apart: "
    "phase step = 4*pi*v*T / wavelength. A phase can only be told apart within one turn (-pi to +pi), so the "
    "largest speed that can be measured without confusion is v_max = wavelength / (4T). A target faster than "
    "that turns the phase by more than half a circle and looks like a slower one: its reading 'wraps around' to "
    "the other side of the axis, like a wagon wheel in a film that seems to spin backwards.\n"
    "Example: coffee-can ranging mode makes one look per 40 ms ramp, wavelength 12.2 cm, so v_max = "
    "0.122 / (4 x 0.04) = 0.77 m/s; a person walking at 2 m/s shows as 2 - 1.53 = +0.47 m/s.\n"
    "To measure faster targets: look more often (shorter T), or use a mode built for speed (e.g. the "
    "coffee-can radar's Doppler mode)."
)


def ambiguity_note(velocity_axis, detections=None, threshold: float = LOW_UNAMBIGUOUS_SPEED) -> str | None:
    """Plain-language warning when the radar's unambiguous speed is low, or a detection sits near the
    edge of the Doppler axis (where wrapped, faster targets land). None when there is nothing to say."""
    v_max = unambiguous_speed(velocity_axis)
    if not math.isfinite(v_max) or v_max <= 0:
        return None
    near_edge = [d for d in (detections or []) if abs(getattr(d, "velocity", 0.0)) > 0.8 * v_max]
    if v_max >= threshold and not near_edge:
        return None
    text = (
        f"Speed limit: this radar can only measure speeds up to +-{v_max:.2f} m/s (= wavelength / 4T). "
        f"Faster targets wrap around"
    )
    if v_max < threshold:
        text += f" - e.g. 2 m/s would read {wrap_speed(2.0, v_max):+.2f} m/s"
    text += "."
    if near_edge:
        text += f" {len(near_edge)} detection(s) sit near the edge of the axis and may be faster targets, wrapped."
    return text


# --------------------------------------------------------------------------
# tracking: follow each chain's detections over time and score the tracks
# --------------------------------------------------------------------------
#
# First principles: detections are snapshots, one frame at a time. A tracker links
# them into objects that persist (tracks), predicting where each object should be
# next from its velocity and accepting the detection that fits. A track is
# "confirmed" once it has been seen M times in N frames (so one noise spike does not
# become an object), and dropped after several misses. Better detections (B vs A)
# should give cleaner tracks: fewer false tracks, fewer identity mix-ups, smaller
# position AND velocity errors.

TRACK_ROWS = (
    "ospa",
    "gospa",
    "id_switches",
    "fragmentations",
    "track_purity",
    "false_tracks_per_frame",
    "mean_time_to_confirm",
    "position_rmse",
    "radial_velocity_rmse",
    "velocity_rmse_2d",
)
TRACK_UNITS = {
    "ospa": "m",
    "gospa": "m",
    "id_switches": "",
    "fragmentations": "",
    "track_purity": "",
    "false_tracks_per_frame": "",
    "mean_time_to_confirm": "s",
    "position_rmse": "m",
    "radial_velocity_rmse": "m/s",
    "velocity_rmse_2d": "m/s",
}
TRACK_HIGHER_IS_BETTER = {k: (k == "track_purity") for k in TRACK_ROWS}
TRACK_HELP = {
    "ospa": "OSPA (m): the typical mismatch between the set of tracks and the set of true objects, with a fixed "
    "penalty c for every missing or extra object, averaged per object. 0 = perfect.",
    "gospa": "GOSPA (m): like OSPA but summed instead of averaged, so it splits into localisation error, missed "
    "objects and false tracks. 0 = perfect.",
    "id_switches": "ID switches: a true object is suddenly followed by a different track number than before (the "
    "tracker mixed two objects up). 0 = perfect.",
    "fragmentations": "Fragmentations: an object's track stopped and later resumed (it was lost for a while). "
    "0 = perfect.",
    "track_purity": "Track purity: the share of a track's life spent on one and the same object. 1 = perfect "
    "(higher is better).",
    "false_tracks_per_frame": "False tracks per frame: confirmed tracks that sit on nothing real.",
    "mean_time_to_confirm": "Time to confirm (s): how long after an object appears its track is confirmed. The "
    "M-of-N rule (seen M times in N frames) makes this at least (M-1) frame periods: the "
    "price of not believing a single noise spike.",
    "position_rmse": "Track position RMSE (m): typical distance between a track and its true object.",
    "radial_velocity_rmse": "Track radial-velocity RMSE (m/s): error of the speed towards/away from the radar. "
    "Shown next to position: a track can sit on the right spot with the wrong velocity.",
    "velocity_rmse_2d": "Track 2-D velocity RMSE (m/s): error of the full velocity vector (needs truth that knows "
    "the direction of motion; n/a otherwise).",
}
TRACKER_HELP = {
    "tracker": (
        "Tracker - which tracker follows the detections.\n\n"
        "- gnn (default): the global nearest neighbour tracker ported from the Stone Soup tracking "
        "framework. Keeps hold of more objects, people especially, but makes more false tracks.\n"
        "- radarbench: RadarBench's own tracker (beta). Fewer false tracks and duplicates, loses more "
        "people. The association and motion settings below apply to it only."
    ),
    "association": (
        "Association - which detection belongs to which track, each frame.\n\n"
        "- gnn (global nearest neighbour): the single best one-to-one assignment over all tracks; "
        "fast and usually right when objects are apart.\n"
        "- jpda (joint probabilistic): when several detections could fit, the track takes a "
        "probability-weighted average instead of betting on one; better in crowds and clutter.\n"
        "- nn (nearest neighbour): each track greedily grabs its closest detection; simplest, "
        "mixes objects up most."
    ),
    "motion": (
        "Motion model - how a track predicts where its object will be next frame.\n\n"
        "- cv: constant velocity (straight lines); good for cars on a road.\n"
        "- ct: constant turn rate; follows curves.\n"
        "- imm: runs several models at once and weights them by how well each explains the data; handles "
        "objects that sometimes go straight and sometimes turn.\n"
        "- adaptive: also runs several models, including a very smooth one, so a steady but noisy "
        "target's speed is averaged over several frames (more accurate than one measurement). Trade-off: "
        "it reacts a frame or two late when an object suddenly speeds up or turns."
    ),
}


class ChainTracker:
    """A tracker plus a scorer for one chain. ``step`` once per frame; ``summary`` at the end."""

    def __init__(
        self, association: str = "gnn", motion: str = "cv", frame_period: float | None = None, tracker: str = "gnn"
    ):
        from ..tracking import TrackScorer
        from ..tracking_gnn import make_tracker

        self.kind = {"classic": "radarbench"}.get(tracker, tracker)
        self.tracker = (
            make_tracker("radarbench", association=association, motion=motion)
            if self.kind == "radarbench"
            else make_tracker("gnn")
        )
        self.scorer = TrackScorer()
        self.frame_period = frame_period
        self.scored = False
        self._trails: dict = {}

    def step(self, detections, t: float, truth=None) -> list[dict]:
        """Update with this frame's detections; returns drawable snapshots of the tracks (all statuses)."""
        if self.kind == "gnn":  # the GNN port reports confirmed tracks only; keep their trails here
            confirmed = self.tracker.update(list(detections or []), float(t))
            if truth is not None:
                self.scorer.add(float(t), confirmed, list(truth))
                self.scored = True
            alive = {tr.id for tr in confirmed}
            self._trails = {k: v for k, v in self._trails.items() if k in alive}
            out = []
            for tr in confirmed:
                hist = self._trails.setdefault(tr.id, [])
                snap = track_snapshot(tr)
                hist.append((float(t), np.asarray(tr.state, float)))
                del hist[:-20]
                snap["trail"] = np.array([h[1][:2] for h in hist]) if hist else np.zeros((0, 2))
                out.append(snap)
            return out
        tracks = self.tracker.update(list(detections or []), float(t))
        confirmed = [tr for tr in self.tracker.tracks if tr.confirmed and tr.status != "deleted"]
        if truth is not None:
            self.scorer.add(float(t), confirmed, list(truth))
            self.scored = True
        return (
            [track_snapshot(tr) for tr in self.tracker.tracks if tr.status != "deleted"] if tracks is not None else []
        )

    def summary(self) -> dict:
        if not self.scored:
            return {}
        out = self.scorer.summary()
        # per (frame number, true object) errors, for like-for-like A/B comparison (paired_track_errors)
        out["_pairs"] = {
            (k, p["truth"]): (
                p.get("position_error", math.nan),
                p.get("radial_velocity_error", math.nan),
                p.get("velocity_error_2d", math.nan),
            )
            for k, rec in enumerate(self.scorer.frames)
            for p in rec["pairs"]
        }
        return out


def track_snapshot(tr, trail: int = 20) -> dict:
    """A frozen copy of what the top-down view draws (tracks keep changing after this frame)."""
    st = np.asarray(tr.state, float)
    hist = [np.asarray(h[1], float)[:2] for h in (getattr(tr, "history", None) or [])[-trail:]]
    cov = np.asarray(tr.cov, float)[:2, :2] if getattr(tr, "cov", None) is not None and np.size(tr.cov) >= 4 else None
    return {
        "id": int(tr.id),
        "x": float(st[0]) if st.size > 0 else math.nan,
        "y": float(st[1]) if st.size > 1 else math.nan,
        "vx": float(st[2]) if st.size > 2 else math.nan,
        "vy": float(st[3]) if st.size > 3 else math.nan,
        "confirmed": bool(tr.confirmed),
        "kind": getattr(tr, "kind", "xy"),
        "trail": np.array(hist) if hist else np.zeros((0, 2)),
        "cov": cov,
    }


def ellipse_points(cx: float, cy: float, cov, n_sigma: float = 2.0, n: int = 40) -> np.ndarray:
    """Points of the n-sigma ellipse of a 2x2 covariance (eigen-decomposition: axes = sqrt(eigenvalues))."""
    if cov is None or not np.all(np.isfinite(cov)):
        return np.zeros((0, 2))
    w, v = np.linalg.eigh(np.asarray(cov, float))
    w = np.sqrt(np.maximum(w, 0.0)) * n_sigma
    a = np.linspace(0, 2 * np.pi, n)
    pts = (v @ (w[:, None] * np.vstack([np.cos(a), np.sin(a)]))).T
    return pts + np.array([cx, cy])


def tracking_summary(summary: dict, fallback: dict | None = None) -> dict:
    """Tracking metrics: bench's own (``summary["tracking"]``) when it has them, else Studio's."""
    t = (summary or {}).get("tracking")
    return dict(t) if t else dict(fallback or {})


def track_better(key: str, a, b) -> str | None:
    """Winner of one tracking row; small differences are noise (5 %; counts need a difference of 2)."""
    hib = TRACK_HIGHER_IS_BETTER.get(key)
    a, b = _num(a), _num(b)
    if hib is None or math.isnan(a) or math.isnan(b):
        return None
    if key in ("id_switches", "fragmentations"):
        tol = 1.5
    elif key == "track_purity":
        tol = 0.02
    else:
        tol = max(0.05 * max(abs(a), abs(b)), 1e-9)
    if abs(a - b) <= tol:
        return None
    return ("a" if a > b else "b") if hib else ("a" if a < b else "b")


def track_rows(ta: dict, tb: dict) -> list[tuple[str, str, str, str]]:
    """Rows of the tracking table. When the chains tracked different objects, the error rows'
    winner marks come from :func:`paired_track_errors` (like for like)."""
    out = []
    pt = paired_track_errors(ta, tb)
    differ = pt["n_pairs"] and (pt["n_a"] != pt["n_pairs"] or pt["n_b"] != pt["n_pairs"])
    for k in TRACK_ROWS:
        a, b = (ta or {}).get(k), (tb or {}).get(k)
        if differ and k in ("position_rmse", "radial_velocity_rmse", "velocity_rmse_2d"):
            w = track_better(k, *pt[k])
        else:
            w = track_better(k, a, b)
        unit = f" [{TRACK_UNITS[k]}]" if TRACK_UNITS[k] else ""
        f = lambda v, k=k: (
            "n/a"
            if not math.isfinite(_num(v))
            else (str(int(v)) if k in ("id_switches", "fragmentations") else f"{_num(v):.3g}")
        )
        out.append((k + unit, f(a), f(b), (w or "").upper()))
    return out


def format_track_table(ta: dict, tb: dict) -> str:
    rows = track_rows(ta, tb)
    w0 = max(len(r[0]) for r in rows)
    lines = [
        "tracking (tracker on each chain's detections):",
        f"{'metric':<{w0}}  {'A (baseline)':>12}  {'B (candidate)':>13}  better",
        f"{'-' * w0}  {'-' * 12}  {'-' * 13}  ------",
    ]
    lines += [f"{n:<{w0}}  {a:>12}  {b:>13}  {w}" for n, a, b, w in rows]
    pt = paired_track_errors(ta, tb)
    if pt["n_pairs"] and (pt["n_a"] != pt["n_pairs"] or pt["n_b"] != pt["n_pairs"]):
        lines.append(paired_track_text(pt))
    return "\n".join(lines)


def truth_with_velocity(truth, source_targets=None, t: float | None = None) -> list:
    """Truth for track scoring, with the full 2-D velocity wherever it is physically known.

    * A :class:`~radarbench.simulate.CartesianTarget` moves in a straight line: position and
      (vx, vy) at time ``t`` are exact.
    * A polar :class:`~radarbench.simulate.Target` moves *radially* with fixed angles
      (``Target.at``), so its velocity vector is the radial speed along the line of
      sight: (vx, vy) = v * (sin az, cos az) * cos(el).

    ``truth`` holds the per-frame snapshots (labels select which objects are scored);
    ``source_targets`` the scenario's own target objects (looked up by label).
    """
    from ..tracking import TruthPoint

    by_label = {getattr(o, "label", None): o for o in (source_targets or [])}
    out = []
    for i, snap in enumerate(truth or []):
        lab = getattr(snap, "label", "") or f"truth{i}"
        src = by_label.get(lab)
        if src is not None and hasattr(src, "vx") and t is not None:
            out.append(
                TruthPoint(
                    lab,
                    src.x + src.vx * t,
                    src.y + src.vy * t,
                    src.vx,
                    src.vy,
                    float(getattr(snap, "velocity", math.nan)),
                )
            )
            continue
        az, el = (
            math.radians(float(getattr(snap, "angle_deg", 0.0))),
            math.radians(float(getattr(snap, "elevation_deg", 0.0) or 0.0)),
        )
        r, v = float(snap.range), float(snap.velocity)
        radial_only = src is None or not hasattr(src, "vx")  # polar Target: angles held constant
        vx, vy = (v * math.sin(az) * math.cos(el), v * math.cos(az) * math.cos(el)) if radial_only else (math.nan,) * 2
        out.append(TruthPoint(lab, r * math.cos(el) * math.sin(az), r * math.cos(el) * math.cos(az), vx, vy, v))
    return out


def paired_track_errors(ta: dict, tb: dict) -> dict:
    """Track errors of A and B over the (frame, true object) cases BOTH chains were tracking.

    Same reason as :func:`paired_errors`: a chain that also tracks the hard, weak objects
    is measured on harder cases, so its overall RMSE is not like for like.
    Returns ``{"position_rmse": (a, b), "radial_velocity_rmse": (a, b), "velocity_rmse_2d": (a, b),
    "n_pairs": n, "n_a": .., "n_b": ..}``.
    """
    pa, pb = (ta or {}).get("_pairs") or {}, (tb or {}).get("_pairs") or {}
    common = sorted(set(pa) & set(pb), key=str)
    out = {"n_pairs": len(common), "n_a": len(pa), "n_b": len(pb)}
    for j, k in enumerate(("position_rmse", "radial_velocity_rmse", "velocity_rmse_2d")):
        va = [pa[c][j] for c in common if math.isfinite(_num(pa[c][j])) and math.isfinite(_num(pb[c][j]))]
        vb = [pb[c][j] for c in common if math.isfinite(_num(pa[c][j])) and math.isfinite(_num(pb[c][j]))]
        rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if v else math.nan
        out[k] = (rms(va), rms(vb))
    return out


def paired_track_text(p: dict) -> str:
    if not p or not p.get("n_pairs"):
        return ""
    parts = [
        f"{k.replace('_rmse', '').replace('_', ' ')} A {fmt(k, p[k][0])} / B {fmt(k, p[k][1])}"
        for k in ("position_rmse", "radial_velocity_rmse", "velocity_rmse_2d")
    ]
    return (
        f"Like-for-like track errors on the {p['n_pairs']} (frame, object) cases both chains tracked: "
        + "; ".join(parts)
        + " (m, m/s, m/s)."
    )
