"""Plug-ins: finding, loading and reloading a user's own stages, and explaining their errors in plain words."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Iterable

STAGE_KINDS = ("clutter", "cfar", "angle", "detections")
# Fallback stage names if the registry is unavailable (keeps the GUI usable for layout work).
BUILTIN = {
    "clutter": ["none", "notch", "mti1", "mti2"],
    "cfar": ["ca", "os"],
    "angle": ["bartlett", "mvdr", "music", "fft"],
    "detections": ["none"],
}


def available(kind: str) -> list[tuple[str, str]]:
    """``[(name, description)]`` for a stage kind, from :mod:`radarbench.registry`."""
    try:
        from .. import registry

        return list(registry.available(kind))
    except Exception:  # registry missing or broken: still show the built-ins
        return [(n, "") for n in BUILTIN.get(kind, [])]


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


def builtin_names(kind: str):
    try:
        from .. import registry

        return [(n, e) for n, e in registry._BUILTINS.get(kind, {}).items()]
    except Exception:
        return [(n, None) for n in BUILTIN.get(kind, [])]


def load_plugins(files, folder: Path | None, out=print) -> PluginManager:
    """Load the plug-in folder and ``files`` for a run without a window; RuntimeError if one of ``files`` fails."""
    manager = PluginManager(default_plugin_dir() if folder is None else folder, files)
    for line in manager.reload():
        if folder is not None or "does not exist yet" not in line:
            out(line)
    if any(str(Path(p)) in manager.errors for p in files):
        raise RuntimeError("a plugin given with --plugin failed to load (see message above)")
    return manager
