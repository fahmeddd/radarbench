"""Entry point frozen by PyInstaller into the Studio desktop app.

PyInstaller needs a plain script to start from; this one calls the same ``main()`` that the
``radarbench-studio`` command runs, so the installed app and the pip-installed command behave
identically.

The app has two launchers built from this script (packaging/studio.spec):

* ``RadarBenchStudio`` - windowed: no console window opens next to Studio. This is what the Start
  menu, the macOS .app and the Linux menu entry start.
* ``RadarBenchStudio-cli`` - console: for ``--batch``, ``--list`` and other terminal use, and for the
  smoke tests.

A windowed app has nowhere to print to, so a problem before the window appears (a missing library,
a broken file) would be invisible. Every start therefore writes a short log, ``startup.log``, in the
user's log folder (see :func:`log_dir`): when and how Studio was started, and the full error if it
failed. In the windowed launcher everything Studio prints goes there too.
"""

from __future__ import annotations

import datetime
import faulthandler
import multiprocessing
import os
import platform
import sys
import traceback
from pathlib import Path

LOG_NAME = "startup.log"


def log_dir() -> Path:
    """Where ``startup.log`` goes: ``RADARBENCH_STUDIO_LOG_DIR`` if set, otherwise
    Windows ``%LOCALAPPDATA%\\RadarBench Studio\\logs``, macOS ``~/Library/Logs/RadarBench Studio``,
    Linux ``$XDG_STATE_HOME/radarbench-studio`` (default ``~/.local/state/radarbench-studio``)."""
    if os.environ.get("RADARBENCH_STUDIO_LOG_DIR"):
        return Path(os.environ["RADARBENCH_STUDIO_LOG_DIR"])
    home = Path.home()
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local") / "RadarBench Studio" / "logs"
    if sys.platform == "darwin":
        return home / "Library" / "Logs" / "RadarBench Studio"
    return Path(os.environ.get("XDG_STATE_HOME") or home / ".local" / "state") / "radarbench-studio"


def _open_log():
    """Open a fresh startup.log (one per start, the last one kept), or None if the folder is not writable."""
    try:
        d = log_dir()
        d.mkdir(parents=True, exist_ok=True)
        return open(d / LOG_NAME, "w", encoding="utf-8", buffering=1)  # line-buffered: survives a hard crash
    except OSError:
        return None


def _tell_user(text: str) -> None:
    """Windowed launcher only: show a failure in a small dialog (there is no console to print to)."""
    try:
        from PySide6 import QtWidgets
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        QtWidgets.QMessageBox.critical(None, "RadarBench Studio could not start", text)
        del app
    except Exception:
        pass


def run(argv=None) -> int:
    """Start Studio with a startup log; returns the exit code."""
    windowed = sys.stdout is None or sys.stderr is None   # PyInstaller console=False: no streams at all
    log = _open_log()
    if log is not None:
        try:
            from radarbench import __version__
        except Exception:
            __version__ = "?"
        log.write(f"RadarBench Studio {__version__} started {datetime.datetime.now().isoformat(timespec='seconds')}\n"
                  f"launcher: {'windowed' if windowed else 'console'}  executable: {sys.executable}\n"
                  f"arguments: {sys.argv[1:] if argv is None else argv}\n"
                  f"system: {platform.platform()}  Python {platform.python_version()}\n\n")
        faulthandler.enable(log)   # a hard crash (e.g. inside Qt) still leaves a trace
        if windowed:
            sys.stdout = sys.stderr = log
    try:
        from radarbench.studio.__main__ import main
        code = main(argv)
    except SystemExit as exc:      # argparse errors and the like: keep their code
        code = exc.code if isinstance(exc.code, int) else 1
    except BaseException:
        msg = traceback.format_exc()
        if log is not None:
            log.write("Studio stopped with an error:\n" + msg)
            log.flush()
        if windowed:
            where = f"\n\nDetails were saved to:\n{log_dir() / LOG_NAME}" if log is not None else ""
            _tell_user(msg.strip().splitlines()[-1] + where)
        else:
            sys.stderr.write(msg)
        return 1
    if log is not None:
        log.write(f"exit code {code}\n")
        log.flush()
    return int(code or 0)


if __name__ == "__main__":
    # Needed on Windows/macOS so a frozen app does not re-launch itself if any
    # library starts a worker process.
    multiprocessing.freeze_support()
    sys.exit(run())
