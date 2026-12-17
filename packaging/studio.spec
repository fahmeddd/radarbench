# PyInstaller spec for the Studio desktop app (one-folder build).
#
# What PyInstaller does, from first principles: it starts at studio_entry.py,
# follows every `import` to find the Python modules the app needs, copies them
# plus a private Python interpreter, NumPy, SciPy and the Qt libraries into one
# folder, and adds two small launchers that share it. The user double-clicks the
# launcher; no Python installation is needed.
#
# The two launchers (same program, packaging/studio_entry.py):
#   RadarBenchStudio      windowed (console=False): no console window beside Studio. The Start menu,
#                         the macOS .app and the Linux menu entry start this one. Problems before the
#                         window appears are written to a startup.log (see studio_entry.log_dir).
#   RadarBenchStudio-cli  console (console=True): for --batch / --list in a terminal, and the smoke tests.
#
# "One-folder" (not "one-file") is used because it starts faster (nothing is
# unpacked to a temp dir at each launch) and antivirus tools flag it less often.
# The installers (.github/workflows/installers.yml) wrap this folder: Inno Setup
# on Windows, a .dmg on macOS and a .tar.gz on Linux.
#
# Build (from the repository root), best in a fresh virtual environment so that
# only what Studio needs is bundled (a big environment with PyTorch etc. would
# be dragged in through optional imports):
#     python -m venv .venv-build && . .venv-build/bin/activate
#     pip install ".[studio,hdf5]" scipy "pyinstaller>=6.0"
#     pyinstaller packaging/studio.spec --noconfirm --clean
# Output: dist/RadarBenchStudio/   (on macOS also dist/RadarBenchStudio.app)
# Smoke test: python packaging/smoke_test.py dist/RadarBenchStudio/RadarBenchStudio-cli \
#                 --windowed dist/RadarBenchStudio/RadarBenchStudio --licences dist/RadarBenchStudio

import shutil
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

PKG = "radarbench"                     # the import name of the package being frozen
APP_NAME = "RadarBenchStudio"          # folder / executable name (no spaces: safer in shells and zips)
ROOT = Path(SPECPATH).resolve().parent  # noqa: F821  (SPECPATH is injected by PyInstaller)
ICONS = ROOT / "packaging" / "icons"   # made from Blip's head by packaging/make_icons.py
ICON = {"win32": ICONS / "radarbench_studio.ico", "darwin": ICONS / "radarbench_studio.icns"}.get(sys.platform)

# Device adapters are imported by name at run time (importlib), which static
# import-following cannot see, so list every submodule explicitly. SciPy is
# imported lazily (inside functions) by the default GNN tracker, the ported angle
# methods and vital signs; name those parts so they are always bundled.
hiddenimports = collect_submodules(PKG) + ["scipy.optimize", "scipy.signal", "scipy.special"]

# Ship the example plug-ins (so new users have something to load from the app),
# Blip's sprites, and the licences: MIT for RadarBench, plus the notices of the
# code it ports (THIRD_PARTY_LICENSES). Qt (LGPL) and the other bundled
# libraries keep their own licence files inside the folder (PyInstaller copies
# each package's *.dist-info, which holds them).
datas = [
    (str(ROOT / "examples" / "plugins" / "*.py"), "examples/plugins"),
    (str(ROOT / "radarbench" / "studio" / "assets" / "*.png"), "radarbench/studio/assets"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "THIRD_PARTY_LICENSES"), "."),
]

# Large modules the Studio never uses: leaving them out shrinks the app by
# hundreds of MB. Optional RadarBench extras (PyTorch, Numba, Stone Soup,
# FilterPy, pandas, scikit-learn) are left out too: Studio works without them,
# and anyone who needs them can use the pip route instead.
excludes = [
    "tkinter",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel", "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQml",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtMultimedia", "PySide6.QtPdf",
    "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs", "PySide6.QtBluetooth",
    "PySide6.QtPositioning", "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtDesigner",
    "matplotlib", "IPython", "pytest",
    "torch", "numba", "llvmlite", "stonesoup", "filterpy", "pandas", "sklearn",
]

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "studio_entry.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821

def _launcher(name, console):
    return EXE(  # noqa: F821
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,      # one-folder: libraries go next to the exe, not inside it
        name=name,
        debug=False,
        strip=False,
        upx=False,                  # UPX compression trips antivirus scanners; not worth it
        console=console,
        icon=str(ICON) if ICON else None,
    )


# The windowed launcher comes first: the macOS .app starts the first executable it holds.
exe_gui = _launcher(APP_NAME, console=False)
exe_cli = _launcher(f"{APP_NAME}-cli", console=True)

coll = COLLECT(  # noqa: F821
    exe_gui,
    exe_cli,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=APP_NAME,
)

# The licences also sit next to the launcher, where a user looks first
# (PyInstaller 6 puts data files into the _internal/ sub-folder).
_out = Path(DISTPATH) / APP_NAME  # noqa: F821  (DISTPATH is injected by PyInstaller)
for _name in ("LICENSE", "THIRD_PARTY_LICENSES"):
    shutil.copy2(ROOT / _name, _out / _name)

if sys.platform == "darwin":
    app = BUNDLE(  # noqa: F821
        coll,
        name=f"{APP_NAME}.app",
        icon=str(ICON),
        bundle_identifier="io.github.fahmeddd.radarbench.studio",
        # start the windowed launcher (the -cli one sits beside it in Contents/MacOS for terminal use)
        info_plist={"NSHighResolutionCapable": True, "CFBundleDisplayName": "RadarBench Studio",
                    "CFBundleExecutable": APP_NAME},
    )
