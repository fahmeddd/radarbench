"""Make the animated Studio GIF at the top of the README (docs/img/studio_ab.gif).

What it shows
-------------
RadarBench Studio running an A/B comparison on the built-in ``crowded_street_77ghz``
scenario: chain A is the stock cell-averaging CFAR detector, chain B the example
trimmed-mean CFAR plug-in (``examples/plugins/trimmed_mean_cfar.py``). The first GIF frame
is the window before the run; then Studio runs both chains on the same frames, and this
script steps through the frames one by one and grabs the window each time (Qt's
``QWidget.grab``), exactly as ``--screenshot`` does.

The window is rendered offscreen at 1280 x 800 and scaled to 900 px wide. Frames are
quantised to one shared 256-colour palette, so the GIF stays small (under 3 MB).

Run from the repository folder (needs the ``[studio]`` extra and Pillow):

    QT_QPA_PLATFORM=offscreen python packaging/make_studio_gif.py
    QT_QPA_PLATFORM=offscreen python packaging/make_studio_gif.py --frames 12 --stills docs/img/studio

``--stills DIR`` also saves the two full-size PNGs used by docs/start_here.md:
``start_here_1_setup.png`` (plug-in loaded, chain B set, before the run, 1280 x 800) and
``01_scenario_ab.png`` (the result at the scenario's default 8 frames, 1680 x 1050).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img" / "studio_ab.gif"
PLUGIN = ROOT / "examples" / "plugins" / "trimmed_mean_cfar.py"


def _qimage_to_pil(qimg):
    from PIL import Image
    from PySide6 import QtGui

    qimg = qimg.convertToFormat(QtGui.QImage.Format.Format_RGB888)
    w, h, bpl = qimg.width(), qimg.height(), qimg.bytesPerLine()
    data = bytes(qimg.constBits())
    return Image.frombuffer("RGB", (w, h), data, "raw", "RGB", bpl, 1).copy()


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--scenario", default="crowded_street_77ghz")
    ap.add_argument("--frames", type=int, default=14, help="frames to run and animate (10-20 is plenty)")
    ap.add_argument("--size", default="1280x800", help="window size before scaling")
    ap.add_argument("--width", type=int, default=900, help="GIF width in pixels")
    ap.add_argument("--ms", type=int, default=600, help="milliseconds per GIF frame")
    ap.add_argument("--stills", type=Path, default=None, help="also save the full-size before/after PNGs here")
    args = ap.parse_args(argv)
    args.out = args.out.resolve()
    args.stills = args.stills.resolve() if args.stills else None

    # Studio shows its plug-in folder in the window and logs it if it is missing. So that
    # no machine-specific path (a home folder) appears in the pictures, run from a scratch
    # folder holding only ./plugins/trimmed_mean_cfar.py and give Studio the relative path.
    here = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "plugins").mkdir()
        shutil.copy(PLUGIN, Path(tmp) / "plugins" / PLUGIN.name)
        os.chdir(tmp)
        try:
            return _render(args)
        finally:
            os.chdir(here)


def _render(args) -> Path:
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PIL import Image
    from PySide6 import QtCore, QtWidgets

    from radarbench.studio import app, core

    size = tuple(int(v) for v in args.size.lower().split("x"))
    qapp = app._qapp()
    app.apply_dark_palette(qapp)
    win = app.build_window(scenario=args.scenario, plugin_dir=Path("plugins"), n_frames=args.frames,
                           spec_b=core.parse_chain_arg("cfar=trimmed_mean"))
    win.resize(*size)
    win.show()
    win.set_proportions(size[0])
    qapp.processEvents()

    def shrink(img):
        return img.resize((args.width, round(img.height * args.width / img.width)), Image.LANCZOS)

    before = shrink(_qimage_to_pil(win.grab().toImage()))  # first GIF frame: "Press 'Run A vs B'"
    if args.stills:
        args.stills.mkdir(parents=True, exist_ok=True)
        # Scroll the settings column so both chains' cards (A blue, B orange) are in view.
        area = win.chain_b.parentWidget()
        while area is not None and not isinstance(area, QtWidgets.QScrollArea):
            area = area.parentWidget()
        if area is not None:
            top = win.chain_b.mapTo(area.widget(), QtCore.QPoint(0, 0)).y()
            area.verticalScrollBar().setValue(top - 8)
        qapp.processEvents()
        win.grab().save(str(args.stills / "start_here_1_setup.png"))
        if area is not None:
            area.verticalScrollBar().setValue(0)

    win.run()
    loop = QtCore.QEventLoop()
    if win.worker is not None:
        win.worker.finished.connect(loop.quit)
        QtCore.QTimer.singleShot(600_000, loop.quit)
        if win.worker.isRunning():
            loop.exec()
    qapp.processEvents()
    n = min(len(win.frames["A"]), len(win.frames["B"]))
    if n == 0:
        raise SystemExit("Studio produced no frames")

    frames = []
    for i in range(n):
        win.goto(i)
        qapp.processEvents()
        frames.append(shrink(_qimage_to_pil(win.grab().toImage())))

    # One palette for every frame keeps colours steady and the file small. Build it from a
    # strip of the first, middle and last frames so no plot colour is left out.
    w, h = frames[0].size
    strip = Image.new("RGB", (w, 3 * h))
    for k, j in enumerate((0, n // 2, n - 1)):
        strip.paste(frames[j], (0, k * h))
    pal = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    gif = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in [before] + frames]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Hold the "before" frame and the last frame longer, so a viewer can read them.
    durations = [args.ms * 3] + [args.ms] * (n - 1) + [args.ms * 4]
    gif[0].save(args.out, save_all=True, append_images=gif[1:], duration=durations, loop=0, optimize=True)
    print(f"saved {args.out} ({n + 1} frames, {args.out.stat().st_size / 1e6:.2f} MB)")
    win.close()

    if args.stills:
        # The full-size A/B result used by Start here step 5 and the README's Studio section:
        # the same chains at the scenario's default frame count (8), middle frame, 1680 x 1050.
        code = app.screenshot(args.stills / "01_scenario_ab.png", plugin_dir=Path("plugins"),
                              scenario=args.scenario, spec_b=core.parse_chain_arg("cfar=trimmed_mean"))
        if code:
            raise SystemExit("could not save 01_scenario_ab.png")
    return args.out


if __name__ == "__main__":
    main()
