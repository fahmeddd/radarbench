"""The ``radarbench`` command: ``radarbench view recording.bin`` and ``radarbench devices``."""

from __future__ import annotations

import argparse
import sys

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="radarbench", description="Open-source radar toolkit.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True, metavar="view | devices")
    v = sub.add_parser("view", help="open a recording, find the moving objects and show them")
    v.add_argument("recording")
    v.add_argument("--device", help="which radar made it, if the file name does not say (see: radarbench devices)")
    v.add_argument("--cfg", help="TI boards: the .cfg, if it is not beside the recording")
    v.add_argument("--frames", type=int, default=300, help="how many frames to read, 0 = all (default 300)")
    v.add_argument(
        "--min-range", type=float, help="leave out points closer than this, m (default 0.5, less for a short radar)"
    )
    v.add_argument("--save", metavar="FILE", help="write a .gif, .mp4 or .png instead of opening a window")
    v.add_argument("--text", action="store_true", help="only print what was found")
    sub.add_parser("devices", help="list the radars and files that can be read")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.command == "devices":
        from .devices import list_devices

        for name, kind, text in list_devices():
            print(f"{name:<20} {kind:<7} {text}")
        return 0
    from . import view

    try:
        cfg = {"cfg": a.cfg} if a.cfg else {}
        seen = view.read(a.recording, a.device, a.frames or None, min_range=a.min_range, **cfg)
    except (OSError, ValueError, TypeError) as e:
        print(f"radarbench: {e}", file=sys.stderr)
        return 1
    print(view.describe(seen))
    if a.text:
        return 0
    try:
        import matplotlib
    except ImportError:
        print('\nThe picture needs Matplotlib: pip install "radarbench[plot]"', file=sys.stderr)
        return 1
    if a.save:
        matplotlib.use("Agg")
        print(f"\nwrote {view.save(seen, a.save)}")
    elif matplotlib.get_backend().lower() == "agg":
        print("\nNo screen to open a window on: use --save picture.gif", file=sys.stderr)
        return 1
    else:
        view.show(seen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
