"""Command line for RadarBench Studio.

    radarbench-studio                                   # open the window
    python -m radarbench.studio                         # same, without the installed script
    radarbench-studio --batch --scenario crowded_street_77ghz \\
        --plugin examples/plugins/trimmed_mean_cfar.py --b cfar=trimmed_mean
    radarbench-studio --screenshot studio.png --scenario street_77ghz --b cfar=os
    radarbench-studio --batch --file capture.bin --device aeris10 --b cfar=os

``--a`` / ``--b`` take comma-separated ``key=value`` pairs: clutter, cfar, angle,
detections (or filter), pfa, guard (e.g. 2x2), train (e.g. 4x8), os_k_frac,
range_window, doppler_window, and for tracking tracker (gnn, the default: the Stone Soup GNN port;
or radarbench), association and motion (RadarBench's tracker only; setting either selects it).
Opt-in options (defaults reproduce the stock chain exactly): angle_method (default, or a ported
method from radarbench.angle.PORTED_METHODS, e.g. doatools_root_music, clean_sc, srp_phat),
equalise (on/off), looks (channels / measured / balanced), neighbours (with looks=balanced) and
signal_gate (off or a fraction, with measured or balanced looks). uncertainty (extended, the
default, or crb: the detections' old per-peak error bars, for point targets).
Unset keys keep the stock defaults.

Batch exit codes (for CI): 0 = ran and B did not regress beyond the allowed margin
(or there is no truth to judge), 1 = error (bad plugin, unknown stage or scenario),
2 = bad command line, 3 = chain B regressed (worse pd, more false alarms or larger
range / velocity / angle error than A by more than ``--max-regression``).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="radarbench-studio",
        description="RadarBench Studio: compare two radar processing chains (A = baseline, B = candidate) "
        "on the same data.",
        epilog="Example: radarbench-studio --batch --scenario crowded_street_77ghz "
        "--plugin examples/plugins/trimmed_mean_cfar.py --b cfar=trimmed_mean",
    )
    ap.add_argument("--batch", action="store_true", help="no window: run A vs B and print the metrics table")
    ap.add_argument("--scenario", help="scenario name (see --list)")
    ap.add_argument(
        "--plugin", action="append", default=[], metavar="FILE", help="plugin .py file to load (repeatable)"
    )
    ap.add_argument("--plugin-dir", type=Path, default=None, help="plugin folder (default ~/.radarbench/plugins)")
    ap.add_argument("--a", default="", metavar="SPEC", help="chain A settings, e.g. cfar=ca,pfa=1e-6")
    ap.add_argument("--b", default="", metavar="SPEC", help="chain B settings, e.g. cfar=trimmed_mean")
    ap.add_argument(
        "--file",
        metavar="PATH",
        help="compare on a recording instead of a scenario (read through the radarbench.devices "
        "adapters); works in batch mode, in the window and with --screenshot",
    )
    ap.add_argument("--device", default=None, help="adapter name for --file (default: guess from the file name)")
    ap.add_argument(
        "--device-params", default="", metavar="SPEC", help="adapter settings for --file, e.g. n_rx=4,n_chirps=128"
    )
    ap.add_argument(
        "--doppler-sign",
        type=int,
        choices=(1, -1),
        default=1,
        help="-1 flips the velocity sign of a recording whose receiver mirrors the spectrum "
        "(check with someone walking away: their velocity must read positive)",
    )
    ap.add_argument(
        "--max-regression",
        default="5",
        metavar="PCT",
        help="batch quality gate: exit with code 3 if B is worse than A by more than PCT %% on pd, "
        "false alarms, or range / velocity / angle RMSE (default 5; 'off' disables)",
    )
    ap.add_argument(
        "--fa-margin",
        type=float,
        default=0.1,
        metavar="N",
        help="extra false alarms per frame B may have before the gate fails (default 0.1): false "
        "alarms are rare random events, so a short run can differ by chance",
    )
    ap.add_argument(
        "--max-slowdown",
        default=None,
        metavar="PCT",
        help="also fail if B is more than PCT %% slower per frame (off by default: timing depends on machine load)",
    )
    ap.add_argument(
        "--sar-scene",
        metavar="NAME",
        help="SAR imaging A/B on a simulated SAR scene (see --list); "
        "--a/--b then take sar_image=, window=, upsample=, autofocus=",
    )
    ap.add_argument("--sar-file", metavar="WAV", help="SAR imaging A/B on a coffee-can SAR-mode recording (no truth)")
    ap.add_argument("--frames", type=int, default=None, help="number of frames (default: scenario's own)")
    ap.add_argument("--screenshot", metavar="PATH", help="render the window offscreen after a run, save PNG, exit")
    ap.add_argument("--frame", type=int, default=None, help="frame to show in the screenshot (default: middle)")
    ap.add_argument(
        "--size",
        default="1680x1050",
        metavar="WxH",
        help="window size for --screenshot, e.g. 1280x800 (default 1680x1050)",
    )
    ap.add_argument("--list", action="store_true", help="list scenarios and registered stages, then exit")
    ap.add_argument(
        "--theme",
        choices=("modern", "apple2"),
        default=None,
        help="window look: modern (default) or apple2, a green-phosphor Apple II terminal",
    )
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from . import core

    try:
        sar_mode = _check(args)
        parse = core.parse_sar_arg if sar_mode else core.parse_chain_arg
        spec_a, spec_b = parse(args.a), parse(args.b)
    except ValueError as exc:
        return _error(exc)
    if args.list:
        return _list(args)
    if args.batch:
        return (_batch_sar if sar_mode else _batch)(args, spec_a, spec_b)
    return _window(args, sar_mode, spec_a, spec_b, hard_exit=argv is None)


def _error(text, code: int = 2) -> int:
    print(f"error: {text}", file=sys.stderr)
    return code


def _check(args) -> bool:
    """Whether this is a SAR run; ValueError for options that do not go together."""
    if args.sar_scene or args.sar_file:
        if args.scenario or args.file or (args.sar_scene and args.sar_file):
            raise ValueError("give exactly one source: --scenario, --file, --sar-scene or --sar-file")
        return True
    if args.batch and not args.list:
        if not args.scenario and not args.file:
            raise ValueError("--batch needs --scenario NAME (see --list) or --file PATH")
        if args.doppler_sign == -1 and not args.file:
            raise ValueError("--doppler-sign applies to recordings (--file); simulated scenarios have a known sign")
    elif args.file and args.scenario and not args.list:
        raise ValueError("give either --scenario or --file, not both")
    return False


def _list(args) -> int:
    from . import core

    for line in core.PluginManager(args.plugin_dir, args.plugin).reload():
        print(line)
    print("scenarios:")
    for name, desc in core.scenario_names():
        print(f"  {name:24s} {desc}")
    for kind in core.STAGE_KINDS:
        print(f"{kind} stages:")
        for name, desc in core.available(kind):
            print(f"  {name:16s} {desc}")
    print("SAR scenes:")
    for name, desc in core.sar_scene_names():
        print(f"  {name:24s} {desc}")
    print("sar_image stages:")
    for name, desc in core.sar_methods():
        print(f"  {name:16s} {desc}")
    return 0


def _gate_limits(args) -> tuple:
    """``(largest allowed regression or None = no gate, largest slowdown or None)`` as fractions."""
    try:
        off = str(args.max_regression).lower() in ("off", "none", "no")
        gate = None if off else float(args.max_regression) / 100.0
        return gate, None if args.max_slowdown is None else float(args.max_slowdown) / 100.0
    except ValueError:
        raise ValueError("--max-regression / --max-slowdown take a number of percent (or 'off')") from None


def _report_gate(result, limits: str) -> int:
    """Print the quality gate's lines; exit code 3 when chain B got worse."""
    print("")
    print(f"quality gate ({limits}):")
    for line in result.lines:
        print("  " + line)
    if result.failed:
        print(f"RESULT: FAIL - chain B regressed on {', '.join(result.failures)} (exit code 3)")
        return 3
    print("RESULT: PASS" if result.status == "pass" else "RESULT: SKIPPED (no truth) - exit code 0")
    return 0


def _batch(args, spec_a, spec_b) -> int:
    from . import core

    try:
        gate, slow = _gate_limits(args)
    except ValueError as exc:
        return _error(exc)
    try:
        source = None
        if args.file:
            params = core.parse_params(args.device_params)
            source = core.make_device_source(
                args.file, args.device, params, args.frames, doppler_sign=args.doppler_sign
            )
        res = core.run_batch(args.scenario, spec_a, spec_b, args.plugin, args.frames, args.plugin_dir, source=source)
    except Exception as exc:
        return _error(exc if isinstance(exc, core.PluginRunError) else f"{type(exc).__name__}: {exc}", 1)
    if gate is None:
        print("quality gate: off (--max-regression off)")
        return 0
    g = core.regression_check(res["a"], res["b"], gate, args.fa_margin, slow, res.get("paired"))
    return _report_gate(g, f"B may be at most {gate * 100:g} % worse than A")


def _batch_sar(args, spec_a, spec_b) -> int:
    from . import core

    try:
        gate, slow = _gate_limits(args)
    except ValueError as exc:
        return _error(exc)
    try:
        core.load_plugins(args.plugin, args.plugin_dir, print)
        if args.sar_file:
            from .. import sar

            scene = sar.load_coffeecan_sar(args.sar_file)
        else:
            scene = core.get_sar_scene(args.sar_scene)
        print(f"SAR scene: {scene.name} - {scene.description}")
        print(f"A (baseline):  {spec_a.label()}")
        print(f"B (candidate): {spec_b.label()}")
        res = core.run_sar_compare(scene, spec_a, spec_b)
    except Exception as exc:
        return _error(core.explain_error(exc, args.plugin), 1)
    print("")
    print(core.format_sar_table(res["a"], res["b"]))
    print("")
    print(core.sar_verdict(res["a"], res["b"]))
    if gate is None:
        print("quality gate: off (--max-regression off)")
        return 0
    g = core.sar_regression_check(res["a"], res["b"], gate, slow)
    return _report_gate(g, f"B may be at most {gate * 100:g} % worse than A; sidelobes at most 1 dB higher")


def _window(args, sar_mode: bool, spec_a, spec_b, hard_exit: bool) -> int:
    from . import core

    try:
        from . import app
    except ImportError as exc:
        return _error(
            f"the Studio window needs PySide6 and pyqtgraph ({exc}).\n"
            'Install them with:  pip install "radarbench[studio]"   (or: pip install PySide6 pyqtgraph)\n'
            "Batch mode (--batch) works without them.",
            1,
        )
    kw = dict(plugins=args.plugin, plugin_dir=args.plugin_dir)
    if args.theme:
        kw["ui_theme"] = args.theme
    if sar_mode:
        kw["sar"] = dict(scene=args.sar_scene, file=args.sar_file, spec_a=spec_a, spec_b=spec_b)
    else:
        kw.update(scenario=args.scenario, spec_a=spec_a, spec_b=spec_b, n_frames=args.frames)
        if args.file:  # the window opens with this recording as its source (also for --screenshot)
            try:
                extra = {"device": args.device or "", "params": core.parse_params(args.device_params)}
            except ValueError as exc:
                return _error(exc)
            kw["recording"] = core.FileParams(
                kind="device", path=str(args.file), doppler_sign=args.doppler_sign, extra=extra
            )
    if not args.screenshot:
        return app.run_gui(**kw)
    screens = ("QT_QPA_PLATFORM", "DISPLAY", "WAYLAND_DISPLAY")
    if sys.platform.startswith("linux") and not any(os.environ.get(k) for k in screens):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    try:
        size = tuple(int(v) for v in args.size.lower().split("x"))
        if len(size) != 2 or min(size) < 200:
            raise ValueError
    except ValueError:
        return _error("--size takes WIDTHxHEIGHT in pixels, e.g. 1280x800")
    # hard_exit: leave straight after saving only when run as a real command (argv from the shell),
    # never when main() is called from Python (tests, scripts), so the caller survives.
    return app.screenshot(args.screenshot, frame=args.frame, hard_exit=hard_exit, size=size, **kw)


if __name__ == "__main__":
    sys.exit(main())
