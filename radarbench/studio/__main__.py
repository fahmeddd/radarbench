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
default since 17 Dec 2026, or crb: the detections' old per-peak error bars, for point targets).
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

    sar_mode = bool(args.sar_scene or args.sar_file)
    try:
        if sar_mode:
            if args.scenario or args.file or (args.sar_scene and args.sar_file):
                raise ValueError("give exactly one source: --scenario, --file, --sar-scene or --sar-file")
            spec_a, spec_b = core.parse_sar_arg(args.a), core.parse_sar_arg(args.b)
        else:
            spec_a = core.parse_chain_arg(args.a)
            spec_b = core.parse_chain_arg(args.b)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.list:
        pm = core.PluginManager(args.plugin_dir, args.plugin)
        for line in pm.reload():
            print(line)
        print("scenarios:")
        for name, desc in core.scenario_names():
            print(f"  {name:24s} {desc}")
        for kind in core.STAGE_KINDS:
            print(f"{kind} stages:")
            for name, desc in core.available(kind):
                print(f"  {name:16s} {desc}")
        try:
            print("SAR scenes:")
            for name, desc in core.sar_scene_names():
                print(f"  {name:24s} {desc}")
            print("sar_image stages:")
            for name, desc in core.sar_methods():
                print(f"  {name:16s} {desc}")
        except Exception as exc:
            print(f"(SAR unavailable: {exc})")
        return 0

    if args.batch and sar_mode:
        try:
            gate = (
                None
                if str(args.max_regression).lower() in ("off", "none", "no")
                else float(args.max_regression) / 100.0
            )
            slow = None if args.max_slowdown is None else float(args.max_slowdown) / 100.0
        except ValueError:
            print("error: --max-regression / --max-slowdown take a number of percent (or 'off')", file=sys.stderr)
            return 2
        try:
            pm = core.PluginManager(
                args.plugin_dir if args.plugin_dir is not None else core.default_plugin_dir(), args.plugin
            )
            for line in pm.reload():
                if "does not exist yet" not in line or args.plugin_dir is not None:
                    print(line)
            if any(str(Path(p)) in pm.errors for p in args.plugin):
                raise RuntimeError("a plugin given with --plugin failed to load (see message above)")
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
            print("error: " + core.explain_error(exc, args.plugin), file=sys.stderr)
            return 1
        print("")
        print(core.format_sar_table(res["a"], res["b"]))
        print("")
        print(core.sar_verdict(res["a"], res["b"]))
        if gate is None:
            print("quality gate: off (--max-regression off)")
            return 0
        g = core.sar_regression_check(res["a"], res["b"], gate, slow)
        print("")
        print(f"quality gate (B may be at most {gate * 100:g} % worse than A; sidelobes at most 1 dB higher):")
        for line in g.lines:
            print("  " + line)
        if g.failed:
            print(f"RESULT: FAIL - chain B regressed on {', '.join(g.failures)} (exit code 3)")
            return 3
        print("RESULT: PASS" if g.status == "pass" else "RESULT: SKIPPED (no truth) - exit code 0")
        return 0

    if args.batch:
        if not args.scenario and not args.file:
            print("error: --batch needs --scenario NAME (see --list) or --file PATH", file=sys.stderr)
            return 2
        try:
            gate = (
                None
                if str(args.max_regression).lower() in ("off", "none", "no")
                else float(args.max_regression) / 100.0
            )
            slow = None if args.max_slowdown is None else float(args.max_slowdown) / 100.0
        except ValueError:
            print("error: --max-regression / --max-slowdown take a number of percent (or 'off')", file=sys.stderr)
            return 2
        if args.doppler_sign == -1 and not args.file:
            print(
                "error: --doppler-sign applies to recordings (--file); simulated scenarios have a known sign",
                file=sys.stderr,
            )
            return 2
        try:
            source = None
            if args.file:
                source = core.make_device_source(
                    args.file,
                    args.device,
                    core.parse_params(args.device_params),
                    args.frames,
                    doppler_sign=args.doppler_sign,
                )
            res = core.run_batch(
                args.scenario, spec_a, spec_b, args.plugin, args.frames, args.plugin_dir, source=source
            )
        except Exception as exc:
            msg = str(exc) if isinstance(exc, core.PluginRunError) else f"{type(exc).__name__}: {exc}"
            print(f"error: {msg}", file=sys.stderr)
            return 1
        if gate is None:
            print("quality gate: off (--max-regression off)")
            return 0
        g = core.regression_check(res["a"], res["b"], gate, args.fa_margin, slow, res.get("paired"))
        print("")
        print(f"quality gate (B may be at most {gate * 100:g} % worse than A):")
        for line in g.lines:
            print("  " + line)
        if g.failed:
            print(f"RESULT: FAIL - chain B regressed on {', '.join(g.failures)} (exit code 3)")
            return 3
        print("RESULT: PASS" if g.status == "pass" else "RESULT: SKIPPED (no truth) - exit code 0")
        return 0

    try:
        from . import app
    except ImportError as exc:
        print(
            f"error: the Studio window needs PySide6 and pyqtgraph ({exc}).\n"
            'Install them with:  pip install "radarbench[studio]"   (or: pip install PySide6 pyqtgraph)\n'
            "Batch mode (--batch) works without them.",
            file=sys.stderr,
        )
        return 1

    recording = None
    if args.file:  # the window opens with this recording as its source (also for --screenshot)
        if args.scenario:
            print("error: give either --scenario or --file, not both", file=sys.stderr)
            return 2
        try:
            recording = core.FileParams(
                kind="device",
                path=str(args.file),
                doppler_sign=args.doppler_sign,
                extra={"device": args.device or "", "params": core.parse_params(args.device_params)},
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if sar_mode:
        kw = dict(
            plugins=args.plugin,
            plugin_dir=args.plugin_dir,
            sar=dict(scene=args.sar_scene, file=args.sar_file, spec_a=spec_a, spec_b=spec_b),
        )
    else:
        kw = dict(
            scenario=args.scenario,
            plugins=args.plugin,
            spec_a=spec_a,
            spec_b=spec_b,
            n_frames=args.frames,
            plugin_dir=args.plugin_dir,
            recording=recording,
        )
    if args.theme:
        kw["ui_theme"] = args.theme
    if args.screenshot:
        if (
            not os.environ.get("QT_QPA_PLATFORM")
            and sys.platform.startswith("linux")
            and not os.environ.get("DISPLAY")
            and not os.environ.get("WAYLAND_DISPLAY")
        ):
            os.environ["QT_QPA_PLATFORM"] = "offscreen"
        # Exit straight after saving only when run as a real command (argv from the shell),
        # never when main() is called from Python (tests, scripts), so the caller survives.
        try:
            size = tuple(int(v) for v in args.size.lower().split("x"))
            if len(size) != 2 or min(size) < 200:
                raise ValueError
        except ValueError:
            print("error: --size takes WIDTHxHEIGHT in pixels, e.g. 1280x800", file=sys.stderr)
            return 2
        return app.screenshot(args.screenshot, frame=args.frame, hard_exit=argv is None, size=size, **kw)
    return app.run_gui(**kw)


if __name__ == "__main__":
    sys.exit(main())
