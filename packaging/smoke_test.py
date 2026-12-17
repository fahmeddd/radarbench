"""Smoke test for a built Studio app: does it start, run an A/B comparison and draw its window?

    python packaging/smoke_test.py PATH_TO_EXECUTABLE [--licences FOLDER]

Run by .github/workflows/installers.yml on every installer before it is uploaded, and by hand
after a local build. It uses only the Python standard library (it tests the frozen app, not this
Python). Three checks, each must pass:

1. ``--batch``: one built-in scenario, A (stock chain) against B (today's opt-in options), printed as
   a table. Exit code 0.
2. ``--screenshot``: the real window, drawn offscreen (no monitor needed) at 1280 x 800 after a run,
   saved as a PNG that must not be empty.
3. ``--licences FOLDER``: LICENSE and THIRD_PARTY_LICENSES are somewhere inside FOLDER.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

B_SPEC = "cfar=os,angle_method=doatools_root_music,equalise=on,looks=balanced,neighbours=2,signal_gate=0.5"


def run(cmd: list[str], timeout: int = 900) -> str:
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONIOENCODING="utf-8")
    env.pop("PYTHONPATH", None)   # the frozen app must not need (or see) any outside Python code
    print("$", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace")
    print(p.stdout[-4000:], p.stderr[-4000:], sep="\n", flush=True)
    if p.returncode != 0:
        sys.exit(f"FAILED (exit code {p.returncode}): {' '.join(cmd)}")
    return p.stdout


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("exe", help="the built app's executable")
    ap.add_argument("--licences", help="folder that must contain LICENSE and THIRD_PARTY_LICENSES")
    args = ap.parse_args()
    exe = str(Path(args.exe).resolve())

    out = run([exe, "--batch", "--scenario", "street_77ghz", "--frames", "2", "--max-regression", "off",
               "--b", B_SPEC])
    for needle in ("A (baseline):", "B (candidate):", "angle_method=doatools_root_music", "pd", "ospa"):
        if needle not in out:
            sys.exit(f"FAILED: batch output lacks {needle!r}")

    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "smoke.png"
        run([exe, "--screenshot", str(png), "--scenario", "traffic_cw_24ghz", "--frames", "2", "--size", "1280x800"])
        if not png.exists() or png.stat().st_size < 10_000:
            sys.exit("FAILED: the offscreen screenshot is missing or empty")
        print(f"screenshot ok: {png.stat().st_size} bytes")

    if args.licences:
        root = Path(args.licences)
        for name in ("LICENSE", "THIRD_PARTY_LICENSES"):
            hits = [p for p in root.rglob(name) if p.is_file()]
            if not hits:
                sys.exit(f"FAILED: {name} not found under {root}")
            print(f"{name}: {hits[0]}")
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
