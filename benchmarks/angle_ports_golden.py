"""Write the golden reference for the ported angle methods: ``tests/angle_ports_golden.json``.

Runs the reference libraries (doatools.py, Acoular, pyroomacoustics) on every scenario of
``radarbench.validation.angle_ports.GOLDEN_SCENARIOS`` and stores their outputs, with a fingerprint
of each scenario's inputs (the inputs are re-drawn from the seed by the test).
``tests/test_angle_ports.py`` runs the ports on the same scenarios and checks them against this
file, without the libraries.

Needs: ``pip install acoular pyroomacoustics`` and the doatools.py source folder (it is not on PyPI:
``git clone https://github.com/morriswmz/doatools.py``) on ``PYTHONPATH``.

Usage: ``python benchmarks/angle_ports_golden.py`` (about a minute).
"""
from __future__ import annotations

import hashlib
import json
import warnings

import numpy as np

from radarbench.validation import angle_ports as ap


def fingerprint(sc: dict) -> str:
    """SHA-256 of the scenario's snapshots (so a change in the random stream is caught)."""
    return hashlib.sha256(np.ascontiguousarray(sc["X"]).tobytes()).hexdigest()


def main() -> None:
    import importlib.metadata as md

    avail = ap.reference_available()
    missing = [n for n, ok in avail.items() if not ok]
    if missing:
        raise SystemExit(f"reference libraries missing: {missing}")
    out = {"what": "Reference outputs of doatools.py (commit 9469db2), Acoular and pyroomacoustics for "
                   "radarbench.validation.angle_ports.GOLDEN_SCENARIOS",
           "versions": {"acoular": md.version("acoular"), "pyroomacoustics": md.version("pyroomacoustics"),
                        "doatools": "git 9469db201e0418aef6b97583ef54b6fec2769502", "numpy": np.__version__},
           "scenarios": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in ap.GOLDEN_SCENARIOS:
            sc = ap.scenario_from_tuple(t)
            out["scenarios"].append({"scenario": list(t), "fingerprint": fingerprint(sc),
                                     "reference": ap.reference_outputs(sc)})
    ap.GOLDEN_PATH.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {ap.GOLDEN_PATH} ({ap.GOLDEN_PATH.stat().st_size // 1024} kB)")


if __name__ == "__main__":
    main()
