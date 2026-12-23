"""Write the golden reference for the FilterPy port: ``tests/evidence/filters_filterpy/golden.json``.

Runs live FilterPy on every scenario of ``radarbench.validation.filters_ports.GOLDEN_SEEDS`` (shortened
to ``GOLDEN_STEPS`` steps) and stores its outputs together with the scenario's inputs (measurements,
starts, F, Q, R, gains: stored exactly, since ``repr`` floats round-trip), so the test feeds the port the
very same numbers on any platform. Also stores FilterPy's outputs for the checks of RadarBench's own
filters (``filters_ports.ours_vs_filterpy``). ``tests/test_filters_filterpy.py`` checks both against
this file without FilterPy.

Needs: ``pip install filterpy`` (2.0.0). Usage: ``python benchmarks/filters_filterpy_golden.py`` (seconds).
"""
from __future__ import annotations

import json

import numpy as np

from radarbench.validation import filters_ports as fp


def main() -> None:
    lib = fp.filterpy_lib()
    out = {"what": "FilterPy outputs for radarbench.validation.filters_ports.GOLDEN_SEEDS "
                   f"({fp.GOLDEN_STEPS} steps each): the port families and the RadarBench-own checks",
           "versions": {"filterpy": lib.version, "numpy": np.__version__}, "scenarios": []}
    for seed in fp.GOLDEN_SEEDS:
        sc = json.loads(json.dumps(fp.to_json(fp.make_scenarios(seed, fp.GOLDEN_STEPS))))
        ours = fp.ours_vs_filterpy(sc, lib)
        ref = {k: v for k, v in fp.run(sc, lib).items() if not k.endswith("_prior")}  # posteriors carry them
        out["scenarios"].append({"seed": seed, "inputs": sc, "reference": fp.to_json(ref),
                                 "reference_ours": fp.to_json(ours["ref"])})
    fp.GOLDEN_PATH.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {fp.GOLDEN_PATH} ({fp.GOLDEN_PATH.stat().st_size // 1024} kB)")


if __name__ == "__main__":
    main()
