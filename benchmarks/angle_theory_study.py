"""Run the CRB and resolution studies of tests/evidence/beamforming/bar.json and write the results as JSON.

Usage::

    python benchmarks/angle_theory_study.py rmse out_rmse.json
    python benchmarks/angle_theory_study.py resolution out_res_10.json 10
    python benchmarks/angle_theory_study.py resolution out_res_20.json 20

The full resolution sweep takes about half an hour per SNR on one core (most of it in IAA + ML,
WSF and doatools' refined MUSIC). ``docs/validation.md`` (section 11) reports the results.
"""
from __future__ import annotations

import json
import sys
import time

from radarbench.validation import angle_theory as T


def main(argv):
    kind, path = argv[1], argv[2]
    t0 = time.time()
    if kind == "rmse":
        res = T.rmse_study()
        rows = [{"scenario": s, "snr_db": snr, "estimator": n, **v} for (s, snr, n), v in res.items()]
    else:
        snr = float(argv[3])
        res = T.resolution_study(snrs=(snr,))
        rows = [{"estimator": n, "snr_db": s, "separation_deg": sep, "resolved": p} for (n, s, sep), p in res.items()]
    with open(path, "w") as f:
        json.dump({"kind": kind, "seconds": time.time() - t0, "rows": rows}, f)
    print(f"{kind}: {time.time() - t0:.0f} s -> {path}")


if __name__ == "__main__":
    main(sys.argv)
