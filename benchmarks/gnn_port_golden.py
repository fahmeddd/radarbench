"""Write the golden reference for the Stone Soup GNN port: ``tests/evidence/gnn_port/golden.json``.

Runs the real Stone Soup (``radarbench.tracking_stonesoup.StoneSoupTracker``, GNN + EKF, which needs the
optional ``stonesoup`` package) on

* two short synthetic scenarios (with angle, including two objects behind the radar where the bearing
  wraps through +-180 deg, and without angle), and
* the first 30 frames of the TI AWR1843 recording ``2019_04_09_pms1000`` (grouped with
  ``uncertainty="spread"``; needs the data under ``RADARBENCH_DATA_DIR``),

and stores, per frame, the detections fed in and Stone Soup's tracks: every live track (confirmed and
held) with its birth, the detection that updated it, its state and covariance, and the confirmed tracks
it returns (``P`` as its upper triangle, row by row; outputs rounded to 10 significant digits). ``tests/test_tracking_gnn.py`` replays the detections through
:class:`radarbench.tracking_gnn.GNNTracker` and checks it against this file, without Stone Soup.

Usage: ``python benchmarks/gnn_port_golden.py`` (about a minute).
"""
from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np

from radarbench.detection import Detection
from radarbench.tracking_stonesoup import StoneSoupTracker
from radarbench.validation.gnn_equivalence import stonesoup_snapshot

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "evidence/gnn_port/golden.json"
FIELDS = [f.name for f in dataclasses.fields(Detection)]


def synthetic(seed: int, n: int, use_angle: bool, behind: bool = False):
    """Frames (t, detections): moving objects seen 90 % of the time, plus random false alarms."""
    rng = np.random.default_rng(seed)
    objs = ([np.array([0.6, -30.0, 0.0, 1.0]), np.array([-0.6, -24.0, 0.2, 0.8])] if behind else
            [np.array([10.0, 30.0, 1.0, -1.0]), np.array([-8.0, 20.0, 0.5, 1.5]), np.array([0.0, 40.0, -1.0, 0.0])])
    frames = []
    for k in range(n):
        t = 0.1 * k + (3e-7 * k if k % 3 else 0.0)   # uneven steps, rounded to microseconds like Stone Soup
        dets = []
        for o in objs:
            p = o[:2] + o[2:] * t
            r = math.hypot(*p)
            if rng.random() < 0.9:
                az = math.degrees(math.atan2(p[0], p[1])) + rng.normal(0, 1.0) if use_angle else float("nan")
                dets.append(Detection(r + rng.normal(0, 0.2), float(p @ o[2:]) / r + rng.normal(0, 0.1), az, 20.0, 1.0,
                                      0, 0, range_std=0.2 if rng.random() < 0.5 else None))
        for _ in range(rng.poisson(3)):
            az = (rng.uniform(150, 210) if behind else rng.uniform(-60, 60)) if use_angle else float("nan")
            dets.append(Detection(rng.uniform(5, 50), rng.uniform(-5, 5), az, 13.0, 1.0, 0, 0))
        rng.shuffle(dets)
        frames.append((t, dets))
    return frames


def ti_snippet(n: int = 30):
    from radarbench.validation import raw_adc_awr1843 as G
    seq = {p.name: p for p in G.sequences()}["2019_04_09_pms1000"]
    frames = []

    class Rec:
        def update(self, dets, t):
            frames.append((t, list(dets)))
            return []

    G.run_chain(seq, cluster={"uncertainty": "spread"}, tracker=Rec(), max_frames=n)
    return frames


def _num(v):
    """A float rounded to 10 significant digits (far below the 1e-6 tolerances), "nan"/"inf" as text."""
    if v is None:
        return None
    v = float(v)
    return float(f"{v:.10g}") if math.isfinite(v) else str(v)


def _exact(v):
    """A detection field at full precision (the replay must see the very numbers Stone Soup saw)."""
    if v is None or isinstance(v, (int, np.integer)):
        return None if v is None else int(v)
    v = float(v)
    return v if math.isfinite(v) else str(v)


def _arr(a):
    return [_arr(x) for x in a] if np.ndim(a) else _num(a)


def record(frames, settings: dict) -> dict:
    sst = StoneSoupTracker(**settings)
    births, out = {}, []
    for t, dets in frames:
        tracks = sst.update(dets, t)
        from radarbench.tracking_gnn import time_us
        snap = stonesoup_snapshot(sst, births, {id(d): i for i, d in enumerate(dets)}, time_us(t))
        out.append({"t": t, "detections": [[_exact(getattr(d, f)) for f in FIELDS]
                                       for d in dets],
                    "tracks": sorted([{"birth": list(s["birth"]), "confirmed": s["confirmed"], "det": s["det"],
                                       "x": _arr(s["x"]),
                                       "P": _arr(s["P"][np.triu_indices(len(s["x"]))])} for s in snap],
                                     key=lambda s: s["birth"]),
                    "confirmed": [[tr.id, _num(tr.range), _num(tr.radial_velocity), _num(tr.angle_deg), tr.age]
                                  for tr in tracks]})
    return {"settings": settings, "frames": out}


def main():
    import stonesoup
    gold = {"what": "Stone Soup GNN reference for radarbench.tracking_gnn (written by benchmarks/gnn_port_golden.py)",
            "stonesoup_version": stonesoup.__version__, "detection_fields": FIELDS, "cases": {}}
    angle = dict(sigma_a=2.0, range_std=0.2, angle_std_deg=1.0, velocity_std=0.1, min_points=5)
    gold["cases"]["synthetic_angle"] = record(synthetic(1, 30, True), angle)
    gold["cases"]["synthetic_behind"] = record(synthetic(2, 30, True, behind=True), angle)
    gold["cases"]["synthetic_range_doppler"] = record(synthetic(3, 30, False), {**angle, "use_angle": False})
    if "--no-real" not in sys.argv:
        from radarbench.validation import tracking_scores as TS
        gold["cases"]["ti_pms1000_first30"] = record(ti_snippet(), {**TS._comparison_settings("ti"), "min_points": 5})
    OUT.write_text(json.dumps(gold, separators=(",", ":")))
    print(OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
