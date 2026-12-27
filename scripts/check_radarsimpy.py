"""Check RadarBench's RadarSimPy bridge against a RadarSimPy you installed yourself.

    python check_radarsimpy.py

RadarSimPy (GPL-3.0) comes from radarsimx.com; RadarBench does not include or install it. Put its
``radarsimpy`` folder next to this script first. The script simulates one known target per radar type,
hands the data to RadarBench, and compares range, velocity and angle with the truth. The last case is a
3-D shape (a flat metal plate) instead of an ideal point. It writes ``radarsimpy_check.json``.

The free trial of RadarSimPy allows one transmitter and one receiver, so the antenna-array cases are
skipped without a licence.
"""

from __future__ import annotations

import json
import math
import platform
import tempfile
import traceback
from pathlib import Path

import numpy as np

import radarbench as rb
from radarbench.devices import radarsimpy as bridge

C, F0, BW, PRP, FS, PULSES = 299_792_458.0, 77e9, 0.3e9, 50e-6, 6.4e6, 64
D = C / (F0 + BW / 2) / 2


def target(distance, azimuth_left_deg, speed_away, rcs=20.0):
    """A point target in RadarSimPy's axes: x forward, y left."""
    a = math.radians(azimuth_left_deg)
    u = np.array([math.cos(a), math.sin(a), 0.0])
    return dict(location=tuple(distance * u), speed=tuple(speed_away * u), rcs=rcs, phase=0)


def fmcw(n_tx=1, n_rx=4, bb_type="complex"):
    tx = dict(f=[F0, F0 + BW], t=[0, 40e-6], tx_power=15, prp=n_tx * PRP, pulses=PULSES,
              channels=[dict(location=(0, -m * n_rx * D, 0), delay=m * PRP) for m in range(n_tx)])
    rx = dict(fs=FS, noise_figure=8, rf_gain=20, load_resistor=500, baseband_gain=30, bb_type=bb_type,
              channels=[dict(location=(0, -n * D, 0)) for n in range(n_rx)])
    return {"transmitter": tx, "receiver": rx}


def cw():
    tx = dict(f=24e9, t=1e-3, tx_power=15, prp=1e-3, pulses=128, channels=[dict(location=(0, 0, 0))])
    rx = dict(fs=16e3, noise_figure=8, rf_gain=20, load_resistor=500, baseband_gain=30,
              channels=[dict(location=(0, 0, 0))])
    return {"transmitter": tx, "receiver": rx}


def plate_stl(path, size=0.5):
    """A square plate facing the radar (normal along -x), written as a plain-text STL file."""
    h = size / 2
    corners = [(0, -h, -h), (0, -h, h), (0, h, h), (0, h, -h)]
    text = "solid plate\n"
    for tri in ((0, 1, 2), (0, 2, 3)):
        text += "facet normal -1 0 0\nouter loop\n" + "".join("vertex %g %g %g\n" % corners[i] for i in tri)
        text += "endloop\nendfacet\n"
    Path(path).write_text(text + "endsolid plate\n")


def run(settings, scene, truth_target, simulate):
    """Simulate, convert, process, and compare with the truth. Returns plain numbers."""
    from radarsimpy import Radar, Receiver, Transmitter  # your own install

    radar = Radar(transmitter=Transmitter(**settings["transmitter"]), receiver=Receiver(**settings["receiver"]))
    result = simulate(radar, scene)
    (truth,) = bridge.truth_from_radarsimpy([truth_target], radar)
    table = bridge.check_convention(result, radar, truth, warn=False)["table"]
    # Real samples and single-antenna CW cannot tell two of the four sign choices apart (both give the same
    # answer), so ask only that the documented choice fits as well as the best one.
    documented = next(row for row in table if row["conjugate"] is False and row["doppler_sign"] == 1)
    raw, wf = bridge.from_radarsimpy(result, radar, frame=0, add_noise=True)
    found = rb.RadarPipeline(wf).process(raw).detections
    r_res = wf.range_resolution if wf.measures_range else 1.0
    (m,) = rb.match_detections(found, [truth], max_range_error=3 * r_res, max_velocity_error=3 * wf.velocity_resolution)
    signs_ok = documented["cost"] <= min(row["cost"] for row in table) + 0.5
    out = {"signs_ok": bool(signs_ok), "found": bool(m.matched), "true_velocity": float(truth.velocity)}
    if m.matched:
        out["velocity_error"], out["velocity_resolution"] = float(m.velocity_error), float(wf.velocity_resolution)
        if wf.measures_range:
            out["range_error"], out["range_resolution"] = float(m.range_error), float(wf.range_resolution)
        if len(settings["receiver"]["channels"]) > 1:
            out["angle_error_deg"] = float(m.angle_error_deg)
    ok = out["signs_ok"] and out["found"] and abs(out["velocity_error"]) < 0.3 * out["velocity_resolution"]
    out["pass"] = bool(ok and abs(out.get("range_error", 0.0)) < 0.3 * out.get("range_resolution", 1.0)
                       and abs(out.get("angle_error_deg", 0.0)) < 2.0)
    return out


def main(folder="."):
    try:
        import radarsimpy
        from radarsimpy.simulator import sim_radar
    except ImportError as e:
        raise SystemExit(f"RadarSimPy could not be loaded ({e}).\nDownload it from radarsimx.com for your Python "
                         f"version ({platform.python_version()}) and put its 'radarsimpy' folder next to this script.") from e
    away, closer, slow = target(20.0, 0.0, 6.0), target(25.0, 0.0, -5.0), target(10.0, 0.0, -2.0)
    moving, coming = target(20.0, 15.0, 6.0), target(25.0, -10.0, -5.0)
    with tempfile.TemporaryDirectory() as tmp:
        stl = str(Path(tmp) / "plate.stl")
        plate_stl(stl)
        cases = {
            "FMCW, moving away": (fmcw(n_rx=1), [away], away),
            "FMCW, coming closer": (fmcw(n_rx=1), [closer], closer),
            "FMCW, real samples": (fmcw(n_rx=1, bb_type="real"), [closer], closer),
            "CW Doppler, 24 GHz": (cw(), [slow], slow),
            "FMCW, 3-D plate": (fmcw(n_rx=1), [dict(model=stl, location=closer["location"], speed=closer["speed"])],
                                closer),
            "FMCW, 4 receivers": (fmcw(), [moving], moving),
            "FMCW, 2 transmitters taking turns": (fmcw(n_tx=2), [coming], coming),
        }
        licensed = getattr(radarsimpy, "is_licensed", lambda: True)()
        report = {}
        for name, case in cases.items():
            tx, rx = case[0]["transmitter"], case[0]["receiver"]
            if not licensed and len(tx["channels"]) * len(rx["channels"]) > 1:
                print(f"SKIP  {name}: needs a RadarSimPy licence")
                continue
            try:
                r = run(*case, sim_radar)
            except Exception as e:  # one failing case must not hide the others
                r = {"pass": False, "error": f"{type(e).__name__}: {e}", "where": traceback.format_exc()[-800:]}
            report[name] = r
            detail = r.get("error") or ", ".join(
                f"{k.replace('_', ' ')} {v:+.4f}" for k, v in r.items() if k.endswith(("_error", "_error_deg")))
            print(f"{'PASS' if r['pass'] else 'FAIL'}  {name}: {detail}")
    info = {
        "licensed": bool(licensed),
        "radarsimpy": str(getattr(radarsimpy, "__version__", "unknown")),
        "radarbench": rb.__version__,
        "python": platform.python_version(),
        "system": platform.platform(),
        "cases": report,
    }
    path = Path(folder) / "radarsimpy_check.json"
    path.write_text(json.dumps(info, indent=2))
    print(f"\n{sum(r['pass'] for r in report.values())} of {len(report)} passed. Report: {path}")
    return info


if __name__ == "__main__":
    main()
