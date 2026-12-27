"""Do the file readers get range and velocity right on real files? (marks: ``tests/evidence/readers/bar.json``)

First principles
----------------
A radar measures range from the echo's delay and velocity from the phase that changes from pulse to pulse. In a
file these are different numbers. For one real object they are tied together all the same: its range has to change
exactly as fast as its velocity says, and in the same direction. So following a moving object tests a reader's
units, axis order and signs at once, without anyone having measured where the object was.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

import radarbench as rb
from radarbench.devices import open_recording

HALF = 0.32  # seconds each side over which a change in range is measured (three CARRADA frames), so 0.64 s in all


def _root() -> Path:
    return Path(os.environ["RADARBENCH_DATA_DIR"])


def range_against_doppler(t, r, v, half=HALF) -> np.ndarray:
    """Rows ``(change in range per second, mean Doppler)`` for every time with data all through +-``half`` seconds."""
    t, r, v = (np.asarray(x, float) for x in (t, r, v))
    out = []
    for i in range(len(t)):
        k = np.abs(t - t[i]) <= half + 1e-9
        if k.sum() >= 5 and np.ptp(t[k]) >= 1.7 * half and t[k].min() < t[i] < t[k].max():
            out.append((np.polyfit(t[k] - t[i], r[k], 1)[0], np.mean(v[k])))
    return np.array(out).reshape(-1, 2)


def summary(pairs, fast) -> dict:
    """Median disagreement (m/s) and how often the direction is right among those faster than ``fast``."""
    p = np.concatenate(pairs) if len(pairs) else np.zeros((0, 2))
    quick = np.abs(p[:, 1]) > fast
    right = np.sign(p[quick, 0]) == np.sign(p[quick, 1])
    return {
        "times": len(p),
        "median_error": float(np.median(np.abs(p[:, 0] - p[:, 1]))) if len(p) else float("nan"),
        "fast": int(quick.sum()),
        "direction_right": float(right.mean()) if quick.any() else float("nan"),
    }


def radarscenes(path) -> tuple[dict, dict]:
    """One ``radar_data.h5``: standing things against the car's own motion, and labelled movers against themselves."""
    import json

    import h5py

    with h5py.File(path, "r") as h5:
        odo = h5["odometry"][()]
    mounts = json.loads(Path(path).parent.with_name("sensors.json").read_text())
    to, still, sign, tracks = odo["timestamp"] * 1e-6, [], [], {}
    for fr in open_recording(path, device="radarscenes", sensors_json=Path(path).parent.with_name("sensors.json")):
        m, e, pc = mounts[f"radar_{fr.meta['sensor_id']}"], fr.meta["point_extras"], fr.points
        vx, w = np.interp(fr.t, to, odo["vx"]), np.interp(fr.t, to, odo["yaw_rate"])
        # the sensor's velocity in its own axes: x to the right, y straight ahead (the car's: x ahead, y left)
        ahead, left = vx - w * m["y"], w * m["x"]
        cy, sy = np.cos(m["yaw"]), np.sin(m["yaw"])
        u = np.array([-(-sy * ahead + cy * left), cy * ahead + sy * left])
        r = np.hypot(pc.x, pc.y)
        expect = -(pc.x * u[0] + pc.y * u[1]) / np.maximum(r, 1e-9)
        s = e["label_id"] == 11  # "static"
        still.append(np.abs(pc.velocity - expect)[s])
        sign.append((np.sign(pc.velocity) == np.sign(expect))[s & (np.abs(expect) > 2)])
        for one in np.unique(e["track_id"][~s]):
            k = e["track_id"] == one
            if len(one):
                tracks.setdefault((one, fr.meta["sensor_id"]), []).append((fr.t, np.median(r[k]), np.median(pc.velocity[k])))
    still, sign = np.concatenate(still), np.concatenate(sign)
    a = {"points": len(still), "median_error": float(np.median(still)), "direction_right": float(sign.mean())}
    return a, [range_against_doppler(*np.array(x).T) for x in tracks.values() if len(x) > 4]


def carrada(seq, **options) -> tuple[list, np.ndarray]:
    """One CARRADA recording through ``npy_maps``: range-against-Doppler pairs, and per labelled frame how far the
    object's strongest cell is from the nearest point that the radar's own processing reported there (m, m/s).

    Those points (``DOAPoints.csv``) are published in metres and m/s, so they also check the size of the cells.
    There, positive means approaching.
    """
    import csv

    from . import carrada as ca

    boxes, own = ca.read_boxes(seq), {}
    with open(Path(seq) / "DOAPoints.csv", newline="") as fh:
        for x in csv.DictReader(fh):
            r = float(np.hypot(float(x["Horizontal (m)"]), float(x["Depth (m)"])))
            own.setdefault(int(Path(x["frameIdx"]).stem), []).append((r, -float(x["Doppler-Velocity (m/s)"])))
    runs, off = [], []
    for fr in open_recording(Path(seq) / "range_doppler_numpy", device="npy_maps", frame_period=0.105, **options):
        k = int(Path(fr.meta["file"]).stem)
        if len(boxes.get(k, ())) != 1:
            continue
        r0, d0, r1, d1, _ = boxes[k][0]
        cell = fr.rd[r0 : r1 + 1, d0 : d1 + 1]
        i, j = np.unravel_index(np.argmax(cell), cell.shape)
        r, v = float(fr.rd_axes["range"][r0 + i]), float(fr.rd_axes["velocity"][d0 + j])
        runs.append((fr.t, r, v))
        if k in own:
            q = np.array(own[k]) - (r, v)
            off.append(q[np.argmin(np.hypot(q[:, 0] / 0.2, q[:, 1] / 0.42))])
    return [range_against_doppler(*np.array(runs).T)] if runs else [], np.array(off).reshape(-1, 2)


def matlab(seq, frames=None) -> tuple[list, np.ndarray]:
    """One TI AWR1843 recording through ``matlab`` and the pipeline: ``(pairs, detected minus labelled range)``."""
    from . import raw_adc_awr1843 as ti

    labels = {k: v for k, v in ti.read_labels(seq).items() if len(v) == 1}
    true = ti.truth(labels)
    wf = ti.waveform()
    pipe = rb.RadarPipeline(wf)
    pairs, off = [], []
    for k in sorted(labels)[:: max(1, len(labels) // frames) if frames else 1]:
        f = Path(seq) / "radar_raw_frame" / f"{k - ti.CONVENTIONS['frame_offset']:06d}.mat"
        if not f.is_file():
            continue
        r, az, rate = true[k]
        (fr,) = open_recording(f, device="matlab", waveform=wf, variable="adcData", dims=("fast", "pulse", "rx", "tx"))
        near = [d for d in pipe.process(fr.raw).detections if abs(d.range - r) < 2 and abs(d.angle_deg - az) < 20]
        if near:
            d = min(near, key=lambda d: abs(d.range - r))
            off.append(d.range - r)
            if np.isfinite(rate):
                pairs.append((rate, d.velocity))
    return [np.array(pairs).reshape(-1, 2)], np.array(off)
