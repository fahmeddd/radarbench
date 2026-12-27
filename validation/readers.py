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


def distance_covered(t, r, v, span, gap=0.5) -> np.ndarray:
    """Rows ``(change in range, Doppler added up over the same time, seconds)`` for back-to-back stretches of ``span`` s.

    An object metres long is not seen at the same spot every time, so its range jumps about. Over a longer stretch those
    jumps matter less: they do not grow, the distance covered does. Each end is the median of its first or last fifth.
    A stretch with a hole longer than ``gap`` seconds is left out.

    A radar can tell speeds apart only up to a limit; faster ones wrap round to a wrong value. Radars that change their
    pulse timing do so in some scans and not in others, so each speed is replaced by the median of nine scans in a row.
    """
    t, r, v = (np.asarray(x, float) for x in (t, r, v))
    if len(v) >= 9:
        v = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(v, 4, mode="edge"), 9), axis=1)
    out, i = [], 0
    while i < len(t):
        k = np.flatnonzero((t >= t[i]) & (t <= t[i] + span))
        if len(k) >= 10 and np.ptp(t[k]) >= 0.9 * span and np.diff(t[k]).max() <= gap:
            n = max(1, len(k) // 5)
            a, b = k[:n], k[-n:]
            ta, tb = t[a].mean(), t[b].mean()
            way = np.r_[0, np.cumsum(np.diff(t[k]) * 0.5 * (v[k][1:] + v[k][:-1]))]
            out.append((np.median(r[b]) - np.median(r[a]), np.interp(tb, t[k], way) - np.interp(ta, t[k], way), tb - ta))
            i = k[-1] + 1
        else:
            i += 1
    return np.array(out).reshape(-1, 3)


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


# ------------------------------------------------------------------ second round (tests/evidence/readers/bar2.json)
def compare(stretches, fast) -> dict:
    """Range against Doppler over whole stretches: median difference (m/s), and the direction of those above ``fast`` m/s."""
    d = np.concatenate([np.zeros((0, 3)), *stretches])
    far, way = d[:, 0] / d[:, 2], d[:, 1] / d[:, 2]
    quick = np.abs(way) > fast
    return {
        "stretches": len(d),
        "median_error": float(np.median(np.abs(far - way))) if len(d) else float("nan"),
        "leaving": int(np.sum(quick & (way > 0))),
        "coming": int(np.sum(quick & (way < 0))),
        "direction_right": float(np.mean(np.sign(far[quick]) == np.sign(way[quick]))) if quick.any() else float("nan"),
    }


def radarscenes_again(path) -> tuple[dict, list]:
    """One recording: speeds over ground from the reader's output against the publishers' own, and movers over 2 s."""
    import json

    import h5py

    with h5py.File(path, "r") as h5:
        odo = h5["odometry"][()]
    sensors = Path(path).parent.with_name("sensors.json")
    mounts, to = json.loads(sensors.read_text()), odo["timestamp"] * 1e-6
    off, sign, tracks = [], [], {}
    for fr in open_recording(path, device="radarscenes", sensors_json=sensors):
        m, e, pc = mounts[f"radar_{fr.meta['sensor_id']}"], fr.meta["point_extras"], fr.points
        vx, w = np.interp(fr.t, to, odo["vx"]), np.interp(fr.t, to, odo["yaw_rate"])
        ahead, left = vx - w * m["y"], w * m["x"]
        c, s = np.cos(m["yaw"]), np.sin(m["yaw"])
        r = np.hypot(pc.x, pc.y)
        expect = -(pc.x * (s * ahead - c * left) + pc.y * (c * ahead + s * left)) / np.maximum(r, 1e-9)
        off.append(np.abs(pc.velocity - expect - e["vr_compensated"]))
        still = (np.abs(e["vr_compensated"]) < 0.5) & (np.abs(expect) > 2)
        sign.append((np.sign(pc.velocity) == np.sign(expect))[still])
        for one in np.unique(e["track_id"][e["label_id"] != 11]):
            if len(one):
                k = e["track_id"] == one
                tracks.setdefault((one, fr.meta["sensor_id"]), []).append((fr.t, np.median(r[k]), np.median(pc.velocity[k])))
    off, sign = np.concatenate(off), np.concatenate(sign)
    a = {"points": len(off), "median": float(np.median(off)), "p99": float(np.quantile(off, 0.99))}
    a |= {"standing": len(sign), "sign_right": float(sign.mean()) if len(sign) else float("nan")}
    return a, [distance_covered(*np.array(x).T, 2.0) for x in tracks.values()]


def matlab_again(seq, every=2) -> tuple[np.ndarray, list]:
    """One TI recording: nearest detection minus the camera's range, and each labelled object over 1 s."""
    from . import raw_adc_awr1843 as ti

    wf = ti.waveform()
    pipe, off, tracks = rb.RadarPipeline(wf), [], {}
    labels = ti.read_labels(seq)
    for k in sorted(labels)[::every]:
        f = Path(seq) / "radar_raw_frame" / f"{k - ti.CONVENTIONS['frame_offset']:06d}.mat"
        if not f.is_file():
            continue
        (fr,) = open_recording(f, device="matlab", waveform=wf, variable="adcData", dims=("fast", "pulse", "rx", "tx"))
        found = pipe.process(fr.raw).detections
        ranges = [np.hypot(x, y) for _, _, x, y in labels[k]]
        for i, (one, _, x, y) in enumerate(labels[k]):
            if any(abs(ranges[i] - q) < 4 for j, q in enumerate(ranges) if j != i):
                continue
            az = np.degrees(np.arctan2(x, y))
            near = [d for d in found if abs(d.range - ranges[i]) < 2 and abs(d.angle_deg - az) < 20]
            if near:
                off.append(min((d.range - ranges[i] for d in near), key=abs))
                best = max(near, key=lambda d: d.power)
                tracks.setdefault(one, []).append((k / ti.FPS, best.range, best.velocity))
    return np.array(off), [distance_covered(*np.array(x).T, 1.0) for x in tracks.values()]
