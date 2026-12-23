"""Angle methods on real TI AWR1843 data with camera truth: single objects, pairs, and their speeds.

This is the real-data part of the bar in ``tests/evidence/beamforming/bar.json`` (docs/validation.md, section
11). It reuses the reader, conventions, pair rule, snapshot choice, channel phase correction and
camera-to-radar map of :mod:`radarbench.validation.two_target_angle` (commit a29ca90) unchanged, and
adds:

* **single objects** (:func:`collect_singles`): every isolated moving object in every label frame of
  a recording; the angle snapshot is the strongest cell and its 3 x 3 range-Doppler neighbours, as
  the pipeline's angle stage takes it; the camera-to-radar map is fitted on even label frames and the
  objects are scored on odd ones;
* **speed for the same objects** (the owner's standing rule): for a single object the strongest cell
  near its labelled range and speed; for a pair, :func:`pair_velocities` separates the two objects by
  least squares toward the two estimated angles and takes each one's strongest speed cell;
* **intervals over independent units** (:func:`cluster_ci`): bootstrap over objects (singles) or
  object pairs (pairs), since 30 frames of the same person are not 30 people.

Everything is computed from the range-Doppler cube of :func:`rd_cube`, which is exactly the cube the
standard pipeline hands to its angle stage (without running CFAR, to save time).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from . import raw_adc_awr1843 as gao
from . import two_target_angle as tta

HALF_BEAM_DEG = 0.5 * np.degrees(2.0 / 8)  # 7.16 deg: half the AWR1843 virtual array's beamwidth
CHANCE_SHIFT = 210  # label frames (7 s)


def rd_cube(pipe, raw) -> np.ndarray:
    """The range-Doppler cube ``(n_channels, n_doppler, n_range)`` that ``pipe.process(raw)`` passes to
    its angle stage (TDM-MIMO regrouping, clutter stage, range and Doppler FFTs, MIMO Doppler
    compensation, channel calibration), without CFAR and detection."""
    from ..processing import doppler_process

    wf, s = pipe.wf, pipe.settings
    raw = np.asarray(raw)
    if hasattr(wf, "to_virtual"):
        raw = wf.to_virtual(raw)
    x = np.asarray(pipe.clutter_fn(raw, pipe._context()))
    rc = wf.range_compress(x, pipe.range_window, s.range_fft_size)
    rd = doppler_process(rc, s.doppler_window, s.doppler_fft_size or wf.n_pulses)
    if hasattr(wf, "compensate_doppler"):
        rd = wf.compensate_doppler(rd, pipe.velocity_axis)
    if s.channel_calibration is not None:
        rd = rd * np.asarray(s.channel_calibration)[:, None, None]
    return rd


def _window(rd, ra, va, r_lo, r_hi, v_lo, v_hi, min_abs_velocity=0.15):
    pw = np.sum(np.abs(rd) ** 2, axis=0)
    rm = (ra >= r_lo) & (ra <= r_hi)
    vm = (va >= v_lo) & (va <= v_hi) & (np.abs(va) > min_abs_velocity)
    return np.where(vm[:, None] & rm[None, :], pw, 0.0)


def pair_cells(rd, ra, va, r_lo, r_hi, v_lo, v_hi, n_cells: int = 27, min_abs_velocity: float = 0.15):
    """:func:`two_target_angle.pair_snapshots` (the same cells, same order) plus each cell's speed."""
    pw = _window(rd, ra, va, r_lo, r_hi, v_lo, v_hi, min_abs_velocity)
    idx = np.argsort(pw.ravel())[::-1][:n_cells]
    idx = idx[pw.ravel()[idx] > 0]
    d, r = np.unravel_index(idx, pw.shape)
    return rd[:, d, r].T, va[d]


def strongest_speed(rd, ra, va, r, v, dr: float = 0.5, dv: float = 1.5) -> float:
    """Speed (m/s) of the strongest moving cell within ``r +- dr`` m and ``v +- dv`` m/s."""
    pw = _window(rd, ra, va, r - dr, r + dr, v - dv, v + dv)
    if not np.any(pw > 0):
        return float("nan")
    d, _ = np.unravel_index(int(np.argmax(pw)), pw.shape)
    return float(va[d])


def _frames(seq_dir):
    return {int(p.stem): p for p in Path(seq_dir, "radar_raw_frame").glob("*.mat")}


def collect_pairs(seq_dir, cal, n_cells: int = 27) -> dict:
    """The a29ca90 pairs of one recording, with each snapshot cell's speed (for per-object velocity)."""
    from ..angle import estimate_angles

    wf, pipe = tta._pipeline()
    labels = gao.read_labels(seq_dir)
    files = _frames(seq_dir)
    off = gao.CONVENTIONS["frame_offset"]
    ra, va = pipe.range_axis, pipe.velocity_axis
    cache = {}

    def rd(k):
        if k not in cache:
            cache.clear()
            cache[k] = rd_cube(pipe, gao.read_frame(files[k])) * np.asarray(cal)[:, None, None]
        return cache[k]

    pairs, snaps, cell_v = [], [], []
    for p in tta.close_pairs(labels):
        k = p["frame"] + off
        if k not in files:
            continue
        r, v = p["range"], p["v"]
        x, cv = pair_cells(rd(k), ra, va, min(r) - 0.35, max(r) + 0.35, min(v) - 0.6, max(v) + 0.6, n_cells)
        pairs.append(p)
        snaps.append(x)
        cell_v.append(cv)
    radar, camera = [], []
    for o in tta.isolated_objects(labels, step=2):
        k = o["frame"] + off
        if k not in files:
            continue
        x = tta.neighbourhood_snapshots(rd(k), ra, va, o["range"] - 0.5, o["range"] + 0.5, o["v"] - 0.6, o["v"] + 0.6)
        radar.append(estimate_angles(x, wf, 1, "root_music", forward_backward=True)[0])
        camera.append(o["az"])
    return {
        "name": Path(seq_dir).name,
        "pairs": pairs,
        "snapshots": snaps,
        "cell_v": cell_v,
        "map": tta.fit_truth_map(np.array(radar), np.array(camera)),
    }


def collect_singles(seq_dir, cal) -> dict:
    """Every isolated moving object in every label frame: 3 x 3 snapshot, camera angle, labelled range rate,
    the radar's strongest-cell speed, and the camera map fitted on even label frames."""
    from ..angle import estimate_angles

    wf, pipe = tta._pipeline()
    labels = gao.read_labels(seq_dir)
    files = _frames(seq_dir)
    off = gao.CONVENTIONS["frame_offset"]
    ra, va = pipe.range_axis, pipe.velocity_axis
    by_frame = defaultdict(list)
    for o in tta.isolated_objects(labels, step=1):
        by_frame[o["frame"]].append(o)
    rows = []
    for f in sorted(by_frame):
        k = f + off
        if k not in files:
            continue
        rd = rd_cube(pipe, gao.read_frame(files[k])) * np.asarray(cal)[:, None, None]
        for o in by_frame[f]:
            x = tta.neighbourhood_snapshots(rd, ra, va, o["range"] - 0.5, o["range"] + 0.5, o["v"] - 0.6, o["v"] + 0.6)
            rows.append(
                {
                    "frame": f,
                    "uid": o["uid"],
                    "range": o["range"],
                    "az": o["az"],
                    "v": o["v"],
                    "x": x,
                    "v_radar": strongest_speed(rd, ra, va, o["range"], o["v"]),
                }
            )
    even = [r for r in rows if r["frame"] % 2 == 0]
    radar = [estimate_angles(r["x"], wf, 1, "root_music", forward_backward=True)[0] for r in even]
    return {
        "name": Path(seq_dir).name,
        "rows": rows,
        "map": tta.fit_truth_map(np.array(radar), np.array([r["az"] for r in even])),
    }


def cluster_ci(values, clusters, stat=np.median, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap interval of ``stat(values)``, resampling whole clusters (independent units)."""
    values = np.asarray(values, dtype=float)
    keys = np.asarray([str(c) for c in clusters])
    uniq = np.unique(keys)
    if len(values) == 0 or len(uniq) == 0:
        return (float("nan"), float("nan"))
    groups = [values[keys == u] for u in uniq]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        v = np.concatenate([groups[i] for i in pick])
        if len(v):
            stats.append(stat(v))
    return (float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5)))


def _estimate(x, k, kwargs):
    from ..angle import estimate_angles

    wf = gao.waveform()
    try:
        return np.sort(np.asarray(estimate_angles(x, wf, k, **kwargs), dtype=float))
    except (np.linalg.LinAlgError, ValueError):
        return np.array([])


def score_singles(collected: list[dict], methods: dict, tol: float = 3.0) -> dict:
    """Per method: median |angle error| over odd-frame objects (deg), its cluster interval (objects), the
    fraction within ``tol``, the false-peak rate (|error| > half a beamwidth), and chance levels."""
    rows, truth, keys, chance_truth = [], [], [], []
    for c in collected:
        b, a = c["map"]
        odd = [r for r in c["rows"] if r["frame"] % 2 == 1]
        frames = np.array([r["frame"] for r in odd])
        for i, r in enumerate(odd):
            rows.append(r)
            truth.append(b * r["az"] + a)
            keys.append((c["name"], r["uid"]))
            j = int(np.searchsorted(frames, r["frame"] + CHANCE_SHIFT)) % len(odd) if len(odd) else 0
            chance_truth.append(b * odd[j]["az"] + a)
    truth, chance_truth = np.array(truth), np.array(chance_truth)
    out = {"n_frames": len(rows), "n_objects": len(set(keys)), "methods": {}}
    for name, kw in methods.items():
        est = np.array([(e[0] if len(e) else np.nan) for e in (_estimate(r["x"], 1, kw) for r in rows)])
        err = est - truth
        ok = np.isfinite(err)
        ae = np.where(ok, np.abs(err), 180.0)  # no answer counts as a miss
        ch = np.abs(est - chance_truth)
        out["methods"][name] = {
            "median_abs_err": float(np.median(ae)),
            "ci": cluster_ci(ae, keys),
            "median_signed_err": float(np.nanmedian(err)),
            "within_tol": float(np.mean(ae <= tol)),
            "false_peak": float(np.mean(ae > HALF_BEAM_DEG)),
            "false_peak_ci": cluster_ci(ae > HALF_BEAM_DEG, keys, np.mean),
            "chance_median_abs_err": float(np.nanmedian(ch)),
            "chance_within_tol": float(np.nanmean(ch <= tol)),
        }
    v_true = np.array([r["v"] for r in rows])
    v_rad = np.array([r["v_radar"] for r in rows])
    ok = np.isfinite(v_rad) & np.isfinite(v_true)
    dv = (v_rad - v_true)[ok]
    vkeys = [k for k, o in zip(keys, ok) if o]
    sh = np.roll(v_true, -min(CHANCE_SHIFT, max(len(v_true) // 2, 1)))
    out["velocity"] = {
        "n": int(ok.sum()),
        "median_err": float(np.median(dv)) if len(dv) else float("nan"),
        "ci": cluster_ci(dv, vkeys),
        "median_abs_err": float(np.median(np.abs(dv))) if len(dv) else float("nan"),
        "chance_median_abs_err": float(np.nanmedian(np.abs(v_rad - sh))),
    }
    return out


def pair_velocities(x, cell_v, angles_deg) -> np.ndarray:
    """Per-object speed for a pair: least-squares split of every snapshot cell between the two estimated
    directions, then each object's strongest cell's speed."""
    from ..angle import cfg_steering

    wf = gao.waveform()
    if len(angles_deg) != 2:
        return np.full(2, np.nan)
    A = cfg_steering(wf, np.asarray(angles_deg)).T  # (M, 2)
    s = np.linalg.lstsq(A, np.asarray(x).T, rcond=None)[0]  # (2, n_cells)
    return np.asarray(cell_v)[np.argmax(np.abs(s) ** 2, axis=1)]


def score_pairs(collected: list[dict], methods: dict, tol: float = 3.0, seed: int = 0) -> dict:
    """Per method: separation rate (a29ca90 rule) with Wilson and cluster intervals and chance, false-peak
    rate, median |error| of frames with two answers, and per-object velocity error beside the error of the
    pair's labelled mean speed (an oracle baseline: it uses the truth)."""
    rng = np.random.default_rng(seed)
    truths, xs, cvs, keys, vtrue = [], [], [], [], []
    for c in collected:
        b, a = c["map"]
        for p, x, cv in zip(c["pairs"], c["snapshots"], c["cell_v"]):
            t = np.array([b * p["az"][0] + a, b * p["az"][1] + a])
            order = np.argsort(t)
            truths.append(t[order])
            vtrue.append(np.asarray(p["v"])[order])
            xs.append(x)
            cvs.append(cv)
            keys.append((c["name"], tuple(sorted(p["uids"]))))
    n = len(xs)
    offsets = rng.uniform(-20, 20, n)
    out = {"n_frames": n, "n_object_pairs": len(set(keys)), "methods": {}}
    for name, kw in methods.items():
        ok, ch, fp, errs, ekeys, dv, dvkeys, dv_base = [], [], [], [], [], [], [], []
        for i, (x, t) in enumerate(zip(xs, truths)):
            est = _estimate(x, 2, kw)
            g = tta.resolved(est, t[0], t[1], tol)[0]
            ok.append(g)
            ch.append(tta.resolved(est, t[0] + offsets[i], t[1] + offsets[i], tol)[0])
            fp.append(bool(len(est) and np.any(np.min(np.abs(est[:, None] - t[None, :]), axis=1) > HALF_BEAM_DEG)))
            if len(est) == 2:
                errs += list(np.abs(np.sort(est) - t))
                ekeys += [keys[i]] * 2
                v = pair_velocities(x, cvs[i], np.sort(est))
                dv += list(v - vtrue[i])
                dvkeys += [keys[i]] * 2
                dv_base += list(np.mean(vtrue[i]) - vtrue[i])
        ok, ch, fp = np.array(ok), np.array(ch), np.array(fp)
        k = int(ok.sum())
        out["methods"][name] = {
            "separation": k / n if n else float("nan"),
            "wilson": tta.wilson(k, n),
            "ci": cluster_ci(ok.astype(float), keys, np.mean),
            "chance": float(np.mean(ch)) if n else float("nan"),
            "false_peak": float(np.mean(fp)) if n else float("nan"),
            "false_peak_ci": cluster_ci(fp.astype(float), keys, np.mean),
            "two_answers": float(len(errs) / 2 / n) if n else float("nan"),
            "median_abs_err": float(np.median(errs)) if errs else float("nan"),
            "median_abs_err_ci": cluster_ci(errs, ekeys) if errs else (float("nan"), float("nan")),
            "velocity_median_err": float(np.median(dv)) if dv else float("nan"),
            "velocity_median_abs_err": float(np.median(np.abs(dv))) if dv else float("nan"),
            "velocity_abs_ci": cluster_ci(np.abs(dv), dvkeys) if dv else (float("nan"), float("nan")),
            "velocity_baseline_median_abs_err": float(np.median(np.abs(dv_base))) if dv_base else float("nan"),
        }
    return out


#: Methods scored on real data: the default, every ported method (default options) and RadarBench's
#: other methods; the a29ca90 variants are reported beside them.
DEFAULT = {"root_music (default)": dict(method="root_music")}
PORTED = {
    m: dict(method=m)
    for m in (
        "doatools_bartlett",
        "doatools_mvdr",
        "doatools_music",
        "min_norm",
        "doatools_root_music",
        "doatools_esprit",
        "esprit_tls",
        "cml",
        "aml",
        "wsf",
        "clean_sc",
        "srp_phat",
    )
}
OURS = {m: dict(method=m) for m in ("beamscan", "mvdr", "music", "esprit", "unitary_esprit", "iaa")}
A29CA90_VARIANTS = {
    "root_music, smoothing (a29ca90)": dict(method="root_music", smoothing=True),
    "unitary_esprit, smoothing (a29ca90)": dict(method="unitary_esprit", smoothing=True),
    "iaa + ML refine (a29ca90 best)": dict(method="iaa", refine=True),
    "wsf, smoothing": dict(method="wsf", smoothing=True),
    "aml, smoothing": dict(method="aml", smoothing=True),
}
ALL_METHODS = {**DEFAULT, **PORTED, **OURS, **A29CA90_VARIANTS}


def toeplitz_calibration(snapshot_sets, wf=None) -> np.ndarray:
    """Blind channel calibration (:func:`radarbench.calibration.estimate_calibration_toeplitz`, Paulraj &
    Kailath 1985) from many detections: the covariance of each snapshot set, scaled to unit trace so each
    detection counts once, averaged, then fitted; returned in the waveform's channel order."""
    from ..angle import _ula_order, covariance
    from ..calibration import estimate_calibration_toeplitz

    wf = wf or gao.waveform()
    order, _ = _ula_order(wf.positions)
    acc = 0
    for x in snapshot_sets:
        c = covariance(np.atleast_2d(x))[np.ix_(order, order)]
        tr = float(np.real(np.trace(c)))
        if tr > 0:
            acc = acc + c / tr
    c_sorted = estimate_calibration_toeplitz(acc)
    out = np.empty_like(c_sorted)
    out[order] = c_sorted
    return out / out[0]


def recalibrate(collected: list[dict], factor, refit_map: bool = True) -> list[dict]:
    """A copy of collected singles or pairs with every snapshot multiplied by ``factor`` (per channel, or a
    callable ``f(recording name) -> factor``); the singles' camera map is refitted (even frames)."""
    from copy import copy

    from ..angle import estimate_angles

    wf = gao.waveform()
    out = []
    for c in collected:
        f = factor(c["name"]) if callable(factor) else np.asarray(factor)
        c2 = copy(c)
        if "rows" in c:
            c2["rows"] = [dict(r, x=r["x"] * f[None, :]) for r in c["rows"]]
            if refit_map:
                even = [r for r in c2["rows"] if r["frame"] % 2 == 0]
                radar = [estimate_angles(r["x"], wf, 1, "root_music", forward_backward=True)[0] for r in even]
                c2["map"] = tta.fit_truth_map(np.array(radar), np.array([r["az"] for r in even]))
        else:
            c2["snapshots"] = [x * f[None, :] for x in c["snapshots"]]
        out.append(c2)
    return out
