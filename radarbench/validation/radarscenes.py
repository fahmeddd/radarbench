"""RadarScenes (Schumann et al. 2021): ego-velocity, stationary/moving test and
point-cloud classification on real 77 GHz automotive radar data.

First principles
----------------
**What the data are.** A car carries four radars at its front corners. Each
"scene" is one measurement of one radar: a list of detections, each with a
range, an azimuth angle, a radar cross section (RCS, how strongly it reflects)
and a radial velocity (the Doppler: how fast it moves along the line of
sight). Every detection is labelled by hand: static environment, or one of 11
kinds of moving object. The car's own speed ``vx`` and turn rate ``yaw_rate``
come from its wheel/inertial odometry.

**Ego velocity.** When the radar itself moves at velocity ``v``, every
*stationary* object appears to move at ``-v`` projected on its line of sight
``u``: ``v_r = -v . u``. One scan sees many stationary objects at different
angles, so ``v`` can be solved for (RadarBench: :func:`radarbench.egomotion.estimate_ego_velocity`).
The truth is the odometry, moved from the rear axle to the radar:
a point at ``r`` on a body that moves at ``v`` and turns at ``omega`` moves at
``v + omega x r`` (in 2-D: ``(vx - omega y, omega x)``), then rotated into the
radar's own frame by its mounting yaw.

**Frames and signs (checked against the data, see the tests).**

=======================  ===================================================
RadarScenes              RadarBench (:mod:`radarbench.egomotion`)
=======================  ===================================================
car: x forward, y left   radar: x right, y boresight (forward), z up
azimuth_sc: radians,     angle_deg: degrees, positive towards +x (right)
counter-clockwise        so ``angle_deg = -degrees(azimuth_sc)``
(to the left) from
boresight
vr: m/s, positive =      velocity: positive = moving away (same sign)
moving away
=======================  ===================================================

**Classification.** Points of one labelled object (its ``track_id``) seen by
any of the four radars within a short time window form one *cluster*; a few
physical numbers per cluster (how many points, how fast it moves over the
ground, how much its points' velocities differ, how strongly it reflects, how
big it is) feed RadarBench's pure-NumPy classifiers. The clusters come from
the dataset's own object labels ("oracle clustering"), so the scores measure
the classifier alone, not a clustering step.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from ._metrics import binary_scores, confusion_matrix, error_stats, per_class_scores

#: Label ids of the dataset (Readme): 0 car ... 11 static environment.
LABEL_NAMES = (
    "car",
    "large_vehicle",
    "truck",
    "bus",
    "train",
    "bicycle",
    "motorized_two_wheeler",
    "pedestrian",
    "pedestrian_group",
    "animal",
    "other_dynamic",
    "static",
)
STATIC_LABEL = 11

#: The five main classes (the mapping the dataset paper uses): label id -> class index.
MAIN_CLASSES = ("car", "large vehicle", "two-wheeler", "pedestrian", "pedestrian group")
MAIN_MAP = {0: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2, 7: 3, 8: 4}

FEATURE_NAMES = (
    "log_n_points",  # log10 of the number of points
    "mean_range",  # m (point count and extent depend on it)
    "ground_speed_mean",  # mean |ego-compensated radial velocity|, m/s
    "ground_speed_max",  # max |...|, m/s
    "velocity_spread",  # max - min of the compensated radial velocities, m/s (limbs, wheels)
    "velocity_std",  # their standard deviation, m/s
    "rcs_mean",  # dBsm
    "rcs_max",  # dBsm
    "rcs_std",  # dB
    "extent_major",  # m, 2 x rms spread along the main axis of the points
    "extent_minor",  # m, across it
    "max_distance",  # m, largest distance between two points
)


# ----------------------------------------------------------------------------- reading


def load_sensors(data_dir) -> dict:
    """``{sensor_id: {"x", "y", "yaw"}}`` from ``sensors.json`` (mounting w.r.t. the rear axle; m, rad)."""
    with open(Path(data_dir) / "sensors.json") as f:
        d = json.load(f)
    return {int(v["id"]): {"x": float(v["x"]), "y": float(v["y"]), "yaw": float(v["yaw"])} for v in d.values()}


_RADAR_COLS = (
    "timestamp",
    "sensor_id",
    "range_sc",
    "azimuth_sc",
    "rcs",
    "vr",
    "vr_compensated",
    "x_cc",
    "y_cc",
    "x_seq",
    "y_seq",
    "track_id",
    "label_id",
)


def load_sequence(seq_dir) -> dict:
    """Read one sequence: ``{"radar": {column: array}, "odometry": {column: array}, "scenes": {...}}``.

    ``scenes`` holds arrays sorted by time: ``timestamp``, ``sensor_id``,
    ``odometry_index``, ``start``, ``end`` (detections ``start:end`` belong to the scene).
    ``radar["track_id"]`` is an integer per detection (-1 = no track).
    """
    import h5py

    seq_dir = Path(seq_dir)
    with h5py.File(seq_dir / "radar_data.h5", "r") as f:
        rd = f["radar_data"][()]
        od = f["odometry"][()]
    radar = {}
    for c in _RADAR_COLS:
        if c == "track_id":
            _, inv = np.unique(rd[c], return_inverse=True)
            tid = inv.astype(np.int64)
            empty = rd[c] == b""
            radar[c] = np.where(empty, -1, tid)
        else:
            radar[c] = np.asarray(rd[c])
    odometry = {c: np.asarray(od[c]) for c in od.dtype.names}
    with open(seq_dir / "scenes.json") as f:
        sj = json.load(f)
    items = sorted(sj["scenes"].items(), key=lambda kv: int(kv[0]))
    scenes = {
        "timestamp": np.array([int(k) for k, _ in items], np.int64),
        "sensor_id": np.array([v["sensor_id"] for _, v in items], int),
        "odometry_index": np.array([v["odometry_index"] for _, v in items], int),
        "start": np.array([v["radar_indices"][0] for _, v in items], int),
        "end": np.array([v["radar_indices"][1] for _, v in items], int),
    }
    return {"name": seq_dir.name, "radar": radar, "odometry": odometry, "scenes": scenes}


# ----------------------------------------------------------------------------- frames


def sensor_velocity_truth(vx, yaw_rate, mount: dict) -> np.ndarray:
    """Odometry (rear axle) -> velocity of the radar in the RadarBench radar frame.

    ``v_s = v + omega x r`` in the car frame (x forward, y left), rotated into the
    sensor frame (x along boresight, y left of it) by ``-yaw``, then reordered to
    RadarBench's (x right, y boresight). Returns ``(n, 2)``.
    """
    vx = np.atleast_1d(np.asarray(vx, float))
    w = np.atleast_1d(np.asarray(yaw_rate, float))
    cx, cy = vx - w * mount["y"], w * mount["x"]
    c, s = math.cos(mount["yaw"]), math.sin(mount["yaw"])
    fwd = c * cx + s * cy
    left = -s * cx + c * cy
    return np.stack([-left, fwd], axis=-1)


def scene_detections(seq: dict, k: int) -> dict:
    """Detections of scene ``k`` as the dict that :mod:`radarbench.egomotion` takes."""
    s = slice(seq["scenes"]["start"][k], seq["scenes"]["end"][k])
    r = seq["radar"]
    return {"angle_deg": -np.degrees(r["azimuth_sc"][s].astype(float)), "velocity": r["vr"][s].astype(float)}


# ----------------------------------------------------------------------------- task A: ego velocity


def ego_velocity_validation(
    seq: dict,
    sensors: dict,
    *,
    velocity_std: float = 0.1,
    angle_std_deg: float = 1.0,
    moving_threshold: float = 0.5,
    min_detections: int = 4,
    max_scenes: int | None = None,
    stride: int = 1,
    odometry_lag_s: float = 0.0,
    rng=0,
) -> dict:
    """Run RadarBench's ego-velocity estimator on every scan of a sequence and score it.

    For each scan: estimate ``v_ego`` (2-D, RANSAC), compare with the odometry
    moved to that radar (vector error, speed error), then classify each
    detection stationary/moving with :func:`radarbench.egomotion.classify_stationary`
    and compare with (a) the dataset's labels (static environment vs the 11
    moving classes) and (b) the dataset's own ego-compensated velocity
    (``|vr_compensated| < moving_threshold`` = stationary).

    Also fits, per scan, the ego velocity *implied by the dataset's own
    compensation* (``vr - vr_compensated = -v . u``, least squares): a check of
    the frame conventions and of the odometry the dataset used.

    ``odometry_lag_s`` compares each scan with the odometry at
    ``scan time + odometry_lag_s`` (linear interpolation). On the sequences we
    checked, the radar speeds match the odometry best about 0.12 s *earlier*
    (``odometry_lag_s=-0.12``): a timing offset between the two sensors' clocks
    or filters, visible because the speed error is proportional to the car's
    acceleration. 0 = use the timestamps as recorded.

    Returns per-scan arrays and summary statistics (m/s).
    """
    from ..egomotion import classify_stationary, estimate_ego_velocity, line_of_sight

    sc, r, od = seq["scenes"], seq["radar"], seq["odometry"]
    idx = np.arange(len(sc["timestamp"]))[::stride]
    if max_scenes is not None:
        idx = idx[:max_scenes]
    n = len(idx)
    v_est = np.full((n, 2), np.nan)
    v_true = np.full((n, 2), np.nan)
    t_od = od["timestamp"].astype(float) * 1e-6
    t_scan = sc["timestamp"][idx].astype(float) * 1e-6 + odometry_lag_s
    vx_i = np.interp(t_scan, t_od, od["vx"].astype(float))
    w_i = np.interp(t_scan, t_od, od["yaw_rate"].astype(float))
    v_implied = np.full((n, 2), np.nan)
    sigma = np.full((n, 2), np.nan)
    quality = np.empty(n, dtype=object)
    n_det = np.zeros(n, int)
    stat_pred, stat_label, stat_comp = [], [], []
    for j, k in enumerate(idx):
        sid = int(sc["sensor_id"][k])
        v_true[j] = sensor_velocity_truth(vx_i[j], w_i[j], sensors[sid])[0]
        det = scene_detections(seq, k)
        n_det[j] = len(det["velocity"])
        if n_det[j] < min_detections:
            quality[j] = "skipped"
            continue
        s = slice(sc["start"][k], sc["end"][k])
        u = line_of_sight(np.radians(det["angle_deg"]), 0.0, 2)
        implied, *_ = np.linalg.lstsq(-u, (r["vr"][s] - r["vr_compensated"][s]).astype(float), rcond=None)
        v_implied[j] = implied
        est = estimate_ego_velocity(det, dims=2, velocity_std=velocity_std, angle_std_deg=angle_std_deg, rng=rng)
        quality[j] = est.quality
        if est.quality == "no_data":
            continue
        v_est[j] = est.velocity
        if np.all(np.isfinite(est.cov)):
            sigma[j] = est.std
        if est.ok:
            test = classify_stationary(det, est, velocity_std=velocity_std, angle_std_deg=angle_std_deg)
            stat_pred.append(test.stationary)
            stat_label.append(r["label_id"][s] == STATIC_LABEL)
            stat_comp.append(np.abs(r["vr_compensated"][s]) < moving_threshold)
    ok = quality == "ok"
    speed_true = np.linalg.norm(v_true, axis=1)
    speed_err = np.linalg.norm(v_est, axis=1) - speed_true
    vec_err = v_est - v_true
    implied_err = v_implied - v_true
    sp, sl, scmp = (np.concatenate(a) if a else np.zeros(0, bool) for a in (stat_pred, stat_label, stat_comp))
    moving_car = ok & (speed_true > 1.0)
    z = vec_err[ok] / sigma[ok]
    out = {
        "sequence": seq["name"],
        "n_scenes": n,
        "quality_counts": {q: int((quality == q).sum()) for q in sorted(set(quality.tolist()))},
        "speed_error_ok": error_stats(speed_err[ok]),
        "speed_error_ok_moving": error_stats(speed_err[moving_car]),
        "speed_error_all": error_stats(speed_err),
        "speed_outlier_fraction_ok": float(np.mean(np.abs(speed_err[ok]) > 0.5)) if ok.any() else np.nan,
        "odometry_lag_s": odometry_lag_s,
        "vx_right_error_ok": error_stats(vec_err[ok, 0]),
        "vy_boresight_error_ok": error_stats(vec_err[ok, 1]),
        "vector_error_rms_ok": float(np.sqrt(np.nanmean(np.sum(vec_err[ok] ** 2, axis=1)))) if ok.any() else np.nan,
        "normalised_error_rms_ok": [float(np.sqrt(np.nanmean(z[:, i] ** 2))) for i in range(2)] if ok.any() else [],
        "dataset_implied_vs_odometry": error_stats(np.linalg.norm(implied_err, axis=1)),
        "stationary_vs_labels": binary_scores(sl, sp),
        "stationary_vs_dataset_compensation": binary_scores(scmp, sp),
        "dataset_compensation_vs_labels": binary_scores(sl, scmp),
        "per_scene": {
            "index": idx,
            "sensor_id": sc["sensor_id"][idx],
            "v_est": v_est,
            "v_true": v_true,
            "v_implied": v_implied,
            "sigma": sigma,
            "quality": quality,
            "n_detections": n_det,
        },
    }
    return out


# ----------------------------------------------------------------------------- task B: classification


def _cluster_features(rng_m, vc, rcs, x, y) -> np.ndarray:
    n = len(vc)
    pts = np.column_stack([x, y])
    if n >= 2:
        c = np.cov(pts.T)
        lam = np.clip(np.linalg.eigvalsh(c), 0, None)
        major, minor = 2 * math.sqrt(lam[1]), 2 * math.sqrt(lam[0])
        d = (
            np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).max()
            if n <= 400
            else (np.ptp(pts, axis=0).max())
        )
    else:
        major = minor = d = 0.0
    av = np.abs(vc)
    return np.array(
        [
            math.log10(n),
            float(rng_m.mean()),
            float(av.mean()),
            float(av.max()),
            float(np.ptp(vc)),
            float(vc.std()),
            float(rcs.mean()),
            float(rcs.max()),
            float(rcs.std()),
            major,
            minor,
            float(d),
        ]
    )


def cluster_dataset(seq: dict, window_s: float = 0.25, min_points: int = 1) -> dict:
    """Oracle clusters of the moving objects: points with the same ``track_id``
    seen by any radar within one ``window_s`` time window.

    Returns ``{"X": (n, 12) features, "y": main-class index, "label_id",
    "track": per-sequence track index, "time": window start (s)}``. Objects of
    classes outside :data:`MAIN_CLASSES` (animal, other) are left out.
    """
    r = seq["radar"]
    keep = (r["track_id"] >= 0) & np.isin(r["label_id"], list(MAIN_MAP))
    t = (r["timestamp"][keep] - r["timestamp"].min()) * 1e-6
    win = np.floor(t / window_s).astype(np.int64)
    tid = r["track_id"][keep]
    key = tid * 10_000_000 + win
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    bounds = np.flatnonzero(np.diff(key_s)) + 1
    groups = np.split(order, bounds)
    cols = {c: r[c][keep] for c in ("range_sc", "vr_compensated", "rcs", "x_seq", "y_seq", "label_id")}
    X, y, lab, trk, tw = [], [], [], [], []
    for g in groups:
        if len(g) < min_points:
            continue
        labels = cols["label_id"][g]
        lid = int(np.bincount(labels).argmax())
        X.append(
            _cluster_features(
                cols["range_sc"][g].astype(float),
                cols["vr_compensated"][g].astype(float),
                cols["rcs"][g].astype(float),
                cols["x_seq"][g].astype(float),
                cols["y_seq"][g].astype(float),
            )
        )
        y.append(MAIN_MAP[lid])
        lab.append(lid)
        trk.append(int(tid[g[0]]))
        tw.append(float(win[g[0]] * window_s))
    return {
        "X": np.array(X).reshape(-1, len(FEATURE_NAMES)),
        "y": np.array(y, int),
        "label_id": np.array(lab, int),
        "track": np.array(trk, int),
        "time": np.array(tw),
    }


def _balanced_resample(y, rng, n_per_class: int | None = None) -> np.ndarray:
    classes = np.unique(y)
    counts = np.array([(y == c).sum() for c in classes])
    n = int(n_per_class or np.median(counts))
    return np.concatenate([rng.choice(np.flatnonzero(y == c), n, replace=(y == c).sum() < n) for c in classes])


def train_classifier(X, y, kind: str = "softmax", balance: bool = True, seed: int = 0):
    """Fit a RadarBench classifier (via :func:`radarbench.ml.train_numpy_classifier`) on cluster features.

    ``balance=True`` resamples every class present to the median class count, so the
    abundant class (cars) does not swamp the rare ones (pedestrians).
    """
    from ..ml import MLDataset, train_numpy_classifier

    X, y = np.asarray(X, float), np.asarray(y, int)
    if balance:
        sel = _balanced_resample(y, np.random.default_rng(seed))
        X, y = X[sel], y[sel]
    n = len(y)
    ds = MLDataset(
        X,
        y,
        np.full((n, 1, 6), np.nan),
        np.zeros(n, int),
        MAIN_CLASSES,
        "features",
        axes={"feature": np.array(FEATURE_NAMES)},
    )
    return train_numpy_classifier(ds, kind)


def evaluate_classifier(model, X, y, class_names: Sequence[str] = MAIN_CLASSES) -> dict:
    pred = model.predict(np.asarray(X, float))
    cm = confusion_matrix(y, pred, len(class_names))
    return {"confusion": cm, "scores": per_class_scores(cm, class_names), "pred": pred}


def baselines(y_train, y_test, class_names: Sequence[str] = MAIN_CLASSES) -> dict:
    """Honest reference points: always the most common training class, and random guessing by training priors."""
    k = len(class_names)
    major = int(np.bincount(y_train, minlength=k).argmax())
    cm_major = confusion_matrix(y_test, np.full(len(y_test), major), k)
    prior = np.bincount(y_train, minlength=k) / len(y_train)
    test_frac = np.bincount(y_test, minlength=k) / len(y_test)
    return {
        "majority_class": class_names[major],
        "majority": per_class_scores(cm_major, class_names),
        "prior_guess_accuracy": float((prior * test_frac).sum()),
        "chance_balanced_accuracy": 1.0 / max(int((test_frac > 0).sum()), 1),
    }


# ----------------------------------------------------------------------------- task A, part 2: tracked and multi-sensor


def vehicle_mounts(sensors: dict) -> dict:
    """RadarScenes mountings as :class:`radarbench.egomotion.SensorMount` (vehicle frame
    x right, y forward): ``x_rb = -y_rs``, ``y_rb = x_rs``; the yaw (counter-clockwise
    from forward) is the same in both."""
    from ..egomotion import SensorMount

    return {sid: SensorMount(-m["y"], m["x"], m["yaw"]) for sid, m in sensors.items()}


def group_scans(seq: dict, window_s: float = 0.06) -> list[list[int]]:
    """Group near-simultaneous scans (the four radars fire asynchronously): a group
    starts at a scan and takes the following scans of *other* radars within ``window_s``.

    In RadarScenes each radar scans every ~74 ms; radars 1 and 2 fire ~12 ms apart,
    then 4 and 3 ~35 ms later. A 20 ms window mostly pairs two radars; 60 ms
    groups all four in 97 % of groups (their scans then span up to ~55 ms, which the
    joint model treats as simultaneous)."""
    t = seq["scenes"]["timestamp"] * 1e-6
    sid = seq["scenes"]["sensor_id"]
    groups, k, n = [], 0, len(t)
    while k < n:
        g, seen = [k], {int(sid[k])}
        j = k + 1
        while j < n and t[j] - t[k] <= window_s and int(sid[j]) not in seen:
            g.append(j)
            seen.add(int(sid[j]))
            j += 1
        groups.append(g)
        k = j
    return groups


def _summ(err_speed, z, valid, extra=None):
    out = {
        "speed_error": error_stats(err_speed[valid]),
        "outlier_fraction": float(np.mean(np.abs(err_speed[valid]) > 0.5)) if valid.any() else np.nan,
        "n_valid": int(valid.sum()),
        "n_total": int(len(valid)),
    }
    zz = z[valid]
    out["normalised_error_rms"] = (
        [float(np.sqrt(np.nanmean(zz[:, i] ** 2))) for i in range(zz.shape[1])] if zz.size else []
    )
    out.update(extra or {})
    return out


def ego_motion_modes(
    seq: dict,
    sensors: dict,
    *,
    odometry_lag_s: float = 0.0,
    velocity_std: float = 0.1,
    angle_std_deg: float = 1.0,
    group_window_s: float = 0.06,
    min_detections: int = 4,
    max_scenes: int | None = None,
) -> dict:
    """Ego-motion from RadarScenes three ways, each scored against the odometry.

    * ``"per_scan"``: :func:`radarbench.egomotion.estimate_ego_velocity`, one radar, one scan.
    * ``"tracked"``: one :class:`~radarbench.egomotion.EgoVelocityTracker` per radar
      (scan-to-scan Kalman filter with a RANSAC prior); scored on its filtered output
      on every scan, including scans it coasts through (no usable detections);
      ``"tracked_accepted"`` only where the scan's estimate was accepted, and
      ``"tracked_where_per_scan_ok"`` on the same scans as ``"per_scan"``.
    * ``"multi_sensor"``: :func:`~radarbench.egomotion.estimate_ego_motion` on groups of
      near-simultaneous scans of different radars (vehicle velocity and yaw rate).
    * ``"multi_sensor_tracked"``: one joint ``EgoVelocityTracker(mounts)`` over the groups.

    Speed errors are ``|v_est| - |v_true|`` (m/s): at the radar for the
    single-radar modes, at the rear axle for the vehicle modes (where the truth
    has no sideways velocity). ``normalised_error_rms`` divides each component's
    error by the stated standard deviation (1 = honest uncertainty). Per-scene
    speed errors are returned too (``per_scene``) to look up individual scans.
    """
    from ..egomotion import EgoVelocityTracker, estimate_ego_motion, estimate_ego_velocity

    sc, od = seq["scenes"], seq["odometry"]
    t_od = od["timestamp"].astype(float) * 1e-6
    t_sc = sc["timestamp"].astype(float) * 1e-6
    vx_i = np.interp(t_sc + odometry_lag_s, t_od, od["vx"].astype(float))
    w_i = np.interp(t_sc + odometry_lag_s, t_od, od["yaw_rate"].astype(float))
    n = len(t_sc) if max_scenes is None else min(len(t_sc), int(max_scenes))
    kw = {"velocity_std": velocity_std, "angle_std_deg": angle_std_deg}
    truth = np.array([sensor_velocity_truth(vx_i[k], w_i[k], sensors[int(sc["sensor_id"][k])])[0] for k in range(n)])
    dets = [scene_detections(seq, k) for k in range(n)]

    # per scan and tracked (per radar)
    e_scan, z_scan, ok_scan = np.full(n, np.nan), np.full((n, 2), np.nan), np.zeros(n, bool)
    e_trk, z_trk, ok_trk = np.full(n, np.nan), np.full((n, 2), np.nan), np.zeros(n, bool)
    status = np.empty(n, dtype=object)
    trackers = {sid: EgoVelocityTracker(estimator=kw) for sid in sensors}
    for k in range(n):
        d = dets[k]
        few = len(d["velocity"]) < min_detections
        if not few:
            est = estimate_ego_velocity(d, dims=2, **kw)
            if est.ok:
                ok_scan[k] = True
                e_scan[k] = np.linalg.norm(est.velocity) - np.linalg.norm(truth[k])
                z_scan[k] = (est.velocity - truth[k]) / np.maximum(est.std, 1e-12)
        empty = {"angle_deg": np.zeros(0), "velocity": np.zeros(0)}
        step = trackers[int(sc["sensor_id"][k])].update(empty if few else d, t_sc[k])
        status[k] = step.status
        if np.all(np.isfinite(step.velocity)):
            ok_trk[k] = True
            e_trk[k] = np.linalg.norm(step.velocity) - np.linalg.norm(truth[k])
            sd = np.sqrt(np.clip(np.diag(step.cov)[:2], 1e-24, None))
            z_trk[k] = (step.velocity - truth[k]) / sd

    # multi-sensor (vehicle level, rear axle), per group and tracked
    mounts = vehicle_mounts(sensors)
    groups = [g for g in group_scans(seq, group_window_s) if max(g) < n]
    ng = len(groups)
    e_ms, z_ms, ok_ms = np.full(ng, np.nan), np.full((ng, 3), np.nan), np.zeros(ng, bool)
    e_mt, z_mt, ok_mt = np.full(ng, np.nan), np.full((ng, 3), np.nan), np.zeros(ng, bool)
    yaw_err_ms, yaw_err_mt = np.full(ng, np.nan), np.full(ng, np.nan)
    joint = EgoVelocityTracker(mounts, estimator=kw)
    crashes, tracker_crashes = [], []
    empty = {"angle_deg": np.zeros(0), "velocity": np.zeros(0)}
    for i, g in enumerate(groups):
        scans = {sid: empty for sid in mounts}
        for k in g:
            scans[int(sc["sensor_id"][k])] = dets[k]
        tg = float(np.mean(t_sc[g]))
        vx_t = float(np.interp(tg + odometry_lag_s, t_od, od["vx"].astype(float)))
        w_t = float(np.interp(tg + odometry_lag_s, t_od, od["yaw_rate"].astype(float)))
        x_true = np.array([0.0, vx_t, w_t])  # vehicle frame: x right, y forward
        if sum(len(s["velocity"]) for s in scans.values()) >= 3:
            try:
                est = estimate_ego_motion(scans, mounts, **kw)
            except np.linalg.LinAlgError:  # counted, reported as a failure of the estimator
                crashes.append(i)
                est = None
            if est is not None and est.ok:
                ok_ms[i] = True
                e_ms[i] = np.linalg.norm(est.velocity) - abs(vx_t)
                yaw_err_ms[i] = est.yaw_rate - w_t
                z_ms[i] = (est.state - x_true) / np.maximum(est.std, 1e-12)
        try:
            step = joint.update(scans, tg)
        except np.linalg.LinAlgError:
            tracker_crashes.append(i)
            continue
        if np.all(np.isfinite(step.velocity)):
            ok_mt[i] = True
            e_mt[i] = np.linalg.norm(step.velocity) - abs(vx_t)
            yaw_err_mt[i] = step.yaw_rate - w_t
            z_mt[i] = (np.array([*step.velocity, step.yaw_rate]) - x_true) / np.sqrt(
                np.clip(np.diag(step.cov), 1e-24, None)
            )
    group_of = np.full(n, -1)
    for i, g in enumerate(groups):
        group_of[g] = i
    return {
        "sequence": seq["name"],
        "odometry_lag_s": odometry_lag_s,
        "n_scenes": n,
        "n_groups": ng,
        "per_scan": _summ(e_scan, z_scan, ok_scan),
        "tracked": _summ(
            e_trk, z_trk, ok_trk, {"status_counts": {s: int((status == s).sum()) for s in sorted(set(status.tolist()))}}
        ),
        "tracked_accepted": _summ(e_trk, z_trk, ok_trk & np.isin(status, ["init", "ok", "reinit"])),
        "tracked_where_per_scan_ok": _summ(e_trk, z_trk, ok_trk & ok_scan),
        "multi_sensor": _summ(
            e_ms,
            z_ms,
            ok_ms,
            {"yaw_rate_error": error_stats(yaw_err_ms[ok_ms]), "linalg_errors": [groups[i] for i in crashes]},
        ),
        "multi_sensor_tracked": _summ(
            e_mt,
            z_mt,
            ok_mt,
            {"yaw_rate_error": error_stats(yaw_err_mt[ok_mt]), "linalg_errors": [groups[i] for i in tracker_crashes]},
        ),
        "per_scene": {
            "per_scan": e_scan,
            "tracked": e_trk,
            "status": status,
            "group": group_of,
            "multi_sensor": np.where(group_of >= 0, e_ms[np.maximum(group_of, 0)], np.nan),
            "multi_sensor_tracked": np.where(group_of >= 0, e_mt[np.maximum(group_of, 0)], np.nan),
        },
    }
