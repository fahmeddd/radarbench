"""Moving radars on real recordings: does :mod:`radarbench.platform` predict what a radar that moves should see, and
does
:mod:`radarbench.egomotion` find the radar's own speed?

Docs: docs/validation.md, section 22. Bars: ``tests/evidence/moving_radar/bar.json`` and
``tests/evidence/moving_radar/egomotion_bar.json``. Results: ``tests/evidence/moving_radar/results.json``.

Two vehicles
------------
* **A car** (RadarScenes): four radars at the front corners, 0.7 to 0.9 m off the centre line and 3.7 to 3.9 m ahead
  of the point whose motion is logged. In a turn that arm swings the
  radars sideways.
* **A hand-carried rig** (ColoRadar): full 3-D motion, tilting included, logged at 10 Hz; the radar sits 17 cm from
  the logged point.

The check
---------
Everything that stands still must show the radial speed :math:`v_r = -\\mathbf v_{ant}\\cdot\\mathbf u`. The platform
gives :math:`\\mathbf v_{ant}` from the logged motion, the mounting angles and the arm; the direction :math:`\\mathbf
u` is the radar's own. The difference to the measured Doppler is the score. Chance: the same detections with the
motion of another moment. """

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..platform import Platform, attitude_from_matrix, relative_geometry, stationary_radial_velocity
from . import radarscenes as rs
from .evidence import Verdict
from .evidence import load as load_evidence

SMOOTH_S = 0.5  # s, for both logs
# RadarScenes: the odometry runs behind the radars by about this much (found on sequences 1, 10 and 100, section 3 of
# the page)
CAR_LAG_S = -0.12
MOVING_MPS = 1.0  # car: only scans above this speed are scored
TURNING_DEG_S = 5.0
SPEED_ERROR, ANGLE_ERROR_DEG = (
    0.03,
    0.3,
)  # what car radars' data sheets state (section 21): allowed error = 0.03 m/s + speed x 0.3 deg in radians
BARS = {
    "platform": "tests/evidence/moving_radar/bar.json",
    "ego": "tests/evidence/moving_radar/egomotion_bar.json",
    "platform2": "tests/evidence/moving_radar/bar2.json",
}
COLS = ("timestamp", "sensor_id", "range_sc", "azimuth_sc", "vr", "vr_compensated", "x_seq", "y_seq", "label_id")


def bar(which: str) -> dict:
    return load_evidence(BARS[which])


def reduce_sequence(radar_data, odometry, scenes: dict) -> dict:
    """The parts of a RadarScenes recording used here, flat (to be stored with ``numpy.savez``)."""
    items = sorted(scenes["scenes"].items(), key=lambda kv: int(kv[0]))
    return {
        **{
            f"r_{c}": (
                radar_data[c]
                if c in ("timestamp",)
                else radar_data[c].astype(np.int8 if c in ("sensor_id", "label_id") else np.float32)
            )
            for c in COLS
        },
        **{f"o_{c}": odometry[c] for c in ("timestamp", "x_seq", "y_seq", "yaw_seq", "vx", "yaw_rate")},
        "s_timestamp": np.array([int(k) for k, _ in items], np.int64),
        "s_sensor_id": np.array([v["sensor_id"] for _, v in items], int),
        "s_start": np.array([v["radar_indices"][0] for _, v in items], int),
        "s_end": np.array([v["radar_indices"][1] for _, v in items], int),
    }


def load(path) -> dict:
    """A reduced recording (``.npz``) or a dataset folder -> the layout of
    :func:`radarbench.validation.radarscenes.load_sequence`."""
    path = Path(path)
    if path.is_dir():
        return rs.load_sequence(path)
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    return {
        "name": path.stem,
        "radar": {k[2:]: v for k, v in d.items() if k[0] == "r"},
        "odometry": {k[2:]: v for k, v in d.items() if k[0] == "o"},
        "scenes": {k[2:]: v for k, v in d.items() if k[0] == "s"},
    }


# ------------------------------------------------------------------------------------------------ the car


def car(seq: dict, smooth_s: float | None = SMOOTH_S) -> tuple[Platform, np.ndarray]:
    """The logged motion as a :class:`~radarbench.platform.Platform` (world: x = -y_seq, y = x_seq; the car faces +y
    at yaw 0), and its sample times (s)."""
    o = seq["odometry"]
    t = (o["timestamp"] - o["timestamp"][0]) * 1e-6
    keep = np.r_[True, np.diff(t) > 1e-4]
    yaw = np.degrees(np.unwrap(o["yaw_seq"].astype(float)))[keep]
    p = np.column_stack([-o["y_seq"].astype(float), o["x_seq"].astype(float)])[keep]
    return Platform.from_samples(t[keep], p, np.column_stack([yaw, 0 * yaw, 0 * yaw]), smooth_s=smooth_s), t[keep]


def on_car(base: Platform, mount: dict, arm: bool = True) -> Platform:
    return base.mounted(
        yaw_deg=float(np.degrees(mount["yaw"])), lever_arm=(-mount["y"], mount["x"], 0.0) if arm else (0.0, 0.0, 0.0)
    )


def score_car(seq: dict, sensors: dict, every: int = 5) -> dict:
    """Per detection of the static surroundings (every ``every``-th): speed errors of the platform's prediction, of
    the dataset's own compensation, without the arm, and by chance; whether the car was turning; and how far the
    platform's world position is from the dataset's."""
    base, to = car(seq)
    r = seq["radar"]
    i = np.flatnonzero((r["label_id"] == rs.STATIC_LABEL) & np.isfinite(r["vr"]) & np.isfinite(r["vr_compensated"]))[
        ::every
    ]
    t = (r["timestamp"][i] - seq["odometry"]["timestamp"][0]) * 1e-6
    ok = (t + CAR_LAG_S > to[2]) & (t < to[-3])
    i, t = i[ok], t[ok]
    az = -np.degrees(r["azimuth_sc"][i].astype(float))
    span = to[-3] - to[2]
    other = to[2] + (t - to[2] + span / 3) % span
    pred, no_arm, luck, place = (np.empty(len(i)) for _ in range(4))
    for sid, m in sensors.items():
        k = r["sensor_id"][i] == sid
        if not k.any():
            continue
        full = on_car(base, m)
        pred[k] = stationary_radial_velocity(full, t[k] + CAR_LAG_S, az[k])
        no_arm[k] = stationary_radial_velocity(on_car(base, m, False), t[k] + CAR_LAG_S, az[k])
        luck[k] = stationary_radial_velocity(full, other[k], az[k])
        a, d = np.radians(az[k]), r["range_sc"][i][k].astype(float)
        w = full.point_antenna_to_world(np.column_stack([d * np.sin(a), d * np.cos(a), 0 * d]), t[k])
        place[k] = np.hypot(w[:, 0] + r["y_seq"][i][k], w[:, 1] - r["x_seq"][i][k])
    vr = r["vr"][i].astype(float)
    speed = np.linalg.norm(base.velocity(t + CAR_LAG_S), axis=1)
    turn = np.abs(np.degrees(base.angular_velocity(t + CAR_LAG_S)[:, 2]))
    go = speed > MOVING_MPS
    return {
        "error": (vr - pred)[go],
        "no_arm": (vr - no_arm)[go],
        "chance": (vr - luck)[go],
        "dataset": r["vr_compensated"][i].astype(float)[go],
        "turning": (turn > TURNING_DEG_S)[go],
        "place": place,
        "relative": ((vr - pred) / (SPEED_ERROR + speed * np.radians(ANGLE_ERROR_DEG)))[go],
        "seconds_moving": float(
            np.sum(np.linalg.norm(base.velocity(to), axis=1) > MOVING_MPS) * np.median(np.diff(to))
        ),
    }


def score_ego(seq: dict, sensors: dict, every: int = 3) -> dict:
    """Per scan (every ``every``-th): the radar's speed estimated from that scan alone against the odometry moved to
    the radar, whether the estimator called itself sure, and the stationary/moving decisions against the labels."""
    from ..egomotion import classify_stationary, estimate_ego_velocity

    base, to = car(seq)
    sc, r = seq["scenes"], seq["radar"]
    t = (sc["timestamp"] - seq["odometry"]["timestamp"][0]) * 1e-6 + CAR_LAG_S
    plats = {sid: on_car(base, m) for sid, m in sensors.items()}
    rows, votes = [], np.zeros((2, 2))
    span = to[-3] - to[2]
    for k in range(0, len(t), every):
        if not to[2] < t[k] < to[-3]:
            continue
        s, p = slice(sc["start"][k], sc["end"][k]), plats[int(sc["sensor_id"][k])]
        det = {"angle_deg": -np.degrees(r["azimuth_sc"][s].astype(float)), "velocity": r["vr"][s].astype(float)}
        if len(det["velocity"]) < 4:
            continue
        true = p.world_to_antenna(p.antenna_velocity(t[k]), t[k])[:2]
        far = to[2] + (t[k] - to[2] + span / 3) % span
        luck = p.world_to_antenna(p.antenna_velocity(far), far)[:2]
        est = estimate_ego_velocity(det, dims=2, velocity_std=0.1, angle_std_deg=1.0, rng=0)
        v = np.asarray(est.velocity) if est.ok else np.full(2, np.nan)
        rows.append(
            (
                np.linalg.norm(true),
                np.linalg.norm(v) - np.linalg.norm(true),
                np.linalg.norm(luck) - np.linalg.norm(true),
                np.linalg.norm(v - true),
                float(est.ok),
            )
        )
        if est.ok:
            still = classify_stationary(det, est, velocity_std=0.1, angle_std_deg=1.0).stationary
            moves = (r["label_id"][s] != rs.STATIC_LABEL) & (np.abs(r["vr_compensated"][s]) > 1.0)
            idle = r["label_id"][s] == rs.STATIC_LABEL
            votes += [[np.sum(idle & still), np.sum(idle & ~still)], [np.sum(moves & still), np.sum(moves & ~still)]]
    a = np.array(rows).reshape(-1, 5)
    return {"speed": a[:, 0], "error": a[:, 1], "chance": a[:, 2], "vector": a[:, 3], "ok": a[:, 4] > 0, "votes": votes}


# ------------------------------------------------------------------------------------------------ the rig

SWAP = np.array(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
)  # ColoRadar (forward, left, up) -> RadarBench (right, forward, up)


def rig(rec, smooth_s: float | None = SMOOTH_S, arm: bool = True) -> Platform:
    """A ColoRadar recording's logged poses as a :class:`~radarbench.platform.Platform` with the single-chip radar's
    mounting."""
    t, p, rot = rec._poses
    att = np.unwrap(np.column_stack(attitude_from_matrix(SWAP @ rot(t).as_matrix() @ SWAP.T)), axis=0)
    a, m = rec.radar_mount
    y, pitch, roll = (float(np.degrees(v)) for v in attitude_from_matrix(SWAP @ m.as_matrix() @ SWAP.T))
    return Platform.from_samples(
        t,
        p @ SWAP.T,
        np.degrees(att),
        smooth_s=smooth_s,
        mount_yaw_deg=y,
        mount_pitch_deg=pitch,
        mount_roll_deg=roll,
        lever_arm=tuple(SWAP @ a) if arm else (0.0, 0.0, 0.0),
    )


def score_rig(rec, every: int = 1) -> dict:
    """Per point of :func:`radarbench.points3d.points_3d`: speed errors as for the car, and whether a lidar surface
    is within 0.3 m of where the platform puts the point in the world (chance: put there with another moment's pose).
    Per frame: the radar's own 3-D velocity estimated from the points alone, against the poses. Per lidar return: how
    far :func:`~radarbench.platform.relative_geometry` is from the separate code of
    :mod:`radarbench.validation.point_cloud_coloradar`."""
    from scipy.spatial import cKDTree

    from ..egomotion import estimate_ego_velocity
    from ..points3d import points_3d
    from .point_cloud_coloradar import RANGE, waveform

    wf, frames = waveform(), rec.frames[::every]
    full, bare, exact = rig(rec), rig(rec, arm=False), rig(rec, None)
    tree = cKDTree(rec.surface_map @ SWAP.T)
    times = np.array([rec.radar_time(k) for _, k in frames])
    out: dict = {n: [] for n in ("error", "no_arm", "chance", "hit", "hit_chance", "d_range", "d_angle", "own")}
    for j, (_, k) in enumerate(frames):
        c = points_3d(rec.raw(k), wf).cloud
        near = (c.range >= RANGE[0]) & (c.range < RANGE[1])
        az, el, v, n = c.azimuth_deg[near], c.elevation_deg[near], c.velocity[near], int(near.sum())
        t, far = np.full(n, times[j]), np.full(n, times[(j + len(frames) // 3) % len(frames)])
        out["error"].append(v - stationary_radial_velocity(full, t, az, el))
        out["no_arm"].append(v - stationary_radial_velocity(bare, t, az, el))
        out["chance"].append(v - stationary_radial_velocity(full, far, az, el))
        true, luck = (
            full.world_to_antenna(full.antenna_velocity(q), q)
            for q in (times[j], times[(j + len(frames) // 3) % len(frames)])
        )
        est = (
            estimate_ego_velocity(
                {"angle_deg": az, "elevation_deg": el, "velocity": v},
                dims=3,
                velocity_std=0.04,
                angle_std_deg=2.0,
                rng=0,
            )
            if n >= 8
            else None
        )
        sure = est is not None and est.ok
        out["own"].append(
            [[*(np.asarray(est.velocity) - true if sure else np.full(3, np.nan)), *(luck - true), float(sure)]]
        )
        p = np.column_stack([c.x, c.y, c.z])[near]
        for name, when in (("hit", t), ("hit_chance", far)):
            out[name].append(tree.query(exact.point_antenna_to_world(p, when))[0] < 0.3 if n else np.zeros(0, bool))
        if j % 10 == 0:
            w = rec.scan_world(rec.scan_index(k))[::20]
            g, other = relative_geometry(exact, w @ SWAP.T, 0 * w, np.full(len(w), times[j])), rec.to_radar(w, k)
            r = np.linalg.norm(other, axis=1)
            out["d_range"].append(np.abs(g.range - r))
            gap = np.linalg.norm(g.relative_position / g.range[:, None] - other / r[:, None], axis=1)
            out["d_angle"].append(np.degrees(2 * np.arcsin(np.clip(gap / 2, 0, 1))))
    return {n: np.concatenate(v) for n, v in out.items()}


# ------------------------------------------------------------------------------------------------ numbers and verdict


def _pooled(per_rec: list, stat, n_boot: int = 1000) -> dict:
    """``stat(list of recordings)`` with a 95 % interval from drawing whole recordings."""
    d = np.random.default_rng(0).integers(0, len(per_rec), (n_boot, len(per_rec)))
    b = [stat([per_rec[j] for j in i]) for i in d]
    return {
        "value": round(float(stat(per_rec)), 4),
        "ci": [round(float(q), 4) for q in np.nanpercentile(b, [2.5, 97.5])],
    }


def _thin(x, n: int = 4000):
    return x[:: max(1, len(x) // n)]


def _medians(scored: dict, key: str, mask: str | None = None) -> tuple[list, dict]:
    """|values| per recording, thinned evenly so that every recording counts the same."""
    v = [np.abs(s[key] if mask is None else s[key][s[mask]]) for s in scored.values()]
    v = [_thin(x) for x in v if len(x) >= 200]
    return v, _pooled(v, lambda a: np.median(np.concatenate(a)))


def platform_summary(cars: dict, rigs: dict) -> dict:
    out = {}
    for name, sc in (("car", cars), ("rig", rigs)):
        if not sc:
            out[name] = {"recordings": 0}
            continue
        out[name] = {
            "recordings": len(sc),
            "detections": int(sum(len(s["error"]) for s in sc.values())),
            "error": _medians(sc, "error")[1],
            "chance": _medians(sc, "chance")[1],
            "signed_median": round(float(np.median(np.concatenate([_thin(s["error"]) for s in sc.values()]))), 4),
            "each": {
                k: round(float(np.median(np.abs(s["error"]))), 4) if len(s["error"]) >= 200 else None
                for k, s in sc.items()
            },
        }
    pick = {k: s for k, s in cars.items() if s["turning"].sum() >= 200}
    pairs = [(_thin(np.abs(s["no_arm"][s["turning"]])), _thin(np.abs(s["error"][s["turning"]]))) for s in pick.values()]
    if all("relative" in s for s in cars.values()):
        out["car"].update(
            relative=_medians(cars, "relative")[1],
            each_relative={
                k: round(float(np.median(np.abs(s["relative"]))), 4)
                for k, s in cars.items()
                if len(s["relative"]) >= 200
            },
        )
    out["car"].update(
        turning_recordings=len(pick),
        dataset=_medians(cars, "dataset")[1],
        without_arm_over_with=_pooled(
            pairs, lambda a: np.median(np.concatenate([x for x, _ in a])) / np.median(np.concatenate([y for _, y in a]))
        ),
        place_median_m=round(float(np.median(np.concatenate([_thin(s["place"]) for s in cars.values()]))), 4),
        place_p99_m=round(float(np.quantile(np.concatenate([_thin(s["place"]) for s in cars.values()]), 0.99)), 4),
    )
    if not rigs:
        return out
    pairs = [(_thin(np.abs(s["no_arm"])), _thin(np.abs(s["error"]))) for s in rigs.values()]
    out["rig"].update(
        without_arm_over_with=_pooled(
            pairs, lambda a: np.median(np.concatenate([x for x, _ in a])) / np.median(np.concatenate([y for _, y in a]))
        ),
        surface_there=_pooled([s["hit"] for s in rigs.values()], lambda a: np.mean(np.concatenate(a))),
        surface_there_minus_chance=_pooled(
            [s["hit"].astype(float) - s["hit_chance"] for s in rigs.values()], lambda a: np.mean(np.concatenate(a))
        ),
        range_vs_separate_code_p99_m=round(
            float(np.quantile(np.concatenate([s["d_range"] for s in rigs.values()]), 0.99)), 4
        ),
        direction_vs_separate_code_p99_deg=round(
            float(np.quantile(np.concatenate([s["d_angle"] for s in rigs.values()]), 0.99)), 4
        ),
    )
    return out


def ego_summary(scored: dict, rigs: dict) -> dict:
    def rmse(first):
        return lambda a: float(np.sqrt(np.nanmean(np.concatenate(a)[:, first] ** 2)))

    own = [s["own"] for s in rigs.values()]
    axes = {
        n: {"rmse": _pooled(own, rmse(i)), "chance": _pooled(own, rmse(i + 3))["value"]}
        for i, n in enumerate(("sideways", "forward", "up"))
    }
    go = {
        k: {n: v[s["ok"] & (s["speed"] > MOVING_MPS)] for n, v in s.items() if n != "votes"} for k, s in scored.items()
    }
    votes = [s["votes"] for s in scored.values()]
    rec = {k: s for k, s in scored.items() if (s["speed"] > MOVING_MPS).sum() >= 50}
    big = [np.abs(s["error"]) > 0.5 for s in go.values() if len(s["error"])]
    return {
        "rig": {
            "recordings": len(rigs),
            "frames": int(sum(len(o) for o in own)),
            "usable_share": _pooled(own, lambda a: np.mean(np.concatenate(a)[:, 6])),
            **axes,
        },
        "recordings": len(scored),
        "scans": int(sum(len(s["ok"]) for s in scored.values())),
        "error": _medians(go, "error")[1],
        "chance": _medians(go, "chance")[1],
        "signed_median": round(float(np.median(np.concatenate([_thin(s["error"]) for s in go.values()]))), 4),
        "vector_error": _medians(go, "vector")[1],
        "each": {k: round(float(np.median(np.abs(go[k]["error"]))), 4) for k in rec},
        "usable_share": _pooled([s["ok"] for s in scored.values()], lambda a: np.mean(np.concatenate(a))),
        "off_by_half_mps_share": _pooled(big, lambda a: np.mean(np.concatenate(a))),
        "still_called_still": _pooled(votes, lambda a: np.sum(a, axis=0)[0, 0] / np.sum(a, axis=0)[0].sum()),
        "moving_called_moving": _pooled(votes, lambda a: np.sum(a, axis=0)[1, 1] / max(np.sum(a, axis=0)[1].sum(), 1)),
    }


def judge(s: dict, which: str) -> list[tuple[str, bool, float, float]]:
    r, verdict = dict(bar(which)["rules"]), Verdict()
    if which.startswith("platform") and not s["rig"]["recordings"]:
        r.pop("rig")

    low, high = verdict.at_least, verdict.at_most

    if which.startswith("platform"):
        for n in ("car", "rig"):
            if n not in r:  # the second bar's held-out step has no rig
                continue
            q, m = r[n], s[n]
            if "relative_high" in q:
                high(
                    f"{n}: |speed error| over what the speed allows, median, high",
                    m["relative"]["ci"][1],
                    q["relative_high"],
                )
                for k, v in m["each_relative"].items():
                    high(f"{n} {k}: |speed error| over what the speed allows", v, q["relative_each"])
            else:
                high(f"{n}: |speed error| median, high", m["error"]["ci"][1], q["error_high"])
            low(
                f"{n}: chance median, low, over the error",
                m["chance"]["ci"][0] / m["error"]["value"],
                q["chance_over_error_low"],
            )
            high(f"{n}: signed median", abs(m["signed_median"]), q["bias"])
            low(
                f"{n}: error without the arm over with it, low", m["without_arm_over_with"]["ci"][0], q["arm_ratio_low"]
            )
            for k, v in m["each"].items():
                if v is not None and "error_each" in q:
                    high(f"{n} {k}: |speed error| median", v, q["error_each"])
        high(
            "car: |speed error| over the dataset's own",
            s["car"]["error"]["value"] / s["car"]["dataset"]["value"],
            r["car"]["over_dataset"],
        )
        high("car: position against the dataset's, median", s["car"]["place_median_m"], r["car"]["place_median_m"])
        high("car: position against the dataset's, 99 %", s["car"]["place_p99_m"], r["car"]["place_p99_m"])
        if "rig" not in r or not s["rig"].get("recordings"):
            return [v for v in verdict.rules if not v[0].startswith("rig")]
        low(
            "rig: surface where the platform puts the point, minus chance, low",
            s["rig"]["surface_there_minus_chance"]["ci"][0],
            r["rig"]["surface_minus_chance_low"],
        )
        high(
            "rig: range against separate code, 99 %", s["rig"]["range_vs_separate_code_p99_m"], r["rig"]["range_p99_m"]
        )
        high(
            "rig: direction against separate code, 99 %",
            s["rig"]["direction_vs_separate_code_p99_deg"],
            r["rig"]["direction_p99_deg"],
        )
        return verdict.rules
    high("|speed error| median, high", s["error"]["ci"][1], r["error_high"])
    low("chance median, low, over the error", s["chance"]["ci"][0] / s["error"]["value"], r["chance_over_error_low"])
    high("signed median", abs(s["signed_median"]), r["bias"])
    low("usable scans, low", s["usable_share"]["ci"][0], r["usable_low"])
    high("scans off by more than 0.5 m/s, high", s["off_by_half_mps_share"]["ci"][1], r["off_by_half_mps_high"])
    low("still points called still, low", s["still_called_still"]["ci"][0], r["still_low"])
    low("moving points called moving, low", s["moving_called_moving"]["ci"][0], r["moving_low"])
    for k, v in s["each"].items():
        high(f"{k}: |speed error| median", v, r["error_each"])
    low("rig: usable frames, low", s["rig"]["usable_share"]["ci"][0], r["rig_usable_low"])
    for n in ("forward", "sideways", "up"):
        high(f"rig, 3-D: {n} error, root mean square", s["rig"][n]["rmse"]["value"], r["rig_rmse"][n])
        high(
            f"rig, 3-D: {n} error over chance",
            s["rig"][n]["rmse"]["value"] / s["rig"][n]["chance"],
            r["rig_over_chance"],
        )
    return verdict.rules
