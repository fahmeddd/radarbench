"""Checks of the truth itself, and scores beyond the first bar: heights by speed, uncut range errors, distances of
the literature."""

from __future__ import annotations

import math

import numpy as np

from .recordings import ALIGNMENT, BOARD_LAG, LEVEL_DEG, Alignment, Recording
from .scoring import (
    LIDAR_FOV_DEG,
    RANGE,
    V_OK,
    board_lag,
    candidate_quality_db,
    chains,
    direction,
    fit_alignment,
    frame_truth,
    polar,
)
from .statistics import N_BOOT, Table, draws, median_abs, ratio


def self_fitted_speed(rec: Recording, collected: dict) -> dict:
    """The speed errors again, with the rig's velocity fitted per frame to the radar's **own** points (robust least
    squares, frames with at least 20 points) instead of taken from the poses. Not a truth: it shows how much of the
    error is shared by all the points of a frame, which is what an error of the pose-derived velocity looks like."""
    p = Table([collected], "radarbench", candidate_quality_db())
    u, f = direction(p["az"], p["el"]), p["frame"].astype(int)
    pose = np.array([rec.radar_velocity(k) for _, k in rec.frames])
    vr = p["ev"] - np.sum(u * pose[f], axis=1)
    fit = np.full(len(f), np.nan)
    for i in np.unique(f):
        k = f == i
        if k.sum() < 20:
            continue
        a, b, w = u[k], vr[k], pose[i].copy()
        for width in (0.3, 0.2, 0.1, 0.06, 0.06, 0.06):
            g = np.exp(-0.5 * ((b + a @ w) / width) ** 2) + 1e-9
            w = np.linalg.solve((a * g[:, None]).T @ a + 1e-3 * np.eye(3), -(a * g[:, None]).T @ b + 1e-3 * w)
        fit[k] = b + a @ w
    ok = np.isfinite(fit)
    return {
        "median_abs_pose_mps": float(np.median(np.abs(p["ev"][ok]))),
        "median_abs_self_fitted_mps": float(np.median(np.abs(fit[ok]))),
    }


def _speeds(rec: Recording, collected: dict, chain: str):
    """The table of one recording, its unit directions, their mirror images about level, and the measured speeds."""
    p = Table([collected], chain, candidate_quality_db() if chain == "radarbench" else None)
    u = direction(p["az"], p["el"])
    m = direction(p["az"], 2 * LEVEL_DEG - p["el"])
    pose = np.array([rec.radar_velocity(k) for _, k in rec.frames])[p["frame"].astype(int)]
    return p, u, m, p["ev"] - np.sum(u * pose, axis=1), pose


def prechecks(paths) -> dict:
    """The bar's checks of the truth, per recording: board frames matched at each lag, and the mount fitted again
    from the board's own points."""
    out = {}
    for path in paths:
        rec = Recording(path)
        lag = board_lag(rec, step=1)
        a, _ = fit_alignment(rec)
        near = max(abs(a.yaw_deg - ALIGNMENT.yaw_deg), abs(a.pitch_deg - ALIGNMENT.pitch_deg)) <= 3
        out[rec.seq] = {
            "board_lag_share": {str(k): v for k, v in lag.items()},
            "fitted_yaw_deg": a.yaw_deg,
            "fitted_pitch_deg": a.pitch_deg,
            "tuning_alignment_kept": near,
            "passed": max(lag, key=lag.get) == BOARD_LAG and lag[BOARD_LAG] >= 0.9,
        }
    return out


def range_error_medians(collected: list, n_boot: int = N_BOOT) -> dict:
    """Median |range error| along the line of sight per chain, over all judged points and over those within 0.4 m, with the
    same two medians against another moment's scan (chance). The bar's rule was scored on the 0.4 m version."""
    out = {}
    for chain, q in (("radarbench", candidate_quality_db()), ("board", None)):
        t = Table(collected, chain, q)
        w = draws(t, n_boot)
        fov = t["in_fov"] > 0
        res = {}
        for name, col in (("", "los"), ("chance_", "los_chance")):
            res[f"{name}all"] = median_abs(t, t[col], fov, w)
            res[f"{name}within_0.4m"] = median_abs(t, t[col], fov & (np.abs(t[col]) < 0.4), w)
        out[chain] = res
    return out


def speed_check_of_heights(recs: list, collected: list, n_boot: int = N_BOOT) -> dict:
    """The bar's two "speed minus mirrored" rules taken apart: how far mirroring moves the predicted speed, the gain
    on the claims where it moves by more than twice :data:`V_OK`, and the gain with a slightly different truth
    alignment."""
    data = [_speeds(r, c, "radarbench") for r, c in zip(recs, collected)]
    t = Table(collected, "radarbench", candidate_quality_db())
    w = draws(t, n_boot)
    u, m, vr, pose = (np.concatenate([d[i] for d in data]) for i in (1, 2, 3, 4))
    gap = np.abs(np.sum((u - m) * pose, axis=1))

    def gain(v, mask):
        a, b = (np.abs(vr + np.sum(x * v, axis=1)) < V_OK for x in (u, m))
        return ratio(t.sums(a.astype(float) - b, mask), t.sums(1.0, mask), w)

    def velocity(**change):
        from dataclasses import replace

        out = []
        for r, d in zip(recs, data):
            old = r.alignment
            r.alignment = replace(old, **{k: getattr(old, k) + v for k, v in change.items()})
            r.__dict__.pop("radar_mount", None)
            out.append(np.array([r.radar_velocity(k) for _, k in r.frames])[d[0]["frame"].astype(int)])
            r.alignment = old
            r.__dict__.pop("radar_mount", None)
        return np.concatenate(out)

    shifted = {
        f"{k} {v:+g}": velocity(**{k: v})
        for k, v in (
            ("yaw_deg", -3.0),
            ("yaw_deg", 3.0),
            ("pitch_deg", -3.0),
            ("pitch_deg", 3.0),
            ("delay_s", -0.05),
            ("delay_s", 0.05),
        )
    }
    out = {}
    for name, side in (("up", 1), ("down", -1)):
        k = t["claim_el"] == side
        strong = k & (gap > 2 * V_OK)
        out[name] = {
            "claims": int(k.sum()),
            "median_change_mps": float(np.median(gap[k])),
            "gain": gain(pose, k),
            "claims_change_above_0.2": int(strong.sum()),
            "blocks_change_above_0.2": len(np.unique(t.group[strong])),
            "gain_change_above_0.2": gain(pose, strong),
            "gain_if_alignment_changes": {n: gain(v, k) for n, v in shifted.items()},
        }
    return out


GAP_MPS = 0.05  # mirroring must move the predicted speed by at least this much, or the check has nothing to measure


def _fit_velocity(u, vr, start, prior: float = 1e-2):
    """Radar velocity w that best explains ``vr = -u . w`` (robust least squares, held weakly to ``start``)."""
    w = np.array(start, float)
    for width in (0.3, 0.2, 0.1, 0.06, 0.06, 0.06):
        g = np.exp(-0.5 * ((vr + u @ w) / width) ** 2) + 1e-9
        w = np.linalg.solve(
            (u * g[:, None]).T @ u + prior * np.eye(3), -(u * g[:, None]).T @ vr + prior * np.asarray(start)
        )
    return w


def heights_by_fitted_speed(recs: list, collected: list, chain: str = "radarbench", n_boot: int = N_BOOT) -> dict:
    """Do measured heights explain the Doppler speeds better than the same heights mirrored about level?

    The rig's velocity is not taken from the poses, whose error (about 0.06 m/s) hides the effect. It is fitted,
    frame by frame, to
    *other* points: claims above level are judged with a velocity fitted to the points that make no such claim, and
    the other way round. No judged point takes part in its own fit. Per side: the share of claims whose measured
    height leaves the smaller speed error (chance 0.5), over the claims where mirroring moves the predicted speed by
    more than :data:`GAP_MPS`.

    If every height had the wrong sign, the fitted vertical speed would have it too and this share would not notice.
    ``vertical_sign`` closes that hole: how often the fitted vertical speed has the sign of the poses' one (where
    that is above 0.1 m/s). """
    t = Table(collected, chain, candidate_quality_db() if chain == "radarbench" else None)
    w = draws(t, n_boot)
    data = [_speeds(r, c, chain) for r, c in zip(recs, collected)]
    u, m, vr, pose = (np.concatenate([d[i] for d in data]) for i in (1, 2, 3, 4))
    frame = np.unique(np.column_stack([t["rec"], t["frame"]]), axis=0, return_inverse=True)[1].ravel()
    up = np.array([0.0, -math.sin(math.radians(LEVEL_DEG)), math.cos(math.radians(LEVEL_DEG))])
    out, signs = {}, np.zeros((2, len(t.blocks)))
    for name, side in (("up", 1), ("down", -1)):
        claim = t["claim_el"] == side
        v = np.full((len(u), 3), np.nan)
        for f in np.unique(frame[claim]):
            k = frame == f
            others = k & ~claim
            if others.sum() < 20:
                continue
            v[k] = _fit_velocity(u[others], vr[others], pose[k][0])
            a, b = float(v[k][0] @ up), float(pose[k][0] @ up)
            if abs(b) > 0.1:
                signs[:, t.group[k][0]] += (a * b > 0, 1)
        k = claim & np.isfinite(v[:, 0]) & (np.abs(np.sum((u - m) * v, axis=1)) > GAP_MPS)
        e, e_mirror = np.abs(vr + np.sum(u * v, axis=1)), np.abs(vr + np.sum(m * v, axis=1))
        out[name] = {
            "claims": int(k.sum()),
            "blocks": len(np.unique(t.group[k])),
            "share": ratio(t.sums(e < e_mirror, k), t.sums(1.0, k), w),
            "chance": 0.5,
            "median_error_mps": float(np.median(e[k])),
            "median_error_mirrored_mps": float(np.median(e_mirror[k])),
        }
    out["vertical_sign"] = {"frames": int(signs[1].sum()), "share": ratio(signs[0], signs[1], w), "chance": 0.5}
    return out


def cloud_distances(
    path, make=None, rec_index: int = 0, rule=None, alignment: Alignment = ALIGNMENT, empty_frames_count: bool = False
) -> dict:
    """The distances behind the Chamfer distance and F-score of the literature, per frame, for every chain and the
    board.

    Accuracy: from each point to the nearest lidar return (m). Completeness: from each lidar return to the nearest
    point. Only what both sensors can see counts: 1 to 12 m, within 60 deg of boresight, inside the lidar's vertical
    view. A frame without a point is left out, which flatters a sparse chain, or with ``empty_frames_count`` (round
    3) scored as 12 m off both ways. """
    from scipy.spatial import cKDTree

    rec = Recording(path, rule=rule, alignment=alignment)
    make = make or chains()
    q = candidate_quality_db()
    out: dict = {}
    for i, (b, k) in enumerate(rec.frames):
        truth, board, raw = frame_truth(rec, k), rec.board(k), rec.raw(k)
        s = truth.scan
        s = s[(s[:, 0] >= RANGE[0]) & (s[:, 0] < RANGE[1]) & (np.abs(s[:, 1]) < 60)]
        lidar = s[:, :1] * direction(s[:, 1], s[:, 2])
        lidar = lidar[np.abs(truth.lidar_elevation(lidar)) < LIDAR_FOV_DEG] if len(lidar) else lidar
        for name, x in {
            "board": np.zeros((0, 6)) if board is None else board,
            **{n: f(raw) for n, f in make.items()},
        }.items():
            if name == "radarbench":
                x = x[x[:, 5] >= q]
            x = x[(x[:, 0] >= RANGE[0]) & (x[:, 0] < RANGE[1]), 2:5]
            if len(x):
                x = x[(np.abs(polar(x)[:, 1]) < 60) & (np.abs(truth.lidar_elevation(x)) < LIDAR_FOV_DEG)]
            if not len(lidar) or (not len(x) and not empty_frames_count):
                continue
            if not len(x):  # nothing reported: as far off as anything scored can be
                out.setdefault(name, []).append((rec_index, b, RANGE[1], RANGE[1], 0.0, 0.0))
                continue
            a, c = cKDTree(lidar).query(x)[0], cKDTree(x).query(lidar)[0]
            out.setdefault(name, []).append((rec_index, b, a.mean(), c.mean(), np.mean(a < 0.3), np.mean(c < 0.3)))
    return {n: np.array(v) for n, v in out.items()}


def distance_summary(parts: list, n_boot: int = N_BOOT) -> dict:
    """Frame averages of :func:`cloud_distances` with block-bootstrap intervals, and the candidate's ratio to the
    board's."""
    names = [n for n in parts[0]]
    all_ = {n: np.concatenate([p[n] for p in parts]) for n in names}
    keys = sorted({(int(a), int(b)) for v in all_.values() for a, b in v[:, :2]})
    index, rec = {k: i for i, k in enumerate(keys)}, np.array([k[0] for k in keys])
    rng = np.random.default_rng(0)
    w = np.zeros((n_boot, len(keys)))
    for r in np.unique(rec):
        ix = np.flatnonzero(rec == r)
        w[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), n_boot)
    sums, out = {}, {}
    for n, v in all_.items():
        g = np.array([index[(int(a), int(b))] for a, b in v[:, :2]])
        cnt = np.bincount(g, minlength=len(keys)).astype(float)
        f = 2 * v[:, 4] * v[:, 5] / np.maximum(v[:, 4] + v[:, 5], 1e-9)
        cols = {
            "point_to_lidar_m": v[:, 2],
            "lidar_to_point_m": v[:, 3],
            "chamfer_m": v[:, 2] + v[:, 3],
            "f_score_0.3m": f,
        }
        sums[n] = {c: (np.bincount(g, x, len(keys)), cnt) for c, x in cols.items()}
        out[n] = {"frames": len(v), **{c: ratio(*sums[n][c], w) for c in cols}}
    if "radarbench" in out and "board" in out:
        out["candidate_over_board"] = {}
        for c in ("point_to_lidar_m", "lidar_to_point_m", "chamfer_m", "f_score_0.3m"):
            (a, na), (b, nb) = sums["radarbench"][c], sums["board"][c]
            boot = ((w @ a) / (w @ na)) / ((w @ b) / (w @ nb))
            out["candidate_over_board"][c] = {
                "value": float((a.sum() / na.sum()) / (b.sum() / nb.sum())),
                "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            }
    return out
