"""Scoring for the track-confirmation re-tune (docs/validation.md section 14; bar in
``tests/evidence/track_confirmation/bar.json``).

First principles
----------------
A tracker starts a *tentative* track from every detection that no existing track explains, and only
*reports* it (confirms it) once it has shown that it persists. Every confirmed track that is not on an
object the camera labelled is counted here as *off-object*, but not every one is a mistake: the TI
AWR1843 recordings label only the people, cyclists and cars, so a parked car, a pole or a wall that the
radar really sees also gives an off-object track. That is why off-object tracks are split four ways:

* **static** (the track's radial velocity under 0.3 m/s: scenery that is really there, most of the time)
  or **moving**;
* **short-lived** (reported in fewer than 30 frames, one second, over its whole life) or **persistent**.

The re-tune aims at the *moving, short-lived* ones (a real mover is rarely reported for under a second
when nothing labelled is near it) and at *duplicates* (a second track on an object that already has one).

All scores use the camera truth of every labelled object in each frame (not only the first one):

* **coverage** per class: over the object-frames in which the detector saw the object (a detection within
  1.5 m in range and 10 deg in angle of it), the share with a confirmed track in the same window;
* **duplicates per object**: over the object-frames with at least one track on the object, the mean
  number of extra tracks on it (tracks on the object minus one);
* **off-object tracks per frame**: confirmed tracks more than 2 m from every labelled object, in the four
  groups above;
* **GOSPA** (p = 1, cut-off 2 m) between all confirmed tracks and all labelled objects, per frame;
* **velocity error** against the truth: for each object-frame with a track on the object, the nearest
  track's radial velocity minus the labelled range rate (frames where the object moves radially faster
  than 0.5 m/s), and the length of the difference between the track's 2-D velocity and the labelled 2-D
  velocity (objects faster than 0.5 m/s); truth velocities are straight-line slopes over +-7 label frames;
* **time to confirm**: per object pass (a continuous stay in the labels), the frames from the first frame
  the detector saw it to the first frame a confirmed track was on it (the rest of the pass when none was).

Intervals are 95 % cluster bootstraps (:mod:`radarbench.validation.tracking_scores`): object passes for the
per-object scores, one-second blocks of each recording for the per-frame rates.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import raw_adc_awr1843 as G
from .tracking_scores import N_BOOT, _by_unit, bootstrap_median, bootstrap_ratio, object_passes

#: Classes scored (camera class id -> name); others are pooled as "other".
CLASSES = {0: "person", 80: "cyclist", 2: "car"}
#: Noise settings of every TI tracker run (the same as ``run_chain`` and ``tracking_scores.gnn_factory("ti")``).
TI_NOISE = {"sigma_a": 2.0, "range_std": 0.1, "angle_std_deg": 1.0, "velocity_std": 0.1}
GATE_R, GATE_A = 1.5, 10.0
OFF_M = 2.0
STATIC_MPS = 0.3
SHORT_FRAMES = 30
MOVING_MPS = 0.5


def detections(seq: str, settings=None) -> dict:
    """Per radar frame: today's default chain (``PipelineSettings()`` unless given) grouped with
    ``cluster_detections(uncertainty="spread")``, as in ``tracking_scores.ti_scores``."""
    import radarbench as rb

    from .filters_real import find_sequence
    sd = find_sequence(seq) if not Path(str(seq)).is_dir() else Path(seq)
    files = sorted(Path(sd, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))
    settings = rb.PipelineSettings() if settings is None else settings
    return {k: rb.cluster_detections(raw, uncertainty="spread")
            for k, raw in G._pipeline_detections(files, settings)}


def truth(seq) -> dict:
    """Per label frame: list of (object id, class name, x, y, range rate, vx, vy), x to the side and y along
    boresight as in the trackers' states; velocities NaN where the slope cannot be taken."""
    from .filters_real import find_sequence
    sd = find_sequence(seq) if not Path(str(seq)).is_dir() else Path(seq)
    lab = G.read_labels(sd)
    xs = G.CONVENTIONS["x_sign"]
    by_obj: dict[int, dict[int, tuple]] = {}
    for k, rows in lab.items():
        for oid, cls, px, py in rows:
            by_obj.setdefault(oid, {})[k] = (CLASSES.get(cls, "other"), xs * px, py)
    out: dict[int, list] = {}
    h = G.RANGE_RATE_HALF_WINDOW
    for oid, tr in by_obj.items():
        for k, (c, x, y) in tr.items():
            f = [kk for kk in range(k - h, k + h + 1) if kk in tr]
            rr = vx = vy = math.nan
            if len(f) >= h + 1:
                t = np.array(f) / G.FPS
                X = np.array([tr[kk][1] for kk in f])
                Y = np.array([tr[kk][2] for kk in f])
                vx, vy = np.polyfit(t, X, 1)[0], np.polyfit(t, Y, 1)[0]
                rr = np.polyfit(t, np.hypot(X, Y), 1)[0]
            out.setdefault(k, []).append((oid, c, x, y, float(rr), float(vx), float(vy)))
    return out


def run(dets: dict, tracker) -> dict:
    """Run a ready tracker over ``dets``; per frame a list of (track id, x, y, vx, vy, range, radial velocity,
    angle deg) of the reported (confirmed) tracks."""
    out = {}
    for k in sorted(dets):
        tr = tracker.update(dets[k], k / G.FPS)
        out[k] = [(t.id, float(t.state[0]), float(t.state[1]), float(t.state[2]), float(t.state[3]),
                   float(t.range), float(t.radial_velocity), float(t.angle_deg)) for t in tr]
    return out


def records(name: str, dets: dict, tracks: dict, objs: dict) -> dict:
    """Per-frame and per-object records of one recording (see the module notes)."""
    off = G.CONVENTIONS["frame_offset"]
    life: dict[int, int] = {}
    for rows in tracks.values():
        for row in rows:
            life[row[0]] = life.get(row[0], 0) + 1
    vmax = G.waveform().max_velocity
    obj_rows, frame_rows, off_rows = [], [], []
    for k in sorted(objs):
        f = k + off
        if f not in tracks or f not in dets:
            continue
        T = np.array([r[1:] for r in tracks[f]], float).reshape(-1, 7)   # x y vx vy r vr az
        ids = [r[0] for r in tracks[f]]
        D = np.array([(d.range, d.angle_deg) for d in dets[f]], float).reshape(-1, 2)
        near_any = np.zeros(len(T), bool)
        X = []
        for oid, c, x, y, rr, vx, vy in objs[k]:
            r, az = math.hypot(x, y), math.degrees(math.atan2(x, y))
            seen = bool(len(D) and np.any((np.abs(D[:, 0] - r) < GATE_R) & (np.abs(D[:, 1] - az) < GATE_A)))
            g = ((np.abs(T[:, 4] - r) < GATE_R) & (np.abs(T[:, 6] - az) < GATE_A)) if len(T) else np.zeros(0, bool)
            if len(T):
                near_any |= np.hypot(T[:, 0] - x, T[:, 1] - y) <= OFF_M
            ev = e2 = math.nan
            if g.any():
                j = np.flatnonzero(g)[np.argmin(np.hypot(T[g, 0] - x, T[g, 1] - y))]
                if math.isfinite(rr) and MOVING_MPS < abs(rr) < 0.95 * vmax:
                    ev = float(G.CONVENTIONS["doppler_sign"] * T[j, 5] - rr)
                if math.isfinite(vx) and math.hypot(vx, vy) > MOVING_MPS:
                    e2 = float(math.hypot(T[j, 2] - vx, T[j, 3] - vy))
            obj_rows.append((name, oid, c, k, seen, int(g.sum()), ev, e2))
            X.append((x, y))
        cat = [0, 0, 0, 0]   # static short, static persistent, moving short, moving persistent
        for j in np.flatnonzero(~near_any):
            static = abs(T[j, 5]) < STATIC_MPS
            short = life[ids[j]] < SHORT_FRAMES
            cat[(0 if static else 2) + (0 if short else 1)] += 1
            off_rows.append((name, k, ids[j], bool(static), bool(short), float(T[j, 4]), float(T[j, 5])))
        from radarbench.tracking import gospa
        gs = gospa(T[:, :2], np.array(X, float).reshape(-1, 2), c=OFF_M, p=1.0)["gospa"]
        frame_rows.append((name, k, *cat, gs))
    return {"objects": obj_rows, "frames": frame_rows, "off": off_rows, "life": life}


def pooled(recs: list[dict], n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Scores pooled over recordings (each a :func:`records` dict) with 95 % cluster-bootstrap intervals."""
    O = [r for rec in recs for r in rec["objects"]]
    Fr = [r for rec in recs for r in rec["frames"]]
    passes = {}
    for name, oid in {(r[0], r[1]) for r in O}:
        ks = [r[3] for r in O if r[0] == name and r[1] == oid]
        passes[(name, oid)] = object_passes(ks, 10)
    unit = [(r[0], r[1], passes[(r[0], r[1])][r[3]]) for r in O]
    out: dict = {"object_frames": len(O), "frames": len(Fr)}
    for c in ("person", "cyclist", "car", "all"):
        idx = [i for i, r in enumerate(O) if c == "all" or r[2] == c]
        if not idx:
            continue
        u = [unit[i] for i in idx]
        cov = _by_unit(u, [O[i][4] and O[i][5] >= 1 for i in idx], [O[i][4] for i in idx])
        dup = _by_unit(u, [max(O[i][5] - 1, 0) for i in idx], [O[i][5] >= 1 for i in idx])
        ev = [(O[i][6], unit[i]) for i in idx if math.isfinite(O[i][6])]
        e2 = [(O[i][7], unit[i]) for i in idx if math.isfinite(O[i][7])]
        # time to confirm per pass
        ttc = []
        for uu in sorted(set(u), key=str):
            rows = sorted((O[i][3], O[i][4], O[i][5]) for i in idx if unit[i] == uu)
            seen = [k for k, s, _ in rows if s]
            if not seen:
                continue
            f0 = seen[0]
            hit = [k for k, s, n in rows if k >= f0 and n >= 1]
            ttc.append(((hit[0] - f0) if hit else (rows[-1][0] - f0 + 1), uu))
        out[c] = {"passes": len(set(u)), "visible": int(sum(O[i][4] for i in idx)),
                  "coverage": bootstrap_ratio(*cov, n_boot=n_boot, seed=seed),
                  "duplicates_per_object": bootstrap_ratio(*dup, n_boot=n_boot, seed=seed),
                  "radial_velocity_abs_error": bootstrap_median([abs(e) for e, _ in ev], [x for _, x in ev],
                                                                n_boot=n_boot, seed=seed),
                  "radial_velocity_bias": bootstrap_median([e for e, _ in ev], [x for _, x in ev],
                                                           n_boot=n_boot, seed=seed),
                  "velocity_2d_error": bootstrap_median([e for e, _ in e2], [x for _, x in e2],
                                                        n_boot=n_boot, seed=seed),
                  "velocity_frames": len(ev),
                  "time_to_confirm_frames": bootstrap_median([t for t, _ in ttc], [x for _, x in ttc],
                                                             n_boot=n_boot, seed=seed)}
    bs = int(round(G.FPS))
    blocks = [(r[0], r[1] // bs) for r in Fr]

    def rate(col):
        v = np.array([r[col] for r in Fr], float)
        return bootstrap_ratio(*_by_unit(blocks, v, np.ones(len(v))), n_boot=n_boot, seed=seed)

    names = ("off_static_short", "off_static_persistent", "off_moving_short", "off_moving_persistent")
    for i, nm in enumerate(names):
        out[nm] = rate(2 + i)
    tot = np.array([sum(r[2:6]) for r in Fr], float)
    out["off_object"] = bootstrap_ratio(*_by_unit(blocks, tot, np.ones(len(tot))), n_boot=n_boot, seed=seed)
    out["gospa"] = rate(6)
    return out


def score_split(seqs, make_tracker, dets_by_seq: dict | None = None, n_boot: int = N_BOOT) -> dict:
    """Run ``make_tracker()`` (a fresh tracker per recording) on each recording of ``seqs`` and pool the
    scores (:func:`pooled`); ``dets_by_seq`` may hold precomputed :func:`detections`."""
    recs = []
    for s in seqs:
        d = dets_by_seq[s] if dets_by_seq is not None and s in dets_by_seq else detections(s)
        recs.append(records(s, d, run(d, make_tracker()), truth(s)))
    return {"pooled": pooled(recs, n_boot=n_boot), "records": recs}


def close_pairs(dets: dict, tracks: dict, objs: dict, sep: float = 1.0, gate: float = 1.5) -> tuple[int, int]:
    """(object-frames with a track of their own, object-frames) over the labelled objects that have another
    labelled object less than ``sep`` m away.

    Coverage in :func:`records` asks whether *any* track is near an object, so two people side by side both
    count as covered by one track, and a second track, even the neighbour's own, counts as a duplicate. Here
    each track may serve one object only: tracks and all labelled objects of the frame are paired one to one
    with the smallest total distance, no pair further apart than ``gate`` m. Added after the re-tune was
    scored; not part of its bar."""
    from ..bench import assign_min_cost
    own = n = 0
    for k, rows in objs.items():
        f = k + G.CONVENTIONS["frame_offset"]
        if f not in tracks or f not in dets or len(rows) < 2:
            continue
        X = np.array([r[2:4] for r in rows], float)
        between = np.hypot(X[:, None, 0] - X[None, :, 0], X[:, None, 1] - X[None, :, 1])
        np.fill_diagonal(between, np.inf)
        close = set(np.flatnonzero(between.min(1) < sep).tolist())
        if not close:
            continue
        n += len(close)
        if not tracks[f]:
            continue
        Y = np.array([t[1:3] for t in tracks[f]], float)
        d = np.hypot(X[:, None, 0] - Y[None, :, 0], X[:, None, 1] - Y[None, :, 1])
        pairs = assign_min_cost(np.where(d < gate, d, 1e3))
        own += len(close & {int(i) for i, j in pairs if d[i, j] < gate})
    return own, n


def _v(x):
    return float(x[0]) if isinstance(x, (list, tuple)) else float(x)


def passes(cand: dict, base: dict, bar: dict) -> dict:
    """Apply the bar's pass rule (``bar["pass_rule"]["numbers"]``) to two :func:`pooled` dicts on the same
    data: ``cand`` (the candidate) against ``base`` (today's defaults). Returns each check and ``all``."""
    n = bar["pass_rule"]["numbers"]
    out = {}
    bm, cm = _v(base["off_moving_short"]), _v(cand["off_moving_short"])
    out["P1_off_moving_short"] = cm <= (1 - n["drop"]) * bm
    bd, cd = _v(base["all"]["duplicates_per_object"]), _v(cand["all"]["duplicates_per_object"])
    out["P2_duplicates"] = cd <= (1 - n["drop"]) * bd
    for c in ("person", "cyclist", "car"):
        if c in base and c in cand:
            out[f"G1_coverage_{c}"] = _v(cand[c]["coverage"]) >= _v(base[c]["coverage"]) - n["coverage_margin"]
            out[f"G2_time_to_confirm_{c}"] = (_v(cand[c]["time_to_confirm_frames"])
                                             <= _v(base[c]["time_to_confirm_frames"]) + n["time_to_confirm_frames"])
    for m in ("radial_velocity_abs_error", "velocity_2d_error"):
        a, b = cand["all"][m], base["all"][m]
        out[f"G3_{m}"] = bool(a[1] <= b[2])      # candidate's lower end not above today's upper end
    out["G4_gospa"] = _v(cand["gospa"]) <= n["gospa_ratio"] * _v(base["gospa"])
    out["all"] = all(out.values())
    return out
