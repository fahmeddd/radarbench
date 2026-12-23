"""Tracker scores pooled over recordings, with chance levels and 95 % bootstrap intervals.

These are the functions behind the tracking tables in ``docs/validation.md`` (section 10).

First principles
----------------
*Coverage* is the share of object-frames where the detector saw the object and a confirmed track
sits on it. A number alone does not say how sure we are, so each one comes with a 95 % interval
from a *bootstrap*: draw the data again at random, with replacement, many times (2000 here), recompute
the number each time, and keep the middle 95 % of the results.

The draws must be of *independent* pieces. Neighbouring radar frames are almost copies of each other,
so resampling single frames would pretend there is far more evidence than there is and give intervals
that are too narrow. So the pieces (the *units*) are bigger:

* coverage and tracks per object: one **object pass**, i.e. one object's continuous stay in the
  labels (a gap of more than ``pass_gap`` frames starts a new pass); on RadarScenes one labelled object
  (its ``track_id``);
* false tracks and GOSPA, which are per-frame rates, and every score of a recording with only one
  object (TI AWR1843): **blocks of time** (2 s; 1 s on TI AWR1843).

This is a *cluster bootstrap*. With few units (CARRADA has 1-3 passes per class) the intervals are
wide, as they should be.

The *chance level* is what tracks unrelated to the objects would score: the same tracks held against
the truth of another moment.

* CARRADA: the labelled frame half the sequence away, counting only the boxes the detector saw in
  that frame (``carrada.track_quality``).
* TI AWR1843: the camera position 210 label frames (7 s) later, or half the recording if shorter, over
  the frames where the detector saw the real object (``raw_adc_awr1843.tracked_where_detected``).
* RadarScenes: the moving labelled objects of the same radar's scan 200 scans later
  (:func:`radarscenes_track_scores`); an object only counts when it has moving detections, so every
  object scored is one the radar saw.

GOSPA (generalised optimal sub-pattern assignment, :func:`radarbench.tracking.gospa`) with p = 1 is one
number per frame: the distance of each track from the object it is paired with, plus ``cutoff / 2``
for each missed object and each false track (a pair further apart than the cut-off counts as both).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

N_BOOT = 2000


# ---------------------------------------------------------------------------------- bootstrap


def bootstrap_ratio(num, den, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """``sum(num) / sum(den)`` and its 95 % cluster-bootstrap interval, with one entry per unit.

    ``num[i]`` and ``den[i]`` are unit *i*'s totals (e.g. tracked and visible frames of one object
    pass). Units are drawn with replacement ``n_boot`` times. Returns (value, low, high); NaNs when
    there is nothing to divide by.
    """
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0 or den.sum() == 0:
        return (math.nan, math.nan, math.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n_boot, len(num)))
    s = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return (float(num.sum() / den.sum()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)))


def bootstrap_median(values, units, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """Median of ``values`` and its 95 % cluster-bootstrap interval, resampling whole ``units`` (one label
    per value, e.g. the object pass each velocity error comes from). Returns (value, low, high); NaNs when
    empty."""
    v = np.asarray(values, float)
    if len(v) == 0:
        return (math.nan, math.nan, math.nan)
    keys = sorted(set(units), key=str)
    ix = {k: i for i, k in enumerate(keys)}
    lab = np.array([ix[u] for u in units])
    groups = [v[lab == i] for i in range(len(keys))]
    rng = np.random.default_rng(seed)
    meds = [
        float(np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])))
        for _ in range(n_boot)
    ]
    return (float(np.median(v)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5)))


def object_passes(frames, gap: int = 10) -> dict:
    """Pass number of each frame: sorted frame numbers split where they jump by more than ``gap``."""
    out, cur, last = {}, 0, None
    for f in sorted(frames):
        if last is not None and f - last > gap:
            cur += 1
        out[f] = cur
        last = f
    return out


def _by_unit(units, num, den):
    keys = sorted(set(units), key=str)
    ix = {u: i for i, u in enumerate(keys)}
    n, d = np.zeros(len(keys)), np.zeros(len(keys))
    for u, a, b in zip(units, num, den):
        n[ix[u]] += a
        d[ix[u]] += b
    return n, d


def _blocked(values, blocks, n_boot, seed):
    """Mean per frame of ``values`` with a bootstrap over the ``blocks`` (one label per frame)."""
    v = np.asarray(values, float)
    return bootstrap_ratio(*_by_unit(list(blocks), v, np.ones(len(v))), n_boot=n_boot, seed=seed)


# ------------------------------------------------------------------------------------- CARRADA


def carrada_scores(
    seq_dirs,
    tracking: dict | None = None,
    *,
    tracker_factory=None,
    block_s: float = 2.0,
    pass_gap: int = 10,
    n_boot: int = N_BOOT,
    seed: int = 0,
    **kw,
) -> dict:
    """:func:`radarbench.validation.carrada.track_quality` pooled over ``seq_dirs``, with intervals.

    ``tracker_factory()`` (optional) makes a fresh ready tracker per sequence (e.g. a
    :class:`radarbench.tracking_stonesoup.StoneSoupTracker`); a name from :data:`TRACKER_CHOICES`
    (``"gnn"``, ``"stonesoup"``) picks the comparison settings (:func:`tracker_factory`); otherwise
    ``tracking`` builds RadarBench's tracker. Other keyword arguments go to ``track_quality``.

    Returns per class: ``coverage`` and ``tracks_per_object`` as (value, low, high) by object pass,
    ``chance``, ``visible``, ``passes``, and the track velocity against the boxes' Doppler centre
    (boxes faster than 0.5 m/s; see ``carrada.track_quality``): ``velocity_error_median`` as (value,
    low, high) by object pass, ``velocity_sign_agrees`` and ``velocity_frames``; and ``false_per_frame`` and
    ``gospa`` as (value, low, high) over the completely labelled frames, by ``block_s`` time blocks within each
    sequence."""
    from . import carrada as CA

    tracker_factory = _resolve(tracker_factory, "carrada")
    period = CA.CONVENTIONS["frame_period_s"]
    bsize = max(1, int(round(block_s / period)))
    boxes, chance, frames, vel = [], [], [], []
    for sd in seq_dirs:
        trk = tracker_factory() if tracker_factory is not None else None
        res = CA.track_quality(sd, tracking, tracker=trk, details=True, **kw)
        name = Path(sd).name
        rec = res["records"]
        passes = {
            c: object_passes([k for cc, k, _, _ in rec["boxes"] if cc == c], pass_gap)
            for c in {cc for cc, *_ in rec["boxes"]}
        }
        boxes += [(c, (name, c, passes[c][k]), seen, n) for c, k, seen, n in rec["boxes"]]
        chance += [(c, hit) for c, _, hit in rec["chance"]]
        vel += [(c, (name, c, passes[c][k]), v, vc) for c, k, v, vc in rec["velocity"]]
        frames += [(name, k // bsize, f, g) for k, complete, f, g in rec["frames"] if complete]
    out = {}
    for c in sorted({b[0] for b in boxes}):
        B = [b for b in boxes if b[0] == c]
        units = [b[1] for b in B]
        cov = _by_unit(units, [b[2] and b[3] >= 1 for b in B], [b[2] for b in B])
        tpo = _by_unit(units, [b[3] if b[3] >= 1 else 0 for b in B], [b[3] >= 1 for b in B])
        ch = [h for cc, h in chance if cc == c]
        V = [x for x in vel if x[0] == c]
        out[c] = {
            "visible": int(sum(b[2] for b in B)),
            "passes": len(set(units)),
            "coverage": bootstrap_ratio(*cov, n_boot=n_boot, seed=seed),
            "tracks_per_object": bootstrap_ratio(*tpo, n_boot=n_boot, seed=seed),
            "chance": float(np.mean(ch)) if ch else math.nan,
            "velocity_frames": len(V),
            "velocity_error_median": bootstrap_median(
                [v - vc for _, _, v, vc in V], [x[1] for x in V], n_boot=n_boot, seed=seed
            ),
            "velocity_sign_agrees": float(np.mean([np.sign(v) == np.sign(vc) for _, _, v, vc in V])) if V else math.nan,
        }
    blocks = [(n, b) for n, b, _, _ in frames]
    out["frames_complete"] = len(frames)
    out["false_per_frame"] = _blocked([f for *_, f, _ in frames], blocks, n_boot, seed)
    out["gospa"] = _blocked([g for *_, g in frames], blocks, n_boot, seed)
    return out


# --------------------------------------------------------------------------------- TI AWR1843


def ti_scores(
    seq_dir,
    tracker=None,
    *,
    cluster: dict | None = None,
    block_s: float = 1.0,
    gospa_cutoff: float = 2.0,
    n_boot: int = N_BOOT,
    seed: int = 0,
    settings=None,
) -> dict:
    """One TI AWR1843 recording (camera truth): coverage with a time-block interval, its chance level,
    tracks per object, GOSPA and velocity against the camera (``velocity_error_ci``: the median error
    with a time-block interval, over ``velocity_frames`` frames where the object moves radially).

    ``tracker``: Tracker keyword arguments (default :data:`raw_adc_awr1843.ROBUST_TRACKER`), a ready
    tracker object, or ``"gnn"`` / ``"stonesoup"`` for a fresh one with the comparison settings
    (:func:`tracker_factory`). ``cluster`` defaults to ``{"uncertainty": "spread"}``.

    ``settings``: the ``PipelineSettings`` of the detection chain. Default: the chain of the December 2026
    tracking records (docs/validation.md section 10) with its per-peak error bars,
    ``PipelineSettings(uncertainty_model="crb")``, so that those numbers reproduce exactly. Pass
    ``PipelineSettings()`` for today's default chain, whose realistic error bars (section 13) change what
    every tracker does with the detections. RadarBench's Tracker is built with :data:`RECORD_TRACKER` under
    the given settings (no iteration guard, as in the records); add ``"iteration_guard": True`` for today's.
    """
    import radarbench as rb

    from . import raw_adc_awr1843 as G

    settings = rb.PipelineSettings(uncertainty_model="crb") if settings is None else settings
    tracker = G.ROBUST_TRACKER if tracker is None else tracker
    if isinstance(tracker, str):
        make = tracker_factory("ti", tracker)
        tracker = G.ROBUST_TRACKER if make is None else make()
    if isinstance(tracker, dict):
        tracker = {**RECORD_TRACKER, **tracker}
    cluster = {"uncertainty": "spread"} if cluster is None else cluster
    res = G.run_chain(seq_dir, cluster=cluster, tracker=tracker, settings=settings)
    lab = G.read_labels(seq_dir)
    tw = G.tracked_where_detected(res.detections, res.tracks, lab, details=True)
    bsize = max(1, int(round(block_s * G.FPS)))
    vis = [(k // bsize, n >= 1) for k, seen, n, _ in tw["records"] if seen]
    cov = bootstrap_ratio(*_by_unit([b for b, _ in vis], [h for _, h in vis], [1] * len(vis)), n_boot=n_boot, seed=seed)
    sc = G.score(res.tracks, lab, kind="tracks")
    ve = sc["velocity_errors"]
    return {
        "velocity_error_ci": bootstrap_median(
            [e for _, e in ve], [k // bsize for k, _ in ve], n_boot=n_boot, seed=seed
        ),
        "velocity_frames": len(ve),
        "coverage": cov,
        "chance": tw["tracked_chance"],
        "tracks_per_object": tw["tracks_per_object"],
        "visible": tw["visible"],
        "gospa": G.track_gospa(res.tracks, lab, cutoff=gospa_cutoff)["gospa"],
        "velocity_error_median": sc["velocity_error_median"],
        "velocity_sign_agrees": sc["velocity_sign_agrees"],
    }


# ------------------------------------------------------------------------------------ RadarScenes

#: RadarScenes label id -> class used in the tracking scores.
RS_CLASSES = {
    0: "car",
    1: "large_vehicle",
    2: "large_vehicle",
    3: "large_vehicle",
    4: "large_vehicle",
    5: "two_wheeler",
    6: "two_wheeler",
    7: "pedestrian",
    8: "pedestrian_group",
    10: "other",
}
#: The tracking records of docs/validation.md sections 10 and 11 were made before the Tracker's iteration guard
#: existed (17 Dec 2026, section 13). The scoring functions below build RadarBench's Tracker with these settings
#: underneath the caller's, so the records reproduce exactly; pass ``iteration_guard=True`` in the tracker
#: settings for today's default.
RECORD_TRACKER = {"iteration_guard": False}

#: Tracker base settings for RadarScenes (before ``tracking["tracker"]``).
RS_TRACKER_BASE = {"sigma_a": 2.0, "range_std": 0.15, "angle_std_deg": 1.5, "velocity_std": 0.1}


def radarscenes_track_scores(
    seq_dirs,
    tracking: dict | None = None,
    *,
    tracker_factory=None,
    max_scenes: int | None = None,
    moving_mps: float = 0.5,
    on_m: float = 2.0,
    on_mps: float = 2.0,
    static_m: float = 1.0,
    gospa_cutoff: float = 3.0,
    chance_shift: int = 200,
    block_s: float = 2.0,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict:
    """Track each of the four radars of one or more RadarScenes sequences in its own frame and score the
    tracks, pooled over the sequences (``seq_dirs``: one folder or a list).

    The scoring that ``tests/evidence/tracking/settings.json`` freezes.

    * Detections whose ego-compensated radial velocity (``vr_compensated``) is above ``moving_mps``
      are tracked with their range, azimuth and measured Doppler; ``tracking`` defaults to
      :data:`radarbench.validation.carrada.ROBUST_TRACKING` on top of :data:`RS_TRACKER_BASE`, one
      tracker per radar (``tracker_factory()`` makes a ready tracker object instead; ``"gnn"`` or
      ``"stonesoup"`` picks one with the comparison settings, :func:`tracker_factory`).
    * An object counts in a scan when it has a moving detection there. A track is *on* it within
      ``on_m`` of one of its points and ``on_mps`` of their median Doppler. Coverage = share of such
      object-scans with a track on the object; interval units: labelled objects.
    * A track on no object is *false* unless within ``static_m`` of a point labelled static.
    * GOSPA per scan between object centres (mean of their points) and the on-object plus false
      tracks, cut-off ``gospa_cutoff`` m, p = 1; false tracks and GOSPA per scan with ``block_s``
      time blocks as interval units.
    * Chance: each scan's tracks against the objects of the same radar's scan ``chance_shift`` scans
      later.
    * Velocity (per class): the on-object track nearest the object's median Doppler against it, objects
      faster than 0.5 m/s: ``velocity_error_median``, ``velocity_sign_agrees`` and (added later, not part
      of the frozen scoring) ``velocity_error_ci``, the median with its 95 % interval by labelled object.
    """
    from . import carrada as CA

    tracking = CA.ROBUST_TRACKING if tracking is None else tracking
    tracker_factory = _resolve(tracker_factory, "radarscenes")
    dirs = [seq_dirs] if isinstance(seq_dirs, (str, os.PathLike)) else list(seq_dirs)
    rec, chance, fr = [], [], []
    for sd in dirs:
        a, b, c = _radarscenes_one(
            sd,
            tracking,
            tracker_factory,
            max_scenes,
            moving_mps,
            on_m,
            on_mps,
            static_m,
            gospa_cutoff,
            chance_shift,
            block_s,
        )
        rec, chance, fr = rec + a, chance + b, fr + c
    out = {"scans": len(fr)}
    for c in sorted({x[0] for x in rec}):
        R = [x for x in rec if x[0] == c]
        units = [x[1] for x in R]
        cov = _by_unit(units, [x[2] >= 1 for x in R], [1] * len(R))
        tpo = _by_unit(units, [x[2] if x[2] >= 1 else 0 for x in R], [x[2] >= 1 for x in R])
        v = np.array([x[3] for x in R if x[3] is not None], float).reshape(-1, 2)
        vu = [x[1] for x in R if x[3] is not None]
        ch = [h for cc, h in chance if cc == c]
        out[c] = {
            "object_scans": len(R),
            "objects": len(set(units)),
            "coverage": bootstrap_ratio(*cov, n_boot=n_boot, seed=seed),
            "tracks_per_object": bootstrap_ratio(*tpo, n_boot=n_boot, seed=seed),
            "chance": float(np.mean(ch)) if ch else math.nan,
            "velocity_error_median": float(np.median(v[:, 0] - v[:, 1])) if len(v) else math.nan,
            "velocity_sign_agrees": float(np.mean(np.sign(v[:, 0]) == np.sign(v[:, 1]))) if len(v) else math.nan,
            "velocity_error_ci": bootstrap_median(v[:, 0] - v[:, 1], vu, n_boot=n_boot, seed=seed),
        }
    blocks = [x[0] for x in fr]
    out["false_per_scan"] = _blocked([x[1] for x in fr], blocks, n_boot, seed)
    out["gospa"] = _blocked([x[2] for x in fr], blocks, n_boot, seed)
    return out


def _radarscenes_one(
    seq_dir,
    tracking,
    tracker_factory,
    max_scenes,
    moving_mps,
    on_m,
    on_mps,
    static_m,
    gospa_cutoff,
    chance_shift,
    block_s,
):
    """Records of one sequence: (class, unit, tracks on, velocity pair), (class, chance hit) and
    (block, false tracks, GOSPA) per scan."""
    import radarbench as rb
    from radarbench.detection import Detection
    from radarbench.tracking import gospa

    from . import radarscenes as RS

    name = Path(seq_dir).name
    seq = RS.load_sequence(seq_dir)
    r, sc = seq["radar"], seq["scenes"]
    t0 = sc["timestamp"][0]
    count = len(sc["timestamp"]) if max_scenes is None else min(max_scenes, len(sc["timestamp"]))
    scans = []
    for k in range(count):
        sid, s = int(sc["sensor_id"][k]), slice(sc["start"][k], sc["end"][k])
        rng, vr = r["range_sc"][s].astype(float), r["vr"][s].astype(float)
        az = -np.degrees(r["azimuth_sc"][s].astype(float))
        lab, tid, rcs = r["label_id"][s], r["track_id"][s], r["rcs"][s].astype(float)
        mv = np.abs(r["vr_compensated"][s].astype(float)) > moving_mps
        x, y = rng * np.sin(np.radians(az)), rng * np.cos(np.radians(az))
        objs = []
        for o in np.unique(tid[lab != RS.STATIC_LABEL]):
            m = (tid == o) & (lab != RS.STATIC_LABEL)
            if not (m & mv).any():
                continue
            objs.append(
                (
                    int(o),
                    RS_CLASSES.get(int(lab[m][0]), "other"),
                    np.column_stack([x[m], y[m]]),
                    float(np.median(vr[m])),
                )
            )
        st = lab == RS.STATIC_LABEL
        scans.append(
            {
                "sid": sid,
                "t": (sc["timestamp"][k] - t0) / 1e6,
                "pts": np.column_stack([rng[mv], vr[mv], az[mv], rcs[mv]]),
                "objs": objs,
                "static": np.column_stack([x[st], y[st]]),
            }
        )

    trackers, tracks = {}, []
    for scn in scans:
        dets = [
            Detection(float(a), float(b), float(c), float(e), float(10 ** (e / 10) / max(a, 1.0) ** 4), 0, 0)
            for a, b, c, e in scn["pts"]
        ]
        if tracking.get("cluster") is not None:
            dets = rb.cluster_detections(dets, **tracking["cluster"])
        if scn["sid"] not in trackers:
            trackers[scn["sid"]] = (
                tracker_factory()
                if tracker_factory is not None
                else rb.Tracker(**{**RS_TRACKER_BASE, **RECORD_TRACKER, **tracking.get("tracker", {})})
            )
        tr = trackers[scn["sid"]].update(dets, scn["t"])
        tracks.append(np.array([(t.state[0], t.state[1], t.radial_velocity) for t in tr], float).reshape(-1, 3))

    by_sid = {}
    for k, scn in enumerate(scans):
        by_sid.setdefault(scn["sid"], []).append(k)
    pos = {k: (sid, i) for sid, ks in by_sid.items() for i, k in enumerate(ks)}
    period = float(np.median(np.diff([s["t"] for s in scans]))) if len(scans) > 1 else 1.0
    bsize = max(1, int(round(block_s / period)))

    def on(T, P, vmed):
        if not len(T):
            return np.zeros(0, bool)
        d = np.min(np.hypot(T[:, :1] - P[:, 0][None], T[:, 1:2] - P[:, 1][None]), axis=1)
        return (d < on_m) & (np.abs(T[:, 2] - vmed) < on_mps)

    rec, chance, fr = [], [], []
    for k, scn in enumerate(scans):
        T = tracks[k]
        used = np.zeros(len(T), bool)
        X = []
        for o, c, P, vmed in scn["objs"]:
            g = on(T, P, vmed)
            used |= g
            vp = None
            if g.any() and abs(vmed) > 0.5:
                j = np.flatnonzero(g)[np.argmin(np.abs(T[g, 2] - vmed))]
                vp = (T[j, 2], vmed)
            rec.append((c, (name, o), int(g.sum()), vp))
            X.append(P.mean(0))
        sid, i = pos[k]
        kc = by_sid[sid][(i + chance_shift) % len(by_sid[sid])]
        chance += [(c, bool(on(T, P, vmed).any())) for _, c, P, vmed in scans[kc]["objs"]]
        st = scn["static"]
        keep, false = used.copy(), 0
        for j in np.flatnonzero(~used):
            if len(st) and np.min(np.hypot(st[:, 0] - T[j, 0], st[:, 1] - T[j, 1])) < static_m:
                continue
            false += 1
            keep[j] = True
        g = gospa(T[keep][:, :2], np.array(X, float).reshape(-1, 2), c=gospa_cutoff, p=1.0)
        fr.append(((name, k // bsize), false, g["gospa"]))
    return rec, chance, fr


def radarscenes_dir(name: str, root=None) -> Path:
    """``<RADARBENCH_DATA_DIR>/radarscenes/RadarScenes/data/<name>``."""
    root = root if root is not None else os.environ.get("RADARBENCH_DATA_DIR", "")
    return Path(root) / "radarscenes" / "RadarScenes" / "data" / name


# ------------------------------------------------------------------------- parity with Stone Soup

#: The tracking bar for stable (docs/validation.md, section 10, set 16 December 2026): ours against
#: Stone Soup GNN on identical detections.
PARITY = {
    "coverage_margin": 0.02,
    "false_ratio": 1.10,
    "tracks_per_object_margin": 0.05,
    "gospa_ratio": 1.05,
    "velocity_margin": 0.05,
}


def _val(x):
    return float(x[0]) if isinstance(x, (tuple, list)) else float(x)


def parity_check(ours: dict, theirs: dict, rules: dict | None = None) -> list[dict]:
    """Apply the parity bar to two score dicts from the same function (:func:`carrada_scores`,
    :func:`ti_scores` or :func:`radarscenes_track_scores`) on identical detections: ``ours`` (RadarBench)
    and ``theirs`` (Stone Soup GNN).

    One row per test: ``metric``, ``cls`` (class or ""), ``ours``, ``theirs``, ``limit`` and ``passed``.
    Coverage per class >= theirs - 0.02; false tracks <= 1.10 x theirs; tracks per object <= theirs + 0.05;
    GOSPA <= 1.05 x theirs; |velocity bias| <= |theirs| + 0.05 m/s. A metric missing from either dict, or
    NaN in either, is skipped (a TI recording has no false-track count; a class may have no moving frames).
    """
    p = {**PARITY, **(rules or {})}
    rows = []

    def add(metric, cls, a, b, limit, ok):
        if not (math.isfinite(a) and math.isfinite(b)):
            return
        rows.append({"metric": metric, "cls": cls, "ours": a, "theirs": b, "limit": limit, "passed": bool(ok)})

    single = "coverage" in ours  # ti_scores: one object, flat dict
    classes = (
        [""]
        if single
        else sorted(
            c for c, v in ours.items() if isinstance(v, dict) and "coverage" in v and isinstance(theirs.get(c), dict)
        )
    )
    for c in classes:
        a, b = (ours, theirs) if single else (ours[c], theirs[c])
        ca, cb = _val(a["coverage"]), _val(b["coverage"])
        add("coverage", c, ca, cb, cb - p["coverage_margin"], ca >= cb - p["coverage_margin"])
        ta, tb = _val(a["tracks_per_object"]), _val(b["tracks_per_object"])
        add(
            "tracks_per_object", c, ta, tb, tb + p["tracks_per_object_margin"], ta <= tb + p["tracks_per_object_margin"]
        )
        key = "velocity_error_ci" if "velocity_error_ci" in a else "velocity_error_median"
        if key in a and key in b:
            va, vb = abs(_val(a[key])), abs(_val(b[key]))
            add("velocity_bias", c, va, vb, vb + p["velocity_margin"], va <= vb + p["velocity_margin"])
    for key in ("false_per_frame", "false_per_scan"):
        if key in ours and key in theirs:
            fa, fb = _val(ours[key]), _val(theirs[key])
            add("false_tracks", "", fa, fb, p["false_ratio"] * fb, fa <= p["false_ratio"] * fb)
    if "gospa" in ours and "gospa" in theirs:
        ga, gb = _val(ours["gospa"]), _val(theirs["gospa"])
        add("gospa", "", ga, gb, p["gospa_ratio"] * gb, ga <= p["gospa_ratio"] * gb)
    return rows


def _comparison_settings(dataset: str) -> dict:
    """Noise settings of the Stone Soup comparisons per dataset (same as RadarBench's tracker there)."""
    return {
        "carrada": dict(sigma_a=2.0, range_std=0.1, velocity_std=0.2, use_angle=False),
        "ti": dict(sigma_a=2.0, range_std=0.1, angle_std_deg=1.0, velocity_std=0.1),
        "radarscenes": dict(RS_TRACKER_BASE),
    }[dataset]


def stonesoup_factory(dataset: str, association: str = "gnn"):
    """A function making a fresh Stone Soup tracker with the settings used for the comparisons in
    docs/validation.md (``dataset`` = "carrada", "ti" or "radarscenes"): same noise as RadarBench's tracker
    on that dataset, confirmation after 5 updates. Needs the optional ``stonesoup`` package."""
    from radarbench.tracking_stonesoup import StoneSoupTracker

    kw = _comparison_settings(dataset)
    return lambda: StoneSoupTracker(**kw, association=association, min_points=5)


def gnn_factory(dataset: str):
    """Like :func:`stonesoup_factory` (GNN), but making :class:`radarbench.tracking_gnn.GNNTracker`, the
    port of the same Stone Soup pipeline, which needs no extra package."""
    from radarbench.tracking_gnn import GNNTracker

    kw = _comparison_settings(dataset)
    return lambda: GNNTracker(**kw, min_points=5)


#: Tracker names accepted wherever the scoring functions take a tracker factory.
TRACKER_CHOICES = ("radarbench", "gnn", "stonesoup")


def tracker_factory(dataset: str, tracker: str = "radarbench"):
    """The tracker factory for ``tracker`` on ``dataset``: None for RadarBench's own tracker (the
    default: the scoring functions build it from their ``tracking`` settings), :func:`gnn_factory` for
    ``"gnn"`` (the port of Stone Soup's GNN tracker) and :func:`stonesoup_factory` for ``"stonesoup"``
    (the real Stone Soup, optional package)."""
    if tracker == "radarbench":
        return None
    if tracker == "gnn":
        return gnn_factory(dataset)
    if tracker == "stonesoup":
        return stonesoup_factory(dataset)
    raise ValueError(f"tracker must be one of {TRACKER_CHOICES}, not {tracker!r}")


def _resolve(factory, dataset: str):
    return tracker_factory(dataset, factory) if isinstance(factory, str) else factory
