"""The tracker behind each chain, and the table that compares the two chains' tracks."""

from __future__ import annotations

import math

import numpy as np

from .scores import fmt, num

TRACK_ROWS = (
    "ospa",
    "gospa",
    "id_switches",
    "fragmentations",
    "track_purity",
    "false_tracks_per_frame",
    "mean_time_to_confirm",
    "position_rmse",
    "radial_velocity_rmse",
    "velocity_rmse_2d",
)
TRACK_UNITS = {
    "ospa": "m",
    "gospa": "m",
    "id_switches": "",
    "fragmentations": "",
    "track_purity": "",
    "false_tracks_per_frame": "",
    "mean_time_to_confirm": "s",
    "position_rmse": "m",
    "radial_velocity_rmse": "m/s",
    "velocity_rmse_2d": "m/s",
}
TRACK_HIGHER_IS_BETTER = {k: (k == "track_purity") for k in TRACK_ROWS}
TRACK_HELP = {
    "ospa": "OSPA (m): the typical mismatch between the set of tracks and the set of true objects, with a fixed "
    "penalty c for every missing or extra object, averaged per object. 0 = perfect.",
    "gospa": "GOSPA (m): like OSPA but summed instead of averaged, so it splits into localisation error, missed "
    "objects and false tracks. 0 = perfect.",
    "id_switches": "ID switches: a true object is suddenly followed by a different track number than before (the "
    "tracker mixed two objects up). 0 = perfect.",
    "fragmentations": "Fragmentations: an object's track stopped and later resumed (it was lost for a while). "
    "0 = perfect.",
    "track_purity": "Track purity: the share of a track's life spent on one and the same object. 1 = perfect "
    "(higher is better).",
    "false_tracks_per_frame": "False tracks per frame: confirmed tracks that sit on nothing real.",
    "mean_time_to_confirm": "Time to confirm (s): how long after an object appears its track is confirmed. The "
    "M-of-N rule (seen M times in N frames) makes this at least (M-1) frame periods: the "
    "price of not believing a single noise spike.",
    "position_rmse": "Track position RMSE (m): typical distance between a track and its true object.",
    "radial_velocity_rmse": "Track radial-velocity RMSE (m/s): error of the speed towards/away from the radar. "
    "Shown next to position: a track can sit on the right spot with the wrong velocity.",
    "velocity_rmse_2d": "Track 2-D velocity RMSE (m/s): error of the full velocity vector (needs truth that knows "
    "the direction of motion; n/a otherwise).",
}
TRACKER_HELP = {
    "tracker": (
        "Tracker - which tracker follows the detections.\n\n"
        "- gnn (default): the global nearest neighbour tracker ported from the Stone Soup tracking "
        "framework. Keeps hold of more objects, people especially, but makes more false tracks.\n"
        "- radarbench: RadarBench's own tracker (beta). Fewer false tracks and duplicates, loses more "
        "people. The association and motion settings below apply to it only."
    ),
    "association": (
        "Association - which detection belongs to which track, each frame.\n\n"
        "- gnn (global nearest neighbour): the single best one-to-one assignment over all tracks; "
        "fast and usually right when objects are apart.\n"
        "- jpda (joint probabilistic): when several detections could fit, the track takes a "
        "probability-weighted average instead of betting on one; better in crowds and clutter.\n"
        "- nn (nearest neighbour): each track greedily grabs its closest detection; simplest, "
        "mixes objects up most."
    ),
    "motion": (
        "Motion model - how a track predicts where its object will be next frame.\n\n"
        "- cv: constant velocity (straight lines); good for cars on a road.\n"
        "- ct: constant turn rate; follows curves.\n"
        "- imm: runs several models at once and weights them by how well each explains the data; handles "
        "objects that sometimes go straight and sometimes turn.\n"
        "- adaptive: also runs several models, including a very smooth one, so a steady but noisy "
        "target's speed is averaged over several frames (more accurate than one measurement). Trade-off: "
        "it reacts a frame or two late when an object suddenly speeds up or turns."
    ),
}


class ChainTracker:
    """A tracker plus a scorer for one chain. ``step`` once per frame; ``summary`` at the end."""

    def __init__(
        self, association: str = "gnn", motion: str = "cv", frame_period: float | None = None, tracker: str = "gnn"
    ):
        from ..tracking import TrackScorer
        from ..tracking_gnn import make_tracker

        self.kind = {"classic": "radarbench"}.get(tracker, tracker)
        self.tracker = (
            make_tracker("radarbench", association=association, motion=motion)
            if self.kind == "radarbench"
            else make_tracker("gnn")
        )
        self.scorer = TrackScorer()
        self.frame_period = frame_period
        self.scored = False
        self._trails: dict = {}

    def step(self, detections, t: float, truth=None) -> list[dict]:
        """Update with this frame's detections; returns drawable snapshots of the tracks (all statuses)."""
        if self.kind == "gnn":  # the GNN port reports confirmed tracks only; keep their trails here
            confirmed = self.tracker.update(list(detections or []), float(t))
            if truth is not None:
                self.scorer.add(float(t), confirmed, list(truth))
                self.scored = True
            alive = {tr.id for tr in confirmed}
            self._trails = {k: v for k, v in self._trails.items() if k in alive}
            out = []
            for tr in confirmed:
                hist = self._trails.setdefault(tr.id, [])
                snap = track_snapshot(tr)
                hist.append((float(t), np.asarray(tr.state, float)))
                del hist[:-20]
                snap["trail"] = np.array([h[1][:2] for h in hist]) if hist else np.zeros((0, 2))
                out.append(snap)
            return out
        tracks = self.tracker.update(list(detections or []), float(t))
        confirmed = [tr for tr in self.tracker.tracks if tr.confirmed and tr.status != "deleted"]
        if truth is not None:
            self.scorer.add(float(t), confirmed, list(truth))
            self.scored = True
        return (
            [track_snapshot(tr) for tr in self.tracker.tracks if tr.status != "deleted"] if tracks is not None else []
        )

    def summary(self) -> dict:
        if not self.scored:
            return {}
        out = self.scorer.summary()
        # per (frame number, true object) errors, for like-for-like A/B comparison (paired_track_errors)
        out["_pairs"] = {
            (k, p["truth"]): (
                p.get("position_error", math.nan),
                p.get("radial_velocity_error", math.nan),
                p.get("velocity_error_2d", math.nan),
            )
            for k, rec in enumerate(self.scorer.frames)
            for p in rec["pairs"]
        }
        return out


def track_snapshot(tr, trail: int = 20) -> dict:
    """A frozen copy of what the top-down view draws (tracks keep changing after this frame)."""
    st = np.asarray(tr.state, float)
    hist = [np.asarray(h[1], float)[:2] for h in (getattr(tr, "history", None) or [])[-trail:]]
    cov = np.asarray(tr.cov, float)[:2, :2] if getattr(tr, "cov", None) is not None and np.size(tr.cov) >= 4 else None
    return {
        "id": int(tr.id),
        "x": float(st[0]) if st.size > 0 else math.nan,
        "y": float(st[1]) if st.size > 1 else math.nan,
        "vx": float(st[2]) if st.size > 2 else math.nan,
        "vy": float(st[3]) if st.size > 3 else math.nan,
        "confirmed": bool(tr.confirmed),
        "kind": getattr(tr, "kind", "xy"),
        "trail": np.array(hist) if hist else np.zeros((0, 2)),
        "cov": cov,
    }


def tracking_summary(summary: dict, fallback: dict | None = None) -> dict:
    """Tracking metrics: bench's own (``summary["tracking"]``) when it has them, else Studio's."""
    t = (summary or {}).get("tracking")
    return dict(t) if t else dict(fallback or {})


def track_better(key: str, a, b) -> str | None:
    """Winner of one tracking row; small differences are noise (5 %; counts need a difference of 2)."""
    hib = TRACK_HIGHER_IS_BETTER.get(key)
    a, b = num(a), num(b)
    if hib is None or math.isnan(a) or math.isnan(b):
        return None
    if key in ("id_switches", "fragmentations"):
        tol = 1.5
    elif key == "track_purity":
        tol = 0.02
    else:
        tol = max(0.05 * max(abs(a), abs(b)), 1e-9)
    if abs(a - b) <= tol:
        return None
    return ("a" if a > b else "b") if hib else ("a" if a < b else "b")


def track_rows(ta: dict, tb: dict) -> list[tuple[str, str, str, str]]:
    """Rows of the tracking table. When the chains tracked different objects, the error rows'
    winner marks come from :func:`paired_track_errors` (like for like)."""
    out = []
    pt = paired_track_errors(ta, tb)
    differ = pt["n_pairs"] and (pt["n_a"] != pt["n_pairs"] or pt["n_b"] != pt["n_pairs"])
    for k in TRACK_ROWS:
        a, b = (ta or {}).get(k), (tb or {}).get(k)
        if differ and k in ("position_rmse", "radial_velocity_rmse", "velocity_rmse_2d"):
            w = track_better(k, *pt[k])
        else:
            w = track_better(k, a, b)
        unit = f" [{TRACK_UNITS[k]}]" if TRACK_UNITS[k] else ""
        f = lambda v, k=k: (
            "n/a"
            if not math.isfinite(num(v))
            else (str(int(v)) if k in ("id_switches", "fragmentations") else f"{num(v):.3g}")
        )
        out.append((k + unit, f(a), f(b), (w or "").upper()))
    return out


def format_track_table(ta: dict, tb: dict) -> str:
    rows = track_rows(ta, tb)
    w0 = max(len(r[0]) for r in rows)
    lines = [
        "tracking (tracker on each chain's detections):",
        f"{'metric':<{w0}}  {'A (baseline)':>12}  {'B (candidate)':>13}  better",
        f"{'-' * w0}  {'-' * 12}  {'-' * 13}  ------",
    ]
    lines += [f"{n:<{w0}}  {a:>12}  {b:>13}  {w}" for n, a, b, w in rows]
    pt = paired_track_errors(ta, tb)
    if pt["n_pairs"] and (pt["n_a"] != pt["n_pairs"] or pt["n_b"] != pt["n_pairs"]):
        lines.append(paired_track_text(pt))
    return "\n".join(lines)


def paired_track_errors(ta: dict, tb: dict) -> dict:
    """Track errors of A and B over the (frame, true object) cases BOTH chains were tracking.

    Same reason as :func:`paired_errors`: a chain that also tracks the hard, weak objects
    is measured on harder cases, so its overall RMSE is not like for like.
    Returns ``{"position_rmse": (a, b), "radial_velocity_rmse": (a, b), "velocity_rmse_2d": (a, b),
    "n_pairs": n, "n_a": .., "n_b": ..}``.
    """
    pa, pb = (ta or {}).get("_pairs") or {}, (tb or {}).get("_pairs") or {}
    common = sorted(set(pa) & set(pb), key=str)
    out = {"n_pairs": len(common), "n_a": len(pa), "n_b": len(pb)}
    for j, k in enumerate(("position_rmse", "radial_velocity_rmse", "velocity_rmse_2d")):
        va = [pa[c][j] for c in common if math.isfinite(num(pa[c][j])) and math.isfinite(num(pb[c][j]))]
        vb = [pb[c][j] for c in common if math.isfinite(num(pa[c][j])) and math.isfinite(num(pb[c][j]))]
        rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if v else math.nan
        out[k] = (rms(va), rms(vb))
    return out


def paired_track_text(p: dict) -> str:
    if not p or not p.get("n_pairs"):
        return ""
    parts = [
        f"{k.replace('_rmse', '').replace('_', ' ')} A {fmt(k, p[k][0])} / B {fmt(k, p[k][1])}"
        for k in ("position_rmse", "radial_velocity_rmse", "velocity_rmse_2d")
    ]
    return (
        f"Like-for-like track errors on the {p['n_pairs']} (frame, object) cases both chains tracked: "
        + "; ".join(parts)
        + " (m, m/s, m/s)."
    )
