"""How good tracks are against the truth: OSPA, GOSPA, and errors in position and velocity.

Use these through :mod:`radarbench.tracking`."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from .tracking import Track


def nees(track: Track, truth_state) -> float:
    """Normalised estimation error squared e^T P^-1 e for ``[x, y, vx, vy]``.

    If the filter's covariance is honest, NEES is chi-square with 4 degrees of
    freedom (mean 4); much larger means the filter is overconfident.
    """
    e = np.asarray(truth_state, float)[:4] - track.state
    return float(e @ np.linalg.solve(track.cov, e))


@dataclass
class TruthPoint:
    """A true object at one instant: position (m) and velocity (m/s; NaN if unknown)."""

    label: str
    x: float
    y: float
    vx: float = float("nan")
    vy: float = float("nan")
    vr: float = float("nan")

    @property
    def range(self) -> float:
        return math.hypot(self.x, self.y)

    @property
    def radial_velocity(self) -> float:
        if math.isfinite(self.vr):
            return self.vr
        return (self.x * self.vx + self.y * self.vy) / max(self.range, 1e-9)


def truth_point(obj, t: float, index: int = 0) -> TruthPoint:
    """Turn a truth object into a :class:`TruthPoint` at time ``t``.

    * ``TruthPoint``: used as is (a snapshot).
    * ``CartesianTarget``-like (has ``x, y, vx, vy``): a straight-line
      trajectory, evaluated at ``t``.
    * ``Target``-like (has ``range, velocity, angle_deg``): a snapshot already at
      ``t`` (as :func:`radarbench.simulate_scene` yields); only the radial velocity
      is known, so the 2-D velocity is NaN.
    """
    if isinstance(obj, TruthPoint):
        return obj
    label = getattr(obj, "label", "") or f"truth{index}"
    if hasattr(obj, "vx"):
        return TruthPoint(label, obj.x + obj.vx * t, obj.y + obj.vy * t, obj.vx, obj.vy)
    th = math.radians(obj.angle_deg)
    r = obj.range if math.isfinite(obj.range) else float("nan")
    return TruthPoint(label, r * math.sin(th), r * math.cos(th), vr=obj.velocity)


def _cdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1))


def _opt_assign(cost: np.ndarray) -> list[tuple[int, int]]:
    from .bench import assign_min_cost as _assign

    return _assign(cost) if cost.size else []


def ospa(estimates, truths, c: float = 10.0, p: float = 2.0) -> dict:
    """OSPA distance between two point sets (Schuhmacher, Vo & Vo 2008).

    Pair the smaller set optimally with the larger one; each pair costs its
    distance (capped at ``c``) and every unpaired point costs ``c``; average over
    the larger count and take the p-th root. 0 = perfect; ``c`` = nothing right.
    Returns ``{"ospa", "localisation", "cardinality"}`` (the two parts add up to
    ospa^p before the root).
    """
    x = np.asarray(estimates, float).reshape(len(estimates), -1) if len(estimates) else np.zeros((0, 2))
    y = np.asarray(truths, float).reshape(len(truths), -1) if len(truths) else np.zeros((0, 2))
    m, n = sorted((len(x), len(y)))
    if n == 0:
        return {"ospa": 0.0, "localisation": 0.0, "cardinality": 0.0}
    loc = 0.0
    if m:
        d = np.minimum(_cdist(x, y), c) ** p
        loc = sum(d[i, j] for i, j in _opt_assign(d))
    card = c**p * (n - m)
    return {
        "ospa": float(((loc + card) / n) ** (1 / p)),
        "localisation": float((loc / n) ** (1 / p)),
        "cardinality": float((card / n) ** (1 / p)),
    }


def gospa(estimates, truths, c: float = 10.0, p: float = 2.0, alpha: float = 2.0) -> dict:
    """GOSPA distance (Rahmathullah, Garcia-Fernandez & Svensson 2017), alpha = 2.

    Unlike OSPA it is not averaged, so it grows with the number of mistakes,
    and with alpha = 2 it splits into localisation error of the pairs closer
    than ``c``, plus ``c^p / 2`` per missed target and per false track.
    Returns ``{"gospa", "localisation", "missed", "false", "n_missed", "n_false"}``.
    """
    x = np.asarray(estimates, float).reshape(len(estimates), -1) if len(estimates) else np.zeros((0, 2))
    y = np.asarray(truths, float).reshape(len(truths), -1) if len(truths) else np.zeros((0, 2))
    pairs = []
    if len(x) and len(y):
        d = _cdist(x, y)
        cost = np.minimum(d, c) ** p
        # leaving both unpaired costs c^p/alpha each = c^p (alpha = 2): only pairs closer than c help
        pairs = [(i, j) for i, j in _opt_assign(cost) if d[i, j] < c]
        loc = float(sum(d[i, j] ** p for i, j in pairs))
    else:
        loc = 0.0
    n_false, n_missed = len(x) - len(pairs), len(y) - len(pairs)
    half = c**p / alpha
    total = loc + half * (n_false + n_missed)
    return {
        "gospa": float(total ** (1 / p)),
        "localisation": float(loc ** (1 / p)),
        "missed": float((half * n_missed) ** (1 / p)),
        "false": float((half * n_false) ** (1 / p)),
        "n_missed": n_missed,
        "n_false": n_false,
    }


def _rms(v) -> float:
    a = np.asarray([x for x in v if math.isfinite(x)], float)
    return float(np.sqrt(np.mean(a**2))) if a.size else float("nan")


class TrackScorer:
    """Score tracker output against truth, frame by frame.

    Call :meth:`add` once per frame with the reported (confirmed) tracks and the
    true objects present, then :meth:`summary` / :meth:`report`.

    Per frame, tracks and truths are paired one-to-one (Hungarian algorithm) by
    distance: 2-D position for range+angle tracks, range for range-only tracks,
    radial velocity for Doppler-only tracks. A pair counts only if closer than
    ``max_distance`` (m) or ``max_velocity_distance`` (m/s, Doppler tracks).

    Metrics, all from the pairing history:

    * **OSPA / GOSPA** per frame (position, cut-off ``c``), averaged.
    * **ID switches**: a true object is followed by a different track ID than
      the last one that followed it (CLEAR-MOT, Bernardin & Stiefelhagen 2008).
    * **Fragmentations**: a true object's coverage stops and later resumes.
    * **Track purity**: of the frames a track was paired, the share spent on its
      most frequent true object (1 = never jumped between objects).
    * **False tracks**: tracks paired with a true object in under half of the
      frames they were reported; plus the mean number of unpaired tracks per frame.
    * **Time to confirm**: first time an object is followed minus first time it
      was present.
    * **Errors**: per object and per track, RMS position, range, radial-velocity
      and 2-D velocity error (estimate minus truth). Velocity is always checked:
      a track can sit on the right spot while its velocity is wrong.
    """

    def __init__(self, max_distance: float = 5.0, max_velocity_distance: float = 2.0, c: float = 10.0, p: float = 2.0):
        self.max_distance, self.max_velocity_distance = max_distance, max_velocity_distance
        self.c, self.p = c, p
        self.frames: list[dict] = []
        self._last: dict[str, int] = {}

    def add(self, t: float, tracks: Sequence[Track], truth: Sequence) -> dict:
        tps = [truth_point(o, t, i) for i, o in enumerate(truth)]
        tracks = list(tracks)
        cost = np.full((len(tracks), len(tps)), 1e9)
        for a, tr in enumerate(tracks):
            for b, tp in enumerate(tps):
                if tr.kind == "xy":
                    dn = math.hypot(tr.state[0] - tp.x, tr.state[1] - tp.y) / self.max_distance
                elif tr.kind == "range":
                    dn = abs(tr.range - tp.range) / self.max_distance
                else:
                    dn = abs(tr.radial_velocity - tp.radial_velocity) / self.max_velocity_distance
                if math.isfinite(dn) and dn <= 1:
                    cost[a, b] = dn
        # CLEAR-MOT rule: a (truth, track) correspondence from the last frame is kept
        # while it stays within the threshold, so two objects passing close by do not
        # make the score flip between them; the rest are paired optimally.
        pairs = []
        id_of = {tr.id: a for a, tr in enumerate(tracks)}
        lab_of = {tp.label: b for b, tp in enumerate(tps)}
        for lab, tid in self._last.items():
            a, b = id_of.get(tid), lab_of.get(lab)
            if a is not None and b is not None and cost[a, b] < 1e8:
                pairs.append((a, b))
        if cost.size:
            ka, kb = {a for a, _ in pairs}, {b for _, b in pairs}
            ra = [a for a in range(len(tracks)) if a not in ka]
            rb = [b for b in range(len(tps)) if b not in kb]
            if ra and rb:
                sub = cost[np.ix_(ra, rb)]
                pairs += [(ra[i], rb[j]) for i, j in _opt_assign(sub) if sub[i, j] < 1e8]
        self._last = {tps[b].label: tracks[a].id for a, b in pairs}
        xy = [tr.state[:2] for tr in tracks if tr.kind == "xy"]
        tpos = [(tp.x, tp.y) for tp in tps if math.isfinite(tp.x)]
        rec = {
            "t": t,
            "truth": [tp.label for tp in tps],
            "tracks": [tr.id for tr in tracks],
            "pairs": [],
            "ospa": ospa(xy, tpos, self.c, self.p),
            "gospa": gospa(xy, tpos, self.c, self.p),
        }
        for a, b in pairs:
            tr, tp = tracks[a], tps[b]
            pos = math.hypot(tr.state[0] - tp.x, tr.state[1] - tp.y) if tr.kind == "xy" else float("nan")
            v2 = math.hypot(tr.state[2] - tp.vx, tr.state[3] - tp.vy) if tr.kind == "xy" else float("nan")
            rec["pairs"].append(
                {
                    "track": tr.id,
                    "truth": tp.label,
                    "position_error": pos,
                    "range_error": tr.range - tp.range,
                    "radial_velocity_error": tr.radial_velocity - tp.radial_velocity,
                    "velocity_error_2d": v2,
                }
            )
        self.frames.append(rec)
        return rec

    def summary(self) -> dict:
        fr = self.frames
        first_seen, first_track, last_tid, gap = {}, {}, {}, {}
        id_sw, frag = {}, {}
        per_truth: dict[str, list] = {}
        per_track: dict[int, dict] = {}
        unpaired = []
        for rec in fr:
            paired = {p["truth"]: p for p in rec["pairs"]}
            for lab in rec["truth"]:
                first_seen.setdefault(lab, rec["t"])
                id_sw.setdefault(lab, 0)
                frag.setdefault(lab, 0)
                if lab in paired:
                    tid = paired[lab]["track"]
                    first_track.setdefault(lab, rec["t"])
                    if lab in last_tid and last_tid[lab] != tid:
                        id_sw[lab] += 1
                    if gap.get(lab):
                        frag[lab] += 1
                    last_tid[lab], gap[lab] = tid, False
                    per_truth.setdefault(lab, []).append(paired[lab])
                elif lab in last_tid:
                    gap[lab] = True
            by_track = {p["track"]: p for p in rec["pairs"]}
            for tid in rec["tracks"]:
                d = per_track.setdefault(tid, {"frames": 0, "truths": {}, "errs": []})
                d["frames"] += 1
                if tid in by_track:
                    lab = by_track[tid]["truth"]
                    d["truths"][lab] = d["truths"].get(lab, 0) + 1
                    d["errs"].append(by_track[tid])
            unpaired.append(len(rec["tracks"]) - len(rec["pairs"]))

        def errs(lst):
            return {
                "position_rmse": _rms(e["position_error"] for e in lst),
                "range_rmse": _rms(e["range_error"] for e in lst),
                "radial_velocity_rmse": _rms(e["radial_velocity_error"] for e in lst),
                "velocity_rmse_2d": _rms(e["velocity_error_2d"] for e in lst),
            }

        tracks_out, n_false, dom_sum, matched_sum = {}, 0, 0, 0
        for tid, d in per_track.items():
            matched = sum(d["truths"].values())
            dom = max(d["truths"].values()) if d["truths"] else 0
            dom_sum, matched_sum = dom_sum + dom, matched_sum + matched
            false = matched < 0.5 * d["frames"]
            n_false += false
            tracks_out[tid] = {
                "frames": d["frames"],
                "truth": max(d["truths"], key=d["truths"].get) if dom else None,
                "purity": dom / matched if matched else float("nan"),
                "false": false,
                **errs(d["errs"]),
            }
        all_pairs = [p for rec in fr for p in rec["pairs"]]
        duration = (fr[-1]["t"] - fr[0]["t"]) if len(fr) > 1 else float("nan")
        ttc = {lab: (first_track[lab] - first_seen[lab]) if lab in first_track else float("nan") for lab in first_seen}
        n = len(fr)
        return {
            "n_frames": n,
            "ospa": float(np.mean([r["ospa"]["ospa"] for r in fr])) if n else float("nan"),
            "gospa": float(np.mean([r["gospa"]["gospa"] for r in fr])) if n else float("nan"),
            "gospa_missed_per_frame": float(np.mean([r["gospa"]["n_missed"] for r in fr])) if n else float("nan"),
            "gospa_false_per_frame": float(np.mean([r["gospa"]["n_false"] for r in fr])) if n else float("nan"),
            "id_switches": int(sum(id_sw.values())),
            "fragmentations": int(sum(frag.values())),
            "track_purity": dom_sum / matched_sum if matched_sum else float("nan"),
            "n_tracks": len(per_track),
            "n_false_tracks": int(n_false),
            "false_tracks_per_frame": float(np.mean(unpaired)) if n else float("nan"),
            "false_track_rate_per_s": n_false / duration if duration and duration > 0 else float("nan"),
            "time_to_confirm": ttc,
            "mean_time_to_confirm": (
                float(np.mean([v for v in ttc.values() if math.isfinite(v)]))
                if any(math.isfinite(v) for v in ttc.values())
                else float("nan")
            ),
            "coverage": {lab: len(per_truth.get(lab, [])) / sum(lab in r["truth"] for r in fr) for lab in first_seen},
            **errs(all_pairs),
            "per_truth": {
                lab: {"id_switches": id_sw[lab], "fragmentations": frag[lab], **errs(v)}
                for lab, v in ((k, per_truth.get(k, [])) for k in first_seen)
            },
            "per_track": tracks_out,
        }

    def report(self, label: str = "") -> str:
        s = self.summary()
        lines = [label] if label else []
        lines.append(
            f"OSPA {s['ospa']:.2f} m  GOSPA {s['gospa']:.2f} m  ID switches {s['id_switches']}  "
            f"fragmentations {s['fragmentations']}  purity {s['track_purity']:.2f}  "
            f"false tracks {s['n_false_tracks']}"
        )
        lines.append(f"{'truth':<12}{'cover':>6}{'t_conf':>8}{'pos rms':>9}{'vr rms':>8}{'v2d rms':>9}")
        for lab, d in s["per_truth"].items():
            lines.append(
                f"{lab:<12}{s['coverage'][lab]:>6.2f}{s['time_to_confirm'][lab]:>7.2f}s"
                f"{d['position_rmse']:>8.2f}m{d['radial_velocity_rmse']:>6.2f}m/s"
                f"{d['velocity_rmse_2d']:>6.2f}m/s"
            )
        return "\n".join(lines)


def score_tracks(frames, **kwargs) -> dict:
    """Convenience: ``frames`` = iterable of (t, tracks, truth) -> :meth:`TrackScorer.summary`."""
    sc = TrackScorer(**kwargs)
    for t, tracks, truth in frames:
        sc.add(t, tracks, truth)
    return sc.summary()
