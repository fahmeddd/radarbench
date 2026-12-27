"""Check :class:`radarbench.tracking_gnn.GNNTracker` against real Stone Soup, frame by frame.

The bar (``tests/evidence/gnn_port/equivalence_bar.json``, docs/validation.md section 10) was set before any
comparison: with identical detections, the same tracks (confirmed and held) every frame, the same
detection on the same track, states within 1e-6 m and m/s and covariances within 1e-6 relative.

How it works
------------
:class:`Lockstep` is a tracker object (``update(detections, t)``) holding both trackers. Every call
feeds the same detections to Stone Soup (:class:`radarbench.tracking_stonesoup.StoneSoupTracker`) and to
the port, takes a :func:`stonesoup_snapshot` and the port's :meth:`~radarbench.tracking_gnn.GNNTracker.snapshot`,
and compares them with :func:`compare_snapshots`. Tracks are matched by their *birth*: the time and
the index of the detection that started them, which both trackers record the same way. It returns one
tracker's confirmed tracks (``give``), so the usual scoring functions
(:mod:`validation.tracking_scores`) run unchanged and yield that tracker's metrics while the
comparison runs alongside. It also times each tracker's ``update``.

Needs the optional ``stonesoup`` package (only :class:`Lockstep` does; the comparison functions take
plain snapshots, so the stored golden files are checked without it).
"""

from __future__ import annotations

import math
import time

import numpy as np

STATE_ABS = 1e-6
COV_REL = 1e-6


def stonesoup_snapshot(sst, births: dict, index_of: dict, now_us: int) -> list[dict]:
    """The live tracks of a :class:`~radarbench.tracking_stonesoup.StoneSoupTracker` (confirmed and
    held in its ``MultiMeasurementInitiator``) in the form of ``GNNTracker.snapshot``.

    ``births`` maps a Stone Soup track id to its birth key and is filled here for tracks seen for the
    first time (they were born this frame); ``index_of`` maps ``id()`` of this frame's RadarBench
    detections to their index in the list passed to ``update``.
    """
    from stonesoup.types.update import Update

    from radarbench.tracking_stonesoup import _EPOCH as EPOCH

    out = []
    for confirmed, group in ((True, sst.tracks), (False, sst.initiator.holding_tracks)):
        for tr in group:
            if tr.id not in births:
                first = tr.states[0]
                births[tr.id] = (
                    (first.timestamp - EPOCH) // _us(),
                    index_of[id(first.hypothesis.measurement.metadata["rb"])],
                )
            last = tr.states[-1]
            det = None
            if isinstance(last, Update) and (last.timestamp - EPOCH) // _us() == now_us:
                det = index_of[id(last.hypothesis.measurement.metadata["rb"])]
            out.append(
                {
                    "birth": births[tr.id],
                    "confirmed": confirmed,
                    "det": det,
                    "x": np.asarray(tr.state_vector, float).ravel(),
                    "P": np.asarray(tr.covar, float),
                }
            )
    return out


def _us():
    from datetime import timedelta

    return timedelta(microseconds=1)


def compare_snapshots(
    ref: list[dict], port: list[dict], state_abs: float = STATE_ABS, cov_rel: float = COV_REL
) -> dict:
    """Compare one frame's snapshots (``ref``: Stone Soup, ``port``: the port).

    Returns ``count`` (the numbers of confirmed or held tracks differ, or the births do not match),
    ``assign`` (a matched track took a different detection, or changed status), ``state`` and ``cov``
    (out of tolerance) as booleans, the worst ``state_err`` (m, m/s) and ``cov_err`` (relative) over the
    matched tracks, and ``births_only_ref`` / ``births_only_port``.
    """
    a = {s["birth"]: s for s in ref}
    b = {s["birth"]: s for s in port}
    n_conf = (sum(s["confirmed"] for s in ref), sum(s["confirmed"] for s in port))
    count = (len(ref) != len(port)) or n_conf[0] != n_conf[1] or set(a) != set(b)
    assign, se, ce = False, 0.0, 0.0
    for k in set(a) & set(b):
        r, p = a[k], b[k]
        if r["det"] != p["det"] or r["confirmed"] != p["confirmed"]:
            assign = True
        se = max(se, float(np.max(np.abs(r["x"] - p["x"]))))
        ce = max(ce, float(np.max(np.abs(r["P"] - p["P"])) / max(float(np.max(np.abs(r["P"]))), 1e-300)))
    return {
        "count": count,
        "assign": assign,
        "state": se > state_abs,
        "cov": ce > cov_rel,
        "state_err": se,
        "cov_err": ce,
        "births_only_ref": sorted(set(a) - set(b)),
        "births_only_port": sorted(set(b) - set(a)),
    }


class Lockstep:
    """Run Stone Soup and the port on the same detections and compare them every frame.

    ``ss`` and ``port``: ready trackers (same settings). ``give``: "stonesoup" or "port", whose confirmed
    tracks ``update`` returns. ``stats`` accumulates: ``frames``, frames with a mismatch of each kind
    (``count``, ``assign``, ``state``, ``cov``), the worst ``state_err`` and ``cov_err``, the ``first``
    mismatch (frame, details), ``outputs`` (frames whose returned tracks differ in id, range, radial
    velocity or angle by more than the state tolerance) and the time spent in each tracker.
    """

    def __init__(self, ss, port, give: str = "stonesoup", label: str = ""):
        self.ss, self.port, self.give, self.label = ss, port, give, label
        self._births: dict = {}
        self.stats = {
            "frames": 0,
            "count": 0,
            "assign": 0,
            "state": 0,
            "cov": 0,
            "outputs": 0,
            "state_err": 0.0,
            "cov_err": 0.0,
            "first": None,
            "t_stonesoup": 0.0,
            "t_port": 0.0,
            "tracks_compared": 0,
        }

    def update(self, detections, t):
        from radarbench.tracking_gnn import time_us

        dets = list(detections)
        t0 = time.perf_counter()
        a = self.ss.update(dets, t)
        t1 = time.perf_counter()
        b = self.port.update(dets, t)
        t2 = time.perf_counter()
        st = self.stats
        st["t_stonesoup"] += t1 - t0
        st["t_port"] += t2 - t1
        now = time_us(t)
        index_of = {id(d): i for i, d in enumerate(dets)}
        ref = stonesoup_snapshot(self.ss, self._births, index_of, now)
        c = compare_snapshots(ref, self.port.snapshot())
        st["frames"] += 1
        st["tracks_compared"] += len(ref)
        bad = False
        for k in ("count", "assign", "state", "cov"):
            if c[k]:
                st[k] += 1
                bad = True
        st["state_err"] = max(st["state_err"], c["state_err"])
        st["cov_err"] = max(st["cov_err"], c["cov_err"])
        if not _same_outputs(a, b):
            st["outputs"] += 1
            bad = True
        if bad and st["first"] is None:
            st["first"] = {
                "frame": st["frames"] - 1,
                "t": t,
                "label": self.label,
                **{
                    k: c[k]
                    for k in (
                        "count",
                        "assign",
                        "state",
                        "cov",
                        "state_err",
                        "cov_err",
                        "births_only_ref",
                        "births_only_port",
                    )
                },
            }
        return a if self.give == "stonesoup" else b

    @property
    def confirmed_tracks(self):
        return self.ss.confirmed_tracks if self.give == "stonesoup" else self.port.confirmed_tracks


def _same_outputs(a, b, tol: float = STATE_ABS) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x.id != y.id:
            return False
        for u, v in ((x.range, y.range), (x.radial_velocity, y.radial_velocity), (x.angle_deg, y.angle_deg)):
            if math.isnan(u) and math.isnan(v):
                continue
            if not abs(u - v) <= tol:
                return False
    return True


def merge_stats(stats: list[dict]) -> dict:
    """Sum a list of :class:`Lockstep` ``stats`` (worst errors, first mismatch of the first that has one)."""
    out = {
        "frames": 0,
        "count": 0,
        "assign": 0,
        "state": 0,
        "cov": 0,
        "outputs": 0,
        "state_err": 0.0,
        "cov_err": 0.0,
        "first": None,
        "t_stonesoup": 0.0,
        "t_port": 0.0,
        "tracks_compared": 0,
    }
    for s in stats:
        for k in ("frames", "count", "assign", "state", "cov", "outputs", "t_stonesoup", "t_port", "tracks_compared"):
            out[k] += s[k]
        out["state_err"] = max(out["state_err"], s["state_err"])
        out["cov_err"] = max(out["cov_err"], s["cov_err"])
        if out["first"] is None and s["first"] is not None:
            out["first"] = s["first"]
    return out
