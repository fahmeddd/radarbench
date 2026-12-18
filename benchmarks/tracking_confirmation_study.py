"""Which track-confirmation and reporting rules buy coverage without buying false tracks?

Run on the TUNING data only (CARRADA 2019-09-16-12-52-12, 2019-09-16-13-11-12, 2020-02-28-12-16-05 and
RadarScenes sequence_1), with the data under ``RADARBENCH_DATA_DIR``::

    python benchmarks/tracking_confirmation_study.py            # all rows, about 5 minutes
    python benchmarks/tracking_confirmation_study.py --quick    # three rows
    python benchmarks/tracking_confirmation_study.py --only=limit   # rows whose label starts with "limit"

The numbers behind "Confirmation and reporting rules" in docs/validation.md, section 10.

First principles
----------------
A tracker cannot tell, from one detection, whether it is a new object or a false alarm. It waits for
more: an *M-of-N* rule reports a track once it has M detections in its first N frames. A higher M means
fewer false tracks and a later start on every real object. So coverage and false tracks move together,
and a new rule is only better if it gives more coverage *at the same false-track rate*. This script
prints, for each rule, the coverage per class and the false tracks per frame, so rules can be compared
against the M-of-N curve (the first rows), not against one M-of-N setting.

Rules compared, all on top of ``carrada.ROBUST_TRACKING`` (merging, blanking, grouping):

* M-of-N with several M and N (the reference curve);
* score-based confirmation: report a track as soon as its log-likelihood-ratio score (Blackman and
  Popoli, *Design and Analysis of Modern Tracking Systems*, 1999, ch. 6) passes a threshold after at
  least two hits, or when it meets M of N (whichever comes first);
* the same score with a *clutter map*: the false-alarm density in the score is learned per cell of
  measurement space from the detections no confirmed track took, so a track must show more where false
  alarms are common;
* ``confirmed_first`` (track-priority association) and ``report_misses`` (stop reporting a track that
  coasts), the two options added to :class:`radarbench.Tracker` after this study.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import radarbench as rb
from radarbench.validation import carrada as CA
from radarbench.validation import tracking_scores as TS

BASE = CA.ROBUST_TRACKING


class ScoreConfirm(rb.Tracker):
    """Also confirm a tentative track once it has 2 hits and a score of at least ``threshold``."""

    threshold = 12.0

    def _evidence_enough(self, tr):
        return super()._evidence_enough(tr) or (tr.hits >= 2 and tr.score >= self.threshold)


class ClutterMapConfirm(ScoreConfirm):
    """ScoreConfirm with a clutter map: the false-alarm density in the score is the recent rate of
    detections that no confirmed track took, in the detection's cell and its neighbours (range 2 m,
    angle 4 deg, Doppler 1 m/s; range-only: 1 m by 0.5 m/s), averaged over about ``tau`` frames. Until
    the map has seen ``tau`` frames it is blended with the fixed ``clutter_density``."""

    tau = 100

    def __init__(self, **kw):
        super().__init__(**kw)
        self._map, self._frame, self._keep = {}, 0, 1 - 1 / self.tau

    def _cell(self, d):
        if self.use_angle and math.isfinite(d.angle_deg):
            return (int(d.range // 2.0), int(d.angle_deg // 4.0), int(d.velocity // 1.0)), 2.0 * math.radians(4.0)
        return (int(d.range // 1.0), int(d.velocity // 0.5)), 0.5

    def _rate(self, key):
        c, last = self._map.get(key, (0.0, self._frame))
        return c * self._keep ** (self._frame - last) * (1 - self._keep)

    def _clutter_at(self, det):
        key, vol = self._cell(det)
        offs = [()]
        for _ in key:
            offs = [o + (i,) for o in offs for i in (-1, 0, 1)]
        rate = sum(self._rate(tuple(a + b for a, b in zip(key, o))) for o in offs) / len(offs)
        w = min(1.0, self._frame / self.tau)
        return max(w * rate / vol + (1 - w) * self.clutter_density, 0.1 * self.clutter_density)

    def update(self, detections, t, ego=None):
        out = super().update(detections, t, ego)
        dets = [d for d in detections if self._comps(d)]
        conf = {tr.id for tr in out}
        taken = {di for tid, di in self.last_assignment.items() if tid in conf}
        self._frame += 1
        for di, d in enumerate(dets):
            if di in taken or not (math.isfinite(d.range) and math.isfinite(d.velocity)):
                continue
            key, _ = self._cell(d)
            c, last = self._map.get(key, (0.0, self._frame))
            self._map[key] = (c * self._keep ** (self._frame - last) + 1.0, self._frame)
        return out


class ReportFrom(rb.Tracker):
    """Not a usable rule, a limit: also report every live tentative track with at least ``hits`` hits.
    With ``hits=1`` this is the most coverage any confirmation rule could reach with this association."""

    hits = 1

    def update(self, detections, t, ego=None):
        super().update(detections, t, ego)
        return [tr for tr in self.tracks if tr.confirmed or (tr.hits >= self.hits and tr.status != "deleted")]


def rows(quick: bool = False):
    """(label, tracker class, class attributes, extra Tracker keyword arguments)."""
    mofn = [(f"M-of-N {m}/{n}", rb.Tracker, {}, {"confirm_hits": m, "confirm_window": n})
            for m, n in ([(4, 5), (5, 6), (6, 7)] if quick else [(3, 5), (4, 5), (4, 6), (5, 6), (5, 7), (6, 7)])]
    if quick:
        return mofn
    return mofn + [
        ("score >= 10, or 5/6", ScoreConfirm, {"threshold": 10.0}, {}),
        ("score >= 14, or 5/6", ScoreConfirm, {"threshold": 14.0}, {}),
        ("clutter map, score >= 10, or 5/6", ClutterMapConfirm, {"threshold": 10.0}, {}),
        ("clutter map, score >= 14, or 5/6", ClutterMapConfirm, {"threshold": 14.0}, {}),
        ("5/6 + confirmed_first", rb.Tracker, {}, {"confirmed_first": True}),
        ("5/6 + report_misses=1", rb.Tracker, {}, {"report_misses": 1}),
        ("4/5 + confirmed_first + report_misses=1", rb.Tracker, {},
         {"confirm_hits": 4, "confirm_window": 5, "confirmed_first": True, "report_misses": 1}),
        ("limit: report from the 2nd hit", ReportFrom, {"hits": 2}, {}),
        ("limit: report from the 1st detection", ReportFrom, {"hits": 1}, {}),
    ]


def study(quick: bool = False, root=None, only=None):
    """Score every rule on the tuning data; returns a list of (label, CARRADA scores, RadarScenes scores)."""
    root = Path(root or os.environ["RADARBENCH_DATA_DIR"])
    seqs = [next(root.glob(f"carrada/**/{n}")) for n in CA.TUNING_SEQUENCES]
    out = []
    for label, cls, attrs, extra in rows(quick):
        if only is not None and not label.startswith(only):
            continue
        def make(base, cls=cls, attrs=attrs, extra=extra):
            obj = cls(**{**base, **BASE["tracker"], **extra})
            for k, v in attrs.items():
                setattr(obj, k, v)
            return obj
        ca = TS.carrada_scores(seqs, BASE, tracker_factory=lambda m=make: m(
            {"sigma_a": 2.0, "range_std": 0.1, "velocity_std": 0.2, "use_angle": False}))
        rs = TS.radarscenes_track_scores(TS.radarscenes_dir("sequence_1", root), BASE,
                                         # RECORD_TRACKER: the study predates the iteration guard (17 Dec 2026)
                                         tracker_factory=lambda m=make: m({**TS.RS_TRACKER_BASE, **TS.RECORD_TRACKER}))
        out.append((label, ca, rs))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    print("| rule | CARRADA coverage ped / cyc / car | CARRADA false/frame | CARRADA GOSPA "
          "| RadarScenes coverage car / large / ped | RadarScenes false/scan | RadarScenes GOSPA |")
    print("|---|---|---|---|---|---|---|")
    only = next((a.split("=", 1)[1] for a in argv if a.startswith("--only=")), None)
    for label, ca, rs in study("--quick" in argv, only=only):
        cov = " / ".join(f"{ca[c]['coverage'][0]:.3f}" for c in ("pedestrian", "cyclist", "car"))
        rcov = " / ".join(f"{rs[c]['coverage'][0]:.3f}" for c in ("car", "large_vehicle", "pedestrian"))
        print(f"| {label} | {cov} | {ca['false_per_frame'][0]:.3f} | {ca['gospa'][0]:.3f} "
              f"| {rcov} | {rs['false_per_scan'][0]:.3f} | {rs['gospa'][0]:.3f} |", flush=True)


if __name__ == "__main__":
    main()
