"""Why does Stone Soup GNN cover pedestrians and cyclists better than RadarBench's tracker? (TUNING data only)

    python benchmarks/tracking_gap_study.py                 # CARRADA tuning sequences under RADARBENCH_DATA_DIR
    python benchmarks/tracking_gap_study.py --root=DIR ...  # add sequences from another data root (DIR/carrada/Carrada)

The numbers behind "Round 3: where the people coverage gap comes from" in docs/validation.md, section 10.

First principles
----------------
Both trackers get identical grouped detections, so any frame one covers and the other misses is the
tracker's doing. Two questions:

1. **Cause table.** For every labelled pedestrian/cyclist frame that the detector saw, that Stone Soup GNN
   covers and RadarBench misses, the one reason RadarBench has no reported track on it (first that applies):
   (a) no grouped detection within the gate of the object (nothing to track; a detector question);
   (b) the object's echo was grouped into a detection centred on another object;
   (c) its detection was taken by another track;
   (d) a track is on it but not yet confirmed;
   (e) a confirmed track is on it but hidden (coasting) or was deleted for missing;
   (f) suppressed by a neighbour rule (sidelobe blanking, birth exclusion, merging, "part of a confirmed track");
   (g) other.
2. **Component swaps.** RadarBench's tracker with one part changed to Stone Soup's behaviour at a time
   (everything else fixed), then all at once; coverage, false tracks, tracks per object and GOSPA for each.
"""
from __future__ import annotations

import collections
import os
import sys
from pathlib import Path

import numpy as np

import radarbench as rb
from radarbench.validation import carrada as CA
from radarbench.validation import tracking_scores as TS

BASE = {"sigma_a": 2.0, "range_std": 0.1, "velocity_std": 0.2, "use_angle": False}
ROBUST = CA.ROBUST_TRACKING["tracker"]
#: Stone Soup's behaviour expressed in RadarBench's options (tracking_stonesoup: MultiMeasurementInitiator with
#: min_points=5 and a 2-step deleter for held tracks, which only see detections the confirmed tracks left).
SS_CONFIRM = {"confirm_hits": 5, "confirm_window": 10_000, "tentative_max_misses": 2, "confirmed_first": True}
SWAPS = {
    "RadarBench robust (current default)": {},
    "no sidelobe blanking": {"sidelobe_db": None},
    "no merging": {"merge_range": None},
    "no birth exclusion": {"birth_exclusion_probability": 0.0},
    "Stone Soup confirmation (5 hits in any window, confirmed first)": SS_CONFIRM,
    "all four (RadarBench made Stone-Soup-like)": {"sidelobe_db": None, "merge_range": None,
                                                    "birth_exclusion_probability": 0.0, **SS_CONFIRM},
}


def tuning_sequences(extra_roots=()):
    seqs = [p for p in CA.sequences() if p.name in CA.TUNING_SEQUENCES]
    for root in extra_roots:
        seqs += [p for p in CA.sequences(root) if p.name in NEW_TUNING]
    return seqs


#: Chosen by a written rule on labels only (docs/validation.md, section 10, round 3), split "Train".
NEW_TUNING = ("2020-02-28-12-12-16", "2020-02-28-12-22-05", "2020-02-28-13-05-44", "2020-02-28-13-06-53",
              "2020-02-28-13-09-58", "2020-02-28-13-10-51", "2020-02-28-13-12-42", "2020-02-28-13-13-43",
              "2020-02-28-13-15-36")
#: Same rule, splits "Test" and "Validation": the untouched round-3 exam set.
NEW_EXAM = ("2020-02-28-12-13-54", "2020-02-28-12-20-22", "2020-02-28-12-23-30", "2020-02-28-13-07-38")


def causes(seqs, cfg=None):
    """Cause table: Counter of (class, cause letter) over the frames Stone Soup covers and RadarBench misses."""
    cfg = CA.ROBUST_TRACKING if cfg is None else cfg
    out, total = collections.Counter(), collections.Counter()
    for sd in seqs:
        boxes = CA.read_boxes(sd)
        v_ax, r_ax = CA.axes()
        frames = sorted(int(f.stem) for f in (Path(sd) / "range_doppler_raw").glob("*.npy"))
        me = rb.Tracker(**{**BASE, **cfg["tracker"]})
        ss = TS.stonesoup_factory("carrada")()
        prev_on: dict = {}
        for k, raw in CA._map_detections(sd, frames, CA.estimate_n_integrated(sd), 1e-3):
            dets = rb.cluster_detections(raw, **{**cfg["cluster"], "angle_gap_deg": None})
            n_merged = len(me.merged)
            a = me.update(dets, k * CA.CONVENTIONS["frame_period_s"])
            b = ss.update(dets, k * CA.CONVENTIONS["frame_period_s"])
            if k not in boxes:
                continue
            blanked = me._sidelobes(dets) if me.sidelobe_db is not None else set()
            for bi, (r0, d0, r1, d1, c) in enumerate(boxes[k]):
                cls = CA.CLASSES[c]
                if cls not in ("pedestrian", "cyclist"):
                    continue
                rr, vv = np.sort(r_ax[[r0, r1]]), np.sort(v_ax[[d0, d1]])

                def inb(r, v, m=1.0, rr=rr, vv=vv):
                    return rr[0] - m <= r <= rr[1] + m and vv[0] - m <= v <= vv[1] + m

                seen = any(rr[0] - .1 <= d.range <= rr[1] + .1 and vv[0] - .05 <= d.velocity <= vv[1] + .05 for d in raw)
                if not seen:
                    continue
                A = any(inb(t.range, t.radial_velocity) for t in a)
                B = any(inb(t.range, t.radial_velocity) for t in b)
                total[(cls, A, B)] += 1
                if not (B and not A):
                    continue
                live = [t for t in me.tracks if inb(t.range, t.radial_velocity)]
                dd = [i for i, d in enumerate(dets) if inb(d.range, d.velocity)]
                raw_in = [d for d in raw if rr[0] - .1 <= d.range <= rr[1] + .1 and vv[0] - .05 <= d.velocity <= vv[1] + .05]
                gone_ids = prev_on.get((sd.name, bi), set()) - {t.id for t in me.tracks}
                merged_now = {x for _, x in me.merged[n_merged:]}
                if any(t.confirmed for t in live):
                    cause = "e"
                elif live:
                    cause = "f" if me.merge_range is not None and any(me._part_of_confirmed(t) for t in live) else "d"
                elif not dd:
                    cause = "b" if raw_in and dets else "a"
                elif any(di in dd for di in me.last_assignment.values()):
                    cause = "c"
                elif all(i in blanked for i in dd) or gone_ids & merged_now or any(
                        (ti, i) in getattr(me, "_near", set()) for ti in range(len(me.tracks)) for i in dd):
                    cause = "f"
                elif gone_ids:
                    cause = "e"
                else:
                    cause = "g"
                out[(cls, cause)] += 1
            prev_on = {(sd.name, bi): {t.id for t in me.tracks if rr[0] - 1 <= t.range <= rr[1] + 1}
                       for bi, (r0, d0, r1, d1, c) in enumerate(boxes[k]) for rr in [np.sort(r_ax[[r0, r1]])]}
    return out, total


def swaps(seqs):
    """Component-swap table: {label: carrada_scores result}; plus Stone Soup GNN itself."""
    res = {}
    for label, extra in SWAPS.items():
        res[label] = TS.carrada_scores(seqs, {"tracker": {**ROBUST, **extra}, "cluster": CA.ROBUST_TRACKING["cluster"]})
    res["Stone Soup GNN"] = TS.carrada_scores(seqs, CA.ROBUST_TRACKING, tracker_factory=TS.stonesoup_factory("carrada"))
    return res


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    roots = [a.split("=", 1)[1] for a in argv if a.startswith("--root=")]
    seqs = tuning_sequences(roots)
    print("tuning sequences:", [p.name for p in seqs])
    cnt, tot = causes(seqs)
    print("\n| class | frames seen | SS covers, RB misses | (a) | (b) | (c) | (d) | (e) | (f) | (g) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for cls in ("pedestrian", "cyclist"):
        seen = sum(v for (c, *_), v in tot.items() if c == cls)
        gap = tot[(cls, False, True)]
        print(f"| {cls} | {seen} | {gap} | " + " | ".join(str(cnt[(cls, x)]) for x in "abcdefg") + " |")
    print("\n| tracker | coverage ped / cyc / car | tracks per object ped / cyc / car | false/frame | GOSPA |")
    print("|---|---|---|---|---|")
    for label, r in swaps(seqs).items():
        cov = " / ".join(f"{r[c]['coverage'][0]:.3f}" for c in ("pedestrian", "cyclist", "car") if c in r)
        tpo = " / ".join(f"{r[c]['tracks_per_object'][0]:.2f}" for c in ("pedestrian", "cyclist", "car") if c in r)
        print(f"| {label} | {cov} | {tpo} | {r['false_per_frame'][0]:.3f} | {r['gospa'][0]:.3f} |", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
