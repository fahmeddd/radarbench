"""CFAR false alarms and tracker false tracks on real 77 GHz radar maps (CARRADA).

What this checks, and why it matters
------------------------------------
A CFAR detector promises a false-alarm rate: with ``pfa=1e-3``, one cell in a thousand that holds
only noise should cross the threshold. Simulation can confirm the maths, but only real noise shows
whether the noise model behind it (Gamma-distributed power, the right number of averaged looks)
holds. Likewise a tracker should give one track per object and few tracks on nothing; counting
that needs a scene where every real object is labelled.

The data
--------
CARRADA (Arthur Ouaknine, Alasdair Newson, Julien Rebut, Florence Tupin, Patrick Perez, "CARRADA
Dataset: Camera and Automotive Radar with Range-Angle-Doppler Annotations", ICPR 2020; data under
CC BY-NC-SA 4.0, used here only to test and never redistributed). A 77 GHz TI radar (2 transmitters,
4 receivers) stands still beside an empty test track while one or two people, cyclists or cars
move in front of it. The public archive holds range-Doppler power maps (256 range x 64 Doppler cells,
0.20 m and 0.42 m/s per cell) and boxes around each moving object in those maps.

The labels came from the camera *and* the radar (object detection in the image, then radar points
clustered around it), so they are not independent of the radar. They are used here only to say
*where the moving objects are*, so that everything else can be counted as a false alarm. They are
not used to judge accuracy (``raw_adc_awr1843`` does that against an independent camera truth).

Three conventions the dataset does not state are measured from the labels and held fixed (see
:data:`CONVENTIONS`): positive speed means approaching, frames are 0.105 s apart (a box's range
changes at the speed its Doppler says only with that period), and zero velocity is Doppler cell 32.
Until 27 December 2026 this module had range and speed both back to front (index 0 = 51 m, positive =
moving away). The two mistakes agree with each other, so following objects could not show them; the
radar's own points in ``DOAPoints.csv``, published in metres and m/s, did (:mod:`validation.readers`).

What a "false alarm" here really is
-----------------------------------
A cell outside every box (and away from the zero-velocity rows, where the static scene sits) that
CFAR flags. Not all of them are noise: an object's echo spreads beyond its box (sidelobes,
micro-Doppler of limbs and wheels), multipath makes ghosts, and small things are not labelled. Those
are real echoes, so they put a *floor* under the measured rate that no threshold removes. The rate
measured at a loose ``pfa`` (1e-2), where noise crossings far outnumber that floor, tests the CFAR's
maths; at stricter settings the floor dominates and the number says more about the scene than
about the detector. :func:`false_alarm_rate` reports how much of the excess sits in the objects'
own range rows.

The maps are smoother than raw 8-channel noise: the archive's processing averages further, and
:func:`radarbench.cfar.estimate_n_integrated` measures 23-24 looks on every sequence. The CFAR must be
told this (``n_integrated``); told 8, it guards against much spikier noise than is there and runs far
below its design rate. To keep the scored maps out of that choice, ``n_integrated="held_out"``
measures it on the *other* sequences only (:func:`held_out_n_integrated`).

Strict settings. The maps' noise floor has stripes along range (whole range columns a little
louder or quieter, at every speed), most of all at the first and last few columns. A plain CFAR
runs 14x hot at 1e-4 because of them; ``equalise=True`` (:func:`radarbench.cfar.range_floor_gain`)
removes them, after which the CFAR runs *below* design (held-out K = 28: 0.66x at 1e-2, 0.28x at
1e-4, no false alarm in 7.5 million cells at 1e-6): the archived maps' far tail is lighter than any
Gamma model with the same spread, which an undocumented processing step could explain. So CARRADA shows the CFAR does
not run hot, but cannot pin its rate at strict settings; the raw-data checks in
:mod:`validation.cfar_noise` do."""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

N_RANGE, N_DOPPLER = 256, 64
RANGE_RES, DOPPLER_RES = 0.20, 0.42  # m and m/s per cell (CARRADA paper)
#: Measured from the labels, then held fixed (see the module docstring).
CONVENTIONS = {"positive_is_approaching": True, "frame_period_s": 0.105, "zero_doppler_bin": 32}
ZERO_ROWS = slice(31, 34)  # Doppler rows of the static scene (+-0.42 m/s), not scored
CLASSES = {1: "pedestrian", 2: "cyclist", 3: "car"}


def sequences(root: str | os.PathLike | None = None) -> list[Path]:
    """Sequence folders under ``<root>/carrada/Carrada/`` that have range-Doppler maps and boxes."""
    root = root if root is not None else os.environ.get("RADARBENCH_DATA_DIR")
    if not root:
        return []
    base = Path(root) / "carrada" / "Carrada"
    return sorted(
        p
        for p in base.glob("20*")
        if (p / "annotations/box/range_doppler_light.json").is_file() and (p / "range_doppler_raw").is_dir()
    )


def axes() -> tuple[np.ndarray, np.ndarray]:
    """(velocity per Doppler row in m/s, range per range column in m); negative velocity = approaching."""
    c = CONVENTIONS
    v = (np.arange(N_DOPPLER) - c["zero_doppler_bin"]) * DOPPLER_RES
    return (-v if c["positive_is_approaching"] else v), np.arange(N_RANGE) * RANGE_RES


def read_map(seq_dir, frame: int | str) -> np.ndarray | None:
    """Linear power map, shape (Doppler 64, range 256), or None if the frame is missing."""
    f = Path(seq_dir) / "range_doppler_raw" / f"{int(frame):06d}.npy"
    return np.load(f).T if f.is_file() else None


def read_boxes(seq_dir) -> dict[int, list[tuple[int, int, int, int, int]]]:
    """Per labelled frame: boxes ``(r0, d0, r1, d1, class)`` in map cells (range index, Doppler row)."""
    raw = json.loads((Path(seq_dir) / "annotations/box/range_doppler_light.json").read_text())
    return {int(k): [(*b, c) for b, c in zip(v["boxes"], v["labels"])] for k, v in raw.items()}


def estimate_n_integrated(seq_dir, step: int = 15, equalise: bool = False) -> int:
    """The number of averaged looks in this sequence's maps (every ``step``-th frame).

    ``equalise=True`` measures it on range-floor-equalised maps, as a CFAR run with
    ``equalise=True`` sees them (see :func:`radarbench.cfar.range_floor_gain`)."""
    return _estimate_n_integrated(str(Path(seq_dir).resolve()), step, bool(equalise))


@lru_cache(maxsize=64)
def _estimate_n_integrated(seq_dir: str, step: int, equalise: bool = False) -> int:
    from radarbench.cfar import estimate_n_integrated as est

    files = sorted((Path(seq_dir) / "range_doppler_raw").glob("*.npy"))[::step]
    stack = np.stack([np.load(f).T for f in files])
    ex = np.zeros((N_DOPPLER, N_RANGE), bool)
    ex[ZERO_ROWS] = True
    return est(stack, exclude=ex, equalise=equalise)


def held_out_n_integrated(scored, pool, equalise: bool = False) -> int:
    """The number of averaged looks measured *without* the scored sequences: the median of
    :func:`estimate_n_integrated` over the sequences in ``pool`` that are not in ``scored``.

    Measuring it on the same maps that are then scored would let the scored cells choose their
    own threshold (circular); the radar and its processing are the same in every sequence, so the
    other sequences give an independent value."""
    names = {Path(s).name for s in scored}
    ks = [estimate_n_integrated(s, equalise=equalise) for s in pool if Path(s).name not in names]
    if not ks:
        raise ValueError("no held-out sequence to measure n_integrated on")
    return int(round(float(np.median(ks))))


def _object_masks(boxes, shape, margin=(3, 4)):
    from numpy.lib.stride_tricks import sliding_window_view

    lab = np.zeros(shape, bool)
    for r0, d0, r1, d1, _c in boxes:
        lab[d0 : d1 + 1, r0 : r1 + 1] = True
    md, mr = margin
    p = np.pad(lab, ((md, md), (mr, mr)), mode="wrap")
    p = np.pad(p[:, mr:-mr] if mr else p, ((0, 0), (mr, mr)))
    near = sliding_window_view(p, (2 * md + 1, 2 * mr + 1)).any(axis=(-1, -2))
    rows = np.zeros(shape, bool)
    rows[:, lab.any(axis=0)] = True
    return lab, near, rows


def false_alarm_rate(
    seq_dirs,
    method: str = "ca",
    pfa: float = 1e-3,
    n_integrated: int | str = "auto",
    fast_only: bool = False,
    equalise: bool = False,
    **cfar_kw,
) -> dict:
    """Measured false-alarm rate of a 2-D CFAR outside the labelled objects.

    ``method``: ``"ca"``, ``"os"`` or ``"log"``. ``n_integrated="auto"`` measures it per sequence
    (:func:`estimate_n_integrated`) on the scored maps themselves; ``"held_out"`` measures it on
    every *other* sequence under ``RADARBENCH_DATA_DIR`` (:func:`held_out_n_integrated`), which
    keeps the scored cells out of the choice. ``equalise`` is passed to the CFAR (and to the
    measurement of ``n_integrated``). Cells within 3 Doppler rows and 4 range cells of a box, and the
    zero-velocity rows, are not scored. ``fast_only`` scores only cells faster than about 8 m/s,
    which no pedestrian or cyclist reaches (use it on sequences without cars).

    Returns ``measured``, ``design`` (= ``pfa``), ``ratio``, ``cells`` (scored), ``false_alarms``,
    ``ci95`` (exact 95 % interval of the measured rate), ``n_integrated``, ``share_object_rows``
    (fraction of false alarms in a labelled object's range columns: sidelobes and micro-Doppler),
    ``objects_found`` (fraction of boxes holding at least one detection) and ``objects_found_chance``:
    the same for each box moved 16 Doppler rows (6.7 m/s) away, into cells that hold no object. A
    box spans many cells, so at a loose ``pfa`` it often catches a noise crossing by chance;
    ``objects_found`` means something only when it is well above this.
    """
    from radarbench import cfar as C

    fn = {"ca": C.ca_cfar_2d, "os": C.os_cfar_2d, "log": C.log_cfar_2d}[method]
    fa = tested = near_rows = found = found_chance = n_obj = 0
    held = held_out_n_integrated(seq_dirs, sequences(), equalise) if n_integrated == "held_out" else None
    used = []
    for s in seq_dirs:
        if n_integrated == "auto":
            k_int = estimate_n_integrated(s, equalise=equalise)
        else:
            k_int = held if held is not None else int(n_integrated)
        used.append(k_int)
        for k, boxes in read_boxes(s).items():
            p = read_map(s, k)
            if p is None:
                continue
            res = fn(p, pfa=pfa, n_integrated=k_int, wrap=(True, False), equalise=equalise, **cfar_kw)
            lab, near, rows = _object_masks(boxes, p.shape)
            for r0, d0, r1, d1, _c in boxes:
                n_obj += 1
                found += bool(res.mask[d0 : d1 + 1, r0 : r1 + 1].any())
                # the box moved 16 rows (Doppler is circular), away from the zero-velocity rows
                moved = np.roll(res.mask, -16 if d0 < N_DOPPLER // 2 else 16, axis=0)
                found_chance += bool(moved[d0 : d1 + 1, r0 : r1 + 1].any())
            score = ~near
            if fast_only:
                score[13:52] = False
            else:
                score[ZERO_ROWS] = False
            m = res.mask & score
            fa += int(m.sum())
            tested += int(score.sum())
            near_rows += int((m & rows).sum())
    from .cfar_noise import rate_ci

    measured = fa / max(tested, 1)
    return {
        "method": method,
        "design": pfa,
        "measured": measured,
        "ratio": measured / pfa,
        "cells": tested,
        "false_alarms": fa,
        "ci95": rate_ci(fa, tested),
        "n_integrated": sorted(set(used)),
        "share_object_rows": near_rows / max(fa, 1),
        "objects_found": found / max(n_obj, 1),
        "objects_found_chance": found_chance / max(n_obj, 1),
    }


def detections(p: np.ndarray, n_integrated: int, pfa: float = 1e-3):
    """CA-CFAR plus local maxima on one map, as range-and-velocity Detections (no angle)."""
    from radarbench import cfar as C
    from radarbench.detection import Detection, local_maxima

    res = C.ca_cfar_2d(p, pfa=pfa, n_integrated=n_integrated, wrap=(True, False))
    hits = local_maxima(p, res.mask)
    hits[ZERO_ROWS] = False
    v, r = axes()
    out = []
    for d, ri in zip(*np.nonzero(hits)):
        snr = 10 * math.log10(max(p[d, ri], 1e-30) / max(res.noise[d, ri], 1e-30))
        out.append(
            Detection(
                range=float(r[ri]),
                velocity=float(v[d]),
                angle_deg=float("nan"),
                snr_db=snr,
                power=float(p[d, ri]),
                range_bin=int(ri),
                doppler_bin=int(d),
                range_std=RANGE_RES / math.sqrt(12),
                velocity_std=DOPPLER_RES / math.sqrt(12),
            )
        )
    return out


def _map_detections(seq_dir, frames, n_integrated: int, pfa: float):
    """``(frame, :func:`detections` on its map)`` per frame, in order. Saved on disk and reused when
    ``RADARBENCH_CACHE_DIR`` is set (see :mod:`validation._cache`)."""
    from ._cache import frame_detections

    files = [(k, Path(seq_dir) / "range_doppler_raw" / f"{int(k):06d}.npy") for k in frames]
    return frame_detections(
        "carrada.detections",
        files,
        lambda k: detections(read_map(seq_dir, k), n_integrated, pfa),
        params={"n_integrated": int(n_integrated), "pfa": pfa},
        code=(_map_detections, detections, read_map, axes),
    )


def track_sequence(
    seq_dir,
    cluster: dict | None = None,
    pfa: float = 1e-3,
    n_integrated: int | str = "auto",
    margin_m: float = 1.0,
    margin_mps: float = 1.0,
) -> dict:
    """Run CFAR, optional grouping and the tracker (range and velocity only) over every frame,
    then count confirmed tracks on and off the labelled objects in the labelled frames.

    ``cluster``: keyword arguments for :func:`radarbench.cluster_detections` (``angle_gap_deg`` is
    forced to None: these maps have no angle), or None for no grouping. A track is *on* an object
    when its range and velocity fall inside the object's box widened by ``margin_m`` and
    ``margin_mps``. Returns per-frame means: ``on_object`` (tracks per labelled object),
    ``object_tracked`` (fraction of objects with at least one track), ``exactly_one`` and
    ``off_object`` (confirmed tracks on no labelled object: false tracks, or tracks on real but
    unlabelled echoes such as ghosts).
    """
    import radarbench as rb

    k_int = estimate_n_integrated(seq_dir) if n_integrated == "auto" else int(n_integrated)
    boxes = read_boxes(seq_dir)
    v_ax, r_ax = axes()
    trk = rb.Tracker(sigma_a=2.0, range_std=0.1, velocity_std=0.2, use_angle=False)
    frames = sorted(int(f.stem) for f in (Path(seq_dir) / "range_doppler_raw").glob("*.npy"))
    on, tracked, one, off = [], [], [], []
    for k, dets in _map_detections(seq_dir, frames, k_int, pfa):
        if cluster is not None:
            dets = rb.cluster_detections(dets, **{**cluster, "angle_gap_deg": None})
        tracks = trk.update(dets, k * CONVENTIONS["frame_period_s"])
        if k not in boxes:
            continue
        tr = np.array([(t.range, t.radial_velocity) for t in tracks]).reshape(-1, 2)
        used = np.zeros(len(tr), bool)
        for r0, d0, r1, d1, _c in boxes[k]:
            rr = np.sort(r_ax[[r0, r1]])
            vv = np.sort(v_ax[[d0, d1]])
            g = (
                (tr[:, 0] >= rr[0] - margin_m)
                & (tr[:, 0] <= rr[1] + margin_m)
                & (tr[:, 1] >= vv[0] - margin_mps)
                & (tr[:, 1] <= vv[1] + margin_mps)
            )
            used |= g
            on.append(int(g.sum()))
            tracked.append(g.any())
            one.append(g.sum() == 1)
        off.append(int((~used).sum()))
    return {
        "sequence": Path(seq_dir).name,
        "n_integrated": k_int,
        "objects": len(on),
        "on_object": float(np.mean(on)) if on else float("nan"),
        "object_tracked": float(np.mean(tracked)) if tracked else float("nan"),
        "exactly_one": float(np.mean(one)) if one else float("nan"),
        "off_object": float(np.mean(off)) if off else float("nan"),
    }


# ----------------------------------------------------------------- tracking quality (tracker v2 checks)

#: Tracker and grouping settings scored by :func:`track_quality` as "robust": extended-object merging
#: and sidelobe birth blanking of :class:`radarbench.Tracker`, a stricter confirmation (5 hits in the
#: first 6 frames instead of 3 of 5), and grouping that tells the tracker how uncertain a group's
#: centre is. Chosen on 2019-09-16-12-52-12,
#: 2019-09-16-13-11-12 and 2020-02-28-12-16-05; the other five sequences are held out.
ROBUST_TRACKING = {
    "tracker": {"confirm_hits": 5, "confirm_window": 6, "merge_range": 5.0, "merge_velocity": 1.0, "sidelobe_db": 6.0},
    "cluster": {"uncertainty": "spread"},
}
TUNING_SEQUENCES = ("2019-09-16-12-52-12", "2019-09-16-13-11-12", "2020-02-28-12-16-05")
#: The five held-out sequences of section 10 (named, so adding more CARRADA sequences under the same data
#: folder does not change them).
HELD_OUT_SEQUENCES = (
    "2019-09-16-12-55-51",
    "2020-02-28-12-17-57",
    "2020-02-28-13-08-51",
    "2020-02-28-13-11-45",
    "2020-02-28-13-14-35",
)
#: Round 3 (docs/validation.md, section 10), chosen by a written rule on labels only: sequences with a
#: pedestrian or cyclist among other movers; split "Train" -> tuning, "Test"/"Validation" -> exam (scored once).
ROUND3_TUNING_SEQUENCES = (
    "2020-02-28-12-12-16",
    "2020-02-28-12-22-05",
    "2020-02-28-13-05-44",
    "2020-02-28-13-06-53",
    "2020-02-28-13-09-58",
    "2020-02-28-13-10-51",
    "2020-02-28-13-12-42",
    "2020-02-28-13-13-43",
    "2020-02-28-13-15-36",
)
ROUND3_EXAM_SEQUENCES = ("2020-02-28-12-13-54", "2020-02-28-12-20-22", "2020-02-28-12-23-30", "2020-02-28-13-07-38")
#: Candidate settings from the December 2026 confirmation study (``benchmarks/tracking_confirmation_study.py``,
#: chosen on the tuning data only): ROBUST_TRACKING plus track-priority association
#: (``confirmed_first``), confirmed tracks reported for at most one missed frame (``report_misses``) and
#: 4-of-5 confirmation. Scored once on the held-out data (docs/validation.md, section 10). Not the default:
#: the frozen final exam (tests/evidence/tracking/settings.json) fixes ROBUST_TRACKING.
PRIORITY_TRACKING = {
    "tracker": {
        **ROBUST_TRACKING["tracker"],
        "confirm_hits": 4,
        "confirm_window": 5,
        "confirmed_first": True,
        "report_misses": 1,
    },
    "cluster": dict(ROBUST_TRACKING["cluster"]),
}
#: Candidate for the parity bar (docs/validation.md, section 10): ROBUST_TRACKING with 3-of-5 confirmation,
#: ``confirmed_first`` and ``report_misses=1``, chosen against Stone Soup GNN on the tuning data only and
#: frozen in tests/evidence/tracking/settings_parity.json before any held-out scoring. Not the default.
PARITY_TRACKING = {
    "tracker": {
        **ROBUST_TRACKING["tracker"],
        "confirm_hits": 3,
        "confirm_window": 5,
        "confirmed_first": True,
        "report_misses": 1,
    },
    "cluster": dict(ROBUST_TRACKING["cluster"]),
}
#: Round-3 candidate (docs/validation.md, section 10): ROBUST_TRACKING with 4 hits at any time
#: (``confirm_window=None``) and ``confirmed_first``; chosen against Stone Soup GNN on the tuning data only and
#: frozen in tests/evidence/tracking/settings_r3.json before it was scored. Not the default.
ANYWINDOW_TRACKING = {
    "tracker": {**ROBUST_TRACKING["tracker"], "confirm_hits": 4, "confirm_window": None, "confirmed_first": True},
    "cluster": dict(ROBUST_TRACKING["cluster"]),
}


def incompletely_labelled_frames(seq_dir) -> set[int]:
    """Frames in which the camera sees an annotated object outside the frames it was annotated in.

    The archive's ``data_seq_ref.json`` lists, per sequence, the objects that were annotated and
    from which frame to which frame; ``labels.json`` lists the objects the camera tracker sees in
    each frame. Where an annotated object is in view outside its annotated span, it is really there
    but has no box, so a track on it would wrongly count as false.
    """
    seq_dir = Path(seq_dir)
    ref_f, lab_f = seq_dir.parent / "data_seq_ref.json", seq_dir / "labels.json"
    if not (ref_f.is_file() and lab_f.is_file()):
        return set()
    ref = json.loads(ref_f.read_text()).get(seq_dir.name)
    seen = json.loads(lab_f.read_text()).get(seq_dir.name, {})
    if not ref:
        return set()
    span = {
        i: (int(a) if a else -1, int(b) if b else 10**9)
        for i, a, b in zip(ref["instances"], ref["min_frame_boundaries"], ref["max_frame_boundaries"])
    }
    return {
        int(f) for f, inst in seen.items() if any(i in span and not span[i][0] <= int(f) <= span[i][1] for i in inst)
    }


def label_consistency(seq_dir, half_window: int = 3) -> dict:
    """Do the boxes' range changes agree with their Doppler? Per box seen in +-``half_window``
    frames (one box per frame only), the box centre's range rate against the box's Doppler centre,
    on boxes faster than 0.5 m/s: ``sign_agrees`` and ``median_diff`` (m/s). A low agreement
    means the labels' velocity cannot be used even as a consistency reference."""
    v_ax, r_ax = axes()
    boxes = read_boxes(seq_dir)
    dt = CONVENTIONS["frame_period_s"]
    one = {k: b[0] for k, b in boxes.items() if len(b) == 1}
    rr, dv = [], []
    for k, (r0, d0, r1, d1, _c) in one.items():
        a, b = one.get(k - half_window), one.get(k + half_window)
        if a is None or b is None:
            continue
        ra, rb = np.mean(r_ax[[a[0], a[2]]]), np.mean(r_ax[[b[0], b[2]]])
        v = float(np.mean(v_ax[[d0, d1]]))
        if abs(v) > 0.5:
            rr.append((rb - ra) / (2 * half_window * dt))
            dv.append(v)
    rr, dv = np.array(rr), np.array(dv)
    return {
        "boxes": len(rr),
        "sign_agrees": float(np.mean(np.sign(rr) == np.sign(dv))) if len(rr) else float("nan"),
        "median_diff": float(np.median(rr - dv)) if len(rr) else float("nan"),
    }


def track_quality(
    seq_dir,
    tracking: dict | None = None,
    pfa: float = 1e-3,
    n_integrated: int | str = "auto",
    margin_m: float = 1.0,
    margin_mps: float = 1.0,
    static_mps: float = 0.84,
    tracker=None,
    gospa_cutoff: float = 2.0,
    details: bool = False,
) -> dict:
    """Tracks per object, coverage, false tracks and velocity, per class, on one sequence.

    ``tracking``: ``{"tracker": Tracker keyword arguments, "cluster": cluster_detections keyword
    arguments or None}``; None = :data:`ROBUST_TRACKING`; ``{"tracker": {}, "cluster": {"uncertainty": "member"}}``
    is the old default (grouping, no new tests). The tracker runs in range-and-velocity mode (the maps have no
    angle). A track is *on* a box when it lies inside the box widened by ``margin_m`` and ``margin_mps``.

    Per class (``pedestrian``, ``cyclist``, ``car``):

    * ``boxes``: labelled object-frames; ``tracked_all``: fraction with a track on them.
    * ``visible``: object-frames whose box holds at least one CFAR detection (outside the static
      rows): the detector saw it, so the tracker could. ``tracked``: fraction of those with a track.
    * ``tracks_per_object``: mean number of tracks on an object, over the frames where it has one.
    * ``velocity_error_median`` and ``velocity_sign_agrees``: the on-box track nearest the box's
      Doppler centre against that centre, boxes faster than 0.5 m/s. The boxes were made partly
      from the radar, so this is consistency with radar-derived labels, not independent truth.

    False tracks: confirmed tracks on no box, counted in every labelled frame. ``false_per_frame``
    excludes tracks slower than ``static_mps`` (2 Doppler cells): CARRADA labels only moving road
    users, so a track that slow sits on the static scene (or its edge), which is not labelled
    but is real. ``false_per_frame_complete`` also leaves out the frames from
    :func:`incompletely_labelled_frames` (an annotated object in view without a box).
    ``false_half_range`` counts, among the false tracks, those at half the range *and* half the
    velocity of a box (within 1.5 m and 0.6 m/s), a pattern seen in some sequences (a ghost, or a
    label placed on one). ``false_track_frames_per_minute`` = per frame x frames per minute (a false
    track seen for 2 s counts about 19 times); ``false_tracks_started_per_minute`` counts each
    false track once: distinct track ids ever on no box, per minute of labelled frames.

    Chance level and one-number summary (added with the Stone Soup cross-check):

    * ``tracked_chance`` per class: the same coverage test, with each labelled frame's tracks
      held against the boxes of the labelled frame half the sequence away, counting only the
      boxes the detector saw in that frame (like ``tracked``, which counts only visible boxes).
      Tracks that follow the objects score far above it; tracks scattered at random score about
      the same.
    * ``gospa`` (and ``gospa_localisation``, ``gospa_missed``, ``gospa_false``): mean
      per complete frame of :func:`radarbench.tracking.gospa` (p = 1, so gospa = localisation
      + cut-off/2 x (missed + false); missed and false are counts) with cut-off ``gospa_cutoff``,
      in (range m, velocity m/s x 1 s), between the box centres and the tracks that are
      on a box or faster than ``static_mps`` (the same tracks the false count uses).

    ``tracker``: a ready tracker object (anything with ``update(detections, t)`` returning
    tracks with ``id``, ``range`` and ``radial_velocity``, e.g.
    :class:`radarbench.tracking_stonesoup.StoneSoupTracker`) used instead of building
    :class:`radarbench.Tracker` from ``tracking["tracker"]``; ``tracking["cluster"]`` still applies.
    ``tracker="gnn"`` uses :class:`radarbench.tracking_gnn.GNNTracker` (the port of Stone Soup's GNN
    tracker) with the comparison settings of ``tracking_scores.gnn_factory("carrada")``.

    ``details=True`` adds ``"records"``, the per-frame raw material for pooling sequences and for
    bootstrap intervals (:mod:`validation.tracking_scores`): ``boxes`` as (class, frame,
    seen, tracks on it), ``chance`` as (class, frame, hit), ``frames`` as (frame, complete, false
    tracks, GOSPA) and ``velocity`` as (class, frame, track radial velocity, box Doppler centre) for the
    boxes behind ``velocity_error_median``.
    """
    import radarbench as rb
    from radarbench.tracking import gospa

    cfg = ROBUST_TRACKING if tracking is None else tracking
    k_int = estimate_n_integrated(seq_dir) if n_integrated == "auto" else int(n_integrated)
    boxes = read_boxes(seq_dir)
    incomplete = incompletely_labelled_frames(seq_dir)
    v_ax, r_ax = axes()
    if isinstance(tracker, str):
        from .tracking_scores import tracker_factory

        make = tracker_factory("carrada", tracker)
        tracker = None if make is None else make()
    trk = (
        tracker
        if tracker is not None
        else rb.Tracker(
            **{"sigma_a": 2.0, "range_std": 0.1, "velocity_std": 0.2, "use_angle": False, **cfg.get("tracker", {})}
        )
    )
    cluster = cfg.get("cluster")
    frames = sorted(int(f.stem) for f in (Path(seq_dir) / "range_doppler_raw").glob("*.npy"))
    per = {c: {"n": [], "vis": [], "v": [], "chance": []} for c in CLASSES}
    false_n, false_c, half, n_fr, n_fr_c, false_ids = 0, 0, 0, 0, 0, set()
    labelled = sorted(k for k in boxes if k in set(frames))
    shifted = {k: labelled[(i + len(labelled) // 2) % len(labelled)] for i, k in enumerate(labelled)}
    g_sum = np.zeros(4)
    tr_of, vis_of = {}, {}
    rec_boxes, rec_frames, rec_vel = [], [], []
    for k, raw in _map_detections(seq_dir, frames, k_int, pfa):
        dets = raw if cluster is None else rb.cluster_detections(raw, **{**cluster, "angle_gap_deg": None})
        tracks = trk.update(dets, k * CONVENTIONS["frame_period_s"])
        if k not in boxes:
            continue
        tr = np.array([(t.range, t.radial_velocity) for t in tracks], float).reshape(-1, 2)
        ids = [t.id for t in tracks]
        dr = np.array([(d.range, d.velocity) for d in raw], float).reshape(-1, 2)
        used = np.zeros(len(tr), bool)
        centres = []
        tr_of[k], vis_of[k] = tr, []
        for r0, d0, r1, d1, c in boxes[k]:
            rr, vv = np.sort(r_ax[[r0, r1]]), np.sort(v_ax[[d0, d1]])
            g = (
                (tr[:, 0] >= rr[0] - margin_m)
                & (tr[:, 0] <= rr[1] + margin_m)
                & (tr[:, 1] >= vv[0] - margin_mps)
                & (tr[:, 1] <= vv[1] + margin_mps)
            )
            used |= g
            seen = bool(
                np.any(
                    (dr[:, 0] >= rr[0] - 0.1)
                    & (dr[:, 0] <= rr[1] + 0.1)
                    & (dr[:, 1] >= vv[0] - 0.05)
                    & (dr[:, 1] <= vv[1] + 0.05)
                )
            )
            vc = float(np.mean(vv))
            centres.append((float(np.mean(rr)), vc))
            per[c]["n"].append(int(g.sum()))
            per[c]["vis"].append(seen)
            vis_of[k].append(seen)
            rec_boxes.append((CLASSES[c], k, seen, int(g.sum())))
            if g.any() and abs(vc) > 0.5:
                j = np.flatnonzero(g)[np.argmin(np.abs(tr[g, 1] - vc))]
                per[c]["v"].append((tr[j, 1], vc))
                rec_vel.append((CLASSES[c], k, float(tr[j, 1]), vc))
        off = ~used & (np.abs(tr[:, 1]) >= static_mps)
        g = None
        if k not in incomplete:
            g = gospa(
                tr[used | (np.abs(tr[:, 1]) >= static_mps)],
                np.array(centres, float).reshape(-1, 2),
                c=gospa_cutoff,
                p=1.0,
            )
            g_sum += (g["gospa"], g["localisation"], g["n_missed"], g["n_false"])
        rec_frames.append((k, k not in incomplete, int(off.sum()), None if g is None else g["gospa"]))
        n_fr += 1
        false_n += int(off.sum())
        false_ids.update(i for i, o in zip(ids, off) if o)
        for r, v in tr[off]:
            half += any(abs(2 * r - rc) < 1.5 and abs(2 * v - vc) < 0.6 for rc, vc in centres)
        if k not in incomplete:
            n_fr_c += 1
            false_c += int(off.sum())
    # Chance level: each frame's tracks against the boxes of a frame half the sequence away, over the
    # boxes the detector saw there (needs that frame's detections, so done after the pass).
    rec_chance = []
    for k, tr in tr_of.items():
        kc = shifted.get(k)
        if kc is None or kc not in vis_of:
            continue
        for (r0, d0, r1, d1, c), seen in zip(boxes[kc], vis_of[kc]):
            if not seen:
                continue
            rr, vv = np.sort(r_ax[[r0, r1]]), np.sort(v_ax[[d0, d1]])
            hit = bool(
                np.any(
                    (tr[:, 0] >= rr[0] - margin_m)
                    & (tr[:, 0] <= rr[1] + margin_m)
                    & (tr[:, 1] >= vv[0] - margin_mps)
                    & (tr[:, 1] <= vv[1] + margin_mps)
                )
            )
            per[c]["chance"].append(hit)
            rec_chance.append((CLASSES[c], k, hit))
    per_min = 60.0 / CONVENTIONS["frame_period_s"]
    out = {
        "sequence": Path(seq_dir).name,
        "frames": n_fr,
        "frames_complete": n_fr_c,
        "false_per_frame": false_n / max(n_fr, 1),
        "false_per_frame_complete": false_c / max(n_fr_c, 1),
        "false_half_range_per_frame": half / max(n_fr, 1),
    }
    out["false_track_frames_per_minute"] = out["false_per_frame"] * per_min
    out["false_tracks_started_per_minute"] = len(false_ids) / max(n_fr / per_min, 1e-9)
    for name, v in zip(("gospa", "gospa_localisation", "gospa_missed", "gospa_false"), g_sum / max(n_fr_c, 1)):
        out[name] = float(v)
    for c, d in per.items():
        if not d["n"]:
            continue
        n, vis = np.array(d["n"]), np.array(d["vis"])
        v = np.array(d["v"], float).reshape(-1, 2)
        out[CLASSES[c]] = {
            "boxes": len(n),
            "visible": int(vis.sum()),
            "tracked_all": float(np.mean(n >= 1)),
            "tracked": float(np.mean(n[vis] >= 1)) if vis.any() else float("nan"),
            "tracks_per_object": float(n[n >= 1].mean()) if (n >= 1).any() else float("nan"),
            "tracked_chance": float(np.mean(d["chance"])) if d["chance"] else float("nan"),
            "velocity_frames": len(v),
            "velocity_error_median": float(np.median(v[:, 0] - v[:, 1])) if len(v) else float("nan"),
            "velocity_sign_agrees": float(np.mean(np.sign(v[:, 0]) == np.sign(v[:, 1]))) if len(v) else float("nan"),
        }
    if details:
        out["records"] = {"boxes": rec_boxes, "chance": rec_chance, "frames": rec_frames, "velocity": rec_vel}
    return out
