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
:data:`CONVENTIONS`): the range index counts from the far end (index 0 = 51 m), frames are 0.105 s
apart (a box's range changes at the speed its Doppler says only with that period), and zero velocity
is Doppler cell 32.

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
Gamma model with the same spread, which an undocumented processing step could explain. So CARRADA shows the CFAR does not run hot, but cannot
pin its rate at strict settings; the raw-data checks in :mod:`radarbench.validation.cfar_noise` do.
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

N_RANGE, N_DOPPLER = 256, 64
RANGE_RES, DOPPLER_RES = 0.20, 0.42          # m and m/s per cell (CARRADA paper)
#: Measured from the labels, then held fixed (see the module docstring).
CONVENTIONS = {"range_index_reversed": True, "frame_period_s": 0.105, "zero_doppler_bin": 32}
ZERO_ROWS = slice(31, 34)                    # Doppler rows of the static scene (+-0.42 m/s), not scored
CLASSES = {1: "pedestrian", 2: "cyclist", 3: "car"}


def sequences(root: str | os.PathLike | None = None) -> list[Path]:
    """Sequence folders under ``<root>/carrada/Carrada/`` that have range-Doppler maps and boxes."""
    root = root if root is not None else os.environ.get("RADARBENCH_DATA_DIR")
    if not root:
        return []
    base = Path(root) / "carrada" / "Carrada"
    return sorted(p for p in base.glob("20*") if (p / "annotations/box/range_doppler_light.json").is_file()
                  and (p / "range_doppler_raw").is_dir())


def axes() -> tuple[np.ndarray, np.ndarray]:
    """(velocity per Doppler row in m/s, range per range column in m); negative velocity = approaching."""
    c = CONVENTIONS
    v = (np.arange(N_DOPPLER) - c["zero_doppler_bin"]) * DOPPLER_RES
    idx = np.arange(N_RANGE)
    r = ((N_RANGE - 1 - idx) if c["range_index_reversed"] else idx) * RANGE_RES
    return v, r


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
        lab[d0:d1 + 1, r0:r1 + 1] = True
    md, mr = margin
    p = np.pad(lab, ((md, md), (mr, mr)), mode="wrap")
    p = np.pad(p[:, mr:-mr] if mr else p, ((0, 0), (mr, mr)))
    near = sliding_window_view(p, (2 * md + 1, 2 * mr + 1)).any(axis=(-1, -2))
    rows = np.zeros(shape, bool)
    rows[:, lab.any(axis=0)] = True
    return lab, near, rows


def false_alarm_rate(seq_dirs, method: str = "ca", pfa: float = 1e-3, n_integrated: int | str = "auto",
                     fast_only: bool = False, equalise: bool = False, **cfar_kw) -> dict:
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
                found += bool(res.mask[d0:d1 + 1, r0:r1 + 1].any())
                # the box moved 16 rows (Doppler is circular), away from the zero-velocity rows
                moved = np.roll(res.mask, -16 if d0 < N_DOPPLER // 2 else 16, axis=0)
                found_chance += bool(moved[d0:d1 + 1, r0:r1 + 1].any())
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
    return {"method": method, "design": pfa, "measured": measured, "ratio": measured / pfa, "cells": tested,
            "false_alarms": fa, "ci95": rate_ci(fa, tested), "n_integrated": sorted(set(used)),
            "share_object_rows": near_rows / max(fa, 1), "objects_found": found / max(n_obj, 1),
            "objects_found_chance": found_chance / max(n_obj, 1)}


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
        out.append(Detection(range=float(r[ri]), velocity=float(v[d]), angle_deg=float("nan"), snr_db=snr,
                             power=float(p[d, ri]), range_bin=int(ri), doppler_bin=int(d),
                             range_std=RANGE_RES / math.sqrt(12), velocity_std=DOPPLER_RES / math.sqrt(12)))
    return out


def track_sequence(seq_dir, cluster: dict | None = None, pfa: float = 1e-3, n_integrated: int | str = "auto",
                   margin_m: float = 1.0, margin_mps: float = 1.0) -> dict:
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
    for k in frames:
        dets = detections(read_map(seq_dir, k), k_int, pfa)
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
            g = ((tr[:, 0] >= rr[0] - margin_m) & (tr[:, 0] <= rr[1] + margin_m)
                 & (tr[:, 1] >= vv[0] - margin_mps) & (tr[:, 1] <= vv[1] + margin_mps))
            used |= g
            on.append(int(g.sum()))
            tracked.append(g.any())
            one.append(g.sum() == 1)
        off.append(int((~used).sum()))
    return {"sequence": Path(seq_dir).name, "n_integrated": k_int, "objects": len(on),
            "on_object": float(np.mean(on)) if on else float("nan"),
            "object_tracked": float(np.mean(tracked)) if tracked else float("nan"),
            "exactly_one": float(np.mean(one)) if one else float("nan"),
            "off_object": float(np.mean(off)) if off else float("nan")}
