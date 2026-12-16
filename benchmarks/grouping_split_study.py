"""How often does grouping split one labelled object into several detections, or join two? (RadarScenes
sequence_1, a TUNING sequence; data under ``RADARBENCH_DATA_DIR``)::

    python benchmarks/grouping_split_study.py

First principles: a tracker wants one detection per object per scan. The radar gives several echoes per
car (front, wheels, rear), so they are grouped first (:func:`radarbench.cluster_detections`). Groups that
are too small split an object (two tracks, or a track that jumps between parts); groups that are too big
join two objects. RadarScenes labels every point with its object, so both can be counted exactly. The
grouping rules are rebuilt here so each point's group is known (``cluster_detections`` returns merged
detections, not labels): the default rule (seeded, 1 m range, 2 m/s Doppler, 10 deg angle gaps) and the
ground-plane rule (``space="xy"``: x/y metres and Doppler), seeded or chained.
"""
from __future__ import annotations

import collections

import numpy as np

from radarbench.pointcloud import dbscan
from radarbench.validation import radarscenes as RS
from radarbench.validation import tracking_scores as TS


def _seeded(X, power):
    lab = np.full(len(X), -1)
    for g, i in enumerate(np.argsort(-power, kind="stable")):
        if lab[i] < 0:
            lab[(lab < 0) & (np.linalg.norm(X - X[i], axis=1) <= 1.0)] = g
    return lab


RULES = {"default (range 1 m, Doppler 2 m/s, angle 10 deg, seeded)": ("polar", None),
         "ground plane, seeded, 3 m": ("seeded", 3.0),
         "ground plane, chained, 3 m": ("chain", 3.0)}


def study(seq="sequence_1"):
    s = RS.load_sequence(TS.radarscenes_dir(seq))
    r, sc = s["radar"], s["scenes"]
    out = {}
    for name, (how, gap) in RULES.items():
        split, joined, groups = collections.defaultdict(list), 0, 0
        for k in range(len(sc["timestamp"])):
            sl = slice(sc["start"][k], sc["end"][k])
            mv = np.abs(r["vr_compensated"][sl].astype(float)) > 0.5
            if mv.sum() < 2:
                continue
            rng, vr = r["range_sc"][sl].astype(float)[mv], r["vr"][sl].astype(float)[mv]
            az = -np.degrees(r["azimuth_sc"][sl].astype(float))[mv]
            lab, tid, rcs = r["label_id"][sl][mv], r["track_id"][sl][mv], r["rcs"][sl].astype(float)[mv]
            power = 10 ** (rcs / 10) / np.maximum(rng, 1) ** 4
            x, y = rng * np.sin(np.radians(az)), rng * np.cos(np.radians(az))
            if how == "polar":
                g = _seeded(np.column_stack([rng / 1.0, vr / 2.0, az / 10.0]), power)
            elif how == "seeded":
                g = _seeded(np.column_stack([x / gap, y / gap, vr / 2.0]), power)
            else:
                g = dbscan(np.column_stack([x / gap, y / gap, vr / 2.0]), eps=1.0, min_samples=1)
            obj = lab != RS.STATIC_LABEL
            for o in np.unique(tid[obj]):
                m = (tid == o) & obj
                split[TS.RS_CLASSES.get(int(lab[m][0]), "other")].append(len(set(g[m])))
            for gg in np.unique(g):
                groups += 1
                joined += len(set(tid[(g == gg) & obj])) > 1
        out[name] = {"groups_per_object": {c: float(np.mean(v)) for c, v in split.items()},
                     "share_split": {c: float(np.mean(np.array(v) > 1)) for c, v in split.items()},
                     "groups_joining_two_objects": joined, "groups": groups}
    return out


if __name__ == "__main__":
    for name, res in study().items():
        print(name)
        for c in ("car", "large_vehicle", "other", "pedestrian"):
            print(f"  {c:14s} groups per object {res['groups_per_object'][c]:.2f}, split {res['share_split'][c]:.0%}")
        print(f"  groups joining two objects: {res['groups_joining_two_objects']} of {res['groups']}")
