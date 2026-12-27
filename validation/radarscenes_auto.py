"""Naming moving radar points on RadarScenes with clusters found automatically (:mod:`radarbench.roadusers`).

Docs: docs/validation.md, section 20. Bar: ``tests/evidence/roadusers/bar.json`` (committed before any of the 28
official validation recordings was downloaded). Results: ``tests/evidence/roadusers/results.json``.

RadarScenes (Schumann et al. 2021, https://zenodo.org/records/4559821, CC BY-NC-SA 4.0) names 130 recordings for
training and 28 for validation. The labels were drawn by people who saw camera images. Every recording is reduced to
the points that move at 0.2 m/s or more or carry an object's label (:func:`reduce`); the others are counted, and
count as background that was called background."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from radarbench import roadusers as ru

from .evidence import Verdict
from .evidence import load as load_evidence

#: Dataset label -> class of :data:`radarbench.roadusers.CLASSES`. Animals and "other" are left out, as in the published
#: comparisons.
CLASS_OF_LABEL = np.array([0, 1, 1, 1, 1, 2, 2, 3, 4, -1, -1, 5])
#: The authors of arXiv 2212.03690 keep these six of the 28 for choosing settings and report scores on the other 22.
PUBLISHED_VALIDATION = tuple(f"sequence_{i}" for i in (6, 42, 58, 85, 99, 122))
BAR_FILE = "tests/evidence/roadusers/bar.json"
KEEP = ("range_sc", "azimuth_sc", "rcs", "vr", "vr_compensated", "x_cc", "y_cc", "x_seq", "y_seq")


def bar(path=None) -> dict:
    return load_evidence(path or BAR_FILE)


def reduce(radar_data) -> dict:
    """The dataset's ``radar_data`` table (h5py structured array) -> the columns and points used here."""
    d = radar_data
    keep = (np.abs(d["vr_compensated"]) >= 0.2) | (d["label_id"] != 11)
    _, tid = np.unique(d["track_id"], return_inverse=True)
    tid = np.where(d["track_id"] == b"", -1, tid)
    e = d[keep]
    return {
        "timestamp": e["timestamp"],
        "sensor_id": e["sensor_id"].astype(np.int8),
        "label_id": e["label_id"].astype(np.int8),
        "track_id": tid[keep].astype(np.int32),
        "n_all": len(d),
        "t0": d["timestamp"].min(),
        **{c: e[c].astype(np.float32) for c in KEEP},
    }


def load(path) -> dict:
    """A reduced recording from ``.npz``, or the dataset's own ``radar_data.h5``."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    import h5py

    with h5py.File(path, "r") as f:
        return reduce(f["radar_data"][()])


def points(d: dict, sensors: dict) -> dict:
    """The columns that :func:`radarbench.roadusers.prepare` takes. ``sensors``: number -> mounting yaw (rad)."""
    yaw = np.array([sensors.get(i, np.nan) for i in range(max(sensors) + 1)])
    return {
        "time": (d["timestamp"] - d["t0"]) * 1e-6,
        "sensor": d["sensor_id"],
        "range": d["range_sc"],
        "bearing": d["azimuth_sc"] + yaw[d["sensor_id"]],
        "rcs": d["rcs"],
        "speed": d["vr_compensated"],
        "x": d["x_seq"],
        "y": d["y_seq"],
    }


def labels(d: dict) -> np.ndarray:
    return CLASS_OF_LABEL[d["label_id"]]


def speed_truth(d: dict, sensors: dict) -> np.ndarray:
    """Rows (speed along the line of sight from positions, measured by Doppler, class): one per labelled object,
    radar and second.

    The first is the slope of the object's position on the ground against time, projected on the line of sight. It
    uses no Doppler. (The positions of a big vehicle's echoes wander over it, which is an error of this truth, not of
    the Doppler.)"""
    t, lab = (d["timestamp"] - d["t0"]) * 1e-6, labels(d)
    inv = np.unique(d["timestamp"], return_inverse=True)[1]
    m = np.bincount(inv).astype(float)
    x, y, a, b = (
        q - (np.bincount(inv, q) / m)[inv] for q in (d[c].astype(float) for c in ("x_cc", "y_cc", "x_seq", "y_seq"))
    )
    heading = np.arctan2(
        np.bincount(inv, x * b - y * a), np.bincount(inv, x * a + y * b)
    )  # car axes -> ground axes, per scan
    yaw = np.array([sensors.get(i, np.nan) for i in range(max(sensors) + 1)])
    th = d["azimuth_sc"] + yaw[d["sensor_id"]] + heading[inv]
    ok = (lab >= 0) & (lab < ru.BACKGROUND) & (d["track_id"] >= 0) & (m[inv] >= 4)
    out = []
    for q in np.unique(d["track_id"][ok]):
        for s in sensors:
            i = np.flatnonzero(ok & (d["track_id"] == q) & (d["sensor_id"] == s))
            if len(i) < 10:
                continue
            for lo in np.arange(t[i].min(), t[i].max() - 1, 1.0):
                j = i[(t[i] >= lo) & (t[i] < lo + 1)]
                if len(np.unique(t[j])) < 8:
                    continue
                c, xy = t[j] - t[j].mean(), np.column_stack([d["x_seq"][j], d["y_seq"][j]]).astype(float)
                v = (c[:, None] * (xy - xy.mean(axis=0))).sum(axis=0) / np.sum(c**2)
                e = np.array([np.cos(th[j]).mean(), np.sin(th[j]).mean()])
                out.append((v @ e / np.hypot(*e), np.median(d["vr_compensated"][j]), lab[j[0]]))
    return np.array(out).reshape(-1, 3)


def score_recording(d: dict, predicted, sensors: dict, min_points: int = 20) -> dict:
    """Confusion of points (truth in rows; dropped points count as background called background), objects (truth,
    answer) and speeds.

    An object's answer is the class that most of its points got over the whole recording; "background" counts as an
    answer, and as wrong."""
    lab, pred = labels(d), np.asarray(predicted, int)
    k, n = lab >= 0, len(ru.CLASSES)
    cm = np.bincount(lab[k] * n + pred[k], minlength=n * n).reshape(n, n).astype(float)
    cm[ru.BACKGROUND, ru.BACKGROUND] += float(d["n_all"]) - len(lab)
    objects = []
    moving = k & (lab < ru.BACKGROUND) & (d["track_id"] >= 0)
    for q in np.unique(d["track_id"][moving]):
        i = moving & (d["track_id"] == q)
        if i.sum() >= min_points:
            objects.append((np.bincount(lab[i]).argmax(), np.bincount(pred[i], minlength=n).argmax()))
    return {"confusion": cm, "objects": np.array(objects, int).reshape(-1, 2), "speeds": speed_truth(d, sensors)}


def summary(scored: dict, baseline: dict | None = None, n_boot: int = 2000) -> dict:
    """All numbers of the bar. ``scored``: recording -> :func:`score_recording`; ``baseline``: the same for the
    simple classifier. Intervals: 95 % bootstrap over whole recordings."""
    names, k = list(scored), ru.BACKGROUND
    cm = np.array([scored[s]["confusion"] for s in names])
    base = np.array([baseline[s]["confusion"] for s in names]) if baseline else None
    ocm = np.array(
        [np.bincount(o[:, 0] * 6 + o[:, 1], minlength=30).reshape(5, 6) for o in (scored[s]["objects"] for s in names)],
        float,
    )
    sp = [scored[s]["speeds"] for s in names]
    draw = np.random.default_rng(0).integers(0, len(names), (n_boot, len(names)))

    def stat(f):
        b = np.array([f(i) for i in draw], float)
        return {
            "value": np.round(f(np.arange(len(names))), 4).tolist(),
            "ci": np.round(np.nanpercentile(b, [2.5, 97.5], axis=0), 4).tolist(),
        }

    def recall(i):
        m = ocm[i].sum(axis=0)
        with np.errstate(all="ignore"):
            return np.nanmean(np.diag(m[:, :k]) / m.sum(axis=1))

    def right(i):
        m = ocm[i].sum(axis=0)
        return np.trace(m[:, :k]) / m.sum()

    def gain(i):
        m = ocm[i].sum(axis=0)
        return (np.trace(m[:, :k]) - m.sum(axis=1).max()) / m.sum()

    def err(i):
        e = np.concatenate([sp[j][:, 1] - sp[j][:, 0] for j in i])
        return np.median(np.abs(e))

    m, all_cars = ocm.sum(axis=0), cm.sum(axis=0).copy()
    all_cars[:, 0] += all_cars[:, 1:k].sum(axis=1)
    all_cars[:, 1:k] = 0
    v = np.concatenate(sp)
    fast = np.abs(v[:, 0]) > 1
    sub = np.array([i for i, s in enumerate(names) if s not in PUBLISHED_VALIDATION])
    with np.errstate(all="ignore"):
        precision = np.diag(m[:, :k]) / m[:, :k].sum(axis=0)
        each = np.diag(m[:, :k]) / m.sum(axis=1)
    out = {
        "recordings": len(names),
        "points": int(cm.sum()),
        "moving_points": int(cm[:, :k].sum()),
        "macro_f1": stat(lambda i: ru.macro_f1(cm[i].sum(axis=0))[1]),
        "f1": stat(lambda i: ru.macro_f1(cm[i].sum(axis=0))[0]),
        "macro_f1_with_background": stat(lambda i: ru.macro_f1(cm[i].sum(axis=0))[0].mean()),
        "macro_f1_published_22": round(ru.macro_f1(cm[sub].sum(axis=0))[1], 4) if len(sub) else None,
        "f1_published_22": np.round(ru.macro_f1(cm[sub].sum(axis=0))[0], 4).tolist() if len(sub) else None,
        "chance_macro_f1_all_moving_are_cars": round(ru.macro_f1(all_cars)[1], 4),
        "confusion_points": cm.sum(axis=0).astype(int).tolist(),
        "objects": m.sum(axis=1).astype(int).tolist(),
        "confusion_objects": m.astype(int).tolist(),
        "object_accuracy": stat(right),
        "object_majority_share": round(float(m.sum(axis=1).max() / m.sum()), 4),
        "object_accuracy_minus_majority": stat(gain),
        "object_balanced_accuracy": stat(recall),
        "object_recall": np.round(each, 4).tolist(),
        "object_precision": np.round(precision, 4).tolist(),
        "speed": {
            "n": len(v),
            "median_abs_mps": stat(err),
            "signed_median_mps": round(float(np.median(v[:, 1] - v[:, 0])), 4),
            "same_sign_above_1mps": round(float(np.mean(np.sign(v[fast, 0]) == np.sign(v[fast, 1]))), 4),
            "median_abs_per_class": [
                round(float(np.median(np.abs(v[v[:, 2] == c, 1] - v[v[:, 2] == c, 0]))), 4)
                if np.any(v[:, 2] == c)
                else None
                for c in range(k)
            ],
        },
    }
    if base is not None:
        out["baseline_macro_f1"] = stat(lambda i: ru.macro_f1(base[i].sum(axis=0))[1])
        out["gain_over_baseline"] = stat(
            lambda i: ru.macro_f1(cm[i].sum(axis=0))[1] - ru.macro_f1(base[i].sum(axis=0))[1]
        )
    return out


def judge(s: dict, rules: dict | None = None) -> list[tuple[str, bool, float, float]]:
    """``(rule, passed, measured, limit)``."""
    r = rules or bar()["rules"]
    verdict = Verdict()
    low, high = verdict.at_least, verdict.at_most

    low(
        "points: macro F1 on the 22 recordings of the published scores",
        s["macro_f1_published_22"],
        r["macro_f1_published_22"],
    )
    low("points: macro F1, all recordings, low", s["macro_f1"]["ci"][0], r["macro_f1_low"])
    low("points: gain over the simple classifier, low", s["gain_over_baseline"]["ci"][0], r["gain_over_baseline_low"])
    for i, c in enumerate(ru.CLASSES[: ru.BACKGROUND]):
        low(f"points: F1 {c}", s["f1"]["value"][i], r["f1_each_class"])
        low(f"objects: number of {c}", s["objects"][i], r["objects_each_class"])
        low(f"objects: precision {c}", s["object_precision"][i], r["object_precision_each_class"])
    low(
        "objects: accuracy minus always the commonest class, low",
        s["object_accuracy_minus_majority"]["ci"][0],
        r["object_gain_low"],
    )
    low("objects: balanced accuracy, low", s["object_balanced_accuracy"]["ci"][0], r["object_balanced_low"])
    high("speed: |Doppler - positions| median, high", s["speed"]["median_abs_mps"]["ci"][1], r["speed_median_abs_high"])
    high("speed: signed median", abs(s["speed"]["signed_median_mps"]), r["speed_bias"])
    low("speed: same sign above 1 m/s", s["speed"]["same_sign_above_1mps"], r["speed_same_sign"])
    return verdict.rules
