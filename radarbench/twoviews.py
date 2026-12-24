r"""What is it? Told from two views of one object: its points and its range-Doppler picture.

The **points** say where the object's echoes are: how large it is, how many echoes, how strong. The **range-Doppler
picture** says how all its parts move, also those too weak to become points: swinging legs, turning wheels, blades.
Each view gets its own classifier (boosted trees), and their log-probabilities are averaged:

.. math:: s_c = \tfrac12\left(\ln p_c^\text{points} + \ln p_c^\text{Doppler}\right)

Two classifiers rather than one, because a radar may deliver only one of the views at a moment: the other then decides
alone. The scores of the last looks of a track are averaged too (:class:`Follower`). Only the past is used.

The steps: :func:`group_points` -> :func:`point_features` and :func:`doppler_patch` -> :func:`doppler_features` ->
:class:`TwoViewClassifier`. For ROS 2 see :class:`radarbench.devices.ros_naming.ObjectNamer`.

Beta: people, cyclists and cars on one radar, 22 recordings (docs/validation.md, section 24): 80 % right with both views,
75 % with the points alone, whole days held out. Needs LightGBM (``pip install radarbench[trees]``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

POINT_FEATURES = (
    "points", "extent_x", "extent_y", "spread_long", "spread_short", "speed_extent", "speed_spread", "speed",
    "snr_max", "snr_mean", "snr_sum", "range", "strength_at_1m",
)  # fmt: skip
#: Distance from the body's speed, m/s: energy there tells of limbs, wheels and blades.
BANDS = ((0.12, 0.25), (0.25, 0.5), (0.5, 0.9), (0.9, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 6.3))
DOPPLER_FEATURES = (
    ("body",)
    + tuple(f"band{i}_{side}" for i in range(len(BANDS)) for side in ("stronger", "weaker"))
    + ("width_10db", "width_20db", "width_30db", "range_cells_10db", "range_cells_20db", "range_cells_seen")
    + ("speed_spread", "entropy", "far_cells", "cells", "far_max")
)


def group_points(points, gap: float = 1.5, speed_gap: float = 3.0):
    """Number of the object each point belongs to. ``points``: rows of (x, y, speed, ...). Two points belong together if
    a chain of steps shorter than ``gap`` metres, each changing the speed by less than ``speed_gap`` m/s, links them."""
    p = np.asarray(points, float).reshape(len(points), -1)
    label = np.full(len(p), -1)
    for i in range(len(p)):
        if label[i] >= 0:
            continue
        label[i], todo = label.max() + 1, [i]
        while todo:
            a = todo.pop()
            near = (label < 0) & (np.hypot(*(p[:, :2] - p[a, :2]).T) < gap) & (np.abs(p[:, 2] - p[a, 2]) < speed_gap)
            label[near] = label[a]
            todo += list(np.flatnonzero(near))
    return label


def centre(points):
    """Strength-weighted (x, y, speed) of one object's points (x, y, speed, SNR in dB)."""
    p = np.asarray(points, float)
    w = 10 ** (p[:, 3] / 10)
    return (p[:, :3] * w[:, None]).sum(0) / w.sum()


def point_features(points):
    """:data:`POINT_FEATURES` of one object. ``points``: rows of (x, y, speed, SNR in dB)."""
    x, y, v, s = np.asarray(points, float).T
    r = np.hypot(x, y).mean()
    total = 10 * np.log10((10 ** (s / 10)).sum())
    spread = np.sqrt(np.clip(np.linalg.eigvalsh(np.cov(np.c_[x, y].T)), 0, None))[::-1] if len(x) > 1 else (0.0, 0.0)
    speed = abs(centre(points)[2])
    out = [len(x), np.ptp(x), np.ptp(y), *spread, np.ptp(v), v.std(), speed, s.max(), s.mean(), total, r]
    return np.array(out + [total + 40 * np.log10(max(r, 0.1))], np.float32)


def doppler_patch(power, range_bin: int, doppler_bin: int, half: int = 6):
    """Cut one object out of a range-Doppler power map (Doppler, range): ``(2 half + 1, Doppler)`` in dB over the median,
    the object's own speed in the middle column. Doppler wraps round; beyond the first or last range the edge repeats."""
    power = np.asarray(power, float)
    n, m = power.shape
    cut = power[:, np.clip(np.arange(range_bin - half, range_bin + half + 1), 0, m - 1)].T
    db = 10 * np.log10(cut + 1e-30)
    return np.roll(db - np.median(db), n // 2 - doppler_bin, axis=1).astype(np.float32)


def doppler_features(patch, speed_step: float):
    """:data:`DOPPLER_FEATURES` of one patch. ``speed_step``: m/s per Doppler cell. Bands beyond the radar's speed span
    read as their last cell."""
    q = np.asarray(patch, np.float32)
    n = q.shape[1]
    mid, profile, near = n // 2, q.max(0), max(1, round(0.2 / speed_step))
    body = profile[mid - near : mid + near + 1].max()
    out = [body]
    for low, high in BANDS:
        a = min(max(near + 1, round(low / speed_step)), mid - 1)
        b = min(max(a + 1, round(high / speed_step)), mid)
        sides = profile[mid + a : mid + b].mean(), profile[mid - b + 1 : mid - a + 1].mean()
        out += [max(sides), min(sides)]
    out += [(profile > body - d).sum() * speed_step if body > d + 6 else -1.0 for d in (10, 20, 30)]
    column = q[:, mid - near : mid + near + 1].max(1)
    out += [(column > column.max() - 10).sum(), (column > column.max() - 20).sum(), (column > 10).sum()]
    p = 10 ** (q.astype(float) / 10).max(0)
    p /= p.sum()
    v = (np.arange(n) - mid) * speed_step
    out += [np.sqrt((p * (v - (p * v).sum()) ** 2).sum()), -(p * np.log(p + 1e-12)).sum()]
    a, b = max(near + 1, round(0.5 / speed_step)), min(max(near + 2, round(2.4 / speed_step)), mid)
    far = np.c_[q[:, mid - b : mid - a], q[:, mid + a : mid + b]]
    return np.array(out + [(far > 8).sum(), (q > 8).sum(), far.max()], np.float32)


class Follower:
    """Links objects from look to look (nearest within ``gate`` metres, at most ``patience`` seconds ago) and remembers
    the last ``looks`` values of each: a small memory for a classifier, not a tracker (see :mod:`radarbench.tracking_gnn`)."""

    def __init__(self, gate: float = 1.0, patience: float = 0.4, looks: int = 10):
        self.gate, self.patience, self.looks = gate, patience, looks
        self._live: dict[int, tuple] = {}
        self._memory: dict = {}
        self._next = 0

    def update(self, t: float, places) -> list[int]:
        """Track number of each place ``(x, y)`` at time ``t`` (s)."""
        self._live = {k: v for k, v in self._live.items() if t - v[0] <= self.patience + 1e-9}
        self._memory = {k: v for k, v in self._memory.items() if k[0] in self._live}
        old, out = dict(self._live), []
        for x, y in places:
            gap = {k: np.hypot(x - a, y - b) for k, (_, a, b) in old.items()}
            best = min(gap, key=gap.get, default=None)
            if best is None or gap[best] >= self.gate:
                best, self._next = self._next, self._next + 1
            else:
                del old[best]
            self._live[best] = (t, x, y)
            out.append(best)
        return out

    def remember(self, track: int, name: str, value):
        """Store ``value`` for this look and return all remembered ones of the track, oldest first."""
        kept = self._memory.setdefault((track, name), [])
        kept.append(np.asarray(value, float))
        del kept[: -self.looks]
        return np.array(kept)


def over_track(remembered):
    """Features of a track so far: mean and largest of each number, and how many looks there were."""
    a = np.atleast_2d(remembered)
    return np.r_[a.mean(0), a.max(0), len(a)].astype(np.float32)


class TwoViewClassifier:
    """One set of boosted trees per view; the log-probabilities of the views present are averaged.

    ``points`` and ``doppler`` are feature tables (one row per look, for example from :func:`over_track`); a row of NaN,
    or ``None`` for a whole table, means that view is missing."""

    def __init__(self, classes, seeds: int = 2):
        self.classes, self.seeds = tuple(classes), seeds
        self.models: dict[str, list] = {}

    def fit(self, points, doppler, label, recording):
        """``label``: index into ``classes``. Classes count alike, and a recording by the square root of its length."""
        import lightgbm as lgb

        label, recording = np.asarray(label), np.asarray(recording)
        w = np.zeros(len(label))
        for c in np.unique(label):
            for r in np.unique(recording[label == c]):
                k = (label == c) & (recording == r)
                w[k] = 1 / np.sqrt(k.sum())
            w[label == c] /= w[label == c].sum()
        settings = dict(
            objective="multiclass", num_class=len(self.classes), num_leaves=8, learning_rate=0.05, min_child_samples=30,
            subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=8, verbose=-1,
        )  # fmt: skip
        for view, x in (("points", points), ("doppler", doppler)):
            if x is None:
                continue
            x = np.asarray(x, np.float32)
            k = np.isfinite(x).all(1)
            self.models[view] = [
                lgb.train({**settings, "seed": s}, lgb.Dataset(x[k], label[k], weight=w[k] * len(w)), 200)
                for s in range(self.seeds)
            ]
        return self

    def view_scores(self, view: str, x):
        """Log-probabilities ``(looks, classes)`` of one view; NaN where it is missing."""
        x = np.asarray(x, np.float32)
        out = np.full((len(x), len(self.classes)), np.nan)
        k = np.isfinite(x).all(1)
        if k.any():
            out[k] = np.mean([np.log(np.clip(m.predict(x[k]), 0.01, 1)) for m in self.models[view]], 0)
        return out

    def scores(self, points=None, doppler=None):
        """Log-probabilities averaged over the views present. Flat (no opinion) where neither is."""
        parts = [
            self.view_scores(v, x)
            for v, x in (("points", points), ("doppler", doppler))
            if x is not None and v in self.models
        ]
        if not parts:
            raise ValueError("no view given that this classifier was trained on")
        a = np.stack(parts)
        seen = np.isfinite(a).all(2)[:, :, None]
        mean = np.where(seen, a, 0).sum(0) / np.maximum(seen.sum(0), 1)
        return np.where(seen.any(0), mean, -np.log(len(self.classes)))

    def save(self, folder) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "classes.json").write_text(json.dumps(list(self.classes)), encoding="utf-8")
        for view, models in self.models.items():
            for i, m in enumerate(models):
                m.save_model(str(folder / f"{view}_{i}.txt"))

    @classmethod
    def load(cls, folder):
        import lightgbm as lgb

        folder = Path(folder)
        out = cls(json.loads((folder / "classes.json").read_text(encoding="utf-8")))
        for view in ("points", "doppler"):
            files = sorted(folder.glob(f"{view}_*.txt"))
            if files:
                out.models[view], out.seeds = [lgb.Booster(model_file=str(f)) for f in files], len(files)
        return out


def probabilities(scores):
    """Averaged log-probabilities back to probabilities that add up to one."""
    e = np.exp(np.asarray(scores) - np.max(scores, axis=-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)
