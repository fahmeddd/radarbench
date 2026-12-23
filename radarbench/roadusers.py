r"""Which kind of road user is each moving radar point? Clusters found, followed and named automatically.

A car radar delivers, about every 20 ms, a list of points: position, radial speed (with the car's own motion removed) and radar cross
section (RCS: how strongly a thing reflects). This module names every point: car, large vehicle, two-wheeler, pedestrian, pedestrian group, or
background. Nothing is drawn by hand and nothing from the future is used, so it could run in a car with a delay of one time window.

The steps
---------
1. **Keep what moves**: points whose speed over ground is at least ``gate`` (0.3 m/s). The rest is called background.
2. **Group** the points of one 0.2 s window that lie close together *and* move alike (:func:`moving_clusters`): two points belong together
   if they are linked by a chain of steps shorter than ``eps`` in :math:`(x, y, k\,v)`, with k = 1 s, so that a speed difference of 1 m/s
   counts like a distance of 1 m.
3. **Measure** each cluster: number of points, size, speeds and their spread, RCS (:data:`FEATURES`).
4. **Follow** clusters from window to window (:func:`link`): each is matched to the nearest place where an earlier one should be by now. The running averages
   along the track become features too. One glance at a pedestrian is two or three points; ten glances say much more.
5. **Look around** (:func:`surroundings`): what else moved within 3 m and 8 m during the last second. People in a group and the far end of a lorry
   show up here.
6. **Name** the cluster with boosted decision trees (LightGBM), then average the answer along the track.

You train it on your own labelled recordings (:class:`RoadUserClassifier`). No trained model is included: the recordings used to test it,
RadarScenes, are licensed for non-commercial use only. Needs SciPy and LightGBM (``pip install radarbench[trees]``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLASSES = ("car", "large vehicle", "two-wheeler", "pedestrian", "pedestrian group", "background")
BACKGROUND = 5
#: What :func:`moving_clusters` measures (speeds: absolute, over ground, along the line of sight).
FEATURES = ("log10_points", "range_mean", "speed_mean", "speed_max", "speed_min", "speed_extent", "speed_std", "rcs_mean", "rcs_max",
            "rcs_min", "rcs_std", "rcs_sum", "size_major", "size_minor", "extent_major", "extent_minor", "fitted_speed",
            "fitted_speed_residual", "points_per_scan", "scans", "sensors", "points_times_range", "slow_share", "speed_median",
            "speed_deviation")
_MAXED = [3, 5, 8, 14]
#: Columns a recording needs, one value per point.
COLUMNS = ("time", "sensor", "range", "bearing", "rcs", "speed", "x", "y")


def _components(points: np.ndarray, eps: float) -> np.ndarray:
    """Group numbers of points linked by steps of at most ``eps`` (DBSCAN with one point as a core), in order of appearance."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    n = len(points)
    pairs = cKDTree(points).query_pairs(eps, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    lab = connected_components(g, directed=False)[1]
    first = np.full(lab.max() + 1, n)
    np.minimum.at(first, lab, np.arange(n))
    return np.argsort(np.argsort(first))[lab]


def _measure(p: dict, g: np.ndarray) -> np.ndarray:
    v, rcs, x, y, n = p["speed"][g], p["rcs"][g], p["x"][g], p["y"][g], len(g)
    av = np.abs(v)
    ext, major, minor = np.zeros(2), 0.0, 0.0
    if n > 1:
        c = np.column_stack([x - x.mean(), y - y.mean()])
        lam, vec = np.linalg.eigh(c.T @ c / n)
        lam = np.clip(lam, 0, None)
        ext, major, minor = np.ptp(c @ vec, axis=0), 2 * np.sqrt(lam[1]), 2 * np.sqrt(lam[0])
    a = np.column_stack([np.cos(p["bearing"][g]), np.sin(p["bearing"][g])])
    w = np.linalg.solve(a.T @ a + 0.05 * np.eye(2), a.T @ v)  # the ground velocity that explains the radial speeds
    scans = len(np.unique(p["time"][g]))
    med = np.median(v)
    return np.array([np.log10(n), p["range"][g].mean(), av.mean(), av.max(), av.min(), np.ptp(v), v.std(), rcs.mean(), rcs.max(),
                     rcs.min(), rcs.std(), 10 * np.log10(np.sum(10 ** (rcs / 10)) / scans), major, minor, ext[1], ext[0], np.hypot(*w),
                     np.sqrt(np.mean((v - a @ w) ** 2)), n / scans, scans, len(np.unique(p["sensor"][g])),
                     n * p["range"][g].mean() / 100, np.mean(av < 0.5), np.median(av), np.mean(np.abs(v - med))])


@dataclass
class Clusters:
    """Clusters of one recording, in time order: ``features`` (n, 25), ``position`` (n, 2), ``window`` (n,), and per point the number
    of its cluster (-1: background)."""

    of_point: np.ndarray
    features: np.ndarray
    position: np.ndarray
    window: np.ndarray


def moving_clusters(points: dict, window_s: float = 0.2, eps: float = 1.5, speed_scale: float = 1.0, gate: float = 0.3) -> Clusters:
    """Steps 1 to 3. ``points`` holds :data:`COLUMNS`: time (s), sensor number, range (m), bearing (rad, of the line of sight, in any frame that turns
    little during a window), RCS (dBsm), speed (m/s over ground, along the line of sight), x and y (m, in a frame fixed to the ground). Windows are
    counted from the first point, so starting a recording a moment later regroups the points and changes some answers. Points with a value that is not
    finite are background."""
    p = {k: np.asarray(points[k], float) for k in COLUMNS}
    t = p["time"]
    if not np.all(np.isfinite(t)):
        raise ValueError("points['time'] has values that are not finite")
    win = np.floor((t - (t.min() if len(t) else 0.0)) / window_s + 1e-9).astype(int)
    use = (np.abs(p["speed"]) >= gate) & np.all([np.isfinite(p[k]) for k in COLUMNS], axis=0)
    of = np.full(len(t), -1)
    order = np.argsort(win, kind="stable")
    cuts = np.flatnonzero(np.diff(win[order])) + 1
    feats, pos, wins = [], [], []
    for g in np.split(order, cuts):
        g = g[use[g]]
        if not len(g):
            continue
        lab = _components(np.column_stack([p["x"][g], p["y"][g], p["speed"][g] * speed_scale]), eps)
        for k in range(lab.max() + 1):
            h = g[lab == k]
            of[h] = len(feats)
            feats.append(_measure(p, h))
            pos.append((p["x"][h].mean(), p["y"][h].mean()))
            wins.append(win[h[0]])
    return Clusters(of, np.array(feats).reshape(-1, len(FEATURES)), np.array(pos).reshape(-1, 2), np.array(wins, int))


def link(c: Clusters, window_s: float = 0.2, gate: float = 2.0, max_missed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Step 4: ``(history, track)``. ``track`` numbers the tracks; ``history`` (n, 31) holds each track's running mean features so far, its
    age, its speed from positions, and four running maxima. Only the past is used."""
    from scipy.optimize import linear_sum_assignment

    f, pos, n = c.features, c.position, len(c.window)
    hist, track, live, new = np.zeros((n, f.shape[1] + 6)), np.full(n, -1), [], 0
    med = FEATURES.index("speed_median")
    for w in np.unique(c.window):
        ix = np.flatnonzero(c.window == w)
        live = [k for k in live if w - k["w"] <= max_missed + 1]
        match = {}
        if live:
            age = np.array([w - k["w"] for k in live])
            at = np.array([k["p"] for k in live]) + np.array([k["v"] for k in live]) * age[:, None] * window_s
            cost = np.hypot(at[:, None, 0] - pos[ix, 0], at[:, None, 1] - pos[ix, 1])
            cost = cost + 0.5 * np.abs(np.array([k["f"][med] for k in live])[:, None] - f[ix, med])
            lim = gate + 0.5 * np.array([k["f"][3] for k in live]) * window_s * age
            a, b = linear_sum_assignment(np.where(cost < lim[:, None], cost, 1e6))
            match = {j: i for i, j in zip(a, b) if cost[i, j] < lim[i]}
        for j, i in enumerate(ix):
            if j in match:
                k = live[match[j]]
                v = (pos[i] - k["p"]) / ((w - k["w"]) * window_s)
                k["v"] = k["v"] + max(0.3, 1 / (k["n"] + 1)) * (v - k["v"])
                k["n"] += 1
                k["f"] = k["f"] + max(0.1, 1 / k["n"]) * (f[i] - k["f"])
                k["top"] = np.maximum(k["top"], f[i][_MAXED])
                k["p"], k["w"] = pos[i], w
            else:
                k = {"p": pos[i], "v": np.zeros(2), "w": w, "n": 1, "f": f[i].copy(), "top": f[i][_MAXED], "id": new}
                new += 1
                live.append(k)
            track[i] = k["id"]
            hist[i] = np.r_[k["f"], k["n"], np.hypot(*k["v"]), k["top"]]
    return hist, track


def surroundings(c: Clusters, radii=(3.0, 8.0), back: int = 5) -> np.ndarray:
    """Step 5: for each radius six numbers about the clusters near this one in this window and the ``back`` windows before it."""
    from scipy.spatial import cKDTree

    f, pos, wi = c.features, c.position, c.window
    count, med, rcs = 10 ** f[:, 0], f[:, FEATURES.index("speed_median")], f[:, FEATURES.index("rcs_mean")]
    out = np.zeros((len(wi), 6 * len(radii)))
    for w in np.unique(wi):
        lo, a, b = np.searchsorted(wi, [w - back, w, w + 1])
        tree = cKDTree(pos[lo:b])
        for j, radius in enumerate(radii):
            for k, q in zip(range(a, b), tree.query_ball_point(pos[a:b], radius)):
                q = np.asarray(q) + lo
                alike, now = np.abs(med[q] - med[k]) < 1.5, q >= a
                m = q[alike]
                out[k, 6 * j:6 * j + 6] = (np.sum(alike & now), count[m].sum(), count[q[alike & now]].sum(),
                                           np.average(rcs[m], weights=count[m]), np.hypot(*pos[m].std(axis=0)), np.sum(~alike))
    return out


@dataclass
class Prepared:
    """One recording after steps 1 to 5."""

    clusters: Clusters
    x: np.ndarray
    track: np.ndarray


def prepare(points: dict) -> Prepared:
    """Steps 1 to 5 with the settings the evidence was made with."""
    c = moving_clusters(points)
    hist, track = link(c)
    return Prepared(c, np.hstack([c.features, hist, surroundings(c)]).astype(np.float32), track)


def smooth(log_p: np.ndarray, track: np.ndarray, weight: float = 0.6) -> np.ndarray:
    """Running average of the log probabilities along each track (past only)."""
    out, state = np.zeros_like(log_p), {}
    for i, t in enumerate(track):
        state[t] = log_p[i] if t not in state else (1 - weight) * state[t] + weight * log_p[i]
        out[i] = state[t]
    return out


@dataclass
class RoadUserClassifier:
    """Trees over the features of :func:`prepare`. ``fit`` takes recordings (dicts of :data:`COLUMNS`) and one class number per point (index into
    :data:`CLASSES`, -1 = leave out); ``predict`` gives one class number per point."""

    rounds: int = 250
    max_clusters: int = 400_000  # training clusters are thinned at random to this many
    seed: int = 0
    params: dict = field(default_factory=lambda: {
        "learning_rate": 0.07, "num_leaves": 31, "min_data_in_leaf": 100, "feature_fraction": 0.5, "bagging_fraction": 0.5,
        "bagging_freq": 1, "lambda_l2": 5.0, "max_bin": 127})
    model: object = field(default=None, repr=False)

    def fit(self, recordings, labels, prepared=None):
        import lightgbm as lgb

        k = len(CLASSES)
        xs, counts = [], []
        for i, (rec, lab) in enumerate(zip(recordings, labels)):
            q = prepared[i] if prepared else prepare(rec)
            xs.append(q.x)
            counts.append(count_labels(q.clusters, lab))
        x, n = np.vstack(xs), np.vstack(counts)
        ok = np.flatnonzero(n.sum(axis=1) > 0)
        if len(ok) > self.max_clusters:
            ok = np.random.default_rng(self.seed + 1).choice(ok, self.max_clusters, replace=False)
        x, y, w = x[ok], n[ok].argmax(axis=1), np.sqrt(n[ok].sum(axis=1))
        total = np.bincount(y, w, k)
        w = w * np.sqrt(total.sum() / np.maximum(total, 1e-9))[y]  # halfway (in logs) to giving every class the same say
        self.model = lgb.train({"objective": "multiclass", "num_class": k, "verbose": -1, "seed": self.seed, **self.params},
                               lgb.Dataset(x, y, weight=w), self.rounds)
        return self

    def predict_clusters(self, q: Prepared) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("the classifier is not trained: call fit(recordings, labels) or load(path) first")
        if not len(q.x):
            return np.zeros(0, int)
        return smooth(np.log(np.clip(self.model.predict(q.x), 1e-4, 1)), q.track).argmax(axis=1)

    def predict(self, points: dict, prepared: Prepared | None = None) -> np.ndarray:
        q = prepared or prepare(points)
        out = np.full(len(q.clusters.of_point), BACKGROUND)
        in_cluster = q.clusters.of_point >= 0
        out[in_cluster] = self.predict_clusters(q)[q.clusters.of_point[in_cluster]]
        return out

    def save(self, path) -> None:
        self.model.save_model(str(path))

    @classmethod
    def load(cls, path) -> "RoadUserClassifier":
        import lightgbm as lgb

        return cls(model=lgb.Booster(model_file=str(path)))


def count_labels(c: Clusters, labels) -> np.ndarray:
    """(clusters, classes): how many points of each class every cluster holds."""
    lab = np.asarray(labels, int)
    out = np.zeros((len(c.window), len(CLASSES)))
    k = (c.of_point >= 0) & (lab >= 0)
    np.add.at(out, (c.of_point[k], lab[k]), 1)
    return out


def macro_f1(confusion: np.ndarray) -> tuple[np.ndarray, float]:
    """F1 of every class (``2 TP / (2 TP + FP + FN)``) and the plain mean over the five moving classes. Rows = truth."""
    m = np.asarray(confusion, float)
    f = 2 * np.diag(m) / np.maximum(m.sum(axis=0) + m.sum(axis=1), 1)
    return f, float(f[:BACKGROUND].mean())
