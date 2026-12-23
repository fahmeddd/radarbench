"""Machine-learning export: turn simulated radar data into labelled datasets.

First principles
----------------
A learning algorithm (a classifier or a neural network) learns a mapping from
an *input* (a picture of what the radar measured) to a *label* (what was
really there). It learns only what the examples show, so three things matter
more than the network:

1. **Inputs that carry the physics.** Four views are offered, each a different
   "picture" of the same echoes:

   ============================  ==============================================
   kind                          what it shows
   ============================  ==============================================
   ``"spectrogram"``             velocity vs time at the target's range: the
                                 micro-Doppler of blades, wings and limbs
   ``"features"``                the same spectrogram reduced to 11 physically
                                 meaningful numbers (:mod:`radarbench.microdoppler`)
   ``"range_doppler"``           power vs (velocity, range) for one dwell
   ``"pointcloud"``              the detections the full pipeline produces:
                                 x, y, z, velocity, SNR per point
   ============================  ==============================================

2. **Correct labels.** Because the data are simulated, the truth is known
   exactly: every sample carries its class plus the target's range, radial
   velocity (positive = receding), azimuth and elevation at the centre of the
   observation, and its SNR. (For real recordings you must supply labels.)

3. **Honest evaluation.** A model must be scored on examples it never saw.
   :meth:`MLDataset.split` makes deterministic, class-balanced train /
   validation / test splits with no sample in two parts. Every sample is
   generated from its own child of one master seed
   (:class:`numpy.random.SeedSequence`), so sample ``i`` is identical however
   many samples you ask for, and a dataset can be regenerated bit for bit.

Datasets save to NumPy ``.npz`` (no pickles, readable anywhere) and, when
PyTorch is installed (``pip install "radarbench[ml]"``), wrap into a
``torch.utils.data.Dataset``. PyTorch is imported only inside the functions
that need it, so the rest of RadarBench stays NumPy-only.

Scope and honesty: the targets are simple physical models
(:mod:`radarbench.microdoppler` for micro-Doppler; point scatterers with
class-typical speeds and strengths for range-Doppler maps and point clouds).
A point scatterer has no micro-motion, so in those two views the classes
differ only in their speed and SNR ranges. Use these datasets to build and
test a training pipeline; retrain on labelled recordings from your own radar
before trusting a model in the field.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .microdoppler import CLASSES, FEATURE_NAMES, extract_features, random_model, simulate_micro_doppler, spectrogram

LABEL_FIELDS = ("class_id", "range", "velocity", "angle", "elevation", "snr_db")
"""Per-target label columns. Units: m, m/s (positive = receding), deg, deg, dB."""

#: Class-typical radial speeds (m/s) and SNR offsets (dB) for point-target scenes.
#: Speeds follow the micro-Doppler models' measured ranges (microdoppler.REAL_RANGES);
#: SNR offsets follow typical RCS order (vehicle >> human > drone ~ bird).
KINEMATIC_PRIORS = {
    "drone": dict(speed=(0.0, 12.0), snr_offset_db=-6.0),
    "bird": dict(speed=(5.0, 18.0), snr_offset_db=-8.0),
    "human": dict(speed=(0.8, 2.2), snr_offset_db=0.0),
    "vehicle": dict(speed=(3.0, 25.0), snr_offset_db=12.0),
}


# --------------------------------------------------------------------------
# the dataset container
# --------------------------------------------------------------------------


@dataclass
class MLDataset:
    """A labelled dataset: inputs ``X`` plus labels.

    Attributes
    ----------
    X : ndarray
        Inputs, one row per sample. Shape depends on ``kind``: spectrogram
        ``(n, n_time, n_velocity)`` (dB above the noise floor), features
        ``(n, 11)``, range_doppler ``(n, n_doppler, n_range)`` (dB above noise),
        pointcloud ``(n, max_points, 5)`` with columns x, y, z, velocity, snr_db.
    y : ndarray (n,)
        Class index per sample (for multi-target scenes: the strongest target).
    targets : ndarray (n, max_targets, 6)
        Per-target labels, columns :data:`LABEL_FIELDS`; rows past
        ``n_targets[i]`` are NaN padding.
    n_targets : ndarray (n,)
        Number of real targets in each sample.
    class_names : tuple
    kind : str
    axes : dict
        Physical axes of ``X`` (e.g. ``"velocity"``, ``"time"``, ``"range"``).
    extra : dict
        Additional per-sample arrays (``"features"`` for spectrograms,
        ``"point_mask"`` / ``"point_label"`` for point clouds, ``"seed_index"``).
    meta : dict
        JSON-serialisable description: radar, generator settings, master seed.
    """

    X: np.ndarray
    y: np.ndarray
    targets: np.ndarray
    n_targets: np.ndarray
    class_names: tuple
    kind: str
    axes: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)

    def label(self, name: str) -> np.ndarray:
        """One label column of the *first* (strongest) target, e.g. ``ds.label("velocity")``."""
        return self.targets[:, 0, LABEL_FIELDS.index(name)]

    def subset(self, idx) -> "MLDataset":
        """The samples at ``idx`` (a new dataset; arrays are copied)."""
        idx = np.asarray(idx, dtype=int)
        return MLDataset(
            self.X[idx].copy(),
            self.y[idx].copy(),
            self.targets[idx].copy(),
            self.n_targets[idx].copy(),
            self.class_names,
            self.kind,
            dict(self.axes),
            {k: v[idx].copy() for k, v in self.extra.items()},
            dict(self.meta),
        )

    def split(self, fractions=(0.7, 0.15, 0.15), seed: int = 0, stratify: bool = True) -> dict:
        """Deterministic ``{"train", "val", "test"}`` split (see :func:`split_indices`)."""
        parts = split_indices(self.y, fractions, seed, stratify)
        return {k: self.subset(v) for k, v in parts.items()}

    # ---- files ------------------------------------------------------------
    def save_npz(self, path) -> None:
        """Write a compressed ``.npz`` (plain arrays only; loads with ``allow_pickle=False``)."""
        arrays = {
            "X": self.X,
            "y": self.y,
            "targets": self.targets,
            "n_targets": self.n_targets,
            "class_names": np.array(self.class_names, dtype=str),
            "kind": np.array(self.kind),
            "label_fields": np.array(LABEL_FIELDS, dtype=str),
            "meta_json": np.array(json.dumps(self.meta, default=_json_default)),
        }
        arrays.update({f"axis__{k}": np.asarray(v) for k, v in self.axes.items()})
        arrays.update({f"extra__{k}": np.asarray(v) for k, v in self.extra.items()})
        np.savez_compressed(path, **arrays)

    @classmethod
    def load_npz(cls, path) -> "MLDataset":
        with np.load(path, allow_pickle=False) as d:
            axes = {k[6:]: d[k] for k in d.files if k.startswith("axis__")}
            extra = {k[7:]: d[k] for k in d.files if k.startswith("extra__")}
            return cls(
                d["X"],
                d["y"],
                d["targets"],
                d["n_targets"],
                tuple(d["class_names"].tolist()),
                str(d["kind"]),
                axes,
                extra,
                json.loads(str(d["meta_json"])),
            )

    # ---- PyTorch ------------------------------------------------------------
    def to_torch(self, target: str = "class", transform=None):
        """A ``torch.utils.data.Dataset`` view (see :func:`torch_dataset`)."""
        return torch_dataset(self, target, transform)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def split_indices(y, fractions=(0.7, 0.15, 0.15), seed: int = 0, stratify: bool = True) -> dict:
    """Deterministic train / val / test indices.

    With ``stratify`` each class is shuffled and cut separately, so every part
    has the same class mix as the whole (a part that lacked a class could not
    measure it). The same ``y``, ``fractions`` and ``seed`` always give the same
    split, and the three parts never share an index (no leakage).
    """
    y = np.asarray(y)
    f = np.asarray(fractions, dtype=float)
    if f.shape != (3,) or np.any(f < 0) or not math.isclose(f.sum(), 1.0, abs_tol=1e-9):
        raise ValueError("fractions must be three non-negative numbers that sum to 1")
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in np.unique(y)] if stratify else [np.arange(len(y))]
    out = {"train": [], "val": [], "test": []}
    for g in groups:
        g = rng.permutation(g)
        n_val, n_test = int(round(f[1] * len(g))), int(round(f[2] * len(g)))
        n_train = len(g) - n_val - n_test
        out["train"].extend(g[:n_train])
        out["val"].extend(g[n_train : n_train + n_val])
        out["test"].extend(g[n_train + n_val :])
    return {k: np.sort(np.array(v, dtype=int)) for k, v in out.items()}


def _children(seed, n):
    """One independent generator per sample, from a master seed (sample i never depends on n)."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


def _wf_meta(wf) -> dict:
    return {"type": type(wf).__name__, "repr": repr(wf)}


# --------------------------------------------------------------------------
# micro-Doppler spectrograms and features
# --------------------------------------------------------------------------


def _pool_spectrogram(spec, n_vel: int, v_lim: float):
    """Crop to |v| <= v_lim and average adjacent velocity bins down to ``n_vel``."""
    keep = np.abs(spec.velocities) <= v_lim
    p, v = spec.power[:, keep], spec.velocities[keep]
    edges = np.linspace(-v_lim, v_lim, n_vel + 1)
    idx = np.clip(np.digitize(v, edges) - 1, 0, n_vel - 1)
    out = np.zeros((p.shape[0], n_vel))
    cnt = np.bincount(idx, minlength=n_vel).astype(float)
    for j in range(n_vel):
        if cnt[j]:
            out[:, j] = p[:, idx == j].mean(axis=1)
    return out, 0.5 * (edges[1:] + edges[:-1])


def make_spectrogram_dataset(
    wf,
    n_per_class: int = 50,
    classes: Sequence[str] = CLASSES,
    duration: float = 1.0,
    snr_db_range=(5.0, 25.0),
    window_len: int = 256,
    n_time: int = 64,
    n_velocity: int = 64,
    v_lim: float = 40.0,
    seed: int = 0,
) -> MLDataset:
    """Labelled micro-Doppler spectrograms (kind ``"spectrogram"``), plus their features.

    Each sample is one target of a random class (parameters drawn by
    :func:`radarbench.microdoppler.random_model` from measured ranges), observed
    for ``duration`` seconds at the radar's repetition rate. The spectrogram is
    computed at full resolution, its 11 features stored in ``extra["features"]``,
    then reduced to an ``n_time x n_velocity`` image covering ``|v| <= v_lim`` and
    expressed in dB above the noise floor (median / ln 2, see
    :func:`~radarbench.microdoppler.extract_features`).

    Labels: class, range at mid-observation (the target starts at a random range
    within the radar's reach), radial body velocity, azimuth / elevation (where
    the receive beam was steered: uniform within the field of view), and the
    body SNR per slow-time sample.
    """
    n_slow = int(round(duration / wf.pri))
    hop = max(1, (n_slow - window_len) // max(n_time - 1, 1))
    max_r = wf.max_range if wf.measures_range else 300.0
    lim_az = min(60.0, wf.unambiguous_angle_deg) if wf.n_rx > 1 else 0.0
    n = n_per_class * len(classes)
    rngs = _children(seed, n)
    X = np.zeros((n, n_time, n_velocity), np.float32)
    feats = np.zeros((n, len(FEATURE_NAMES)))
    y = np.zeros(n, int)
    targets = np.zeros((n, 1, len(LABEL_FIELDS)))
    vel_axis = None
    for i in range(n):
        ci = i % len(classes)  # interleaved, so any prefix of the dataset is class-balanced
        rng = rngs[i]
        r0 = float(rng.uniform(0.1, 0.9) * max_r)
        model = random_model(classes[ci], rng, range0=r0)
        snr = float(rng.uniform(*snr_db_range))
        x = simulate_micro_doppler(model, wf, duration, snr, rng)
        sp = spectrogram(x, wf.pri, wf.wavelength, window_len, hop)
        feats[i] = extract_features(sp)
        img, vel_axis = _pool_spectrogram(sp, n_velocity, v_lim)
        img = img[:n_time] if len(img) >= n_time else np.pad(img, ((0, n_time - len(img)), (0, 0)), mode="edge")
        noise = np.median(sp.power) / math.log(2)
        X[i] = 10 * np.log10(np.maximum(img / noise, 1e-3))
        az = float(rng.uniform(-lim_az, lim_az))
        targets[i, 0] = (ci, model.range0 + model.body_velocity * duration / 2, model.body_velocity, az, 0.0, snr)
        y[i] = ci
    times = (np.arange(n_time) * hop + window_len / 2) * wf.pri
    return MLDataset(
        X,
        y,
        targets,
        np.ones(n, int),
        tuple(classes),
        "spectrogram",
        {"time": times, "velocity": vel_axis},
        {"features": feats, "seed_index": np.arange(n)},
        {
            "radar": _wf_meta(wf),
            "seed": seed,
            "duration": duration,
            "snr_db_range": list(snr_db_range),
            "window_len": window_len,
            "hop": hop,
            "v_lim": v_lim,
            "generator": "make_spectrogram_dataset",
        },
    )


def features_dataset(ds: MLDataset) -> MLDataset:
    """The ``"features"`` view of a spectrogram dataset (same samples, labels and order)."""
    if "features" not in ds.extra:
        raise ValueError("this dataset has no features (make it with make_spectrogram_dataset)")
    out = ds.subset(np.arange(len(ds)))
    out.X, out.kind = out.extra.pop("features"), "features"
    out.axes = {"feature": np.array(FEATURE_NAMES)}
    return out


# --------------------------------------------------------------------------
# range-Doppler maps and point clouds (point-target scenes)
# --------------------------------------------------------------------------


def _random_scene(wf, rng, classes, n_targets, snr_db_range):
    """Point targets with class-typical speeds/SNRs, separated in range or velocity."""
    from .simulate import Target

    k = int(rng.integers(n_targets[0], n_targets[1] + 1))
    lim_az = min(60.0, wf.unambiguous_angle_deg) if wf.n_rx > 1 else 0.0
    lim_el = min(30.0, wf.unambiguous_elevation_deg) if wf.has_elevation else 0.0
    vmax = 0.9 * wf.max_velocity
    lo_r = max(wf.min_range, 0.05 * wf.max_range) if wf.measures_range else 0.0
    out = []
    while len(out) < k:
        ci = int(rng.integers(len(classes)))
        pri = KINEMATIC_PRIORS.get(classes[ci], dict(speed=(0.0, vmax), snr_offset_db=0.0))
        speed = min(float(rng.uniform(*pri["speed"])), vmax)
        v = speed * rng.choice([-1.0, 1.0])
        r = float(rng.uniform(lo_r, 0.85 * wf.max_range)) if wf.measures_range else 100.0
        snr = float(rng.uniform(*snr_db_range) + pri["snr_offset_db"])
        tgt = Target(
            r,
            v,
            float(rng.uniform(-lim_az, lim_az)),
            snr_db=snr,
            label=classes[ci],
            elevation_deg=float(rng.uniform(-lim_el, lim_el)),
        )
        clash = any(
            abs(t.range - r) < 3 * wf.range_resolution and abs(t.velocity - v) < 3 * wf.velocity_resolution
            for t, _ in out
        )
        if not clash:
            out.append((tgt, ci))
    out.sort(key=lambda tc: -tc[0].snr_db)  # strongest first: it defines the sample's class y
    return out


def _scene_labels(scene, wf, max_targets):
    lab = np.full((max_targets, len(LABEL_FIELDS)), np.nan)
    for j, (t, ci) in enumerate(scene):
        m = t.at(wf.dwell_time / 2)  # truth at the centre of the dwell
        lab[j] = (ci, m.range, m.velocity, m.angle_deg, m.elevation_deg, t.snr_db)
    return lab


def make_range_doppler_dataset(
    wf,
    n_samples: int = 100,
    classes: Sequence[str] = CLASSES,
    n_targets=(1, 3),
    snr_db_range=(-5.0, 10.0),
    seed: int = 0,
    settings=None,
) -> MLDataset:
    """Labelled range-Doppler maps (kind ``"range_doppler"``).

    Each sample is one simulated dwell of a scene with ``n_targets`` point
    targets (class-typical speeds / SNRs from :data:`KINEMATIC_PRIORS`, kept at
    least 3 resolution cells apart so every label is a separate blob). The input
    is the processed map the pipeline would threshold (clutter stage, range and
    Doppler FFTs, power summed over channels), in dB above its median noise
    floor; shape ``(n_doppler, n_range)``. ``snr_db_range`` is per raw sample
    (before the range/Doppler processing gain).
    """
    from .pipeline import PipelineSettings, RadarPipeline
    from .simulate import simulate_frame

    pipe = RadarPipeline(wf, settings or PipelineSettings())
    rngs = _children(seed, n_samples)
    X, T, K, y = [], [], [], []
    for i in range(n_samples):
        scene = _random_scene(wf, rngs[i], classes, n_targets, snr_db_range)
        raw = simulate_frame(wf, [t for t, _ in scene], rng=rngs[i])
        res = pipe.process(raw)
        p = res.power / max(float(np.median(res.power)), 1e-30)
        X.append(10 * np.log10(np.maximum(p, 1e-3)).astype(np.float32))
        T.append(_scene_labels(scene, wf, n_targets[1]))
        K.append(len(scene))
        y.append(scene[0][1])
    return MLDataset(
        np.array(X),
        np.array(y),
        np.array(T),
        np.array(K),
        tuple(classes),
        "range_doppler",
        {"velocity": pipe.velocity_axis, "range": pipe.range_axis},
        {"seed_index": np.arange(n_samples)},
        {
            "radar": _wf_meta(wf),
            "seed": seed,
            "n_targets": list(n_targets),
            "snr_db_range": list(snr_db_range),
            "generator": "make_range_doppler_dataset",
        },
    )


POINT_FIELDS = ("x", "y", "z", "velocity", "snr_db")


def make_pointcloud_dataset(
    wf,
    n_samples: int = 100,
    classes: Sequence[str] = CLASSES,
    n_targets=(1, 3),
    snr_db_range=(-5.0, 10.0),
    max_points: int = 32,
    seed: int = 0,
    settings=None,
) -> MLDataset:
    """Labelled radar point clouds (kind ``"pointcloud"``) from the full pipeline.

    Each scene (as in :func:`make_range_doppler_dataset`) is processed by
    :class:`~radarbench.pipeline.RadarPipeline`; its detections become points
    ``(x, y, z, velocity, snr_db)``, padded to ``max_points`` (strongest kept).
    ``extra["point_mask"]`` marks real points; ``extra["point_label"]`` gives each
    point the class of the truth target it belongs to (matched in range and
    velocity within 1.5 resolution cells), or -1 for a false alarm / sidelobe:
    the labels a point-segmentation network needs.
    """
    from .pipeline import PipelineSettings, RadarPipeline
    from .simulate import simulate_frame

    pipe = RadarPipeline(wf, settings or PipelineSettings())
    rngs = _children(seed, n_samples)
    X = np.zeros((n_samples, max_points, len(POINT_FIELDS)), np.float32)
    mask = np.zeros((n_samples, max_points), bool)
    plab = np.full((n_samples, max_points), -1, int)
    T, K, y = [], [], []
    dr = wf.range_resolution if wf.measures_range else np.inf
    for i in range(n_samples):
        scene = _random_scene(wf, rngs[i], classes, n_targets, snr_db_range)
        raw = simulate_frame(wf, [t for t, _ in scene], rng=rngs[i])
        dets = sorted(pipe.process(raw).detections, key=lambda d: -d.snr_db)[:max_points]
        truth = [(t.at(wf.dwell_time / 2), ci) for t, ci in scene]
        for j, d in enumerate(dets):
            X[i, j] = (d.x, d.y, d.z, d.velocity, d.snr_db)
            mask[i, j] = True
            best = [
                (abs(d.range - m.range) / dr + abs(d.velocity - m.velocity) / wf.velocity_resolution, ci)
                for m, ci in truth
                if abs(d.range - m.range) <= 1.5 * dr and abs(d.velocity - m.velocity) <= 1.5 * wf.velocity_resolution
            ]
            if best:
                plab[i, j] = min(best)[1]
        T.append(_scene_labels(scene, wf, n_targets[1]))
        K.append(len(scene))
        y.append(scene[0][1])
    return MLDataset(
        X,
        np.array(y),
        np.array(T),
        np.array(K),
        tuple(classes),
        "pointcloud",
        {"field": np.array(POINT_FIELDS)},
        {"point_mask": mask, "point_label": plab, "seed_index": np.arange(n_samples)},
        {
            "radar": _wf_meta(wf),
            "seed": seed,
            "n_targets": list(n_targets),
            "max_points": max_points,
            "snr_db_range": list(snr_db_range),
            "generator": "make_pointcloud_dataset",
        },
    )


# --------------------------------------------------------------------------
# PyTorch (optional dependency, imported lazily)
# --------------------------------------------------------------------------


def _import_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            'PyTorch is needed for this function: pip install "radarbench[ml]" '
            "(or pip install torch). The NumPy parts of radarbench.ml work without it."
        ) from exc
    return torch


def torch_dataset(ds: MLDataset, target: str = "class", transform=None):
    """Wrap an :class:`MLDataset` as a ``torch.utils.data.Dataset``.

    ``target``: ``"class"`` (a class index), ``"regression"`` (float tensor of the
    strongest target's range, velocity, angle), a single label name such as
    ``"velocity"``, or ``"all"`` (the full padded ``(max_targets, 6)`` label table).
    Image inputs (spectrogram, range-Doppler) get a leading channel axis,
    ``(1, H, W)``, as convolution layers expect. ``transform`` is applied to the
    input tensor. PyTorch is imported only when this is called.
    """
    torch = _import_torch()

    class RadarTorchDataset(torch.utils.data.Dataset):
        """PyTorch view of a radarbench.ml.MLDataset (inputs as float32 tensors)."""

        def __init__(self):
            self.ds = ds
            x = torch.as_tensor(np.asarray(ds.X, np.float32))
            self.x = x.unsqueeze(1) if ds.kind in ("spectrogram", "range_doppler") else x
            if target == "class":
                self.t = torch.as_tensor(ds.y, dtype=torch.long)
            elif target == "regression":
                cols = [LABEL_FIELDS.index(c) for c in ("range", "velocity", "angle")]
                self.t = torch.as_tensor(ds.targets[:, 0, cols], dtype=torch.float32)
            elif target == "all":
                self.t = torch.as_tensor(ds.targets, dtype=torch.float32)
            elif target in LABEL_FIELDS:
                self.t = torch.as_tensor(ds.label(target), dtype=torch.float32)
            else:
                raise ValueError("target must be 'class', 'regression', 'all' or one of " + str(LABEL_FIELDS))

        def __len__(self):
            return len(self.t)

        def __getitem__(self, i):
            x = self.x[i]
            return (transform(x) if transform is not None else x), self.t[i]

    return RadarTorchDataset()


def tiny_cnn(n_classes: int, in_channels: int = 1):
    """A deliberately small convolutional network for spectrogram / range-Doppler images.

    Two 3x3 convolution layers learn local patterns (a blade flash, a limb
    stripe), pooling makes them position tolerant, and one linear layer maps
    the result to class scores. About 3k parameters: it trains in seconds on a
    CPU and is meant as a starting point, not a state-of-the-art model.
    """
    torch = _import_torch()
    nn = torch.nn
    return nn.Sequential(
        nn.Conv2d(in_channels, 8, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(16 * 16, n_classes),
    )


def train_tiny_classifier(
    train: MLDataset,
    val: MLDataset | None = None,
    epochs: int = 20,
    lr: float = 3e-3,
    batch_size: int = 32,
    seed: int = 0,
    verbose: bool = False,
):
    """Train :func:`tiny_cnn` on an image dataset (needs PyTorch). Deterministic for a given seed.

    Inputs are standardised with the *training* set's mean and std only (using
    validation statistics would leak information). Returns ``(model, history)``
    where ``history`` has per-epoch ``train_loss`` and ``val_accuracy``; call
    :func:`predict_torch` to classify new data.
    """
    torch = _import_torch()
    if train.kind not in ("spectrogram", "range_doppler"):
        raise ValueError("train_tiny_classifier needs an image dataset (spectrogram or range_doppler)")
    torch.manual_seed(seed)
    mean, std = float(train.X.mean()), float(train.X.std() + 1e-6)
    norm = lambda x: (x - mean) / std  # noqa: E731
    tr = torch_dataset(train, "class", norm)
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(tr, batch_size=batch_size, shuffle=True, generator=gen)
    model = tiny_cnn(len(train.class_names))
    model.input_norm = (mean, std)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    hist = {"train_loss": [], "val_accuracy": []}
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
        hist["train_loss"].append(tot / len(tr))
        if val is not None:
            acc = float(np.mean(predict_torch(model, val) == val.y))
            hist["val_accuracy"].append(acc)
        if verbose:
            print(
                f"epoch {ep + 1}: loss {hist['train_loss'][-1]:.3f}"
                + (f", val acc {hist['val_accuracy'][-1]:.3f}" if val is not None else "")
            )
    return model, hist


def predict_torch(model, ds: MLDataset) -> np.ndarray:
    """Class predictions of a model from :func:`train_tiny_classifier`."""
    torch = _import_torch()
    mean, std = getattr(model, "input_norm", (0.0, 1.0))
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor((np.asarray(ds.X, np.float32) - mean) / std).unsqueeze(1)
        return model(x).argmax(dim=1).numpy()


def train_numpy_classifier(train: MLDataset, kind: str = "softmax"):
    """Train one of the pure-NumPy classifiers on a feature dataset (no PyTorch needed).

    Accepts a ``"features"`` dataset, or a spectrogram dataset (its stored
    features are used). ``kind``: ``"softmax"`` (multinomial logistic
    regression) or ``"bayes"`` (Gaussian naive Bayes). Returns the fitted model;
    ``model.predict(features)`` classifies.
    """
    from .microdoppler import GaussianNaiveBayes, SoftmaxClassifier

    if train.kind == "spectrogram":
        train = features_dataset(train)
    if train.kind != "features":
        raise ValueError("train_numpy_classifier needs features (a spectrogram or features dataset)")
    model = SoftmaxClassifier() if kind == "softmax" else GaussianNaiveBayes() if kind == "bayes" else None
    if model is None:
        raise ValueError("kind must be 'softmax' or 'bayes'")
    return model.fit(train.X, train.y, train.class_names)


def have_torch() -> bool:
    """True when PyTorch can be imported (the optional ``[ml]`` extra)."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def example(n_per_class: int = 30, seed: int = 0, epochs: int = 15, verbose: bool = True) -> dict:
    """End-to-end example: simulate spectrograms, split, train, report test accuracy.

    Uses the tiny CNN when PyTorch is installed, and the NumPy softmax
    classifier on micro-Doppler features otherwise (both are reported when
    possible). The radar is a 24 GHz CW Doppler sensor (40 kHz sampling).
    Returns ``{"numpy_accuracy", "torch_accuracy" (or None), "chance"}``.
    """
    from .waveforms import CWDoppler

    wf = CWDoppler(fc=24.125e9, sample_rate=40e3, n_samples=4096)
    ds = make_spectrogram_dataset(wf, n_per_class, seed=seed)
    parts = ds.split((0.6, 0.2, 0.2), seed=seed)
    np_model = train_numpy_classifier(parts["train"])
    acc_np = float(np.mean(np_model.predict(features_dataset(parts["test"]).X) == parts["test"].y))
    acc_t = None
    if have_torch():
        model, _ = train_tiny_classifier(parts["train"], parts["val"], epochs=epochs, seed=seed)
        acc_t = float(np.mean(predict_torch(model, parts["test"]) == parts["test"].y))
    out = {"numpy_accuracy": acc_np, "torch_accuracy": acc_t, "chance": 1.0 / len(ds.class_names)}
    if verbose:
        print(
            f"test accuracy: numpy softmax on features {acc_np:.2f}"
            + (f", tiny CNN on spectrograms {acc_t:.2f}" if acc_t is not None else " (torch not installed)")
            + f", chance {out['chance']:.2f}"
        )
    return out
