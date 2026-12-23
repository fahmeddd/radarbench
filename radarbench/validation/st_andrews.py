"""Drones, birds and other things at 24 and 94 GHz: the University of St Andrews' Doppler pictures.

Data: Z. Guo, "MathWorks Radar Drone Classification Project Training Dataset", Zenodo 15224888 (CC BY 4.0); the raw
recordings behind some of them: S. Rahman, "St Andrews drone and bird dataset", Zenodo 18507635 (CC BY 4.0). Download
``MathWorks-project-dataset.7z`` (5.7 GB) from https://zenodo.org/records/15224888 and unpack it; the password is in the
README of the project's code. Put the folder ``drone_project`` in ``$RADARBENCH_DATA_DIR/st_andrews``.

Each picture is 0.25 s of one object, cut out by the authors, stored in colours; :func:`read_picture` turns the colours
back into dB. Which recordings are practice and which the final exam: ``tests/evidence/dronebird/split.json``."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import dronebird as db
from .evidence import Verdict, load

EVIDENCE = "tests/evidence/dronebird"
KINDS = ("drone", "bird", "clutter", "noise", "non-drone")
#: sweep time (s) and wavelength (m), from the authors' code
RADARS = {"24GHz": (200e-6, 0.0125), "94GHz": (77.269e-6, 299792458 / 94e9)}


def folder() -> Path:
    return Path(os.environ.get("RADARBENCH_DATA_DIR", "datasets")) / "st_andrews" / "drone_project" / "data"


@lru_cache(1)
def _colour_table():
    """Colour (32 steps per channel) to position 0..255 in MATLAB's 'jet', which the pictures are painted in."""
    n = 256
    up = np.r_[np.arange(1, 65) / 64, np.ones(63), np.arange(64, 0, -1) / 64]
    green = 32 + np.arange(1, len(up) + 1)
    jet = np.zeros((n, 3))
    for channel, at in enumerate((green + 64, green, green - 64)):
        ok = (at >= 1) & (at <= n)
        jet[at[ok] - 1, channel] = up[ok]
    jet = np.round(jet * 255)
    grid = np.stack(np.meshgrid(*[np.arange(0, 256, 8) + 4] * 3, indexing="ij"), -1).reshape(-1, 3)
    return ((grid[:, None] - jet[None]) ** 2).sum(2).argmin(1).reshape(32, 32, 32).astype(np.uint8)


def read_picture(path):
    """``(512, 512)`` dB above the painted floor (0 to 50)."""
    from PIL import Image

    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB")) >> 3
    return _colour_table()[a[..., 0], a[..., 1], a[..., 2]].astype(np.float32) * 50 / 255


def pictures(radar: str, recordings) -> list[Path]:
    keep = set(recordings)
    return sorted(p for p in (folder() / radar).glob("*/*/*/*.png") if p.parent.name in keep)


def _measure(job):
    path, radar, seed, noise = job
    try:
        a = read_picture(path)
    except OSError:
        return None  # a picture cut short by an interrupted download
    if seed is not None:
        rng = np.random.default_rng(seed)
        fade = rng.uniform(5, 25)
        n = read_picture(noise[rng.integers(len(noise))])
        n = np.roll(np.roll(n, rng.integers(SHIFT), 1), rng.integers(SHIFT), 0)
        a = db.weaken(a, fade, n[:, ::-1] if rng.random() < 0.5 else n)
    f, speed, strength = db.look_features(a, *RADARS[radar])
    return path.parts[-4], path.parts[-2], int(path.stem), f, speed, strength


SHIFT = db.SIZE


def noise_pictures(radar: str, recordings) -> list[Path]:
    """About 60 pictures of empty air: from the ``noise`` folder, without a line standing out."""
    found = [p for p in pictures(radar, recordings) if p.parts[-4] == "noise"]
    out = []
    for p in found[:: max(1, len(found) // 60)]:
        rows = read_picture(p).mean(1)
        if rows.max() - np.median(rows) < 6:
            out.append(p)
    return out


def table(radar: str, recordings, weak_noise=None, workers: int = 4) -> dict:
    """Features of every picture of ``recordings``, in track order. ``weak_noise``: pictures from
    :func:`noise_pictures`; then every picture is made 5 to 25 dB weaker first."""
    files = pictures(radar, recordings)
    jobs = [(p, radar, i if weak_noise else None, weak_noise) for i, p in enumerate(files)]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for r in pool.map(_measure, jobs, chunksize=40) if r]
    if not rows:
        raise FileNotFoundError(f"none of these recordings under {folder() / radar}")
    kind, rec, number, feats, speed, strength = (np.array(c) for c in zip(*rows))
    order = np.lexsort((number, rec, kind))
    t = dict(kind=kind, recording=rec, number=number, features=feats, speed=speed, strength=strength)
    t = {k: v[order] for k, v in t.items()}
    # a track goes on while the pictures are numbered on and the body's speed does not jump
    key = np.char.add(np.char.add(t["kind"], "/"), t["recording"])
    new = (key[1:] != key[:-1]) | (np.diff(t["number"]) != 1) | (np.abs(np.diff(t["speed"])) > 1.5)
    t["track"], t["is_drone"], t["key"] = np.cumsum(np.r_[True, new]), t["kind"] == "drone", key
    return t


def train(sets, seeds: int = 3) -> db.DroneClassifier:
    """``sets``: ``(table, weak table, share of the total weight)`` per radar. Weak copies carry 40 % of a share."""
    x, y, w = [], [], []
    for clean, weak, share in sets:
        for t, part in ((clean, 0.6), (weak, 0.4)):
            x.append(t["features"])
            y.append(t["is_drone"])
            w.append(db.fair_weights(t["is_drone"], t["recording"]) * part * share)
    return db.DroneClassifier(seeds).fit(np.vstack(x), np.concatenate(y), np.concatenate(w))


def exam(classifier, t: dict, moving, draws: int = 4000, seed: int = 0) -> dict:
    """Scores of a table, averaged over recordings: 50 % is what guessing gives for ``balanced``."""
    called = db.track_scores(classifier.score(t["features"]), t["track"]) > 0
    rates = {str(k): float(called[t["key"] == k].mean()) for k in np.unique(t["key"])}
    groups: dict[str, list] = {}
    for k, v in rates.items():
        kind, rec = k.split("/")
        name = ("moving drone" if rec in moving else "hovering drone") if kind == "drone" else kind
        groups.setdefault(name, []).append(v)
    y, rec = t["is_drone"], t["recording"]
    found = np.array([called[y & (rec == r)].mean() for r in np.unique(rec[y])])
    left = np.array([1 - called[~y & (rec == r)].mean() for r in np.unique(rec[~y])])
    rng = np.random.default_rng(seed)
    boot = [(rng.choice(found, len(found)).mean() + rng.choice(left, len(left)).mean()) / 2 for _ in range(draws)]
    return dict(
        balanced=float((found.mean() + left.mean()) / 2),
        interval=[float(v) for v in np.percentile(boot, [2.5, 97.5])],
        drone_recordings=len(found),
        other_recordings=len(left),
        pictures=len(y),
        called_drone={k: float(np.mean(v)) for k, v in sorted(groups.items())},
        by_recording=rates,
    )


def verdict(clean: dict, weak: dict, unseen: dict, bar: dict | None = None) -> Verdict:
    """The final exam held against ``bar.json``."""
    b, v = bar or load(f"{EVIDENCE}/bar.json")["marks"], Verdict()
    v.at_least("balanced", clean["balanced"], b["balanced_min"])
    v.at_least("balanced, lower end", clean["interval"][0], b["balanced_lower_min"])
    for name, r, low, high in (
        ("", clean, (b["moving_min"], b["hovering_min"]), b["false_max"]),
        ("weaker, ", weak, (b["weak_moving_min"], b["weak_hovering_min"]), b["weak_false_max"]),
    ):
        v.at_least(name + "moving drones", r["called_drone"]["moving drone"], low[0])
        v.at_least(name + "hovering drones", r["called_drone"]["hovering drone"], low[1])
        for k in KINDS[1:]:
            v.at_most(f"{name}{k} called drone", r["called_drone"][k], high)
    for model, rate in unseen.items():
        v.at_least(f"never trained on {model}", rate, b["unseen_model_min"])
    return v
