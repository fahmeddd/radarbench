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

from radarbench import dronebird as db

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


def _some_noise(files, rng):
    n = read_picture(files[rng.integers(len(files))])
    n = np.roll(np.roll(n, rng.integers(db.SIZE), 1), rng.integers(db.SIZE), 0)
    return n[:, ::-1] if rng.random() < 0.5 else n


def _measure(job):
    path, radar, seed, noise, fade = job
    try:
        a = read_picture(path)
    except OSError:
        return None  # a picture cut short by an interrupted download
    if seed is not None:
        rng = np.random.default_rng(seed)
        if fade:
            a = db.fade_blades(a, rng.uniform(0, 12), _some_noise(noise, rng))
        if not fade or rng.random() < 0.7:
            a = db.weaken(a, rng.uniform(0, 20) if fade else rng.uniform(5, 25), _some_noise(noise, rng))
    f, speed, strength = db.look_features(a, *RADARS[radar])
    return path.parts[-4], path.parts[-2], int(path.stem), f, speed, strength


def noise_pictures(radar: str, recordings) -> list[Path]:
    """About 60 pictures of empty air: from the ``noise`` folder, without a line standing out."""
    found = [p for p in pictures(radar, recordings) if p.parts[-4] == "noise"]
    out = []
    for p in found[:: max(1, len(found) // 60)]:
        rows = read_picture(p).mean(1)
        if rows.max() - np.median(rows) < 6:
            out.append(p)
    return out


def table(radar: str, recordings, weak_noise=None, fade: bool = False, workers: int = 4) -> dict:
    """Features of every picture of ``recordings``, in track order. ``weak_noise``: pictures from
    :func:`noise_pictures`; then every picture is made 5 to 25 dB weaker first. With ``fade`` as well, the blades are
    made 0 to 12 dB weaker instead, and then most pictures 0 to 20 dB weaker as a whole."""
    files = pictures(radar, recordings)
    jobs = [(p, radar, i + 10**6 * fade if weak_noise else None, weak_noise, fade) for i, p in enumerate(files)]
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
    t["radar"] = np.full(len(key), radar)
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


#: Weights of the three kinds of training copies: as recorded, weakened, blades faded.
FADING = (0.4, 0.25, 0.35)


def join(tables) -> dict:
    """Several tables (radars) as one; tracks stay apart."""
    out = {k: np.concatenate([t[k] for t in tables]) for k in tables[0] if k != "track"}
    ends = np.cumsum([0] + [t["track"].max() + 1 for t in tables[:-1]])
    out["track"] = np.concatenate([t["track"] + e for t, e in zip(tables, ends)])
    return out


def flights(recordings, gap: float = 120.0) -> dict:
    """Number of the flying session of each recording: a new one starts after ``gap`` seconds without a start."""
    out, session, last = {}, -1, None
    for r in sorted(set(recordings)):
        h, m, s = (int(v) for v in r[11:].split("-"))
        now = (r[:10], 3600 * h + 60 * m + s)
        if last is None or now[0] != last[0] or now[1] - last[1] > gap:
            session += 1
        out[r], last = session, now
    return out


def flight_folds(recordings, moving, folds: int = 5) -> dict:
    """Fold of each recording. Whole sessions stay together, over both radars; sessions with moving drones, other
    drone sessions and bird-day sessions are each spread evenly."""
    session = flights(recordings)
    kinds: dict[tuple, dict[int, int]] = {}
    for s in sorted(set(session.values())):
        mine = [r for r in session if session[r] == s]
        kinds.setdefault((mine[0].startswith("2024-03"), any(r in moving for r in mine)), {})[s] = len(mine)
    fold = {}
    for kind in ((True, True), (True, False), (False, False)):
        load = [0] * folds
        for s in sorted(kinds.get(kind, {}), key=lambda s: -kinds[kind][s]):
            fold[s] = int(np.argmin(load))
            load[fold[s]] += kinds[kind][s]
    return {r: fold[s] for r, s in session.items()}


def cross_validate(copies, shares, fold_of: dict, seeds: int = 2) -> list:
    """Scores of every look by classifiers that never saw its flying session. ``copies``: the same pictures as
    recorded, weakened, faded (joined tables in the same order); the first ``len(shares)`` are trained on."""
    first = copies[0]
    fold = np.array([fold_of[r] for r in first["recording"]])
    out = [np.zeros(len(fold)) for _ in copies]
    for f in np.unique(fold):
        k = fold != f
        w = db.fair_weights(first["is_drone"][k], np.char.add(first["radar"], first["recording"])[k])
        used = copies[: len(shares)]
        clf = db.DroneClassifier(seeds).fit(
            np.vstack([t["features"][k] for t in used]),
            np.tile(first["is_drone"][k], len(used)),
            np.concatenate([w * s for s in shares]),
        )
        for t, o in zip(copies, out):
            o[~k] = clf.score(t["features"][~k])
    return out


def exam(classifier, t: dict, moving, draws: int = 4000, seed: int = 0) -> dict:
    """:func:`rates` of what ``classifier`` says about ``t``."""
    return rates(classifier.score(t["features"]), t, moving, draws, seed)


def rates(scores, t: dict, moving, draws: int = 4000, seed: int = 0) -> dict:
    """Scores of the looks of one radar, averaged over recordings: 50 % is what guessing gives for ``balanced``."""
    called = db.track_scores(scores, t["track"]) > 0
    share = {str(k): float(called[t["key"] == k].mean()) for k in np.unique(t["key"])}
    groups: dict[str, list] = {}
    for k, v in share.items():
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
        by_recording=share,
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
