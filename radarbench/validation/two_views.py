"""People, cyclists and cars from points, from range-Doppler pictures, and from both: raw TI AWR1843 recordings.

Data, licence and conventions: :mod:`radarbench.validation.raw_adc_awr1843` (Gao et al., IEEE DataPort, doi:10.21227/xm40-jx59).
Objects are found by the radar alone (standard pipeline, :func:`radarbench.twoviews.group_points`) and followed by
:class:`radarbench.twoviews.Follower`; the camera labels only say which class the nearest labelled object has."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import twoviews as tv
from . import raw_adc_awr1843 as ti

EVIDENCE = "tests/evidence/twoviews"
CLASSES = ("person", "cyclist", "car")
_LABELS = {0: 0, 1: 1, 80: 1, 2: 2, 5: 2, 7: 2}  # bus and truck count as car; motorbikes are left out
LOOPS, RANGE_STEP = 255, 0.2232
SPEED_STEP = 2 * 8.08 / LOOPS
EVERY = 3  # every third frame: 10 looks a second
VIEWS = ("points only", "range-Doppler only", "both")


def power_towards(frame, azimuth_deg: float):
    """Range-Doppler power (speed, range) of one raw frame with all eight antennas pointed at ``azimuth_deg``. The second
    transmitter fires half a loop later; the phase that the motion adds in between is taken out."""
    return _point(_antennas(frame), azimuth_deg)


def _antennas(frame):
    x = np.asarray(frame).reshape(4, LOOPS, 2, 128)
    x = np.concatenate([x[:, :, 0], x[:, :, 1]])
    x = np.fft.fft(x * np.hanning(128), axis=2)
    x = np.fft.fftshift(np.fft.fft(x * np.hanning(LOOPS)[None, :, None], axis=1), axes=1)
    x[4:] *= np.exp(-1j * np.pi * (np.arange(LOOPS) - LOOPS // 2) / LOOPS)[None, :, None]
    return x


def _point(antennas, azimuth_deg):
    phase = np.exp(-1j * np.pi * np.arange(8) * np.sin(np.radians(azimuth_deg)))
    return np.abs(np.tensordot(phase, antennas, 1)) ** 2


def looks(seq_dir) -> dict:
    """Every object of a recording at every look, with both views' features so far on its track."""
    import radarbench as rb

    pipe, labels, follow = rb.RadarPipeline(ti.waveform()), ti.read_labels(seq_dir), tv.Follower()
    rows = []
    for f in sorted(Path(seq_dir, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))[::EVERY]:
        k = int(f.stem)
        raw = ti.read_frame(f)
        found = [d for d in pipe.process(raw).detections if np.isfinite(d.angle_deg)]
        if not found:
            continue
        a, r = np.radians([d.angle_deg for d in found]), np.array([d.range for d in found])
        p = np.c_[r * np.sin(a), r * np.cos(a), [d.velocity for d in found], [d.snr_db for d in found]]
        group, antennas = tv.group_points(p), _antennas(raw)
        middle = [tv.centre(p[group == g]) for g in range(group.max() + 1)]
        for g, (x, y, v), track in zip(range(len(middle)), middle, follow.update(k / ti.FPS, [m[:2] for m in middle])):
            power = _point(antennas, np.degrees(np.arctan2(x, y)))
            column, row = int(round(np.hypot(x, y) / RANGE_STEP)), LOOPS // 2 + int(round(v / SPEED_STEP))
            patch = tv.doppler_patch(power, min(column, 127), row)
            near = [(np.hypot(o[2] - x, o[3] - y), o[1]) for o in labels.get(k - ti.CONVENTIONS["frame_offset"], [])]
            gap, code = min(near, default=(99.0, -1))
            rows.append(
                (
                    _LABELS.get(code, -1) if gap < 1.5 else -1,
                    track,
                    tv.over_track(follow.remember(track, "points", tv.point_features(p[group == g]))),
                    tv.over_track(follow.remember(track, "doppler", tv.doppler_features(patch, SPEED_STEP))),
                )
            )
    label, track, points, doppler = (np.array(c) for c in zip(*rows))
    return dict(label=label, track=track, points=points, doppler=doppler)


def table(folders, workers: int = 2) -> dict:
    """:func:`looks` of several recordings in one table; ``recording`` is the folder's name."""
    folders = sorted(folders, key=lambda f: Path(f).name)
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(looks, folders))
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("label", "points", "doppler")}
    out["recording"] = np.repeat([Path(f).name for f in folders], [len(p["label"]) for p in parts])
    out["track"] = np.concatenate([p["track"] + 10**6 * i for i, p in enumerate(parts)])
    return out


def held_out_scores(t: dict, group, seeds: int = 2) -> dict:
    """Scores per look and :data:`VIEWS`, by classifiers that never saw the look's group (its day, say)."""
    out = {v: np.zeros((len(t["label"]), len(CLASSES))) for v in VIEWS}
    group = np.asarray(group)
    for g in np.unique(group):
        k, o = (group != g) & (t["label"] >= 0), group == g
        c = tv.TwoViewClassifier(CLASSES, seeds)
        c.fit(t["points"][k], t["doppler"][k], t["label"][k], t["recording"][k])
        out[VIEWS[0]][o] = c.scores(t["points"][o])
        out[VIEWS[1]][o] = c.scores(None, t["doppler"][o])
        out[VIEWS[2]][o] = c.scores(t["points"][o], t["doppler"][o])
    return out


def rates(scores, t: dict, looks_kept: int = 10, fewest: int = 20) -> dict:
    """Share of looks named right, per class and recording (with at least ``fewest`` looks), scores averaged along the
    track over the last ``looks_kept`` looks."""
    named, past = np.zeros(len(scores), int), {}
    for i, track in enumerate(t["track"]):
        kept = past.setdefault(track, [])
        kept.append(scores[i])
        del kept[:-looks_kept]
        named[i] = np.mean(kept, 0).argmax()
    out = {}
    for c, name in enumerate(CLASSES):
        k = t["label"] == c
        recs = [r for r in np.unique(t["recording"][k]) if (k & (t["recording"] == r)).sum() >= fewest]
        out[name] = {str(r): float((named[k & (t["recording"] == r)] == c).mean()) for r in recs}
    return out


def average(r: dict) -> float:
    """Mean over recordings, then over classes: one third is what guessing gives."""
    return float(np.mean([np.mean(list(v.values())) for v in r.values()]))


def gain(a: dict, b: dict, draws: int = 5000, seed: int = 0):
    """``average(b) - average(a)`` and its 95 % interval, drawing recordings (the same ones for both)."""
    rng = np.random.default_rng(seed)
    d = [np.array([b[c][r] - a[c][r] for r in a[c]]) for c in a]
    boot = [np.mean([rng.choice(x, len(x)).mean() for x in d]) for _ in range(draws)]
    return float(np.mean([x.mean() for x in d])), [float(v) for v in np.percentile(boot, [2.5, 97.5])]
