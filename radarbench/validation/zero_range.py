"""Scoring for the false points in range bin 0 ("0 m") on the TI AWR1843 recordings.

Docs: docs/validation.md, section 16. Bar: ``tests/evidence/zero_range/bar.json``.

First principles
----------------
In an FMCW radar range is the frequency of a tone, so anything that does *not* oscillate during a chirp lands at
0 m: a constant offset in a receiver, or noise that is slow compared with the chirp. An offset that stays the same
over the whole frame has zero speed and the clutter notch removes it. One that wanders from chirp to chirp does not: it
spreads over the slow speeds of range bin 0 and stands above the quieter bins next to it, so the detector reports it.

Two ways to deal with it are compared (:data:`CANDIDATES`): subtract every chirp's own mean
before the range FFT, which takes the offset out of the data, and report nothing closer than half a range bin,
which leaves it there and drops its points. ``mean+half_bin`` is ``PipelineSettings(chirp_offset="mean")``.
A third, each chirp's straight line, missed the bar and is not offered; its scores are kept in
``tests/evidence/zero_range/results.json``.

Recordings: :func:`run` (points and tracks per frame), :func:`point_scores`, :func:`kept`, :func:`objects_lost`,
:func:`track_scores`. Simulation: :func:`close_targets`, :func:`noise_rates`. Cause: :func:`receiver_correlation`.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import filters_real as fr
from . import point_cloud_chain as pc
from . import raw_adc_awr1843 as gao
from .tracking_scores import bootstrap_median, bootstrap_ratio

CANDIDATES = ("base", "mean", "half_bin", "mean+half_bin")
TRACK_NOISE = {"sigma_a": 2.0, "range_std": 0.1, "angle_std_deg": 1.0, "velocity_std": 0.1}


def settings(name: str, wf=None, **kw):
    """``PipelineSettings`` of a candidate (``base`` = today's defaults), with ``kw`` on top."""
    from ..pipeline import PipelineSettings

    wf = gao.waveform() if wf is None else wf
    for part in name.split("+"):
        if part == "mean":
            kw["chirp_offset"] = part
            kw.setdefault("min_range", 0.0)  # on its own: without the half-bin limit that comes with it
        elif part == "half_bin":
            kw["min_range"] = 0.5 * wf.range_resolution
        elif part != "base":
            raise ValueError(f"unknown candidate {name!r}")
    return PipelineSettings(**kw)


# ------------------------------------------------------------------------------------------- recordings


def run(seq: str, names=CANDIDATES, max_frames: int | None = None) -> dict:
    """``{"seq", "labels", name: {radar frame: detections}, name + "/grouped": ...}`` for a whole recording."""
    from ..detection import cluster_detections

    path = fr.find_sequence(seq)
    files = sorted(Path(path, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))[:max_frames]
    out = {"seq": seq, "labels": gao.read_labels(path)}
    for n in names:
        out[n] = dict(gao._pipeline_detections(files, settings(n)))
        out[n + "/grouped"] = {k: cluster_detections(d, uncertainty="spread") for k, d in out[n].items()}
    return out


def _frames(r: dict, names) -> dict:
    """A recording in the layout of :func:`point_cloud_chain.collect` (single-object segments)."""
    labels, off, xs = r["labels"], gao.CONVENTIONS["frame_offset"], gao.CONVENTIONS["x_sign"]
    cls = {uid: gao.CLASSES.get(c, str(c)) for objs in labels.values() for uid, c, _x, _y in objs}
    rows: dict = {}
    out = []
    for s in fr.segments(labels):
        for k in s["frames"]:
            if any(k + off not in r[n] for n in names):
                continue
            if k not in rows:
                rows[k] = {n: pc.rows_from_detections(r[n][k + off]) for n in names}
            t = s["truth"][k]
            out.append(
                {
                    "seq": r["seq"],
                    "frame": k,
                    "obj": f"{r['seq']}/{s['uid']}",
                    "cls": cls.get(s["uid"], "?"),
                    "range": t[2],
                    "az": t[3],
                    "rate": t[4],
                    "rows": rows[k],
                    "all": [
                        (math.hypot(px, py), math.degrees(math.atan2(xs * px, py))) for _u, _c, px, py in labels[k]
                    ],
                }
            )
    return {"seq": r["seq"], "frames": sorted(out, key=lambda f: f["frame"])}


def _per_frame(collected):
    """Each frame's rows once (a frame may hold two single-object segments)."""
    for c in collected:
        yield from {f["frame"]: f["rows"] for f in c["frames"]}.values()


def point_scores(runs: list, names, n_boot: int = 2000) -> dict:
    """The scores of :mod:`point_cloud_chain` per candidate, before and after grouping, and each candidate minus ``base``.

    Adds points per frame in range bin 0, bin 1, the last bin and between (mean over frames; labelled objects included)."""
    every = [n + s for n in names for s in ("", "/grouped")]
    col = [_frames(r, every) for r in runs]
    col = [c for c in col if c["frames"]]
    table = pc.hit_table(col, every)
    out = {
        "score": pc.score(table, every, n_boot=n_boot),
        "minus_base": {n: pc.difference(table, n, "base", n_boot=n_boot) for n in names if n != "base"},
        "points": {},
        "object_found": {},
    }
    dr, last = gao.waveform().range_axis(None)[1], gao.waveform().raw_shape[2] - 1
    for n in every:
        b = []
        for rows in _per_frame(col):
            q = np.round(rows[n][:, 0] / dr)
            b.append([(q <= 0).sum(), (q == 1).sum(), ((q > 1) & (q < last)).sum(), (q >= last).sum()])
        out["points"][n] = dict(zip(("bin_0", "bin_1", "between", "last_bin"), np.mean(b, axis=0).tolist()))
    for n in names:
        out["object_found"][n] = {o: float(np.mean(table[n][table["obj"] == o, 0])) for o in np.unique(table["obj"])}
    return out


def kept(runs: list, name: str, base: str = "base", cap: int = 64) -> dict:
    """Of ``base``'s points in range bins 2 to 126, the share that ``name`` still reports (within half a bin in range
    and speed, 1/32 in u); the same with the last bin included; and, for bins 12 to 116 on frames where neither
    reaches the detection cap, the shares equal to 1e-3 and to 1e-6 (m, m/s). CFAR rings reach 10 bins, so what is
    done to bins 0, 1 and 127 cannot touch those."""
    wf = gao.waveform()
    dr, last = wf.range_axis(None)[1], wf.raw_shape[2] - 1
    t = np.zeros((2, 2), int)  # [bins 2 to 126, bins 2 to 127] x [base's points, still there]
    far = np.zeros(3, int)  # points, equal to 1e-3, equal to 1e-6
    for c in (_frames(r, (base, name)) for r in runs):
        for rows in _per_frame([c]):
            a, b = rows[base], rows[name]
            if not len(a):
                continue
            bins = np.round(a[:, 0] / dr)
            hit = pc.partners(a, b, wf, tol=-0.5)  # half the usual limits
            for i, m in enumerate(((bins >= 2) & (bins < last), bins >= 2)):
                t[i] += int(m.sum()), int(hit[m].sum())
            m = (bins >= 12) & (bins <= 116)
            if max(len(a), len(b)) < cap and m.any():
                d = np.abs(a[m][:, None, :2] - b[None, :, :2]).max(-1).min(1) if len(b) else np.full(m.sum(), np.inf)
                far += m.sum(), (d < 1e-3).sum(), (d < 1e-6).sum()
    return {
        "base_points": int(t[0, 0]),
        "kept": t[0, 1] / max(t[0, 0], 1),
        "kept_with_last_bin": t[1, 1] / max(t[1, 0], 1),
        "far_points": int(far[0]),
        "far_equal_1e-3": far[1] / max(far[0], 1),
        "far_equal_1e-6": far[2] / max(far[0], 1),
    }


def last_bin_ratio(seq: str, n_frames: int = 15) -> dict:
    """Are the points in the last range bin real echoes at 28.3 m, or bin 0's residue seen from the other side?

    An FFT is circular: the bin before bin 0 is the last one. A Hann window spreads a tone over its own bin and the
    two beside it with weights 1, -1/2, -1/2. So an offset (bin 0) gives a ratio X_last / X_0 of -1/2, and an echo in
    the last bin gives -2. Returns the median ratio over the default chain's points there and their number per frame."""
    from ..pipeline import RadarPipeline

    pipe = RadarPipeline(gao.waveform(), settings("base"))
    files = sorted(Path(fr.find_sequence(seq), "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))
    files = files[20 :: max(1, len(files) // n_frames)][:n_frames]
    q = []
    for f in files:
        res = pipe.process(gao.read_frame(f))
        for d in res.detections:
            if d.range_bin == len(res.range_axis) - 1:
                x0, x1 = res.rd_cube[:, d.doppler_bin, 0], res.rd_cube[:, d.doppler_bin, -1]
                q.append((np.vdot(x0, x1) / np.vdot(x0, x0)).real)
    return {"points_per_frame": len(q) / len(files), "ratio": float(np.median(q)) if q else float("nan")}


def objects_lost(runs: list, names) -> dict:
    """Found share over *all* labelled object-frames, and objects ``base`` finds in 10 or more frames but a
    candidate never does."""
    off, xs = gao.CONVENTIONS["frame_offset"], gao.CONVENTIONS["x_sign"]
    hits: dict = {n: {} for n in names}
    for r in runs:
        az = {
            n: {k: np.array([(d.range, d.angle_deg) for d in ds]).reshape(-1, 2) for k, ds in r[n].items()}
            for n in names
        }
        for k, objs in r["labels"].items():
            for uid, _c, px, py in objs:
                rg, a = math.hypot(px, py), math.degrees(math.atan2(xs * px, py))
                for n in names:
                    d = az[n].get(k + off)
                    if d is not None:
                        hits[n].setdefault((r["seq"], uid), []).append(
                            bool(((np.abs(d[:, 0] - rg) < pc.GATE_R) & (np.abs(d[:, 1] - a) < pc.GATE_A)).any())
                        )
    return {
        n: {
            "object_frames": sum(map(len, h.values())),
            "objects": len(h),
            "found": float(np.mean(np.concatenate(list(h.values())))),
            "lost": [list(o) for o, v in h.items() if sum(hits["base"][o]) >= 10 and not any(v)],
        }
        for n, h in hits.items()
    }


def _tracker(kind: str):
    if kind == "gnn":
        from .tracking_scores import gnn_factory

        return gnn_factory("ti")()
    from ..tracking import Tracker

    return Tracker(**{**TRACK_NOISE, **gao.ROBUST_TRACKER})


JITTER_DEG = 2e-5


def track_jitter(runs: list, name: str, kind: str, seeds=range(5)) -> dict:
    """:func:`track_scores` (values only) repeated with :data:`JITTER_DEG` of random angle jitter: a tracker's
    yes-or-no choices can turn on a rounding-size change, so only a difference larger than this spread is an effect."""
    rows = [track_scores(runs, name, kind, n_boot=1, jitter_seed=s) for s in seeds]
    return {q: [r[q][0] for r in rows] for q in ("coverage", "off_object", "off_object_within_1m", "velocity_error")}


def track_scores(runs: list, name: str, kind: str, n_boot: int = 2000, jitter_seed: int | None = None) -> dict:
    """A tracker on a candidate's grouped detections: coverage of the labelled objects the detector saw (gate 1.5 m,
    10 deg), confirmed tracks per frame more than 2 m from every labelled object, those within 1 m of the radar, and
    the radial velocity error of the nearest track. Intervals over objects (coverage, velocity) and recordings'
    one-second blocks (tracks)."""
    off, xs = gao.CONVENTIONS["frame_offset"], gao.CONVENTIONS["x_sign"]
    vmax = 0.95 * gao.waveform().max_velocity
    cov: dict = {}
    blocks: dict = {}
    err, unit = [], []
    for r in runs:
        trk = _tracker(kind)
        dets = r[name + "/grouped"]
        if jitter_seed is not None:
            rng = np.random.default_rng(jitter_seed)
            dets = {
                k: [replace(d, angle_deg=d.angle_deg + JITTER_DEG * rng.normal()) for d in ds] for k, ds in dets.items()
            }
        path: dict = {}
        for k, objs in r["labels"].items():
            for uid, _c, px, py in objs:
                path.setdefault(uid, {})[k] = (xs * px, py, math.hypot(px, py))
        for f in sorted(dets):
            tr = np.array(
                [
                    (t.range, t.angle_deg, t.radial_velocity, t.state[0], t.state[1])
                    for t in trk.update(dets[f], f / gao.FPS)
                ]
            ).reshape(-1, 5)
            k = f - off
            if k not in r["labels"]:
                continue
            det = np.array([(d.range, d.angle_deg) for d in dets[f]]).reshape(-1, 2)
            free = np.ones(len(tr), bool)
            for uid, _c, _px, _py in r["labels"][k]:
                x, y, rg = path[uid][k]
                a = math.degrees(math.atan2(x, y))

                def near(q, rg=rg, a=a):
                    return (np.abs(q[:, 0] - rg) < 1.5) & (np.abs(q[:, 1] - a) < 10.0)

                g = near(tr)
                dist = np.hypot(tr[:, 3] - x, tr[:, 4] - y)
                free &= dist > 2.0
                if near(det).any():
                    c = cov.setdefault((r["seq"], uid), [0, 0])
                    c[0] += int(g.any())
                    c[1] += 1
                rate = fr._slope(path[uid], k, 2)
                if g.any() and np.isfinite(rate) and 0.5 < abs(rate) < vmax:
                    err.append(abs(tr[g][np.argmin(dist[g]), 2] - rate))
                    unit.append((r["seq"], uid))
            b = blocks.setdefault((r["seq"], f // 30), [0, 0, 0])
            b[0] += int(free.sum())
            b[1] += int((free & (tr[:, 0] < 1.0)).sum())
            b[2] += 1
    c, b = np.array(list(cov.values())), np.array(list(blocks.values()))
    return {
        "frames": int(b[:, 2].sum()),
        "objects": len(c),
        "coverage": bootstrap_ratio(c[:, 0], c[:, 1], n_boot),
        "off_object": bootstrap_ratio(b[:, 0], b[:, 2], n_boot),
        "off_object_within_1m": bootstrap_ratio(b[:, 1], b[:, 2], n_boot),
        "velocity_error": bootstrap_median(err, unit, n_boot),
        "velocity_frames": len(err),
    }


def receiver_correlation(seq: str, n_frames: int = 25, speeds=(0.15, 0.7)) -> dict:
    """What the slow part of range bin 0 has in common between channels.

    A TDM-MIMO radar listens with the same receivers during both transmitters' turns. Noise made *in a receiver*
    is alike in both turns of that receiver and unrelated between receivers. A disturbance on the transmitted or
    leaked signal would follow the transmitter, and its size would follow the size of the leak in each channel.
    Returns the largest-to-smallest ratio over channels of the steady offset and of the fluctuation (amplitudes),
    and the correlation of the fluctuation (median over pairs): same receiver, and different receivers.
    """
    from ..processing import doppler_process, get_window, remove_static_clutter

    wf = gao.waveform()
    files = sorted(Path(fr.find_sequence(seq), "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))
    va = np.abs(wf.velocity_axis(None))
    rows = (va > speeds[0]) & (va < speeds[1])
    cov, steady = np.zeros((8, 8), complex), np.zeros(8)
    for f in files[20 :: max(1, len(files) // n_frames)][:n_frames]:
        q = wf.to_virtual(gao.read_frame(f)).mean(-1)  # one mean per channel and chirp
        steady += np.abs(q.mean(-1))
        w = get_window("hann", q.shape[1])
        y = doppler_process(remove_static_clutter(q[:, :, None], -2, w), "hann")[:, rows, 0]
        cov += y @ y.conj().T
    size = np.sqrt(np.real(np.diag(cov)))
    c = np.abs(cov / np.outer(size, size))
    i, j = np.triu_indices(8, 1)
    same = (i % 4) == (j % 4)
    return {
        "steady_ratio": float(steady.max() / steady.min()),
        "fluctuation_ratio": float(size.max() / size.min()),
        "same_receiver": float(np.median(c[i, j][same])),
        "different_receiver": float(np.median(c[i, j][~same])),
    }


# ------------------------------------------------------------------------------------------- simulation


def _cell_gain_db(wf) -> float:
    """SNR gain (dB) from one raw sample to one range-Doppler cell, windows included."""
    from ..processing import get_window, window_loss

    n_s, n_d = wf.raw_shape[2], wf.n_pulses
    return 10 * math.log10(n_s * n_d / window_loss(get_window("hann", n_s)) / window_loss(get_window("hann", n_d)))


#: Excess noise power in range bin 0 over bins 2 to 5, times the speed (m/s), on the tuning recordings: 2.2 to 2.8 from
#: 0.13 to 5 m/s. Power that falls roughly as one over the frequency is what flicker noise in amplifiers and mixers looks like.
FLICKER_MPS = 2.3


def slow_noise(wf, rng, flicker: float = FLICKER_MPS) -> np.ndarray:
    """Slow receiver noise like the recordings': one offset per receiver and chirp, with a 1/f spectrum.

    In range bin 0 of the processed map its power is ``flicker / |v|`` times the white noise's. A Hann window turns an
    offset c into ``(2 N / 3) |c|^2`` over white noise of power 1 (N samples), and each of the ``n_tx`` channels
    sees only every ``n_tx``-th chirp, which leaves ``1 / n_tx`` of a slow signal's power per bin."""
    b = getattr(wf, "base", wf)
    n = b.n_chirps
    v = np.maximum(np.abs(np.fft.fftfreq(n, b.pri)) * wf.wavelength / 2, 0.5 * wf.velocity_resolution)
    amp = np.sqrt(1.5 * getattr(wf, "n_tx", 1) * flicker / v / b.n_samples)
    white = (rng.normal(size=(b.n_rx, n)) + 1j * rng.normal(size=(b.n_rx, n))) / math.sqrt(2)
    offs = np.fft.ifft(np.fft.fft(white, axis=1) * amp, axis=1)[:, :, None]
    return np.broadcast_to(offs if b.complex_adc else np.real(offs) * math.sqrt(2), wf.raw_shape)


def close_targets(
    names, ranges, speeds, snrs, wf=None, n_runs: int = 200, seed: int = 0, residue: bool = False
) -> list:
    """One point target near the radar in receiver noise: how often each candidate finds it (a detection within 1
    range bin and 1 Doppler bin of the mid-frame truth) and the median |error| in range (m) and speed (m/s).

    Still targets are run without the clutter notch, which deletes them at every range by design. All candidates
    see the same raw samples."""
    from ..pipeline import RadarPipeline
    from ..simulate import Target, simulate_frame

    wf = gao.waveform() if wf is None else wf
    gain, dr, dv = _cell_gain_db(wf), wf.range_resolution, wf.velocity_resolution
    t_mid = 0.5 * wf.n_pulses * wf.pri
    pipes = {s: {n: RadarPipeline(wf, settings(n, wf, static_clutter_removal=s)) for n in names} for s in (True, False)}
    out = []
    for r0 in ranges:
        for v in speeds:
            for snr in snrs:
                rng = np.random.default_rng([seed, int(1000 * r0), int(1000 * v) % 2**31, int(10 * snr)])
                got: dict = {n: [] for n in names}
                for _ in range(n_runs):
                    raw = simulate_frame(
                        wf,
                        [
                            Target(
                                r0 - v * t_mid + rng.uniform(-1, 1) * wf.wavelength,
                                v,
                                float(rng.uniform(-40, 40)),
                                snr_db=snr - gain,
                            )
                        ],
                        rng=rng,
                    )
                    if residue:
                        raw = raw + slow_noise(wf, rng)
                    for n in names:
                        near = [
                            (abs(d.range - r0), abs(d.velocity - v), d.power)
                            for d in pipes[v != 0][n].process(raw).detections
                            if abs(d.range - r0) <= dr and abs(d.velocity - v) <= dv
                        ]
                        got[n].append(max(near, key=lambda q: q[2])[:2] if near else (np.nan, np.nan))
                row = {"range": r0, "speed": v, "snr_db": snr}
                for n in names:
                    e = np.array(got[n])
                    ok = np.isfinite(e[:, 0])
                    row[n] = {
                        "found": float(ok.mean()),
                        "range_error": float(np.median(e[ok, 0])) if ok.any() else None,
                        "velocity_error": float(np.median(e[ok, 1])) if ok.any() else None,
                    }
                out.append(row)
    return out


BIN_GROUPS = {"bin 0": (0, 1), "bin 1": (1, 2), "bins 2-11": (2, 12), "bins 12+": (12, 10**6)}


def noise_rates(names, wf=None, n_frames: int = 200, seed: int = 0, pfa: float = 1e-4, residue: bool = False) -> dict:
    """Receiver noise only: false-alarm rate per cell (before peak grouping) in groups of range bins at a design rate
    ``pfa``, and points per frame at default settings. Doppler rows emptied by the notch are left out."""
    from ..pipeline import RadarPipeline
    from ..simulate import simulate_frame

    wf = gao.waveform() if wf is None else wf
    rng = np.random.default_rng(seed)
    loose = {n: RadarPipeline(wf, settings(n, wf, pfa=pfa)) for n in names}
    plain = {n: RadarPipeline(wf, settings(n, wf)) for n in names}
    alarms = {n: {g: 0 for g in BIN_GROUPS} for n in names}
    cells = {g: 0 for g in BIN_GROUPS}
    points = {n: 0 for n in names}
    for _ in range(n_frames):
        raw = simulate_frame(wf, [], rng=rng)
        if residue:
            raw = raw + slow_noise(wf, rng)
        for i, n in enumerate(names):
            points[n] += len(plain[n].process(raw).detections)
            f = loose[n].process(raw)
            hot = f.power > f.threshold
            rows = ~f.extras["notch_bins"]
            for g, (a, b) in BIN_GROUPS.items():
                h = hot[rows, a:b]
                alarms[n][g] += int(h.sum())
                cells[g] += h.size if i == 0 else 0
    return {
        n: {
            "rate": {g: alarms[n][g] / cells[g] for g in BIN_GROUPS},
            "alarms": alarms[n],
            "points_per_frame": points[n] / n_frames,
        }
        for n in names
    } | {"cells": cells}


def real_adc_waveform():
    """The same radar with a real (not I/Q) ADC, for the simulation."""
    wf = gao.waveform()
    return replace(wf, base=replace(wf.base, complex_adc=False))
