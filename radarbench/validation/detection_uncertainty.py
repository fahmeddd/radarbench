"""Are the per-detection error bars honest? TI AWR1843 detections against camera truth.

What this checks, and why (docs/validation.md, section 13; bar in ``tests/evidence/detection_uncertainty/bar.json``)
--------------------------------------------------------------------------------------------------------
Every detection carries error bars (``range_std``, ``velocity_std``, ``angle_std_deg``): the chain's own
estimate of how far off its range, Doppler and azimuth may be. A tracker uses them as its measurement noise,
so they must be honest. If they are, the *normalised error* ``z = error / error bar`` behaves like a standard
normal number: its RMS is 1 and about 95 % of values lie within +-2.

The samples are section 12's (:mod:`radarbench.validation.filters_real`): in each frame of each
single-object segment, the strongest detection within +-1 m and +-8 deg of the camera truth. The error is
against that truth as it is (the camera has its own error; it is not subtracted).

Only the error bars depend on ``PipelineSettings.uncertainty_model``; the detections themselves do not. So
:func:`samples` keeps each detection's per-peak values (``uncertainty_model="crb"``) and
:func:`calibration` widens them with any floors, exactly as the pipeline does
(:func:`radarbench.pipeline.with_floor`).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import filters_real as fr
from . import raw_adc_awr1843 as gao
from .angle_real import cluster_ci

QUANTITIES = {
    "range": ("e_range", "s_range"),
    "velocity": ("e_velocity", "s_velocity"),
    "angle": ("e_angle", "s_angle"),
}
BAR_RMS = (0.7, 1.5)
BAR_WITHIN_2 = (0.90, 0.99)


def pipeline_detections(seq: str, settings=None) -> dict:
    """``{radar frame: detections}`` for the frames the recording's single-object segments need, with the
    given ``PipelineSettings`` (cached with ``RADARBENCH_CACHE_DIR``)."""
    path = fr.find_sequence(seq)
    segs = fr.segments(gao.read_labels(path))
    off = gao.CONVENTIONS["frame_offset"]
    need = {k + off for s in segs for k in s["frames"]}
    files = [
        f for f in sorted(Path(path, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem)) if int(f.stem) in need
    ]
    return dict(gao._pipeline_detections(files, settings))


def samples(seq_names, settings=None) -> list[dict]:
    """One dict per measured frame: the object, the errors against the camera (range m, radial velocity
    m/s or NaN when the object is not moving radially, azimuth deg) and the detection's error bars.
    ``settings`` defaults to ``PipelineSettings(uncertainty_model="crb")`` (the per-peak values)."""
    import radarbench as rb

    settings = rb.PipelineSettings(uncertainty_model="crb") if settings is None else settings
    vmax = 0.95 * gao.waveform().max_velocity
    out = []
    for seq in seq_names:
        path = fr.find_sequence(seq)
        if path is None:
            continue
        labels = gao.read_labels(path)
        segs = fr.segments(labels)
        if not segs:
            continue
        cls = {uid: gao.CLASSES.get(c, str(c)) for objs in labels.values() for uid, c, _px, _py in objs}
        dets = pipeline_detections(seq, settings)
        for seg in segs:
            for k, d in zip(seg["frames"], fr.measurements(seg, dets)):
                if d is None:
                    continue
                _x, _y, r, az, rr, _vx, _vy = seg["truth"][k]
                moving = bool(np.isfinite(rr) and 0.5 < abs(rr) < vmax)
                out.append(
                    {
                        "seq": seq,
                        "obj": f"{seq}/{seg['uid']}",
                        "cls": cls.get(seg["uid"], "?"),
                        "frame": k,
                        "e_range": d.range - r,
                        "e_velocity": (d.velocity - rr) if moving else float("nan"),
                        "e_angle": d.angle_deg - az,
                        "s_range": d.range_std,
                        "s_velocity": d.velocity_std,
                        "s_angle": d.angle_std_deg,
                        "t_range": r,
                        "t_velocity": rr if moving else float("nan"),
                        "t_angle": az,
                    }
                )
    return out


def _arrays(smp, quantity, floor):
    e_key, s_key = QUANTITIES[quantity]
    from radarbench.pipeline import with_floor

    e = np.array([s[e_key] for s in smp], float)
    sd = np.array([np.nan if s[s_key] is None else with_floor(s[s_key], floor) for s in smp], float)
    obj = np.array([s["obj"] for s in smp])
    ok = np.isfinite(e) & np.isfinite(sd) & (sd > 0)
    return e[ok], sd[ok], obj[ok]


def _rms(z):
    return float(np.sqrt(np.mean(np.square(z))))


def by_class(smp, floors: dict | None = None, seed: int = 0) -> dict:
    """:func:`calibration` per object class (person, cyclist, car, ...)."""
    out = {}
    for c in sorted({s["cls"] for s in smp}):
        out[c] = calibration([s for s in smp if s["cls"] == c], floors, seed)
    return out


def calibration(smp, floors: dict | None = None, seed: int = 0) -> dict:
    """Per quantity: RMS of ``z`` with a 95 % cluster-bootstrap interval over objects, the fraction within
    +-2 error bars (and its interval), the de-biased RMS (each object's median error removed), the median
    error bar, and counts. ``floors``: ``{"range": m, "velocity": m/s, "angle": deg}``; missing or None =
    no floor (the per-peak values alone)."""
    floors = floors or {}
    out = {}
    for q in QUANTITIES:
        e, sd, obj = _arrays(smp, q, floors.get(q) or 0.0)
        if not len(e):
            out[q] = None
            continue
        z = e / sd
        med = {o: float(np.median(e[obj == o])) for o in np.unique(obj)}
        zd = (e - np.array([med[o] for o in obj])) / sd
        out[q] = {
            "n": int(len(z)),
            "objects": int(len(set(obj))),
            "rms": _rms(z),
            "rms_ci": cluster_ci(z, obj, stat=_rms, seed=seed),
            "within_2": float(np.mean(np.abs(z) <= 2)),
            "within_2_ci": cluster_ci(z, obj, stat=lambda v: float(np.mean(np.abs(v) <= 2)), seed=seed),
            "rms_debiased": _rms(zd),
            "median_std": float(np.median(sd)),
            "median_abs_error": float(np.median(np.abs(e))),
            "rms_error": _rms(e),
        }
    return out


def chance(smp, floors: dict | None = None) -> dict:
    """Chance reference: RMS of z when each detection is compared with the truth of the sample half a
    recording away (same detection, same error bar). How far from 1 a meaningless pairing lands."""
    floors = floors or {}
    from radarbench.pipeline import with_floor

    by_seq: dict = {}
    for s in smp:
        by_seq.setdefault(s["seq"], []).append(s)
    out = {}
    for q, (e_key, s_key) in QUANTITIES.items():
        t_key = "t_" + q
        zs = []
        for ss in by_seq.values():
            ss = sorted(ss, key=lambda s: (s["frame"], s["obj"]))
            n = len(ss)
            for i, s in enumerate(ss):
                o = ss[(i + n // 2) % n]
                if s[s_key] is None or not (np.isfinite(s[e_key]) and np.isfinite(o[t_key])):
                    continue
                value = s[e_key] + s[t_key]
                zs.append((value - o[t_key]) / with_floor(s[s_key], floors.get(q) or 0.0))
        out[q] = {"rms": _rms(np.array(zs)), "within_2": float(np.mean(np.abs(zs) <= 2))} if zs else None
    return out


def passes(cal: dict) -> dict:
    """The bar (``tests/evidence/detection_uncertainty/bar.json``, section 1) for range and velocity."""
    res = {}
    for q in ("range", "velocity"):
        c = cal[q]
        res[q] = bool(BAR_RMS[0] <= c["rms"] <= BAR_RMS[1] and BAR_WITHIN_2[0] <= c["within_2"] <= BAR_WITHIN_2[1])
    res["all"] = all(res.values())
    return res


def tuned_floors(smp) -> dict:
    """The floor per quantity that makes the RMS of z exactly 1 on ``smp`` (bar section 2: on the tuning
    recordings only), and that value rounded up to two significant figures."""
    from scipy.optimize import brentq

    out = {}
    for q in QUANTITIES:
        e, sd, _ = _arrays(smp, q, 0.0)
        if _rms(e / sd) <= 1.0:  # already honest (or pessimistic) without a floor
            out[q] = {"exact": 0.0, "rounded_up": 0.0}
            continue
        f = brentq(lambda f, e=e, sd=sd: _rms(e / np.sqrt(sd**2 + f**2)) - 1.0, 0.0, 1e3)
        p = 10 ** (math.floor(math.log10(f)) - 1)
        out[q] = {"exact": float(f), "rounded_up": float(round(math.ceil(f / p - 1e-9) * p, 12))}
    return out
