"""Single-target filters on real radar data: TI AWR1843 single objects with camera truth.

This is the real-data part of ``tests/evidence/filters_filterpy/bar.json`` (docs/validation.md, section 12).
It asks only how well each *filter* turns a sequence of detections of one object into position and
velocity, so association is taken out of the question:

* **Segments** (:func:`segments`, labels only): runs of at least 30 label frames in which one labelled
  object moves (faster than 0.3 m/s) with no other labelled object within 1.5 m and 25 deg
  (``two_target_angle.isolated_objects``).
* **Measurements**: in each frame the highest-SNR detection of the standard pipeline within range
  +-1.0 m and azimuth +-8 deg of the camera truth (the gate of ``raw_adc_awr1843.score``); none: the
  filter only predicts. Every filter gets the same sequence; the truth is used for nothing else.
* **Filters** (:data:`FILTERS`): RadarBench's own (the Tracker's filter steps, settings as the TI runs)
  and the FilterPy port (:mod:`radarbench.filters_filterpy`), all with the same process noise
  (``tracking._cv_q``), measurement noise (``Tracker._r``) and start (``Tracker._new_track``), so only
  the algorithm differs.
* **Scores** (:func:`score`): position error, radial velocity error against the labelled range rate,
  2-D velocity error against the camera's velocity (slope of the labelled positions over +-7 frames),
  each a median with a 95 % cluster-bootstrap interval over objects, and a chance level.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from radarbench import filters_filterpy as port
from radarbench import tracking as trk

from . import raw_adc_awr1843 as gao
from . import two_target_angle as tta
from .angle_real import cluster_ci
from .filters_ports import ct_F, ct_fx, cv_F, model_Q, radar_hx, radar_residual

DT = 1.0 / gao.FPS
MIN_SEGMENT = 30  # label frames (1 s)
SETTLE = 9  # frames skipped at the start of a segment (scoring from the 10th frame)
GATE_R, GATE_A = 1.0, 8.0
SETTINGS = {
    "sigma_a": 2.0,
    "range_std": 0.1,
    "angle_std_deg": 1.0,
    "velocity_std": 0.1,
    "turn_rate_std": 0.2,
    "cross_velocity_std": 15.0,
    "p_stay": 0.95,
}
UKF_POINTS = (1.0, 2.0, 0.0)  # alpha, beta, kappa

DEVELOPMENT = (
    "2019_04_09_bms1000",
    "2019_04_09_cms1000",
    "2019_04_09_pms1000",
    "2019_04_09_pms2000",
    "2019_05_09_mlms003",
    "2019_05_29_pbms007",
)
HELD_OUT = (
    "2019_05_09_bm1s007",
    "2019_04_30_mlms001",
    "2019_05_09_pbms004",
    "2019_04_30_mlms000",
    "2019_04_30_pcms001",
    "2019_05_29_cm1s014",
    "2019_04_30_cm1s000",
)
FINAL_EXAM = (
    "2019_04_09_pms3000",
    "2019_05_29_mlms006",
    "2019_05_09_pcms002",
    "2019_04_30_pbms002",
    "2019_05_29_bcms000",
    "2019_05_29_pcms005",
    "2019_05_09_cm1s003",
)
DEFAULT = "radarbench_ekf"
CANDIDATES = ("filterpy_ekf", "filterpy_ukf", "filterpy_imm")
REPORTED = ("radarbench_ekf_plain", "radarbench_imm", "radarbench_adaptive")
FILTERS = (DEFAULT, *CANDIDATES, *REPORTED)


def find_sequence(name: str, root=None) -> Path | None:
    """The folder of recording ``name`` under ``RADARBENCH_DATA_DIR`` (gao_rawadc, gao_exam, gao_exam2, gao_exam3)."""
    import os

    root = Path(root or os.environ.get("RADARBENCH_DATA_DIR", ""))
    for sub in ("gao_rawadc", "gao_exam", "gao_exam2", "gao_exam3"):
        p = root / sub / "Automotive" / name
        if (p / "radar_raw_frame").is_dir() and (p / "text_labels").is_dir():
            return p
    return None


# ---------------------------------------------------------------------------------------- truth, segments


def _slope(track: dict, k: int, idx: int, half: int = gao.RANGE_RATE_HALF_WINDOW) -> float:
    f = [kk for kk in range(k - half, k + half + 1) if kk in track]
    if len(f) < half + 1:
        return float("nan")
    return float(np.polyfit(np.array(f) / gao.FPS, [track[kk][idx] for kk in f], 1)[0])


def segments(labels: dict) -> list[dict]:
    """Single-object segments of a recording (labels only): ``{"uid", "frames", "truth"}`` with truth per
    label frame ``(x, y, range, azimuth deg, range rate, vx, vy)`` in RadarBench's convention."""
    xs = gao.CONVENTIONS["x_sign"]
    pos = defaultdict(dict)
    for k, objs in labels.items():
        for uid, _c, px, py in objs:
            x, y = xs * px, py
            pos[uid][k] = (x, y, math.hypot(x, y))
    iso = defaultdict(list)
    for o in tta.isolated_objects(labels, step=1):
        iso[o["uid"]].append(o["frame"])
    out = []
    for uid, fr in sorted(iso.items()):
        fr = sorted(fr)
        runs, cur = [], [fr[0]]
        for k in fr[1:]:
            if k == cur[-1] + 1:
                cur.append(k)
            else:
                runs.append(cur)
                cur = [k]
        runs.append(cur)
        for run in runs:
            if len(run) < MIN_SEGMENT:
                continue
            truth = {}
            for k in run:
                x, y, r = pos[uid][k]
                truth[k] = (
                    x,
                    y,
                    r,
                    math.degrees(math.atan2(x, y)),
                    _slope(pos[uid], k, 2),
                    _slope(pos[uid], k, 0),
                    _slope(pos[uid], k, 1),
                )
            out.append({"uid": uid, "frames": run, "truth": truth})
    return out


def measurements(seg: dict, dets: dict, fixed_noise: bool = False) -> list:
    """The detection fed to the filters in each frame of ``seg`` (``None`` if none is in the gate).

    ``fixed_noise`` (comparison B of the bar's amendment 1): the detection's own ``range_std`` and
    ``velocity_std`` are dropped, so every filter uses the fixed TI values of :data:`SETTINGS`."""
    from dataclasses import replace

    off = gao.CONVENTIONS["frame_offset"]
    out = []
    for k in seg["frames"]:
        _, _, r, az, *_ = seg["truth"][k]
        cands = [d for d in dets.get(k + off, ()) if abs(d.range - r) < GATE_R and abs(d.angle_deg - az) < GATE_A]
        d = max(cands, key=lambda d: d.snr_db) if cands else None
        out.append(replace(d, range_std=None, velocity_std=None) if (d is not None and fixed_noise) else d)
    return out


# ---------------------------------------------------------------------------------------- filters

#: Section 12 was registered and scored on 16 Dec 2026 with the pipeline's per-peak error bars and the
#: unguarded iterated update. To keep that record reproducible, this harness pins both by default:
#: :func:`pipeline_detections` uses ``PipelineSettings(uncertainty_model="crb")`` and ``radarbench_ekf``
#: is the Tracker's filter with ``iteration_guard=False``. Section 13 (the fix) runs the same harness with
#: the new error bars (``pipeline_detections(seq, settings=PipelineSettings())``) and the guarded filter
#: (``radarbench_ekf_guarded``, today's default).
SECTION12_PIPELINE = {"uncertainty_model": "crb"}
SECTION12_TRACKER = {"iteration_guard": False}


def _tracker(motion="cv", **kw):
    s = SETTINGS
    kw = {**SECTION12_TRACKER, **kw}
    return trk.Tracker(
        sigma_a=s["sigma_a"],
        range_std=s["range_std"],
        angle_std_deg=s["angle_std_deg"],
        velocity_std=s["velocity_std"],
        turn_rate_std=s["turn_rate_std"],
        cross_velocity_std=s["cross_velocity_std"],
        motion=motion,
        confirm_hits=1,
        **kw,
    )


_COMPS = ("r", "a", "v")


def _z(det):
    return np.array([det.range, math.radians(det.angle_deg), det.velocity])


class _Ours:
    """The Tracker's own filter steps on one object (prediction, gate-free update)."""

    def __init__(self, motion="cv", **kw):
        self.t = _tracker(motion, **kw)

    def start(self, det):
        self.tr = self.t._new_track(det, 0.0)

    def step(self, det):
        self.t._predict(self.tr, DT)
        nis = float("nan")
        if det is not None:
            if len(self.tr._xs) == 1:
                y, _, s = self.t._innov("xy", self.tr._xs[0], self.tr._ps[0], det, _COMPS)
                nis = float(y @ np.linalg.solve(s, y))
            self.t._update_track(self.tr, [(1.0, det, _COMPS)])
        return np.asarray(self.tr.filter_state[:4], float).copy(), nis


class _Port:
    """The FilterPy port (or, with ``lib``, FilterPy itself), started and tuned exactly as :class:`_Ours`."""

    def __init__(self, kind: str, lib=port):
        self.kind, self.lib = kind, lib
        self.t = _tracker("imm" if kind == "imm" else "cv")
        s = SETTINGS
        self.q_cv = model_Q(trk.ConstantVelocity(s["sigma_a"]), DT)
        self.q_ct = model_Q(trk.ConstantTurn(s["sigma_a"], s["turn_rate_std"]), DT)

    def _ekf(self, n, turn=False):
        from .filters_ports import _ekf

        if turn:
            return _ekf(self.lib, n, 3, fx=lambda x: ct_fx(x, DT), FJ=lambda x: ct_F(x, DT))
        f = _ekf(self.lib, n, 3)
        f.F = cv_F(DT, n)
        return f

    def start(self, det):
        tr = self.t._new_track(det, 0.0)
        x5, p5 = tr._xs[0], tr._ps[0]
        if self.kind == "ekf":
            self.f = self._ekf(4)
            self.f.Q = self.q_cv[:4, :4]
        elif self.kind == "ukf":
            pts = self.lib.MerweScaledSigmaPoints(4, *UKF_POINTS)
            self.f = self.lib.UnscentedKalmanFilter(
                4, 3, DT, hx=radar_hx, fx=lambda x, dt: cv_F(dt) @ x, points=pts, residual_z=radar_residual
            )
            self.f.Q = self.q_cv[:4, :4]
        if self.kind in ("ekf", "ukf"):
            self.f.x, self.f.P = x5[:4].copy(), p5[:4, :4].copy()
            return
        cv, ct = self._ekf(5), self._ekf(5, turn=True)
        cv.Q, ct.Q = self.q_cv, self.q_ct
        for f in (cv, ct):
            f.x, f.P = x5.copy(), p5.copy()
        ps = SETTINGS["p_stay"]
        self.filters = (cv, ct)
        self.f = self.lib.IMMEstimator([cv, ct], np.array([0.5, 0.5]), np.array([[ps, 1 - ps], [1 - ps, ps]]))

    def step(self, det):
        self.f.predict()
        nis = float("nan")
        if det is not None:
            R = self.t._r(det, _COMPS)
            for f in getattr(self, "filters", (self.f,)):
                f.R = R  # FilterPy's IMMEstimator.update takes no R, so set it on every filter
            self.f.update(_z(det))
            if self.kind != "imm":
                nis = float(self.f.y @ np.linalg.solve(self.f.S, self.f.y))
        return np.asarray(self.f.x[:4], float).copy(), nis


def make_filter(name: str, lib=port):
    return {
        "radarbench_ekf": lambda: _Ours("cv"),
        "radarbench_ekf_plain": lambda: _Ours("cv", second_order=False, iterations=1),
        "radarbench_ekf_guarded": lambda: _Ours("cv", iteration_guard=True),
        "radarbench_imm": lambda: _Ours("imm"),
        "radarbench_adaptive": lambda: _Ours("adaptive"),
        "filterpy_ekf": lambda: _Port("ekf", lib),
        "filterpy_ukf": lambda: _Port("ukf", lib),
        "filterpy_imm": lambda: _Port("imm", lib),
    }[name]()


def run_segment(meas: list, name: str, lib=port) -> list:
    """Per frame ``(x, y, vx, vy, radial velocity, nis)`` (NaN rows before the first detection)."""
    f = make_filter(name, lib)
    rows, started = [], False
    for det in meas:
        if not started:
            if det is None:
                rows.append((np.nan,) * 6)
                continue
            f.start(det)
            started = True
            x = np.asarray(f.tr.filter_state[:4] if isinstance(f, _Ours) else f.f.x[:4], float)
            nis = float("nan")
        else:
            x, nis = f.step(det)
        vr = trk.measurement_model(np.r_[x, 0.0])[0][2]
        rows.append((*x, vr, nis))
    return rows


def raw_rows(meas: list) -> list:
    """The detections themselves (no filter): position from range and angle, radial velocity = Doppler."""
    rows = []
    for d in meas:
        if d is None:
            rows.append((np.nan,) * 6)
        else:
            th = math.radians(d.angle_deg)
            rows.append((d.range * math.sin(th), d.range * math.cos(th), np.nan, np.nan, d.velocity, np.nan))
    return rows


def alpha_beta_rows(meas: list) -> list:
    """Reported: :class:`radarbench.tracking.AlphaBetaFilter` on range alone, Kalata's gains for tracking
    index ``sigma_a T^2 / range_std`` (0.022 here); its velocity is a range rate (radial velocity)."""
    lam = port.tracking_index(SETTINGS["sigma_a"], DT, SETTINGS["range_std"])
    a, b = port.kalata_gains(lam)
    f = trk.AlphaBetaFilter(a, b)
    rows = []
    for k, d in enumerate(meas):
        if d is not None:
            f.update(d.range, k * DT)
        rows.append((np.nan, np.nan, np.nan, np.nan, f.v if f.x is not None else np.nan, np.nan))
    return rows


# ---------------------------------------------------------------------------------------- collect, score


def collect(seq_names, dets_for, names=FILTERS, extra=True, fixed_noise: bool = False) -> list[dict]:
    """Every scored sample of every segment of the recordings ``seq_names``: one dict per (filter,
    frame) with the estimate and the truth. ``dets_for(name)`` returns ``{radar frame: detections}``."""
    out = []
    for seq in seq_names:
        path = find_sequence(seq)
        labels = gao.read_labels(path)
        segs = segments(labels)
        if not segs:
            continue
        dets = dets_for(seq)
        for si, seg in enumerate(segs):
            meas = measurements(seg, dets, fixed_noise)
            runs = {n: run_segment(meas, n) for n in names}
            if extra:
                runs["raw_detections"] = raw_rows(meas)
                runs["alpha_beta_range"] = alpha_beta_rows(meas)
            for i, k in enumerate(seg["frames"]):
                if i < SETTLE:
                    continue
                x, y, r, az, rr, vx, vy = seg["truth"][k]
                for n, rows in runs.items():
                    out.append(
                        {
                            "filter": n,
                            "seq": seq,
                            "obj": f"{seq}/{seg['uid']}",
                            "seg": si,
                            "frame": k,
                            "est": rows[i],
                            "truth": (x, y, rr, vx, vy),
                            "has_det": meas[i] is not None,
                        }
                    )
    return out


def _errors(samples, shift=False):
    """Per sample errors (pos, vr, v2d) and the object; ``shift``: truth from half a recording away."""
    by_seq = defaultdict(list)
    for s in samples:
        by_seq[s["seq"]].append(s)
    rows = []
    vmax = 0.95 * gao.waveform().max_velocity
    for seq, ss in by_seq.items():
        ss = sorted(ss, key=lambda s: (s["frame"], s["obj"]))
        n = len(ss)
        for i, s in enumerate(ss):
            t = ss[(i + n // 2) % n]["truth"] if shift else s["truth"]
            ex, ey, evx, evy, evr, _ = s["est"]
            x, y, rr, vx, vy = t
            pos = math.hypot(ex - x, ey - y)
            mv = np.isfinite(rr) and 0.5 < abs(rr) < vmax
            vr = abs(evr - rr) if mv else np.nan
            vrs = (evr - rr) if mv else np.nan
            v2 = math.hypot(evx - vx, evy - vy) if np.isfinite(vx) and np.isfinite(vy) else np.nan
            rows.append((s["obj"], pos, vr, v2, vrs))
    return rows


def score(samples: list[dict], seed: int = 0) -> dict:
    """Per filter: median position, radial-velocity and 2-D velocity errors with 95 % cluster intervals
    over objects, the chance level of each, the signed radial-velocity bias and the median real-data NIS."""
    by_f = defaultdict(list)
    for s in samples:
        by_f[s["filter"]].append(s)
    out = {}
    for name, ss in by_f.items():
        rows = _errors(ss)
        chance = _errors(ss, shift=True)
        objs = np.array([r[0] for r in rows])
        res = {"samples": len(rows), "objects": int(len(set(objs)))}
        for j, key in (
            (1, "position_error"),
            (2, "radial_velocity_error"),
            (3, "velocity_2d_error"),
            (4, "radial_velocity_bias"),
        ):
            v = np.array([r[j] for r in rows], float)
            ok = np.isfinite(v)
            if not ok.any():
                res[key] = None
                continue
            ci = cluster_ci(v[ok], objs[ok], seed=seed)
            c = np.array([r[j] for r in chance], float)
            res[key] = {
                "median": float(np.median(v[ok])),
                "ci": ci,
                "n": int(ok.sum()),
                "objects": int(len(set(objs[ok]))),
                "chance": float(np.median(c[np.isfinite(c)])) if np.isfinite(c).any() else None,
            }
        nis = np.array([s["est"][5] for s in ss], float)
        res["nis_median"] = float(np.median(nis[np.isfinite(nis)])) if np.isfinite(nis).any() else None
        res["nis_mean"] = float(np.mean(nis[np.isfinite(nis)])) if np.isfinite(nis).any() else None
        res["detections_fed"] = float(np.mean([s["has_det"] for s in ss]))
        out[name] = res
    return out


METRICS = ("position_error", "radial_velocity_error", "velocity_2d_error")


def decide(scores: dict, default: str = DEFAULT, candidates=CANDIDATES) -> dict:
    """The pre-registered default-switch rule (bar section 4)."""
    d = scores[default]
    verdicts = {}
    for c in candidates:
        s = scores[c]
        no_worse = all(s[m]["median"] <= d[m]["median"] for m in METRICS)
        strictly = [m for m in METRICS if s[m]["median"] < d[m]["median"] and s[m]["ci"][1] < d[m]["ci"][0]]
        verdicts[c] = {
            "no_worse_everywhere": no_worse,
            "strictly_better_on": strictly,
            "qualifies": bool(no_worse and strictly),
        }
    q = [c for c, v in verdicts.items() if v["qualifies"]]
    winner = min(q, key=lambda c: scores[c]["radial_velocity_error"]["median"]) if q else None
    return {"verdicts": verdicts, "new_default": winner, "default_stays": winner is None}


def decide_both(scores_a: dict, scores_b: dict) -> dict:
    """The rule after the bar's amendment 1: a candidate must qualify in comparison A (as registered:
    each detection's own noise) AND in comparison B (fixed noise); the winner is the qualifier with the
    lowest radial velocity error in B."""
    a, b = decide(scores_a), decide(scores_b)
    both = [c for c in CANDIDATES if a["verdicts"][c]["qualifies"] and b["verdicts"][c]["qualifies"]]
    winner = min(both, key=lambda c: scores_b[c]["radial_velocity_error"]["median"]) if both else None
    return {
        "A": a,
        "B": b,
        "qualify_in_both": both,
        "new_default": winner,
        "default_stays": winner is None,
        "A_and_B_disagree": (a["new_default"] is None) != (b["new_default"] is None),
    }


# ---------------------------------------------------------------------------------------- port vs FilterPy on real data


def real_lockstep(seq_names, dets_for, kinds=("ekf", "ukf", "imm"), fixed_noise: bool = False) -> dict:
    """The port against live FilterPy on the real measurement sequences: every step's state and
    covariance (bar section 1 tolerances). Returns counts and the worst differences."""
    from .filters_ports import TOL, difference, filterpy_lib

    lib = filterpy_lib()
    worst = {k: {"state": 0.0, "cov": 0.0} for k in kinds}
    steps = 0
    mism = []
    for seq in seq_names:
        labels = gao.read_labels(find_sequence(seq))
        dets = dets_for(seq)
        for seg in segments(labels):
            meas = measurements(seg, dets, fixed_noise)
            if all(m is None for m in meas):
                continue
            i0 = next(i for i, m in enumerate(meas) if m is not None)
            for kind in kinds:
                a, b = _Port(kind, port), _Port(kind, lib)
                a.start(meas[i0])
                b.start(meas[i0])
                xa, xb, pa, pb = [], [], [], []
                for det in meas[i0 + 1 :]:
                    a.step(det)
                    b.step(det)
                    xa.append(np.array(a.f.x, float))
                    xb.append(np.array(b.f.x, float))
                    pa.append(np.array(a.f.P, float))
                    pb.append(np.array(b.f.P, float))
                ds, dc = difference(xa, xb, "state"), difference(pa, pb, "cov")
                worst[kind]["state"] = max(worst[kind]["state"], ds)
                worst[kind]["cov"] = max(worst[kind]["cov"], dc)
                steps += len(xa)
                if ds > TOL["state"] or dc > TOL["cov"]:
                    mism.append((seq, seg["uid"], kind, ds, dc))
    return {"steps": steps, "worst": worst, "mismatches": mism}


def self_sensitivity(
    seq_names, dets_for, kinds=("ekf", "ukf", "imm"), fixed_noise: bool = False, seed: int = 0
) -> dict:
    """FilterPy against itself with every measured range and Doppler changed by about one ulp: how far
    the filters' own rounding sensitivity reaches on these inputs. Where :func:`real_lockstep` finds the
    port further from FilterPy than the bar, this is the yardstick that explains it (or does not)."""
    from dataclasses import replace

    from .filters_ports import difference, filterpy_lib

    lib = filterpy_lib()
    rng = np.random.default_rng(seed)
    eps = np.finfo(float).eps
    worst = {k: {"state": 0.0, "cov": 0.0} for k in kinds}
    for seq in seq_names:
        dets = dets_for(seq)
        for seg in segments(gao.read_labels(find_sequence(seq))):
            meas = measurements(seg, dets, fixed_noise)
            if all(m is None for m in meas):
                continue
            pert = [
                None
                if m is None
                else replace(
                    m,
                    range=m.range * (1 + eps * rng.standard_normal()),
                    velocity=m.velocity * (1 + eps * rng.standard_normal()),
                )
                for m in meas
            ]
            i0 = next(i for i, m in enumerate(meas) if m is not None)
            for kind in kinds:
                a, b = _Port(kind, lib), _Port(kind, lib)
                a.start(meas[i0])
                b.start(meas[i0])
                xa, xb, pa, pb = [], [], [], []
                for m, p in zip(meas[i0 + 1 :], pert[i0 + 1 :]):
                    a.step(m)
                    b.step(p)
                    xa.append(np.array(a.f.x, float))
                    xb.append(np.array(b.f.x, float))
                    pa.append(np.array(a.f.P, float))
                    pb.append(np.array(b.f.P, float))
                worst[kind]["state"] = max(worst[kind]["state"], difference(xa, xb, "state"))
                worst[kind]["cov"] = max(worst[kind]["cov"], difference(pa, pb, "cov"))
    return worst


def pipeline_detections(seq: str, settings=None) -> dict:
    """``{radar frame: detections}`` of the standard pipeline for the frames that the recording's
    single-object segments need (saved and reused with ``RADARBENCH_CACHE_DIR``). ``settings``: a
    ``PipelineSettings``; default: section 12's (:data:`SECTION12_PIPELINE`, the per-peak error bars)."""
    import radarbench as rb

    if settings is None:
        settings = rb.PipelineSettings(**SECTION12_PIPELINE)
    path = find_sequence(seq)
    segs = segments(gao.read_labels(path))
    off = gao.CONVENTIONS["frame_offset"]
    need = {k + off for s in segs for k in s["frames"]}
    files = [
        f for f in sorted(Path(path, "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem)) if int(f.stem) in need
    ]
    return dict(gao._pipeline_detections(files, settings))
