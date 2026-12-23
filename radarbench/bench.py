"""Benchmark a processing chain against ground truth, or two chains against each other.

First principles
----------------
"Is my new CFAR better?" only has an answer if both versions see *exactly the
same data* and are scored *the same way*. This module provides both halves:

* a **source** of dwells: a :class:`Scenario` (simulated radar + moving
  targets, so the true range and velocity of every object are known at every
  frame) or a :class:`FileSource` (a real recording, no truth);
* a **scorer**: detections are matched one-to-one to true targets inside a
  tolerance window (about 3 range bins and 2 velocity bins), by optimal
  assignment (:func:`match_detections`). From the matches:

  - ``pd`` (probability of detection): fraction of (target, frame) pairs found;
  - ``false_per_frame``: detections that match no real object, per frame;
  - ``range_rmse`` and ``velocity_rmse`` (Doppler minus truth), ``angle_rmse``:
    root-mean-square error of the matched detections. Velocity is reported
    next to range on purpose: range can look perfect while Doppler is wrong;
  - ``mean_ms`` (and ``median_ms``): steady-state processing time per dwell
    (the pipeline only, not simulation). Dwell 0 is first processed once as a
    warm-up, so one-off set-up work is not averaged in; that first call's time
    is reported separately as ``warmup_ms``.

Typical use::

    from radarbench.bench import SCENARIOS, run_chain, compare
    from radarbench import PipelineSettings

    run = run_chain(SCENARIOS["street_77ghz"], PipelineSettings())
    print(run.summary["pd"], run.summary["velocity_rmse"])
    print(compare(SCENARIOS["crowded_street_77ghz"],
                  PipelineSettings(cfar_method="ca"),
                  PipelineSettings(cfar_method="os"))["table"])

Nothing here imports a GUI toolkit; the Studio app and the tests share it.
"""

from __future__ import annotations

import dataclasses
import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Iterator, Sequence

import numpy as np

from .budget import RadarHardware
from .pipeline import FrameResult, PipelineSettings, RadarPipeline
from .simulate import CartesianTarget, Target, simulate_frame
from .waveforms import FMCW, TDMMIMO, CWDoppler, LFMPulse, Pulsed

# --------------------------------------------------------------------------
# sources of data
# --------------------------------------------------------------------------


def _is_moving(t) -> bool:
    if isinstance(t, CartesianTarget):
        return any(abs(v) > 0 for v in (t.vx, t.vy, t.vz))
    return abs(t.velocity) > 0


@dataclass
class Scenario:
    """A simulated radar watching a scene of targets for ``n_frames`` dwells.

    ``targets`` are :class:`~radarbench.simulate.Target` (polar) or
    :class:`~radarbench.simulate.CartesianTarget` objects with unique labels.
    Give each one ``rcs`` (with ``hardware``, the radar equation sets its SNR)
    or ``snr_db`` directly. ``score_labels`` lists the targets that are scored;
    by default every *moving* target. Unscored objects (e.g. a parked car) still
    appear in the data; a detection on one counts neither as a hit nor as a
    false alarm (it is a real object), see ``FrameScore.n_unscored_hits``.
    ``effects`` are extra echo sources (clutter, multipath, rain) passed to
    :func:`~radarbench.simulate.simulate_frame`; see :class:`~radarbench.simulate.Effect`.
    """

    name: str
    description: str
    waveform: object
    targets: list
    hardware: RadarHardware | None = None
    n_frames: int = 10
    frame_period: float = 0.1
    seed: int = 0
    score_labels: Sequence[str] | None = None
    effects: Sequence = ()

    def __post_init__(self):
        labels = [t.label for t in self.targets]
        if any(not lb for lb in labels) or len(set(labels)) != len(labels):
            raise ValueError(f"scenario {self.name!r}: every target needs a unique, non-empty label; got {labels}")
        if self.frame_period < self.waveform.dwell_time:
            raise ValueError(
                f"scenario {self.name!r}: frame_period {self.frame_period} s is shorter than one "
                f"dwell ({self.waveform.dwell_time:.4g} s)"
            )

    @property
    def scored_labels(self) -> list[str]:
        if self.score_labels is not None:
            return list(self.score_labels)
        return [t.label for t in self.targets if _is_moving(t)]

    def truth_at(self, t: float) -> list[Target]:
        """Polar state (range, radial velocity, angles) of *every* object at time ``t``."""
        return [tg.at(t) for tg in self.targets]

    def frames(self, n_frames: int | None = None) -> Iterator[tuple[float, np.ndarray, list[Target]]]:
        """Yield ``(t, raw, truth)``; ``t`` and truth are at the middle of the dwell
        (when the range/Doppler estimate best represents the target); truth holds
        only the scored targets."""
        for t, raw, scored, _ in self.frames_full(n_frames):
            yield t, raw, scored

    def frames_full(self, n_frames=None):
        """Yield ``(t, raw, scored_truth, all_truth)`` -- the source protocol used by
        :func:`iter_chains`. Any object with ``.waveform``, ``.name``, ``.n_frames``
        and this method can be benchmarked."""
        keep = set(self.scored_labels)
        rng = np.random.default_rng(self.seed)  # same seed -> identical data every run
        n = self.n_frames if n_frames is None else min(n_frames, self.n_frames)
        for k in range(n):
            t0 = k * self.frame_period
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # folding warnings are part of some scenes
                raw = simulate_frame(self.waveform, self.targets, self.hardware, t0=t0, rng=rng, effects=self.effects)
            tc = t0 + self.waveform.dwell_time / 2
            all_truth = self.truth_at(tc)
            yield tc, raw, [x for x in all_truth if x.label in keep], all_truth

    _frames_full = frames_full  # old private name, kept for compatibility

    def with_(self, **changes) -> "Scenario":
        """Copy with some fields changed, e.g. ``sc.with_(n_frames=5, score_labels=[...])``."""
        return dataclasses.replace(self, **changes)


class FileSource:
    """Dwells from a recording (no ground truth): scores report detections and timing.

    ``reader_iterable`` yields raw cubes ``(n_rx, n_pulses, n_fast)``, e.g.
    ``radarbench.datasets.read_raw_cube(...)`` or ``read_ti_dca1000(...)``. A list
    (or a zero-argument function returning a fresh iterator) can be replayed;
    a one-shot generator can only be run once. :func:`compare` runs both chains
    in a single pass, so a generator is fine there.
    """

    def __init__(
        self,
        reader_iterable,
        waveform,
        name: str = "file",
        description: str = "recorded data",
        frame_period: float | None = None,
        n_frames: int | None = None,
    ):
        self._src = reader_iterable
        self.waveform = waveform
        self.name = name
        self.description = description
        self.frame_period = frame_period or waveform.dwell_time
        if n_frames is None:
            try:
                n_frames = len(reader_iterable)
            except TypeError:
                n_frames = None
        self.n_frames = n_frames
        self._used = False

    def _iter(self):
        if callable(self._src):  # a factory: a fresh reader every time
            return iter(self._src())
        src = self._src
        if iter(src) is src:  # a one-shot iterator/generator (lists etc. return a new iterator)
            if self._used:
                raise RuntimeError(
                    "this FileSource wraps a one-shot generator that has already been read; "
                    "pass a list, or a function returning a new reader"
                )
            self._used = True
        return iter(src)

    def frames(self, n_frames: int | None = None):
        """Yield ``(t, raw, None)``."""
        for t, raw, _, _ in self.frames_full(n_frames):
            yield t, raw, None

    def frames_full(self, n_frames=None):
        """Yield ``(t, raw, None, None)`` (see :meth:`Scenario.frames_full`)."""
        for k, raw in enumerate(self._iter()):
            if n_frames is not None and k >= n_frames:
                return
            yield k * self.frame_period + self.waveform.dwell_time / 2, np.asarray(raw), None, None

    _frames_full = frames_full  # old private name, kept for compatibility


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------


@dataclass
class TargetError:
    """One scored target in one frame: estimate minus truth (NaN when missed)."""

    matched: bool
    range_error: float = float("nan")
    velocity_error: float = float("nan")
    angle_error: float = float("nan")
    snr_db: float = float("nan")
    ground_velocity_error: float = float("nan")  # moving radar only: ego-compensated (world-frame) error


@dataclass
class FrameScore:
    """How one chain did on one dwell.

    ``n_false`` = detections that match neither a scored target nor any other
    real object in the scene. With a :class:`FileSource` (no truth) only
    ``n_detections`` and ``ms`` are meaningful (the rest are 0 / empty).
    """

    frame_index: int
    t: float
    n_detections: int
    n_matched: int
    n_false: int
    n_truth: int
    n_unscored_hits: int
    errors: dict[str, TargetError]
    ms: float

    @property
    def range_errors(self) -> dict[str, float]:
        return {k: e.range_error for k, e in self.errors.items()}

    @property
    def velocity_errors(self) -> dict[str, float]:
        return {k: e.velocity_error for k, e in self.errors.items()}

    @property
    def angle_errors(self) -> dict[str, float]:
        return {k: e.angle_error for k, e in self.errors.items()}


def tolerances(waveform, settings: PipelineSettings | None = None) -> tuple[float, float]:
    """Matching window (range m, velocity m/s): 3 range bins and 2 velocity bins.

    A detection further than this from every true target is a false alarm.
    Range is ``nan`` for radars that do not measure it (CW).
    """
    s = settings or PipelineSettings()
    ra = waveform.range_axis(s.range_fft_size)
    va = waveform.velocity_axis(s.doppler_fft_size)
    r_bin = abs(ra[1] - ra[0]) if waveform.measures_range and len(ra) > 1 else float("nan")
    v_bin = abs(va[1] - va[0])
    # zero-padded FFTs make bins finer than the true resolution: never go below it
    r_bin = max(r_bin, waveform.range_resolution / 1.5) if math.isfinite(r_bin) else r_bin
    v_bin = max(v_bin, waveform.velocity_resolution)
    return 3 * r_bin, 2 * v_bin


def _hungarian(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-cost assignment for a rectangular cost matrix (pure NumPy/Python).

    Classic Kuhn-Munkres with row/column potentials (O(n^2 m)); every row is
    assigned when rows <= columns (the matrix is transposed otherwise). Used only
    when SciPy is not installed; gives the same optimum as
    ``scipy.optimize.linear_sum_assignment``.
    """
    c = np.asarray(cost, dtype=float)
    flip = c.shape[0] > c.shape[1]
    if flip:
        c = c.T
    n, m = c.shape
    if n == 0:
        return []
    INF = float("inf")
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)  # p[j] = row (1-based) assigned to column j
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = c[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    pairs = [(int(p[j]) - 1, j - 1) for j in range(1, m + 1) if p[j]]
    return [(b, a) for a, b in pairs] if flip else pairs


def assign_min_cost(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-total-cost one-to-one assignment ``[(row, col), ...]`` for a rectangular
    cost matrix (SciPy's ``linear_sum_assignment`` if installed, else :func:`_hungarian`)."""
    return _assign(cost)


def _assign(cost: np.ndarray) -> list[tuple[int, int]]:
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:  # SciPy is optional: use the small exact solver above
        return _hungarian(cost)
    r, c = linear_sum_assignment(cost)
    return list(zip(r.tolist(), c.tolist()))


def match_detections(truth, dets, rtol: float, vtol: float) -> dict[int, int]:
    """Optimal one-to-one matching of true targets to detections: ``{truth_idx: det_idx}``.

    First principles: each detection can explain at most one target and vice
    versa. A pair is *allowed* only if the detection lies inside the target's
    window (|range error| <= rtol and |velocity error| <= vtol; range is skipped
    when the radar does not measure it). Among allowed pairs we pick the set that
    (1) explains as many targets as possible and (2) among those, has the
    smallest total distance (measured in window units, sqrt(dr^2 + dv^2)).
    That is the classic *assignment problem*, solved exactly by the Hungarian
    algorithm (Kuhn 1955; Munkres 1957), the same rule used by the CLEAR-MOT
    tracking metrics. Simpler rules can be unfair: matching targets in list order
    lets target A take close neighbour B's detection, and even "closest pair first"
    can leave a target unmatched although a valid detection was available for it.
    """
    nt, nd = len(truth), len(dets)
    if nt == 0 or nd == 0:
        return {}
    big = 10.0 * (min(nt, nd) + 1)  # larger than any total of allowed distances (each <= sqrt 2)
    cost = np.full((nt, nd), 2 * big)
    for j, tgt in enumerate(truth):
        for i, d in enumerate(dets):
            dr = (d.range - tgt.range) / rtol if math.isfinite(d.range) and math.isfinite(tgt.range) else 0.0
            dv = (d.velocity - tgt.velocity) / vtol
            if abs(dr) <= 1 and abs(dv) <= 1:
                cost[j, i] = math.hypot(dr, dv)
    # Disallowed pairs cost more than any number of allowed ones, so the optimum
    # first maximises the number of allowed pairs, then minimises their distance.
    return {j: i for j, i in _assign(cost) if cost[j, i] < big}


def score_frame(
    frame: FrameResult,
    truth,
    all_truth,
    rtol: float,
    vtol: float,
    frame_index: int = 0,
    t: float = 0.0,
    ms: float = 0.0,
) -> FrameScore:
    """Match ``frame.detections`` to ``truth`` (scored) and ``all_truth`` (every object)."""
    dets = frame.detections
    if truth is None:
        return FrameScore(frame_index, t, len(dets), 0, 0, 0, 0, {}, ms)
    rt = rtol if math.isfinite(rtol) else 1e9  # CW: range does not take part
    best = match_detections(truth, dets, rt, vtol)
    used = set(best.values())
    errors = {}
    for j, tgt in enumerate(truth):
        if j not in best:
            errors[tgt.label] = TargetError(False)
            continue
        d = dets[best[j]]
        r_err = d.range - tgt.range if math.isfinite(d.range) else float("nan")
        az_err = (d.angle_deg - tgt.angle_deg + 180.0) % 360.0 - 180.0
        g_err = float("nan")
        if hasattr(tgt, "radar_velocity"):  # truth from a moving platform (radarbench.platform)
            from .platform import ground_velocity_error

            g_err = ground_velocity_error(tgt, d.velocity - tgt.velocity, az_err)
        errors[tgt.label] = TargetError(True, r_err, d.velocity - tgt.velocity, az_err, d.snr_db, g_err)
    others = [x for x in (all_truth or []) if x.label not in errors]
    unscored = 0
    for i, d in enumerate(dets):
        if i in used:
            continue
        for o in others:
            r_ok = (not math.isfinite(d.range)) or abs(d.range - o.range) <= rt
            if r_ok and abs(d.velocity - o.velocity) <= vtol:
                unscored += 1
                break
    n_matched = len(used)
    return FrameScore(
        frame_index, t, len(dets), n_matched, len(dets) - n_matched - unscored, len(truth), unscored, errors, ms
    )


def _rms(values) -> float:
    v = np.asarray([x for x in values if not math.isnan(x)], dtype=float)
    return float(np.sqrt(np.mean(v**2))) if v.size else float("nan")


def _mean(values) -> float:
    v = np.asarray([x for x in values if not math.isnan(x)], dtype=float)
    return float(v.mean()) if v.size else float("nan")


def summarize(scores: Sequence[FrameScore], waveform=None, settings=None, tracking: dict | None = None) -> dict:
    """Aggregate frame scores into the summary dict (see module docstring).

    RMSEs use matched detections only (a missed target has no error to average);
    read them together with ``pd``. ``tracking`` (a
    :meth:`radarbench.tracking.TrackScorer.summary`) is added as ``out["tracking"]``
    without its bulky ``per_track`` / ``per_truth`` tables.
    """
    errs = [e for s in scores for e in s.errors.values()]
    n_truth = sum(s.n_truth for s in scores)
    per_target: dict[str, list[bool]] = {}
    for s in scores:
        for k, e in s.errors.items():
            per_target.setdefault(k, []).append(e.matched)
    n = len(scores)
    out = {
        "pd": (sum(s.n_matched for s in scores) / n_truth) if n_truth else float("nan"),
        "pd_per_target": {k: sum(v) / len(v) for k, v in per_target.items()},
        "false_per_frame": (sum(s.n_false for s in scores) / n) if n else float("nan"),
        "range_rmse": _rms(e.range_error for e in errs),
        "velocity_rmse": _rms(e.velocity_error for e in errs),
        "angle_rmse": _rms(e.angle_error for e in errs),
        "mean_ms": _mean(s.ms for s in scores),
        "median_ms": float(np.median([s.ms for s in scores])) if scores else float("nan"),
        "n_frames": n,
        # extra context (not in the minimal contract)
        "range_bias": _mean(e.range_error for e in errs),
        "velocity_bias": _mean(e.velocity_error for e in errs),
        "detections_per_frame": (sum(s.n_detections for s in scores) / n) if n else float("nan"),
        "unscored_hits_per_frame": (sum(s.n_unscored_hits for s in scores) / n) if n else float("nan"),
        "has_truth": n_truth > 0,
    }
    g = [e.ground_velocity_error for e in errs if math.isfinite(e.ground_velocity_error)]
    if g:  # radar on a moving platform: ground (world-frame) velocity, ego-compensated
        out["ground_velocity_rmse"] = _rms(g)
        out["ground_velocity_bias"] = _mean(g)
    if waveform is not None:
        s = settings or PipelineSettings()
        ra, va = waveform.range_axis(s.range_fft_size), waveform.velocity_axis(s.doppler_fft_size)
        out["range_bin"] = float(abs(ra[1] - ra[0])) if waveform.measures_range and len(ra) > 1 else float("nan")
        out["velocity_bin"] = float(abs(va[1] - va[0]))
    if tracking is not None:
        out["tracking"] = {k: v for k, v in tracking.items() if k not in ("per_track", "per_truth")}
    return out


# --------------------------------------------------------------------------
# running chains
# --------------------------------------------------------------------------


def _as_settings(settings) -> PipelineSettings:
    if settings is None:
        return PipelineSettings()
    if isinstance(settings, PipelineSettings):
        return settings
    if isinstance(settings, dict):
        return PipelineSettings(**settings)
    if isinstance(settings, str):
        return parse_chain_spec(settings)
    raise TypeError("settings must be a PipelineSettings, a dict of its fields, or a 'cfar=os,...' string")


_SPEC_KEYS = {
    "cfar": "cfar_method",
    "angle": "angle_method",
    "clutter": "clutter",
    "detections": "detection_filter",
    "filter": "detection_filter",
}


def parse_chain_spec(text: str, base: PipelineSettings | None = None) -> PipelineSettings:
    """``"cfar=os,angle=mvdr,pfa=1e-5"`` -> PipelineSettings (for command lines).

    Short keys: cfar, angle, clutter, detections/filter. Any other
    PipelineSettings field name works too; numbers are parsed, and tuples are
    written with ``x``, e.g. ``cfar_guard=2x2``.
    """
    s = dataclasses.replace(base) if base is not None else PipelineSettings()
    fields = {f.name for f in dataclasses.fields(PipelineSettings)}
    for part in filter(None, (p.strip() for p in (text or "").split(","))):
        if "=" not in part:
            raise ValueError(f"expected key=value in chain spec, got {part!r}")
        k, v = (x.strip() for x in part.split("=", 1))
        k = _SPEC_KEYS.get(k, k)
        if k not in fields:
            raise ValueError(f"unknown setting {k!r}; use cfar, angle, clutter, detections or one of {sorted(fields)}")
        val: object = v
        if v.lower() in ("none", "null") and k != "clutter" and k != "detection_filter":
            val = None
        elif v.lower() in ("true", "false"):
            val = v.lower() == "true"
        elif "x" in v and all(p.lstrip("-").isdigit() for p in v.split("x")):
            val = tuple(int(p) for p in v.split("x"))
        else:
            try:
                val = int(v)
            except ValueError:
                try:
                    val = float(v)
                except ValueError:
                    val = v
        setattr(s, k, val)
    return s


@dataclass
class ChainRun:
    """Result of running one chain over a source.

    ``frames[i]`` is the :class:`~radarbench.pipeline.FrameResult` of dwell i
    (with ``keep_frames="light"`` its ``rd_cube`` is dropped to save memory);
    ``scores[i]`` its :class:`FrameScore`; ``truth[i]`` the scored targets
    (None for a file); ``all_truth[i]`` every object incl. stationary ones.
    With ``track=...``, ``tracks[i]`` holds copies of the tracks reported after
    dwell i and ``track_summary`` the full :class:`~radarbench.tracking.TrackScorer`
    summary (``summary["tracking"]`` has the same without per-track tables).
    """

    source_name: str
    settings: PipelineSettings
    frames: list
    scores: list
    truth: list
    all_truth: list
    times: list
    summary: dict = field(default_factory=dict)
    stopped: bool = False
    tracks: list = field(default_factory=list)  # per frame: snapshots of the reported tracks (track=...)
    track_summary: dict | None = None  # full TrackScorer summary incl. per_track / per_truth


def _light(fr: FrameResult) -> FrameResult:
    return dataclasses.replace(fr, rd_cube=None)


def iter_chains(
    source, settings_list: Sequence, max_frames: int | None = None, warmup: bool = True
) -> Iterator[tuple[int, float, list, list, list[tuple[FrameResult, FrameScore]]]]:
    """Process each dwell of ``source`` once per chain (same data for every chain).

    Yields ``(i, t, truth, all_truth, [(frame_result, frame_score), ...])``.
    With ``warmup`` each pipeline first processes dwell 0 once, untimed, and its
    ``frame_index`` is reset to 0 (a stateful multi-frame plugin should reset
    itself when it sees ``ctx.frame_index == 0``).
    """
    yield from _iter_chains(source, settings_list, max_frames, warmup, None)


def _iter_chains(source, settings_list, max_frames, warmup, warmup_ms: list | None):
    wf = source.waveform
    pipes = [RadarPipeline(wf, _as_settings(s)) for s in settings_list]
    tols = [tolerances(wf, p.settings) for p in pipes]
    n = getattr(source, "n_frames", None)
    if max_frames is not None:
        n = max_frames if n is None else min(n, max_frames)
    full = getattr(source, "frames_full", None) or source._frames_full
    for i, (t, raw, truth, all_truth) in enumerate(full(n)):
        if i == 0 and warmup:
            # Warm-up on the first dwell, timed separately: some stages do one-off
            # work on their first call (building threshold tables for the CFAR's
            # training-cell counts, a plugin loading a model ...). Folding that into
            # mean_ms would make a stage look slower than it is in steady state and
            # make the result depend on which chain ran first. It is reported on its
            # own as ``summary["warmup_ms"]`` (first-call cost minus nothing: the
            # whole first call), so a slow set-up is still visible.
            for k, p in enumerate(pipes):
                t0 = time.perf_counter()
                p.process(raw)
                if warmup_ms is not None:
                    warmup_ms[k] = 1e3 * (time.perf_counter() - t0)
                p.frame_index = 0
        out = []
        for p, (rt, vt) in zip(pipes, tols):
            t0 = time.perf_counter()
            fr = p.process(raw)
            ms = 1e3 * (time.perf_counter() - t0)
            out.append((fr, score_frame(fr, truth, all_truth, rt, vt, i, t, ms)))
        yield i, t, truth, all_truth, out


def _tracking_parts(track):
    """``track`` (True or a dict of tracker kwargs, optional keys ``"tracker"`` for the tracker's name
    and ``"scorer"`` for TrackScorer kwargs) -> (tracker kwargs, scorer kwargs), or None when off."""
    if track is None or track is False:
        return None
    if track is True:
        return {}, {}
    if isinstance(track, dict):
        kw = dict(track)
        return kw, dict(kw.pop("scorer", {}) or {})
    raise TypeError(
        "track must be False, True, or a dict of tracker keyword arguments "
        "(optionally with 'tracker': 'gnn' or 'radarbench' and 'scorer': {...} for TrackScorer)"
    )


def _tracking_truth(source, all_truth):
    """Truth for the track scorer. The scenario's own CartesianTarget objects are
    passed when it has them: they carry the full 2-D velocity (vx, vy), so the
    scorer can check a track's 2-D velocity, not only its radial (Doppler) part.
    Polar targets are passed as their mid-dwell snapshots (radial velocity only)."""
    if all_truth is None:
        return None
    orig = {getattr(tg, "label", None): tg for tg in getattr(source, "targets", []) or []}
    return [orig[x.label] if isinstance(orig.get(x.label), CartesianTarget) else x for x in all_truth]


def _run_many(source, settings_list, max_frames, keep_frames, progress, stop, warmup=True, track=None):
    settings_list = [_as_settings(s) for s in settings_list]
    runs = [ChainRun(source.name, s, [], [], [], [], []) for s in settings_list]
    parts = _tracking_parts(track)
    trackers = scorers = None
    if parts is not None:
        import copy

        from .tracking import TrackScorer
        from .tracking_gnn import DEFAULT_TRACKER, make_tracker

        kw = dict(parts[0])
        name = kw.pop("tracker", DEFAULT_TRACKER)
        trackers = [make_tracker(name, **kw) for _ in settings_list]
        scorers = [TrackScorer(**parts[1]) for _ in settings_list]
    n_total = getattr(source, "n_frames", None)
    if max_frames is not None:
        n_total = max_frames if n_total is None else min(n_total, max_frames)
    stopped = False
    warm = [float("nan")] * len(settings_list)
    gen = _iter_chains(source, settings_list, max_frames, warmup, warm)
    while True:
        if stop is not None and stop():
            stopped = True
            break
        try:
            i, t, truth, all_truth, outs = next(gen)
        except StopIteration:
            break
        for run, (fr, sc) in zip(runs, outs):
            if keep_frames == "full":
                run.frames.append(fr)
            elif keep_frames == "light":
                run.frames.append(_light(fr))
            run.scores.append(sc)
            run.truth.append(truth)
            run.all_truth.append(all_truth)
            run.times.append(t)
        if trackers is not None:  # tracking is not part of the timed pipeline (ms)
            tt = _tracking_truth(source, all_truth)
            for k, (run, (fr, _sc)) in enumerate(zip(runs, outs)):
                tracks = trackers[k].update(fr.detections, t)
                run.tracks.append(copy.deepcopy(list(tracks)))
                if tt is not None:
                    scorers[k].add(t, tracks, tt)
        if progress is not None:
            if len(outs) == 1:
                progress(i, n_total, outs[0][0], outs[0][1], truth)
            else:
                progress(i, n_total, tuple(o[0] for o in outs), tuple(o[1] for o in outs), truth)
    gen.close()
    for k, (run, w) in enumerate(zip(runs, warm)):
        if scorers is not None and scorers[k].frames:
            run.track_summary = scorers[k].summary()
        run.summary = summarize(run.scores, source.waveform, run.settings, run.track_summary)
        run.summary["warmup_ms"] = w  # first-call time (one-off set-up included), NaN without warm-up
        run.stopped = stopped
    return runs


def run_chain(
    source,
    settings=None,
    *,
    max_frames: int | None = None,
    keep_frames: str = "light",
    progress: Callable | None = None,
    stop: Callable[[], bool] | None = None,
    warmup: bool = True,
    track=False,
) -> ChainRun:
    """Run one processing chain over a Scenario or FileSource and score it.

    ``settings``: PipelineSettings, a dict of its fields, or a spec string like
    ``"cfar=os,angle=mvdr"``. ``keep_frames``: "light" (default; frames
    without the complex rd_cube), "full", or "none". ``progress(i, n, frame,
    score, truth)`` is called after every dwell (``n`` may be None for files);
    ``stop()`` returning True ends the run early (``run.stopped`` is then True).
    ``warmup``: process dwell 0 once untimed first, so one-off set-up costs
    (cached threshold tables ...) do not distort ``mean_ms``.
    ``track``: True (the default tracker, :class:`~radarbench.tracking_gnn.GNNTracker`, the port of
    Stone Soup's GNN tracker) or a dict of tracker keyword arguments (plus optional ``"tracker":
    "radarbench"`` for RadarBench's own :class:`~radarbench.tracking.Tracker`, and ``"scorer": {...}`` for
    :class:`~radarbench.tracking.TrackScorer`) also runs a tracker on each dwell's
    detections and scores the tracks against truth: OSPA/GOSPA, ID switches,
    fragmentations, purity, false tracks, time to confirm, and track position,
    radial-velocity and 2-D velocity errors (``summary["tracking"]``).
    """
    if keep_frames not in ("light", "full", "none"):
        raise ValueError("keep_frames must be 'light', 'full' or 'none'")
    return _run_many(source, [settings], max_frames, keep_frames, progress, stop, warmup, track)[0]


_ROWS = [  # (summary key, label, format, which direction is better)
    ("pd", "Pd (fraction of targets found)", "{:.3f}", +1),
    ("false_per_frame", "false alarms / frame", "{:.2f}", -1),
    ("range_rmse", "range RMSE (m)", "{:.3f}", -1),
    ("velocity_rmse", "velocity RMSE, Doppler vs truth (m/s)", "{:.3f}", -1),
    ("ground_velocity_rmse", "ground velocity RMSE, ego-comp. (m/s)", "{:.3f}", -1),
    ("angle_rmse", "angle RMSE (deg)", "{:.2f}", -1),
    ("mean_ms", "time / frame (ms)", "{:.1f}", -1),
]


_TRACK_ROWS = [  # rows from summary["tracking"] (TrackScorer), shown when both chains tracked
    ("ospa", "  OSPA (m, lower = better)", "{:.2f}", -1),
    ("gospa", "  GOSPA (m)", "{:.2f}", -1),
    ("id_switches", "  ID switches", "{:.0f}", -1),
    ("fragmentations", "  fragmentations", "{:.0f}", -1),
    ("track_purity", "  track purity", "{:.3f}", +1),
    ("false_tracks_per_frame", "  false tracks / frame", "{:.2f}", -1),
    ("mean_time_to_confirm", "  mean time to confirm (s)", "{:.2f}", -1),
    ("position_rmse", "  track position RMSE (m)", "{:.3f}", -1),
    ("radial_velocity_rmse", "  track radial-velocity RMSE (m/s)", "{:.3f}", -1),
    ("velocity_rmse_2d", "  track 2-D velocity RMSE (m/s)", "{:.3f}", -1),
]


def _fmt(v, f):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f.format(v)


def compare_table(sa: dict, sb: dict, labels=("A", "B")) -> str:
    """Plain-text side-by-side table of two summaries, with the better side marked."""
    w = 40
    lines = [f"{'metric':<{w}}{labels[0]:>12}{labels[1]:>12}  better", "-" * (w + 32)]
    rows = list(_ROWS) + [(("pd_per_target", k), f"  Pd {k}", "{:.2f}", +1) for k in sa.get("pd_per_target", {})]
    for key, label, f, sign in rows:
        if isinstance(key, tuple):
            a, b = sa[key[0]].get(key[1]), sb.get(key[0], {}).get(key[1])
        else:
            a, b = sa.get(key), sb.get(key)
            if key == "ground_velocity_rmse" and a is None and b is None:
                continue  # only a radar on a moving platform has a ground velocity row
        better = ""
        if a is not None and b is not None and not (math.isnan(a) or math.isnan(b)):
            ta, tb = float(f.format(a)), float(f.format(b))
            if key != "mean_ms" and ta != tb:
                better = labels[0] if (ta - tb) * sign > 0 else labels[1]
            elif key == "mean_ms" and abs(a - b) > 0.2 * max(a, b):  # timing is noisy: need 20 %
                better = labels[0] if a < b else labels[1]
        lines.append(f"{label:<{w}}{_fmt(a, f):>12}{_fmt(b, f):>12}  {better}")
    ta, tb = sa.get("tracking"), sb.get("tracking")
    if ta is not None and tb is not None:
        lines.append("tracks (after the tracker)")
        for key, label, f, sign in _TRACK_ROWS:
            a, b = ta.get(key), tb.get(key)
            better = ""
            if a is not None and b is not None and not (math.isnan(a) or math.isnan(b)):
                fa, fb = float(f.format(a)), float(f.format(b))
                if fa != fb:
                    better = labels[0] if (fa - fb) * sign > 0 else labels[1]
            lines.append(f"{label:<{w}}{_fmt(a, f):>12}{_fmt(b, f):>12}  {better}")
    lines.append(f"{'frames':<{w}}{sa['n_frames']:>12}{sb['n_frames']:>12}")
    return "\n".join(lines)


def compare(
    source,
    settings_a=None,
    settings_b=None,
    *,
    labels=("A", "B"),
    max_frames: int | None = None,
    keep_frames: str = "light",
    progress: Callable | None = None,
    stop: Callable[[], bool] | None = None,
    warmup: bool = True,
    track=False,
) -> dict:
    """Run chains A and B over *the same* dwells and compare them.

    Returns ``{"a": summary_a, "b": summary_b, "table": str, "runs": (run_a, run_b)}``.
    ``progress(i, n, (frame_a, frame_b), (score_a, score_b), truth)`` is called per dwell.
    ``track`` as in :func:`run_chain` (each chain gets its own, identical tracker).
    """
    ra, rb = _run_many(source, [settings_a, settings_b], max_frames, keep_frames, progress, stop, warmup, track)
    return {"a": ra.summary, "b": rb.summary, "table": compare_table(ra.summary, rb.summary, labels), "runs": (ra, rb)}


# --------------------------------------------------------------------------
# preset scenarios
# --------------------------------------------------------------------------


def _fmcw77(n_rx=8, n_chirps=128):
    # 256 samples at 10 MHz span 25.6 us of the 1.2 GHz / 40 us chirp = 768 MHz -> 19.5 cm range bins; 50 us chirp
    # period -> +/-19.5 m/s, 0.3 m/s bins
    return FMCW(
        fc=77e9,
        bandwidth=1.2e9,
        chirp_duration=40e-6,
        idle_time=10e-6,
        sample_rate=10e6,
        n_samples=256,
        n_chirps=n_chirps,
        n_rx=n_rx,
    )


_HW77 = RadarHardware(tx_power_w=0.016, tx_gain_db=10, rx_gain_db=10, noise_figure_db=14, system_loss_db=3)


def _street():
    return Scenario(
        "street_77ghz",
        "77 GHz FMCW sensor on a street: a crossing car, a pedestrian, a cyclist and a parked car "
        "(stationary, not scored). Easy: every mover is well above noise.",
        _fmcw77(),
        [
            CartesianTarget(x=-15, y=35, vx=8, vy=-2, rcs=10, label="car"),
            CartesianTarget(x=5, y=12, vx=-0.5, vy=1.2, rcs=1.0, label="pedestrian"),
            Target(range=22, velocity=4.5, angle_deg=20, rcs=2.0, label="cyclist"),
            Target(range=18, velocity=0.0, angle_deg=-25, rcs=10, label="parked car"),
        ],
        _HW77,
        n_frames=12,
        frame_period=0.1,
        seed=1,
    )


def _crowded():
    return Scenario(
        "crowded_street_77ghz",
        "Busy street, 11 movers: two pedestrians 0.6 m apart at almost the same speed, two cars "
        "1.2 m apart, a faint child on a bike beside them, a walker next to a big bus, a jogger, a "
        "scooter, plus parked cars and a lamp post. Close pairs sit in each other's CFAR training "
        "cells, so a strong neighbour can hide a weak target (masking).",
        _fmcw77(),
        [
            Target(range=15.0, velocity=1.2, angle_deg=-8, rcs=1.0, label="pedestrian A"),
            Target(range=15.6, velocity=1.3, angle_deg=6, rcs=1.0, label="pedestrian B"),
            Target(range=32.0, velocity=-9.0, angle_deg=3, rcs=10, label="car A"),
            Target(range=33.2, velocity=-9.4, angle_deg=-4, rcs=10, label="car B"),
            Target(range=40.0, velocity=1.8, angle_deg=-10, rcs=30, label="bus"),
            Target(range=38.9, velocity=1.4, angle_deg=-14, rcs=0.5, label="walker by bus"),
            Target(range=22.0, velocity=4.5, angle_deg=18, rcs=2.0, label="cyclist"),
            Target(range=9.0, velocity=-2.8, angle_deg=-20, rcs=1.0, label="jogger"),
            Target(range=31.2, velocity=-8.7, angle_deg=9, rcs=0.3, label="child on bike"),
            Target(range=27.0, velocity=-5.5, angle_deg=25, rcs=1.0, label="scooter"),
            Target(range=36.0, velocity=-6.5, angle_deg=-2, rcs=1.0, label="motorbike"),
            Target(range=18.0, velocity=0.0, angle_deg=-25, rcs=10, label="parked car 1"),
            Target(range=24.0, velocity=0.0, angle_deg=-28, rcs=10, label="parked car 2"),
            Target(range=12.0, velocity=0.0, angle_deg=30, rcs=3, label="lamp post"),
        ],
        _HW77,
        n_frames=8,
        frame_period=0.1,
        seed=2,
    )


def _mimo():
    base = _fmcw77(n_rx=4, n_chirps=192)  # 3 TX take turns -> 64 chirps per TX
    return Scenario(
        "mimo_77ghz",
        "77 GHz TDM-MIMO (3 TX x 4 RX = 12 virtual channels) in a car park: walkers, a cyclist and a "
        "slowly reversing car spread in angle. Unambiguous speed is only +/-6.5 m/s (TX take turns).",
        TDMMIMO(base, n_tx=3),
        [
            Target(range=10, velocity=1.4, angle_deg=-30, rcs=1.0, label="walker left"),
            Target(range=14, velocity=-1.1, angle_deg=12, rcs=1.0, label="walker right"),
            Target(range=25, velocity=4.0, angle_deg=35, rcs=2.0, label="cyclist"),
            Target(range=20, velocity=-2.5, angle_deg=-5, rcs=10, label="reversing car"),
            Target(range=30, velocity=0.0, angle_deg=20, rcs=20, label="wall"),
        ],
        _HW77,
        n_frames=8,
        frame_period=0.1,
        seed=3,
    )


def _marine():
    radar = Pulsed(
        fc=3.05e9, pulse=LFMPulse(width=10e-6, bandwidth_hz=5e6), pri=100e-6, n_pulses=128, sample_rate=5e6, n_rx=4
    )
    hw = RadarHardware(tx_power_w=20, tx_gain_db=25, rx_gain_db=25, noise_figure_db=4, system_loss_db=4)
    return Scenario(
        "marine_3ghz",
        "3 GHz (S-band) pulsed radar with a 10 us chirped pulse watching boats: a small boat, a ship, "
        "a jet ski and a buoy (stationary). 30 m range bins, 3.8 m/s velocity bins; strong ships leave "
        "range sidelobes that a CFAR may report as false alarms.",
        radar,
        [
            Target(range=4000, velocity=-8, angle_deg=10, rcs=10, label="small boat"),
            Target(range=9000, velocity=6, angle_deg=-20, rcs=300, label="ship"),
            Target(range=2500, velocity=14, angle_deg=30, rcs=1, label="jet ski"),
            Target(range=3000, velocity=0, angle_deg=0, rcs=100, label="buoy"),
        ],
        hw,
        n_frames=6,
        frame_period=1.0,
        seed=4,
    )


def _traffic_cw():
    return Scenario(
        "traffic_cw_24ghz",
        "24 GHz CW Doppler traffic sensor (speed only, no range): an approaching car, a truck, a "
        "receding cyclist, and a pole (stationary). Targets are separated by speed alone.",
        CWDoppler(fc=24.125e9, sample_rate=40e3, n_samples=4096, n_rx=4),
        [
            Target(range=70, velocity=-25, angle_deg=5, rcs=10, label="car"),
            Target(range=90, velocity=-18, angle_deg=-3, rcs=40, label="truck"),
            Target(range=30, velocity=6, angle_deg=-15, rcs=1, label="cyclist"),
            Target(range=20, velocity=0, angle_deg=0, rcs=10, label="pole"),
        ],
        RadarHardware(tx_power_w=0.02, tx_gain_db=15, rx_gain_db=15, noise_figure_db=10, system_loss_db=3),
        n_frames=8,
        frame_period=0.2,
        seed=5,
    )


def _weak():
    return Scenario(
        "weak_target_77ghz",
        "Two faint movers near the detection limit (about -36 dB per raw sample, roughly 12 dB after the "
        "range FFT, Doppler FFT and summing 8 channels): a far pedestrian and a small cyclist. "
        "Pd is only about 0.6, so every dB of detector sensitivity shows.",
        _fmcw77(),
        [
            Target(range=38, velocity=1.3, angle_deg=-12, snr_db=-36.0, label="far pedestrian"),
            Target(range=26, velocity=-4.0, angle_deg=15, snr_db=-36.5, label="small cyclist"),
        ],
        None,
        n_frames=20,
        frame_period=0.1,
        seed=6,
    )


def _slow():
    return Scenario(
        "slow_walkers_77ghz",
        "People strolling almost straight across the beam, so their radial speed is tiny "
        "(0.4-1.5 m/s), next to a big stationary wall. Clutter-filter trade-offs: with no filter the "
        "wall's spread-out energy hides a walker; the mean-subtraction notch leaves a faint mirror-image "
        "ghost of the slowest walker; MTI cancellers attenuate slow walkers (but here they are strong "
        "enough to survive).",
        _fmcw77(),
        [
            Target(range=11, velocity=0.4, angle_deg=-15, rcs=1.0, label="stroller 0.4 m/s"),
            Target(range=16, velocity=-0.8, angle_deg=10, rcs=1.0, label="walker 0.8 m/s"),
            Target(range=21, velocity=1.5, angle_deg=25, rcs=1.0, label="walker 1.5 m/s"),
            Target(range=14, velocity=0.0, angle_deg=0, rcs=100, label="wall"),
        ],
        _HW77,
        n_frames=10,
        frame_period=0.1,
        seed=7,
    )


def _street_clutter():
    from .clutter import SurfaceClutter

    return Scenario(
        "ground_clutter_street_77ghz",
        "77 GHz FMCW sensor on a 3 m pole looking down a street. Besides a crossing car, a pedestrian "
        "and a cyclist, the radar now hears the ground itself: every patch of road, kerb and verge reflects "
        "a little, so the zero-speed row of the range-Doppler map fills with clutter that is strongest close "
        "in (steeper look-down angle) and flickers with spiky (Weibull) statistics. Leaves and grass moving "
        "in a 6 m/s breeze smear it over a few cm/s. A clutter filter must remove that ridge without "
        "removing slow walkers, and a CFAR must not mistake its spikes for targets.",
        _fmcw77(),
        [
            CartesianTarget(x=-15, y=35, vx=8, vy=-2, rcs=10, label="car"),
            CartesianTarget(x=5, y=12, vx=-0.5, vy=1.2, rcs=1.0, label="pedestrian"),
            Target(range=22, velocity=4.5, angle_deg=20, rcs=2.0, label="cyclist"),
            Target(range=18, velocity=0.0, angle_deg=-25, rcs=10, label="parked car"),
        ],
        _HW77,
        n_frames=10,
        frame_period=0.1,
        seed=11,
        effects=[
            SurfaceClutter(
                radar_height=3.0,
                surface="land",
                gamma_db="urban",
                wind_mps=6.0,
                distribution="weibull",
                shape=1.5,
                azimuth_beamwidth_deg=60.0,
                r_min=5.0,
                seed=11,
                hardware=_HW77,
            )
        ],
    )


def _harbour_sea():
    from .clutter import SEA_STATE_WIND_MPS, SurfaceClutter

    # 9.4 GHz FMCW: 512 samples at 10 MHz span 51 us of the 150 MHz / 200 us chirp -> 38 MHz sampled, 3.9 m range
    # bins out to 2 km; 220 us chirp period x 128 chirps -> +/-36 m/s, 0.57 m/s velocity bins
    radar = FMCW(
        fc=9.4e9,
        bandwidth=150e6,
        chirp_duration=200e-6,
        idle_time=20e-6,
        sample_rate=10e6,
        n_samples=512,
        n_chirps=128,
        n_rx=2,
    )
    hw = RadarHardware(tx_power_w=1.0, tx_gain_db=28, rx_gain_db=28, noise_figure_db=5, system_loss_db=4)
    return Scenario(
        "sea_clutter_harbour_9ghz",
        "9.4 GHz FMCW marine radar 15 m up on a harbour wall, looking over sea state 3 (moderate waves, about "
        "7 m/s wind). The sea returns spiky K-distributed clutter: most range cells are calm but a few "
        "breaking wave crests flare up, much more often than plain noise would, so a CFAR tuned for noise "
        "gives far more false alarms. The waves also drift and spread the clutter over about +/-1 m/s. "
        "Boats to find: a small fishing boat, a ferry, a kayak (tiny and slow), and a moored buoy "
        "(stationary, not scored). 3.9 m range bins, 0.57 m/s velocity bins.",
        radar,
        [
            Target(range=900, velocity=-4.0, angle_deg=8, rcs=5, label="fishing boat"),
            Target(range=1500, velocity=6.0, angle_deg=-15, rcs=200, label="ferry"),
            Target(range=700, velocity=1.2, angle_deg=20, rcs=0.5, label="kayak"),
            Target(range=1100, velocity=0.0, angle_deg=-5, rcs=2, label="buoy"),
        ],
        hw,
        n_frames=8,
        frame_period=0.5,
        seed=12,
        effects=[
            SurfaceClutter(
                radar_height=15.0,
                surface="sea",
                sea_state=3,
                polarization="H",
                distribution="k",
                shape=1.0,
                texture_time_corr=2.0,
                wind_mps=SEA_STATE_WIND_MPS[3],
                mean_v=0.5,
                azimuth_beamwidth_deg=3.0,
                earth="4/3",
                r_min=300.0,
                r_max=1900.0,
                seed=12,
                hardware=hw,
            )
        ],
    )


def _rain():
    from .clutter import RainClutter

    radar = _fmcw77()
    return Scenario(
        "rain_77ghz",
        "77 GHz FMCW sensor in heavy rain (25 mm/h). Raindrops fill the whole beam, so instead of points the "
        "radar sees a faint, wide smear of echo at every range, moving with the wind (about 3 m/s away from "
        "the radar) and spread in speed by gusts and turbulence. It raises the floor a CFAR must sit "
        "above, and unlike ground clutter it is not at zero speed, so a zero-speed clutter filter does "
        "not remove it. Targets: a car approaching, a cyclist and a person walking under an umbrella.",
        radar,
        [
            Target(range=35, velocity=-9.0, angle_deg=4, rcs=10, label="car"),
            Target(range=20, velocity=3.5, angle_deg=-12, rcs=2.0, label="cyclist"),
            Target(range=12, velocity=1.3, angle_deg=15, rcs=1.0, label="walker"),
        ],
        _HW77,
        n_frames=10,
        frame_period=0.1,
        seed=13,
        effects=[
            RainClutter(
                rain_rate_mm_h=25.0,
                r_min=2.0,
                r_max=48.0,
                az_beamwidth_deg=60.0,
                el_beamwidth_deg=15.0,
                wind_radial=3.0,
                seed=13,
                hardware=_HW77,
            )
        ],
    )


def _xband_fmcw():
    # 10 GHz FMCW: 256 samples at 5 MHz span 51 us of the 150 MHz / 100 us chirp -> 77 MHz sampled, 1.95 m range
    # bins out to 500 m; 120 us chirp period -> +/-62 m/s, 0.97 m/s velocity bins
    return FMCW(
        fc=10e9,
        bandwidth=150e6,
        chirp_duration=100e-6,
        idle_time=20e-6,
        sample_rate=5e6,
        n_samples=256,
        n_chirps=128,
        n_rx=4,
    )


def _water_multipath():
    from .multipath import Multipath, Surface

    hw = RadarHardware(tx_power_w=0.001, tx_gain_db=20, rx_gain_db=20, noise_figure_db=8, system_loss_db=4)
    return Scenario(
        "low_boat_multipath_10ghz",
        "10 GHz radar 4 m above calm sea watching a small boat 1.5 m above the water come in from 150 m. "
        "Every echo also bounces off the water, so the radar hears the boat along a direct path and along "
        "a mirror path below the surface. The two copies add or cancel depending on the path difference, "
        "so the boat fades in and out with range (deep fades near 133 m and 100 m, where the extra path is "
        "a whole number of wavelengths) and its measured elevation is pulled toward the horizon. A buoy "
        "(stationary, not scored) floats nearby.",
        _xband_fmcw(),
        [
            CartesianTarget(x=8.0, y=150.0, vy=-6.0, z=-2.5, rcs=0.5, label="small boat"),
            CartesianTarget(x=-20.0, y=90.0, z=-3.5, rcs=1.0, label="buoy"),
        ],
        hw,
        n_frames=20,
        frame_period=0.5,
        seed=8,
        effects=[Multipath(radar_height=4.0, surface=Surface("sea", rms_height=0.05), polarization="H")],
    )


def _moving_car():
    from .clutter import SurfaceClutter
    from .platform import Box, MovingRadarScenario, Platform, WorldTarget

    # the car starts at the origin heading North (+y) at 12 m/s, drives straight for 0.4 s, then bears gently
    # left at 4 deg/s; the radar sits on the front bumper (2 m ahead of the car's reference point, 0.5 m up)
    car = Platform.turning_car(
        speed=12.0, turn_rate_deg_s=4.0, straight_before=0.4, height=0.5, lever_arm=(0.0, 2.0, 0.0)
    )
    van = Box(centre=(-3.6, 18.6, 1.2), size=(2.0, 5.2, 2.4))  # parked on the left, rear face at y = 16
    return MovingRadarScenario(
        "moving_car_traffic_77ghz",
        "77 GHz FMCW radar on the front bumper of a car driving at 12 m/s (43 km/h) down a street, bearing "
        "gently left. Because the radar itself moves, nothing stands still in its data: every parked car "
        "approaches at about -12 m/s times the cosine of its angle (v_r = -v_car . u, the 'clutter ridge'), "
        "and the road surface fills that same ridge with ground clutter. Moving road users sit off the "
        "ridge: a car crossing ahead, a cyclist riding the same way (slower than us, so it closes at about "
        "-7 m/s) and a pedestrian who steps out from behind a parked van (hidden at first: radar waves do "
        "not pass through the van, which also hides the crossing car for the last few frames). Truth gives each "
        "object's radial velocity relative to the radar AND "
        "its ground velocity, so the score shows whether the chain gets both right. 19.5 cm range bins, "
        "0.3 m/s velocity bins.",
        _fmcw77(),
        [
            WorldTarget((3.6, 17.0, 0.6), rcs=10, label="parked car right 1"),
            WorldTarget((3.6, 26.0, 0.6), rcs=10, label="parked car right 2"),
            WorldTarget((3.6, 35.0, 0.6), rcs=10, label="parked car right 3"),
            WorldTarget((-3.6, 16.0, 0.8), rcs=20, label="parked van"),
            WorldTarget((-26.0, 42.0, 0.6), (9.0, 0.0, 0.0), rcs=10, label="crossing car"),
            WorldTarget((1.6, 21.0, 1.0), (0.0, 5.0, 0.0), rcs=2.0, label="cyclist"),
            WorldTarget((-3.9, 22.0, 1.0), (1.4, 0.0, 0.0), rcs=1.0, label="pedestrian behind van"),
        ],
        _HW77,
        n_frames=10,
        frame_period=0.1,
        seed=21,
        effects=[
            SurfaceClutter(
                platform_velocity=car,
                surface="land",
                gamma_db="grass",
                wind_mps=3.0,
                azimuth_beamwidth_deg=60.0,
                r_min=4.0,
                seed=21,
                hardware=_HW77,
            )
        ],
        platform=car,
        blockers=[van],
        field_of_view_deg=120.0,
    )


def _ship_radar():
    # 9.4 GHz FMCW: 3.9 m range bins out to 2 km, 0.57 m/s velocity bins (+/-36 m/s), 2 receivers
    return FMCW(
        fc=9.4e9,
        bandwidth=150e6,
        chirp_duration=200e-6,
        idle_time=20e-6,
        sample_rate=10e6,
        n_samples=512,
        n_chirps=128,
        n_rx=2,
    )


_HW_SHIP = RadarHardware(tx_power_w=1.0, tx_gain_db=28, rx_gain_db=28, noise_figure_db=5, system_loss_db=4)


def _harbour_boat_parts():
    from .clutter import SEA_STATE_WIND_MPS, SurfaceClutter
    from .multipath import Multipath, Surface
    from .platform import Platform, WorldTarget

    # a patrol boat heading North at 4 m/s, radar 12 m up its mast; waves roll it 6 deg (8 s period),
    # pitch it 2 deg (6 s) and lift it 0.5 m (7 s)
    boat = Platform.ship(
        position=(0.0, 0.0, 0.0),
        speed=4.0,
        yaw_deg=0.0,
        roll_deg=6.0,
        roll_period=8.0,
        pitch_deg=2.0,
        pitch_period=6.0,
        heave_m=0.5,
        heave_period=7.0,
        phases_deg=(0, 40, 80),
        lever_arm=(0.0, 0.0, 12.0),
    )
    targets = [
        WorldTarget((90.0, 900.0, 1.5), (0.0, -4.0, 0.0), rcs=5, label="fishing boat"),
        WorldTarget((-420.0, 1500.0, 4.0), (5.0, 0.0, 0.0), rcs=200, label="ferry"),
        WorldTarget((230.0, 700.0, 0.5), (0.0, 1.2, 0.0), rcs=0.5, label="kayak"),
        WorldTarget((-100.0, 1100.0, 1.0), rcs=2, label="buoy"),
    ]
    effects = [
        SurfaceClutter(
            platform_velocity=boat,
            surface="sea",
            sea_state=3,
            polarization="H",
            distribution="k",
            shape=1.0,
            texture_time_corr=2.0,
            wind_mps=SEA_STATE_WIND_MPS[3],
            mean_v=0.5,
            azimuth_beamwidth_deg=3.0,
            earth="4/3",
            r_min=300.0,
            r_max=1900.0,
            seed=22,
            hardware=_HW_SHIP,
        ),
        Multipath(radar_height=boat, surface=Surface("sea", rms_height=0.1), polarization="H"),
    ]
    return boat, targets, effects


def _rolling_boat():
    from .platform import MovingRadarScenario

    boat, targets, effects = _harbour_boat_parts()
    return MovingRadarScenario(
        "rolling_boat_harbour_9ghz",
        "9.4 GHz FMCW radar 12 m up the mast of a patrol boat moving at 4 m/s through a harbour in moderate "
        "waves (sea state 3). The waves roll the boat 6 deg, pitch it 2 deg and lift it 0.5 m, and because "
        "the radar sits high on the mast, the roll swings it sideways by up to about 1 m/s. So everything "
        "seen, even the moored buoy, shows a radial velocity of minus the radar's own motion along the line "
        "of sight, which changes from frame to frame as the boat rocks. The sea itself returns spiky "
        "K-distributed clutter, and every echo also arrives a second time after bouncing off the water "
        "(multipath), whose strength depends on the mast height as it heaves. Boats: a fishing boat, a "
        "ferry, a kayak (tiny and slow) and the moored buoy. Scores report radial velocity relative to the "
        "radar and ground velocity. 3.9 m range bins, 0.57 m/s velocity bins.",
        _ship_radar(),
        targets,
        _HW_SHIP,
        n_frames=8,
        frame_period=0.5,
        seed=22,
        effects=effects,
        platform=boat,
    )


def _rotating_boat():
    from .platform import MovingRadarScenario
    from .scanning import Scan

    boat, targets, effects = _harbour_boat_parts()
    radar = _ship_radar()
    return MovingRadarScenario(
        "rotating_radar_boat_9ghz",
        "The same rocking patrol boat, but its radar antenna now sweeps: it turns at 12 rpm (72 deg/s) "
        "back and forth over +/-30 deg around the bow with a 5 deg wide beam (starting 8 deg left of the bow, "
        "on the buoy). A boat is only heard while "
        "the beam passes over it, for about 70 ms (2-3 dwells) per sweep, so each target comes and goes; "
        "the truth of a frame lists only the boats inside the beam, with their angle measured from the beam's "
        "centre (what the two receivers can see). Sea clutter and multipath as before; the sea clutter's "
        "Doppler follows the direction the beam points. 3.9 m range bins, 0.57 m/s velocity bins.",
        radar,
        targets,
        _HW_SHIP,
        n_frames=30,
        frame_period=radar.dwell_time,
        seed=23,
        effects=effects,
        platform=boat,
        scan=Scan.rotating(rpm=12.0, beamwidth_deg=5.0, sector_deg=(-30.0, 30.0), start_deg=-8.0),
    )


def _radar_street():
    from .interference import radar_street_scenario

    return radar_street_scenario()


class _Scenarios(dict):
    """Preset scenarios by name; each lookup returns a fresh Scenario object."""

    _factories = {
        f().name: f
        for f in (
            _street,
            _crowded,
            _mimo,
            _marine,
            _traffic_cw,
            _weak,
            _slow,
            _water_multipath,
            _street_clutter,
            _harbour_sea,
            _rain,
            _moving_car,
            _rolling_boat,
            _rotating_boat,
            _radar_street,
        )
    }

    def __init__(self):
        super().__init__({k: None for k in self._factories})

    def __getitem__(self, name):
        try:
            return self._factories[name]()
        except KeyError:
            raise KeyError(f"no scenario {name!r}; choose from {list(self._factories)}") from None

    def get(self, name, default=None):
        return self[name] if name in self._factories else default

    def values(self):
        return [self[k] for k in self]

    def items(self):
        return [(k, self[k]) for k in self]


SCENARIOS = _Scenarios()
"""Preset scenarios: ``SCENARIOS["street_77ghz"]``; ``list(SCENARIOS)`` gives the names."""
