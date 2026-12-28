"""Running chains A and B on a source, with or without a window."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable

import numpy as np

from .chain import ChainSpec, custom_kinds
from .geometry import ambiguity_note, truth_with_velocity
from .plugins import PluginManager, PluginRunError, available, default_plugin_dir, explain_error
from .scores import fmt, format_table, paired_errors, verdict
from .sources import MapSource, get_scenario
from .tracks import ChainTracker, format_track_table, tracking_summary


def _map_detections(power, mask, noise, ra, va, max_detections):
    """Detections from CFAR hits on a ready-made map (no channels: angle 0), with sub-bin interpolation."""
    from ..detection import Detection, parabolic_offset

    n_d, n_r = power.shape
    db = 10 * np.log10(np.maximum(power, 1e-30))
    dr = ra[1] - ra[0] if len(ra) > 1 else 0.0
    dv = va[1] - va[0] if len(va) > 1 else 0.0
    idx = np.argwhere(mask)
    idx = idx[np.argsort(power[mask])[::-1]]
    if max_detections is not None:
        idx = idx[:max_detections]
    out = []
    for d, r in idx:
        d, r = int(d), int(r)
        r_off = parabolic_offset(db[d, r - 1], db[d, r], db[d, r + 1]) if 0 < r < n_r - 1 else 0.0
        v_off = parabolic_offset(db[(d - 1) % n_d, r], db[d, r], db[(d + 1) % n_d, r]) if n_d > 2 else 0.0
        snr = float(10 * np.log10(max(power[d, r], 1e-30) / max(float(noise[d, r]), 1e-30)))
        out.append(
            Detection(float(ra[r] + r_off * dr), float(va[d] + v_off * dv), 0.0, snr, float(power[d, r]), r, d, 0.0)
        )
    return out


def run_map_compare(source: MapSource, spec_a: ChainSpec, spec_b: ChainSpec, progress=None, stop=None) -> dict:
    """Run the stages of A and B that still apply to a :class:`MapSource`.

    ``progress(i, None, (frame_a, frame_b), (score_a, score_b), None)`` like
    :func:`radarbench.bench.compare`; frames are :class:`radarbench.pipeline.FrameResult`
    with ``power`` None for detection-only data and ``extras["device_detections"]``,
    ``extras["device_tracks"]`` and ``extras["tracks"]`` (radarbench tracker, per chain).
    Returns ``{"a": summary, "b": summary}`` (no truth: detections and timing only).
    """

    from .. import registry
    from ..bench import FrameScore, summarize
    from ..cfar import CFARResult
    from ..detection import local_maxima
    from ..pipeline import FrameResult

    settings = [sp.to_settings() for sp in (spec_a, spec_b)]
    fns = [
        (
            registry.resolve("cfar", s.cfar_method),
            None if s.detection_filter is None else registry.resolve("detections", s.detection_filter),
        )
        for s in settings
    ]
    trackers = [ChainTracker(sp.association, sp.motion, tracker=sp.tracker) for sp in (spec_a, spec_b)]
    scores = ([], [])
    for i, mf in enumerate(source.maps()):
        if stop is not None and stop():
            break
        frames, scs = [], []
        for k, (s, (cfar_fn, filt_fn)) in enumerate(zip(settings, fns)):
            t0 = time.perf_counter()
            extras = {"device_detections": mf.detections, "device_tracks": mf.tracks}
            if mf.power is not None:
                power, ra, va = np.asarray(mf.power, float), np.asarray(mf.range_axis), np.asarray(mf.velocity_axis)
                guard, train = tuple(s.cfar_guard), tuple(s.cfar_train)
                if power.shape[1] == 1:
                    guard, train = (guard[0], 0), (max(train[0], 8), 0)
                ctx = registry.StageContext(source.waveform, s, ra, va, 1, None, None, i, guard, train, None, None)
                out = cfar_fn(power, ctx)
                if isinstance(out, CFARResult):
                    mask, thr, noise = np.asarray(out.mask, bool), np.asarray(out.threshold, float), out.noise
                else:
                    mask = np.asarray(out, bool)
                    thr = np.full(power.shape, np.nan)
                    noise = np.full(power.shape, max(float(np.median(power)), 1e-30))
                mask = local_maxima(power, mask)
                dets = _map_detections(power, mask, np.asarray(noise, float), ra, va, s.max_detections)
            else:  # detection-only data: nothing to detect, start from the device's detections
                ctx = registry.StageContext(source.waveform, s, np.zeros(0), np.zeros(0), 1, frame_index=i)
                power = thr = noise = mask = ra = va = None
                dets = list(mf.detections or [])
            if filt_fn is not None:
                dets = list(filt_fn(dets, ctx))
            extras["tracks"] = trackers[k].step(dets, mf.t)  # drawable snapshots (dicts)
            ms = 1e3 * (time.perf_counter() - t0)
            frames.append(FrameResult(None, power, thr, noise, mask, dets, ra, va, extras))
            sc = FrameScore(i, mf.t, len(dets), 0, 0, 0, 0, {}, ms)
            scs.append(sc)
            scores[k].append(sc)
        if progress is not None:
            progress(i, None, tuple(frames), tuple(scs), None)
    return {"a": summarize(scores[0]), "b": summarize(scores[1])}


def run_one(source, spec: ChainSpec, progress=None, stop=None, max_frames: int | None = None):
    """Run one chain with :func:`radarbench.bench.run_chain` (frames not kept: the caller streams them)."""
    from ..bench import run_chain

    return run_chain(
        source, spec.to_settings(source), max_frames=max_frames, keep_frames="none", progress=progress, stop=stop
    )


def run_batch(
    scenario: str | None,
    spec_a: ChainSpec,
    spec_b: ChainSpec,
    plugins: Iterable[str] = (),
    n_frames: int | None = None,
    plugin_dir: Path | None = None,
    out=print,
    source=None,
) -> dict:
    """Headless A/B comparison: load plugins, run both chains, print the table. Returns compare()'s dict.

    ``source`` (e.g. from :func:`make_device_source`) replaces the scenario for recordings.
    """
    from ..bench import compare

    pm = PluginManager(plugin_dir if plugin_dir is not None else default_plugin_dir(), plugins)
    for line in pm.reload():
        if "does not exist yet" in line and plugin_dir is None:
            continue
        out(line)
    if pm.errors and any(str(Path(p)) in pm.errors for p in plugins):
        raise RuntimeError("a plugin given with --plugin failed to load (see message above)")
    for spec in (spec_a, spec_b):
        for kind, name in custom_kinds(spec):
            names = [n for n, _ in available(kind)]
            if name not in names:
                raise ValueError(
                    f"no {kind} stage called {name!r}. Available {kind} stages: {', '.join(names)}. "
                    "If it comes from a plugin, pass the file with --plugin FILE (or put it in the "
                    "plugin folder) and check above that it loaded."
                )
    sc = source if source is not None else get_scenario(scenario, n_frames)
    out(
        f"{'source' if source is not None else 'scenario'}:{getattr(sc, 'name', scenario)} - "
        f"{getattr(sc, 'description', '')}"
    )
    out(f"A (baseline):  {spec_a.label()}")
    out(f"B (candidate): {spec_b.label()}")
    try:
        if getattr(sc, "is_map_source", False):
            out("(pre-processed recording: only the stages after the device's own processing run)")
            res = run_map_compare(sc, spec_a, spec_b)
        else:
            period = float(getattr(sc, "frame_period", 0.0) or 0.0) or 0.1
            trk = (
                ChainTracker(spec_a.association, spec_a.motion, tracker=spec_a.tracker),
                ChainTracker(spec_b.association, spec_b.motion, tracker=spec_b.tracker),
            )

            dwell = float(getattr(getattr(sc, "waveform", None), "dwell_time", 0.0) or 0.0)
            targets = getattr(sc, "targets", None)

            def _track(i, n, frs, scores, truth):
                tc = i * period + dwell / 2  # truth is taken at mid-dwell
                tv = truth_with_velocity(truth, targets, tc) if truth is not None else None
                for ct, fr in zip(trk, frs):
                    ct.step(fr.detections, tc, tv)

            res = compare(
                sc,
                spec_a.to_settings(sc),
                spec_b.to_settings(sc),
                keep_frames="none",
                max_frames=n_frames if source is not None else None,
                progress=_track,
            )
            res["tracking"] = (
                tracking_summary(res["a"], trk[0].summary()),
                tracking_summary(res["b"], trk[1].summary()),
            )
    except Exception as exc:
        kinds = custom_kinds(spec_a) + custom_kinds(spec_b)
        if not kinds:
            raise
        raise PluginRunError(
            "a chain raised an error while processing (plugin stages in use: "
            + ", ".join(f"{k}={n}" for k, n in kinds)
            + ")\n"
            + explain_error(exc, pm.files(), kinds[0][0] if len(kinds) == 1 else None)
        ) from exc
    runs = res.get("runs") or []
    paired = paired_errors(runs[0].scores, runs[1].scores) if len(runs) == 2 else None
    res["paired"] = paired
    out("")
    out(format_table(res["a"], res["b"], paired=paired))
    pa, pb = res["a"].get("pd_per_target") or {}, res["b"].get("pd_per_target") or {}
    if pa or pb:
        out("")
        out("pd per target (fraction of frames in which it was found):")
        for label in sorted(set(pa) | set(pb), key=str):
            out(f"  {str(label):<24s} A {fmt('pd', pa.get(label))}   B {fmt('pd', pb.get(label))}")
    if res.get("tracking") and all(res["tracking"]):
        out("")
        out(format_track_table(*res["tracking"]))
    out("")
    out(verdict(res["a"], res["b"], paired))
    va = getattr(getattr(sc, "waveform", None), "velocity_axis", None)
    try:
        note = ambiguity_note(va()) if callable(va) else None
    except Exception:
        note = None
    if note:
        out("")
        out("NOTE: " + note)
        out(
            "  why: the radar looks once every T seconds and reads speed from how far the echo phase turns "
            "between looks; a turn of more than half a circle cannot be told from a smaller turn the other way, "
            "so speeds beyond wavelength / (4T) wrap around."
        )
    return res
