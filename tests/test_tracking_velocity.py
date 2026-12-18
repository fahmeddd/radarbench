"""Tracked range and radial velocity against the truth, next to the raw detections.

Finding T3: the tracker used to make radial velocity ~20x worse than the raw
Doppler it was given (0.08 m/s against 0.004 m/s on the bench street scene).
Two causes, both fixed in radarbench/tracking.py:

1. The EKF update drew a straight line (tangent) through the curved radial-velocity
   equation vr = (x vx + y vy) / r at the predicted state. While the velocity
   across the line of sight is still unknown (right after a track starts) the
   update also slides the position sideways, which turns the line of sight, so the
   updated track no longer agreed with the Doppler it had just been given. The
   update is now iterated (iterated EKF) until the state stops moving.
2. The process noise made range and velocity changes perfectly correlated, so a
   precise radar's detections of an accelerating target fell outside the gate
   and the track coasted. It now uses the continuous white-noise model.

Every case below prints and checks range RMSE AND radial-velocity RMSE against
the truth, raw detections versus confirmed tracks, on the same frames (fixed seeds).
"""

import math

import numpy as np
import pytest

import radarbench as orad
from radarbench.tracking import Tracker

FRAME = 0.1
N_FRAMES = 40
SEEDS = (0, 1, 2)


def _radar():
    return orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                     sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)


class Accelerating:
    """Point target with constant acceleration (ax, ay), m/s^2 (y along boresight)."""

    def __init__(self, x, y, vx, vy, ax, ay, snr_db):
        self.p, self.snr_db = (x, y, vx, vy, ax, ay), snr_db

    def at(self, t):
        x, y, vx, vy, ax, ay = self.p
        x, y, vx, vy = x + vx * t + ax * t * t / 2, y + vy * t + ay * t * t / 2, vx + ax * t, vy + ay * t
        r = math.hypot(x, y)
        return orad.Target(r, (x * vx + y * vy) / r, math.degrees(math.atan2(x, y)), snr_db=self.snr_db)


class Turning:
    """Point target on a circle (centre cx, cy; radius R; turn rate w rad/s): centripetal R w^2."""

    def __init__(self, cx, cy, radius, w, phase, snr_db):
        self.c, self.snr_db = (cx, cy, radius, w, phase), snr_db

    def at(self, t):
        cx, cy, rad, w, ph = self.c
        a = ph + w * t
        x, y = cx + rad * math.cos(a), cy + rad * math.sin(a)
        vx, vy = -rad * w * math.sin(a), rad * w * math.cos(a)
        r = math.hypot(x, y)
        return orad.Target(r, (x * vx + y * vy) / r, math.degrees(math.atan2(x, y)), snr_db=self.snr_db)


CASES = {
    "steady (radial)": orad.Target(range=20, velocity=-3, angle_deg=10, snr_db=-5),
    "steady (crossing)": orad.CartesianTarget(x=-15, y=35, vx=8, vy=-2, snr_db=-5),
    "noisy (crossing, -28 dB)": orad.CartesianTarget(x=-15, y=35, vx=8, vy=-2, snr_db=-28),
    "manoeuvre (2 m/s^2 accel)": Accelerating(-8, 15, 2, 1, 0.0, 2.0, snr_db=-10),
    "manoeuvre (2 m/s^2 turn)": Turning(0, 28, 12.5, 0.4, -math.pi / 2, snr_db=-10),
}

_FRAMES: dict = {}


def _frames(case):
    """(t, detections, truth) per frame; simulated and processed once per case."""
    if case not in _FRAMES:
        radar = _radar()
        # Point targets: their per-peak error bars are their whole error (uncertainty_model="crb"); the
        # default adds a floor for the wander of real objects (docs/validation.md section 13), which would
        # make the tracker average these exact Doppler measurements instead of following them.
        pipe = orad.RadarPipeline(radar, orad.PipelineSettings(uncertainty_model="crb"))
        out = []
        for seed in SEEDS:
            run = []
            for t, raw, truth in orad.simulate_scene(radar, [CASES[case]], n_frames=N_FRAMES,
                                                     frame_period=FRAME, rng=seed):
                run.append((t, pipe.process(raw).detections, truth[0]))
            out.append(run)
        _FRAMES[case] = out
    return _FRAMES[case]


def _rms(e):
    return float(np.sqrt(np.mean(np.square(e)))) if len(e) else float("nan")


def score(case, **tracker_kw):
    """Errors vs truth from the first confirmed frame on (the start-up frames are where
    the old update went wrong, so they are included). Raw and tracked are compared on the
    SAME frames (both present); frames where the track coasted are scored separately."""
    er_raw, ev_raw, er_trk, ev_trk, ev_coast, ids = [], [], [], [], [], set()
    for k, run in enumerate(_frames(case)):
        trk = Tracker(**tracker_kw)
        for t, dets, tg in run:
            tracks = trk.update(dets, t)
            near = [d for d in dets if abs(d.range - tg.range) < 1 and abs(d.velocity - tg.velocity) < 1]
            if not tracks:
                continue
            tr = min(tracks, key=lambda x: abs(x.range - tg.range))
            ids.add((k, tr.id))
            if near and tr.id in trk.last_assignment:
                d = max(near, key=lambda x: x.power)
                er_raw.append(d.range - tg.range)
                ev_raw.append(d.velocity - tg.velocity)
                er_trk.append(tr.range - tg.range)
                ev_trk.append(tr.radial_velocity - tg.velocity)
            else:
                ev_coast.append(tr.radial_velocity - tg.velocity)
    return {"raw_r": _rms(er_raw), "trk_r": _rms(er_trk), "raw_v": _rms(ev_raw), "trk_v": _rms(ev_trk),
            "max_v": float(np.max(np.abs(ev_trk))), "n": len(ev_trk), "coast_v": _rms(ev_coast),
            "n_coast": len(ev_coast), "n_tracks": len(ids)}


def _show(case, label, s):
    print(f"{case:27s} {label:9s} range RMSE raw {s['raw_r'] * 1e3:6.2f} mm, tracked {s['trk_r'] * 1e3:6.2f} mm | "
          f"radial velocity RMSE raw {s['raw_v'] * 1e3:6.2f} mm/s, tracked {s['trk_v'] * 1e3:6.2f} mm/s "
          f"(max {s['max_v'] * 1e3:5.1f}) | {s['n']} frames, {s['n_coast']} coasted, {s['n_tracks']} track ids")


@pytest.mark.parametrize("case", ["steady (radial)", "steady (crossing)"])
def test_steady_target_tracked_velocity_is_no_worse_than_raw_doppler(case):
    s = score(case)  # default tracker
    _show(case, "default", s)
    assert s["n"] >= 0.9 * len(SEEDS) * (N_FRAMES - 2) and s["n_tracks"] == len(SEEDS)  # no track loss
    assert s["trk_v"] <= 1.02 * s["raw_v"]  # velocity vs truth: no worse than the Doppler itself
    assert s["trk_r"] <= s["raw_r"]  # range vs truth: no worse either
    # the old (non-iterated) update, for contrast: the start-up frames spoil the velocity
    old = score(case, iterations=1)
    _show(case, "plain EKF", old)
    assert old["trk_v"] > 2 * s["trk_v"]


def test_noisy_target_default_matches_raw_and_adaptive_improves_it():
    case = "noisy (crossing, -28 dB)"
    s = score(case)
    _show(case, "default", s)
    # Default sigma_a = 3 m/s^2 lets the velocity change 0.3 m/s per 0.1 s frame, far more
    # than this target's ~0.015 m/s Doppler noise, so there is nothing to average: no worse.
    assert s["trk_v"] <= 1.05 * s["raw_v"] and s["trk_r"] <= s["raw_r"]
    a = score(case, motion="adaptive")
    _show(case, "adaptive", a)
    # The adaptive IMM's quiet model averages the Doppler of a steady target over frames.
    assert a["trk_v"] < 0.75 * a["raw_v"] and a["trk_r"] < 0.75 * a["raw_r"]
    assert a["coast_v"] < 0.1  # a frame without a detection: the prediction is still close


@pytest.mark.parametrize("case", ["manoeuvre (2 m/s^2 accel)", "manoeuvre (2 m/s^2 turn)"])
@pytest.mark.parametrize("motion", ["cv", "adaptive"])
def test_manoeuvring_target_is_followed_with_bounded_lag(case, motion):
    s = score(case, motion=motion)
    _show(case, motion, s)
    assert s["n_tracks"] == len(SEEDS) and s["n_coast"] <= 1  # followed: no track loss, no gate misses
    # bounded lag: the worst radial-velocity error stays below a quarter of what one frame
    # of this acceleration changes the velocity by (2 m/s^2 x 0.1 s = 0.2 m/s)
    assert s["max_v"] < 0.25 * 2.0 * FRAME
    # cv: equal to the raw Doppler. adaptive: its quiet model lags for a frame or two when the
    # manoeuvre starts (the price of the smoothing it buys on steady targets): up to ~1.6x raw.
    assert s["trk_v"] <= (1.05 if motion == "cv" else 1.75) * s["raw_v"]
    assert s["trk_r"] <= 1.2 * s["raw_r"]
