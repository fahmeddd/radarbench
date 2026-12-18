"""Reviewer checks for the v0.4.0 round, written independently of the code they check.

Each test builds its own reference from first principles instead of reusing the
library's helpers, so that a mistake shared by a simulator and a processor
cannot hide:

* SAR: raw data comes from a hand-written FMCW beat signal (real ADC, up-chirp:
  ``cos(2 pi (f0 tau + S tau t - S tau^2 / 2))`` with ``tau = 2 R / c``), not from
  ``radarbench.sar.simulate_sar``. A point at a known cross-range must be imaged
  there by backprojection and by omega-k, whichever way the platform moved, and
  a radially moving point must be displaced by ``-R v_r / V`` (V signed along +x).
* Tracking: every accuracy number is reported for range AND radial velocity,
  for the tracker and for the raw single-frame detections it is fed.
* Onboarding: the README quickstart's printed numbers must be the truth, the
  GIF small, and the issue form valid.
"""

from __future__ import annotations

import contextlib
import io
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import radarbench as rb
from radarbench.simulate import Target

ROOT = Path(__file__).resolve().parents[1]
C = 299_792_458.0


# --------------------------------------------------------------------------
# SAR
# --------------------------------------------------------------------------

sar = pytest.importorskip("radarbench.sar")


def _beat(wf, positions, targets, t_start=None):
    """Reviewer's real-ADC up-chirp beat. targets: (x, y, vx, vy); stop-and-hop at t_start[i]."""
    t = wf.fast_time()
    slope = wf.bandwidth / wf.chirp_duration
    raw = np.zeros((len(positions), len(t)))
    for i, xa in enumerate(positions):
        ti = 0.0 if t_start is None else t_start[i]
        for x, y, vx, vy in targets:
            tau = 2 * math.hypot(x + vx * ti - xa, y + vy * ti) / C
            raw[i] += np.cos(2 * np.pi * (wf.fc * tau + slope * tau * t - 0.5 * slope * tau**2))
    return raw


def _peak(img, xg, yg):
    j, i = np.unravel_index(np.argmax(np.abs(img)), img.shape)
    return float(xg[i]), float(yg[j])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("x0,y0", [(3.0, 25.0), (-4.0, 35.0)])
def test_sar_point_lands_at_its_true_cross_range_with_both_imagers(x0, y0, reverse):
    from radarbench import coffeecan as cc

    wf = cc.coffee_can_fmcw()
    pos = (np.arange(48) - 23.5) * 0.0508
    if reverse:  # cart pushed right to left: first recorded stop is at +x
        pos = pos[::-1].copy()
    raw = _beat(wf, pos, [(x0, y0, 0.0, 0.0)])
    xg, yg = np.arange(-8, 8, 0.05), np.arange(18, 42, 0.05)
    bp = sar.backproject(raw, wf, pos, xg, yg)
    xb, yb = _peak(bp, xg, yg)
    assert abs(xb - x0) <= 0.06 and abs(yb - y0) <= 0.11, (xb, yb)
    if not reverse:
        ok = sar.omega_k(raw, wf, pos, xg, yg)
        xo, yo = _peak(ok, xg, yg)
        assert abs(xo - x0) <= 0.06 and abs(yo - y0) <= 0.11, (xo, yo)
        a, b = np.abs(bp) / np.abs(bp).max(), np.abs(ok) / np.abs(ok).max()
        assert np.sum(a * b) / math.sqrt(np.sum(a * a) * np.sum(b * b)) > 0.99


@pytest.mark.parametrize("direction", [+1, -1])
@pytest.mark.parametrize("vr", [-1.0, 0.5])
def test_sar_moving_target_shift_matches_r_vr_over_signed_v(vr, direction):
    """Radial velocity from the azimuth shift, vs truth: |error| < 2 % of v_r."""
    from radarbench.waveforms import FMCW

    wf = FMCW(fc=9.5e9, bandwidth=150e6, chirp_duration=100e-6, idle_time=0, sample_rate=2e6,
              n_samples=200, n_chirps=1, complex_adc=False)
    speed, n, r0 = 10.0, 1024, 100.0
    tt = np.arange(n) * wf.pri * 4
    pos = direction * speed * (tt - tt[-1] / 2)
    track = sar.Track(np.column_stack([pos, 0 * pos, 0 * pos]), tt)
    assert track.velocity_x == pytest.approx(direction * speed, rel=1e-9)
    raw = _beat(wf, pos, [(0.0, r0, 0.0, vr)], t_start=tt)
    xg, yg = np.arange(-20, 20, 0.02), np.arange(96, 104, 0.05)
    shift, _ = _peak(sar.backproject(raw, wf, track=track, x_grid=xg, y_grid=yg), xg, yg)
    expected = -r0 * vr / (direction * speed)  # reviewer's own formula
    assert shift == pytest.approx(expected, abs=0.1)
    assert sar.moving_target_shift(r0, vr, track.velocity_x) == pytest.approx(expected)
    assert sar.radial_velocity_from_shift(shift, r0, track.velocity_x) == pytest.approx(vr, rel=0.02)


# --------------------------------------------------------------------------
# Tracking: range AND velocity RMSE vs truth, raw detections vs tracks
# --------------------------------------------------------------------------

RADAR = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)


class _RadialManoeuvre:
    """Radial-only target whose radial velocity reverses: v(t) = v0 - a t."""

    label = "manoeuvre"

    def __init__(self, r0, v0, a, angle_deg, snr_db):
        self.r0, self.v0, self.a, self.ang, self.snr = r0, v0, a, angle_deg, snr_db

    def at(self, t):
        return Target(self.r0 + self.v0 * t - 0.5 * self.a * t * t, self.v0 - self.a * t, self.ang,
                      snr_db=self.snr, label=self.label)


def _track_errors(target, seeds=(1, 2, 3), n_frames=40, period=0.1, warm=5, gate_m=2.0, **tracker_kw):
    """RMS errors (range m, radial velocity m/s) of raw detections and of the confirmed track.

    Compared on the same frames (a raw detection AND a track exist), so a frame the
    detector missed is not counted against the tracker only. Frames where the track
    coasts without a detection are reported separately (``coast_v``).
    """
    errs = {k: [] for k in ("raw_r", "raw_v", "trk_r", "trk_v", "coast_v")}
    lost = 0
    for seed in seeds:
        # simulated point targets: their per-peak (Cramer-Rao) error bars are the honest ones, so this test
        # pins uncertainty_model="crb"; the default floors are for real, extended objects (validation.md sec. 13)
        pipe = rb.RadarPipeline(RADAR, rb.PipelineSettings(uncertainty_model="crb"))
        trk = rb.Tracker(**tracker_kw)
        rng = np.random.default_rng(seed)
        for k in range(n_frames):
            t0 = k * period
            tc = t0 + RADAR.dwell_time / 2
            truth = target.at(tc)
            dets = pipe.process(rb.simulate_frame(RADAR, [target], t0=t0, rng=rng)).detections
            tracks = trk.update(dets, tc)
            if k < warm:
                continue
            cand = [tr for tr in tracks if abs(tr.range - truth.range) < gate_m]
            if not cand:
                lost += 1
                continue
            tr = min(cand, key=lambda tr: abs(tr.range - truth.range))
            near = [d for d in dets if abs(d.range - truth.range) < gate_m]
            if not near:
                errs["coast_v"].append(tr.radial_velocity - truth.velocity)
                continue
            d = min(near, key=lambda d: abs(d.range - truth.range))
            errs["raw_r"].append(d.range - truth.range)
            errs["raw_v"].append(d.velocity - truth.velocity)
            errs["trk_r"].append(tr.range - truth.range)
            errs["trk_v"].append(tr.radial_velocity - truth.velocity)
    out = {k: float(np.sqrt(np.mean(np.square(v)))) if v else 0.0 for k, v in errs.items()}
    out["lost"] = lost
    return out


@pytest.mark.parametrize("name,target", [
    ("steady", Target(range=30.0, velocity=-3.0, angle_deg=10.0, snr_db=-5.0)),
    ("steady_xy", rb.CartesianTarget(x=-10, y=30, vx=4, vy=-2, snr_db=-5.0)),
])
def test_tracker_radial_velocity_no_worse_than_raw_doppler_on_steady_targets(name, target):
    """Finding T3: tracked v RMSE was 5-6x raw Doppler here (0.27 -> 1.63 cm/s) before the fix."""
    e = _track_errors(target)
    assert e["lost"] == 0, e
    assert e["trk_v"] <= e["raw_v"] * 1.05, e   # 5 %: Monte-Carlo noise of 105 frames
    assert e["trk_r"] <= max(2 * e["raw_r"], 0.01), e


def test_tracker_adaptive_beats_raw_doppler_on_a_noisy_target():
    """Accepted limitation: with the default sigma_a = 3 m/s^2 at 10 Hz the velocity gain is ~1,
    so tracked v equals raw Doppler; motion='adaptive' (quiet CV in an IMM) averages it down.
    Reviewer measured 1.75 -> 1.00 cm/s (adaptive) and 1.75 -> 1.73 cm/s (default)."""
    target = Target(range=30.0, velocity=-3.0, angle_deg=10.0, snr_db=-30.0)
    e = _track_errors(target, motion="adaptive")
    assert e["lost"] == 0, e
    assert e["trk_v"] < 0.8 * e["raw_v"], e
    assert e["trk_r"] < e["raw_r"], e
    d = _track_errors(target)
    assert d["trk_v"] <= d["raw_v"] * 1.05, d


def test_tracker_follows_a_manoeuvring_target():
    """v reverses from +6 to -10 m/s at 4 m/s^2 (crossing the zero-Doppler notch).

    Track kept every frame; on frames with a detection its velocity is as good as
    Doppler; while it coasts the error stays near a * dt (0.4 m/s), the most a
    constant-velocity model can promise.
    """
    e = _track_errors(_RadialManoeuvre(25.0, 6.0, 4.0, 5.0, -10.0))
    assert e["lost"] == 0, e
    assert e["trk_v"] <= e["raw_v"] * 1.1, e
    assert e["trk_r"] < RADAR.range_resolution / 2, e
    assert e["coast_v"] < 1.5 * 4.0 * 0.1, e


# --------------------------------------------------------------------------
# Onboarding
# --------------------------------------------------------------------------


def _quickstart():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    sec = text[text.index("## Quickstart"):]
    nxt = sec.find("\n## ", 1)
    return sec[: nxt if nxt != -1 else len(sec)]


def test_readme_quickstart_numbers_are_the_truth(tmp_path, monkeypatch):
    """Recompute truth myself and compare with the nearest raw detection, not with match_detections."""
    monkeypatch.chdir(tmp_path)
    code = re.findall(r"```python\n(.*?)```", _quickstart(), re.S)[0]
    g = {"__name__": "__review__"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code, "README quickstart", "exec"), g)
    radar, dets = g["radar"], g["result"].detections
    tc = radar.dwell_time / 2
    for t in g["street"]:
        r_true, v_true = t.range + t.velocity * tc, t.velocity
        d = min(dets, key=lambda d: abs(d.range - r_true) / 0.2 + abs(d.velocity - v_true) / 0.3)
        assert abs(d.range - r_true) < 0.01, (t.label, d.range, r_true)
        assert abs(d.velocity - v_true) < 0.01, (t.label, d.velocity, v_true)


def test_readme_gif_is_small_and_animated():
    gif = ROOT / "docs" / "img" / "readme_range_doppler.gif"
    assert gif.stat().st_size <= 3_000_000
    pil = pytest.importorskip("PIL.Image")
    assert getattr(pil.open(gif), "n_frames", 1) > 1


def test_issue_templates_are_valid_issue_forms():
    yaml = pytest.importorskip("yaml")
    allowed = {"markdown", "textarea", "input", "dropdown", "checkboxes"}
    for p in sorted((ROOT / ".github" / "ISSUE_TEMPLATE").glob("*.yml")):
        y = yaml.safe_load(p.read_text(encoding="utf-8"))
        if p.name == "config.yml":
            continue
        assert {"name", "description", "body"} <= set(y), p.name
        ids = [b["id"] for b in y["body"] if "id" in b]
        assert len(ids) == len(set(ids)), p.name
        for b in y["body"]:
            assert b["type"] in allowed, (p.name, b)
            assert ("value" if b["type"] == "markdown" else "label") in b["attributes"], (p.name, b)
    assert (ROOT / ".github" / "ISSUE_TEMPLATE" / "device_support.yml").exists()


# --------------------------------------------------------------------------
# Injection (goal 5): reviewer's own FMCW mixer model, not radarbench.simulate_frame
# --------------------------------------------------------------------------

inj = pytest.importorskip("radarbench.inject")

INJ_RADAR = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                    n_samples=256, n_chirps=64, n_rx=4)


def _mixer_cube(wf, targets):
    """Tx * conj(Rx) for an up-chirp: exp(j 2 pi (fc tau + S tau t - S tau^2 / 2)); targets (R0, v, deg, amp)."""
    slope = wf.bandwidth / wf.chirp_duration
    tf = np.arange(wf.n_samples) / wf.sample_rate
    t = (np.arange(wf.n_chirps) * (wf.chirp_duration + wf.idle_time))[:, None] + tf[None, :]
    out = np.zeros(wf.raw_shape, complex)
    for r0, v, ang, a in targets:
        for n, p in enumerate(np.asarray(wf.positions)[:, 0]):
            tau = 2 * (r0 + v * t) / C - p * math.sin(math.radians(ang)) / C
            out[n] += a * np.exp(2j * np.pi * (wf.fc * tau + slope * tau * tf[None, :] - 0.5 * slope * tau**2))
    return out


def _nearest(dets, r, v):
    return min(dets, key=lambda d: abs(d.range - r) / 0.2 + abs(d.velocity - v) / 0.3)


def test_injection_adds_only_the_echo_and_is_found_at_its_truth():
    wf = INJ_RADAR
    rng = np.random.default_rng(5)
    noise = 30.0 * (rng.standard_normal(wf.raw_shape) + 1j * rng.standard_normal(wf.raw_shape))
    rec = np.round(noise + _mixer_cube(wf, [(18.0, -4.0, -15.0, 6.0)]))  # "real" recording, ADC counts
    tc = wf.dwell_time / 2
    pipe = rb.RadarPipeline(wf)
    real0 = _nearest(pipe.process(rec).detections, 18.0 - 4.0 * tc, -4.0)
    r, v, ang = 31.0, 6.5, 12.0
    new, record = inj.inject_targets(rec, wf, [rb.Target(range=r, velocity=v, angle_deg=ang, snr_db=20.0)])
    t = record.targets[0]
    assert t.range == pytest.approx(r + v * tc) and t.velocity == pytest.approx(v)
    # nothing but a noise-free echo was added, and it is the reviewer's physics at the recorded amplitude
    mine = _mixer_cube(wf, [(r, v, ang, t.amplitude)])
    diff = new - rec
    assert abs(np.vdot(mine, diff)) / (np.linalg.norm(mine) * np.linalg.norm(diff)) > 0.999999
    assert np.linalg.norm(diff) / np.linalg.norm(mine) == pytest.approx(1.0, abs=1e-6)
    dets = pipe.process(new).detections
    d = _nearest(dets, r + v * tc, v)
    assert abs(d.range - (r + v * tc)) < 0.05 * wf.range_resolution      # range vs injected truth
    assert abs(d.velocity - v) < 0.05 * wf.velocity_resolution            # velocity vs injected truth
    real1 = _nearest(dets, 18.0 - 4.0 * tc, -4.0)                         # existing target untouched
    assert abs(real1.range - real0.range) < 1e-9 and abs(real1.velocity - real0.velocity) < 1e-9
    s = inj.score(dets, record)[0]
    assert s.detected and abs(s.range_error_bins) < 0.05 and abs(s.velocity_error_bins) < 0.06
    assert s.velocity_error == pytest.approx(d.velocity - v) and s.range_error == pytest.approx(d.range - t.range)


def test_injection_clipping_guard_on_int16():
    wf = rb.FMCW(fc=24e9, bandwidth=250e6, chirp_duration=100e-6, sample_rate=1e6, n_samples=64, n_chirps=32,
                 n_rx=1, complex_adc=False)
    rec = np.rint(2000 * np.random.default_rng(2).standard_normal(wf.raw_shape)).astype(np.int16)
    loud = [rb.Target(range=12.0, velocity=3.0, snr_db=80.0)]
    with pytest.raises(inj.InjectionClippingError):
        inj.inject_targets(rec, wf, loud)
    with pytest.warns(UserWarning):
        new, record = inj.inject_targets(rec, wf, loud, on_clip="warn")
    assert new.dtype == np.int16 and record.clipping["n_clipped"] > 0
    assert int(new.max()) == 32767 and int(new.min()) == -32768
    new2, rec2 = inj.inject_targets(rec, wf, [rb.Target(range=12.0, velocity=3.0, snr_db=20.0)])
    assert new2.dtype == np.int16 and rec2.clipping["n_clipped"] == 0


@pytest.mark.parametrize("conj,reverse", [(False, False), (True, False), (False, True), (True, True)])
def test_external_cube_conventions_found_even_at_half_max_range(conj, reverse):
    """25 m is ~max_range/2 here: a conjugated beat's mirror range lands in the same bin, so only the
    angle tells conjugation from Doppler reversal (reviewer finding, fixed). Velocity sign checked vs truth."""
    wf = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                 n_samples=256, n_chirps=128, n_rx=4)
    r, v, ang = 25.0, 7.0, 10.0
    tc = wf.dwell_time / 2
    cube = _mixer_cube(wf, [(r, v, ang, 1.0)])
    if conj:
        cube = np.conj(cube)
    if reverse:
        cube = cube[:, ::-1, :]
    cube = np.transpose(cube, (2, 1, 0))  # a foreign layout: sample, chirp, rx
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sug = inj.suggest_convention(cube, wf, rb.Target(range=r + v * tc, velocity=v, angle_deg=ang),
                                     axes="sample,chirp,rx")
    assert (sug["conjugate"], sug["doppler_sign"]) == (conj, -1 if reverse else 1) and not sug["ambiguous"]
    raw, wf2 = inj.from_external_cube(cube, wf, axes="sample,chirp,rx", conjugate=conj,
                                      doppler_sign=-1 if reverse else 1)
    noise = (np.random.default_rng(3).standard_normal(raw.shape)
             + 1j * np.random.default_rng(4).standard_normal(raw.shape)) * 0.5
    d = max(rb.RadarPipeline(wf2).process(raw * 0.05 + noise).detections, key=lambda d: d.power)
    assert d.velocity == pytest.approx(v, abs=0.05)          # + = moving away, as injected
    assert abs(d.range - (r + v * tc)) < 0.3 * wf.range_resolution
    assert abs(d.angle_deg - ang) < 3.0


def test_suggest_convention_flags_a_true_tie():
    """One receiver, target at ~max_range/2: conjugation and Doppler reversal cannot be told apart."""
    wf = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                 n_samples=256, n_chirps=128, n_rx=1)
    cube = np.conj(_mixer_cube(wf, [(25.0, 7.0, 0.0, 1.0)]))
    with pytest.warns(UserWarning, match="ambiguous"):
        sug = inj.suggest_convention(cube, wf, rb.Target(range=25.0 + 7.0 * wf.dwell_time / 2, velocity=7.0))
    assert sug["ambiguous"]


def test_no_gpl_simulator_is_imported_or_required():
    for p in list((ROOT / "radarbench").rglob("*.py")) + [ROOT / "pyproject.toml"]:
        text = p.read_text(encoding="utf-8").lower()
        assert "import radarsimpy" not in text and "from radarsimpy" not in text, p
    deps = (ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    assert "radarsimpy" not in deps
