"""Reviewer checks for round 5 (radar on the move), independent of the code under test.

* Platform: velocities/accelerations/radial velocities against finite differences of
  positions and ranges; turning-car circle, centripetal acceleration and yaw rate in
  closed form; ship-mast sway speed h*A*2pi/T; ENU/body conventions.
* Ego-motion: Monte Carlo error covariance vs my Cramer-Rao bound sigma^2 (A^T A)^-1
  (with Orear's effective variance for angle noise); stationary/moving test rate.
* World-frame tracking: radar driving, my own truth (range, radial velocity relative
  to the radar, ground velocity) vs tracks and raw detections.
* Scanning: per-CPI peak power vs my |sum w g|^2/|sum w|^2 with a Gaussian two-way
  pattern; hits per scan; Blake beam-shape loss.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import radarbench as rb
from radarbench.simulate import Target, simulate_frame

pf = pytest.importorskip("radarbench.platform")
em = pytest.importorskip("radarbench.egomotion")
sc = pytest.importorskip("radarbench.scanning")


def _fd(f, t, h=1e-5):
    return (f(t + h) - f(t - h)) / (2 * h)


PLATFORMS = {
    "turning_car_lever_mount": lambda: pf.Platform.turning_car(speed=10, turn_rate_deg_s=15, straight_before=1.0,
                                                               lever_arm=(0.8, 2.0, 0.5), mount_yaw_deg=30,
                                                               mount_pitch_deg=-3),
    "ship_mast": lambda: pf.Platform.ship(speed=6, yaw_deg=40, roll_deg=8, roll_period=8, pitch_deg=3,
                                          pitch_period=6, heave_m=1, lever_arm=(0, 5, 20)),
    "waypoints": lambda: pf.Platform.waypoints([(0, 0), (100, 0), (100, 80), (0, 120)], speed=12, turn_radius=15,
                                               height=1.0),
    "constant_accel": lambda: pf.Platform.constant_velocity((0, 0, 10), (3, 20, 1), (0.2, -0.5, 0)),
}


@pytest.mark.parametrize("name", list(PLATFORMS))
def test_platform_kinematics_consistent_with_finite_differences(name):
    P = PLATFORMS[name]()
    pt, vt = np.array([40.0, 60.0, 2.0]), np.array([-3.0, 1.0, 0.0])
    for t in np.linspace(0.3, 19.7, 25):
        assert np.abs(P.velocity(t) - _fd(P.position, t)).max() < 1e-6
        assert np.abs(P.acceleration(t) - _fd(P.velocity, t)).max() < 1e-6
        assert np.abs(P.antenna_velocity(t) - _fd(P.antenna_position, t)).max() < 1e-6

        def rng(tt):
            return np.linalg.norm(pt + vt * tt - P.antenna_position(tt))
        g = pf.relative_geometry(P, pt + vt * t, vt, t)
        assert float(g.radial_velocity) == pytest.approx(_fd(rng, t), abs=1e-6)
        back = P.point_antenna_to_world(pf.direction_from_az_el(g.azimuth_deg, g.elevation_deg) * g.range, t)
        assert np.abs(back - (pt + vt * t)).max() < 1e-9
        g0 = pf.relative_geometry(P, pt, np.zeros(3), t)
        assert float(pf.stationary_radial_velocity(P, t, g0.azimuth_deg, g0.elevation_deg)) == pytest.approx(
            float(g0.radial_velocity), abs=1e-9)


def test_platform_closed_forms_and_conventions():
    P = pf.Platform.turning_car(speed=10, turn_rate_deg_s=15, height=0.5)
    w = math.radians(15)
    r = 10 / w
    for t in (1.0, 5.0, 12.0):
        exp = np.array([-r * (1 - math.cos(w * t)), r * math.sin(w * t), 0.5])  # left turn from heading north
        assert np.abs(P.position(t) - exp).max() < 1e-9
        assert np.linalg.norm(P.acceleration(t)) == pytest.approx(100 / r)
        assert P.angular_velocity(t)[2] == pytest.approx(w, rel=1e-6)
    S = pf.Platform.ship(speed=0, roll_deg=8, roll_period=8, pitch_deg=0, heave_m=0, lever_arm=(0, 0, 20))
    sway = max(abs(S.antenna_velocity(t)[0]) for t in np.linspace(0, 8, 801))
    assert sway == pytest.approx(20 * math.radians(8) * 2 * math.pi / 8, rel=1e-4)
    assert np.allclose(pf.Platform.stationary(yaw_deg=-90).body_to_world([0, 1, 0], 0), [1, 0, 0], atol=1e-12)
    assert pf.Platform.stationary(pitch_deg=10).body_to_world([0, 1, 0], 0)[2] > 0  # nose up
    assert pf.Platform.stationary(roll_deg=10).body_to_world([1, 0, 0], 0)[2] < 0  # right side down
    g = pf.relative_geometry(pf.Platform.stationary(mount_yaw_deg=90), np.array([-50.0, 0, 0]), np.zeros(3), 0.0)
    assert abs(float(g.azimuth_deg)) < 1e-9  # antenna looking left sees West at boresight


def _ego_trial(v, seed, n_stat=30, n_mov=8, sv=0.05, sa_deg=0.0, dims=2, el_spread=0.0):
    g = np.random.default_rng(seed)
    n = n_stat + n_mov
    az = g.uniform(-60, 60, n)
    el = g.uniform(-el_spread, el_spread, n) if dims == 3 else np.zeros(n)
    a, e = np.radians(az), np.radians(el)
    u = np.stack([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)], 1)[:, :dims]
    vr = -(u @ v)
    vr[n_stat:] += g.choice([-1, 1], n_mov) * g.uniform(1, 10, n_mov)
    vr += g.normal(0, sv, n)
    az_m = az + g.normal(0, sa_deg, n) if sa_deg else az
    d = {"angle_deg": az_m, "velocity": vr, "elevation_deg": el, "velocity_std": np.full(n, sv)}
    est = em.estimate_ego_velocity(d, dims=dims, angle_std_deg=sa_deg if sa_deg else None, rng=int(g.integers(1e9)))
    du = np.stack([np.cos(a) * np.cos(e), -np.sin(a) * np.cos(e), np.zeros_like(a)], 1)[:, :dims]
    var = sv ** 2 + (du @ v) ** 2 * np.radians(sa_deg) ** 2  # Orear effective variance
    A = -u[:n_stat]
    return est, np.linalg.inv((A.T / var[:n_stat]) @ A)


@pytest.mark.parametrize("label,kw,v", [
    ("2d", {}, np.array([1.0, 12.0])),
    ("2d_angle_noise", {"sa_deg": 0.5}, np.array([1.0, 12.0])),
    ("3d", {"dims": 3, "el_spread": 15.0}, np.array([1.0, 12.0, 0.3])),
])
def test_ego_velocity_reaches_crb_with_21pct_movers(label, kw, v):
    errs, crbs, covs, ok = [], [], [], 0
    for k in range(200):
        est, crb = _ego_trial(v, k, **kw)
        ok += est.ok
        errs.append(est.velocity - v)
        crbs.append(crb)
        covs.append(est.cov)
    E = np.array(errs)
    crb = np.mean(crbs, 0)
    ratio = np.sqrt(np.diag(np.cov(E.T)) / np.diag(crb))
    rep = np.sqrt(np.diag(np.mean(covs, 0)) / np.diag(crb))
    print(label, "ok", ok, "emp/CRB", np.round(ratio, 3), "reported/CRB", np.round(rep, 3))
    assert ok >= 198  # before the RANSAC fix: 7.5 % of frames failed
    assert np.all(ratio < 1.2) and np.all(np.abs(rep - 1) < 0.1)
    assert np.all(np.abs(E.mean(0)) < 3 * np.sqrt(np.diag(crb) / len(E)) + 1e-3)


def test_ego_flags_and_stationary_classification_rate():
    est, _ = _ego_trial(np.array([1.0, 12.0]), 3, n_stat=3, n_mov=10)
    assert est.quality == "too_few_points"
    az = np.array([10.0, 10.5, 11.0, 9.5, 10.2, 10.8])
    d = {"angle_deg": az, "velocity": -12 * np.cos(np.radians(az)), "velocity_std": np.full(6, 0.05)}
    assert em.estimate_ego_velocity(d).quality == "poor_geometry"
    v = np.array([1.0, 12.0])
    fp, tp = [], []
    for k in range(200):
        g = np.random.default_rng(1000 + k)
        az = g.uniform(-60, 60, 40)
        a = np.radians(az)
        vr = -(np.stack([np.sin(a), np.cos(a)], 1) @ v) + g.normal(0, 0.05, 40)
        gr = np.zeros(40)
        gr[30:] = g.choice([-1, 1], 10) * g.uniform(0.3, 3, 10)
        d = {"angle_deg": az, "velocity": vr + gr, "velocity_std": np.full(40, 0.05)}
        est = em.estimate_ego_velocity(d)
        mv = em.classify_stationary(d, est.velocity, est.cov, probability=0.99).moving
        fp.append(mv[:30].mean())
        tp.append(mv[30:].mean())
    print("false moving %.4f, movers caught %.4f" % (np.mean(fp), np.mean(tp)))
    assert np.mean(fp) < 0.02 and np.mean(tp) > 0.97  # measured 0.0091 / 1.000


@pytest.mark.parametrize("mode", ["platform", "estimate_straight"])
def test_world_frame_tracking_range_radial_and_ground_velocity_vs_truth(mode):
    wf = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6, n_samples=256,
                 n_chirps=128, n_rx=8)
    if mode == "platform":
        P = pf.Platform.turning_car(speed=8.0, turn_rate_deg_s=6.0, straight_before=1.5, height=0.5)
    else:  # Doppler alone cannot see a yaw rate (documented), so the estimated mode drives straight
        P = pf.Platform.constant_velocity((0, 0, 0.5), (0, 8, 0))
    W = [pf.WorldTarget((6, 30, 0.5), snr_db=-5, label="parked"),
         pf.WorldTarget((-12, 45, 0.5), (4, -3, 0), snr_db=-5, label="car")]
    W += [pf.WorldTarget((x, y, 0.5), snr_db=-8, label=f"pole{i}") for i, (x, y) in
          enumerate([(-8, 25), (-9, 35), (-10, 50), (8, 40), (9, 55), (-15, 60), (14, 62), (3, 70), (-4, 80), (12, 30)])]
    trk = rb.Tracker(frame="world", platform=P if mode == "platform" else None)
    # simulated point targets: per-peak ("crb") error bars are the honest ones here (validation.md sec. 13)
    pipe = rb.RadarPipeline(wf, rb.PipelineSettings(clutter="none", uncertainty_model="crb"))
    rng = np.random.default_rng(4)
    err = {lab: {"r": [], "vr": [], "vg": []} for lab in ("parked", "car")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(30):
            t0 = k * 0.1
            tm = t0 + wf.dwell_time / 2
            rel = [pf.RelativeTarget(w, P) for w in W]
            dets = pipe.process(simulate_frame(wf, rel, t0=t0, rng=rng)).detections
            tracks = trk.update(dets, tm) if mode == "platform" else trk.update(dets, tm, ego="estimate")
            if k < 10:
                continue
            pa, va = P.antenna_position(tm), P.antenna_velocity(tm)
            for w, r in zip(W[:2], rel[:2]):
                p, v = w.state(tm)
                d = p - pa
                R = np.linalg.norm(d)
                if abs(r.at(tm).angle_deg) > 50:
                    continue
                cand = [t for t in tracks if math.hypot(t.state[0] - p[0], t.state[1] - p[1]) < 3]
                if not cand:
                    continue
                t_ = min(cand, key=lambda t: math.hypot(t.state[0] - p[0], t.state[1] - p[1]))
                err[w.label]["r"].append(t_.range - R)
                err[w.label]["vr"].append(t_.radial_velocity - (v - va) @ (d / R))
                err[w.label]["vg"].append(math.hypot(*(np.asarray(t_.ground_velocity) - v[:2])))
    for lab, e in err.items():
        rms = {k: float(np.sqrt(np.mean(np.square(x)))) for k, x in e.items()}
        print(mode, lab, len(e["r"]), rms)
        assert len(e["r"]) >= 10
        assert rms["r"] < 0.02 and rms["vr"] < 0.02 and rms["vg"] < 0.05  # measured ~0.003 m, 0.004, 0.01 m/s


def test_scan_modulation_hits_and_beam_shape_loss():
    from scipy.special import erf

    from radarbench.waveforms import LFMPulse, Pulsed
    wf = Pulsed(fc=9.4e9, pulse=LFMPulse(width=2e-6, bandwidth_hz=20e6), pri=500e-6, n_pulses=8, sample_rate=40e6)
    rpm, bw = 24.0, 2.0
    om = 360 * rpm / 60
    S = sc.Scan.rotating(rpm=rpm, beamwidth_deg=bw)
    az_t = 37.0
    tg = Target(range=3000.0, velocity=-5.0, angle_deg=az_t, snr_db=0.0)

    def peak(raw):
        rd = np.fft.fft(wf.range_compress(raw[0]) * np.hanning(wf.n_pulses)[:, None], axis=0)
        return np.max(np.abs(rd) ** 2)
    ref = peak(simulate_frame(wf, [Target(range=3000.0, velocity=-5.0, snr_db=0.0)], noise=False))
    w = np.hanning(wf.n_pulses)
    errs = []
    for f in sc.simulate_scan(wf, S, [tg], t_start=az_t / om - 3 * bw / om, duration=6 * bw / om, noise=False):
        tp = f.dwell.t0 + np.arange(wf.n_pulses) * wf.pri
        g = np.exp(-4 * math.log(2) * ((az_t - om * tp) / bw) ** 2)  # two-way voltage = one-way power
        pred = abs(np.sum(w * g)) ** 2 / np.sum(w) ** 2
        if pred > 1e-3:
            errs.append(10 * np.log10(peak(f.raw) / ref / pred))
    print("scan modulation max err %.3f dB over %d CPIs" % (np.max(np.abs(errs)), len(errs)))
    assert len(errs) >= 5 and np.max(np.abs(errs)) < 0.5  # measured 0.23 dB
    prf = 1 / wf.pri
    t = np.arange(0, S.scan_period, 1 / prf)
    hits = np.sum(np.abs(sc.wrap_deg(az_t - S.pointing(t))) < bw / 2)
    assert abs(hits - bw / om * prf) <= 1 and S.hits_per_scan(prf) == pytest.approx(bw / om * prf)
    blake = -10 * math.log10(math.sqrt(math.pi / (8 * math.log(2))) * erf(math.sqrt(2 * math.log(2))))
    assert sc.blake_beam_shape_loss_db() == pytest.approx(blake) and blake == pytest.approx(1.67, abs=0.01)
    assert sc.beam_shape_loss_db() == pytest.approx(blake, abs=0.01)
    assert S.revisit_time(az_t) == pytest.approx(60 / rpm)
