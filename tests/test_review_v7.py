"""Reviewer checks for the ego-motion follow-ups and round 6 (beamforming, interference).

Independent references: Monte Carlo against my own Cramer-Rao bounds, my own rigid-body
sensor velocity v_s = v + omega z x r, textbook beamforming/interference closed forms.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

em = pytest.importorskip("radarbench.egomotion")


def _dets(az, vr, sv):
    return {"angle_deg": np.asarray(az), "velocity": np.asarray(vr), "velocity_std": np.full(len(vr), sv)}


def _los(az):
    a = np.radians(az)
    return np.stack([np.sin(a), np.cos(a)], 1)


# --------------------------------------------------------------------------
# (a) ego-motion follow-ups
# --------------------------------------------------------------------------

@pytest.mark.parametrize("frac", [0.7, 0.9])
def test_ego_tracker_keeps_the_world_when_a_mover_dominates(frac):
    g = np.random.default_rng(int(frac * 100))
    v = np.array([0.0, 10.0])
    trk = em.EgoVelocityTracker()
    errs, single_bad = [], 0
    n_w = 20
    for k in range(30):
        az = g.uniform(-60, 60, n_w)
        vr = -_los(az) @ v + g.normal(0, 0.05, n_w)
        if k >= 10:  # a vehicle driving (2, 14) m/s fills 5-30 deg with frac of all detections
            n_t = int(round(frac / (1 - frac) * n_w))
            azt = g.uniform(5, 30, n_t)
            az, vr = np.r_[az, azt], np.r_[vr, _los(azt) @ (np.array([2.0, 14.0]) - v) + g.normal(0, 0.05, n_t)]
        st = trk.update(_dets(az, vr, 0.05), k * 0.05)
        if k >= 10:
            errs.append(np.linalg.norm(st.velocity - v))
            single_bad += np.linalg.norm(em.estimate_ego_velocity(_dets(az, vr, 0.05), rng=k).velocity - v) > 0.5
    print(frac, "tracker max err", max(errs), "single-scan wrong", single_bad)
    assert max(errs) < 0.1  # measured 0.04-0.06 m/s; one scan alone takes the vehicle (20/20 wrong)


def test_ego_poor_geometry_flag_follows_crb_for_narrow_spread_at_standstill():
    for n, want_flag in ((10, True), (80, False)):
        flags, crb = [], []
        for k in range(60):
            g = np.random.default_rng(k)
            az = g.uniform(-5, 5, n)
            e = em.estimate_ego_velocity(_dets(az, g.normal(0, 0.05, n), 0.05), rng=k)
            flags.append(e.quality == "poor_geometry")
            A = -_los(az)
            crb.append(math.sqrt(0.05 ** 2 * np.linalg.inv(A.T @ A)[0, 0]))
        print(n, "CRB vx std", np.mean(crb), "flagged", np.mean(flags))
        assert (np.mean(crb) > 0.2) == want_flag  # max_std = 0.2 m/s
        assert np.mean(flags) > 0.95 if want_flag else np.mean(flags) < 0.05


@pytest.mark.parametrize("true_sv,stated,lo,hi", [(0.05, 0.05, 0.85, 1.15), (0.10, 0.05, 0.9, 1.35),
                                                  (0.05, 0.10, 0.4, 0.6)])
def test_ego_covariance_calibration(true_sv, stated, lo, hi):
    """Normalised error RMS ~1 when stated stds are right or too small (robust scaling);
    stating stds twice too large gives 0.5 (covariance is never shrunk: conservative by design)."""
    z = []
    for k in range(200):
        g = np.random.default_rng(5000 + k)
        v = np.array([1.0, 12.0])
        az = g.uniform(-60, 60, 38)
        vr = -_los(az) @ v + g.normal(0, true_sv, 38)
        vr[30:] += g.choice([-1, 1], 8) * g.uniform(1, 10, 8)
        e = em.estimate_ego_velocity(_dets(az, vr, stated), rng=k)
        if e.ok:
            z.append((e.velocity - v) / e.std)
    nrms = np.sqrt(np.mean(np.square(z), 0))
    print(true_sv, stated, nrms)
    assert len(z) >= 195 and np.all((nrms > lo) & (nrms < hi))


def test_multi_sensor_ego_motion_vs_rigid_body_and_crb():
    mounts = [em.SensorMount(0.9, 3.8, math.radians(45)), em.SensorMount(-0.9, 3.8, math.radians(-45)),
              em.SensorMount(0.9, -0.9, math.radians(135)), em.SensorMount(-0.9, -0.9, math.radians(-135))]
    truth = np.array([0.5, 15.0, 0.3])  # vx, vy, yaw rate (CCW)
    errs, crbs, zs = [], [], []
    for k in range(150):
        g = np.random.default_rng(9000 + k)
        scans, rows = [], []
        for m in mounts:
            az = g.uniform(-60, 60, 15)
            u = _los(az - math.degrees(m.yaw))  # vehicle frame (azimuth clockwise, mount yaw CCW)
            vs = np.array([truth[0] - truth[2] * m.y, truth[1] + truth[2] * m.x])  # v + omega z x r
            vr = -(u @ vs) + g.normal(0, 0.05, 15)
            vr[12:] += g.uniform(2, 8, 3)
            scans.append(_dets(az, vr, 0.05))
            rows.append(-np.column_stack([u[:, 0], u[:, 1], u[:, 1] * m.x - u[:, 0] * m.y])[:12])
        e = em.estimate_ego_motion(scans, mounts, rng=k)
        assert e.ok
        errs.append(e.state - truth)
        zs.append((e.state - truth) / e.std)
        A = np.vstack(rows)
        crbs.append(np.sqrt(np.diag(0.05 ** 2 * np.linalg.inv(A.T @ A))))
    E, crb = np.array(errs), np.mean(crbs, 0)
    print("std", E.std(0), "CRB", crb, "NRMS", np.sqrt(np.mean(np.square(zs), 0)))
    assert np.all(E.std(0) < 1.2 * crb) and np.all(np.abs(E.mean(0)) < 3 * crb / math.sqrt(len(E)) + 1e-4)
    assert np.all(np.abs(np.sqrt(np.mean(np.square(zs), 0)) - 1) < 0.2)
    m = mounts[2]
    c, s = math.cos(m.yaw), math.sin(m.yaw)
    vs = np.array([truth[0] - truth[2] * m.y, truth[1] + truth[2] * m.x])
    np.testing.assert_allclose(em.EgoMotionEstimate(truth[:2], truth[2], np.eye(3), [], "ok", 0, 0, 1.0, False, 0)
                               .sensor_velocity(m), [c * vs[0] + s * vs[1], -s * vs[0] + c * vs[1]], atol=1e-12)


# --------------------------------------------------------------------------
# (b) round 6: beamforming
# --------------------------------------------------------------------------

def _steer(pos_wl, theta_deg):
    return np.exp(2j * np.pi * np.outer(np.asarray(pos_wl), np.sin(np.radians(np.atleast_1d(theta_deg)))))


def _psl_db(w, pos_wl, n=20001):
    u = np.linspace(-1, 1, n)
    p = np.abs(w.conj() @ np.exp(2j * np.pi * np.outer(pos_wl, u))) ** 2
    p /= p.max()
    l = r = int(np.argmax(p))
    while l > 0 and p[l - 1] < p[l]:
        l -= 1
    while r < n - 1 and p[r + 1] < p[r]:
        r += 1
    return 10 * np.log10(np.r_[p[:l], p[r + 1:]].max())


def test_tapers_nulls_lcmv_gsc_vs_textbook():
    bf = pytest.importorskip("radarbench.beamforming")
    pos = np.column_stack([np.arange(16) * 0.5, np.zeros(16)])
    for sll in (30, 40):  # Dolph-Chebyshev: equal-ripple sidelobes exactly at -SLL
        assert _psl_db(bf.taper(pos, "chebyshev", sll_db=sll), pos[:, 0]) == pytest.approx(-sll, abs=0.05)
    assert _psl_db(bf.taper(pos, "taylor", sll_db=35, nbar=5), pos[:, 0]) == pytest.approx(-35, abs=0.5)
    w = bf.null_weights(pos, 1.0, 10.0, [-30.0, 40.0])
    g = np.abs(w.conj() @ _steer(pos[:, 0], [-30.0, 40.0, 10.0])) ** 2
    assert 10 * np.log10(g[:2].max() / g[2]) < -100
    N = 8
    p8 = np.arange(N) * 0.5
    a = _steer(p8, [25, -40])
    R = np.eye(N) + a @ np.diag([1e3, 1e2]) @ a.conj().T
    C, f = _steer(p8, [0, 5, -20]), np.array([1, 1, 0])
    Ri = np.linalg.inv(R)
    w_ref = Ri @ C @ np.linalg.solve(C.conj().T @ Ri @ C, f)  # Frost / Van Trees LCMV
    np.testing.assert_allclose(bf.lcmv_weights(R, C, f), w_ref, atol=1e-10)
    np.testing.assert_allclose(bf.gsc_weights(R, C, f).w, w_ref, atol=1e-8)  # GSC == LCMV


def test_smi_sinr_loss_vs_reed_mallett_brennan():
    bf = pytest.importorskip("radarbench.beamforming")
    g = np.random.default_rng(0)
    N = 8
    p8 = np.arange(N) * 0.5
    s = _steer(p8, 0)[:, 0]
    a = _steer(p8, [25, -40])
    R = np.eye(N) + a @ np.diag([1e3, 1e2]) @ a.conj().T
    L = np.linalg.cholesky(R)
    for K in (8, 16, 64):
        r = []
        for _ in range(1500):
            X = L @ (g.standard_normal((N, K)) + 1j * g.standard_normal((N, K))) / math.sqrt(2)
            w = np.linalg.solve(X @ X.conj().T / K, s)  # my own SMI
            r.append(abs(w.conj() @ s) ** 2 / np.real(w.conj() @ R @ w) / np.real(s.conj() @ np.linalg.solve(R, s)))
        theory = (K + 2 - N) / (K + 1)
        print(K, np.mean(r), theory)
        assert np.mean(r) == pytest.approx(theory, rel=0.03)
        assert bf.rmb_mean_loss(K, N) == pytest.approx(theory)


def test_array_geometry_squint_and_error_floor():
    bf = pytest.importorskip("radarbench.beamforming")
    for pos, lags in ((bf.nested_array(3, 3), 11), (bf.coprime_array(3, 4), 14), (bf.minimum_redundancy_array(5), 9)):
        p = [int(round(x)) for x in np.ravel(pos)]
        diffs = {a - b for a in p for b in p}
        k = 0
        while k in diffs:
            k += 1
        assert k - 1 == lags  # nested 2 N2 (N1+1) - 1 one-sided 11; coprime M N + M - 1 = 14; MRA(5) 9
        assert bf.contiguous_lag_extent(bf.difference_coarray(pos)[0]) == lags
    v = np.asarray(bf.mimo_virtual_positions(np.array([[0, 0], [2, 0], [4, 0]]),
                                             np.array([[0, 0], [0.5, 0], [1, 0], [1.5, 0]])))
    np.testing.assert_allclose(np.sort(v[:, 0]), np.arange(12) * 0.5)
    assert bf.max_spacing_no_grating(1.0, 60.0) == pytest.approx(1 / (1 + math.sin(math.radians(60))))
    sq = math.degrees(math.asin(10 / 10.5 * math.sin(math.radians(30))))  # phase steering: sin th = f0/f sin th0
    assert float(bf.squint_angle_deg(30, 10e9, 10.5e9)) == pytest.approx(sq, abs=1e-9)
    pos = np.column_stack([np.arange(16) * 0.5, np.zeros(16)])
    assert bf.directivity(np.ones(16), pos, 1.0) == pytest.approx(16.0, rel=1e-3)
    g = np.random.default_rng(1)
    wt = bf.taper(pos, "taylor", sll_db=40, nbar=5)
    u = np.linspace(-1, 1, 4001)
    A = np.exp(2j * np.pi * np.outer(pos[:, 0], u))
    fl = []
    for _ in range(300):
        e = (1 + 0.05 * g.standard_normal(16)) * np.exp(1j * np.radians(5) * g.standard_normal(16))
        p = np.abs((wt * e).conj() @ A) ** 2
        fl.append(np.mean(p[np.abs(u) > 0.3]) / p.max())
    assert 10 * np.log10(np.mean(fl)) == pytest.approx(bf.expected_sidelobe_floor_db(wt, 0.05, 5.0), abs=1.0)


def test_end_to_end_barrage_interferer_whitened_range_and_velocity():
    bf = pytest.importorskip("radarbench.beamforming")
    import radarbench as rb
    from radarbench.processing import remove_static_clutter
    from radarbench.simulate import Target, simulate_frame
    wf = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6, n_samples=256,
                 n_chirps=128, n_rx=8)
    tg = [Target(range=20.0, velocity=-3.0, angle_deg=10.0, snr_db=-22.0), Target(range=33.0, velocity=5.0,
                                                                                 angle_deg=-12.0, snr_db=-24.0)]

    def whitening(cube, ctx):
        c = remove_static_clutter(cube)
        return bf.whiten(c, bf.estimate_interference_covariance(np.fft.fft(c, axis=1), 0.98, None))
    out = {}
    for name, eff, clut in (("clean", [], "notch"), ("plain", [bf.DirectionalNoise(30.0, -35.0)], "notch"),
                            ("whiten", [bf.DirectionalNoise(30.0, -35.0)], whitening)):
        er, ev, snr = [], [], []
        for k in range(6):
            res = rb.RadarPipeline(wf, rb.PipelineSettings(clutter=clut)).process(
                simulate_frame(wf, tg, t0=k * 0.1, rng=100 + k, effects=eff))
            for t in tg:
                tr = t.at(k * 0.1 + wf.dwell_time / 2)
                m = [d for d in res.detections if abs(d.range - tr.range) < 3 * wf.range_resolution
                     and abs(d.velocity - tr.velocity) < 2 * wf.velocity_resolution]
                if m:
                    d = max(m, key=lambda q: q.snr_db)
                    er.append(d.range - tr.range)
                    ev.append(d.velocity - tr.velocity)
                    snr.append(d.snr_db)
        out[name] = (len(er) / 12, np.sqrt(np.mean(np.square(er))) if er else np.nan,
                     np.sqrt(np.mean(np.square(ev))) if ev else np.nan, np.mean(snr) if snr else np.nan)
        print(name, out[name])
    assert out["plain"][0] < 0.5  # a 30 dB barrage hides both targets
    assert out["whiten"][0] == 1.0
    assert out["whiten"][1] < 0.05 * wf.range_resolution and out["whiten"][2] < 0.1 * wf.velocity_resolution
    assert out["whiten"][3] == pytest.approx(out["clean"][3], abs=1.0)  # optimum SINR loss here <= 0.23 dB


# --------------------------------------------------------------------------
# (b) round 6: interference
# --------------------------------------------------------------------------

C0 = 299_792_458.0


def _victim():
    import radarbench as rb
    return rb.FMCW(fc=77e9, bandwidth=1.0e9, chirp_duration=50e-6, idle_time=10e-6, sample_rate=10e6, n_samples=400,
                   n_chirps=64, n_rx=4)


def test_interference_burst_duration_power_and_floor_rise():
    it = pytest.importorskip("radarbench.interference")
    from radarbench.budget import RadarHardware
    from radarbench.simulate import simulate_frame
    wf = _victim()
    hw = RadarHardware(tx_power_w=0.01, tx_gain_db=10, rx_gain_db=10, noise_figure_db=12)
    em = it.FMCWEmitter(77e9, 1.5e9, 50e-6, 10e-6)
    x = it.InterferingRadar(em, position=(5.0, 60.0, 0.0), tx_power_w=0.01, tx_gain_db=10, timing_offset=3e-6, phase=0.0)
    e = x.echo(wf, 0.0, [], hw, None)[0]
    on = np.abs(e) > 0
    dur = on.sum(1) / wf.sample_rate
    full = dur[(~on[:, 0]) & (~on[:, -1]) & (dur > 0)]
    assert full.size > 10 and np.median(full) == pytest.approx(wf.sample_rate / abs(wf.slope - em.slope), rel=0.02)
    lam = C0 / em.centre_frequency
    friis = 0.01 * 10 ** 2 * lam ** 2 / (4 * math.pi * math.hypot(5, 60)) ** 2
    inr = friis / (1.380649e-23 * 290 * 10 ** 1.2 * wf.sample_rate)
    assert 10 * np.log10(np.mean(np.abs(e[on]) ** 2)) == pytest.approx(10 * np.log10(inr), abs=0.1)
    w = np.hanning(wf.n_samples)
    x10 = it.InterferingRadar(it.FMCWEmitter(77e9, 0.5e9, 50e-6, 10e-6), position=(5.0, 60.0, 0.0), inr_db=10.0,
                              inr_ref_m=math.hypot(5, 60), timing_offset=3e-6, phase=0.0)
    for k in (2, 5):  # frames where bursts fall inside the chirps
        raw0 = simulate_frame(wf, [], t0=k * 0.1, rng=k)
        raw = simulate_frame(wf, [], t0=k * 0.1, rng=k, effects=[x10])
        on = np.abs(x10.echo(wf, k * 0.1, [], None, None)[0]) > 0
        f = np.mean((on * w ** 2).sum(1) / np.sum(w ** 2))
        meas = 10 * np.log10(np.mean(np.abs(np.fft.fft(raw * w, axis=-1)) ** 2)
                             / np.mean(np.abs(np.fft.fft(raw0 * w, axis=-1)) ** 2))
        print(k, meas, 10 * np.log10(1 + 10 * f))
        assert f > 0 and meas == pytest.approx(10 * np.log10(1 + 10 * f), abs=0.1)  # Parseval


@pytest.mark.parametrize("pos,vel,off,df", [((0, 40, 0), (0, 0, 0), 0.1e-6, 0.0), ((3, 50, 0), (0, -10, 0), 0.05e-6, 0.0),
                                            ((0, 40, 0), (0, 6, 0), 0.2e-6, -2e6)])
def test_equal_slope_ghost_range_and_velocity(pos, vel, off, df):
    it = pytest.importorskip("radarbench.interference")
    import radarbench as rb
    from radarbench.simulate import simulate_frame
    wf = _victim()
    x = it.InterferingRadar(it.FMCWEmitter.like(wf, start_frequency=wf.fc + df), position=pos, velocity=vel,
                            inr_db=0.0, timing_offset=off, phase=0.3)
    res = rb.RadarPipeline(wf, rb.PipelineSettings(clutter="none")).process(
        simulate_frame(wf, [], rng=1, effects=[x]))
    tm = wf.dwell_time / 2
    p = np.array(pos) + np.array(vel) * tm
    d = np.linalg.norm(p)
    r_g = d / 2 + C0 * off / 2 - C0 * df / (2 * wf.slope)  # one-way delay read as a round trip
    vmax = wf.max_velocity
    v_g = (np.dot(p, vel) / d / 2 - C0 * df / (2 * wf.centre_frequency) + vmax) % (2 * vmax) - vmax
    det = max(res.detections, key=lambda q: q.snr_db)
    print(det.range, r_g, det.velocity, v_g)
    assert abs(det.range - r_g) < 0.05 * wf.range_resolution and abs(det.velocity - v_g) < 0.05 * wf.velocity_resolution
    assert abs(det.angle_deg - math.degrees(math.atan2(p[0], p[1]))) < 0.5


def test_mitigation_restores_detection_range_and_velocity():
    it = pytest.importorskip("radarbench.interference")
    import radarbench as rb
    from radarbench.simulate import Target, simulate_frame
    wf = _victim()
    tg = [Target(range=25.0, velocity=-4.0, angle_deg=5.0, snr_db=-18.0), Target(range=48.0, velocity=6.0,
                                                                                angle_deg=-10.0, snr_db=-22.0)]
    x = it.InterferingRadar(it.FMCWEmitter(77e9, 0.6e9, 50e-6, 10e-6), position=(25.0, 45.0, 0.0), velocity=(0, -8, 0),
                            inr_db=35.0, timing_offset=7e-6, phase=0.0)
    pipe = rb.RadarPipeline(wf, rb.PipelineSettings())
    for method in ("none", "zero", "interpolate", "anc", "null"):
        er, ev, fa = [], [], 0
        for k in range(6):
            t0 = k * 0.05
            raw = simulate_frame(wf, tg, t0=t0, rng=50 + k, effects=[x])
            if method != "none":
                ref = it.reference_channel([x], wf, t0, rng=900 + k) if method == "anc" else None
                raw, _ = it.mitigate(raw, method, reference=ref)
            res = pipe.process(raw)
            for g in tg:
                tr = g.at(t0 + wf.dwell_time / 2)
                m = [d for d in res.detections if abs(d.range - tr.range) < 3 * wf.range_resolution
                     and abs(d.velocity - tr.velocity) < 2 * wf.velocity_resolution]
                if m:
                    d = max(m, key=lambda q: q.snr_db)
                    er.append(d.range - tr.range)
                    ev.append(d.velocity - tr.velocity)
            fa += sum(1 for d in res.detections if not any(abs(d.range - g.at(t0 + wf.dwell_time / 2).range)
                                                         < 3 * wf.range_resolution for g in tg))
        rr, rv = np.sqrt(np.mean(np.square(er))), np.sqrt(np.mean(np.square(ev)))
        print(method, len(er) / 12, fa / 6, rr, rv)
        if method == "none":
            assert fa / 6 > 1 or rr > 0.05  # interference: false alarms and/or biased estimates
        else:  # clean reference: 0.0065 m / 0.022 m/s, pd 1, 0.1 false/frame
            assert len(er) == 12 and fa / 6 <= 1 and rr < 0.02 and rv < 0.05


def test_hopping_scrambles_a_ghost_and_keeps_scatterers():
    it = pytest.importorskip("radarbench.interference")
    import radarbench as rb
    from radarbench.simulate import Scatterers, Target, simulate_frame
    wf0 = rb.FMCW(fc=77e9, bandwidth=1.0e9, chirp_duration=50e-6, idle_time=10e-6, sample_rate=10e6, n_samples=400,
                  n_chirps=64)
    x = it.InterferingRadar(it.FMCWEmitter.like(wf0), position=(0, 40, 0), inr_db=0.0, timing_offset=0.1e-6, phase=0.3)

    def peak(wf, raw):
        return np.max(np.abs(np.fft.fft(wf.range_compress(raw[0]) * np.hanning(wf.n_chirps)[:, None], axis=0)) ** 2)
    plain = peak(wf0, simulate_frame(wf0, [], noise=False, effects=[x]))
    wf = it.HoppingFMCW.randomized(wf0, phases=True, seed=2)
    coded = peak(wf, simulate_frame(wf, [], noise=False, effects=[x]))
    # expected drop of the max over 64 Doppler bins: coherent gain (sum w)^2/sum w^2 (16.2 dB) minus ~ln-max (~7 dB)
    assert 10 * np.log10(plain / coded) > 7
    tgt = peak(wf, simulate_frame(wf, [Target(range=30.0, snr_db=0)], noise=False))
    assert tgt == pytest.approx(peak(wf0, simulate_frame(wf0, [Target(range=30.0, snr_db=0)], noise=False)), rel=1e-6)

    class FX:
        def scatterers(self, *a):
            return Scatterers.from_snr_db(30.0, 0.0)
    wfh = it.HoppingFMCW.randomized(wf0, phases=True, hop_span_hz=50e6, seed=1)
    a = simulate_frame(wfh, [Target(range=30.0, snr_db=0)], noise=False)
    b = simulate_frame(wfh, [], noise=False, effects=[FX()])
    assert np.max(np.abs(a - b)) / np.max(np.abs(a)) < 1e-5  # effects must hop too (bug found in review)
