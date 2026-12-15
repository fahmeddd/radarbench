"""Radar on a moving car: ego-velocity, stationary/moving labels and world-frame tracking.

First principles: a radar that moves sees every parked object approach it at
``-v_ego . u`` (u = line of sight). That gives (1) the radar's own velocity from
one frame of stationary objects, (2) a per-detection test "stationary or
moving?", and (3) tracking on the ground (world frame), where parked things stay
put and a crossing car keeps its own ground velocity.

Every check below compares against truth with fixed seeds and reports range,
radial velocity (relative to the radar, what the Doppler measures) AND ground
(world) velocity. The scene is a small detection-level simulation written here
(the platform integration into simulate.py comes later via main), plus one
end-to-end check through simulate_frame + RadarPipeline with the targets given
relative to the radar.
"""

import math
from dataclasses import dataclass

import numpy as np
import pytest

import radarbench as orad
from radarbench.detection import Detection
from radarbench.egomotion import (EgoState, EgoVelocityEstimate, EgoVelocityTracker, SensorMount,
                                  WorldTrackScorer, classify_stationary, ego_compensated_doppler,
                                  ego_state_from_platform, estimate_ego_motion, estimate_ego_velocity,
                                  line_of_sight, rotation_world_from_body, stationary_doppler,
                                  world_measurement_model)
from radarbench.tracking import Tracker, TruthPoint, measurement_model

# ---------------------------------------------------------------------------
# a small simulation: radar on a car, world ENU (x east, y north), radar frame
# x right / y boresight; yaw 0 = boresight north, counter-clockwise positive
# ---------------------------------------------------------------------------

SIG_R, SIG_V, SIG_A_DEG = 0.05, 0.03, 0.3  # range m, Doppler m/s, azimuth deg (1-sigma)
FOV_DEG, MAX_R = 60.0, 80.0


@dataclass
class Obj:
    label: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    z: float = 0.0

    def at(self, t):
        return np.array([self.x + self.vx * t, self.y + self.vy * t, self.z]), np.array([self.vx, self.vy, 0.0])


class Car:
    """The radar's car: speed ``v`` along its heading, heading turns at ``yaw_rate``."""

    def __init__(self, v=10.0, yaw0=0.0, yaw_rate=0.0, pitch=0.0, roll=0.0):
        self.v, self.yaw0, self.w, self.pitch, self.roll = v, yaw0, yaw_rate, pitch, roll

    def state(self, t) -> EgoState:
        yaw = self.yaw0 + self.w * t
        if abs(self.w) < 1e-12:
            fwd0 = np.array([-math.sin(self.yaw0), math.cos(self.yaw0), 0.0])
            pos = self.v * t * fwd0
        else:  # circle: integral of v * (-sin yaw, cos yaw)
            pos = self.v / self.w * np.array([math.cos(yaw) - math.cos(self.yaw0),
                                              math.sin(yaw) - math.sin(self.yaw0), 0.0])
        vel = self.v * np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        return EgoState.from_world(vel, yaw, self.pitch, self.roll, position=pos, t=t)


def observe(obj_pos, obj_vel, ego: EgoState):
    """True (range, azimuth deg, elevation deg, radial velocity) of an object from the radar."""
    d = obj_pos - ego.position
    r = float(np.linalg.norm(d))
    db = ego.rotation.T @ d
    vr = float(d @ (obj_vel - ego.velocity_world)) / r
    return r, math.degrees(math.atan2(db[0], db[1])), math.degrees(math.asin(db[2] / r)), vr


def detect(objs, ego, t, rng, pd=0.95, sig_v=SIG_V, sig_a=SIG_A_DEG):
    """Noisy detections + truth labels (label per detection) for one frame."""
    dets, labels = [], []
    for o in objs:
        p, v = o.at(t)
        r, az, el, vr = observe(p, v, ego)
        if r > MAX_R or r < 1 or abs(az) > FOV_DEG or rng.random() > pd:
            continue
        dets.append(Detection(range=r + SIG_R * rng.standard_normal(), velocity=vr + sig_v * rng.standard_normal(),
                              angle_deg=az + sig_a * rng.standard_normal(), snr_db=20.0, power=100.0,
                              range_bin=0, doppler_bin=0, elevation_deg=el, velocity_std=sig_v, range_std=SIG_R,
                              angle_std_deg=sig_a))
        labels.append(o.label)
    return dets, labels


def street(rng, n_static=40, length=90.0):
    """Parked cars, posts and walls along a straight north-south street."""
    objs = []
    for k in range(n_static):
        side = -1 if k % 2 else 1
        objs.append(Obj(f"static{k}", side * rng.uniform(3.0, 12.0), rng.uniform(5.0, length)))
    return objs


def single_frame(rng, v_ego, n_static, n_moving, az_max=FOV_DEG, sig_v=SIG_V, sig_a=SIG_A_DEG):
    """One frame, radar at the origin moving at ``v_ego`` (radar frame): stationary
    objects at random azimuths in +-az_max, movers with random ground velocity.
    Returns (detections, is_moving, ground radial velocity truth)."""
    dets, moving, vg = [], [], []
    v_ego = np.asarray(v_ego, float)
    for k in range(n_static + n_moving):
        az = rng.uniform(-az_max, az_max)
        u = line_of_sight(math.radians(az), 0.0, 2)[0]
        vt = np.zeros(2) if k < n_static else rng.uniform(-15, 15, 2)  # mover's ground velocity
        vr = float(u @ (vt - v_ego))
        dets.append(Detection(range=rng.uniform(3, 80), velocity=vr + sig_v * rng.standard_normal(),
                              angle_deg=az + sig_a * rng.standard_normal(), snr_db=20, power=1, range_bin=0,
                              doppler_bin=0, velocity_std=sig_v, angle_std_deg=sig_a))
        moving.append(k >= n_static)
        vg.append(float(u @ vt))
    return dets, np.array(moving), np.array(vg)


def crb(dets, v_ego, with_angle=True, dims=2):
    """Cramer-Rao-like covariance of v_ego from the TRUE stationary geometry:
    (A^T W A)^-1, A = -u, variance = Doppler var (+ angle term)."""
    az = np.radians([d.angle_deg for d in dets])
    a = -line_of_sight(az, 0.0, dims)
    da = -np.stack([np.cos(az), -np.sin(az)], axis=-1)[:, :dims]
    var = np.array([d.velocity_std**2 for d in dets])
    if with_angle:
        var = var + (da @ v_ego) ** 2 * np.radians([d.angle_std_deg for d in dets]) ** 2
    return np.linalg.inv((a.T / var) @ a)


# ---------------------------------------------------------------------------
# basics
# ---------------------------------------------------------------------------


def test_stationary_doppler_is_minus_ego_dot_los_cosine_curve():
    # straight ahead at 10 m/s: -10 cos(theta)
    az = np.array([-60, -30, 0, 30, 60.0])
    np.testing.assert_allclose(stationary_doppler([0, 10], az), -10 * np.cos(np.radians(az)), atol=1e-12)
    # world model reduces to the radar-frame model with the radar at rest at the origin
    x = np.array([3.0, 20.0, 1.0, -2.0])
    z0, h0 = measurement_model(x)
    z1, h1 = world_measurement_model(x, EgoState([0, 0], np.eye(3), np.zeros(3)))
    np.testing.assert_allclose(z1, z0, atol=1e-12)
    np.testing.assert_allclose(h1, h0, atol=1e-12)
    # Jacobian of the moving, rotated radar vs finite differences
    eg = EgoState.from_attitude([1.0, 9.0, 0.2], yaw=0.4, pitch=0.05, roll=-0.03, position=[2, -1, 0.5])
    _, h = world_measurement_model(x, eg)
    num = np.column_stack([(world_measurement_model(x + e, eg)[0] - world_measurement_model(x - e, eg)[0]) / 2e-6
                           for e in np.eye(4) * 1e-6])
    np.testing.assert_allclose(h, num, atol=1e-6)


def test_rotation_convention_matches_platform():
    # yaw = -pi/2 drives east: forward (body +y) maps to world +x
    np.testing.assert_allclose(rotation_world_from_body(-math.pi / 2) @ [0, 1, 0], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(rotation_world_from_body(0, 0.1) @ [0, 1, 0], [0, math.cos(0.1), math.sin(0.1)])
    np.testing.assert_allclose(rotation_world_from_body(0, 0, 0.1) @ [1, 0, 0], [math.cos(0.1), 0, -math.sin(0.1)])


def test_platform_like_object_is_read():
    class PState:
        def __init__(self, t):
            self.position = np.array([1.0, 2.0, 0.0]) + t
            self.velocity = np.array([0.0, 10.0, 0.0])
            self.antenna_velocity = np.array([0.5, 10.0, 0.0])
            self.antenna_rotation = rotation_world_from_body(0.1)
            self.yaw, self.pitch, self.roll = 0.1, 0.0, 0.0

    class P:
        def state(self, t):
            return PState(t)

    eg = ego_state_from_platform(P(), 1.0)
    np.testing.assert_allclose(eg.velocity_world, [0.5, 10.0, 0.0], atol=1e-12)  # antenna velocity preferred
    np.testing.assert_allclose(eg.velocity_body, rotation_world_from_body(0.1).T @ [0.5, 10, 0], atol=1e-12)


# ---------------------------------------------------------------------------
# ego-velocity error vs truth and vs the Cramer-Rao-like prediction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sig_a", [0.0, 0.3])
def test_ego_velocity_error_matches_crb(sig_a):
    rng = np.random.default_rng(1)
    v_true = np.array([1.5, 12.0])
    errs, preds, nees = [], [], []
    for _ in range(300):
        dets, _, _ = single_frame(rng, v_true, 25, 0, sig_a=sig_a)
        est = estimate_ego_velocity(dets, rng=rng)
        assert est.ok
        e = est.velocity - v_true
        errs.append(e)
        preds.append(np.diag(crb(dets, v_true)))
        nees.append(float(e @ np.linalg.solve(est.cov, e)))
    rmse = np.sqrt(np.mean(np.square(errs), axis=0))
    pred = np.sqrt(np.mean(preds, axis=0))
    print(f"\nangle std {sig_a} deg: ego RMSE vx {rmse[0] * 1e3:.1f} vy {rmse[1] * 1e3:.1f} mm/s; "
          f"CRB {pred[0] * 1e3:.1f} / {pred[1] * 1e3:.1f} mm/s; mean NEES {np.mean(nees):.2f} (2 expected)")
    np.testing.assert_allclose(rmse, pred, rtol=0.15)
    assert 1.6 < np.mean(nees) < 2.5
    if sig_a:
        # the Doppler-only bound is too optimistic when angles are noisy
        naive = [np.diag(crb(single_frame(np.random.default_rng(k), v_true, 25, 0, sig_a=sig_a)[0], v_true,
                                 with_angle=False)) for k in range(50)]
        naive = np.sqrt(np.mean(naive, axis=0))
        print(f"   Doppler-only bound {naive[0] * 1e3:.1f} / {naive[1] * 1e3:.1f} mm/s (ignores angle noise)")
        assert naive[0] < 0.8 * rmse[0]


@pytest.mark.parametrize("frac", [0.3, 0.4, 0.5])
def test_ransac_robust_to_moving_outliers(frac):
    rng = np.random.default_rng(7)
    v_true = np.array([-0.8, 9.0])
    n = 40
    n_mov = int(round(frac * n))
    errs, preds, fails, acc_s, acc_m, ls_err = [], [], 0, [], [], []
    for _ in range(200):
        dets, moving, vg = single_frame(rng, v_true, n - n_mov, n_mov)
        est = estimate_ego_velocity(dets, rng=rng)
        fails += not est.ok
        errs.append(est.velocity - v_true)
        stat_dets = [d for d, m in zip(dets, moving) if not m]
        preds.append(np.diag(crb(stat_dets, v_true)))
        # inlier mask vs truth: stationary kept, clearly moving rejected
        clear = moving & (np.abs(vg) > 5 * SIG_V * 3)
        acc_s.append(np.mean(est.inliers[~moving]))
        acc_m.append(np.mean(~est.inliers[clear]) if clear.any() else 1.0)
        ls_err.append(estimate_ego_velocity(dets, method="lstsq").velocity - v_true)
    rmse = np.sqrt(np.mean(np.square(errs), axis=0))
    pred = np.sqrt(np.mean(preds, axis=0))
    ls = np.sqrt(np.mean(np.square(ls_err), axis=0))
    print(f"\n{frac:.0%} movers: ego RMSE {rmse[0] * 1e3:.1f}/{rmse[1] * 1e3:.1f} mm/s (CRB of the stationary set "
          f"{pred[0] * 1e3:.1f}/{pred[1] * 1e3:.1f}); plain least squares {ls[0]:.2f}/{ls[1]:.2f} m/s; "
          f"stationary kept {np.mean(acc_s):.3f}, clear movers rejected {np.mean(acc_m):.3f}, flagged {fails}")
    assert fails == 0
    assert np.all(rmse < 1.3 * pred)
    assert np.mean(acc_s) > 0.97 and np.mean(acc_m) > 0.99
    assert np.all(ls > 10 * rmse)


def test_quality_flags():
    rng = np.random.default_rng(3)
    v = np.array([0.0, 10.0])
    few, _, _ = single_frame(rng, v, 3, 0)
    assert estimate_ego_velocity(few).quality == "too_few_points"
    narrow, _, _ = single_frame(rng, v, 30, 0, az_max=2.0)
    est = estimate_ego_velocity(narrow)
    assert est.quality == "poor_geometry"
    assert abs(est.weak_axis[0]) > 0.99  # the sideways velocity is the badly measured one
    assert estimate_ego_velocity([]).quality == "no_data"
    # azimuth-only detections cannot give vertical motion: dims=3 is flagged
    good, _, _ = single_frame(rng, v, 30, 0)
    assert estimate_ego_velocity(good, dims=3).quality == "poor_geometry"


def test_three_dimensional_estimate_with_elevation_spread():
    rng = np.random.default_rng(5)
    v_true = np.array([0.5, 11.0, -0.4])
    errs = []
    for _ in range(100):
        dets = []
        for _ in range(30):
            az, el = rng.uniform(-60, 60), rng.uniform(-20, 20)
            u = line_of_sight(math.radians(az), math.radians(el), 3)[0]
            dets.append(Detection(20.0, float(-u @ v_true) + SIG_V * rng.standard_normal(), az, 20, 1, 0, 0,
                                  elevation_deg=el, velocity_std=SIG_V))
        est = estimate_ego_velocity(dets, dims=3, rng=rng)
        assert est.ok
        errs.append(est.velocity - v_true)
        pred = est.std
    rmse = np.sqrt(np.mean(np.square(errs), axis=0))
    print(f"\n3-D ego RMSE {np.round(rmse * 1e3, 1)} mm/s, reported std {np.round(pred * 1e3, 1)} mm/s")
    np.testing.assert_allclose(rmse, pred, rtol=0.3)


# ---------------------------------------------------------------------------
# stationary / moving classification
# ---------------------------------------------------------------------------


def test_classification_accuracy_on_moving_car():
    rng = np.random.default_rng(11)
    car = Car(v=12.0, yaw0=0.0, yaw_rate=0.02)
    objs = street(rng, 60, length=130.0)
    objs += [Obj("crossing_car", -25, 40, 9.0, 0.0), Obj("oncoming", -2, 80, 0, -10.0),
             Obj("pedestrian", 6, 25, -1.2, 0.5), Obj("cyclist", 4, 10, 0.0, 5.0)]
    tp = fp = tn = fn = blind = 0
    ego_err, vg_err = [], []
    for k in range(60):
        t = 0.1 * k
        ego = car.state(t)
        dets, labels = detect(objs, ego, t, rng)
        est = estimate_ego_velocity(dets, rng=rng)
        assert est.ok, est.quality
        ego_err.append(est.velocity - ego.velocity_body[:2])
        cls = classify_stationary(dets, est)
        for d, lab, s, g in zip(dets, labels, cls.stationary, cls.ground_radial_velocity):
            o = next(o for o in objs if o.label == lab)
            p, v = o.at(t)
            u = (p - ego.position) / np.linalg.norm(p - ego.position)
            vg_true = float(u @ v)
            vg_err.append(g - vg_true)
            if not lab.startswith("static"):
                if abs(vg_true) < 0.3:  # moving across the line of sight: invisible to Doppler
                    blind += 1
                elif s:
                    fn += 1
                else:
                    tp += 1
            elif s:
                tn += 1
            else:
                fp += 1
    e = np.sqrt(np.mean(np.square(ego_err), axis=0))
    print(f"\nego RMSE vx {e[0] * 1e3:.1f} vy {e[1] * 1e3:.1f} mm/s; ground radial velocity RMSE "
          f"{np.sqrt(np.mean(np.square(vg_err))) * 1e3:.1f} mm/s; stationary kept {tn / (tn + fp):.3f} "
          f"({fp} false 'moving'), movers caught {tp / (tp + fn):.3f} ({fn} missed, {blind} blind)")
    assert tn / (tn + fp) > 0.97
    assert tp / (tp + fn) > 0.98
    assert np.sqrt(np.mean(np.square(vg_err))) < 0.06


# ---------------------------------------------------------------------------
# world-frame tracking from a moving radar
# ---------------------------------------------------------------------------

N_TRACK_FRAMES, DT = 50, 0.1


def _track_run(seed, ego_mode, car):
    rng = np.random.default_rng(seed)
    objs = street(rng, 40, length=110.0)
    movers = [Obj("crossing_car", -30, 75, 8.0, 0.0), Obj("pedestrian", 7, 70, -1.4, 0.0)]
    objs += movers
    trk = Tracker(frame="world", angle_std_deg=SIG_A_DEG, motion="adaptive", sigma_a=3.0)
    sc = WorldTrackScorer(max_distance=3.0)
    static_speed = []
    for k in range(N_TRACK_FRAMES):
        t = DT * k
        ego = car.state(t)
        dets, _ = detect(objs, ego, t, rng)
        if ego_mode == "known":
            src = ego
        else:  # Doppler estimate + a yaw gyro (Doppler alone cannot see rotation)
            est = estimate_ego_velocity(dets, rng=rng)
            src = EgoState(est.velocity, ego.rotation, None, est.cov)
        tracks = trk.update(dets, t, ego=src)
        visible = [o for o in movers if abs(observe(*o.at(t), ego)[1]) < FOV_DEG]
        truth = [TruthPoint(o.label, *o.at(t)[0][:2], o.vx, o.vy) for o in visible]
        sc.add(t, tracks, truth, ego)
        if k > 20:
            moving_xy = [o.at(t)[0][:2] for o in movers]
            for tr in tracks:
                if min(np.linalg.norm(tr.state[:2] - m) for m in moving_xy) > 3:
                    static_speed.append((float(np.linalg.norm(tr.ground_velocity)), tr.age))
    return sc, static_speed


@pytest.mark.parametrize("ego_mode", ["known", "estimated"])
def test_world_frame_tracking_crossing_car_and_pedestrian(ego_mode):
    car = Car(v=10.0, yaw0=0.0, yaw_rate=0.04)
    res, static = {}, []
    for seed in (0, 1):
        sc, st = _track_run(seed, ego_mode, car)
        static += st
        for lab, d in sc.summary()["per_truth"].items():
            res.setdefault(lab, []).append(d)
        print(f"\n[{ego_mode} ego, seed {seed}]\n" + sc.report())
    # The across-the-line-of-sight velocity is learnt from how the bearing changes, which
    # takes time at long range (0.3 deg at 78 m = 0.4 m), so mature tracks (>= 1 s) are scored.
    st = np.array(static)
    mature, young = st[st[:, 1] >= 10, 0], st[st[:, 1] < 10, 0]
    static_rms = float(np.sqrt(np.mean(mature**2)))
    print(f"stationary objects' tracked ground speed: RMS {static_rms:.3f} m/s (median {np.median(mature):.3f}) "
          f"over {len(mature)} track-frames >= 1 s old; younger tracks RMS {np.sqrt(np.mean(young**2)):.2f} m/s "
          f"({len(young)})")
    for lab in ("crossing_car", "pedestrian"):
        d = res[lab]
        assert min(x["coverage"] for x in d) > 0.8
        assert max(x["range_rmse"] for x in d) < 0.1
        assert max(x["radial_velocity_rmse"] for x in d) < 0.1
        assert max(x["ground_velocity_rmse"] for x in d) < 0.6
        assert max(x["ground_radial_velocity_rmse"] for x in d) < 0.1
    assert static_rms < 0.3


def test_radar_frame_default_unchanged_and_sees_parked_cars_moving():
    """Default tracker (radar frame): stationary objects get minus the radar's
    velocity, which is exactly what the world frame removes."""
    rng = np.random.default_rng(2)
    car = Car(v=10.0)
    objs = [Obj("post", 5, 60)]
    trk_r = Tracker(angle_std_deg=SIG_A_DEG)
    trk_w = Tracker(frame="world", angle_std_deg=SIG_A_DEG)
    for k in range(30):
        t = DT * k
        ego = car.state(t)
        dets, _ = detect(objs, ego, t, rng, pd=1.0)
        tr_r, tr_w = trk_r.update(dets, t), trk_w.update(dets, t, ego=ego)
    print(f"\nparked post: radar-frame speed {tr_r[0].speed:.2f} m/s, world-frame ground speed "
          f"{np.linalg.norm(tr_w[0].ground_velocity):.3f} m/s; radial velocity {tr_r[0].radial_velocity:.3f} vs "
          f"{tr_w[0].radial_velocity:.3f} m/s (truth {observe(*objs[0].at(t), ego)[3]:.3f})")
    assert abs(tr_r[0].speed - 10) < 0.3 and np.linalg.norm(tr_w[0].ground_velocity) < 0.2
    assert abs(tr_w[0].radial_velocity - observe(*objs[0].at(t), ego)[3]) < 0.05
    assert math.isnan(tr_r[0].ground_radial_velocity)
    with pytest.raises(ValueError):
        trk_r.update([], 5.0, ego=ego)


def test_compensated_doppler_and_types():
    rng = np.random.default_rng(4)
    dets, moving, vg = single_frame(rng, [0.0, 10.0], 20, 5)
    est = estimate_ego_velocity(dets)
    assert isinstance(est, EgoVelocityEstimate)
    g, s = ego_compensated_doppler(dets, est)
    assert np.sqrt(np.mean((g - vg) ** 2)) < 0.05 and np.all(s > 0)
    arr = {"angle_deg": [d.angle_deg for d in dets], "velocity": [d.velocity for d in dets],
           "velocity_std": [SIG_V] * len(dets), "angle_std_deg": [SIG_A_DEG] * len(dets)}
    np.testing.assert_allclose(estimate_ego_velocity(arr).velocity, est.velocity)


# ---------------------------------------------------------------------------
# end to end: simulate_frame + RadarPipeline, targets given relative to the radar
# ---------------------------------------------------------------------------


def test_end_to_end_pipeline_ego_velocity():
    radar = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                      n_samples=256, n_chirps=128, n_rx=8)
    pipe = orad.RadarPipeline(radar)
    v_ego = np.array([0.6, 8.0])
    rng = np.random.default_rng(21)
    errs, stds, cls_ok, n_cls, r_err, v_err, vg_err = [], [], 0, 0, [], [], []
    for seed in range(4):
        tg = []
        for k in range(14):  # stationary objects at distinct ranges and spread angles
            az = -50 + 100 * k / 13 + rng.uniform(-2, 2)
            u = line_of_sight(math.radians(az), 0.0, 2)[0]
            tg.append(orad.Target(range=6 + 3.1 * k, velocity=float(-u @ v_ego), angle_deg=az, snr_db=5))
        movers = [(9.5, 5.0, 20.0), (23.3, -4.0, -15.0)]  # (range, ground radial m/s, az)
        for r, vgr, az in movers:
            u = line_of_sight(math.radians(az), 0.0, 2)[0]
            tg.append(orad.Target(range=r, velocity=float(vgr - u @ v_ego), angle_deg=az, snr_db=5))
        raw = orad.simulate_frame(radar, tg, rng=seed)
        dets = pipe.process(raw).detections
        est = estimate_ego_velocity(dets, rng=seed)  # the pipeline's own per-detection stds
        errs.append(est.velocity - v_ego)
        stds.append(est.std)
        cls = classify_stationary(dets, est)
        for d, s in zip(dets, cls.stationary):
            near_mover = any(abs(d.range - r) < 0.3 for r, _, _ in movers)
            n_cls += 1
            cls_ok += (not s) if near_mover else bool(s)
        for d in dets:  # range and radial velocity of each detection vs truth
            g = min(tg, key=lambda x: abs(x.range - d.range))
            r_err.append(d.range - g.range)
            v_err.append(d.velocity - g.velocity)
        vg, _ = ego_compensated_doppler(dets, est)
        for d, g_meas in zip(dets, vg):
            g = min(tg, key=lambda x: abs(x.range - d.range))
            mv = [vgr for r, vgr, _ in movers if abs(r - g.range) < 1e-9]
            vg_err.append(g_meas - (mv[0] if mv else 0.0))
    e = np.sqrt(np.mean(np.square(errs), axis=0))
    print(f"\npipeline: {len(dets)} detections; ego RMSE vx {e[0] * 1e3:.1f} vy {e[1] * 1e3:.1f} mm/s "
          f"(reported std {np.mean(stds, axis=0)[0] * 1e3:.1f}/{np.mean(stds, axis=0)[1] * 1e3:.1f}); "
          f"classification correct {cls_ok}/{n_cls}; detections vs truth: range RMSE "
          f"{np.sqrt(np.mean(np.square(r_err))) * 1e3:.1f} mm, radial velocity RMSE "
          f"{np.sqrt(np.mean(np.square(v_err))) * 1e3:.1f} mm/s, ground radial velocity RMSE "
          f"{np.sqrt(np.mean(np.square(vg_err))) * 1e3:.1f} mm/s")
    assert np.all(e < 0.1)
    assert cls_ok >= 0.9 * n_cls
    assert np.sqrt(np.mean(np.square(r_err))) < 0.1 and np.sqrt(np.mean(np.square(v_err))) < 0.05
    assert np.sqrt(np.mean(np.square(vg_err))) < 0.05


def test_reviewer_easy_frames_never_fail():
    """Reviewer case: 30 stationary + 8 movers (21 %), sigma_v 0.05 m/s, v_ego (1, 12), 400 seeds,
    with and without 0.5 deg angle noise. An earlier scoring (hypothesis covariance added to every
    detection's variance) let nearly collinear samples win and failed 7.5-15.5 % of these frames."""
    v_true = np.array([1.0, 12.0])
    for sig_a in (0.0, 0.5):
        errs, preds, bad, fm_est, fm_true, n_stat = [], [], 0, 0, 0, 0
        for seed in range(400):
            rng = np.random.default_rng(1000 + seed)
            dets, moving, _ = single_frame(rng, v_true, 30, 8, sig_v=0.05, sig_a=sig_a)
            est = estimate_ego_velocity(dets, rng=seed)
            bad += not est.ok
            errs.append(est.velocity - v_true)
            preds.append(np.diag(crb([d for d, m in zip(dets, moving) if not m], v_true)))
            stat = ~moving
            fm_est += int(np.sum(~classify_stationary(dets, est).stationary[stat]))
            fm_true += int(np.sum(~classify_stationary(dets, v_true).stationary[stat]))
            n_stat += int(stat.sum())
        std = np.std(errs, axis=0)
        pred = np.sqrt(np.mean(preds, axis=0))
        print(f"\nangle noise {sig_a} deg: not-ok frames {bad}/400; ego std {std[0] * 1e3:.1f}/{std[1] * 1e3:.1f} "
              f"mm/s vs CRB {pred[0] * 1e3:.1f}/{pred[1] * 1e3:.1f}; max error "
              f"{np.max(np.abs(errs)) * 1e3:.0f} mm/s; stationary called moving: {fm_est / n_stat:.2%} with the "
              f"estimate, {fm_true / n_stat:.2%} with the true v_ego (1 % expected)")
        assert bad < 4
        np.testing.assert_allclose(std, pred, rtol=0.15)
        assert fm_est / n_stat < 0.02


def test_world_frame_warns_when_radar_turns_without_attitude():
    """Doppler cannot see rotation: estimated ego velocity + no heading on a turning radar warns once."""
    def run(car, ego_fn):
        rng = np.random.default_rng(8)
        objs = street(rng, 40, length=110.0)
        trk = Tracker(frame="world", angle_std_deg=SIG_A_DEG)
        for k in range(40):
            t = DT * k
            ego = car.state(t)
            dets, _ = detect(objs, ego, t, rng)
            trk.update(dets, t, ego=ego_fn(dets, ego))

    estimated = lambda dets, ego: "estimate"  # noqa: E731
    for yaw_rate in (0.1, 0.04):  # 5.7 and 2.3 deg/s (the reviewer's case)
        with pytest.warns(RuntimeWarning, match="turning") as rec:
            run(Car(v=10.0, yaw_rate=yaw_rate), estimated)
        msgs = [str(w.message) for w in rec if issubclass(w.category, RuntimeWarning)]
        print(f"\nyaw rate {math.degrees(yaw_rate):.1f} deg/s: {msgs[0][:80]}...")
        assert len(msgs) == 1  # once
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        run(Car(v=10.0), estimated)  # driving straight: no warning
        run(Car(v=10.0, yaw_rate=0.1), lambda dets, ego: ego)  # turning, attitude known: no warning
        run(Car(v=10.0, yaw_rate=0.1),  # estimate + gyro heading: no warning
            lambda dets, ego: EgoState(estimate_ego_velocity(dets).velocity, ego.rotation))


# ---------------------------------------------------------------------------
# real-data findings (RadarScenes, via validation-engineer), reproduced synthetically
# ---------------------------------------------------------------------------


def _scan(rng, v_sensor, n_static, az_static=(-60, 60), mover=None, sig_v=0.05, sig_a=0.5):
    """One radar's detections: stationary objects at uniform azimuths, plus an optional
    extended mover ``(n_points, az_lo, az_hi, ground velocity in the radar frame)``.
    Returns (detections, is_mover)."""
    dets, mv = [], []
    v_sensor = np.asarray(v_sensor, float)
    groups = [(n_static, az_static, np.zeros(2), False)]
    if mover is not None:
        groups.append((mover[0], mover[1:3], np.asarray(mover[3], float), True))
    for n, (lo, hi), vt, is_m in groups:
        for _ in range(n):
            az = rng.uniform(lo, hi)
            u = line_of_sight(math.radians(az), 0.0, 2)[0]
            dets.append(Detection(rng.uniform(3, 60), float(u @ (vt - v_sensor)) + sig_v * rng.standard_normal(),
                                  az + sig_a * rng.standard_normal(), 15, 1, 0, 0, velocity_std=sig_v,
                                  angle_std_deg=sig_a))
            mv.append(is_m)
    return dets, np.array(mv)


def test_dominant_mover_single_scan_fooled_tracker_is_not():
    """A passing vehicle supplies 70-90 % of one radar's detections for ~1.5 s. A single
    scan picks the vehicle's consensus (it IS the biggest); the scan-to-scan Kalman prior
    picks the stationary world and flags the conflict."""
    rng = np.random.default_rng(31)
    v_true = np.array([3.5, 9.0])  # radar velocity in its own frame (a corner radar)
    trk = EgoVelocityTracker()
    single_err, trk_err, conflicts, statuses = [], [], 0, []
    for k in range(60):
        t = 0.05 * k
        mover = None
        if 15 <= k < 45:
            frac = 0.7 + 0.2 * (k - 15) / 29
            n_m = int(round(20 * frac / (1 - frac)))  # 47..180 points next to 20 stationary
            mover = (n_m, 10.0, 45.0, (-1.5, -3.5))  # overtaking vehicle, ground velocity in the radar frame
        dets, _ = _scan(rng, v_true, 20, mover=mover)
        step = trk.update(dets, t)
        statuses.append(step.status)
        if mover is not None:
            single = estimate_ego_velocity(dets, rng=k)
            single_err.append(np.linalg.norm(single.velocity - v_true))
            conflicts += step.estimate.prior_conflict
        trk_err.append(step.velocity - v_true)
    e = np.sqrt(np.mean(np.square(trk_err), axis=0))
    print(f"\ndominant mover: single-scan error median {np.median(single_err):.2f} m/s (max {np.max(single_err):.2f}); "
          f"tracker RMSE {e[0] * 1e3:.0f}/{e[1] * 1e3:.0f} mm/s, max {np.max(np.abs(trk_err)) * 1e3:.0f} mm/s; "
          f"prior conflicts flagged {conflicts}/30; statuses {sorted(set(statuses))}")
    assert np.median(single_err) > 1.0  # the single scan is fooled (the reported failure)
    assert np.max(np.abs(trk_err)) < 0.15 and conflicts >= 25
    assert "reinit" not in statuses


def test_stopped_car_narrow_geometry_is_never_confidently_wrong():
    """Car standing still; the stationary objects span only ~10 deg rms of azimuth, and ~40 %
    of the detections are slow movers (pedestrians, cyclists). Each scan must either be
    flagged or have its error within 4 reported sigma; an even narrower view is flagged."""
    rng = np.random.default_rng(41)
    bad, flagged, z, err = 0, 0, [], []
    for k in range(300):
        n_m = 14
        dets, _ = _scan(rng, [0.0, 0.0], 20, az_static=(-17, 17), sig_v=0.1, sig_a=1.0)
        for _ in range(n_m):  # slow movers anywhere in view
            m, _ = _scan(rng, [0.0, 0.0], 0, mover=(1, -40, 40, rng.uniform(-2, 2, 2)), sig_v=0.1, sig_a=1.0)
            dets += m
        est = estimate_ego_velocity(dets, rng=k)
        if not est.ok:
            flagged += 1
            continue
        zz = est.velocity / est.std
        z.append(zz)
        err.append(np.max(np.abs(est.velocity)))
        bad += bool(np.any(np.abs(zz) > 4))
    z = np.array(z)
    print(f"\nstopped car, 10 deg spread, 40 % slow movers: {flagged}/300 flagged; ok scans normalised error RMS "
          f"{np.sqrt(np.mean(z**2, axis=0)).round(2)}; {bad} ok scans beyond 4 sigma; max error of ok scans "
          f"{max(err):.2f} m/s")
    # A slow mover can look exactly stationary in one scan, so some residual is inherent;
    # what must not happen is the reported failure (an "ok" scan off by 1-1.6 m/s).
    assert max(err) < 4 * 0.2  # ok means std <= max_std (0.2 m/s): never beyond 4 of those
    # Trade-off: the covariance is only inflated when over-dispersion is significant (so honest
    # data keep the exact Cramer-Rao covariance); a slow mover that fits the noise slips through
    # in ~3 % of these deliberately hostile scans.
    assert bad <= 0.03 * len(z)
    assert np.all(np.sqrt(np.mean(z**2, axis=0)) < 2.0)
    narrow, _ = _scan(rng, [0.0, 0.0], 30, az_static=(-5, 5), sig_v=0.1, sig_a=1.0)
    est = estimate_ego_velocity(narrow)
    print(f"   +-5 deg view: quality {est.quality}, std {est.std.round(3)} m/s, weak axis {est.weak_axis.round(2)}")
    assert est.quality == "poor_geometry" and abs(est.weak_axis[0]) > 0.95


def test_covariance_scaled_when_inliers_scatter_more_than_stated():
    """Real data: the stated Doppler std is too small (true 0.15, stated 0.05). The MAD-based
    scale restores a normalised error RMS of about 1 (it would be ~3 otherwise)."""
    rng = np.random.default_rng(51)
    v_true = np.array([1.0, 10.0])
    z, z_raw, scales = [], [], []
    for k in range(300):
        dets, _ = _scan(rng, v_true, 30, sig_v=0.15, sig_a=0.0)
        for d in dets:
            d.velocity_std = 0.05
        est = estimate_ego_velocity(dets, rng=k)
        z.append((est.velocity - v_true) / est.std)
        z_raw.append((est.velocity - v_true) / (est.std / est.residual_scale))
        scales.append(est.residual_scale)
    rms, rms_raw = np.sqrt(np.mean(np.square(z), axis=0)), np.sqrt(np.mean(np.square(z_raw), axis=0))
    print(f"\nunder-stated Doppler std: normalised error RMS {rms.round(2)} with scaling (unscaled "
          f"{rms_raw.round(2)}); median scale {np.median(scales):.2f} (3 expected)")
    assert np.all(np.abs(rms - 1) < 0.35) and np.all(rms_raw > 2.5)


def _vehicle_scans(rng, v, w, mounts, n_static=25, dominant=None, sig_v=0.05, sig_a=0.5):
    """Detections of several radars on one car (vehicle frame x right, y forward) moving at v with
    yaw rate w. Stationary points around the car; ``dominant = (sensor index, n points, vehicle-frame
    ground velocity)`` adds a passing vehicle filling that radar's view."""
    scans = []
    for i, m in enumerate(mounts):
        v_s = np.array([v[0] - w * m.y, v[1] + w * m.x])  # v + omega z x r
        dets = []
        groups = [(n_static, np.zeros(2))]
        if dominant is not None and dominant[0] == i:
            groups.append((dominant[1], np.asarray(dominant[2], float)))
        for n, vt in groups:
            for _ in range(n):
                az_s = rng.uniform(-60, 60) if np.all(vt == 0) else rng.uniform(5, 40)
                az_v = az_s - math.degrees(m.yaw)  # azimuth in the vehicle frame
                d = line_of_sight(math.radians(az_v), 0.0, 2)[0]
                vr = float(d @ (vt - v_s))
                dets.append(Detection(rng.uniform(3, 50), vr + sig_v * rng.standard_normal(),
                                      az_s + sig_a * rng.standard_normal(), 15, 1, 0, 0, velocity_std=sig_v,
                                      angle_std_deg=sig_a))
        scans.append(dets)
    return scans


CORNERS = [SensorMount(0.8, 3.6, -math.pi / 4), SensorMount(-0.8, 3.6, math.pi / 4),
           SensorMount(0.8, -0.9, -3 * math.pi / 4), SensorMount(-0.8, -0.9, 3 * math.pi / 4)]


def test_multi_sensor_joint_estimate_velocity_and_yaw_rate():
    rng = np.random.default_rng(61)
    v, w = np.array([0.0, 10.0]), 0.25
    errs, z, single_err = [], [], []
    for k in range(150):
        # every other scan a vehicle fills 74 % of the front-right radar's view (70 of 95 points); the
        # other three radars' stationary world (75 points) still outnumbers it
        dom = (0, 70, (-2.0, 8.0)) if k % 2 else None
        scans = _vehicle_scans(rng, v, w, CORNERS, dominant=dom)
        est = estimate_ego_motion(scans, CORNERS, rng=k)
        assert est.ok, est.quality
        e = est.state - np.array([v[0], v[1], w])
        errs.append(e)
        z.append(e / est.std)
        if dom is not None:
            s0 = estimate_ego_velocity(scans[0], rng=k)
            single_err.append(np.linalg.norm(s0.velocity - _sensor_velocity_truth(v, w, CORNERS[0])))
    rmse = np.sqrt(np.mean(np.square(errs), axis=0))
    zr = np.sqrt(np.mean(np.square(z), axis=0))
    print(f"\n4 corner radars, 10 m/s, yaw rate 0.25 rad/s: RMSE vx {rmse[0] * 1e3:.1f} vy {rmse[1] * 1e3:.1f} mm/s, "
          f"yaw rate {math.degrees(rmse[2]):.2f} deg/s; normalised RMS {zr.round(2)}; the dominated radar alone: "
          f"median error {np.median(single_err):.2f} m/s")
    assert rmse[0] < 0.05 and rmse[1] < 0.05 and rmse[2] < math.radians(0.5)
    assert np.all(np.abs(zr - 1) < 0.25)
    assert np.median(single_err) > 1.0
    # the joint estimate gives each radar's own velocity too
    np.testing.assert_allclose(est.sensor_velocity(CORNERS[1]), _sensor_velocity_truth(v, w, CORNERS[1]), atol=0.1)


def _sensor_velocity_truth(v, w, m):
    vv = np.array([v[0] - w * m.y, v[1] + w * m.x])
    c, s_ = math.cos(m.yaw), math.sin(m.yaw)
    return np.array([c * vv[0] + s_ * vv[1], -s_ * vv[0] + c * vv[1]])


def test_ego_tracker_with_mounts_follows_turn():
    """Scan-to-scan filter on the joint (vx, vy, yaw rate) through a varying turn; from scan 20 on a
    vehicle floods one radar with MORE points than all four radars' stationary world together
    (120 vs 60): beyond what one scan can resolve, so the Kalman prior has to carry it."""
    rng = np.random.default_rng(71)
    trk = EgoVelocityTracker(CORNERS)
    errs, single_bad, statuses = [], 0, []
    for k in range(40):
        w = 0.3 * math.sin(0.5 * k * 0.05)
        v = np.array([0.0, 8.0 + 0.5 * k * 0.05])
        dom = (0, 120, (-2.0, 8.0)) if 20 <= k < 30 else None
        scans = _vehicle_scans(rng, v, w, CORNERS, n_static=15, dominant=dom)
        step = trk.update(scans, 0.05 * k)
        statuses.append(step.status)
        if dom is not None:
            one = estimate_ego_motion(scans, CORNERS, rng=k)
            single_bad += (not one.ok) or np.linalg.norm(one.velocity - v) > 0.5
        errs.append(np.r_[step.velocity - v, step.yaw_rate - w])
    rmse = np.sqrt(np.mean(np.square(errs), axis=0))
    print(f"\nego tracker, 4 radars: RMSE vx {rmse[0] * 1e3:.1f} vy {rmse[1] * 1e3:.1f} mm/s, yaw rate "
          f"{math.degrees(rmse[2]):.2f} deg/s; single joint scans wrong/flagged during the flood {single_bad}/10; "
          f"statuses {sorted(set(statuses))}")
    assert rmse[0] < 0.05 and rmse[1] < 0.05 and rmse[2] < math.radians(1.0)
    assert "reinit" not in statuses


def test_single_radar_group_does_not_raise_and_flags_yaw_rate():
    """RadarScenes crash: only one of four radars has detections -> the yaw rate is unmeasured."""
    rng = np.random.default_rng(81)
    v, w = np.array([0.0, 9.0]), 0.1
    scans = _vehicle_scans(rng, v, w, CORNERS)
    only = [scans[0], [], [], []]
    est = estimate_ego_motion(only, CORNERS)
    print(f"\none radar only: quality {est.quality}, yaw observed {est.yaw_rate_observed}, "
          f"std {est.std.round(3)}")
    assert est.quality == "poor_geometry" and not est.yaw_rate_observed and est.std[2] > 1e3
    np.testing.assert_allclose(est.sensor_measurement[1], _sensor_velocity_truth(v, w, CORNERS[0]), atol=0.1)
    # with a prior (as inside the tracker) the yaw rate comes from the prior and the velocity is usable
    prior = (np.array([0.0, 9.0, 0.1]), np.diag([0.2, 0.2, 0.05]) ** 2)
    est = estimate_ego_motion(only, CORNERS, prior=prior)
    assert est.ok and not est.yaw_rate_observed
    assert np.all(np.abs(est.velocity - v) < 3 * est.std[:2] + 0.05)
    # empty everywhere: no exception either
    assert not estimate_ego_motion([[], [], [], []], CORNERS).ok
    # the tracker takes single-radar scans in its stride
    trk = EgoVelocityTracker(CORNERS)
    errs = []
    for k in range(30):
        scans = _vehicle_scans(rng, v, w, CORNERS, n_static=15)
        if k % 3:  # only radar k % 4 reports this time
            scans = [d if i == k % 4 else [] for i, d in enumerate(scans)]
        step = trk.update(scans, 0.05 * k)
        assert step.ok
        errs.append(np.r_[step.velocity - v, step.yaw_rate - w])
    rmse = np.sqrt(np.mean(np.square(errs), axis=0))
    print(f"   tracker with 2 of 3 scans single-radar: RMSE {rmse[:2].round(3)} m/s, yaw rate "
          f"{math.degrees(rmse[2]):.2f} deg/s")
    assert np.all(rmse[:2] < 0.05) and rmse[2] < math.radians(1.0)


def test_near_coincident_radars_flagged_not_singular():
    """Two radars almost at the same spot: the yaw rate is barely measured -> poor_geometry, with an
    honest (huge) std rather than the 1e12 normalised errors seen on real data."""
    rng = np.random.default_rng(82)
    mounts = [SensorMount(0.0, 3.6, 0.0), SensorMount(0.02, 3.6, 0.05)]
    v, w = np.array([0.0, 9.0]), 0.1
    z = []
    for k in range(50):
        est = estimate_ego_motion(_vehicle_scans(rng, v, w, mounts), mounts, rng=k)
        assert est.quality == "poor_geometry"
        z.append((est.state - np.array([v[0], v[1], w])) / est.std)
    zr = np.sqrt(np.mean(np.square(z), axis=0))
    print(f"\nnear-coincident radars: always poor_geometry; normalised error RMS {zr.round(2)}")
    assert np.all(zr < 3)


def test_coasting_std_covers_error_under_acceleration():
    """No usable detections for 1.5 s while the car accelerates at 2 m/s^2: the coasting std must
    cover the growing error; a few detections per scan (partial updates) keep the error small."""
    a = 2.0
    for mode in ("none", "two"):
        rng = np.random.default_rng(83)
        trk = EgoVelocityTracker()
        z, err = [], []
        for k in range(50):
            t = 0.05 * k
            v = np.array([0.0, 8.0 + (a * (t - 1.0) if t > 1.0 else 0.0)])
            n = 25 if t <= 1.0 else (0 if mode == "none" else 2)
            dets, _ = _scan(rng, v, n)
            step = trk.update(dets, t)
            if t > 1.0:
                assert step.status == ("coast" if mode == "none" else "partial")
                e = step.velocity - v
                err.append(np.max(np.abs(e)))
                z.append(np.max(np.abs(e) / step.std))
        print(f"\n{mode} detections while accelerating: max error {max(err):.2f} m/s, max |error|/std {max(z):.2f}")
        assert max(z) < 3
        if mode == "two":
            assert max(err) < 0.5
