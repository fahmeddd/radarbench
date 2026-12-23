"""Platform motion, frames and scene events (radarbench.platform).

First principles checked here: a radar measures *relative* motion, so a parked
object seen from a moving radar has radial velocity v_r = -v_ego . u (u = line of
sight). Every accuracy check reports range, radial velocity AND ground velocity
against truth.
"""

import math

import numpy as np
import pytest

import radarbench as rb
from radarbench.platform import (
    Box,
    Cylinder,
    Platform,
    RelativeTarget,
    Schedule,
    Sphere,
    TimeVarying,
    WorldTarget,
    attitude_from_matrix,
    attitude_matrix,
    direction_from_az_el,
    ground_radial_velocity,
    line_of_sight,
    pulse_geometry,
    relative_geometry,
    relative_targets,
    stationary_radial_velocity,
)
from radarbench.simulate import CartesianTarget, Target, simulate_frame

RADAR = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)


# ---------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------

def test_attitude_matrix_is_a_rotation_and_round_trips():
    rng = np.random.default_rng(0)
    yaw, pitch, roll = rng.uniform(-3, 3, 50), rng.uniform(-1.4, 1.4, 50), rng.uniform(-3, 3, 50)
    R = attitude_matrix(yaw, pitch, roll)
    assert np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(R), 1.0)
    y2, p2, r2 = attitude_from_matrix(R)
    assert np.allclose(np.angle(np.exp(1j * (y2 - yaw))), 0, atol=1e-10)
    assert np.allclose(p2, pitch, atol=1e-10)
    assert np.allclose(np.angle(np.exp(1j * (r2 - roll))), 0, atol=1e-10)


def test_sign_conventions_by_hand():
    # yaw 90 deg (counter-clockwise from North): forward points West
    assert np.allclose(attitude_matrix(math.pi / 2, 0, 0) @ [0, 1, 0], [-1, 0, 0], atol=1e-12)
    # pitch +: nose up
    assert attitude_matrix(0, 0.1, 0) @ np.array([0, 1, 0]) @ [0, 0, 1] > 0
    # roll +: right side down
    assert attitude_matrix(0, 0, 0.1) @ np.array([1, 0, 0]) @ [0, 0, 1] < 0


def test_world_body_antenna_round_trip_with_mount_and_lever_arm():
    p = Platform.ship(speed=4, yaw_deg=30, roll_deg=6, pitch_deg=3, heave_m=0.7).mounted(
        yaw_deg=90, pitch_deg=-4, roll_deg=2, lever_arm=(1.0, -2.0, 15.0))
    t = np.linspace(0, 9, 13)
    pts = np.random.default_rng(1).uniform(-100, 100, (13, 3))
    back = p.point_antenna_to_world(p.point_world_to_antenna(pts, t), t)
    assert np.allclose(back, pts, atol=1e-9)
    v = np.random.default_rng(2).standard_normal((13, 3))
    assert np.allclose(p.world_to_body(p.body_to_world(v, t), t), v, atol=1e-12)
    assert np.allclose(p.world_to_antenna(p.antenna_to_world(v, t), t), v, atol=1e-12)
    # mount yaw 90 (no tilt): the antenna looks out of the left side of the body
    s = p.mounted(yaw_deg=90, lever_arm=(1.0, -2.0, 15.0)).state(0.0)
    assert np.allclose(s.antenna_rotation[:, 1], s.rotation @ [-1, 0, 0], atol=1e-12)


# ---------------------------------------------------------------------------
# radial velocity of the world from a moving radar
# ---------------------------------------------------------------------------

def test_stationary_object_has_minus_ego_velocity_along_line_of_sight():
    car = Platform.constant_velocity((0, 0, 0.5), (0, 12, 0))  # 12 m/s North
    t = 2.0  # radar at (0, 24, 0.5)
    pole = np.array([5.0, 36.0, 0.5])
    g = relative_geometry(car, pole, (0, 0, 0), t)
    # hand calculation: offset (5, 12, 0), range 13, u = (5/13, 12/13, 0), v_r = -12 * 12/13
    assert g.range == pytest.approx(13.0)
    assert g.radial_velocity == pytest.approx(-144 / 13)
    assert g.azimuth_deg == pytest.approx(math.degrees(math.atan2(5, 12)))
    assert g.ground_radial_velocity == pytest.approx(0.0)
    # the same number from the clutter-ridge helper
    assert stationary_radial_velocity(car, t, g.azimuth_deg, 0.0) == pytest.approx(-144 / 13)
    # and it is the rate of change of range (finite difference)
    h = 1e-4
    r = [relative_geometry(car, pole, (0, 0, 0), t + k * h).range for k in (-1, 1)]
    assert (r[1] - r[0]) / (2 * h) == pytest.approx(g.radial_velocity, abs=1e-6)
    print(f"parked pole: range {g.range:.3f} m (hand 13), v_r {g.radial_velocity:.4f} m/s (hand {-144 / 13:.4f}), "
          f"ground v_r {g.ground_radial_velocity:.1e} m/s (truth 0)")


def test_moving_target_relative_and_ground_velocity():
    car = Platform.constant_velocity((0, 0, 0), (0, 10, 0))
    other = WorldTarget((0, 50, 0), (0, -15, 0))  # oncoming at 15 m/s
    g = relative_geometry(car, *other.state(0.0), 0.0)
    assert g.radial_velocity == pytest.approx(-25.0)
    assert g.ground_radial_velocity == pytest.approx(-15.0)
    assert np.allclose(g.ground_velocity, [0, -15, 0])


def test_attitude_shifts_azimuth_and_elevation_by_hand():
    tgt = np.array([0.0, 100.0, 0.0])  # due North, level with the radar
    base = relative_geometry(Platform.stationary(), tgt, 0, 0.0)
    yawed = relative_geometry(Platform.stationary(yaw_deg=10), tgt, 0, 0.0)
    pitched = relative_geometry(Platform.stationary(pitch_deg=5), tgt, 0, 0.0)
    assert base.azimuth_deg == pytest.approx(0) and base.elevation_deg == pytest.approx(0)
    assert yawed.azimuth_deg == pytest.approx(10.0)       # nose turned left -> target appears 10 deg right
    assert pitched.elevation_deg == pytest.approx(-5.0)   # nose up 5 -> target appears 5 deg low
    # roll 30 deg (right side down), target at azimuth 20: d_body = Ry(-30) d_world
    a, r = math.radians(20), math.radians(30)
    tg2 = 100 * np.array([math.sin(a), math.cos(a), 0])
    rolled = relative_geometry(Platform.stationary(roll_deg=30), tg2, 0, 0.0)
    assert rolled.elevation_deg == pytest.approx(math.degrees(math.asin(math.sin(r) * math.sin(a))))
    assert rolled.azimuth_deg == pytest.approx(math.degrees(math.atan2(math.cos(r) * math.sin(a), math.cos(a))))
    # a mount tilt adds the same way as a body pitch
    tilted = relative_geometry(Platform.stationary().mounted(pitch_deg=-3), tgt, 0, 0.0)
    assert tilted.elevation_deg == pytest.approx(3.0)


def test_yaw_shifts_measured_azimuth_in_simulation():
    """Measured with the full chain: turn the radar 8 deg and the detection moves 8 deg (+ range and velocity)."""
    # a moving target (the pipeline notches zero Doppler, where a parked object would sit)
    tgt = WorldTarget((-4.0, 20.0, 0.0), (0.0, -3.0, 0.0), snr_db=15, label="cyclist")
    out = []
    for yaw in (0.0, 8.0):
        plat = Platform.stationary(yaw_deg=yaw)
        rt = RelativeTarget(tgt, plat)
        truth = rt.at(RADAR.dwell_time / 2)
        raw = simulate_frame(RADAR, [rt], rng=3)
        m = rb.match_detections(rb.RadarPipeline(RADAR).process(raw).detections, [truth])[0]
        assert m.matched
        out.append((truth.angle_deg + m.angle_error_deg, m.range_error, m.velocity_error))
    shift = out[1][0] - out[0][0]
    print(f"yaw +8 deg: measured azimuth shift {shift:.3f} deg; range errors {out[0][1]:+.4f}/{out[1][1]:+.4f} m, "
          f"velocity errors {out[0][2]:+.4f}/{out[1][2]:+.4f} m/s")
    assert shift == pytest.approx(8.0, abs=0.3)
    assert all(abs(o[1]) < 0.05 and abs(o[2]) < 0.05 for o in out)


def test_lever_arm_under_roll_adds_expected_velocity():
    """Radar 20 m up a mast: roll A sin(W t) swings it sideways at h A W cos(W t)."""
    h, A, T = 20.0, math.radians(5.0), 8.0
    W = 2 * math.pi / T
    ship = Platform.ship(speed=0.0, roll_deg=5.0, roll_period=T, pitch_deg=0.0, heave_m=0.0,
                         lever_arm=(0, 0, h))
    t = np.linspace(0, T, 33)
    va = ship.antenna_velocity(t)
    roll = A * np.sin(W * t)
    # exact: antenna at h (sin roll, 0, cos roll) -> velocity h roll' (cos roll, 0, -sin roll)
    rate = h * A * W * np.cos(W * t)
    assert np.allclose(va[:, 0], rate * np.cos(roll), atol=1e-6)
    assert np.allclose(va[:, 2], -rate * np.sin(roll), atol=1e-6)
    assert np.max(np.abs(va[:, 0])) == pytest.approx(h * A * W, rel=1e-6)  # 1.371 m/s
    # a buoy dead ahead now shows the swing in its radial velocity only through the tiny sideways
    # component, while a buoy abeam (to the right) sees all of it: v_r = -v_x
    g = relative_geometry(ship, (500.0, 0.0, 0.0), 0, 0.0)
    assert g.radial_velocity == pytest.approx(-h * A * W, rel=1e-3)
    print(f"mast 20 m, roll 5 deg / 8 s: peak swing {np.max(np.abs(va[:, 0])):.4f} m/s (theory {h * A * W:.4f}); "
          f"buoy abeam v_r {g.radial_velocity:+.4f} m/s, ground v_r {g.ground_radial_velocity:+.1e}")


# ---------------------------------------------------------------------------
# motion models
# ---------------------------------------------------------------------------

def test_turning_car_circle_and_centripetal_acceleration():
    car = Platform.turning_car(speed=10, turn_rate_deg_s=15, straight_before=2, turn_duration=6)
    R = 10 / math.radians(15)
    t = np.linspace(2, 8, 25)
    p = car.position(t)
    centre = np.array([-R, 20.0])  # left turn from heading North at (0, 20)
    assert np.allclose(np.hypot(p[:, 0] - centre[0], p[:, 1] - centre[1]), R)
    assert np.allclose(np.linalg.norm(car.acceleration(t[1:-1]), axis=-1), 10 ** 2 / R)
    assert np.allclose(np.linalg.norm(car.velocity(np.linspace(0, 12, 50)), axis=-1), 10)
    yaw = car.attitude(np.array([0.0, 5.0, 10.0]))[0]
    assert np.degrees(yaw) == pytest.approx([0, 45, 90])
    # velocity is the derivative of position, also across segment joins
    tt = np.array([1.0, 2.0, 5.0, 8.0, 9.0])
    fd = (car.position(tt + 1e-5) - car.position(tt - 1e-5)) / 2e-5
    assert np.allclose(fd, car.velocity(tt), atol=1e-4)


def test_waypoints_smooth_turns():
    p = Platform.waypoints([(0, 0), (0, 50), (50, 50), (50, 0)], speed=10, turn_radius=10)
    t = np.linspace(0, 14, 1401)
    v = p.velocity(t)
    assert np.allclose(np.linalg.norm(v, axis=-1), 10)
    assert np.max(np.linalg.norm(np.diff(v, axis=0), axis=-1)) < 10 * 0.011  # no heading jumps
    pos = p.position(t)
    # passes within (sqrt(2)-1) R of each corner (fillet), never further
    for corner in ((0, 50), (50, 50)):
        dmin = np.min(np.hypot(pos[:, 0] - corner[0], pos[:, 1] - corner[1]))
        assert dmin == pytest.approx((math.sqrt(2) - 1) * 10, abs=0.05)


def test_sampled_track_interpolates_a_known_motion():
    truth = Platform.turning_car(speed=8, turn_rate_deg_s=10, height=1.0)
    ts = np.arange(0, 10.01, 0.1)  # 10 Hz GPS/IMU log
    s = truth.state(ts)
    att = np.degrees(np.stack([s.yaw, s.pitch, s.roll], axis=-1))
    log = Platform.from_samples(ts, s.position, att, s.velocity)
    tq = np.linspace(0.5, 9.5, 77)
    assert np.max(np.linalg.norm(log.position(tq) - truth.position(tq), axis=-1)) < 1e-4
    assert np.max(np.linalg.norm(log.velocity(tq) - truth.velocity(tq), axis=-1)) < 5e-3
    log2 = Platform.from_samples(ts, s.position)  # positions only: attitude from the velocity
    assert np.allclose(np.degrees(log2.attitude(tq)[0]), np.degrees(truth.attitude(tq)[0]), atol=0.05)


def test_to_track_and_back_for_sar():
    plane = Platform.constant_velocity((0, -500, 100), (50, 0, 0)).mounted(yaw_deg=90)
    tr = plane.to_track(np.arange(64) * 1e-3)
    assert tr.velocity_x == pytest.approx(50)
    back = Platform.from_track(tr)
    assert np.allclose(back.position(0.031), plane.position(0.031))


def test_pulse_geometry_matches_trajectory_and_mid_dwell_truth():
    car = Platform.turning_car(speed=15, turn_rate_deg_s=20)
    tg = WorldTarget((6.0, 25.0, 0.5), snr_db=10)
    g = pulse_geometry(car, [tg], RADAR, t0=0.4)[0]
    assert g.range.shape == (RADAR.n_pulses,)
    rt = RelativeTarget(tg, car)
    tt = 0.4 + np.arange(RADAR.n_pulses) * RADAR.pri + RADAR.fast_time()[0]
    assert np.allclose(rt.trajectory(tt)[0], g.range)
    # the mid-dwell radial velocity is the dwell-average range rate (to second order)
    tm = 0.4 + RADAR.dwell_time / 2
    rate = (g.range[-1] - g.range[0]) / (tt[-1] - tt[0])
    assert rt.at(tm).velocity == pytest.approx(rate, abs=2e-3)


# ---------------------------------------------------------------------------
# scene events: appear/disappear, occlusion, schedules
# ---------------------------------------------------------------------------

def test_appear_and_disappear():
    tg = WorldTarget((0, 30, 0), appear=1.0, disappear=3.0, label="door")
    car = Platform.stationary()
    assert [len(relative_targets([tg], car, t)) for t in (0.5, 1.0, 2.9, 3.0)] == [0, 1, 1, 0]


def test_behind_the_antenna_and_field_of_view():
    car = Platform.constant_velocity((0, 0, 0.5), (0, 10, 0))
    passed = WorldTarget((3, 5, 0.5))      # ahead at t=0, behind the radar after t=0.5 s
    wide = WorldTarget((10, 10, 0.5))      # 45 deg to the right
    assert len(relative_targets([passed], car, 0.0)) == 1 and len(relative_targets([passed], car, 1.0)) == 0
    assert len(relative_targets([wide], car, 0.0, field_of_view_deg=120)) == 1
    assert len(relative_targets([wide], car, 0.0, field_of_view_deg=60)) == 0


def test_occlusion_geometry():
    radar = np.array([0.0, 0.0, 1.0])
    truck = Box(centre=(0, 20, 1.5), size=(2.5, 8, 3))
    assert not line_of_sight(radar, (0, 40, 1), [truck])            # straight through it
    assert line_of_sight(radar, (0, 40, 8), [truck])               # over the roof: z at the front face (y=16) is 3.8 m
    assert not line_of_sight(radar, (0, 40, 5.5), [truck])         # z at the front face is 2.8 m < 3 m roof
    assert line_of_sight(radar, (5, 40, 1), [truck])               # beside it (x at y=16..24 > 1.25)
    assert line_of_sight(radar, (0, 10, 1), [truck])               # in front of it
    assert line_of_sight(radar, (0, 16, 1), [truck])               # on its front face: not self-hidden
    rotated = Box(centre=(0, 20, 1.5), size=(2.5, 8, 3), yaw_deg=90)  # now 8 m wide across the road
    assert not line_of_sight(radar, (3, 40, 1), [rotated])
    pole = Cylinder((0.0, 10.0), 0.3, 0, 6)
    assert not line_of_sight(radar, (0, 30, 1), [pole])
    assert line_of_sight(radar, (2, 30, 1), [pole])               # passes 0.67 m from the axis
    assert line_of_sight(radar, (0, 30, 20), [pole])               # over the top (z = 7.3 m at y = 10)
    ball = Sphere((0, 10, 1), 1.0)
    assert not line_of_sight(radar, (0, 30, 1), [ball])
    assert line_of_sight(radar, (0, 30, 7), [ball])                # passes 1.96 m from the centre
    # vectorised: many targets at once
    xs = np.linspace(-6, 6, 13)
    clear = line_of_sight(radar, np.stack([xs, np.full(13, 40.0), np.ones(13)], -1), [truck])
    # hidden while |x| at y=16 (x*16/40) < 1.25  ->  |x| < 3.125
    assert np.array_equal(clear, np.abs(xs) >= 3.125)


def test_occluded_target_is_dropped_then_reappears():
    car = Platform.constant_velocity((0, 0, 1), (2, 0, 0), yaw_deg=0)  # facing North, sliding sideways
    truck = Box(centre=(0, 20, 1.5), size=(2.5, 8, 3))
    tg = WorldTarget((0, 40, 1), snr_db=10)
    vis = [len(relative_targets([tg], car, t, blockers=[truck])) for t in (0.0, 1.0, 2.0, 3.0)]
    assert vis == [0, 0, 1, 1]  # hidden while the radar's x < 2.08 m (sight line clears the box corner)


def test_schedule_and_time_varying_effect():
    s = Schedule([0, 10], [0, 20])
    assert s(5) == 10 and s(-1) == 0 and s(30) == 20
    st = Schedule([0, 10, 20], [1, 3, 5], kind="step")
    assert list(st(np.array([0, 9.9, 10, 25]))) == [1, 1, 3, 5]

    class Fake:
        def __init__(self):
            self.rain_rate_mm_h, self.seen, self._state = 0.0, [], {"cached": 1}

        def echo(self, wf, t0, targets, hardware, rng):
            self.seen.append(self.rain_rate_mm_h)
            return np.zeros(wf.raw_shape, complex)

    f = Fake()
    eff = TimeVarying(f, rain_rate_mm_h=s)
    assert getattr(eff, "scatterers", None) is None  # only what the effect has
    simulate_frame(RADAR, [Target(10, 0, snr_db=0)], t0=5.0, effects=[eff], rng=0)
    assert f.seen[0] == pytest.approx(10 + RADAR.dwell_time, rel=1e-9) and f._state == {}
    with pytest.raises(AttributeError):
        TimeVarying(f, sea_state=s)


# ---------------------------------------------------------------------------
# end to end (works with today's simulate_frame: RelativeTarget has a trajectory)
# ---------------------------------------------------------------------------

def test_moving_car_sees_parked_cars_at_true_range_and_velocity():
    car = Platform.constant_velocity((0, 0, 0.5), (0, 10, 0))
    parked = [WorldTarget((x, y, 0.5), snr_db=15, label=f"parked {x:+.0f},{y:.0f}")
              for x, y in ((-3, 12), (3, 18), (-3, 24), (3, 30))]
    pipe = rb.RadarPipeline(RADAR)
    rows = []
    for k, t0 in enumerate((0.0, 0.3, 0.6)):
        tm = t0 + RADAR.dwell_time / 2
        rel = relative_targets(parked, car, tm)
        truth = [r.at(tm) for r in rel]
        dets = pipe.process(simulate_frame(RADAR, rel, t0=t0, rng=k)).detections
        for m, tr in zip(rb.match_detections(dets, truth), truth):
            assert m.matched, tr.label
            v_meas = tr.velocity + m.velocity_error
            az_meas = tr.angle_deg + m.angle_error_deg
            ego = -stationary_radial_velocity(car, tm, tr.angle_deg, tr.elevation_deg)
            gnd = float(ground_radial_velocity(v_meas, az_meas, tr.elevation_deg, car, tm))
            rows.append((m.range_error, m.velocity_error, tr.velocity + ego, gnd - tr.ground_radial_velocity))
    r = np.array(rows)
    print(f"moving car 10 m/s, {len(r)} parked-car looks: range RMSE {np.sqrt(np.mean(r[:, 0] ** 2)) * 100:.2f} cm, "
          f"radial velocity RMSE {np.sqrt(np.mean(r[:, 1] ** 2)) * 1000:.2f} mm/s, "
          f"truth v_r + v_ego.u max {np.max(np.abs(r[:, 2])):.1e}, "
          f"ground velocity RMSE {np.sqrt(np.mean(r[:, 3] ** 2)) * 1000:.2f} mm/s")
    assert np.all(np.abs(r[:, 0]) < 0.03)    # 0.24 range bin
    assert np.all(np.abs(r[:, 1]) < 0.02)    # radial velocity vs truth
    assert np.all(np.abs(r[:, 2]) < 1e-9)    # truth itself obeys v_r = -v_ego . u
    assert np.all(np.abs(r[:, 3]) < 0.05)    # ground velocity ~0, as it should be for parked cars


def test_cartesian_target_is_read_as_world_coordinates():
    car = Platform.constant_velocity((0, 0, 0), (0, 5, 0))
    rt = relative_targets([CartesianTarget(x=0, y=20, vy=5, snr_db=10)], car)[0]
    s = rt.at(1.0)
    assert s.range == pytest.approx(20) and s.velocity == pytest.approx(0) and s.ground_radial_velocity == 5
    polar = Target(10, 1)
    assert relative_targets([polar], car)[0] is polar
    assert direction_from_az_el(90, 0) == pytest.approx([1, 0, 0])


def _rounded_log(grid=0.01):
    t = np.arange(0, 20, 0.01)
    p = np.column_stack([20 * np.sin(0.2 * t), 9 * t])  # a car weaving at 9 to 10 m/s
    v = np.column_stack([4 * np.cos(0.2 * t), np.full_like(t, 9.0)])
    return t, np.round(p / grid) * grid, v


def test_a_jittery_log_warns_and_smoothing_recovers_the_speed():
    """Positions rounded to 1 cm every 10 ms, as in a real car's log: neighbouring samples give speeds off by tens of
    cm/s; a 0.5 s parabola does not."""
    t, p, v = _rounded_log()
    with pytest.warns(UserWarning, match="jitter"):
        rough = Platform.from_samples(t, p)
    q = t[100:-100] + 0.003
    true = np.column_stack([4 * np.cos(0.2 * q), np.full_like(q, 9.0)])
    err = {
        n: np.median(np.linalg.norm(pl.velocity(q)[:, :2] - true, axis=1))
        for n, pl in (
            ("rough", rough),
            ("smooth", Platform.from_samples(t, p, smooth_s=0.5)),
            ("both", Platform.from_samples(t, p, velocities=v, smooth_s=0.5)),
        )
    }
    assert err["rough"] > 0.2 and err["smooth"] < 0.02 and err["both"] < 0.01, err
    place = Platform.from_samples(t, p, smooth_s=0.5).position(q)[:, :2]
    assert np.max(np.abs(place - np.column_stack([20 * np.sin(0.2 * q), 9 * q]))) < 0.01


def test_smoothing_keeps_a_parabola_and_clean_logs_do_not_warn(recwarn):
    t = np.linspace(0, 5, 51)
    p = np.column_stack([t, 2 * t + 0.5 * t ** 2, 0 * t])
    pl = Platform.from_samples(t, p, np.column_stack([10 * t, 0 * t, 0 * t]), smooth_s=0.6)
    q = np.array([0.0, 1.23, 4.9])
    np.testing.assert_allclose(pl.velocity(q), np.column_stack([np.ones(3), 2 + q, np.zeros(3)]), atol=1e-6)
    np.testing.assert_allclose(np.degrees(pl.angular_velocity(q)[:, 2]), 10, atol=1e-4)
    Platform.from_samples(t, p)
    assert not [w for w in recwarn if "jitter" in str(w.message)]


def _clean_drive(t):
    """Round a block with rounded corners: 8 m/s, exact positions."""
    h = 0.35 * np.sin(0.4 * t) + 0.2 * t
    fine = np.linspace(0, t[-1], 40001)
    g = 0.35 * np.sin(0.4 * fine) + 0.2 * fine
    step = np.diff(fine, prepend=0)
    return np.column_stack(
        [np.interp(t, fine, np.cumsum(8 * np.cos(g) * step)), np.interp(t, fine, np.cumsum(8 * np.sin(g) * step))]
    ), 8 * np.column_stack([np.cos(h), np.sin(h)])


def _uneven(kind):
    rng = np.random.default_rng(0)
    if kind == "1 Hz":
        return np.arange(0, 60, 1.0)
    if kind == "100 Hz, stamps vary by 0.5 ms":
        return np.sort(np.arange(0, 20, 0.01) + rng.uniform(-5e-4, 5e-4, 2000)) + 1e-3
    t = np.arange(0, 60, 0.1)
    if kind == "2 % dropped":
        return t[rng.random(len(t)) > 0.02]
    return t[(t < 20) | (t > 23)]


@pytest.mark.parametrize("kind", ["1 Hz", "100 Hz, stamps vary by 0.5 ms", "2 % dropped", "a gap of 3 s"])
def test_clean_logs_with_uneven_stamps_do_not_warn(kind, recwarn):
    t = _uneven(kind)
    p, v = _clean_drive(t)
    pl = Platform.from_samples(t, p)
    assert not [w for w in recwarn if "jitter" in str(w.message)]
    assert np.median(np.linalg.norm(pl.velocity(t)[:, :2] - v, axis=1)) < 0.1


def test_a_window_too_short_for_the_log_is_refused():
    t = np.arange(0, 60, 1.0)
    p, _ = _clean_drive(t)
    with pytest.raises(ValueError, match="fewer than 4 samples"):
        Platform.from_samples(t, p, smooth_s=0.5)
    with pytest.raises(ValueError, match="positive"):
        Platform.from_samples(t, p, smooth_s=-1.0)
