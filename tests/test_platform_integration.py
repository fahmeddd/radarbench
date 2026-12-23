"""A radar on the move, end to end: simulate_frame/simulate_scene(platform=...), clutter,
multipath and SAR tracks all driven by one Platform.

Every accuracy check reports range, radial velocity relative to the radar AND
ground (world-frame) velocity against truth. Skipped until the integration patch
(``platform=`` in simulate_frame) has been applied.
"""

import inspect
import math

import numpy as np
import pytest

import radarbench as rb
from radarbench import clutter as cl
from radarbench.multipath import Multipath, Surface
from radarbench.platform import (
    Box,
    Platform,
    Schedule,
    TimeVarying,
    WorldTarget,
    ground_radial_velocity,
    stationary_radial_velocity,
)
from radarbench.simulate import CartesianTarget, simulate_frame, simulate_scene

pytestmark = pytest.mark.skipif("platform" not in inspect.signature(simulate_frame).parameters,
                                reason="platform integration patch not applied yet")

RADAR = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)
HW = rb.RadarHardware(tx_power_w=0.1, tx_gain_db=20, rx_gain_db=20, noise_figure_db=10)


def _score(platform, targets, blockers=(), n_frames=4, frame_period=0.25):
    """Run simulate_scene + pipeline; rows of (range err, radial v err, ground radial v err, v_r + v_ego.u)."""
    pipe = rb.RadarPipeline(RADAR)
    rows, seen = [], []
    for t, raw, truth in simulate_scene(RADAR, targets, n_frames, frame_period, rng=7, platform=platform,
                                        blockers=blockers):
        seen.append([tr.label for tr in truth])
        for m, tr in zip(rb.match_detections(pipe.process(raw).detections, truth), truth):
            assert m.matched, (t, tr.label)
            v_meas, az_meas = tr.velocity + m.velocity_error, tr.angle_deg + m.angle_error_deg
            gnd = float(ground_radial_velocity(v_meas, az_meas, tr.elevation_deg, platform, t))
            ego = float(stationary_radial_velocity(platform, t, tr.angle_deg, tr.elevation_deg))
            rows.append((m.range_error, m.velocity_error, gnd - tr.ground_radial_velocity, tr.velocity - ego
                         - tr.ground_radial_velocity))
    return np.array(rows), seen


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


PARKED = [WorldTarget((x, y, 0.5), snr_db=15, label=f"parked {x:+.0f},{y:.0f}")
          for x, y in ((-3, 14), (3, 20), (-3, 26), (3, 32), (-3, 38))]


def test_moving_car_sees_parked_cars_at_true_range_and_velocity():
    car = Platform.constant_velocity((0, 0, 0.5), (0, 10, 0))  # 10 m/s North
    r, _ = _score(car, PARKED)
    print(f"car 10 m/s, {len(r)} parked-car looks: range RMSE {_rms(r[:, 0]) * 100:.2f} cm, radial velocity "
          f"RMSE {_rms(r[:, 1]) * 1e3:.2f} mm/s, ground velocity RMSE {_rms(r[:, 2]) * 1e3:.2f} mm/s, "
          f"truth |v_r + v_ego.u| max {np.max(np.abs(r[:, 3])):.1e} m/s")
    assert np.all(np.abs(r[:, 0]) < 0.03) and np.all(np.abs(r[:, 1]) < 0.02)
    assert np.all(np.abs(r[:, 2]) < 0.05)       # parked: ground velocity ~0
    assert np.all(np.abs(r[:, 3]) < 1e-9)       # truth obeys v_r = -v_ego . u


def test_turning_car_with_lever_arm_and_pitch():
    """Per-pulse geometry: the car yaws 20 deg/s during every dwell; radar on the bumper, tilted 2 deg up."""
    car = Platform.turning_car(speed=8, turn_rate_deg_s=20, height=0.5).mounted(pitch_deg=2, lever_arm=(0.3, 2.0, 0))
    # parked cars placed ahead of the car at each frame start (it turns left)
    tg = []
    for k, t in enumerate((0.0, 0.25, 0.5, 0.75)):
        s = car.state(t)
        for side, dist in ((-1, 15.0), (1, 22.0)):
            p = s.antenna_position + s.antenna_rotation @ np.array([side * 2.5, dist, 0.0])
            tg.append(WorldTarget(p, snr_db=15, label=f"f{k} {side:+d}", appear=t - 0.01, disappear=t + 0.2))
    r, seen = _score(car, tg)
    assert [len(s) for s in seen] == [2, 2, 2, 2]
    print(f"turning car 8 m/s, 20 deg/s, lever arm 2 m: range RMSE {_rms(r[:, 0]) * 100:.2f} cm, radial velocity "
          f"RMSE {_rms(r[:, 1]) * 1e3:.2f} mm/s, ground velocity RMSE {_rms(r[:, 2]) * 1e3:.2f} mm/s")
    assert np.all(np.abs(r[:, 0]) < 0.03) and np.all(np.abs(r[:, 1]) < 0.02) and np.all(np.abs(r[:, 2]) < 0.06)


def test_truck_hides_a_parked_car_until_the_radar_passes():
    """A parked van (box) on the left hides the cars behind it; once the radar is past the van they
    reappear, and cars the radar has passed (behind the antenna) drop out."""
    car = Platform.constant_velocity((0, 0, 0.5), (0, 10, 0))
    van = Box(centre=(-2.0, 20.0, 0.75), size=(1.8, 4.5, 1.5))
    r, seen = _score(car, PARKED, blockers=[van], n_frames=3, frame_period=1.2)
    # by hand (sight line from the radar to (-3, y) crosses the van's x range [-2.9, -1.1] at y 17.75-22.25):
    assert seen[0] == ["parked -3,14", "parked +3,20", "parked +3,32"]          # radar at y=0: 26 and 38 hidden
    assert seen[1] == ["parked -3,14", "parked +3,20", "parked +3,32"]          # y=12: still hidden
    assert seen[2] == ["parked -3,26", "parked +3,32", "parked -3,38"]          # y=24: past the van; 14, 20 behind
    print(f"occlusion: visible per frame {[len(s) for s in seen]}; range RMSE {_rms(r[:, 0]) * 100:.2f} cm, "
          f"radial velocity RMSE {_rms(r[:, 1]) * 1e3:.2f} mm/s, ground velocity RMSE {_rms(r[:, 2]) * 1e3:.2f} mm/s")
    assert np.all(np.abs(r[:, 0]) < 0.03) and np.all(np.abs(r[:, 1]) < 0.03) and np.all(np.abs(r[:, 2]) < 0.06)


def test_moving_target_ground_velocity_from_moving_radar():
    car = Platform.constant_velocity((0, 0, 0.5), (0, 10, 0))
    cyclist = CartesianTarget(x=4, y=25, z=0.5, vx=-1.0, vy=5.0, snr_db=15, label="cyclist")  # world coords
    r, _ = _score(car, [cyclist])
    print(f"cyclist (5 m/s ground) from car: range RMSE {_rms(r[:, 0]) * 100:.2f} cm, radial velocity RMSE "
          f"{_rms(r[:, 1]) * 1e3:.2f} mm/s, ground radial velocity RMSE {_rms(r[:, 2]) * 1e3:.2f} mm/s")
    assert np.all(np.abs(r[:, 1]) < 0.02) and np.all(np.abs(r[:, 2]) < 0.05)


# ------------------------------------------------------------------ clutter
def _xband(n_rx=1):
    return rb.FMCW(fc=10e9, bandwidth=150e6, chirp_duration=100e-6, idle_time=20e-6,
                   sample_rate=2.56e6, n_samples=256, n_chirps=128, n_rx=n_rx)


def test_clutter_with_forward_platform_equals_scalar_velocity():
    wf = _xband()
    kw = dict(radar_height=5, sigma_v=0.05, azimuth_beamwidth_deg=6, r_min=60, r_max=240, seed=4)
    a = cl.SurfaceClutter(platform_velocity=10.0, **kw).echo(wf, 0.0, None, HW, 1)
    plat = Platform.constant_velocity((0, 0, 5), (0, 10, 0))
    b = cl.SurfaceClutter(platform_velocity=plat, **kw).echo(wf, 0.0, None, HW, 1)
    err = np.max(np.abs(a - b)) / np.max(np.abs(a))
    print(f"clutter: Platform(10 m/s forward) vs platform_velocity=10.0: max rel. difference {err:.1e}")
    assert err < 1e-9


def test_clutter_ridge_follows_the_mount():
    """Forward-looking: clutter at -V. Side-looking (mount yaw 90): clutter at ~0 (moving sideways to the beam)."""
    wf = _xband()
    peaks = {}
    for name, mount in (("forward", 0.0), ("side", 90.0)):
        plat = Platform.constant_velocity((0, 0, 5), (0, 10, 0)).mounted(yaw_deg=mount)
        eff = cl.SurfaceClutter(radar_height=5, sigma_v=0.05, azimuth_beamwidth_deg=6, r_min=60, r_max=240,
                                platform_velocity=plat, seed=4)
        rd = rb.doppler_process(wf.range_compress(eff.echo(wf, 0.0, None, HW, 1), "hann"), "hann")
        p = (np.abs(rd[0]) ** 2)[:, 60:230].sum(1)
        peaks[name] = wf.velocity_axis()[np.argmax(p)]
    print(f"clutter ridge peak: forward {peaks['forward']:+.2f} m/s (nearest bin to -10 cos(el) = -9.99; bins 0.97 m/s), "
          f"side-looking {peaks['side']:+.2f} m/s (expect 0)")
    assert peaks["forward"] == pytest.approx(-10.0, abs=wf.velocity_resolution)
    assert peaks["side"] == pytest.approx(0.0, abs=wf.velocity_resolution)


def test_rain_rate_schedule_changes_clutter_power():
    wf = _xband()
    rain = cl.RainClutter(rain_rate_mm_h=1.0, r_min=20, r_max=200, seed=2, hardware=HW)
    eff = TimeVarying(rain, rain_rate_mm_h=Schedule([0.0, 1.0], [2.0, 32.0], kind="step"))
    pw = []
    for t0 in (0.0, 2.0):
        cube = simulate_frame(wf, [], HW, t0=t0, noise=False, rng=3, effects=[eff])
        pw.append(np.mean(np.abs(cube) ** 2))
    predicted = 10 * math.log10((32 / 2) ** 1.6)  # Z = 200 R^1.6, eta ~ Z
    measured = 10 * math.log10(pw[1] / pw[0])
    print(f"rain 2 -> 32 mm/h: clutter power +{measured:.2f} dB (Z-R law predicts +{predicted:.2f} dB)")
    assert measured == pytest.approx(predicted, abs=0.5)


# ------------------------------------------------------------------ multipath
def test_multipath_platform_matches_fixed_height_and_follows_heave():
    tgt = CartesianTarget(x=5.0, y=120.0, z=-2.0, vy=-4.0, snr_db=20, label="boat")  # radar frame (4 m up)
    wf = _xband(n_rx=4)
    fixed = Multipath(radar_height=4.0, surface=Surface("sea"))
    sc_a = fixed.scatterers(wf, 0.0, [tgt])
    # same geometry as a world scene: radar platform 4 m up at the origin, target at z = 2 m
    plat = Platform.stationary((0, 0, 4.0))
    world = WorldTarget((5.0, 120.0, 2.0), (0, -4.0, 0), snr_db=20)
    from radarbench.platform import relative_targets
    sc_b = Multipath(radar_height=plat, surface=Surface("sea")).scatterers(wf, 0.0, relative_targets([world], plat))
    for f in ("range", "velocity", "azimuth_deg", "elevation_deg", "amplitude"):
        assert np.allclose(getattr(sc_a, f), getattr(sc_b, f), atol=1e-9), f
    # heave: radar rising at w m/s changes the mirror path rate by w (h_t + h_r)/r_r, the direct by -w (h_t - h_r)/r_d
    w = 0.8
    rising = Platform.constant_velocity((0, 0, 4.0), (0, 0, w), yaw_deg=0)
    t_mid = wf.dwell_time / 2
    sc_c = Multipath(radar_height=rising, surface=Surface("sea"), paths=("rr",)).scatterers(
        wf, 0.0, relative_targets([world], rising))
    h_r = 4.0 + w * t_mid
    d = math.hypot(5.0, 120.0 - 4.0 * t_mid)
    r_r = math.hypot(d, 2.0 + h_r)
    v_rr = (-(120.0 - 4.0 * t_mid) * 4.0 / d * d + w * (2.0 + h_r)) / r_r
    print(f"multipath on a rising platform: rr-path rate {sc_c.velocity[0]:+.4f} m/s vs geometry {v_rr:+.4f} m/s; "
          f"fixed-height vs Platform identical")
    assert sc_c.velocity[0] == pytest.approx(v_rr, abs=1e-3)


# ------------------------------------------------------------------ SAR
def test_sar_track_from_platform():
    from radarbench.sar.geometry import Track
    plane = Platform.constant_velocity((0, -300, 50), (40, 0, 0)).mounted(yaw_deg=90, lever_arm=(0, 0, -1))
    t = np.arange(256) * 1e-3
    tr = Track.from_platform(plane, t)
    ref = Track.linear((0, -300, 49), (40, 0, 0), 256, 1e-3)
    assert np.allclose(tr.positions, ref.positions) and tr.velocity_x == pytest.approx(40)
