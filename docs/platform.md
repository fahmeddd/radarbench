# A radar on the move: platforms, frames and changing scenes

Most radar examples put the radar on a tripod. Real radars ride on cars, ships,
drones and aircraft. `radarbench.platform` describes **where the radar is, how
fast it moves and which way it points at every instant**, and turns objects in
the world into what the radar actually measures.

This page starts from nothing. If you know what range and Doppler are, you have
everything you need.

## 1. Why motion matters: everything is relative

A radar cannot see absolute positions or speeds. It measures two things about
each echo:

* **range** `R`: the distance from the antenna to the object, from the echo's delay;
* **radial velocity** `v_r`: how fast that distance is changing, from the Doppler
  shift (the echo's phase turning from chirp to chirp). Positive means the object
  and the radar are moving apart.

Write the antenna's position as `p_a` and its velocity `v_a`, and the target's as
`p_t`, `v_t` (all in the same fixed world frame). The arrow from radar to target is
`p_t - p_a`. Divide by its length and you get the **line-of-sight unit vector** `u`.
Then

```
R   = |p_t - p_a|
v_r = (v_t - v_a) . u        (the "." is a dot product: the part of a vector along u)
```

Look at what this says for a **parked car** (`v_t = 0`) seen from a radar driving at
10 m/s:

```
v_r = -v_a . u = -10 m/s x cos(angle between the road and the line of sight)
```

Dead ahead (angle 0) the parked car seems to rush at you at the full 10 m/s. At 45
degrees it closes at 7.1 m/s. Exactly beside you (90 degrees) its distance is not
changing at all, so `v_r = 0`. Every stationary thing (cars, walls, lamp posts, the
road itself) lies on this curve, often called the **clutter ridge**.

If we know the radar's own motion we can undo it. Adding `v_a . u` back gives the
target's **ground radial velocity** `v_t . u`, the part of its *own* motion along
the line of sight. For anything parked it is zero. RadarBench always reports both
numbers against truth: radial velocity (what the radar measures) and ground
velocity (what the object is really doing).

## 2. Three frames: world, body, antenna

A *frame* is a choice of three perpendicular axes. We need three of them.

| frame   | x       | y                       | z  | what lives there |
|---------|---------|-------------------------|----|------------------|
| world   | East    | North                   | Up | targets, buildings, the platform's path (ENU) |
| body    | right   | forward                 | up | the vehicle |
| antenna | right   | boresight (where it looks) | up | the array; azimuth and elevation are measured here |

The antenna frame is the one `simulate_frame` has always used: **azimuth**
`= atan2(x, y)` (positive to the right) and **elevation** `= atan2(z, horizontal
distance)` (positive up).

### Turning the body: yaw, pitch, roll

Three angles say how the vehicle is turned. They are applied in this order
(yaw first, then pitch, then roll):

* **yaw**: turn counter-clockwise as seen from above. Yaw 0 means the vehicle faces
  North; a car heading East has yaw -90 degrees.
* **pitch**: tip about the vehicle's right axis. Positive = nose **up**.
* **roll**: tip about the vehicle's forward axis. Positive = right side **down**.

In matrices (each `R` turns vectors about one axis):

```
R_world_from_body = Rz(yaw) @ Rx(pitch) @ Ry(roll)
```

Multiplying a body-frame vector by this matrix tells you the same arrow in world
coordinates; multiplying by its transpose goes back.

**Quick check you can do in your head.** Point the vehicle North, then yaw it 10
degrees to the left. A target due North is now 10 degrees to the *right* of the
nose, so it shows azimuth +10 degrees. Pitch the nose up 5 degrees and a target on
the horizon appears 5 degrees *below* boresight. The tests check exactly these.

### Mounting the antenna: rotation and lever arm

The antenna is bolted to the body. Two things describe how:

* a **mounting rotation** (the same three angles): `mount yaw = 90` looks out of the
  left side, `mount pitch = -3` tilts it 3 degrees down;
* a **lever arm**: where the antenna sits in body coordinates, e.g. `(0, 0, 20)` for
  20 m up a ship's mast.

The lever arm matters for velocity. When the body rotates, the antenna swings
around the body's reference point: its velocity is

```
v_antenna = v_body + omega x (R lever_arm)
```

where `omega` is the angular velocity and `x` the cross product. On a ship rolling
5 degrees with an 8 s period, a radar 20 m up the mast swings sideways at up to
`20 m x 0.0873 rad x 2 pi / 8 s = 1.37 m/s`. A buoy abeam then shows a Doppler that
wobbles by +/-1.37 m/s although nothing in the water moves.

## 3. Platforms

```python
import numpy as np
from radarbench.platform import Platform

tripod = Platform.stationary(position=(0, 0, 1.5), yaw_deg=0)
car = Platform.constant_velocity(position=(0, 0, 0.5), velocity=(0, 10, 0))      # 10 m/s North
turn = Platform.turning_car(speed=10, turn_rate_deg_s=15, straight_before=2.0, turn_duration=6.0)
route = Platform.waypoints([(0, 0), (0, 50), (50, 50)], speed=10, turn_radius=10)
ship = Platform.ship(speed=5, roll_deg=5, roll_period=8, pitch_deg=2, pitch_period=6,
                     heave_m=0.5, heave_period=7, lever_arm=(0, 0, 20))
side_radar = car.mounted(yaw_deg=90)                       # same car, radar looking left

s = ship.state(np.array([0.0, 2.0]))                        # vectorised over time
print(s.antenna_position, s.antenna_velocity)               # world, metres and m/s
print(np.degrees([s.yaw, s.pitch, s.roll]))
```

* **turning car**: constant speed, steady yaw rate; the turn radius is speed / yaw
  rate (10 m/s at 15 deg/s: 38.2 m), the sideways (centripetal) acceleration
  speed^2 / radius.
* **waypoints**: straight legs joined by circular arcs that meet the legs
  tangentially, so heading and velocity never jump.
* **ship**: roll, pitch and heave are sinusoids `A sin(2 pi t / T + phase)`.
* **`from_samples(times, positions, attitudes_deg, velocities)`**: a recorded GPS/IMU
  track, smoothly interpolated with cubic Hermite curves (position and velocity both
  continuous). Without attitudes the vehicle points along its velocity.
  Real logs jitter, and speed is a difference of positions: 1 cm of rounding between samples 10 ms apart looks like 1 m/s. For a log of 8 Hz or more, pass `smooth_s=0.5` (seconds) to fit
  a smooth path through the samples first; a warning appears if such a log needs it. A window must hold at least 4 samples, so this is not for a GPS fix every second. Speeds near the two
  ends of the log are less accurate. If the log has its own speed, pass it as `velocities`.
* **`from_track(track)`** / **`to_track(times)`**: convert to and from a SAR
  `Track` (the SAR frame x, y, z is the world frame).

Everything is a function of time and accepts arrays, so evaluating the platform at
every chirp (or every sample) of a dwell is one call.

## 4. Targets in the world

```python
from radarbench.platform import WorldTarget, relative_geometry

pole = WorldTarget(position=(5, 36, 0.5))                   # parked: velocity 0
g = relative_geometry(car, *pole.state(2.0), 2.0)           # at t = 2 s the car is at y = 20
print(g.range, g.radial_velocity, g.azimuth_deg, g.ground_radial_velocity)
```

At `t = 2 s` the car is at `(0, 20, 0.5)`, the pole 5 m to the right and 16 m ahead:
range `sqrt(5^2 + 16^2) = 16.76 m`, `u = (0.298, 0.955, 0)`, so
`v_r = -10 x 0.955 = -9.55 m/s` and ground radial velocity 0.

A `WorldTarget` can move in a straight line (`velocity`, `acceleration`) or follow a
whole `Platform` path (`path=other_car`). A `CartesianTarget`'s x, y, z are read as
East, North, Up. Polar `Target` objects are already relative to the radar and are
left alone.

## 5. Simulating a moving radar

A `RelativeTarget` wraps a world target and a platform. It answers the two
questions the simulator asks: `at(t)` (where is it now, relative to the radar) and
`trajectory(t)` (range and direction at *every sample time* of the dwell). Because
the simulator asks per sample, turning, rolling and accelerating during a dwell are
all in the echo, and the truth at mid-dwell is what an unbiased Doppler estimate
should hit.

```python
import radarbench as rb
from radarbench.platform import relative_targets, ground_radial_velocity
from radarbench.simulate import simulate_frame

radar = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)
parked = [WorldTarget((-3, 12, 0.5), snr_db=15), WorldTarget((3, 18, 0.5), snr_db=15)]
t0 = 0.0
t_mid = t0 + radar.dwell_time / 2
seen = relative_targets(parked, car, t_mid)                  # visible ones, as the radar sees them
truth = [s.at(t_mid) for s in seen]
raw = simulate_frame(radar, seen, t0=t0, rng=1)
for m, tr in zip(rb.match_detections(rb.RadarPipeline(radar).process(raw).detections, truth), truth):
    v_meas = tr.velocity + m.velocity_error
    az_meas = tr.angle_deg + m.angle_error_deg
    ground = ground_radial_velocity(v_meas, az_meas, 0.0, car, t_mid)
    print(f"range err {m.range_error * 100:+.2f} cm, radial v err {m.velocity_error * 1000:+.1f} mm/s, "
          f"ground v {float(ground) * 1000:+.1f} mm/s (truth 0)")
```

The same thing is one argument of the simulator:
`simulate_scene(radar, world_targets, n_frames, frame_period, platform=car, blockers=[...])`.
Each frame's truth then lists only the visible targets, as `RelativeTruth` objects
carrying `velocity` (radial, relative to the radar), `ground_velocity` (world
vector) and `ground_radial_velocity`.

Measured with the 77 GHz radar above (car at 10 m/s, parked cars 9-37 m away, 20
looks): range RMSE 0.25 cm (2 % of a 12.5 cm bin), radial velocity RMSE 4.0 mm/s,
ground velocity RMSE 4.0 mm/s against truth 0. On a car turning at 20 deg/s with
the radar on a 2 m lever arm and tilted up 2 degrees: 0.24 cm, 4.7 mm/s and 4.7 mm/s.

## 6. Scene events

**Coming and going.** `WorldTarget(..., appear=1.0, disappear=3.0)` exists only
between 1 and 3 s (a car pulling out, a door opening).

**Hidden behind things.** Radar waves at these frequencies travel in straight lines
and do not pass through a truck. `Box` (with a yaw), `Cylinder` (vertical: poles,
trunks) and `Sphere` are blocking shapes. `line_of_sight(radar_pos, target_pos,
blockers)` draws the straight segment between the two points and checks whether it
passes through any shape. For a box this is the classic *slab method*: the segment is
inside the box only for the stretch where it is between all three pairs of opposite
faces at once. A target sitting exactly on a blocker's surface (a reflector on a
wall) is not hidden by that blocker. Diffraction around edges is ignored. Targets
**behind** the antenna (its back blocks them) are also not visible, and
`field_of_view_deg=` limits the azimuth width.

**Conditions that change.** `Schedule(times, values, kind="linear" or "step")` is a
value over time, and `TimeVarying(effect, setting=schedule)` updates an effect's
setting at the middle of each dwell:

```python
from radarbench.clutter import RainClutter
from radarbench.platform import Schedule, TimeVarying

hw = rb.RadarHardware(tx_power_w=0.1, tx_gain_db=20, rx_gain_db=20, noise_figure_db=10)
storm = TimeVarying(RainClutter(r_min=2, r_max=48, hardware=hw),
                    rain_rate_mm_h=Schedule([0, 10, 20], [0.5, 25, 5]))
raw = simulate_frame(radar, [], t0=12.0, effects=[storm], rng=2)     # rain only; 22 mm/h at t = 12 s
```

Going from 2 to 32 mm/h raises the rain echo by 19.27 dB in simulation; the
textbook rain law `Z = 200 R^1.6` (Marshall-Palmer) predicts `16 x log10(16) = 19.27 dB`.

## 7. Clutter, multipath and SAR on the same platform

* **Clutter**: `SurfaceClutter(platform_velocity=car, ...)` gives each ground patch
  `-v_antenna . u` using the antenna's full 3-D velocity (forward, sideways, heave,
  lever-arm swing). A forward-looking radar at 10 m/s puts the clutter at -10 m/s;
  the same car with the radar looking sideways puts it near 0 (moving across the
  beam, not along it). The ground map is laid out at the antenna height of the first
  frame; height changes later enter through Doppler only.
* **Multipath**: `Multipath(radar_height=ship, ...)` follows the antenna height (a
  heaving ship changes the mirror path length and its rate), and turns the image
  echo's arrival direction into the tilted antenna frame.
* **SAR**: `Track.from_platform(platform, pulse_times)` gives the antenna
  phase-centre positions (turns and lever arm included).

## 8. Ready-made scenes to benchmark against

Three presets in `radarbench.bench.SCENARIOS` (and in Studio's scenario list) put
the radar on a moving platform. They are `MovingRadarScenario`s: a normal
benchmark scenario plus `platform=`, `blockers=`, `field_of_view_deg=` and an
optional rotating antenna `scan=`.

| preset | what moves | what makes it hard |
|---|---|---|
| `moving_car_traffic_77ghz` | car at 12 m/s, bearing left at 4 deg/s, radar on the bumper | parked cars and ground clutter on the clutter ridge; a pedestrian hidden behind a van until late |
| `rolling_boat_harbour_9ghz` | patrol boat at 4 m/s, radar 12 m up the mast; roll 6 deg, pitch 2 deg, heave 0.5 m | spiky sea clutter, water multipath, Doppler that wobbles with the roll |
| `rotating_radar_boat_9ghz` | the same boat, antenna sweeping +/-30 deg at 12 rpm with a 5 deg beam | each boat is only heard for 2-3 dwells per sweep |

Every object is scored, parked ones too (from a moving radar they are not at
zero Doppler). The score has three accuracy numbers side by side:
`range_rmse`, `velocity_rmse` (radial velocity relative to the radar, what
Doppler measures) and `ground_velocity_rmse`: each detection's radial velocity
plus the radar's own velocity along the *measured* line of sight, minus the
truth. That last one also catches angle errors, because a wrong azimuth removes
the wrong share of the radar's speed.

```python
from radarbench.bench import SCENARIOS, run_chain

run = run_chain(SCENARIOS["moving_car_traffic_77ghz"].with_(n_frames=3))
s = run.summary
print(f"range {s['range_rmse']:.3f} m, radial velocity {s['velocity_rmse']:.3f} m/s, "
      f"ground velocity {s['ground_velocity_rmse']:.3f} m/s")
```

Measured with the default chain: car 3 mm / 3 mm/s / 8 mm/s (pd 1.0, 3 frames);
rolling boat 0.14 m / 13 mm/s / 36 mm/s; rotating radar 0.05 m / 12 mm/s /
11 mm/s (8 frames) (range bins 19.5 cm and 3.9 m; velocity bins 0.3 and 0.57 m/s).

## 9. Limits to keep in mind

* Visibility (appear/disappear, occlusion, behind the antenna) is decided once per
  dwell, at its middle. A target uncovered half-way through a dwell is either fully
  there or not.
* Waypoint paths are flat (one height); use `from_samples` for climbing paths.
* Clutter patch Doppler uses the platform velocity at mid-dwell (exact for steady
  motion, a tiny smear for hard braking within a few milliseconds).
* With a rotating antenna (`scan=`), targets are rendered at their mid-dwell
  direction (the scan module's model) rather than sample by sample; surface clutter
  is not scan-modulated (it always fills the beam, with its Doppler following the
  pointing).

## References

* M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014,
  ch. 2 and 8 (Doppler as range rate; clutter from a moving platform).
* M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001, ch. 3
  (MTI from a moving platform, clutter spectrum).
* J. Diebel, "Representing Attitude: Euler Angles, Unit Quaternions, and Rotation
  Vectors", Stanford tech. report, 2006 (rotation sequences and their inverses).
* D. H. Titterton and J. L. Weston, *Strapdown Inertial Navigation Technology*, 2nd ed.,
  IET, 2004, ch. 3 (lever arm velocity `omega x r`).
* T. L. Kay and J. T. Kajiya, "Ray Tracing Complex Scenes", SIGGRAPH 1986 (slab method
  for ray-box intersection).
* F. N. Fritsch and R. E. Carlson, "Monotone Piecewise Cubic Interpolation", SIAM J.
  Numer. Anal. 17(2), 1980 (cubic Hermite interpolation).
* J. S. Marshall and W. McK. Palmer, "The distribution of raindrops with size",
  J. Meteorology 5, 1948 (`Z = 200 R^1.6`).
