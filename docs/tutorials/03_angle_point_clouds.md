# Tutorial 3: angle finding and point clouds

!!! warning "Beta"
    Checked so far: Bar committed 21 Dec 2026 before any comparison (tests/point_cloud_bar.json; docs/validation.md section 15). Step by step beside OpenRadar, a third-party re-creation of TI's documented mmWave chain (its defects repaired and listed): antenna order, range, Doppler and angle FFTs, TDM correction and x, y, z agree within 1e-6 or better, and match exact truth in simulation. The detected points do not agree on real data: 17 % of RadarBench's points and 86 % of the TI-style ones have a partner (bar 90 %), because the detectors and clutter removal differ. Against the camera on held-out TI AWR1843 recordings (29 objects): range 0.20 m, azimuth 1.5 deg, radial velocity 0.29 m/s (medians), no worse than the TI-style chain (0.22 m, 1.5 deg, 0.31 m/s). The accuracy limits (0.5 m, 3 deg, 0.5 m/s, upper interval end) pass pooled; people and cyclists together also pass; cars alone do not: 0.49 m [0.43, 0.58], 3.7 deg [3.1, 4.4] (chance 3.4), 0.61 m/s [0.52, 0.73]. Those recordings have no height. Second test (21 Dec 2026, docs/validation.md section 17, bar tests/point_cloud_coloradar_bar.json): the opt-in chain points3d.points_3d on ColoRadar, a TI AWR1843 carried through static surroundings, against a lidar, the rig's motion and the board's own points. Held-out (2 recordings): 61 of 62 rules met, one missed, so the final exam was not opened (all 62 passed on tuning and most limits are loose, so the count alone is not strong evidence). A lidar surface within 0.2 m, 3 deg and 6 deg at 0.82 [0.77, 0.87] of points (the board 0.74, chance 0.29); median speed error 0.061 m/s [0.051, 0.074] (the board 0.081, chance 0.39); a surface at the stated height for 0.79 of points above and 0.80 below level (mirrored 0.60 and 0.50, flat 0.61 and 0.72). ti_style_points with the board's settings gives back 92 % of the board's own points (chance 7 %). Second round (22 Dec 2026, section 19, bar tests/point_cloud_coloradar_bar2.json; the height rule replaced before any new recording was opened, the algorithm unchanged): 72 of 72 rules met on two new held-out recordings; final exam (4 recordings) 94 of 98, MISSED. In the exam a lidar surface at 0.82 [0.80, 0.84] of points (the board 0.71, chance 0.32), median speed error 0.034 m/s (0.060, chance 0.44), but outdoors only 0.55 and 0.61 of the surface cells that the board finds (limit 0.90). Not yet proven: Completeness outdoors. points_3d's fixed quality limit, chosen indoors, drops weak echoes from ground and plants: a limit that adapts to the scene, then new held-out recordings and a new final exam (all ten ColoRadar recordings named in the split are used). For moving objects: a bar on real data that includes cars. The absolute zero of azimuth and elevation (a corner reflector at a measured place). An independent review. See [what's proven, and what's not yet](../maturity.md).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/03_angle_point_clouds.ipynb)

**What you will learn:** how several receive antennas measure the direction
of an echo; what limits angular resolution and how "super-resolution" methods
(MUSIC) beat it; and how range, velocity, azimuth and elevation together make
a **3-D point cloud** that can be clustered into objects. Each result is
checked against the truth, including **velocity**.

**Before this:** [Tutorial 1](01_first_frame.md) and [Tutorial 2](02_range_doppler_cfar.md).

---

## 1. Direction from a phase difference

Put several receive antennas in a row, a distance `d` apart. An echo arriving
from straight ahead (boresight) reaches them all at the same moment. An echo
arriving from an angle `θ` to the side has to travel an extra `d·sin θ` to
reach each next antenna:

```
         echo wavefront (from angle θ)
            \   \   \   \
             \   \   \   \
   antenna:  0   1   2   3     spacing d
             |<->|
     extra path to the next antenna = d · sin θ
```

An extra path of one wavelength turns the phase one full circle, so
neighbouring antennas see a phase difference

```
Δφ = 2π · d · sin θ / λ
```

Measure `Δφ`, solve for `θ`. To make the answer unique, `Δφ` must stay within
±180°, which for all angles up to ±90° needs `d ≤ λ/2`. Wider spacing gives
"grating lobes": two directions with the same phase pattern.

!!! tip blip "Blip's key idea"
    Ping! Direction is a tiny extra path between antennas, read as a phase: `Δφ =
    2π·d·sinθ/λ`. At 20° with half-wavelength spacing that is 61.6° per antenna.
    Scope agrees.

```python
import numpy as np
import radarbench as orad

radar = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                  sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)   # 8 antennas, lambda/2 apart
d_spacing = radar.positions[1, 0] - radar.positions[0, 0]
print(f"wavelength {radar.wavelength * 1e3:.2f} mm, spacing {d_spacing * 1e3:.2f} mm")

car = orad.Target(range=15, velocity=2.0, angle_deg=20, snr_db=-5)
raw = orad.simulate_frame(radar, [car], rng=0)
rd = orad.range_doppler(raw, radar)
power = orad.noncoherent_power(rd)
dop, rng_bin = np.unravel_index(np.argmax(power), power.shape)
x = rd[:, dop, rng_bin]          # the complex value of the target cell, one per antenna

measured = np.degrees(np.angle(x[1:] * np.conj(x[:-1])))      # phase step antenna-to-antenna
expected = np.degrees(2 * np.pi * d_spacing * np.sin(np.radians(20)) / radar.wavelength)
print("phase steps (deg):", np.round(measured, 1))
print(f"expected 2*pi*d*sin(20 deg)/lambda = {expected:.1f} deg")
theta = np.degrees(np.arcsin(np.mean(measured) / 360 * radar.wavelength / d_spacing))
print(f"angle from the mean phase step: {theta:.2f} deg (truth 20)")
```

```text
wavelength 3.87 mm, spacing 1.94 mm
phase steps (deg): [61.1 61.3 62.5 61.1 61.7 61.7 61.9]
expected 2*pi*d*sin(20 deg)/lambda = 61.6 deg
angle from the mean phase step: 20.02 deg (truth 20)
```

!!! tip blip "Blip's warning"
    Antennas more than `λ/2` apart let the phase step wrap past ±180°, so two
    different directions give the same pattern (grating lobes). If your radar
    insists a target is in two places at once, check the spacing first.

## 2. Beamforming: steer and listen

Averaging phase steps works for one target, but breaks with two targets in the
same cell. The standard method is **beamforming**: for each candidate angle,
undo the phase pattern that angle would produce (the "steering vector") and
add the antennas together. At the right angle every antenna adds in phase;
elsewhere they partly cancel. The angle with the most power wins
(Bartlett beamformer).

```python
angle, grid, spectrum = orad.estimate_angle(x, radar, method="bartlett")
print(f"Bartlett beamformer: {angle:.2f} deg (truth 20)")
print(f"beamwidth ~ lambda / aperture = {np.degrees(radar.wavelength / (8 * d_spacing)):.1f} deg")
```

```text
Bartlett beamformer: 20.03 deg (truth 20)
beamwidth ~ lambda / aperture = 14.3 deg
```

The **beamwidth** sets the angular resolution: two targets closer than about
`λ / aperture` (here 14°) merge into one beam. More antennas → wider aperture
→ narrower beam.

## 3. Super-resolution: MUSIC splits what the beam cannot

Two people walking side by side at the same range and speed, 7° apart, fall
in the same cell and inside one beamwidth.

**MUSIC** uses statistics instead of a beam. From several neighbouring cells
it estimates the covariance matrix of the antennas (how every antenna's signal
correlates with every other's). With K sources and N antennas, that matrix has
K large eigenvalues (the signals) and N − K small ones (noise). The noise
eigenvectors are *perpendicular* to the steering vector of every true source,
so `1 / |noise-subspace · steering|²` spikes at the true angles no matter how
wide the beam is.

```python
pair = [orad.Target(15, 4.0, angle_deg=-12, snr_db=0), orad.Target(15, 4.0, angle_deg=-5, snr_db=0)]
raw2 = orad.simulate_frame(radar, pair, rng=0)
rd2 = orad.range_doppler(raw2, radar, static_clutter_removal=False)
p2 = orad.noncoherent_power(rd2)
dop, rng_bin = np.unravel_index(np.argmax(p2), p2.shape)

# snapshots: the 3 x 3 cells around the peak give 9 looks at the same two sources
snaps = rd2[:, dop - 1: dop + 2, rng_bin - 1: rng_bin + 2].reshape(radar.n_rx, -1).T
cov = orad.forward_backward(orad.covariance(snaps))   # helps when the two echoes are coherent
grid = np.arange(-40, 40.01, 0.1)
steer = orad.angle.cfg_steering(radar, grid)
n_src = orad.estimate_n_sources(cov, len(snaps))
bart = orad.angle.find_peaks_1d(grid, orad.bartlett_spectrum(rd2[:, dop, rng_bin], steer), 2)
music = orad.angle.find_peaks_1d(grid, orad.music_spectrum(cov, steer, 2), 2)
print(f"sources counted from the eigenvalues (MDL): {n_src}")
print("Bartlett peaks:", np.round(np.sort(bart), 1), " <- one merged beam")
print("MUSIC peaks:   ", np.round(np.sort(music), 1), " truth: [-12, -5]")
```

```text
sources counted from the eigenvalues (MDL): 2
Bartlett peaks: [-8.5 13.2]  <- one merged beam
MUSIC peaks:    [-11.9  -5. ]  truth: [-12, -5]
```

Bartlett finds one merged peak between the two (its second "peak" is a
sidelobe); MUSIC finds both within 0.1°. The price: MUSIC needs to know how
many sources there are and several snapshots, and it is fragile when antennas
are not calibrated.

!!! tip blip "Blip's challenge"
    Try moving the two people closer, say `angle_deg=-9` and `-6`. Bartlett's single
    beam (about 14° wide) stays merged while MUSIC keeps splitting them, until noise
    wins. Exactly where? Even Scope isn't sure here: measure it.

<!-- notebook-code
# Picture it: Bartlett's one wide beam against MUSIC's two sharp peaks
import matplotlib.pyplot as plt
b = orad.bartlett_spectrum(rd2[:, dop, rng_bin], steer)
m = orad.music_spectrum(cov, steer, 2)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(grid, orad.to_db(b / b.max()), label="Bartlett (beamforming)")
ax.plot(grid, orad.to_db(m / m.max()), label="MUSIC")
for a in (-12, -5):
    ax.axvline(a, color="r", alpha=0.3)
ax.set(ylim=(-40, 1), xlabel="azimuth (deg)", ylabel="normalised power (dB)", title="Red lines: true angles")
ax.legend(); plt.show()
-->

## 4. From detections to a 3-D point cloud

A grid of antennas (rows *and* columns) measures **elevation** too: phase
steps along a column give the vertical angle exactly as rows give the
horizontal one. Each detection then has range `R`, azimuth `az`, elevation
`el` and radial velocity, and becomes a point:

```
x = R·cos(el)·sin(az)     (right)
y = R·cos(el)·cos(az)     (straight out of the radar)
z = R·sin(el)             (up)
```

We mount an 8 × 4 grid radar on a 3 m pole above a street, with a car
approaching (modelled by its four corners) and a pedestrian walking away
(torso and legs), and process 3 frames.

```python
from radarbench.pointcloud import PointCloud, PointCloudAccumulator

lam = orad.C / 77e9            # antennas are built for their design frequency
radar3d = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                    n_samples=256, n_chirps=128, n_rx=32,
                    rx_positions=orad.ura(n_h=8, n_v=4, spacing_h=lam / 2))
hw = orad.RadarHardware(tx_power_w=0.016, tx_gain_db=10, rx_gain_db=10, noise_figure_db=14, system_loss_db=3)

car_pts = [orad.CartesianTarget(x=-2 + dx, y=30 + dy, z=-2.5, vx=0, vy=-10, rcs=5, label="car")
           for dx, dy in [(0, 0), (0, 4.5), (1.8, 0), (1.8, 4.5)]]
person_pts = [orad.CartesianTarget(x=4, y=12, z=z, vx=0.3, vy=1.3, rcs=0.5, label="pedestrian")
              for z in (-1.4, -2.2)]

pipe = orad.RadarPipeline(radar3d)
acc = PointCloudAccumulator(n_frames=3)        # keep the last 3 frames
for k, (t, raw, truth) in enumerate(orad.simulate_scene(radar3d, car_pts + person_pts, n_frames=3,
                                                        frame_period=0.05, hardware=hw, rng=1)):
    cloud = acc.push(PointCloud.from_frame(pipe.process(raw), t, frame=k))
print(f"{len(cloud)} points in 3 frames; z range {cloud.z.min():.1f} .. {cloud.z.max():.1f} m (radar at z = 0)")
```

```text
9 points in 3 frames; z range -2.6 .. -1.4 m (radar at z = 0)
```

## 5. Clustering points into objects (DBSCAN)

Points from one object are close together *and* move at about the same speed.
**DBSCAN** groups them: a point with at least `min_samples` neighbours within
a distance `eps` seeds a cluster, which grows through its neighbours;
isolated points are noise. RadarBench measures distance over
`(x, y, z, velocity × weight)`, so two objects side by side but moving
differently stay apart.

!!! tip blip "Blip's key idea"
    Two objects side by side can still be told apart if they move differently,
    because RadarBench clusters on position *and* velocity. Range is half the story.
    What did the velocity say?

```python
labels = cloud.cluster(eps=5.0, min_samples=2, velocity_weight=1.0)   # a car is ~4.5 m long
clusters = cloud.clusters(labels)
for c in clusters:
    x_, y_, z_ = c.centroid
    print(f"cluster {c.label}: {c.n_points:2d} points, centroid ({x_:5.1f}, {y_:5.1f}, {z_:5.1f}) m, "
          f"radial velocity {c.velocity:6.2f} m/s")
```

```text
cluster 0:  3 points, centroid (  4.0,  12.1,  -1.8) m, radial velocity   1.32 m/s
cluster 1:  5 points, centroid ( -1.1,  30.6,  -2.5) m, radial velocity  -9.95 m/s
```

<!-- notebook-code
# Picture it: the 3-D point cloud, coloured by cluster (the radar is the black triangle)
from radarbench.plotting import plot_pointcloud
import matplotlib.pyplot as plt
plot_pointcloud(cloud, labels=labels); plt.show()
-->

### Check against the truth

Each corner of the car has its own radial velocity (the line of sight differs
slightly), so the fair comparison is the mean true radial velocity of the
object's scatterers over the frames, against the cluster's mean measured
velocity.

```python
times = [0.05 * k + radar3d.dwell_time / 2 for k in range(3)]
for name, pts in (("car", car_pts), ("pedestrian", person_pts)):
    states = [p.at(t) for p in pts for t in times]
    true_v = np.mean([s.velocity for s in states])
    true_xyz = np.mean([[p.x + p.vx * t, p.y + p.vy * t, p.z] for p in pts for t in times], axis=0)
    c = min(clusters, key=lambda c: np.linalg.norm(c.centroid - true_xyz))
    pos_err = np.linalg.norm(c.centroid - true_xyz)
    print(f"{name:10s}: velocity measured {c.velocity:6.2f}, truth {true_v:6.2f} m/s "
          f"(error {c.velocity - true_v:+.3f}); centroid {pos_err:.2f} m from the true centre")
    assert abs(c.velocity - true_v) < radar3d.velocity_resolution
    assert pos_err < 1.5
```

```text
car       : velocity measured  -9.95, truth  -9.96 m/s (error +0.007); centroid 1.09 m from the true centre
pedestrian: velocity measured   1.32, truth   1.31 m/s (error +0.004); centroid 0.03 m from the true centre
```

The car's centroid is off by about a metre because the radar does not
see all four corners equally well; the velocity agrees to about 1 cm/s.
Clouds can be saved for other tools:

```python
cloud.to_pcd("street.pcd")    # PCL, Open3D, CloudCompare, ROS
cloud.to_csv("street.csv")
```

!!! tip blip "Blip's recap"
    Phase steps between antennas gave angle, a 2-D antenna grid added elevation, and
    clustering on position plus velocity turned points into objects. Cluster
    velocities matched the truth to under 1 cm/s; the car's centroid was about 1 m
    off because the radar does not see all its corners equally. ...echo received.

## What you did

- Direction comes from the **phase step between antennas**,
  `2π d sin θ / λ`; λ/2 spacing keeps it unambiguous.
- Beamforming resolves about `λ / aperture`; **MUSIC** separates sources
  closer than that, given a source count and several snapshots.
- A 2-D antenna grid adds **elevation**, so detections become 3-D points;
  **DBSCAN** on position + velocity turns points into objects whose velocity
  matches the truth.

**Next:** [Tutorial 4](04_tracking.md) — following objects from frame to frame
and recovering their full 2-D velocity.
