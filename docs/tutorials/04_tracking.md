# Tutorial 4: tracking objects from frame to frame

!!! warning "Beta"
    Checked so far: Bar for stable (set 16 December 2026, before the results): parity with Stone Soup GNN on identical detections. Not met. Held out, the default tracker passes on TI AWR1843 but fails coverage on CARRADA (pedestrians 0.66 vs Stone Soup 0.89, cyclists 0.86 vs 0.94, cars 0.91 vs 0.93) and on all six RadarScenes classes (cars 0.68 vs 0.75, pedestrians 0.61 vs 0.80). A candidate frozen beforehand (carrada.PARITY_TRACKING: 3-of-5, confirmed_first, report_misses=1) passes 19 of 20 RadarScenes tests but fails pedestrian coverage there (0.73 vs 0.80) and on CARRADA (0.78 vs 0.89), and tracks per object on two TI recordings. RadarBench has fewer false tracks (CARRADA 0.12 vs 0.28 per frame, RadarScenes 0.62 vs 0.94 per scan), fewer tracks per object and a lower GOSPA than Stone Soup everywhere. Neither meets the absolute bars (coverage 0.90, 0.1 false tracks). Velocity against the camera (TI, independent truth): pedestrian -0.02 m/s [-0.13, 0.09], cyclist +0.05 m/s [-0.13, 0.23]. Grouping on the ground (cluster_detections space="xy", opt-in) lifts the TI car from 0.30 to 0.67 coverage and lowers duplicates, false tracks and GOSPA on RadarScenes. Round 3 found, on 12 tuning sequences, that the people gap is a confirmation-timing effect (tracks on people not yet confirmed), not missing detections; a candidate confirming at 4 hits at any time (carrada.ANYWINDOW_TRACKING) raised people coverage on an untouched CARRADA exam set (pedestrians 0.73 to 0.81, cyclists 0.87 to 0.89 = Stone Soup) but still fails parity (pedestrians vs Stone Soup 0.88; RadarScenes pedestrians 0.67 vs 0.80). The RadarScenes final exam has not run (download blocked). Divergence guard (17 Dec 2026, docs/validation.md section 13): fed ungated single-object detections with the old per-peak error bars, the default filter's held-out median position error fell from 15.3 m to 1.19 m (FilterPy EKF 1.91 m; exam 35.9 m to 1.80 m, EKF 3.79 m); with the new error bars it ties the plain EKF (0.385 m, raw detections 0.414 m); fixed noise and simulation unchanged. Inside the tracker (gate on, TI held-out, 7 recordings), the old error bars did make the gate drop people's detections: with the new ones coverage rises or stays (e.g. cm1s000 0.56 to 0.65, pbms004 0.94 to 0.96), but confirmed tracks more than 2 m from every labelled object about double (1.3-3.2 to 2.8-6.6 per frame). The TI comparisons with Stone Soup above used the old error bars, which choked Stone Soup's gate: with the new ones it covers the TI cyclist 0.98 (was 0.34), RadarBench 0.91. Confirmation re-tune (21 Dec 2026, docs/validation.md section 14; bar committed before any result, candidate frozen before held-out): on tuning, most short-lived off-object tracks sat at 0 m (3.2-3.8 detections per frame there; on held-out 24 % of the moving and 34 % of the static ones). The cause is a near-zero-frequency level that changes from chirp to chirp, separately in each receiver, as slow (1/f-type) receiver noise would. A constant offset is ruled out. Leakage is not supported as the main cause, but not excluded without a transmitter-off recording. Also, most duplicates looked like limbs' echoes (0.6 m away, 19 dB weaker, 1.9 m/s different Doppler). Opt-in Wald test on the track score (confirm_score=13.7, delete_score=-2.3) plus a weak-part rule (part_range=1.0): TI held-out duplicates per object 0.333 to 0.191 (-43 %), off-object moving short-lived tracks 1.50 to 1.05 per frame (-30 %; the bar asked for -40 %: failed, so they stay opt-in), any-track coverage 0.805 to 0.802, radial velocity |error| 0.325 to 0.303 m/s and 2-D 0.612 to 0.604 m/s; exam -30 % / -41 % (-39 % with the corrected antenna order, a miss). The weak-part rule removes real people beside a stronger echo, which that coverage cannot see: objects with a labelled neighbour under 1 m away had their own track in 434 of 516 object-frames on tuning, 283 with the rule (433 with the score test alone; some lost tracks may have been limbs). Not yet proven: Parity with Stone Soup GNN on coverage for pedestrians and cyclists (CARRADA, RadarScenes) without losing RadarBench's lead on false tracks, which needs a new tuning set with pedestrians near other movers; one track per bus or truck; objects crossing at near-zero radial speed; the untouched final-exam recordings (blocked download); a separate check. Open item (ROADMAP): fewer short-lived moving tracks away from labelled objects under the realistic error bars of 17 Dec 2026: the opt-in score confirmation and weak-part rule (section 14) reached -30 % held-out against a -40 % bar; another round should judge the two rules separately, with one-to-one coverage and a close-pairs guard, on fresh labelled recordings, after the near-zero-range points are removed in the processing chain. See [what's proven, and what's not yet](../maturity.md).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/04_tracking.ipynb)

**What you will learn:** why single-frame detections are not enough; how a
filter blends a prediction with a noisy measurement (alpha–beta filter, then
the Kalman filter); and how a tracker recovers an object's **full 2-D
velocity** although the radar only measures the radial part. Tracks are
checked against the truth for range and **velocity**.

**Before this:** [Tutorial 1](01_first_frame.md)–[3](03_angle_point_clouds.md).

---

## 1. Why track?

Each frame gives a list of detections. On their own they are:

- **noisy** — range and angle wobble a little from frame to frame;
- **incomplete** — Doppler measures only the speed *along the line of sight*.
  A car crossing in front of the radar can have nearly zero radial speed while
  driving at 30 km/h;
- **unreliable** — a false alarm appears in one frame and is gone in the next.

Real objects move smoothly. A **tracker** exploits that: it predicts where each
object should be in the next frame, compares with what was measured, and
keeps a running best estimate.

!!! tip blip "Blip's key idea"
    Ping! A tracker is a patient guesser: predict where the object should be,
    compare with the measurement, and blend the two by how much you trust each. One
    noisy frame can fool you; forty frames rarely do.

## 2. The simplest filter: alpha–beta

Follow one number, say the range of a target approaching at 2 m/s, measured
with 0.3 m of noise every 0.1 s. Each step:

1. **Predict:** `x_pred = x + v·dt` (constant velocity).
2. **Compare:** residual `r = z − x_pred` (measured minus predicted).
3. **Correct:** `x = x_pred + α·r` and `v = v + β·r/dt`.

`α` and `β` (between 0 and 1) say how much to trust the new measurement. Small
values smooth more but react slowly to manoeuvres.

!!! tip blip "Blip's warning"
    Heavy smoothing has a price: a target that suddenly turns is followed with a
    lag. Smoothness and agility trade against each other, so always test a
    manoeuvring target too, not just a steady one.

```python
import numpy as np
import radarbench as rb

rng = np.random.default_rng(0)
dt, true_v = 0.1, -2.0
t = np.arange(50) * dt
true_range = 40 + true_v * t
measured = true_range + rng.normal(0, 0.3, t.size)      # range noise 0.3 m

ab = rb.AlphaBetaFilter(alpha=0.3)                    # beta from the Kalata relation
est = np.array([ab.update(z, ti) for z, ti in zip(measured, t)])
late = slice(20, None)                                  # after it has settled
print(f"range error, raw measurements: {np.std(measured[late] - true_range[late]):.3f} m rms")
print(f"range error, alpha-beta:       {np.std(est[late, 0] - true_range[late]):.3f} m rms")
print(f"velocity estimate {est[-1, 1]:.2f} m/s (truth {true_v})")
```

```text
range error, raw measurements: 0.267 m rms
range error, alpha-beta:       0.157 m rms
velocity estimate -1.61 m/s (truth -2.0)
```

The filter cuts the range noise by about 40 % and *infers* the velocity from
how the range changes — but that inferred velocity is rough (the last estimate
is 0.4 m/s off). But a radar also **measures** velocity directly with
Doppler, much more precisely than differencing ranges. Blending it in
(`gamma`) helps:

```python
ab_d = rb.AlphaBetaFilter(alpha=0.3, gamma=0.5)
doppler = true_v + rng.normal(0, 0.05, t.size)          # Doppler noise 5 cm/s
est_d = np.array([ab_d.update(z, ti, z_rate=vd) for z, ti, vd in zip(measured, t, doppler)])
print(f"velocity rms error without Doppler {np.sqrt(np.mean((est[late, 1] - true_v) ** 2)):.3f} m/s, "
      f"with Doppler {np.sqrt(np.mean((est_d[late, 1] - true_v) ** 2)):.3f} m/s")
```

```text
velocity rms error without Doppler 0.238 m/s, with Doppler 0.074 m/s
```

<!-- notebook-code
# Picture it: raw range errors against the filtered ones, and the velocity estimate settling
import matplotlib.pyplot as plt
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.5))
ax1.plot(t, measured - true_range, ".", label="raw measurement")
ax1.plot(t, est[:, 0] - true_range, label="alpha-beta")
ax1.set(xlabel="time (s)", ylabel="range error (m)"); ax1.legend()
ax2.plot(t, est[:, 1], label="alpha-beta (from ranges)")
ax2.plot(t, est_d[:, 1], label="alpha-beta + Doppler")
ax2.axhline(true_v, color="k", ls="--", label="truth")
ax2.set(xlabel="time (s)", ylabel="velocity (m/s)", ylim=(-4, 0)); ax2.legend()
plt.show()
-->

![Left: raw range errors scatter, the filtered ones less. Right: the speed estimate settles at once when Doppler is used](../img/tutorials/04_1.png)

## 3. The Kalman filter, in words

The alpha–beta filter uses fixed trust factors. A **Kalman filter** works them
out every step from how uncertain each piece is:

- The state `[x, y, vx, vy]` comes with a **covariance** matrix `P`: how
  uncertain each value is and how the errors are related.
- **Predict** moves the state forward at constant velocity and *grows* `P`,
  because unknown accelerations (`sigma_a`, m/s²) make the future less certain.
- **Update** compares the prediction with the measurement. The **Kalman gain**
  weights them by their uncertainties: a precise measurement pulls the state
  hard, a vague one barely moves it.

The radar measures range, azimuth and radial velocity, which are not straight
lines in `x, y, vx, vy` (for example `v_r = (x·vx + y·vy) / r`). The
**extended** Kalman filter (EKF) linearises them around the current estimate.

The radial-velocity equation is the clever part: it mixes position and
velocity. As an object moves across the field of view, its bearing changes,
the line of sight rotates, and successive Doppler measurements see different
components of its velocity. The filter combines them into the full 2-D
velocity.

**Association:** with several objects the tracker must decide which detection
belongs to which track. It uses the **Mahalanobis distance** (distance measured
in units of uncertainty) and ignores pairs beyond a gate. A new detection
starts a *tentative* track; after 3 hits it is *confirmed*; after 3 misses it
is dropped. That is how one-frame false alarms are rejected.

!!! tip blip "Blip's key idea"
    A false alarm! The horror. Luckily a one-frame ghost never collects 3 hits, so
    it never becomes a confirmed track. Scope finds that the most relaxing rule in
    radar.

RadarBench's `Tracker` assigns detections to tracks with optimal global
nearest neighbour (GNN) by default, and also offers JPDA for closely spaced
targets and an IMM for manoeuvring ones; the [tracking guide](../tracking.md)
explains each from first principles.

## 4. Track a crossing car and a pedestrian

```python
radar = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)
hw = rb.RadarHardware(tx_power_w=0.016, tx_gain_db=10, rx_gain_db=10, noise_figure_db=14, system_loss_db=3)

car = rb.CartesianTarget(x=-15, y=35, vx=8, vy=-2, rcs=10, label="car")            # crossing
person = rb.CartesianTarget(x=5, y=12, vx=-0.5, vy=1.2, rcs=1.0, label="pedestrian")
parked = rb.Target(range=22, velocity=0, angle_deg=-20, rcs=10, label="parked car")

pipe = rb.RadarPipeline(radar)
tracker = rb.Tracker(sigma_a=2.0, range_std=0.1, angle_std_deg=1.0, velocity_std=0.1)

det_scores, trk_scores = [], []
for t, raw, truth in rb.simulate_scene(radar, [car, person, parked], n_frames=40, frame_period=0.1,
                                       hardware=hw, rng=3):
    frame = pipe.process(raw)
    tracks = tracker.update(frame.detections, t)
    movers = [x for x in truth if x.label != "parked car"]   # the parked car is removed as clutter
    det_scores.append(rb.match_detections(frame.detections, movers, max_range_error=1.0))
    if t > 0.5:                                                # give tracks time to confirm
        trk_scores.append(rb.match_tracks(tracks, movers, max_range_error=2.0))

print(rb.report(det_scores, "Single-frame detections vs truth"))
print()
print(rb.report(trk_scores, "Confirmed tracks vs truth"))

def rms_velocity_error(scores):
    errors = [m.velocity_error for frame in scores for m in frame if m.matched]
    return np.sqrt(np.mean(np.square(errors)))

assert rms_velocity_error(det_scores) < 0.5 * radar.velocity_resolution   # Doppler vs truth
assert rms_velocity_error(trk_scores) < radar.velocity_resolution
```

```text
Single-frame detections vs truth
target            Pd  range bias (m)  range rms (m)  vel bias (m/s)  vel rms (m/s)  ang rms (deg)
car             0.97           -0.00           0.00           -0.00           0.00           0.11
pedestrian      1.00           -0.00           0.00            0.00           0.00           0.05
Pd   = detection rate (fraction of frames in which the target was found)
bias = mean error (measured minus truth: systematic offset)
rms  = root-mean-square error (typical error size, including scatter)

Confirmed tracks vs truth
target            Pd  range bias (m)  range rms (m)  vel bias (m/s)  vel rms (m/s)  ang rms (deg)
car             1.00           -0.00           0.00           -0.00           0.01           0.07
pedestrian      1.00            0.00           0.00            0.00           0.00           0.03
Pd   = detection rate (fraction of frames in which the target was found)
bias = mean error (measured minus truth: systematic offset)
rms  = root-mean-square error (typical error size, including scatter)
```

The pedestrian is detected in every frame, the car in 97 % of frames (it
was missed once); the tracks bridge that gap (Pd 1.00). Range and
radial-velocity errors are a few millimetres and about 1 cm/s for detections
and tracks alike. Why not *better* for the tracks? Doppler is already so
precise (millimetres per second) that, with `sigma_a=2.0` m/s² allowing the
velocity to change by 0.2 m/s between frames, there is nothing left to
average: the filter simply takes the Doppler. A target you know moves very
steadily can be smoothed further with `motion="adaptive"` (see the
[tracking guide](../tracking.md)). The car's track has
a smaller angle error than its detections (0.08° against 0.12°) because the
filter averages over frames. Smoothing has a price too: the filter blends each
new measurement with its prediction, so a target that suddenly manoeuvres is
followed with a lag; `sigma_a` (the expected acceleration) sets that
trade-off.

!!! tip blip "Blip's challenge"
    Try `sigma_a=0.5` instead of `2.0` in the `Tracker(...)` line: the filter now
    expects gentler acceleration, so it trusts its prediction more. Compare the
    range *and* velocity errors against the truth again.

## 5. The payoff: full 2-D velocity

```python
for tr in tracker.tracks:
    if tr.confirmed:
        x, y, vx, vy = tr.state
        ref = car if abs(x - (car.x + car.vx * t)) < 3 else person
        print(f"track {tr.id} ({ref.label:10s}): velocity ({vx:5.2f}, {vy:5.2f}) m/s, "
              f"truth ({ref.vx:5.2f}, {ref.vy:5.2f})")
        assert np.hypot(vx - ref.vx, vy - ref.vy) < 0.5
```

```text
track 1 (pedestrian): velocity (-0.47,  1.19) m/s, truth (-0.50,  1.20)
track 2 (car       ): velocity ( 8.03, -2.02) m/s, truth ( 8.00, -2.00)
```

No single frame could have told us the car moves at 8 m/s *sideways*: Doppler
sees only the radial part. The tracker recovered it to within about 4 cm/s
by combining Doppler with how the bearing changed over 4 seconds.

<!-- notebook-code
# Picture it: confirmed tracks (top-down) against the true paths
from radarbench.plotting import plot_tracks
import matplotlib.pyplot as plt
ax = plot_tracks([tr for tr in tracker.tracks if tr.confirmed])
tt = np.linspace(0, 4, 50)
for obj in (car, person):
    ax.plot(obj.x + obj.vx * tt, obj.y + obj.vy * tt, "k:", lw=1)
ax.set_title("Tracks (solid) and true paths (dotted)"); plt.show()
-->

![Seen from above: the two tracks lie on the true paths](../img/tutorials/04_2.png)

!!! tip blip "Blip's recap"
    Doppler sees only the radial part of motion, but the tracker combined it with
    how the bearing changed over time and recovered the car's full 2-D velocity: 8
    m/s, mostly *sideways*. *happy beeping*

## What you did

- An alpha–beta filter smooths a noisy measurement; blending in **Doppler**
  makes its velocity about three times more accurate.
- The extended Kalman filter weighs prediction against measurement by their
  uncertainty and, through the radial-velocity equation, recovers the
  **cross-range velocity** that a single Doppler measurement cannot see.
- Tracks matched the truth in range and radial velocity, and the 2-D
  velocity to within ~4 cm/s.

**Next:** [Tutorial 5](05_micro_doppler.md) — using the *spread* of Doppler
(spinning rotors, flapping wings, swinging legs) to tell what an object is.
