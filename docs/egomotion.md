# Ego-motion: when the radar itself is moving

This guide explains, from first principles, what changes when the radar sits on
something that moves (a car, a boat, a robot), and how RadarBench handles it with
`radarbench.egomotion` and the world-frame option of the tracker. No prior
knowledge is assumed beyond "a radar sends a wave and listens for the echo".

**In one sentence:** a moving radar sees the whole stationary world sliding past
at minus its own speed, so one frame of parked cars and lamp posts tells you how
fast the radar is moving, and once you know that, you can tell what is *really*
moving.

## 1. Why parked cars seem to move

A Doppler radar measures **radial velocity**: how fast the *distance* between
the radar and an object changes. Positive means the distance grows (moving away),
negative means it shrinks (coming closer).

The radar cannot tell who is doing the moving. If you drive at 10 m/s towards a
parked car, the distance shrinks by 10 metres every second, exactly as if you
were parked and the car drove at you at 10 m/s. The radar reports -10 m/s
either way.

So on a moving radar, *everything* has a Doppler, including the road, the walls,
the trees and the parked cars. A radar that simply looks for "things with
non-zero Doppler" would think the whole world is moving.

## 2. The cosine curve of stationary Doppler

Not every stationary object shows the full -10 m/s. Only the part of your motion
that points **along the line of sight** changes the distance:

- An object dead ahead: you drive straight at it, the distance shrinks at the
  full 10 m/s. Doppler = -10 m/s.
- An object 60 degrees to the side: only cos(60 deg) = half of your motion
  points at it. Doppler = -5 m/s.
- An object straight abeam (90 degrees): you drive past it, the distance hardly
  changes at that instant. Doppler = 0.

Written as a formula, with `u` the unit vector (length 1) from the radar towards
the object and `v_ego` the radar's own velocity:

```
stationary object:   v_r = -v_ego . u
```

The dot "." means "multiply matching components and add", which is how you take
"the part of `v_ego` along `u`". In the radar's own frame (x to the right, y
along the boresight, the direction the radar points) an object at azimuth
`theta` (measured from boresight, positive to the right) has `u = (sin theta,
cos theta)`, so

```
v_r = -(vx sin theta + vy cos theta)
```

Driving straight ahead (`vx = 0`, `vy = 10`) gives `v_r = -10 cos theta`.
**Plot the Doppler of every detection against its azimuth and the stationary
world lies on one cosine curve.** Anything off the curve is moving.

```
 Doppler (m/s)
   0 |*                                   *      <- abeam objects: ~0
  -5 |   *                             *
     |        *         o          *              o = a car driving with you:
 -10 |              *  *   *  *                       off the curve
     +--------------------------------------
      -90        -45     0      45        90  azimuth (deg)
```

If the radar also slides sideways (`vx` not zero, for example because it is
mounted at the front corner of a turning car) the curve shifts left or right;
its peak points along the direction the radar is really moving.

## 3. Turning it round: estimating your own velocity

The formula is linear in the unknown `v_ego`. Each stationary detection is one
equation. Two detections at different angles give two equations in two
unknowns (`vx`, `vy`), which is already enough. Twenty detections give twenty
equations; **least squares** picks the `v_ego` that makes the sum of squared
misfits smallest, which averages the noise down.

Least squares also says how good the answer is. Each Doppler has a noise
standard deviation `sigma` (the pipeline estimates it per detection from the
SNR). Stacking the equations as `v_r = A v_ego` with rows `A_i = -u_i`, the
estimate's covariance is

```
P = (A^T W A)^-1,    W = diag(1 / sigma_i^2)
```

For straight-line (linear) equations with Gaussian noise this is also the
**Cramer-Rao bound**, the smallest covariance any unbiased estimator can reach
(Kay 1993, ch. 3-4). Two things make it small: precise Doppler (small `sigma`)
and a **wide spread of angles**. If every stationary object sits within a few
degrees of boresight, all the rows of `A` point the same way: the forward speed
is measured well and the sideways speed hardly at all. RadarBench flags that as
`"poor_geometry"` when the predicted std of either velocity component goes
above `max_std` (0.2 m/s by default), and tells you which direction is weak
(`weak_axis`). The test is in m/s, not in degrees of spread, because that is
what matters downstream. Ten degrees of spread is plenty with 60 precise
detections and not enough with 8 noisy ones.

**Angle noise matters too.** At 10 m/s, an object 45 degrees off boresight whose
angle is wrong by 0.5 degrees is expected at a Doppler that is off by
10 x sin(45 deg) x 0.0087 = 6 cm/s, often more than the Doppler noise itself.
RadarBench adds that to each detection's variance (the "effective variance"
method of Orear 1982), so the reported covariance stays honest when angles are
noisy. Measured in `tests/test_egomotion.py`: with 0.3 degree angle noise the
real error is 20 mm/s sideways, and the bound that includes angle noise predicts
19 mm/s. The Doppler-only bound predicts 12 mm/s and would be too optimistic.

## 4. RANSAC in plain words

Least squares has one weakness: it trusts every equation. A car driving past
does *not* obey `v_r = -v_ego . u`, and a few such detections drag the answer
far away (in the tests, plain least squares with 30-50 % moving detections is
off by 1-2 m/s).

**RANSAC** (random sample consensus; Fischler & Bolles 1981) is a voting scheme:

1. Pick two detections at random (three for a 3-D radar). Assume they are both
   stationary and solve exactly: that is a *guess* of `v_ego`.
2. Ask every other detection: "does your Doppler agree with this guess, within
   your own noise?" Count the agreement. RadarBench uses the MSAC score (Torr &
   Zisserman 2000): each detection pays its squared misfit in units of its own
   sigma, capped at a fixed amount, so a moving object costs the cap whatever its
   speed.
3. Repeat many times. A guess built from two *stationary* detections makes the
   whole stationary world agree. A guess built from a moving one makes almost
   nobody agree. Keep the best guess.
4. How many times? If a fraction `w` of the detections is stationary, a random
   pair is all-stationary with probability `w^2`. After `N` tries the chance that
   *none* was all-stationary is `(1 - w^2)^N`; RadarBench keeps trying until that
   is below 0.1 % (Hartley & Zisserman 2004, sec. 4.7). With half the detections
   moving, that is about 25 tries. (RadarBench tests guesses in batches of 64,
   which costs little.)
5. Finally run weighted least squares on the agreeing detections (the
   *inliers*), re-check everyone against the refined answer, and repeat until
   the inlier set stops changing.

RANSAC needs the stationary objects to be the biggest group that agrees on one
velocity. That is normally true on a road. It fails if, for example, a long
truck driving alongside fills most of the view, and that is when
`"low_consensus"` is worth checking.

### When the noise is bigger than the radar says

The covariance above trusts each detection's stated Doppler std. On real data
those stds are often too small: things are not perfect points, there are
reflections, and parked objects are not perfectly still. RadarBench checks
the stated std against the actual scatter in three ways, and it only ever makes
the covariance bigger, never smaller, and only when the extra scatter is
statistically significant (a chi-square test at 99 %), so honest data keep the
exact Cramer-Rao covariance:

1. **Scale from the residuals.** A residual is how far each inlier's Doppler
   misses the fitted curve, in units of its stated std. If the stds were honest,
   the average squared residual would be about 1. If it is 9, the real noise is
   3 times the stated one. The fit then multiplies every variance by that factor
   squared, in the inlier test too. Without that, half the stationary world gets
   thrown away as "moving". A first robust guess comes from the median residual of
   all detections within 10 stated stds of the RANSAC answer (LMedS; Rousseeuw &
   Leroy 1987), so neither a chance cluster that agrees too well nor a big mover
   can fool it. It is then refined from the inliers' average squared residual
   (Kay 1993, ch. 8), allowing for the inlier test cutting off the tails, plus a
   small Student-t widening because the noise level itself was estimated.
2. **Sandwich covariance.** Detections far off to the side have the most say in
   the sideways velocity (they have high *leverage*). If such a detection is
   really a slow pedestrian accepted as stationary, the standard formula does
   not notice. The "sandwich" formula (White 1980; HC3 version, MacKinnon &
   White 1985) is built from the actual residuals, weighted by leverage. The
   covariance is inflated until it covers it.
3. **The angle-noise term** of section 3.

Measured: with the stated Doppler std 3 times too small, the normalised error
RMS (error divided by reported std, should be 1) is 1.08 / 1.07 with this
scaling, against 3.3 without.

## 5. When one scan is not enough

RANSAC trusts the biggest group that agrees. Sometimes the biggest group is a
lorry: a vehicle passing close to one radar can supply 70-90 % of that radar's
detections. All its points agree with each other, so one scan alone *cannot*
tell "the world" from "the lorry". Two remedies, both in `radarbench.egomotion`:

**Remember the last scan (`EgoVelocityTracker`).** A car cannot change speed
by 3 m/s in 50 ms. A small Kalman filter carries the ego-motion from scan to
scan. It predicts, and its uncertainty grows by the possible acceleration times
the time step. The prediction is handed to RANSAC as a **prior**. Any
candidate further from the prediction than the prediction's own spread (plus
the candidate's own noise) allows is not considered at all, however many points
agree with it. Inside that gate, the candidate also pays its distance to the
prediction (a maximum a posteriori choice). The scan's answer is then checked
against the prediction once more: a jump that disagrees is flagged
`"jump_rejected"` and ignored. Several in a row mean the prediction was wrong,
and the filter restarts (`"reinit"`). `est.prior_conflict` tells you the data on
their own preferred something else.

**Use all the radars at once (`estimate_ego_motion`).** Radars bolted to one
car share its velocity `v` and its yaw rate `omega` (how fast it turns). A radar
mounted at `r` (metres from the car's reference point) moves at
`v + omega z x r`: the car's velocity plus the turn's sideways push at that
mounting point. Every stationary detection of every radar is then one equation
in three unknowns `(vx, vy, omega)` (Kellner et al. 2014 use the same model). A
lorry filling one radar's view cannot outvote the stationary world seen by the
others. As a bonus, the **yaw rate becomes measurable**, which one radar at one
point cannot give. `EgoVelocityTracker(mounts)` combines both remedies.

Two radars mounted almost at the same spot measure the yaw rate hardly at all.
That shows up as a huge yaw-rate std and is flagged `"poor_geometry"`. If only
one radar has detections, the yaw rate is not measured
(`yaw_rate_observed = False`). The result is that radar's own velocity, turned
into the car's velocity using the yaw rate from the prior (or 0 with an
enormous variance when there is no prior). Inside the tracker, that radar's
velocity updates the state through its mounting, and the yaw rate is carried by
the prediction.

**When a scan has almost nothing.** Sometimes a scan has fewer than four
detections. The tracker then does two things:

- It still uses them: each stationary detection says `v_r = -u . v` along its
  own line of sight. Each one that agrees with the prediction is applied as a
  small Kalman update (`"partial"`).
- If nothing is usable (`"coast"`), it keeps the last velocity. Its uncertainty
  grows like `accel_std x time since the last update`, the spread of an unknown
  but *sustained* acceleration. A car that keeps speeding up while the radar is
  blind is therefore still inside the error bars.

## 6. What is really moving?

With `v_ego` known, add the radar's part back to each Doppler:

```
ground radial velocity = v_r + v_ego . u
```

This is the **ego-compensated Doppler**: about 0 for a parked car, and the
object's own speed along the line of sight for a moving one. The test asks
whether it is zero within the expected noise. The noise is the Doppler variance,
plus the angle term, plus the uncertainty of `v_ego` along that line of sight
(`u^T P u`). The squared, normalised value follows a chi-square law with one
degree of freedom, so a threshold of 6.63 keeps 99 % of the stationary objects.

One blind spot cannot be removed: **Doppler only sees motion along the line of
sight.** A pedestrian walking exactly across the radar's view has the Doppler of
a stationary object in that frame. A tracker finds them a moment later, when
their position has changed.

## 7. Tracking on the ground (world frame)

The default `Tracker` works in the radar's own frame. On a moving radar that
means a parked car is tracked as an object moving at minus your speed, which is
correct relative to the radar but not what you usually want.

`Tracker(frame="world")` tracks on the ground instead (x east, y north, metres).
Every frame it needs to know where the radar is, which way it points and how it
moves (its *ego state*). For each track it then predicts what the radar should
measure *from where the radar is now*:

```
d   = target position - radar position
r   = |d|                                    (range)
az  = angle of d in the radar's own frame    (uses the radar's yaw/pitch/roll)
v_r = d . (target velocity - radar velocity) / r
```

and compares that with the detection. The last line is the key: the Doppler of a
world-frame target is its *relative* velocity along the line of sight, and the
filter does the subtraction for you. The result: moving targets carry their
ground velocity (`track.ground_velocity`), stationary objects read about 0, and
`track.range` / `track.radial_velocity` are still relative to the radar.

The ego state can come from:

- a `Platform` (from `radarbench.platform`), with the antenna's own velocity and
  attitude (lever arm and mounting included);
- your own `EgoState` (velocity, rotation, position, optional covariance), for
  example from GNSS/INS;
- the Doppler itself: `ego="estimate"` runs `estimate_ego_velocity` on each
  frame. Doppler measures how the radar *translates*, not how it *rotates*, so
  for a turning vehicle give the heading from a gyro: `EgoState(est.velocity,
  rotation, None, est.cov)`. Without a position the tracker dead-reckons one by
  adding up velocity times time.

**When the radar turns, give it a heading.** Without an attitude the tracker
keeps the starting heading, so its "world" turns along with the radar, and
ground velocities come out rotated. The separate check measured 0.9-1.3 m/s of error
on a turning car; the radial part stays right. Pass a `Platform`, or an
`EgoState` whose rotation comes from a yaw-rate gyro. The tracker warns once
(`RuntimeWarning`) when, with no attitude given, objects that are parked (ground
radial velocity about 0) seem to circle the radar faster than 1 deg/s. Why not
watch the estimated velocity? A radar looking forward from a turning car always
sees its own velocity along its boresight, so the turn never shows up in it. It
does show up in the parked objects: in a frame that turns with the radar, they
seem to move sideways at turn rate times range.

When the ego velocity is estimated, its uncertainty is added to each Doppler's
variance along that detection's line of sight, so the filter does not trust the
compensated Doppler more than it deserves. (Strictly, that error is shared by
every detection of the frame. The tracker treats it as independent per
detection, which is a small approximation.)

## 8. Numbers (from `tests/test_egomotion.py`, fixed seeds)

Simulated radar on a car: Doppler noise 3 cm/s, azimuth noise 0.3 deg, range
noise 5 cm, field of view +-60 deg.

| check | result |
|---|---|
| ego velocity, 25 stationary objects, no angle noise (300 frames) | RMSE 11.3 / 8.0 mm/s (vx / vy) vs bound 11.5 / 7.3; mean NEES 2.09 (2 expected); 2.02 with 0.3 deg angle noise |
| same with 0.3 deg angle noise | RMSE 19.8 / 9.6 mm/s vs bound 19.1 / 9.4 (Doppler-only bound 11.6 / 7.2: too optimistic) |
| 30 / 40 / 50 % moving outliers, 40 detections (200 frames each) | RMSE 16.4/8.5, 17.1/9.2, 20.2/10.9 mm/s vs bound of the stationary set 15.5/8.1, 16.5/8.9, 18.4/9.7; plain least squares 1.5-1.8 m/s off |
| 30 stationary + 8 movers, Doppler noise 5 cm/s, 400 frames, 0 / 0.5 deg angle noise | 0/400 frames flagged; std 18.4/10.9 and 31.2/14.2 mm/s vs bound 17.2/11.0 and 28.8/14.2; stationary called moving 0.62-0.68 % (1 % expected) |
| 3-D (azimuth + elevation, +-20 deg) | RMSE 11.1 / 7.0 / 26.3 mm/s vs reported std 11.0 / 8.7 / 29.9 |
| Doppler std stated 3x too small | normalised error RMS 1.08 / 1.07 (3.3 without scaling); median scale 3.18 (3 expected, incl. Student-t widening) |
| car stopped, stationary objects over +-17 deg, 40 % slow movers (300 scans) | 89 flagged `poor_geometry`; ok scans: normalised RMS 1.74 / 1.07, 5 of 211 beyond 4 sigma (a slow mover that fits the noise), worst 0.61 m/s; a +-5 deg view is always flagged |
| a vehicle supplies 70-90 % of one radar's detections for 1.5 s | single scan locks onto it (3.8 m/s off); `EgoVelocityTracker`: max error 60 mm/s, conflict flagged 30/30 scans |
| 4 corner radars, 10 m/s, yaw rate 0.25 rad/s, a vehicle filling 74 % of one radar every other scan | joint RMSE 15.0 / 9.1 mm/s, yaw rate 0.39 deg/s, normalised RMS 0.96 / 1.05 / 1.11; that radar alone: 8.3 m/s off |
| only one of 4 radars has detections | no exception; `poor_geometry`, yaw rate std 1000 rad/s (unmeasured); that radar's velocity within 0.1 m/s; tracker with 2 of 3 scans single-radar: RMSE 27 / 22 mm/s, yaw rate 0.54 deg/s |
| two radars 2 cm apart | always `poor_geometry`; normalised error RMS 1.00 / 0.89 / 1.00 (honest, no 1e12 blow-ups) |
| 1.5 s with no detections while accelerating at 2 m/s^2 | coasting error grows to 2.9 m/s, but |error| / std stays below 0.69; with 2 detections per scan (partial updates) max error 0.21 m/s, |error| / std at most 1.97 |
| `EgoVelocityTracker` with 4 radars through a varying turn, one radar flooded (more mover points than all stationary) for 0.5 s | RMSE 18.7 / 11.2 mm/s, yaw rate 0.47 deg/s; no restart (single joint scans: 10/10 wrong or flagged) |
| classification on a turning car (60 frames, 4 movers) | stationary kept 99.4 %, movers caught 100 % (17 detections "blind": moving across the line of sight); ground radial velocity RMSE 35 mm/s |
| world-frame tracking, crossing car + pedestrian, known ego | range RMSE 15-28 mm, radial velocity (relative) 14-26 mm/s, ground velocity 0.21-0.35 m/s, ground radial velocity 13-25 mm/s |
| same with ego from Doppler + gyro heading | range 10-18 mm, radial velocity 14-19 mm/s, ground velocity 0.25-0.42 m/s, ground radial velocity 11-17 mm/s |
| parked objects' tracked ground speed (tracks at least 1 s old) | RMS 0.12-0.16 m/s, median 0.04 m/s (younger tracks 1.2-1.6 m/s: the sideways speed takes time to learn at 80 m) |
| end to end: simulate_frame + RadarPipeline, 77 GHz FMCW, 14 stationary + 2 movers | ego RMSE 2.2 / 0.6 mm/s (reported std 2.6 / 0.7); 64/64 detections classified correctly; detections vs truth: range 22.6 mm, radial velocity 3.4 mm/s, ground radial velocity 3.5 mm/s |

Why is the ground velocity of the crossing car tenths of a m/s when the radial
part is centimetres per second? The radial part comes straight from the Doppler.
The sideways part has to be worked out from how the *bearing* changes, and a
0.3 degree angle error at 50 m is 26 cm of sideways position.

## 9. Using it

```python
from radarbench.egomotion import (estimate_ego_velocity, classify_stationary, ego_compensated_doppler,
                                  EgoVelocityTracker, SensorMount, estimate_ego_motion)
from radarbench.tracking import Tracker

est = estimate_ego_velocity(detections, dims=2)       # RANSAC + least squares
if est.ok:
    print(est.velocity, est.std)                      # radar velocity in its own frame, m/s
    test = classify_stationary(detections, est)       # per-detection test
    movers = [d for d, s in zip(detections, test.stationary) if not s]
    v_ground, v_std = ego_compensated_doppler(detections, est)

# scan to scan, with a prior that resists a vehicle filling the view
ego_trk = EgoVelocityTracker()                        # or EgoVelocityTracker(mounts) for several radars
step = ego_trk.update(detections, t)                  # step.velocity, step.cov, step.status

# several radars on one car: velocity AND yaw rate
mounts = [SensorMount(x=0.8, y=3.6, yaw=-0.785), SensorMount(x=-0.8, y=3.6, yaw=0.785)]
joint = estimate_ego_motion([dets_right, dets_left], mounts)   # joint.velocity, joint.yaw_rate

trk = Tracker(frame="world")                          # world-frame tracking
tracks = trk.update(detections, t, ego=platform)      # or an EgoState, or "estimate"
for tr in tracks:
    print(tr.range, tr.radial_velocity, tr.ground_velocity)
```

Detections can also be a dict of arrays (`angle_deg`, `velocity`, optional
`elevation_deg`, `velocity_std`, `angle_std_deg`).

## 10. Limits

- One radar at one point measures translation only. The yaw rate needs several
  radars (`estimate_ego_motion`) or a gyro.
- One scan cannot tell the stationary world from a vehicle that supplies more
  detections than the world does. Use `EgoVelocityTracker` (scan-to-scan prior)
  and/or several radars.
- A slow mover whose Doppler happens to match a stationary object is accepted as
  stationary in that scan. The sandwich covariance widens the error bars when
  that happens, but cannot remove the bias.
- Doppler beyond the unambiguous velocity aliases and is not unwrapped.
- `dims=3` needs stationary objects spread in elevation. A flat street seen by
  an azimuth-only array is correctly flagged `"poor_geometry"`.
- The world-frame tracker is planar (east, north). Objects are assumed to be at
  the radar's height unless you set `target_height`.

## References

- D. Kellner, M. Barjenbruch, J. Klappstein, J. Dickmann, K. Dietmayer,
  "Instantaneous ego-motion estimation using Doppler radar", *IEEE ITSC*, 2013.
- M. A. Fischler, R. C. Bolles, "Random sample consensus", *Comm. ACM* 24(6), 1981.
- P. H. S. Torr, A. Zisserman, "MLESAC: a new robust estimator with application
  to estimating image geometry", *CVIU* 78, 2000 (MSAC scoring).
- R. Hartley, A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed.,
  2004, sec. 4.7 (number of RANSAC samples).
- D. Kellner, M. Barjenbruch, J. Klappstein, J. Dickmann, K. Dietmayer,
  "Instantaneous ego-motion estimation using multiple Doppler radars", *IEEE
  ICRA*, 2014.
- P. J. Rousseeuw, A. M. Leroy, *Robust Regression and Outlier Detection*, 1987
  (LMedS scale).
- H. White, "A heteroskedasticity-consistent covariance matrix estimator",
  *Econometrica* 48, 1980; J. G. MacKinnon, H. White, *J. Econometrics* 29,
  1985 (HC3).
- S. M. Kay, *Fundamentals of Statistical Signal Processing: Estimation Theory*,
  1993, ch. 3-4 and 8 (Cramer-Rao bound, least squares).
- J. Orear, "Least squares when both variables have uncertainties", *Am. J.
  Phys.* 50, 1982 (effective variance).
- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to
  Tracking and Navigation*, 2001 (EKF, chi-square tests).
