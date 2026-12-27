# Multi-target tracking, from first principles

!!! warning "Beta"
    Checked so far: Bar for stable (set 16 December 2026, before the results): parity with Stone Soup GNN on identical detections. Not met. Held out, the default tracker passes on TI AWR1843 but fails coverage on CARRADA (pedestrians 0.66 vs Stone Soup 0.89, cyclists 0.86 vs 0.94, cars 0.91 vs 0.93) and on all six RadarScenes classes (cars 0.68 vs 0.75, pedestrians 0.61 vs 0.80). A candidate frozen beforehand (carrada.PARITY_TRACKING: 3-of-5, confirmed_first, report_misses=1) passes 19 of 20 RadarScenes tests but fails pedestrian coverage there (0.73 vs 0.80) and on CARRADA (0.78 vs 0.89), and tracks per object on two TI recordings. RadarBench has fewer false tracks (CARRADA 0.12 vs 0.28 per frame, RadarScenes 0.62 vs 0.94 per scan), fewer tracks per object and a lower GOSPA than Stone Soup everywhere. Neither meets the absolute bars (coverage 0.90, 0.1 false tracks). Velocity against the camera (TI, independent truth): pedestrian -0.02 m/s [-0.13, 0.09], cyclist +0.05 m/s [-0.13, 0.23]. Grouping on the ground (cluster_detections space="xy", opt-in) lifts the TI car from 0.30 to 0.67 coverage and lowers duplicates, false tracks and GOSPA on RadarScenes. Round 3 found, on 12 tuning sequences, that the people gap is a confirmation-timing effect (tracks on people not yet confirmed), not missing detections; a candidate confirming at 4 hits at any time (carrada.ANYWINDOW_TRACKING) raised people coverage on an untouched CARRADA exam set (pedestrians 0.73 to 0.81, cyclists 0.87 to 0.89 = Stone Soup) but still fails parity (pedestrians vs Stone Soup 0.88; RadarScenes pedestrians 0.67 vs 0.80). The RadarScenes final exam has not run (download blocked). Divergence guard (17 Dec 2026, docs/validation.md section 13): fed ungated single-object detections with the old per-peak error bars, the default filter's held-out median position error fell from 15.3 m to 1.19 m (FilterPy EKF 1.91 m; exam 35.9 m to 1.80 m, EKF 3.79 m); with the new error bars it ties the plain EKF (0.385 m, raw detections 0.414 m); fixed noise and simulation unchanged. Inside the tracker (gate on, TI held-out, 7 recordings), the old error bars did make the gate drop people's detections: with the new ones coverage rises or stays (e.g. cm1s000 0.56 to 0.65, pbms004 0.94 to 0.96), but confirmed tracks more than 2 m from every labelled object about double (1.3-3.2 to 2.8-6.6 per frame). The TI comparisons with Stone Soup above used the old error bars, which choked Stone Soup's gate: with the new ones it covers the TI cyclist 0.98 (was 0.34), RadarBench 0.91. Confirmation re-tune (21 Dec 2026, docs/validation.md section 14; bar committed before any result, candidate frozen before held-out): on tuning, most short-lived off-object tracks sat at 0 m (3.2-3.8 detections per frame there; on held-out 24 % of the moving and 34 % of the static ones). The cause is a near-zero-frequency level that changes from chirp to chirp, separately in each receiver, as slow (1/f-type) receiver noise would. A constant offset is ruled out. Leakage is not supported as the main cause, but not excluded without a transmitter-off recording. Also, most duplicates looked like limbs' echoes (0.6 m away, 19 dB weaker, 1.9 m/s different Doppler). Opt-in Wald test on the track score (confirm_score=13.7, delete_score=-2.3) plus a weak-part rule (part_range=1.0): TI held-out duplicates per object 0.333 to 0.191 (-43 %), off-object moving short-lived tracks 1.50 to 1.05 per frame (-30 %; the bar asked for -40 %: failed, so they stay opt-in), any-track coverage 0.805 to 0.802, radial velocity |error| 0.325 to 0.303 m/s and 2-D 0.612 to 0.604 m/s; exam -30 % / -41 % (-39 % with the corrected antenna order, a miss). The weak-part rule removes real people beside a stronger echo, which that coverage cannot see: objects with a labelled neighbour under 1 m away had their own track in 434 of 516 object-frames on tuning, 283 with the rule (433 with the score test alone; some lost tracks may have been limbs). Not yet proven: Parity with Stone Soup GNN on coverage for pedestrians and cyclists (CARRADA, RadarScenes) without losing RadarBench's lead on false tracks, which needs a new tuning set with pedestrians near other movers; one track per bus or truck; objects crossing at near-zero radial speed; the untouched final-exam recordings (blocked download); a separate check. Open item (ROADMAP): fewer short-lived moving tracks away from labelled objects under the realistic error bars of 17 Dec 2026: the opt-in score confirmation and weak-part rule (section 14) reached -30 % held-out against a -40 % bar; another round should judge the two rules separately, with one-to-one coverage and a close-pairs guard, on fresh labelled recordings, after the near-zero-range points are removed in the processing chain. See [what's proven, and what's not yet](maturity.md).

**Default tracker (since 16 December 2026):** the GNN tracker ported from the Stone Soup tracking
framework, `radarbench.tracking_gnn.GNNTracker` ([section 11e](#11e-the-gnn-tracker-ported-from-stone-soup-the-default)).
RadarBench's own tracker, explained on most of this page, stays available as `radarbench.Tracker` or
`tracker="radarbench"`: fewer false tracks and duplicates, but it loses more people.

This guide explains what `radarbench.tracking` does and *why*, starting from
nothing. If you have done [Tutorial 4](tutorials/04_tracking.md) you have
already used the tracker; this page opens the box. Every idea here is a
textbook method: Bar-Shalom, Li & Kirubarajan, *Estimation with Applications
to Tracking and Navigation* (2001) and Blackman & Popoli, *Design and Analysis
of Modern Tracking Systems* (1999). Full references are at the end.

---

## 1. The problem

A radar gives you, every frame, a list of **detections**: "something at
range r, azimuth θ, moving toward or away from me at radial velocity v_r".
Three things are wrong with that list:

- **It is noisy.** Range wobbles by centimetres to metres, angle by a degree
  or so, from frame to frame.
- **It is incomplete.** Doppler measures only the part of the velocity *along
  the line of sight*. A car crossing in front of the radar can have zero radial
  velocity while driving at 50 km/h.
- **It lies sometimes.** Noise occasionally crosses the detection threshold
  (a *false alarm*), and a real target is sometimes missed.

What we want instead is a list of **tracks**: one per real object, each with a
best estimate of position *and* full 2-D velocity, a stable ID, and an honest
statement of how uncertain that estimate is.

The key physical fact a tracker exploits: **real objects have inertia.** They
cannot jump 20 m between frames 0.1 s apart. Noise and false alarms do not
obey that rule. Every frame, the tracker repeats four steps:

```
 predict  ->  gate  ->  associate  ->  update (+ start / confirm / delete tracks)
```

## 2. Predict: where should each object be now?

Each track holds a **state** — for a radar with range and angle,
`[x, y, vx, vy, ω]` (x to the right, y along boresight, ω the turn rate) —
plus a **covariance matrix P**. P is the tracker's honesty: its diagonal says
"I think x is right to within ±√P[0,0] metres", and its off-diagonal entries
say how errors are linked (if my position estimate is too far right, my
velocity estimate is probably too far right as well).

Prediction uses a **motion model**:

- **Constant velocity (CV):** `x ← x + vx·dt`, same for y. Nobody told us how
  the object accelerated, so we treat acceleration as random with standard
  deviation `sigma_a` (m/s²). That randomness makes P *grow* during
  prediction: the further ahead you guess, the less sure you are.
- **Constant turn (CT):** the object keeps its speed but its velocity vector
  rotates at ω rad/s, so it moves along a circle. ω is part of the state and is
  estimated from the data.

Both are in `radarbench.tracking`: `ConstantVelocity(sigma_a)` and
`ConstantTurn(sigma_a, sigma_omega)`.

## 3. Measure: what would the radar see from that prediction?

The radar does not measure x and y. From a predicted state it would see

```
r   = sqrt(x² + y²)                 range
θ   = atan2(x, y)                   azimuth
v_r = (x·vx + y·vy) / r             radial velocity (Doppler)
```

These are curved (non-linear) functions of the state. The **extended Kalman
filter (EKF)** handles them by approximating each curve with its tangent
(the *Jacobian* H) around the current estimate.

The Doppler equation is the clever part. It mixes position and velocity: as an
object crosses the field of view, its bearing changes, the line of sight
rotates, and successive Doppler measurements see *different components* of
the same velocity vector. Combined over a few frames they reveal the full 2-D
velocity — something no single detection contains.

**A subtlety we fixed (second-order EKF).** Right after a track starts, its
cross-range velocity is unknown by ±15 m/s or so. The product of that
uncertainty and the cross-range position uncertainty, divided by range, is
often *larger than the Doppler noise itself*. The tangent approximation ignores
that, and the plain EKF becomes **overconfident** — its P says ±0.3 m/s while
the real error is twice that. `radarbench` uses the textbook second-order
correction (Bar-Shalom et al. 2001, §10.3.3): it adds the curvature's average
to the prediction and its spread to the expected miss distance. A test
(`test_second_order_terms_fix_early_overconfidence`) shows the difference.

## 4. Gate: which detections could belong to this track?

Take a track's predicted measurement `ẑ` and a real detection `z`. Their
difference `y = z − ẑ` is the **innovation** (the surprise). How big a surprise
is acceptable? It depends on direction: 1 m in range may be normal while 1 m/s
in Doppler is outrageous. The tracker knows the expected spread of the
innovation, `S = H P Hᵀ + R` (prediction uncertainty mapped into measurement
space, plus the radar's own noise R). The **Mahalanobis distance**

```
d² = yᵀ S⁻¹ y
```

measures the surprise in units of that spread, in every direction at once.

Why it is the right yardstick: if the track is right and the noise is
Gaussian, d² follows a **chi-square distribution** with as many degrees of
freedom as the measurement has components (3 for range + angle + Doppler). So
we can pick a threshold that keeps a chosen fraction of true detections: the
default `gate = 11.34` is the 99 % point of a chi-square with 3 degrees of
freedom. Detections outside a track's gate are not even considered for it.

**Why gate at all?** Without a gate every detection — including a false alarm
on the other side of the scene — could be assigned to every track. Gating
throws out the impossible pairings before the harder decisions, which is both
faster and safer.

## 5. Associate: who gets which detection?

Several tracks, several detections, overlapping gates. Two textbook answers:

**GNN — global nearest neighbour** (`association="gnn"`, the default). Each
detection may explain at most one track and vice versa. Among all such one-to-one
assignments, choose the one with the smallest total cost, where pairing a
track with a detection costs `d² − gate` and leaving a track empty costs 0
(so a pairing is only worth making if it is inside the gate). This is the
classic *assignment problem*, solved exactly by the Hungarian algorithm.
Why not just "closest pair first"? Because a greedy rule can let track A take
the detection that only track B could have used, leaving B with nothing — a
test (`test_gnn_beats_greedy_when_greedy_steals_a_detection`) builds exactly
that case. The old greedy rule is still available as `association="nn"`.

**JPDA — joint probabilistic data association** (`association="jpda"`).
When two targets pass closer together than the measurement noise, GNN must
bet, and a wrong bet can swap their IDs. JPDA refuses to bet. It lists every
*joint event* (every way the detections in a cluster of overlapping gates
could be shared out, including "this track was missed" and "this detection was
clutter"), scores each one by how likely it is, and gives each detection a
weight β = the probability it came from this track. The track then moves
toward the β-weighted average detection, and its covariance grows to reflect
the doubt. The scoring uses:

- `pd`: the probability that a real target is detected in a frame;
- `clutter_density`: how many false alarms to expect per unit of measurement
  space (per m × rad × m/s). `Tracker.clutter_density_from(false_alarms_per_frame,
  max_range, fov_deg, max_velocity)` converts a false-alarm count into this.

A test shows the behaviour: far apart, the "wrong" detection gets β ≈ 0;
at the crossing point it gets β ≈ ½ — JPDA is honestly 50/50. JPDA's known
weakness: two targets that *stay* close for many frames are pulled toward
each other ("coalescence").

## 6. Update: blend prediction and measurement

The **Kalman gain** `K = P Hᵀ S⁻¹` decides how far the state moves toward the
detection. If the prediction is vague (large P) and the radar precise (small
R), K is large: trust the measurement. If the prediction is sharp and the
measurement noisy, K is small: trust the prediction. After the update P
shrinks, because we have learnt something.

**Iterating the update (finding T3).** The tangent in section 3 is drawn at the
*predicted* state. For range and angle that is fine, but radial velocity
`v_r = (x·vx + y·vy) / r` bends sharply while the cross-range velocity is still
unknown. One straight jump along the tangent also slides the position sideways,
which turns the line of sight, so the updated track's own `v_r` no longer
equals the Doppler it was just given. Until v0.4 this made tracked radial
velocity ~20x *worse* than the raw Doppler on the bench street scene (0.082 m/s
against 0.004 m/s), almost all of it in the first frames of each track.
`radarbench` now repeats the update, each time drawing the tangent at the
newest estimate, until the state stops moving (the *iterated EKF*, a
Gauss-Newton fit of "close to the prediction" and "close to the measurement";
Bell & Cathey 1993). Now the track agrees with a precise Doppler measurement:

| bench scene (default tracker) | raw Doppler | tracked, plain EKF (old) | tracked, iterated (now) |
|---|---|---|---|
| street_77ghz, radial-velocity RMSE | 0.0044 m/s | 0.082 m/s | 0.0041 m/s |
| street_77ghz, range RMSE | 0.0026 m | 0.031 m | 0.0025 m |
| crowded_street_77ghz, radial-velocity RMSE | 0.0043 m/s | 0.107 m/s | 0.0044 m/s |
| crowded_street_77ghz, range RMSE | 0.0032 m | 0.033 m | 0.0032 m |

`iterations=1` gives the old plain EKF back, for comparison. Each pass is kept only if it improves the
fit (`iteration_guard`, section 10b), so the passes cannot run away when a measurement is told to be far
more precise than it is.

**Which noise to believe.** The pipeline gives every detection its own
`range_std` and `velocity_std` (from its SNR); the tracker uses them, and its
own `range_std` / `velocity_std` only for detections without them. It does
*not* use the per-detection `angle_std_deg`: that is the estimator noise alone
(~0.03° on a strong target) and leaves out calibration and motion during the
dwell, and trusting it made 2-D positions worse. The tracker's `angle_std_deg`
is used instead.

**Process noise shape.** The random acceleration is modelled as continuous
white noise, so a frame's surprise in position and in velocity are strongly but
not *perfectly* correlated. The older "constant acceleration within each frame"
model allowed only one exact mix of the two; with millimetre range and mm/s
Doppler, an accelerating target's detections then fell outside the gate.

**Can the tracker beat the raw Doppler?** Only if it is told the target moves
steadily. With the default `sigma_a = 3` m/s² and 0.1 s frames, the velocity
may change by 0.3 m/s between frames — a hundred times a typical Doppler error
of a few mm/s — so the best the filter can do is take the latest Doppler:
tracked radial velocity then equals the raw Doppler, no better and no worse.
`motion="adaptive"` runs an IMM (section 7) of a quiet constant-velocity model
(`sigma_a / 30`), an agile one (`sigma_a`) and a turn model: on a steady target
the quiet one wins and averages the Doppler over many frames; when the target
accelerates or turns the others take over. Measured in
`tests/test_tracking_velocity.py` (77 GHz FMCW, 0.1 s frames, 3 seeds, from the
first confirmed frame, raw and tracked on the same frames):

| target | motion | range RMSE raw / tracked | radial-velocity RMSE raw / tracked |
|---|---|---|---|
| steady, radial | `"cv"` (default) | 2.2 / 2.0 mm | 2.2 / 2.2 mm/s |
| steady, crossing | `"cv"` | 2.9 / 2.2 mm | 9.6 / 9.5 mm/s |
| noisy crossing (-28 dB) | `"cv"` | 9.2 / 6.8 mm | 18.7 / 18.7 mm/s |
| noisy crossing (-28 dB) | `"adaptive"` | 9.2 / 6.0 mm | 18.7 / 12.4 mm/s |
| 2 m/s² acceleration | `"cv"` | 2.5 / 2.4 mm | 8.7 / 8.7 mm/s |
| 2 m/s² acceleration | `"adaptive"` | 2.5 / 2.1 mm | 8.7 / 10.8 mm/s |
| 2 m/s² turn | `"cv"` | 2.9 / 2.8 mm | 7.5 / 7.6 mm/s |
| 2 m/s² turn | `"adaptive"` | 2.9 / 3.0 mm | 7.5 / 11.7 mm/s |

The price of `"adaptive"`: when a manoeuvre starts the quiet model is in charge
for a frame or two and lags (worst error 36 mm/s, under a fifth of the 0.2 m/s
one frame of 2 m/s² adds), and short scenes with the pessimistic default
`angle_std_deg` show larger 2-D position errors while it converges. That is
why it is not the default.

## 7. Manoeuvres and the IMM

A single motion model is always a compromise. A quiet CV model (small
`sigma_a`) smooths noise beautifully on straight legs but lags badly in a turn.
An agile one (large `sigma_a`) follows turns but is jittery when the target
goes straight.

The **Interacting Multiple Model (IMM)** filter runs several models at once
(here CV and CT) and keeps the probability μ that each one is currently right.
Every frame it:

1. **mixes** — each model's filter restarts from a blend of all filters,
   weighted by the chance the target switched behaviour since the last frame
   (`transition` matrix, default 95 % "stay");
2. **predicts and updates** each filter;
3. **re-weights** μ by how well each filter predicted the detection;
4. **reports** the μ-weighted combination.

One more practical detail: a detection is accepted into the gate if *any*
model's prediction accepts it. Gating on the combined (still mostly
straight-line) estimate would reject the first detections of a turn, and the
turn model would never get the evidence it needs to take over.

```python
import math
import numpy as np
import radarbench as rb
from radarbench.tracking import IMM, ConstantTurn, ConstantVelocity, TrackScorer, TruthPoint

def truth_at(t, v=15.0, w=0.4):
    """Straight along +x for 4 s, then a 0.4 rad/s left turn."""
    if t < 4:
        return TruthPoint("plane", -40 + v * t, 60.0, v, 0.0)
    tt = t - 4
    return TruthPoint("plane", 20 + v * math.sin(w * tt) / w, 60 + v * (1 - math.cos(w * tt)) / w,
                      v * math.cos(w * tt), v * math.sin(w * tt))

def detect(p, rng):
    """Noisy range (0.3 m), azimuth (0.5 deg) and radial velocity (0.1 m/s)."""
    r = math.hypot(p.x, p.y)
    return rb.Detection(r + rng.normal(0, 0.3), p.radial_velocity + rng.normal(0, 0.1),
                        math.degrees(math.atan2(p.x, p.y)) + rng.normal(0, 0.5), 20, 1, 0, 0)

for name, motion in [("CV  ", ConstantVelocity(0.5)),
                     ("IMM ", IMM([ConstantVelocity(0.5), ConstantTurn(0.5, 0.1)]))]:
    rng = np.random.default_rng(0)
    tracker = rb.Tracker(range_std=0.3, angle_std_deg=0.5, velocity_std=0.1, motion=motion)
    scorer = TrackScorer(max_distance=5.0)
    for k in range(100):
        t = 0.1 * k
        truth = truth_at(t)
        tracks = tracker.update([detect(truth, rng)], t)
        scorer.add(t, tracks, [truth])
    s = scorer.summary()
    print(f"{name} position rms {s['position_rmse']:.2f} m, radial-velocity rms "
          f"{s['radial_velocity_rmse']:.2f} m/s, 2-D velocity rms {s['velocity_rmse_2d']:.2f} m/s, "
          f"tracks used {s['n_tracks']}, ID switches {s['id_switches']}")
```

```text
CV   position rms 1.50 m, radial-velocity rms 0.57 m/s, 2-D velocity rms 5.56 m/s, tracks used 11, ID switches 10
IMM  position rms 0.31 m, radial-velocity rms 0.07 m/s, 2-D velocity rms 0.50 m/s, tracks used 1, ID switches 0
```

The 2.4 m/s² turn is about five times the quiet CV model's assumed
acceleration, so CV keeps losing the target and restarting it (11 tracks, 10
ID switches) and its velocity is off by 5.6 m/s. The IMM switches to its turn
model within a few frames and keeps one track, with velocity right to
0.07 m/s radially and 0.5 m/s in 2-D. (`Track.model_probs` shows the
switch; `Track.turn_rate` the estimated ω.)

## 8. Track management: birth, confirmation, death

- **Birth.** A detection that no track took starts a **tentative** track.
  (Exception: a detection just outside the gate of a track that got nothing
  this frame is far more likely to be that track's own unlucky detection —
  1 % of true detections fall outside a 99 % gate — than a new object, so it
  does not start a duplicate.)
- **Confirmation (M-of-N).** A tentative track is reported only after
  `confirm_hits` (M) detections within its first `confirm_window` (N) frames.
  A false alarm rarely lands in the same small gate again, so this rule
  filters out most of them. Defaults 3-of-5, plus deletion after 2
  consecutive misses while tentative (the old behaviour).
- **Deletion.** A confirmed track is dropped after more than `max_misses`
  consecutive frames with no detection. Until then it **coasts** on its
  prediction, with P growing — so a target that is missed for a frame or two
  keeps its ID.
- **IDs** count up and are never reused.
- **Quality.** `Track.score` is the sequential log-likelihood ratio of
  Blackman & Popoli: each hit adds `ln(Pd · N(y; 0, S) / clutter_density)` —
  how much better "a real object" explains the detection than "clutter" — and
  each miss adds `ln(1 − Pd·Pg)`. `Track.quality = 1 / (1 + e^(−score))` is the
  resulting probability that the track is real.

**Three optional rules (off by default).**

- **Confirmed tracks pick first (`confirmed_first=True`).** GNN (section 5)
  finds the cheapest overall pairing of tracks and detections, and it treats
  every track alike. But a young tentative track is often a second echo of an
  object that already has a confirmed track, and its prediction is looser (it
  has seen few detections), so it can sit "closer" in Mahalanobis terms and win
  the object's detection. The confirmed track then misses a frame in which the
  object was seen. With this option the confirmed tracks are paired first and
  the tentative ones share what is left: a track that has already shown it is
  real should not lose a tie to one that has not.
- **Count hits at any time (`confirm_window=None`).** A fixed window (N of
  M-of-N) throws away a tentative track that misses twice anywhere in its
  first N frames. A walking person's echo flickers like that, so the track
  starts again from zero and the person goes unreported for longer. With no
  window, a tentative track is confirmed at its M-th hit whenever it comes,
  and ends only after `tentative_max_misses` misses *in a row* (as in Stone
  Soup's initiator); a false alarm rarely survives that anyway.
- **Stop reporting a coasting track (`report_misses=m`).** A coasting track is
  a guess that gets worse every frame. If the object has stopped, turned away
  or was never there, each coasted frame is a reported track on nothing. With
  this option a confirmed track is reported only while it has missed at most
  `m` frames in a row. It is still kept and predicted until `max_misses`, so
  if its detections return it carries on with the same ID.

On real data (RadarScenes, CARRADA, TI AWR1843) these two, with 4-of-5
confirmation (`validation.carrada.PRIORITY_TRACKING`), raised
coverage for every class and cut false tracks on RadarScenes, while CARRADA's
false-track rate stayed the same; see
[RadarBench on real data, section 10](validation/10_tracking.md#confirmation-and-reporting-rules-december-2026).

**Confirmation by track score, and weak parts (opt-in, December 2026).**

*Why M-of-N is not enough.* M-of-N counts hits. But a "hit" only means that a detection fell inside the
track's gate, and the gate's size comes from the error bars (section 4). Since 17 December 2026 the
processing chain reports honest error bars on real objects (0.35 m, 0.8 m/s and 2.2° at least), so gates
are far larger than they were, and a chance echo lands in one more often. Right next to the radar the
gate is larger still: there a few centimetres of position uncertainty already mean tens of degrees of
bearing uncertainty, because the bearing of a point turns quickly when the point is close. A rule that
counts hits cannot see any of this: a hit in a huge gate counts as much as a hit in a tiny one.

*The track score* (already kept as `Track.score`, above) can. For each detection it asks: how likely is
this detection if the track is a real object, compared with how likely it is as a chance echo? For a real
object the detection should fall near the prediction, with the spread $S$ (prediction uncertainty plus the
detection's error bars, section 3), so its likelihood is the Gaussian density

$$
g = \frac{1}{\sqrt{\det(2\pi S)}}\; e^{-d^2/2}, \qquad d^2 = y^\top S^{-1} y ,
$$

where $y$ is the miss (detection minus prediction). A chance echo is equally likely anywhere, with the
clutter density $\lambda$ (false detections per unit of measurement space). Each hit adds the log of the
ratio, and each miss the log of the chance of missing a real object:

$$
L \leftarrow L + \ln\frac{P_D\, g}{\lambda} \quad\text{(hit)}, \qquad
L \leftarrow L + \ln\left(1 - P_D P_G\right) \quad\text{(miss)} .
$$

A large $S$ (a big gate) makes $\det(2\pi S)$ large and $g$ small, so a hit there adds little. On the TI
tuning recordings, tracks on the labelled people, cyclists and cars had a score of 25 to 49 when M-of-N
confirmed them (10th to 90th percentile); the short-lived tracks away from every object had a median
score of −5 and −2, because on those recordings most of them sat within 1 m of the radar, where those gates are
enormous (on the held-out recordings only a quarter to a third do).

*Wald's test.* Abraham Wald's sequential probability ratio test (SPRT) turns the score into a decision
with two thresholds. If you are willing to accept a chance $\alpha$ of confirming a false track and a chance $\beta$ of
dropping a real one:

$$
\text{confirm when } L \ge \ln\frac{1-\beta}{\alpha}, \qquad \text{drop when } L \le \ln\frac{\beta}{1-\alpha} .
$$

With the textbook $\alpha = 10^{-6}$ and $\beta = 0.1$ these are 13.7 and −2.3 (Blackman and Popoli 1999,
section 6.2). In RadarBench: `Tracker(confirm_score=13.7, delete_score=-2.3)`. A tentative track is then
reported only when it has its M-of-N hits **and** a score of 13.7, and dropped as soon as its score falls
below −2.3. Two cautions. $\alpha$ and $\beta$ are **design inputs, not measured error rates**: they would be the
real rates only if `pd`, `clutter_density` and the error bars were exactly right, and the score's scale depends
on all three (`Tracker.clutter_density_from` helps to set the density). And a new track starts at
$\ln(\text{birth density} / \lambda)$; if that is already below `delete_score`, every track would die at birth, so
the tracker refuses such settings.

*Weak parts* (`part_range=1.0, part_db=6.0`). A walking person's arms and legs swing faster and slower than
the body, so their echoes carry a different Doppler (micro-Doppler) at almost the same place, and much
weaker. The merging rule above never joins them, because it asks for the same radial velocity. This rule
makes an assumption instead: an echo within `part_range` metres of a confirmed track that is at least
`part_db` dB weaker belongs to that object, whatever its Doppler. It is not confirmed; two confirmed tracks in
that relation for `merge_frames` frames lose the weaker one. The rule needs a position, so it does nothing for
tracks without angle: at the same range, two objects can be many metres apart across the beam.

!!! warning "The weak-part rule can remove a real person"
    The assumption is wrong when two real objects are close together: two people can walk 0.8 m apart, and an
    adult's echo can be much stronger than a child's. The weaker one is then taken for a limb and lost. In
    simulation, a walker overtaking 0.8 m aside with an 8-15 dB weaker echo keeps their own track in 73 % of
    frames instead of 100 %, and a person 0.7 m from a car in 66 % instead of 100 %. On the TI tuning recordings,
    objects with a labelled neighbour less than 1 m away had their own track in 283 of 516 object-frames instead
    of 434 (GNN: 344 instead of 470); some of those lost tracks may have been limb echoes after all. The score
    test alone does not do this (433 of 516). Leave `part_range` off where people walk close together or stand
    beside vehicles.

*Did it work?* Partly. On the held-out TI recordings the three options together cut duplicate tracks by
43 % and moving short-lived tracks away from labelled objects by 30 % (on the exam the other way round: 30 %
and 41 %). The bar, set before the results, asked for 40 % on both, so **these options stay off by
default**. Its coverage, delay and velocity checks passed, but its coverage check asks only whether *any* track is
near an object, so it could not see the lost neighbours above. The score test alone gives nearly all of the cut in
short-lived tracks (29 %); the weak-part rule gives the cut in duplicates, part of which may be real neighbours
([RadarBench on real data, section 14](validation/14_track_confirmation_under_realistic_error_bars.md#14-track-confirmation-under-realistic-error-bars)).
`GNNTracker` takes the same three options as an opt-in layer; with them off it is the verified Stone Soup
port, unchanged.

**How many false tracks should I expect?** If false alarms arrive at density
λ, a tentative track's gate of volume V catches at least one with probability
`1 − exp(−λV)`. Following that through the M-of-N rule gives the expected
false-track rate; `test_false_track_rate_in_clutter_matches_the_poisson_gate_prediction`
checks the tracker against it.

## 9. Radars that measure less

- **No range (CW Doppler radar, `range = nan`):** the tracker keeps a 1-D
  **Doppler track** of radial velocity only (`kind == "doppler"`). Position
  and 2-D velocity are NaN, because a CW radar simply does not contain them.
- **No angle (a single receive channel, `angle_deg = nan`, or
  `use_angle=False`):** a **range track** of `[r, v_r]` (`kind == "range"`).
  Radial velocity *is* the rate of change of range, so Doppler and range
  reinforce each other.
- A 2-D track that receives one detection without an angle still updates with
  the range and Doppler it does have.

## 10. Is the filter honest? NEES and NIS

A tracker that is precise but *claims* the wrong precision is dangerous: its
gates are too small and it loses targets. Two textbook checks:

- **NEES** (normalised estimation error squared): `eᵀ P⁻¹ e`, with `e` the true
  error. If P is honest, NEES is chi-square with 4 degrees of freedom (mean 4).
  `radarbench.tracking.nees(track, truth_state)`.
- **NIS** (normalised innovation squared): `yᵀ S⁻¹ y`, which needs no truth.
  Chi-square with 3 degrees of freedom. `Track.last_nis`.

Averaged over many Monte-Carlo runs, both must stay inside the chi-square
bounds from `chi2_interval(dof, n_runs)`. The test suite checks this for a
target that truly follows the filter's motion model. Known result: for the first
~10 frames after a track starts, NEES runs about 25 % high while the
cross-range velocity is still being learnt.

## 10b. The textbook filters, ported from FilterPy

*Credit: `radarbench.filters_filterpy` is adapted from FilterPy by Roger R. Labbe Jr
(https://github.com/rlabbe/filterpy, version 2.0.0, MIT licence). Its copyright notice is at the top of
the file and in `THIRD_PARTY_LICENSES`. His free book* Kalman and Bayesian Filters in Python *is the
gentlest introduction to everything in this section.*

The filters inside the tracker above are written for radar tracks. FilterPy is the most widely used
Python library of the *textbook* single-target filters, so RadarBench carries a port of it (NumPy only,
opt-in, nothing uses it by default) and checks two things against FilterPy itself: that the port gives
FilterPy's numbers, and that RadarBench's own filters give them too wherever they are meant to be the
same maths ([real-data page, section 12](validation.md)).

**A Kalman filter in one paragraph.** The filter keeps a best guess `x` (say position and velocity)
and a covariance `P` that says how unsure it is. Every step it does two things. *Predict:* move the
guess forward with the motion model (`x ← F x`: position += velocity × dt) and make it less certain
(`P ← F P Fᵀ + Q`), because the object may have accelerated in a way nobody saw. *Correct:* compare the
measurement `z` with what the guess predicts (`y = z − H x`), and move the guess part of the way
toward it, by the Kalman gain `K = P Hᵀ S⁻¹` with `S = H P Hᵀ + R`. The gain is a tug of war between
two uncertainties: a precise measurement (small `R`) pulls hard, a confident prediction (small `P`)
pulls little. Then `P` shrinks, because something was learnt.

| class (FilterPy name) | what it is |
|---|---|
| `KalmanFilter` | the linear filter above (Joseph-form update, so `P` stays symmetric and positive) |
| `ExtendedKalmanFilter` | for curved measurements (range, angle, Doppler): uses the straight-line approximation (Jacobian) at the current guess |
| `UnscentedKalmanFilter`, `MerweScaledSigmaPoints` | for curved measurements without a Jacobian: pushes 2n+1 chosen points through the curve and measures where they land |
| `IMMEstimator` | several filters (straight, turning, ...) side by side, mixed by how likely each motion is |
| `GHFilter`, `GHKFilter` | alpha-beta and alpha-beta-gamma filters: a Kalman filter with frozen gains |
| `Q_discrete_white_noise`, `Q_continuous_white_noise` | process noise `Q` for constant velocity (dim 2), acceleration (3) or jerk (4) |
| `kalata_gains`, `tracking_index` | the best frozen alpha-beta gains (Kalata 1984; not in FilterPy) |

**Alpha-beta in one paragraph.** If the target moves at nearly constant speed and the noise is steady,
a Kalman filter's gain settles to two fixed numbers after a while: `alpha` for position and `beta` for
velocity. An alpha-beta filter just uses those numbers from the start: `x += alpha × miss`,
`v += beta × miss / dt`. Which numbers? Kalata showed they depend on one ratio, the *tracking index*
`λ = σ_a dt² / σ_w` (how far the target can wander by random acceleration in one step, in units of the
measurement noise): `kalata_gains(λ)`. A twitchy target or a precise sensor (large `λ`) gives large
gains; a smooth target or a noisy sensor gives small ones.

**IMM in one paragraph.** A person walks straight, then turns. One model cannot describe both well, so
the IMM runs one filter per model and keeps a probability for each. Each step it lets the filters
borrow from each other in proportion to the chance that the target switched model, predicts and
updates each, and then raises the probability of whichever filter predicted the measurement best.

```python
import numpy as np
from radarbench.filters_filterpy import KalmanFilter, Q_discrete_white_noise

f = KalmanFilter(dim_x=2, dim_z=1)              # state [range, range rate], measure range
f.F = np.array([[1.0, 0.1], [0.0, 1.0]])        # dt = 0.1 s
f.H = np.array([[1.0, 0.0]])
f.R = np.array([[0.1**2]])                       # 10 cm range noise
f.Q = Q_discrete_white_noise(2, dt=0.1, var=2.0**2)
f.x, f.P = np.array([20.0, 0.0]), np.diag([1.0, 25.0])
for z in (20.1, 20.3, 20.4, 20.6):
    f.predict()
    f.update(np.array([z]))
print(f.x.round(2))                             # [20.59  1.59]
```

**How RadarBench's own filters relate to FilterPy** (each shown in `tests/test_filters_filterpy.py`):

* `Tracker(second_order=False, iterations=1)` with `motion="cv"` *is* FilterPy's EKF with the same
  `F`, `Q`, `R` and an angle-wrapping residual (equal to ~1e-13). The tracker's **default** adds the
  second-order terms and iterates the update (sections 3 and 6): deliberately not FilterPy's maths.
* The tracker's IMM equals `IMMEstimator` step by step (per-model states, probabilities, combined
  estimate after an update). Three deliberate differences: after a *prediction* RadarBench combines the
  models with the predicted probabilities (FilterPy keeps the previous ones); on a frame **without** a
  detection RadarBench keeps the predicted probabilities (FilterPy has no missed-frame step); and when a
  model's likelihood underflows below 1e-308 FilterPy floors it at that number while RadarBench lets it
  be 0 (both mean "this model is impossible").
* `motion="adaptive"` is an IMM of three models (a quiet and an agile straight model and a turning one);
  there is no separate adaptive-noise estimator to compare.
* `tracking._cv_q(dt, sigma_a)` is `Q_continuous_white_noise(2, dt, sigma_a² dt)`: the *continuous*
  white-noise model, scaled so that `sigma_a` is the velocity spread per step divided by `dt`. FilterPy's
  `Q_discrete_white_noise` is the other textbook model (acceleration constant within a step); section 2
  explains why the tracker uses the continuous one.
* `AlphaBetaFilter(alpha, beta)` is `GHFilter` (for a fixed step; it also accepts uneven steps). Its
  `gamma` blends in a measured Doppler; FilterPy's g-h-k `k` is an acceleration gain, a different thing.
  Its default `beta` is Kalata's relation `2 (2 − alpha) − 4 √(1 − alpha)`.
* There is no constant-acceleration model in the tracker; the port's `Q_*_white_noise(dim=3)` and
  `GHKFilter` provide one.

**A lesson from the real-data test: error bars must describe the object, not just the peak (fixed
17 Dec 2026).** The pipeline gives each detection its own `range_std` and `velocity_std`, and the tracker
uses them as `R`. Until 17 December 2026 they described only how precisely *one spectral peak* is located
(median about 3 mm and 0.9 mm/s for the detections fed to the filters in
[section 12 of the real-data page](validation.md)). That is right for a single point reflector. But a
walking person is not one point: from frame to frame the strongest echo jumps between torso, arms and legs,
by tenths of a metre and tenths of a m/s. So the filter was told the measurement was up to a thousand times
more precise than it really was. Think of the Kalman gain as a tug of war: the filter let the measurement
win completely, and every jump between body parts yanked the estimate. Where every detection was forced
into the filter (no gate), the default iterated, second-order update was pulled tens of metres off course,
the plain EKF about 2 m.

Two fixes, both on by default ([real-data page, section 13](validation.md)):

* **Realistic error bars.** `PipelineSettings(uncertainty_model="extended")` adds, in quadrature, a floor
  for the wander of a real object's echo: `σ² = σ_peak² + σ_floor²` with 0.35 m, 0.8 m/s and 2.2°. The floors
  were fitted against camera truth on six tuning recordings and checked on seven others: there the error
  divided by its error bar has an RMS of 1.00 in range and 1.32 in Doppler (1 = honest; it was 180 and 2,400),
  and 93 % and 97 % of errors fall within two error bars. Fed these, every filter tracks better than the raw
  detections, the default and the plain EKF tie (0.385 m), and nothing runs away. The floors include some of
  the camera's own error, so they lean pessimistic (median NIS about 0.4 where 3 is exact): the tracker
  trusts each detection a little less than it could. For simulated point targets, where the per-peak value
  *is* the whole error, use `uncertainty_model="crb"` (the old behaviour).
* **A guard on the iterated update.** The iterated update is a Gauss–Newton search for the state that best
  balances "close to the prediction" against "close to the measurement" (Bell & Cathey 1993). Gauss–Newton
  draws a straight-line approximation and jumps along it; when the curve bends a lot over the jump it can
  overshoot, land somewhere worse, and keep going. The guard keeps a jump only if it actually improves that
  balance (if not, it tries half the jump, then a quarter, up to 8 halvings, and stops if none helps), and
  falls back to the plain EKF answer whenever that is better. With the old, over-precise error bars it cut the
  ungated runaway from 15 m to 1.2 m (plain EKF 1.9 m); with normal error bars it changes nothing. In normal
  gated use it acts on about 20 % of updates, mostly while a track is young (its cross-range speed still unknown);
  whenever it acts, the unguarded passes are computed as well and the answer that fits best is kept, so it can
  never end worse than the old update.
  `Tracker(iteration_guard=False)` restores the old passes.

What the realistic error bars cost (section 13 of the real-data page):

* **More tracks away from labelled objects.** With honest error bars the gate is wider in metres, so clutter,
  sidelobes and static scenery join or start tracks more easily: on the TI recordings about twice as many
  confirmed tracks sit more than 2 m from every labelled object (RadarBench's tracker 2.8–6.6 per frame, the
  GNN 9.8–15.4), while coverage rises. A re-tune (section 14 of the real-data page, 21 Dec 2026) found that
  many short-lived ones sit at 0 m, at the radar itself (most of them on the tuning recordings, a quarter to a
  third on held-out). Their cause is
  a near-zero-frequency level that changes from chirp to chirp, separately in each receiver, as slow (1/f-type)
  receiver noise would. A constant offset is ruled out. Leakage is not supported as the main cause, but not
  excluded without a transmitter-off recording.
  It also found that most duplicates look like limbs' echoes. The opt-in
  `confirm_score`/`delete_score`/`part_range` rules (section 8) cut short-lived moving tracks by 30 % and
  duplicates by 43 %, short of the 40 % on both that its bar asked for, and `part_range` also removes real people
  beside a stronger echo, so the defaults are unchanged.
* **One floor for every object**: a person's error bars are now too wide, a car's too narrow.
* **Simulated point targets carry the floors too.** The simulator's targets are single points, so their
  per-peak error bars are their whole error; with the default they are reported as 0.35 m and 0.8 m/s, and a
  tracker averages Doppler it could have followed exactly. For simulation studies of point targets use
  `PipelineSettings(uncertainty_model="crb")` (Studio: chain key `uncertainty=crb`).
* **Detections without an error bar** (`None`) get no floor; the tracker uses its own `range_std` /
  `velocity_std` for them, so set those to realistic values for your radar.

## 11. Scoring a tracker against truth

`TrackScorer` pairs tracks with true objects every frame (Hungarian algorithm,
keeping last frame's pairs while they stay valid, as in CLEAR-MOT) and reports:

| metric | meaning | good value |
|---|---|---|
| OSPA | mean distance between the track set and the truth set, with a penalty `c` per missing or extra object (Schuhmacher 2008) | 0 |
| GOSPA | like OSPA but not averaged, and splits into localisation + missed + false (Rahmathullah 2017) | 0 |
| ID switches | an object followed by a different track ID than before | 0 |
| fragmentations | an object's coverage stops and later resumes | 0 |
| track purity | share of a track's life spent on its main object | 1 |
| false tracks | tracks on a real object less than half their life | 0 |
| time to confirm | first followed minus first present | (M−1)·dt |
| position / range error | RMS, per object and per track | small |
| **radial-velocity error** | track Doppler minus true Doppler | ≲ Doppler noise |
| **2-D velocity error** | magnitude of track velocity minus true velocity | small |

Velocity is always reported. A track can sit on exactly the right spot while
its velocity is wrong — and the velocity is what predicts where the object
will be next.

Truth can be given as `CartesianTarget` (a straight-line trajectory, evaluated
at each frame's time), as the polar `Target` snapshots that
`radarbench.simulate_scene` yields (radial velocity only, so the 2-D velocity
error is NaN), or as `TruthPoint(label, x, y, vx, vy)`.

## 11b. One object, one track: group detections first

A radar resolution cell is small, and most objects are bigger: a car fills
several range cells, and a walking person's arms and legs move at different
speeds, so their echo spreads over several Doppler cells (*micro-Doppler*).
After CFAR, one object often gives several detections, and a tracker that gets
them all starts a track for each. On real 77 GHz car-radar data that meant 7–9
tracks per walking person.

`radarbench.cluster_detections` merges them first. It takes the strongest
detection as a seed, gathers every detection within (`range_gap`,
`velocity_gap`, `angle_gap_deg`) of it, replaces the group with one detection,
and repeats. Because groups grow around a seed and never chain from one
detection to the next, a weak object beside a strong one keeps its own
detection.

```python
import radarbench as rb

person = [rb.Detection(10.0, 1.2, 5.0, 30.0, 100.0, 0, 0),     # torso
          rb.Detection(10.3, 2.6, 6.0, 25.0, 40.0, 0, 0),      # swinging arm
          rb.Detection(10.1, -0.3, 5.0, 24.0, 30.0, 0, 0)]     # leg
car = [rb.Detection(25.0, -8.0, -10.0, 35.0, 500.0, 0, 0)]
merged = rb.cluster_detections(person + car)
print(len(merged), "detections:", [(round(d.range, 1), round(d.velocity, 2)) for d in merged])
assert len(merged) == 2
```

**Tell the tracker how uncertain the group really is.** Each detection carries
its own range error (`range_std`), which says how well *one echo* was measured:
a few centimetres for a strong echo. But which part of a body echoes most
changes from frame to frame (torso, then a swinging leg; a car's front, then its
wheels), so a group's centre jumps by much more than that. Told "a few cm", the
tracker treats those jumps as a different object and drops the track.
So `cluster_detections` by default (`uncertainty="spread"`) adds the spread of
the group's own members to its uncertainty, and the tracker expects the jumps.
`uncertainty="member"` (the default before December 2026) keeps the single-echo
value.

On the real recordings (see [RadarBench on real data](validation.md)) grouping
with the defaults takes tracks per walking person from 5.5 to 1.2, keeps the
person tracked in 100 % of frames, and leaves the velocity error at 0.03 m/s;
with `"member"` the person is dropped in about one frame in five. The cost: on
range-Doppler-only maps (CARRADA) the default tracker then keeps more tracks on
unlabelled echoes next to cars. The trade-off is in the gaps: wider gaps give fewer tracks per object
but sometimes swallow a weak object next to a strong one. Cars, longer than the
default 1 m range gap, still get about two tracks; the next section deals with
them.

**Grouping on the ground (`space="xy"`, opt-in).** The default rule measures gaps in range (1 m),
Doppler (2 m/s) and angle (10°). An angle gap is a different distance at every range: 10° is 0.9 m
at 5 m but 8.7 m at 50 m, so a car close by falls apart into several groups while two cars far away
can join. And a 1 m range gap is much shorter than a car. On RadarScenes the default rule splits most
cars into two or more groups. `cluster_detections(dets, space="xy", xy_gap=3.0)` measures the gap on
the ground in metres (plus Doppler). `noise_sigmas=k` widens each pair's gap by k standard deviations
of their own position errors, because two echoes can only be judged as close as they are measured.
On the TI AWR1843 car this lifted coverage from 30 % to 67 %. Numbers for every dataset are in
[RadarBench on real data, section 10](validation/10_tracking.md#round-2-16-december-2026-grouping-and-parity-with-stone-soup-gnn).

## 11c. Parts, ghosts and spurs

Grouping works inside one frame. Three more problems only show up over time, and
the tracker has an optional fix for each. **All three are off by default**, so
existing code behaves exactly as before.

**Parts of one object (merging).** A car's front and rear can each grow their
own track, a few metres apart. But the parts of one rigid object share one
radial velocity and stay a fixed distance apart, while two separate objects
rarely stay that close at the same speed for long. With `merge_range` set, two
confirmed tracks closer than `merge_range` metres whose radial velocities differ
by less than `merge_velocity` m/s for `merge_frames` frames in a row are judged
one object, and the one with the weaker echo is deleted (the strongest echo is
the body; weaker ones are parts or ghosts). `Tracker.merged` lists what was
merged.

**Sidelobes (birth blanking).** A strong echo leaks a little energy into other
range cells *at its own Doppler*: these leaks are called *sidelobes*, and they
move exactly as the strong echo does, so motion tests cannot reject them. What
gives them away is that they share the strong echo's Doppler while being much
weaker. With `sidelobe_db` set, a detection that no track took does not start a
new track when another detection in the same frame, within `sidelobe_velocity`
m/s in Doppler, is more than `sidelobe_db` dB stronger. The cost: a genuinely
weaker object moving at exactly the speed of a much stronger one (a person
beside a car, at the car's speed) is not started while that lasts.

**Spurs (range-rate test).** A real object's range changes at exactly the speed
its Doppler says. An echo that is not an object breaks this: a *spur* (a fixed
interfering tone) sits at one range with a non-zero Doppler, and a limb echo has
a different Doppler from the range motion of its body. With `range_rate_check`
set (a tolerance in m/s), a new track is confirmed only once the slope of its
measured ranges over at least `range_rate_span` seconds agrees with its measured
Doppler. On the real recordings this test never fired, so it is checked in
simulation only.

On real data (CARRADA, TI AWR1843, RadarScenes; settings chosen on three
CARRADA sequences and scored on the others), merging plus blanking with 5-of-6
confirmation gives about one track per object (1.00–1.17; buses and trucks
still 1.6–1.9) and cuts tracks on nothing to 0.04–0.17 per frame on the held-out
CARRADA sequences (from 0.21–0.61) and to 0.33–0.66 per scan on RadarScenes (from
1.8–2.3). The price is coverage: for several pedestrian and cyclist sequences
the tracker follows the object in only 61–71 % of the frames where the detector
sees it. Details, and the failures, in
[RadarBench on real data](validation/10_tracking.md#10-tracking-on-carrada-ti-awr1843-and-radarscenes).
The settings used there are `validation.carrada.ROBUST_TRACKING`.

## 11d. Optional Stone Soup backend

How do you know a tracker's numbers are good, and not just the best this one
tracker can do? Run a second, independently written tracker on exactly the same
detections and compare. RadarBench can do this with
Stone Soup, an open-source tracking framework (Dstl, MIT licence; https://github.com/dstl/Stone-Soup).

Stone Soup is not installed by default. It comes with an *extra*: an optional
group of dependencies that pip installs only when you name it in square brackets.

```bash
pip install "radarbench[stonesoup]"
```

```python
from radarbench.tracking_stonesoup import StoneSoupTracker

trk = StoneSoupTracker(association="gnn", filter="ekf")   # or "jpda", "ukf"
tracks = trk.update(detections, t)   # same call and same track fields as radarbench.Tracker
```

Inside, it wires up Stone Soup's own parts: *GNN* (global nearest neighbour,
section 5: each detection goes to at most one track, picking the best overall
pairing) or *JPDA* (joint probabilistic data association: each track blends
every detection that could be its own, weighted by how likely each one is),
with an *EKF* (extended Kalman filter, section 6) or a *UKF* (unscented Kalman
filter, which pushes a few sample points through the measurement equations
instead of linearising them).

Use it as a **cross-check on the same detections**, not as a replacement. Any
difference between the two trackers then comes from the tracker, never from the
detector. On real data Stone Soup gives **more false tracks** (tracks on no real
object) and **several tracks per car**, because it has neither of RadarBench's
two fixes from section 11c: *extended-object merging* (joining tracks that move
together as one long object, such as the front and rear of a car) and *sidelobe
blanking* (not starting a track from an echo much weaker than another at the
same Doppler, which is usually a leak of that stronger echo). The side-by-side
numbers are in
[RadarBench on real data, section 10](validation/10_tracking.md#10-tracking-on-carrada-ti-awr1843-and-radarscenes).

**The bar for stable is parity with Stone Soup GNN.** Since 16 December 2026 the tracker is judged
against Stone Soup GNN on identical detections, on every held-out dataset and on the final exam:
coverage per class within 0.02 of Stone Soup's (or better), false tracks at most 1.10 × and GOSPA at
most 1.05 × Stone Soup's, tracks per object at most 0.05 more, and velocity bias no more than 0.05 m/s
worse. The absolute bars (90 % coverage, 0.1 false tracks per frame) are still reported. Details in
[RadarBench on real data, section 10](validation/10_tracking.md#the-bar-for-stable-parity-with-stone-soup-gnn-set-16-december-2026-before-the-parity-results).

## 11e. The GNN tracker ported from Stone Soup (the default)

*Credit: `radarbench.tracking_gnn` is adapted from the Stone Soup tracking framework
(https://github.com/dstl/Stone-Soup, version 1.9.1, MIT licence). Its copyright notice is at the top
of the file and in `THIRD_PARTY_LICENSES`.*

The Stone Soup backend of section 11d needs the `stonesoup` package. `GNNTracker` is the same tracker
rewritten with NumPy alone (SciPy, if installed, solves the assignment exactly as Stone Soup does), so
anyone can run it. **It is RadarBench's default tracker**: `bench.run_chain(..., track=True)`, RadarBench
Studio and `radarbench.make_tracker()` use it. Its default settings are exactly the configuration
verified against Stone Soup on the TI recordings (`sigma_a=2`, `range_std=0.1`, `angle_std_deg=1`,
`velocity_std=0.1`, `min_points=5`). These differ from `StoneSoupTracker()`'s own defaults
(`range_std=1.0`, `angle_std_deg=1.5`, `velocity_std=0.3`, `min_points=3`); the equivalence runs
passed explicit settings to both. `make_tracker()` adds `use_angle="auto"`: the tracker decides **once**,
on the first frame with a usable detection, whether to use angle (yes if any detection in that frame has
one), and keeps that choice for the whole run.

```python
import radarbench as rb

trk = rb.make_tracker()                 # the default: rb.GNNTracker(use_angle="auto"), verified settings
old = rb.make_tracker("radarbench")     # RadarBench's own tracker (beta), same as rb.Tracker()
tracks = trk.update(detections, t)      # same call for both
```

To get the old default back: `bench.run_chain(..., track={"tracker": "radarbench", ...})`, Studio
`--b tracker=radarbench` (setting `association=` or `motion=` selects it too) or the "Tracker" box in
the Studio window, or construct `radarbench.Tracker(...)` directly. The validation harnesses
(`carrada.track_quality`, `raw_adc_awr1843.run_chain`, `tracking_scores.*`) keep RadarBench's tracker as
their default, because their frozen settings files describe it; pass `tracker="gnn"` (or
`tracker_factory="gnn"`) there. The GNN tracker needs range: for CW Doppler-only radars use
RadarBench's tracker.

**What it does, from first principles.** It repeats the steps of sections 2-8, in Stone Soup's way:

1. *Predict* every track with a constant-velocity Kalman filter: move it by velocity x time, and grow
   its uncertainty because the object may have accelerated.
2. *Predict the measurement*: bearing, range and range rate (Doppler) that the radar would report.
   These are curved functions of position and velocity, so the *extended* Kalman filter uses their
   local slopes (the Jacobian), found as Stone Soup finds them: by nudging each state component by a
   tiny step and watching the output change.
3. *Gate*: for every track and detection, the Mahalanobis distance (the miss divided by its expected
   spread, section 4). A detection further than `missed_distance` is not a candidate for that track.
4. *Assign* with GNN (global nearest neighbour, section 5): the one-to-one pairing of tracks with
   detections, or with "not seen this frame", whose total distance is smallest. "Not seen" costs
   `missed_distance`, so a track only takes a detection that fits better than missing it would.
5. *Update* each paired track with the Kalman gain (section 6); an unpaired one keeps its prediction.
6. *Manage tracks*: a detection no track took starts a *held* track; it is confirmed after `min_points`
   updates (its first detection counts as one), at any time, and dropped after `init_max_misses` frames
   without one. A confirmed track ends after `max_misses + 1` frames without an update.

Bearings wrap: +179° and −179° are 2° apart. Every angle difference is wrapped into [−180°, 180°),
exactly where Stone Soup wraps it.

**Is it really the same tracker?** Yes, to the last bit on all the data we have: on 21 CARRADA sequences,
3 TI AWR1843 recordings (two groupings each) and the RadarScenes sequences of the parity runs, both
trackers were fed identical detections and compared frame by frame. Every track, every assignment,
every state and every covariance matched exactly (the bar allowed 1e-6), so every score is identical. It
runs 18-37 times faster than Stone Soup. Details in
[RadarBench on real data, section 10](validation/10_tracking.md#a-port-of-stone-soups-gnn-tracker-the-equivalence-bar-set-16-december-2026-before-any-comparison).

**Which tracker should I use?** The GNN tracker (the default) keeps hold of more objects, people
especially, but makes more fake tracks. RadarBench's tracker makes fewer fake tracks and duplicates but
loses more people. On the untouched round-3 CARRADA exam (4 sequences, identical detections):

| tracker | pedestrians covered | cyclists | cars | fake tracks per frame | tracks per car |
|---|---|---|---|---|---|
| GNN (default) | 0.877 | 0.894 | 0.944 | 0.333 | 1.69 |
| RadarBench (`carrada.ROBUST_TRACKING`) | 0.734 | 0.868 | 0.873 | 0.198 | 1.00 |

| you want | use | why |
|---|---|---|
| the most frames covered, especially people | `GNNTracker` (the default) | it confirms after 5 updates at any time, so people and cyclists are covered sooner; on CARRADA held-out pedestrians 0.89 vs 0.66 |
| few false tracks, one track per car | `radarbench.Tracker` (`tracker="radarbench"`, with `carrada.ROBUST_TRACKING`) | merging, sidelobe blanking and M-of-N confirmation cut false tracks to about half of GNN's and give about 1.0-1.2 tracks per car instead of 1.6-2.0 |
| a reference result that others can reproduce with a published framework | `GNNTracker` (or `StoneSoupTracker`) | it is Stone Soup's GNN tracker, so results compare directly with Stone Soup's |
| range-Doppler data with merging, IMM manoeuvre models or JPDA | `radarbench.Tracker` | the port is the GNN + EKF configuration only |

Neither tracker meets the absolute bars on the held-out data (coverage ≥ 0.90 and ≤ 0.1 false tracks
per frame): the GNN tracker misses the false-track bar by 3x or more, RadarBench's tracker misses the
coverage bar for people.

## 11f. Faster than the radar can tell (beta)

A radar reads speed from how far the echo's phase turns between two pulses. It sees only where the phase ends up, like a clock hand
photographed once a minute. Past half a turn, forwards looks like backwards. So there is a limit, set by the wavelength $\lambda$ and the time
$T$ between pulses:

$$v_\text{max} = \frac{\lambda}{4\,T}, \qquad v_\text{read} = v - 2k\,v_\text{max} \quad \text{for some whole number } k$$

With a limit of 8 m/s, a car leaving at 9 m/s reads as one *coming* at 7 m/s. Nothing in that one reading gives it away. But the range does:
a car that leaves gets farther away.

```python
from radarbench.tracking_gnn import GNNTracker

tracker = GNNTracker(v_max=radar.max_velocity)          # for a radar with transmitters in turn, the waveform knows its lower limit
for t, detections in frames:
    for track in tracker.update(detections, t):
        print(track.radial_velocity, track.wraps)       # wraps = 0: as read; 1 or -1: went round once
```

* **A track that is running** knows its speed, so it takes the nearest speed each reading could mean.
* **A new object** gets one trial track for each speed it could have, up to `max_speed` (three times the limit unless you say). Each expects the
  next echo at another range. The one that is right survives. A speed that was not read directly must hold for two more sightings.

| test | without `v_max` | with `v_max` |
|---|---|---|
| 40 simulated objects at 1.1 to 2.8 times the limit: speed right | 0 | **40** |
| 40 slower ones | 40 | 40 |
| false tracks, dense random clutter (two scenes) | 6 and 13 | 10 and 17 |
| real cars above a TI board's 8.1 m/s, against a camera: speed within 1.5 m/s | 1 of 49 | **44 of 49** |

**The angle on the same real cars.** With transmitters in turn, a wrong speed also gives a wrong angle. Camera labels are not good enough to
score it: these cars sit 5 to 7° beside their labels even when slow. So look at one car as it passes the limit, where its angle should not
jump. Looked at once, after the fact, on two cars seen on both sides: with `wrapped_angles=True` the offset stays (−7.1 to −6.2° and −4.4 to
−5.8°); without it, it jumps by 11° (−6.8 to +4.2° and −5.9 to +5.0°).

The real recordings were used while building this, so they show that it works there, not that it is proven.

**The angle wraps as well** when a radar's transmitters take turns. Transmitter $m$ sends $m$ pulses after the first, and the object has moved
a little by then. The processing takes that motion out, using the speed as read. If the speed has wrapped $k$ times, it takes out the wrong
amount, and what is left looks like another direction. But it is not just any amount: for $n$ transmitters it is always

$$\Delta\varphi_m = 2\pi\,\frac{k\,m}{n}$$

whatever the speed. With two transmitters that is exactly half a turn. So there are only $n$ angles an echo can have, and
`PipelineSettings(wrapped_angles=True)` works out all of them. The tracker takes the one that goes with the true speed. With 2 and 3
transmitters, 40 of 40 simulated objects beyond the limit then get the right angle (within 1.5°) and speed; without it, none.

```python
pipe = rb.RadarPipeline(radar, rb.PipelineSettings(wrapped_angles=True))
tracker = GNNTracker(v_max=radar.max_velocity)
```

**Off by default,** because of the extra false tracks, and because it is not part of the tracker ported from Stone Soup.

## 12. Parameter cheat sheet

| parameter | what it means physically | default |
|---|---|---|
| `sigma_a` | how hard targets accelerate, m/s² | 3.0 |
| `range_std`, `angle_std_deg`, `velocity_std` | radar measurement noise (range and velocity: only for detections without their own) | 1.0 m, 1.5°, 0.3 m/s |
| `gate` | d² threshold (99 % of true detections) | 11.34 |
| `confirm_hits`, `confirm_window` | M-of-N confirmation (`confirm_window=None`: M hits at any time, ended only by `tentative_max_misses` misses in a row) | 3, 5 |
| `max_misses` | coasting frames before deletion | 3 |
| `association` | `"gnn"`, `"jpda"` or `"nn"` | `"gnn"` |
| `motion` | `"cv"`, `"ct"`, `"imm"`, `"adaptive"`, a model or an `IMM` | `"cv"` |
| `iterations` | passes of the iterated EKF update (1 = plain EKF) | 10 |
| `iteration_guard` | keep an iterated pass only if it improves the fit (line search), never end worse than the plain EKF (section 10b) | `True` |
| `pd`, `clutter_density` | detection probability, false alarms per m·rad·m/s | 0.9, 1e-3 |
| `merge_range`, `merge_velocity`, `merge_frames` | merge two tracks that stay this close (m), at this speed difference (m/s), for this many frames | off (`None`), 0.5, 5 |
| `sidelobe_db`, `sidelobe_velocity` | don't start a track from an echo this much weaker (dB) than another at the same Doppler (± m/s) | off (`None`), 0.5 |
| `range_rate_check`, `range_rate_span` | confirm only when range slope and Doppler agree within this (m/s), over at least this long (s) | off (`None`), 0.4 |
| `confirmed_first` | pair confirmed tracks with detections before tentative ones | `False` |
| `report_misses` | report a confirmed track only while it has missed at most this many frames in a row | off (`None`) |
| `confirm_score`, `delete_score` | Wald's test on the track score: confirm only once the score reaches this (and M-of-N is met); drop a tentative track below this (13.7 and −2.3 for α = 1e-6, β = 0.1) | off (`None`) |
| `part_range`, `part_db` | an echo within this many metres of a confirmed track and at least this many dB weaker is taken for a part of it (any Doppler; needs angle). Can remove a real person beside a stronger echo: section 8 | off (`None`), 6.0 |

## References

- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to
  Tracking and Navigation*, Wiley, 2001 (EKF and second-order EKF §10.3,
  coordinated turn §11.7, IMM §11.6, NEES/NIS §5.4, PDA/JPDA).
- S. Blackman, R. Popoli, *Design and Analysis of Modern Tracking Systems*,
  Artech House, 1999 (track score, M-of-N, GNN; sequential track confirmation, section 6.2).
- A. Wald, "Sequential tests of statistical hypotheses", Ann. Math. Statist. 16(2), 1945 (the SPRT
  behind `confirm_score` and `delete_score`).
- M. A. Skoglund, G. Hendeby, D. Axehill, "Extended Kalman filter modifications based on an
  optimization view point", Proc. 18th Int. Conf. on Information Fusion, 2015 (the line-search
  iterated EKF behind `iteration_guard`).
- B. M. Bell, F. W. Cathey, "The iterated Kalman filter update as a
  Gauss-Newton method", IEEE TAC 38(2), 1993.
- H. A. P. Blom, Y. Bar-Shalom, "The interacting multiple model algorithm for
  systems with Markovian switching coefficients", IEEE TAC 33(8), 1988.
- T. E. Fortmann, Y. Bar-Shalom, M. Scheffe, "Sonar tracking of multiple
  targets using joint probabilistic data association", IEEE JOE 8(3), 1983.
- R. J. Fitzgerald, "Development of practical PDA logic for multitarget
  tracking by microprocessor", 1985 ("cheap JPDA").
- H. A. P. Blom, E. A. Bloem, "Probabilistic data association avoiding track
  coalescence", IEEE TAC 45(2), 2000.
- D. Schuhmacher, B.-T. Vo, B.-N. Vo, "A consistent metric for performance
  evaluation of multi-object filters", IEEE TSP 56(8), 2008 (OSPA).
- A. S. Rahmathullah, Á. F. García-Fernández, L. Svensson, "Generalized
  optimal sub-pattern assignment metric", FUSION 2017 (GOSPA).
- K. Bernardin, R. Stiefelhagen, "Evaluating multiple object tracking
  performance: the CLEAR MOT metrics", EURASIP JIVP, 2008.
- H. W. Kuhn, "The Hungarian method for the assignment problem", 1955.
