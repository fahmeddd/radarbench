# 13. Per-detection uncertainty: error bars a tracker can trust

## Why this test

Every detection the processing chain makes carries three *error bars*: `range_std`, `velocity_std` and
`angle_std_deg`. An error bar (a 1-sigma uncertainty) is the chain's own answer to "how far off might this
number be?": about two times in three the true value should lie within one error bar, about 19 times in
20 within two. A tracker uses them as its measurement noise `R` (tracking guide, sections 6 and 10b): a
small error bar tells the filter "trust me, follow me closely"; a large one says "average me with what you
expected".

Section 12 found these error bars far too small on real objects. The chain computes them from the
sharpness of one spectral peak and its signal-to-noise ratio (the Cramér–Rao-type value, roughly
resolution ÷ √(2·SNR)): millimetres in range and mm/s in Doppler for a strong echo. That is right for a
single point reflector, and the simulation tests confirm it. But a walking person is not a point: the
echo is the sum of a torso, two arms and two legs, each at a slightly different range and moving at a
different speed, and from one frame to the next a different part is the strongest. The detection's
range and Doppler therefore *wander* by tenths of a metre and tenths of a m/s, and no amount of SNR
removes that. Told the measurement is a thousand times better than it is, a filter is yanked around by
every jump (development NIS about 600 where 3 is honest), and RadarBench's iterated update ran away
when nothing stopped it (15 m held-out, 36 m on the exam).

## The bar (set 17 December 2026, committed before any calibration statistic, floor or new tracker result)

Machine-readable copy: `tests/evidence/detection_uncertainty/bar.json`.

* **Samples.** Exactly section 12's measurement sequences: in each frame of each single-object segment
  of the TI AWR1843 recordings, the strongest detection within ±1 m and ±8° of the camera truth.
* **Normalised error** `z = error ÷ reported error bar`, for range (against the labelled range) and radial
  velocity (against the labelled range rate, on frames where the object moves radially faster than
  0.5 m/s). If the error bars are honest, z behaves like a standard normal number: RMS 1, and about 95 %
  of values between −2 and +2.
* **Pass (held-out recordings, range and velocity each):** RMS of z between 0.7 and 1.5, and between 90 %
  and 99 % of samples within ±2 error bars. Intervals: 95 % cluster bootstrap over objects.
* **The camera truth has its own error** (single-camera depth: tenths of a metre). It is not subtracted,
  so the fitted error bars include some of it and are expected to be somewhat pessimistic; a truth-free
  check (NIS) is reported beside it.
* **Model.** `σ² = σ_point² + σ_floor²`: the existing per-peak value plus a constant floor in metres, m/s
  and degrees. Constants, not fractions of a range bin, because the wander comes from the object's
  physical size and the motion of its parts, which do not depend on the radar's resolution. Each floor
  is fitted on the **tuning** recordings only, as the value that makes the RMS of z exactly 1 there,
  rounded up to two significant figures. No truth, label or object class is used when the chain runs.
  The old error bars stay available as `PipelineSettings(uncertainty_model="crb")`.
* **Tracker guard.** The Tracker's iterated update becomes a *guarded* Gauss–Newton search: a pass is
  kept only if it lowers the update's cost (step halved up to 8 times otherwise), and the plain EKF
  answer is used whenever it is better. Old behaviour: `Tracker(iteration_guard=False)`.
* **Robustness.** With no gate (section 12's harness), the default filter's median position and
  radial-velocity errors at most 2× the FilterPy EKF's, held-out, with the new error bars *and* with the
  old ones. With fixed noise (section 12's comparison B) and in simulation: no harm. With the gate (the
  full Tracker on the held-out TI recordings): coverage not worse beyond interval overlap; CARRADA
  (detections not from the chain, range-Doppler tracks) unchanged.
* **Split.** Section 12's: tuning = its 6 development recordings, decision = its 7 held-out recordings,
  exam = its 7 exam recordings, scored once afterwards. **None of them is fresh**: section 12 ran filters
  on all three and quoted the error-bar medians. The two other labelled recordings on disk have no
  isolated moving object, so there is no fresh exam; the held-out set and the separate check are
  the safeguards.
* **No regressions:** every stable entry's evidence test passes unchanged; if one cannot, stop and report.

## Results: the floors (tuning recordings only; committed in 04d7bbe before any held-out scoring)

Six tuning recordings, 14 objects, 2,097 samples. The old error bars had medians of 2.8 mm, 0.8 mm/s and
0.03°; the errors against the camera had medians of 0.17 m, 0.25 m/s and 1.3° (RMS 0.35 m, 0.80 m/s, 2.15°).
So the old RMS of z was 196 in range, 2,062 in Doppler and 164 in angle. The floor that brings each to 1:

| quantity | fitted | used (rounded up) | tuning RMS of z | within ±2 |
|---|---|---|---|---|
| range | 0.346 m | **0.35 m** | 0.99 | 92.6 % |
| radial velocity | 0.797 m/s | **0.8 m/s** | 1.00 | 97.8 % |
| azimuth | 2.14° | **2.2°** | 0.97 | 95.0 % |

Why a velocity floor as large as 0.8 m/s? Half the Doppler errors are under 0.25 m/s, but a few are metres
per second (an arm's or a wheel's echo, picked instead of the body's) and the truth itself is a slope of
the camera's coarse depth. The RMS rule makes the error bar cover those too.

## Results: held-out recordings (the decision)

Seven recordings, 29 objects, 4,607 samples (4,310 with radial motion). 95 % intervals: cluster bootstrap
over objects. *Chance:* each detection paired with the truth from half a recording away.

| | old error bars | **new error bars** | bar | chance (new) |
|---|---|---|---|---|
| range: RMS of z | 180 [142, 230] | **1.00 [0.82, 1.25]** | 0.7-1.5 | 21 |
| range: within ±2 error bars | 1.8 % | **92.8 % [86.5, 96.4]** | 90-99 % | 12 % |
| radial velocity: RMS of z | 2,406 [1,047, 4,249] | **1.32 [0.84, 1.94]** | 0.7-1.5 | 5.2 |
| radial velocity: within ±2 | 0.3 % | **96.8 % [93.7, 98.5]** | 90-99 % | 28 % |
| azimuth (reported): RMS of z | 112 | 1.19 [0.96, 1.48] | | 11.7 |
| azimuth (reported): within ±2 | 5.7 % | 88.5 % [79.2, 94.2] | | 23 % |

**Passed** for range and velocity. The velocity interval reaches 1.94 (a few objects with large Doppler
outliers carry the RMS); the point value is inside the bar. With each object's own median error removed (what
a tracker sees as noise rather than as an offset) the RMS is 0.79 (range) and 1.22 (velocity).

**Per class (reported, not the bar): one floor does not fit every object.**

| held-out | objects | range RMS of z | velocity RMS of z | range within ±2 |
|---|---|---|---|---|
| people | 7 | 0.55 [0.49, 0.60] | 0.45 [0.42, 0.47] | 100 % |
| cyclists | 9 | 0.89 [0.80, 1.00] | 0.74 [0.65, 0.81] | 97 % |
| cars | 13 | 1.64 [1.48, 1.78] | 2.57 [1.67, 3.51] | 73 % |

A car is bigger than a person and its strongest echo wanders further, so its error bars are too small, and a
person's too large. The chain knows nothing about the class when it runs, so this is the price of one
floor; `cluster_detections(uncertainty="spread")` (the default) widens a group's error bars by its members'
spread, which helps exactly for big objects.

## Results: the tracker

**Ungated** (section 12's harness: each frame's detection forced into the filter). Held-out, 29 objects,
4,199 frames, median with 95 % interval (chance 8.2 m, 2.5-2.7 m/s):

| error bars | filter | position error, m | radial velocity error, m/s | 2-D velocity error, m/s | median NIS (3 = honest) |
|---|---|---|---|---|---|
| old | default before the fix (unguarded) | 15.3 [3.6, 704] | 3.32 [0.49, 3,461] | 51.8 | 75,049 |
| old | **default now (guarded)** | **1.19 [0.97, 1.89]** | **0.286 [0.233, 0.373]** | 3.36 | 449 |
| old | FilterPy EKF | 1.91 [1.30, 3.71] | 0.297 [0.243, 0.405] | 3.12 | 572 |
| new | **default now (guarded)** | **0.385 [0.287, 0.639]** | **0.261 [0.214, 0.353]** | 0.578 | 0.38 |
| new | FilterPy EKF | 0.385 [0.287, 0.634] | 0.262 [0.215, 0.355] | 0.581 | 0.39 |
| | raw detections | 0.414 [0.314, 0.659] | 0.283 [0.232, 0.369] | | |

Bar (at most 2× the FilterPy EKF): **met** with the old error bars (0.62× in position) and the new ones
(1.00×). With the new error bars every filter beats the raw detections and they tie, as section 12's
fixed-noise comparison B found. The NIS of 0.4 says the new error bars are pessimistic for these
mostly-people samples (the per-class table above). With fixed noise (comparison B) the guarded default gives
0.382 m, 0.270 m/s and 0.591 m/s, inside section 12's intervals; in simulation (100 runs) its NEES and NIS stay
inside the 95 % bounds in 96 % and 93 % of steps, as before. **Exam** (7 recordings, 26 objects, scored once):
calibration range RMS 1.07 [0.94, 1.21], 92.1 % within ±2; velocity 0.92 [0.74, 1.16], 95.4 % (passed);
ungated, old error bars: unguarded 35.9 m, guarded 1.80 m [1.11, 2.47], FilterPy EKF 3.79 m; new error bars: guarded
0.431 m, FilterPy EKF 0.430 m, raw detections 0.488 m.

**Gated** (the full RadarBench Tracker: `raw_adc_awr1843.ROBUST_TRACKER`, default grouping, the seven
held-out recordings). Old = old error bars without the guard; new = today's defaults. Coverage = share of
the frames where the detector saw the labelled object in which a confirmed track was on it (1 s block
intervals); off-object = confirmed tracks more than 2 m from every labelled object, per frame (other real
things that are not labelled count here too). Velocity: median tracked radial velocity minus the camera's.

| recording | coverage old → new | off-object per frame old → new | velocity error, m/s, new | chance (new) |
|---|---|---|---|---|
| bm1s007 (cyclist) | 0.17 [0.02, 0.34] → 0.21 [0.03, 0.41] | 1.39 → 2.79 | −0.22 [−0.50, −0.13] | 0.01 |
| mlms001 | 0.996 → 0.992 [0.98, 1.00] | 2.73 → 5.67 | +0.02 [−0.02, 0.07] | 0.28 |
| pbms004 | 0.94 → 0.96 | 1.33 → 3.63 | −0.11 [−0.22, −0.02] | 0.26 |
| mlms000 | 0.99 → 1.00 | 3.16 → 6.08 | −0.03 [−0.07, 0.02] | 0.12 |
| pcms001 | 0.998 → 0.999 | 3.07 → 6.63 | +0.01 [−0.04, 0.08] | 0.32 |
| cm1s014 (car) | 0.94 → 0.96 | 3.16 → 5.90 | −0.48 [−1.05, −0.02] | 0.04 |
| cm1s000 (car) | 0.56 → 0.65 | 2.49 → 6.08 | +0.26 [−0.43, 2.91] | 0.00 |

Coverage bar (not worse beyond interval overlap): **met** on all seven; it rises on five. So the question
section 12 left open is answered: with the old error bars the gate *did* reject some of an object's
detections (most visibly on the cars and the cyclist). **The cost: about twice as many confirmed tracks away
from every labelled object** (non-overlapping intervals on all seven). With realistic error bars the gate
is wider in metres, so clutter and sidelobe echoes join or start tracks more easily, and the confirmation
settings were chosen with the old, over-tight error bars. Re-tuning them is not part of this fix (it needs its
own bar). The GNN tracker (the default) on the same recordings, with its TI comparison settings: coverage
0.07-0.82 → 0.80-1.00, off-object tracks 3.6-6.9 → 9.8-15.4 per frame, and its chance level rises with the
extra tracks (bm1s007: 0.59). **CARRADA**: its detections are cut from the dataset's maps (fixed error bars)
and its tracks are range-Doppler only (no iterated update), so nothing changes; the stored CARRADA scores of
the GNN port and the RadarBench tracker reproduce exactly.

All numbers: `tests/evidence/detection_uncertainty/results.json`; harness `radarbench.validation.detection_uncertainty`
(`samples`, `calibration`, `by_class`, `tuned_floors`, `passes`), `filters_real.collect` with
`pipeline_detections(seq, settings=PipelineSettings())` and the filter `radarbench_ekf_guarded`, and
`tracking_scores.ti_scores(rec, dict(ROBUST_TRACKER, iteration_guard=True), settings=PipelineSettings())`.
Evidence test:
`tests/test_validation_detection_uncertainty.py`.

## Reproducing the older sections

Sections 10, 11 and 12 were measured with the old error bars and the unguarded Tracker. Their harnesses now
say so explicitly, so their numbers reproduce: `filters_real.pipeline_detections` and
`tracking_scores.ti_scores` default to `PipelineSettings(uncertainty_model="crb")`, the scoring functions of
`tracking_scores` build RadarBench's Tracker with `RECORD_TRACKER` (`iteration_guard=False`) under the given
settings, and section 12's `radarbench_ekf` is the unguarded filter. Pass `PipelineSettings()`,
`iteration_guard=True` (and `radarbench_ekf_guarded`) for today's chain.

**What the guard alone does to those records** (old error bars, everything else equal; re-run on 17 Dec): the
gate keeps tracks close to their detections, so it rarely matters, but at a track's start (cross-range speed
unknown to ±15 m/s) a full Gauss–Newton step can overshoot, and there the guard damps it. RadarScenes car
coverage 0.684 → 0.686 (held-out), 0.830 → 0.829 (tuning), 0.669 → 0.665 (tuning, ground-plane grouping); the
confirmation study's false tracks per scan move by up to 0.02; on TI the car recording cms1000 loses coverage
(0.297 → 0.277 with the default grouping, 0.670 → 0.652 on the ground plane), the round-3 candidate's
duplicate tracks on the cyclist bms1000 drop below Stone Soup's + 0.05 (that parity failure goes away), and the
pedestrian's coverage interval widens slightly (lower end 0.973 → 0.964, same point value); elsewhere nothing
changes at three decimals. With today's error bars, on the TI
cyclist RadarBench's tracker covers 0.91 (1.21 tracks per object, against the record's limit of 1.2) and Stone
Soup GNN 0.98 instead of 0.34: Stone Soup's poor TI record was mostly its gate choking on the old error bars.

## Failures, honestly

- **No fresh exam.** All three sets were seen in section 12; the floors were fitted on the tuning set only and
  the decision was taken on held-out, but the exam is a seen set.
- **The camera's own error is inside the floors** (as the bar said), so the error bars are pessimistic for the
  radar alone: held-out NIS 0.4 where 3 is honest.
- **One floor for every object**: people over-covered (RMS 0.45-0.55), cars under-covered (1.6-2.6).
- **Velocity interval**: the held-out velocity RMS interval reaches 1.94, above the bar's 1.5 (the point value
  1.32 passes).
- **More false tracks** with realistic error bars in both trackers on TI (about 2× for RadarBench's, 2.5-3× for
  the GNN); coverage goes up. Not yet re-tuned.
- **Angle**: reported only (RMS 1.19, 88.5 % within ±2 on held-out); the RadarBench tracker still ignores a
  detection's own angle error bar and uses its `angle_std_deg`; the GNN uses it.
- **After the held-out scoring**, the guard's line search was given a rounding slack (a pass may leave the cost
  unchanged to 1e-10 relative) so that well-behaved updates are bit-identical to the unguarded ones; the
  held-out ungated comparison was re-run with it (old error bars: 1.206 → 1.205 m, and its interval and chance
  level shifted slightly too: lower end 0.921 → 0.916, chance 8.41 → 8.39 m).
- **How often the guard acts, and a fix after the separate check (18 Dec 2026).** In normal gated use (RadarBench's
  tracker, today's defaults, pbms004: 6,022 iterated updates) the guard damps or refuses a step in 19.9 % of
  updates, mostly on young tracks: 29 % of updates in a track's first 5 hits, 11 % after 10 hits (72 % of its
  actions fall in the first 10 hits). In those cases the damped passes could stall, or the line search give up
  after 8 halvings, above where the full passes would have gone: in 1.9 % of all updates the guarded state
  ended with a higher cost than the unguarded one (0.28 % by more than 1e-9 relative). Fixed: whenever the
  guard acts, the unguarded passes are computed too, and the lowest-cost answer of the guarded passes, the
  unguarded passes and the plain EKF is kept (now 0 % worse; the unguarded answer wins in 1.9 % of updates).
  When the plain EKF wins, its own gain and linearisation point are used for the covariance. Re-run with the
  fix: ungated held-out, old error bars 1.205 → **1.186 m** [0.970, 1.893] (chance 8.60 m; 2-D velocity 3.03 →
  3.36 m/s), exam 1.60 → **1.80 m** [1.11, 2.47]; new error bars and comparison B unchanged; gated pbms004
  coverage 0.964 → 0.963 [0.910, 0.994], off-object tracks 3.66 → 3.63 per frame, GOSPA 4.62 → 4.60; cm1s000
  unchanged. The tables above show the re-run values.
- **Detections without an error bar** (`None`: a quantity the radar did not measure, such as range on a CW
  radar or angle with one channel, or a peak that could not be interpolated) get no floor: the pipeline has
  nothing to widen, and the tracker then uses its own `range_std` / `velocity_std`, which the user sets for
  their radar. The floor is not added inside the trackers because detections from other sources (CARRADA's
  maps, RadarScenes, CSV files) also arrive without error bars or with their own, and their records would
  change. On the TI samples above every detection had all three.
- **CARRADA cannot calibrate this** (its annotations come from the radar itself).
