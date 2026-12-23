# 3. A moving car: RadarScenes, 77 GHz automotive radar

## The dataset

Four 77 GHz radars at the front corners of a test car, about 4 h of driving with
every detection labelled by hand. Labels are the static environment or one of
11 kinds of road user. The car's speed `vx` and turn rate `yaw_rate` come from
its odometry. Each detection has a range, an azimuth, an RCS (radar cross
section, how strongly it reflects) and a radial velocity, both raw and with the
car's own motion removed by the dataset authors. Three sequences were used:
`sequence_1` (87 s), `sequence_10` (214 s) and `sequence_100` (133 s), with
23,330 scans and 2.95 million detections in total.

* Licence: **CC BY-NC-SA 4.0** (non-commercial). Download: Zenodo record 4559821,
  <https://zenodo.org/records/4559821>, or <https://radar-scenes.com>. Put the
  unpacked `RadarScenes` folder under `$RADARBENCH_DATA_DIR/radarscenes/`.
* Cite: O. Schumann, M. Hahn, N. Scheiner, F. Weishaupt, J. F. Tilly, J. Dickmann
  and C. Wöhler, "RadarScenes: A Real-World Radar Point Cloud Data Set for
  Automotive Applications", 24th International Conference on Information Fusion
  (FUSION), 2021.

## Frames and signs

| | RadarScenes | RadarBench (`radarbench.egomotion`) |
|---|---|---|
| frame | car: x forward, y left, origin at the rear axle; each sensor: x along its boresight, y to its left | radar: x right, y boresight, z up |
| angle | `azimuth_sc`, radians, counter-clockwise (to the left) from boresight | `angle_deg`, degrees, positive towards +x (right): **`angle_deg = -degrees(azimuth_sc)`** |
| Doppler | `vr`, m/s, positive = moving away | `velocity`, m/s, positive = moving away (same) |
| mounting | `sensors.json`: x, y, yaw of each radar | |

**Truth at the radar.** The odometry is measured at the rear axle. A point at
`r = (x, y)` on a body moving at `v` and turning at `ω` moves at
`v + ω × r = (vx − ω y, ω x)`. That velocity is rotated by the sensor's −yaw
into the sensor frame, then reordered into RadarBench's (x right, y boresight).

**Checking the convention against the dataset itself.** The authors'
compensated velocity implies an ego velocity in every scan
(`vr − vr_compensated = −v · u`). A least-squares fit of that matches our
odometry transform to a median of **0.3–2.5 mm/s**, with RMS 1.6–6.1 mm/s, in
all three sequences. So frames, signs and mounting are right.

## Ego velocity: the radar measuring its own motion

Every stationary object appears to move at `−v_ego · u` (`u` = its line of
sight), so the radar's own velocity can be fitted from the detections. Three
ways are compared, all with Doppler std 0.1 m/s and angle std 1°:

1. **Per scan.** `estimate_ego_velocity(detections, dims=2)`: one scan of one
   radar, RANSAC (keeps the stationary majority, rejects movers) followed by
   weighted least squares.
2. **Tracked.** One `EgoVelocityTracker` per radar. A small Kalman filter
   predicts the next velocity (a car cannot change speed by 3 m/s in 74 ms),
   gives that prediction to RANSAC as a prior, and rejects scan estimates that
   jump too far.
3. **Multi-sensor.** `estimate_ego_motion` fits the *vehicle's* velocity and
   yaw rate from the scans of all four radars at once (Kellner et al. 2014).
   Each radar fires every ~74 ms and they are not synchronised, so scans within
   60 ms of each other are grouped. That gives all four radars in 97 % of
   groups. A joint tracker over these groups is also run. Its numbers are
   within a few mm/s of the plain multi-sensor ones, so they are not repeated
   below.

The truth is the odometry, moved to each radar (modes 1–2) or taken at the rear
axle (mode 3; vehicle frame x right, y forward, so RadarScenes' (vx, 0) becomes
(0, vx); mounts become `SensorMount(x = −y_rs, y = x_rs, yaw)`).

**A timing offset in the data.** The speed error is proportional to the car's
acceleration (correlation −0.97 in `sequence_10`, slope −0.12 s). The radar
speeds match the odometry best **120 ms earlier**, and the same lag is best in
all three sequences. The dataset's own compensation uses the odometry as
recorded, so it carries the same offset. Results are given as recorded (lag 0)
and with the 120 ms shift (`odometry_lag_s=-0.12`). The shift was found on these
same data, so those numbers are slightly optimistic.

Speed error = |v_est| − |v_true| in m/s. Columns are median |e| and RMS (lag 0 →
lag −120 ms), the share of outputs off by more than 0.5 m/s, and the
**normalised-error RMS**: each velocity component's error divided by the
estimator's own stated standard deviation. If the stated uncertainty is honest,
that RMS is 1.

| sequence | method | outputs | median \|e\| | RMS | > 0.5 m/s | normalised RMS (x, y[, yaw]) at −120 ms |
|---|---|---|---|---|---|---|
| sequence_1 (city, ≤ 12.6 m/s) | per scan | 4,312 / 4,658 | 0.038 → 0.016 | 0.148 → 0.134 | 0.12 % | 1.6, 3.4 |
| | tracked, scans with a measurement | 4,310 | 0.038 → 0.016 | 0.078 → **0.030** | 0 % | 1.5, 2.3 |
| | tracked, every scan incl. coasting | 4,657 | 0.042 → 0.018 | 0.263 → 0.249 | 3.2 % | 1.5, 2.3 |
| | multi-sensor (rear axle) | 1,171 / 1,174 groups | 0.028 → **0.009** | 0.068 → **0.017** | 0 % | 1.5, 2.1, 1.3 |
| sequence_10 (≤ 13.9 m/s) | per scan | 11,533 / 11,533 | 0.047 → 0.017 | 0.118 → 0.034 | 0.01 % | 1.4, 2.8 |
| | tracked | 11,533 | 0.047 → 0.017 | 0.118 → 0.032 | 0 % | 1.4, 2.8 |
| | multi-sensor | 2,903 / 2,904 | 0.042 → 0.016 | 0.117 → 0.027 | 0 % | 1.9, 3.2, 1.5 |
| sequence_100 (slow, ≤ 3.6 m/s) | per scan | 7,139 / 7,139 | 0.010 → 0.009 | 0.150 → 0.148 | 0.17 % | 1.8, 6.3 |
| | tracked | 7,139 | 0.010 → 0.009 | 0.053 → 0.047 | 0.01 % | 1.5, 2.4 |
| | multi-sensor | 1,800 / 1,803 | 0.018 → 0.014 | 0.052 → 0.046 | 0 % | 0.7, 5.2, 0.7 |

Per-scan outputs exist only for scans the estimator flags `ok`. In `sequence_1`, 183 scans had
fewer than 4 detections and 157 were flagged `too_few_points` or `poor_geometry`.
The worst flagged scan was 163 m/s off, so always check the flag.

Yaw rate from the multi-sensor fit: median error 0.005–0.009 rad/s (0.3–0.5
deg/s), RMS 0.009–0.019 rad/s.

In plain words: typical scans are within 1–2 cm/s of the odometry, about
0.1–0.3 % of the speed. Combining the four radars removes every failure
larger than 0.5 m/s. The tracker removes all but one of them while it has
measurements (one 0.68 m/s error in `sequence_100`, where the scan itself was
wrong by the same amount).

**The single-scan failures, and what fixes them:**

| case | per scan | tracked | multi-sensor |
|---|---|---|---|
| `sequence_1`, right-front radar, last 4 s: a passing vehicle makes up 67–95 % of the detections, so RANSAC fits *its* motion | 5 of 19 scans off by up to 4.2 m/s, still flagged `ok` | max 0.10 m/s (3 scans rejected as jumps) | max 0.04 m/s |
| `sequence_100`, car standing still, stationary objects only within a 9–12° wedge | 6 scans 1.5–1.6 m/s off sideways, flagged `ok` | max 0.27 m/s | max 0.07 m/s |
| `sequence_100` scans 2734 and 2738: ~40 % moving detections | 5.2–5.3 m/s off (2742–2750 similar) | 0.013 m/s | 0.012 m/s |

**Where it still does badly.**

* **A single scan from one radar cannot be trusted on its own.** The two
  failure types above remain in per-scan mode. From one scan they are
  undecidable, and the per-scan quality flag does not catch them.
* **Coasting.** When a radar has no usable scans for a while (`sequence_1`:
  345 scans with fewer than 4 detections), the per-radar tracker keeps predicting
  constant velocity. If the car speeds up or slows down meanwhile, the error
  grows to 2 m/s, which is the 3.2 % in the table. The tracker labels these
  outputs `coast`, so they can be ignored, but a user who does not check will be
  misled.
* **A crash with one radar.** `estimate_ego_motion` raised a numerical error
  (singular matrix) whenever a group held only one radar's scan. With one radar,
  the yaw rate cannot be measured. With 20 ms grouping that hit 186 of 2,326
  groups in `sequence_1`; with 60 ms grouping, 1 group per sequence. These are
  counted as failures above, and a fix is in progress.
* **The stated uncertainty is still too small** along the boresight / forward
  axis: normalised RMS 2–3, and 5–6 for the slow `sequence_100`, against an
  ideal of 1. The sideways component and the yaw rate are close to honest
  (0.7–1.9). The robust residual scaling helped a lot (`sequence_10` per scan:
  3.8 / 7.4 before the 120 ms fix). Some of the remaining excess comes from
  sources the model does not include: the scans of one group are up to 55 ms
  apart while the car accelerates, the odometry itself has errors, and the lag
  estimate is approximate.
These findings went to the ego-motion module's maintainers.

## Stationary or moving? (per detection)

With each `ok` scan's ego estimate, `classify_stationary` tests every detection
(99 % chi-square gate). That is 2.95 million detections in total:

| agreement with | sequence_1 | sequence_10 | sequence_100 |
|---|---|---|---|
| dataset's own compensated Doppler (\|v_comp\| < 0.5 m/s = stationary) | 99.0 % | 99.2 % | 96.8 % |
| dataset's hand labels (static environment vs the 11 moving classes) | 91.3 % | 93.1 % | 91.0 % |
| *for reference: dataset's compensated Doppler vs its own labels* | *92.0 %* | *93.5 %* | *93.1 %* |

Against the hand labels, RadarBench's test is as good as the dataset's own
compensation. Precision for "stationary" is 99.1–99.6 %. The 7–9 % disagreement
is in the data. About 6–8 % of detections labelled *static* have a compensated
Doppler above 0.5 m/s: 4–6 % near boresight, rising to 16–25 % beyond ±60°
azimuth. Large angle errors at the edge of the field of view, multipath ghosts,
swaying vegetation, or label noise could cause that; we cannot tell which.

## Classifying road users from the point cloud

* **Clusters.** The points of one labelled object (its `track_id`), seen by any
  of the four radars within 0.5 s, form one cluster. The clusters come from the
  labels ("oracle clustering"), so this scores the *classifier* alone. A real
  system must also cluster correctly.
* **Features** (12 per cluster, `radarscenes.FEATURE_NAMES`): number of points,
  mean range, mean and max |ground radial velocity|, velocity spread and std,
  RCS mean/max/std, extent along and across the cluster's main axis, and
  largest point-to-point distance. Ground radial velocity uses the dataset's
  compensated Doppler.
* **Classes.** The five main classes of the RadarScenes paper: car, large
  vehicle (truck, bus, train, large vehicle), two-wheeler (bicycle, motorbike),
  pedestrian, pedestrian group.
* **Classifier.** RadarBench's softmax regression with class-balanced training.
* **Split.** 5-fold cross-validation grouped by object (no object in both
  training and test), over all three sequences. That gives 5,022 clusters of
  448 objects: 366 cars, 27 large vehicles, 10 two-wheelers, 31 pedestrians and
  14 pedestrian groups.

| true \ predicted | car | large vehicle | two-wheeler | pedestrian | ped. group | recall | precision |
|---|---|---|---|---|---|---|---|
| **pedestrian** | 3 | 0 | 9 | 256 | 53 | 0.80 | 0.63 |
| **pedestrian group** | 4 | 0 | 8 | 51 | 145 | 0.70 | 0.32 |
| **two-wheeler** | 9 | 0 | 46 | 11 | 7 | 0.63 | 0.11 |
| **car** | 2917 | 430 | 334 | 84 | 239 | 0.73 | 0.97 |
| **large vehicle** | 63 | 336 | 7 | 4 | 6 | 0.81 | 0.44 |

Balanced accuracy is **0.732**; chance is 0.20. "Always car" gets 80 % plain
accuracy and 0.20 balanced accuracy. The classifier's own plain accuracy is
74 %, *below* "always car": it finds the rare classes at the price of many cars
mislabelled. With 0.25 s windows the scores are about
the same (0.716).

**Across sequences** (train on some sequences, test on others) the picture
depends on which classes the training data contain:

* **Train `sequence_10`, test `sequence_1` + `sequence_100`.** The test set has
  no pedestrian groups. Recall is car 0.65, large vehicle 0.74, two-wheeler
  1.00 (26 clusters, all of one object), pedestrian 0.94 (33 clusters). Balanced accuracy is
  0.83, but precision for the rare classes is 0.06–0.13, because 4,000 cars
  produce many false "pedestrian" and "two-wheeler" answers.
* **Train `sequence_1` + `sequence_100`, test `sequence_10`.** Training holds
  three pedestrians, one two-wheeler and no pedestrian groups, so groups are
  never recognised (recall 0). Balanced accuracy is 0.54.

**Where it does badly.** Precision for the rare classes: two-wheeler 0.11,
pedestrian group 0.32, large vehicle 0.44. When cars outnumber everything else
50 to 1, even a small false-alarm rate per car swamps the rare classes. Telling
a pedestrian from a group of pedestrians is also hard from a sparse point
cloud. Three sequences hold only 10 two-wheelers and 14 groups, so the numbers
for those classes are uncertain (a few objects decide them). The full dataset
has 158 sequences.
