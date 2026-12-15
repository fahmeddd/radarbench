# RadarBench on real data

A simulator can only test whether the code does what *we think* radar physics
does. Real recordings test it against what the world actually does: real
noise, real clutter, real people, birds and cars. This page runs RadarBench on
three public datasets and reports the numbers, including the places where
RadarBench does badly.

No data ship with RadarBench, and none ever will: the datasets have their own
licences, so you download them yourself (instructions below). The code lives in
`radarbench.validation`, and `tests/test_validation_real.py` repeats the main
checks on smaller slices. Those tests are skipped when the data are missing.

```text
$RADARBENCH_DATA_DIR/
  kth_saab/data_SAAB_SIRS_77GHz_FMCW.mat
  glasgow848/x/1 December 2017 Dataset/ ... 7 March 2019 West Cumbria Dataset/
  radarscenes/RadarScenes/data/sensors.json, sequence_1/, sequence_10/, ...
```

```bash
export RADARBENCH_DATA_DIR=/path/to/your/data
python -m pytest -q tests/test_validation_real.py
```

Some words used below:

* **Radial velocity / Doppler.** Only motion *along the line of sight* changes
  the echo's phase from one chirp to the next. That phase change is the
  Doppler shift, and it gives the radial velocity. In RadarBench, positive
  means moving away.
* **Bias, RMS, percentiles.** For an error `e = measured - truth`: the bias is
  the mean of `e` (a systematic offset), RMS is `sqrt(mean(e^2))` (the typical
  size, dominated by the worst cases), and "p50 |e|" / "p95 |e|" mean half / 95 %
  of the errors are smaller than this.
* **Precision and recall.** For one class, say "person": recall is the share of
  the real people that were called "person". Precision is the share of the
  "person" answers that really were people. A **confusion matrix** counts every
  (true, predicted) pair: rows are the truth, columns the answer.
* **Balanced accuracy** is the mean of the recalls. Guessing scores 1 / (number
  of classes) on it however unbalanced the classes are. Plain accuracy can look
  great just by always answering the most common class.
* **Leakage.** If pieces of the same recording (the same person on the same
  day, the same car) are in both the training and the test set, the classifier
  can recognise the *recording* instead of the *class*, and the scores come out
  too good. Every split on this page keeps whole recordings, people or objects
  on one side only.

---

## 1. People, birds and small multirotor aircraft: KTH/SAAB 77 GHz FMCW

### The dataset

A 77 GHz FMCW radar (160 MHz sweep, so about 0.94 m range cells) with a
mechanically scanned antenna (18° sector, 10 scans per second, 17 kHz chirp
rate) recorded:

| class here | dataset labels | recordings | segments |
|---|---|---|---|
| person | `human_walk`, `human_run` | 11 | 6,028 |
| bird | seagull, black-headed gull, heron, pigeon, raven, mixed gulls | 56 | 7,792 |
| small multirotor | `D1` … `D6` (six aircraft types) | 44 | 58,768 |
| corner reflector | `CR` (a metal reference target) | 19 | 3,280 |

Each time the beam passes the object, the recording keeps one **segment**:
the complex echo in 5 neighbouring range cells for 256 consecutive chirps
(15 ms). The object is in the centre cell.

* Licence: CC BY 4.0. Download: Zenodo record 5511912,
  <https://zenodo.org/records/5511912>, file `data_SAAB_SIRS_77GHz_FMCW.mat` (1.5 GB).
  Save it as `$RADARBENCH_DATA_DIR/kth_saab/data_SAAB_SIRS_77GHz_FMCW.mat`.
* Cite: A. Karlsson, M. Jansson and M. Hämäläinen, "Model-Aided Drone
  Classification Using Convolutional Neural Networks", 2022 IEEE Radar
  Conference; and the dataset, A. Karlsson, *Radar measurements on drones, birds
  and humans with a 77GHz FMCW sensor*, Zenodo, 2021, doi:10.5281/zenodo.5511912.

### What one segment can and cannot show

256 chirps at 17 kHz give a velocity resolution of `λ / (2 N T)` = **0.13 m/s**
and an unambiguous span of `± λ / (4T)` = **±16.5 m/s**. Faster parts, such as
rotor blade tips at tens of m/s, wrap around (alias) and smear across the whole
velocity axis. That smear is itself a fingerprint. 15 ms is much shorter than a
wing beat (100–300 ms) or a stride (about 1 s), so one segment cannot show wing
or limb *rhythm*. Averaging 10 consecutive segments of one object (1 s of scans)
gives the classifier more to work with. Both results are reported below.

### Velocity (Doppler) vs truth

The dataset contains no velocity truth, so two independent references are used:

1. **The fixed corner reflector does not move.** Its truth is 0 m/s.
   (Three of its 19 recordings have the reflector *moving*: their range
   changes by about 100 m at about 7 m/s. Only segments whose range history
   says "not moving" are scored against 0 m/s.)
2. **Range rate.** The range of each segment changes over time. A
   straight-line fit of range vs time over ±0.6 s gives the radial velocity.
   It is coarse, because the range is quantised to the 0.94 m cell, so treat it
   as good to a few tenths of a m/s.

**Sign.** These recordings use the opposite phase convention to RadarBench. With
`sign = -1` (found automatically by `kth_saab.doppler_sign`), the Doppler and the
range rate agree in sign on **99.1 %** of 31,824 segments where the object
clearly moves (|range rate| > 1 m/s).

Body velocity is the peak of a 1024-point FFT over the 256 chirps of the centre
cell, refined by parabolic interpolation. Errors are in m/s:

| object | truth | n | bias | RMS | p50 \|e\| | p90 \|e\| |
|---|---|---|---|---|---|---|
| person | range rate | 5,957 | −0.009 | 0.35 | 0.21 | 0.51 |
| bird | range rate | 5,631 | −0.010 | 0.85 | 0.36 | 1.16 |
| small multirotor | range rate | 57,898 | −0.034 | 0.63 | 0.12 | 0.50 |
| corner reflector (fixed) | 0 m/s | 2,732 | −0.003 | 0.026 | 0.006 | 0.016 |

On the fixed reflector the Doppler is unbiased to 3 mm/s, about 1/50 of a
velocity bin. For moving objects most of the error comes from the coarse
range-rate "truth". Two cases are worse:

* **Birds** speed up, slow down and turn within the ±0.6 s fit window, which
  the straight-line fit cannot follow.
* **Rotor aircraft.** Sometimes the strongest spectral peak is a blade flash,
  not the body. The RMS (0.63) is much larger than the median (0.12) because
  of these outliers.

### Classification

* **Features.** RadarBench's 11 micro-Doppler features
  (`radarbench.microdoppler.FEATURE_NAMES`) of a spectrogram with 64-chirp
  windows (3.8 ms, 0.52 m/s bins).
* **Classifier.** `radarbench.ml.train_numpy_classifier` (softmax regression),
  with training folds class-balanced by resampling.
* **Split.** 5-fold cross-validation **grouped by recording**: no recording is
  ever in both the training and the test fold.

**Per segment (15 ms each), 75,868 segments:**

| true \ predicted | person | bird | multirotor | corner refl. | recall | precision |
|---|---|---|---|---|---|---|
| **person** | 5064 | 452 | 301 | 211 | 0.84 | 0.60 |
| **bird** | 1041 | 6096 | 427 | 228 | 0.78 | 0.49 |
| **multirotor** | 2294 | 5968 | 49817 | 689 | 0.85 | 0.98 |
| **corner refl.** | 82 | 18 | 89 | 3091 | 0.94 | 0.73 |

Balanced accuracy is **0.853**; chance is 0.25. "Always multirotor", the most
common class, gets 77 % plain accuracy but only 0.25 balanced accuracy. A
majority vote over each recording's segments gets 11/11 people, 53/56 birds,
36/44 multirotor and 19/19 reflector recordings right.

**Per 1 s of scans (10 consecutive segments; features averaged, plus their
spread):**

| true \ predicted | person | bird | multirotor | corner refl. | recall | precision |
|---|---|---|---|---|---|---|
| **person** | 572 | 8 | 12 | 1 | 0.96 | 0.91 |
| **bird** | 15 | 532 | 6 | 1 | 0.96 | 0.74 |
| **multirotor** | 45 | 173 | 5515 | 48 | 0.95 | 1.00 |
| **corner refl.** | 0 | 5 | 5 | 302 | 0.97 | 0.86 |

Balanced accuracy is **0.962**.

**Where it does badly.**

* **Birds are the weak spot.** Their precision is only 0.49 per segment and
  0.74 per second. Most wrong "bird" answers are multirotor segments whose
  short window happens to show no blade flash. This is the hard, interesting
  confusion, and a reason never to trust a single 15 ms look.
* **The Gaussian naive-Bayes classifier** (`kind="bayes"`) does much worse
  here: balanced accuracy 0.70 per segment, and it calls 54 % of multirotor
  segments "person". Its assumption that features are independent clearly
  fails on these correlated features.
* **The dataset's own split is leaky.** Its train/validation/test flag is set
  per segment, so all 130 recordings have segments in more than one split.
  Using that split gives nearly the same scores (balanced accuracy 0.857), so
  these 11 physical features do not memorise recordings much. A large network
  might, so use a split grouped by recording.

---

## 2. Everyday human activities: University of Glasgow, 5.8 GHz FMCW

### The dataset

A 5.8 GHz FMCW radar (400 MHz sweep, 1 ms chirps, 128 complex samples per
chirp, so 1000 chirps per second, with Yagi antennas) watched volunteers (106
person-sessions over seven campaigns) in a lab, a common room, three care-home rooms and a community centre. Each person
did six activities one at a time: **walking** back and forth, **sitting down**,
**standing up**, **picking up** an object, **drinking**, and (in the lab only)
a simulated forward **fall** onto a mattress. There are seven sub-datasets
(collection campaigns). Each take is a `.dat` text file. Its first four lines
are the carrier (Hz), chirp length (ms), samples per chirp and bandwidth (Hz),
confirmed as 5.8 GHz, 1 ms, 128 and 400 MHz. After that come the raw ADC
samples `I+Qi`, chirp after chirp, as unsigned counts around 2048, so the mean
is removed first. File names are `KPxxAyyRz`: activity K (= yy), person xx,
repeat z.

* Licence: CC BY 4.0. Download: <https://researchdata.gla.ac.uk/848/>
  (doi:10.5525/gla.researchdata.848). Unpack the zip into
  `$RADARBENCH_DATA_DIR/glasgow848/x/` so the seven sub-dataset folders sit there.
* Cite: F. Fioranelli, S. A. Shah, H. Li, A. Shrestha, S. Yang and J. Le Kernec,
  *Radar signatures of human activities*, University of Glasgow, 2019,
  doi:10.5525/gla.researchdata.848. Its readme names no paper. The repository
  record links the paper "Benchmarking radar preprocessing techniques and
  transfer learning models for FMCW-based human activity recognition".
* Data housekeeping: 1,754 `.dat` files, of which 1,749 are used. Skipped: 2 files that
  are byte-identical copies (`4P64A04R3 - Copy.dat`, `4P30A04R3 (2).dat`), and
  3 whose leading activity digit disagrees with their `Ayy` field, so their
  label is unknown (`3P03A02R1`, `2P34A03R1`, `6P01A05R3`). Person numbers
  restart in each sub-dataset, so a person is identified as (sub-dataset,
  number).

### From samples to micro-Doppler

1. **Range FFT.** An FFT over the 128 samples of a chirp splits the echo by
   distance (0.375 m bins). People were 1.5–15 m away, which is bins 4–40.
2. **Remove what does not move.** Each range bin's mean over the take is
   subtracted. That is a zero-velocity notch that removes walls and furniture.
3. **Sum the person's range bins** into one slow-time signal, then make a
   RadarBench spectrogram. Windows of 128 chirps give 0.128 s, 0.20 m/s bins,
   and an unambiguous span of ±12.9 m/s.
4. Walking takes last 10 s and the others 5 s. So that length cannot give the
   answer away, every take is cut to the 5 s with the most moving energy.

### Body velocity: no truth available

The dataset labels each take's activity but measures nobody's speed, so **there
is no velocity truth**. As a sanity check only, here is the median over takes
of the body speed. Per spectrogram frame, the body speed is the power-weighted
mean velocity of the strongest 10 dB.

| activity | median \|v\| | 95th percentile \|v\| |
|---|---|---|
| walking | 0.36 m/s | 0.89 m/s |
| sitting down | 0.02 m/s | 0.36 m/s |
| standing up | 0.02 m/s | 0.31 m/s |
| picking up | 0.02 m/s | 0.19 m/s |
| drinking | 0.01 m/s | 0.10 m/s |
| falling | 0.01 m/s | 0.45 m/s |

Walking peaks near 1 m/s, which is plausible for indoor walking, but the median
is low. The walker slows and turns at each end, and many frames are dominated
by near-zero-velocity energy. The other activities are mostly stillness with
one short movement. These numbers are descriptions, not a validation.

### Classification

Each take gives the same 11 RadarBench micro-Doppler features, fed to the
softmax classifier with class-balanced training. Two honest splits are used:

* **Person-disjoint 5-fold cross-validation** on sub-datasets 1–6 (1,460
  takes, 86 people). Every person is in exactly one fold.
* **Cross-location test.** Train on sub-datasets 1–6, then test on sub-dataset
  7 (Age UK West Cumbria: a new place and 20 new, older people, 289 takes,
  no falls recorded).

**Person-disjoint cross-validation:**

| true \ predicted | walking | sitting down | standing up | picking up | drinking | falling | recall | precision |
|---|---|---|---|---|---|---|---|---|
| **walking** | 250 | 0 | 2 | 0 | 0 | 0 | 0.99 | 0.93 |
| **sitting down** | 2 | 80 | 67 | 49 | 23 | 32 | 0.32 | 0.39 |
| **standing up** | 4 | 78 | 90 | 35 | 32 | 14 | 0.36 | 0.45 |
| **picking up** | 3 | 30 | 15 | 131 | 46 | 27 | 0.52 | 0.49 |
| **drinking** | 2 | 5 | 18 | 33 | 193 | 2 | 0.76 | 0.65 |
| **falling** | 7 | 12 | 8 | 19 | 2 | 149 | 0.76 | 0.67 |

Balanced accuracy is **0.617**. The trivial baseline (always "sitting down",
the most common training class) gets 0.167.

**Cross-location (train sub-datasets 1–6, test West Cumbria):**

| true \ predicted | walking | sitting down | standing up | picking up | drinking | falling | recall | precision |
|---|---|---|---|---|---|---|---|---|
| **walking** | 52 | 0 | 6 | 0 | 2 | 0 | 0.87 | 0.79 |
| **sitting down** | 7 | 23 | 13 | 8 | 4 | 3 | 0.40 | 0.40 |
| **standing up** | 5 | 23 | 14 | 11 | 2 | 2 | 0.25 | 0.31 |
| **picking up** | 1 | 7 | 3 | 33 | 13 | 0 | 0.58 | 0.56 |
| **drinking** | 1 | 4 | 9 | 7 | 36 | 0 | 0.63 | 0.63 |

Balanced accuracy is **0.544** over the five activities present; the baseline
gets 0.200. The 5 falls predicted here are false alarms, since no falls were
recorded at this site.

**Where it does badly.**

* **Sitting down vs standing up** is near chance (recall 0.32 / 0.36). The two
  are roughly time-reversed copies of each other. RadarBench's features measure
  *how much* and *how widely* things move, but almost none keeps the *direction*
  (`body_speed` is a magnitude, the spreads are symmetric) or the *order* of
  events in time. A signed-velocity or time-ordered feature is the obvious next
  step. That is a hypothesis we have not tested yet.
* **Moving to a new site and new, older people** costs about 0.07 in balanced
  accuracy, mostly on standing up.
* **Gaussian naive Bayes** is worse again (balanced 0.515 in CV, 0.488
  cross-site). It nearly never answers "sitting down" or "standing up".
* This is a baseline built on 11 hand-made numbers, not a tuned model.

---

## 3. A moving car: RadarScenes, 77 GHz automotive radar

### The dataset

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

### Frames and signs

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

### Ego velocity: the radar measuring its own motion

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

### Stationary or moving? (per detection)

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

### Classifying road users from the point cloud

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
  458 objects: 366 cars, 27 large vehicles, 10 two-wheelers, 31 pedestrians and
  14 pedestrian groups.

| true \ predicted | car | large vehicle | two-wheeler | pedestrian | ped. group | recall | precision |
|---|---|---|---|---|---|---|---|
| **pedestrian** | 3 | 0 | 9 | 256 | 53 | 0.80 | 0.63 |
| **pedestrian group** | 4 | 0 | 8 | 51 | 145 | 0.70 | 0.32 |
| **two-wheeler** | 9 | 0 | 46 | 11 | 7 | 0.63 | 0.11 |
| **car** | 2917 | 430 | 334 | 84 | 239 | 0.73 | 0.97 |
| **large vehicle** | 63 | 336 | 7 | 4 | 6 | 0.81 | 0.44 |

Balanced accuracy is **0.732**; chance is 0.20. "Always car" gets 80 % plain
accuracy and 0.20 balanced accuracy. With 0.25 s windows the scores are about
the same (0.716).

**Across sequences** (train on some sequences, test on others) the picture
depends on which classes the training data contain:

* **Train `sequence_10`, test `sequence_1` + `sequence_100`.** The test set has
  no pedestrian groups. Recall is car 0.65, large vehicle 0.74, two-wheeler
  1.00 (26 clusters), pedestrian 0.94 (33 clusters). Balanced accuracy is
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

---

## Summary

| what | dataset | result |
|---|---|---|
| Doppler bias on a fixed reflector | KTH/SAAB | −3 mm/s (RMS 26 mm/s, 0.13 m/s bins) |
| Doppler of people vs range rate | KTH/SAAB | median \|e\| 0.21 m/s (truth itself ~0.3 m/s) |
| person / bird / multirotor / reflector, per 15 ms | KTH/SAAB | balanced acc. 0.85 (bird precision 0.49) |
| same, per 1 s of scans | KTH/SAAB | balanced acc. 0.96 |
| six indoor activities, person-disjoint | Glasgow | balanced acc. 0.62 (sit vs stand near chance) |
| same, new site and new people | Glasgow | balanced acc. 0.54 (5 activities) |
| ego speed, one radar, one scan | RadarScenes | median 1–2 cm/s; 0.01–0.17 % of scans off by > 0.5 m/s |
| ego speed, four radars combined | RadarScenes | median 0.9–1.6 cm/s (with 120 ms lag fix), 0 scans off by > 0.5 m/s |
| stationary/moving per detection | RadarScenes | 97–99 % agreement with the dataset's compensation |
| five road-user classes, object-disjoint | RadarScenes | balanced acc. 0.73 (two-wheeler precision 0.11) |

Reproduce: every number on this page comes from `radarbench.validation`.
`kth_saab.recording_table` + `cross_validate`;
`glasgow.feature_table` + `person_disjoint_cv` / `held_out_test`;
`radarscenes.ego_velocity_validation` and `radarscenes.ego_motion_modes` (per scan,
tracked, multi-sensor; each with `odometry_lag_s=0` and `-0.12`),
`cluster_dataset` + `kth_saab.cross_validate`. Full runs take about 4 min
(KTH/SAAB), 18 min (Glasgow, which parses 15 GB of text), 6 min (RadarScenes
per scan) and 24 min (RadarScenes, all ego-motion modes, one lag) on one or two CPU cores.
