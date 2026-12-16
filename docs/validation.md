# RadarBench on real data

A simulator can only test whether the code does what *we think* radar physics
does. Real recordings test it against what the world actually does: real
noise, real clutter, real people, birds and cars. This page runs RadarBench on
six public datasets and reports the numbers, including the places where
RadarBench does badly.

No data ship with RadarBench, and none ever will: the datasets have their own
licences, so you download them yourself (instructions below). The code lives in
`radarbench.validation`, and `tests/test_validation_real.py`,
`tests/test_validation_raw_adc.py` and `tests/test_validation_carrada.py` repeat the main checks on smaller slices. Those tests are skipped when the data are missing.

```text
$RADARBENCH_DATA_DIR/
  kth_saab/data_SAAB_SIRS_77GHz_FMCW.mat
  glasgow848/x/1 December 2017 Dataset/ ... 7 March 2019 West Cumbria Dataset/
  radarscenes/RadarScenes/data/sensors.json, sequence_1/, sequence_10/, ...
  gao_rawadc/Automotive/2019_04_09_pms1000/{radar_raw_frame/, text_labels/}, ...
  carrada/Carrada/2020-02-28-12-16-05/{range_doppler_raw/, annotations/box/}, ...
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

## 4. Vital signs: 24 GHz CW radar vs ECG and impedance

**RadarBench is a research and education tool, not a medical device; don't use it for diagnosis or monitoring.**

### The dataset

Schellenberger, S., Shi, K., Steigleder, T., Malessa, A., Michler, F.,
Hameyer, L., Neumann, N., Lurz, F., Weigel, R., Ostgathe, C., Koelpin, A.
(2020). *A dataset of clinically recorded radar vital signs with synchronised
reference sensor signals.* Scientific Data 7, 291.
[doi:10.1038/s41597-020-00629-5](https://doi.org/10.1038/s41597-020-00629-5).
Data: [figshare, doi:10.6084/m9.figshare.12186516](https://doi.org/10.6084/m9.figshare.12186516).
Licence: **CC BY 4.0** (cite the paper when you use it).

Thirty healthy volunteers lay on a tilt table. A 24 GHz continuous-wave radar
(a six-port receiver giving I and Q, stored at 2 kHz) looked at the chest from
about 40 cm (the antennas' focal point), aimed at a spot on the chest where a
strong heart sound could be heard. A clinical monitor
recorded, in sync: two ECG leads (stored at 2 kHz), impedance cardiography,
blood pressure, and the thorax's base impedance `Z0` (stored at 100 Hz). This
page uses volunteers 1-10, scenarios **Resting** (about 10 min lying still)
and **Apnea** (breath holds; the volunteer held a button down while holding
their breath; volunteers 1-3 did not do this test).

- Download `GDN0001.zip` ... `GDN0010.zip` (or the whole collection) from the
  figshare page, and unpack so that each volunteer has a folder:
  `$RADARBENCH_DATA_DIR/vitals/GDN0004/GDN0004_1_Resting.mat`,
  `.../GDN0004/GDN0004_3_Apnea.mat`, and so on (you can point
  `RADARBENCH_VITALS_DIR` at that `vitals` folder instead).
- The files are MATLAB v5 (plain arrays); reading them needs SciPy.
- Quirks found: one Apnea file (GDN0009) has short gaps (NaN) in every
  channel, bridged by linear interpolation; one file's internal subject label
  reads "GND0006", so names are taken from the file names.

```python
from radarbench.validation import vitals_clinical as vc
results = vc.evaluate()          # every Resting / Apnea file found
print(vc.format_report(results))
```

```bash
export RADARBENCH_DATA_DIR=/path/to/your/data
python -m pytest -q tests/test_vitals.py -k real
```

### Truth

* **Heart rate: the ECG.** Each beat starts with the R peak (the tall spike of
  the QRS complex). Our own R-peak detector follows the classic Pan-Tompkins
  steps (1985): band-pass 5-15 Hz, differentiate, square, integrate over 150 ms,
  then adaptive thresholds, a 200 ms refractory time, search-back for missed
  beats and a T-wave check (`detect_r_peaks`; tested on a synthetic ECG of
  either polarity to within 6 ms). The more regular of the two leads is used.
  A window's true rate is 60 / (mean R-R interval); a window whose R-R
  intervals disagree by more than 40 % (a missed or extra R peak) is left out.
* **Breathing: no firm truth, only a reference estimate.** Air in the lungs
  raises the chest's impedance, so Z0 rises and falls with each breath, and we
  measure its rate with the same spectral tracker as the radar's. But the Z0
  rate itself depends on the method: on 4 of 10 resting volunteers a spectral
  peak and a zero-crossing count of the same Z0 disagree (GDN0008 6.8 vs 13.9
  /min, GDN0009 7.6 vs 13.6, GDN0006 12.0 vs 14.2, GDN0003 6.3 vs 7.8; measured
  by the project's reviewer). So every breathing number below is **agreement
  with a Z0 reference estimate**, not accuracy.
* **No velocity truth.** Nothing in this dataset measures how fast the chest
  moves, so chest velocity (which the radar does measure) cannot be scored
  here; it is checked against simulation truth in Tutorial 13. Timing (beat
  intervals) is the closest thing to it.

### Method

`radarbench.vitals.estimate_vitals` on the whole recording, unchanged from
the simulations (no tuning to these people): average the 2 kHz I/Q to 100 Hz,
ellipse/circle correction, arctangent demodulation, breathing harmonics
subtracted, heart-rate track (20 s windows every 5 s; spectral tracker fused
with beat counting), beats timed on chest velocity. Errors are per window
(1142 resting and 207 apnea windows); breathing uses 30 s windows and skips
windows that overlap a breath hold.

### Results (all ten volunteers, every recording)

| subject | scenario | HR truth (ECG) | HR bias | HR MAE | HR RMSE | within ±5 /min | 2x / half | spectral-only MAE | IBI RMSE ms | IBI within 50 ms | BR diff vs Z0 (MAE) | BR agree ±2 /min | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GDN0001 | Resting | 72.2 | +0.1 | 0.4 | 0.6 | 100 % | 0 % | 0.5 | 15 | 99 % | 0.2 | 97 % | good |
| GDN0002 | Resting | 69.7 | +0.0 | 2.7 | 5.2 | 87 % | 0 % | 4.1 | 42 | 93 % | 0.1 | 100 % | fair |
| GDN0003 | Resting | 59.5 | +1.1 | 2.5 | 3.5 | 82 % | 0 % | 4.0 | 58 | 89 % | 0.8 | 88 % | good |
| GDN0004 | Resting | 69.9 | −0.1 | 0.3 | 0.4 | 100 % | 0 % | 0.4 | 22 | 98 % | 0.1 | 100 % | good |
| GDN0005 | Resting | 63.3 | −0.5 | 1.6 | 2.2 | 97 % | 0 % | 5.9 | 105 | 80 % | 0.1 | 100 % | good |
| GDN0006 | Resting | 56.1 | +3.4 | 3.5 | 6.4 | 76 % | 0 % | 2.8 | 104 | 80 % | 2.3 | 74 % | good |
| GDN0007 | Resting | 61.7 | +2.9 | 3.7 | 5.0 | 75 % | 0 % | 3.5 | 38 | 95 % | 1.0 | 83 % | good |
| GDN0008 | Resting | 57.1 | +1.2 | 1.5 | 2.8 | 97 % | 0 % | 0.6 | 91 | 82 % | 0.5 | 92 % | good |
| GDN0009 | Resting | 59.3 | +0.2 | 2.2 | 2.9 | 94 % | 0 % | 2.6 | 46 | 95 % | 0.4 | 96 % | fair |
| GDN0010 | Resting | 46.1 | −0.2 | 0.3 | 0.4 | 100 % | 0 % | 0.7 | 13 | 100 % | 0.0 | 100 % | good |
| GDN0004 | Apnea | 74.9 | −0.1 | 0.4 | 0.5 | 100 % | 0 % | 0.5 | 30 | 96 % | – | – | fair |
| GDN0005 | Apnea | 65.4 | −2.6 | 3.3 | 3.8 | 81 % | 0 % | 8.7 | 114 | 62 % | 0.1 | 100 % | fair |
| GDN0006 | Apnea | 60.6 | +1.1 | 1.9 | 3.3 | 80 % | 0 % | 1.3 | 104 | 82 % | 0.4 | 100 % | fair |
| GDN0007 | Apnea | 58.5 | +1.8 | 2.6 | 3.7 | 91 % | 0 % | 3.5 | 67 | 90 % | 1.4 | 67 % | good |
| GDN0008 | Apnea | 69.2 | +1.0 | 1.2 | 2.0 | 93 % | 0 % | 2.2 | 64 | 82 % | – | – | fair |
| GDN0009 | Apnea | 61.1 | +3.8 | 3.9 | 5.6 | 69 % | 0 % | 1.4 | 139 | 58 % | 0.1 | 100 % | poor |
| GDN0010 | Apnea | 51.7 | +1.2 | 1.6 | 3.1 | 90 % | 0 % | 1.3 | 93 | 87 % | 0.1 | 100 % | fair |

HR = heart rate (beats/min), MAE = mean absolute error, BR = breathing rate
(breaths/min; agreement with the Z0 reference, not accuracy), IBI = beat-to-beat interval. "2x / half" counts windows where the
radar reported twice or half the true rate. "–": every breathing window
overlapped a breath hold.

| pooled | windows | HR bias | HR MAE | HR RMSE | within ±5 /min | 2x / half | IBI n | IBI bias | IBI RMSE | IBI within 50 ms | BR diff vs Z0 (MAE) | BR agree ±2 /min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Resting | 1142 | +0.72 | 1.80 | 3.51 | 91.4 % | 0.0 % | 5678 | −4.3 ms | 60 ms | 92 % | 0.55 | 93 % |
| Apnea | 207 | +1.10 | 2.22 | 3.71 | 85.0 % | 0.0 % | 1042 | −11.3 ms | 95 ms | 80 % | 0.35 | 94 % |

**During the breath holds themselves** (windows at least half inside a hold;
no breathing at all, so no harmonics) the heart rate is easier: MAE 0.3-2.9
/min per volunteer, 75-100 % of windows within ±5 /min.

**How the breathing harmonics are handled matters** (same data, same code,
only the `harmonics=` option changed; simulations: 40 random people, 60 s,
30 dB):

| `harmonics=` | resting: within ±5 /min | resting: 2x / half windows | simulation: within ±5 /min | simulation: misses labelled "good" |
|---|---|---|---|---|
| `"subtract"` (default) | 91.4 % | 0.0 % | 40 / 40 | 0 |
| `"none"` | 94.7 % | 0.0 % | 38 / 40 | 2 |
| `"reject"` (skip peaks near k × breathing rate) | 73.1 % | 13.1 % | 15 / 40 | 0 |

On these ten resting volunteers doing nothing about the harmonics is slightly
better (their breathing is gentle and its harmonics weak), but on simulated
people with a quick in-breath it reports half the heart rate and calls it
"good" twice in 40; subtraction never does. Rejecting peaks near breathing
multiples is clearly worse: it throws away real heartbeats that happen to sit
near a multiple, and then locks on the heartbeat's 2nd harmonic. An earlier
version of this code used that rule, and an independent review measured
it at 66 % within ±5 /min on this data, with 2x errors on GDN0008 and GDN0010
labelled "fair" and "good"; that is why it is no longer the default.

### Compared with the paper

The dataset paper compares radar and ECG beat-to-beat intervals with the
authors' own radar processing (described in the paper, not reimplemented
here). Quoted exactly from its Technical Validation section, subsection
"Correlation of radar and ECG interbeat-intervals" (Fig. 5):

* "a very high Pearson correlation coefficient of R = 96.12% (p < 0.001)" (Fig. 5a)
* "11598 values of the total 18297, which corresponds to about 63.4%, deviate
  less than 10 ms" and "96% of the values deviate less than 50 ms" (Fig. 5c)
* "The mean difference is 2.8 ms"; limits of agreement "−72.5 ms and 78.1 ms" (Fig. 5b)
* "For the majority of the test persons the RMSE is below 25 ms in the resting
  scenario" (Fig. 5d)

We found no heart-*rate* or breathing-rate comparison in the paper.
Its numbers cover its own selection of volunteers and recordings; ours cover
volunteers 1-10 only, so the comparison is indicative.

Our intervals on volunteers 1-10 at rest: bias −4.3 ms, RMSE 60 ms, 92 %
within 50 ms. That is clearly worse than the paper's processing overall. For four volunteers (1, 4, 7 and 10: RMSE 13-38 ms, limits of agreement
as tight as ±26 ms) we reach a similar level; for three (5, 6, 8) the
intervals scatter by ±200 ms.

### Failures, honestly

* **Labels are per recording, not per window.** GDN0006 Resting is labelled
  "good", yet a quarter of its windows are off by more than 5 /min and it
  reads 3.4 /min high on average; GDN0007 at rest reads 2.9 /min high, with a
  quarter of its windows outside ±5 /min. We have not established why these
  two read high; the label does not warn about it.
* **Beat intervals on some chests.** GDN0005, 0006 and 0008:
  71-87 % of ECG beats matched, interval RMSE 91-105 ms, correlation with the
  ECG 0.4-0.5: the radar's beat spikes are much less regular than the ECG's. Heart *rate* on the same people is fine (MAE 1.5-3.5 /min)
  because a missed beat here and there hardly moves a 20 s average.
* **Breath-hold recordings with movement.** GDN0009 Apnea (body motion
  flagged); 69 % of windows within ±5 /min, interval RMSE 139 ms; the
  result is labelled "poor", as it should be.
* **Breathing on GDN0006 at rest**: agrees with the Z0 reference within ±2 /min
  in only 74 % of windows (mean difference 2.3 /min); the Z0 rate of this
  volunteer is itself method-dependent (see Truth), so we cannot say which is wrong.
* **Slow hearts.** The heart band starts at 0.7 Hz (42 /min). GDN0010 rests at
  46 /min; an earlier version with the band starting at 0.8 Hz (a common
  textbook choice) reported every one of its windows at about twice the rate.

---

## 5. The full chain on raw ADC data: TI AWR1843, 77 GHz car radar

Every other section starts from data someone already processed: point clouds,
or range cells cut out around a target. This one starts from the radar's raw
samples, exactly what a TI board writes, and runs RadarBench's **standard**
chain on them with default settings: range and Doppler FFTs, static-clutter
removal, CFAR, peak grouping, angle finding, and the tracker. It is the first
check of that chain against an independent truth on a real radar.

### The dataset

"Raw ADC data of 77 GHz mmWave radar for automotive object detection" by
Xiangyu Gao, Guanbin Xing, Sumit Roy and Hui Liu (University of Washington),
on [IEEE DataPort](https://ieee-dataport.org/documents/raw-adc-data-77ghz-mmwave-radar-automotive-object-detection)
(doi 10.21227/xm40-jx59), with its format described on
[GitHub](https://github.com/Xiangyu-Gao/Raw_ADC_radar_dataset_for_automotive_object_detection).
A TI AWR1843 board with two transmitters taking turns and four receivers (an
8-element virtual array), 30 frames per second, on campus roads and car parks.

In RadarBench terms (from the dataset's `config.py`): 77 GHz, 672 MHz sampled
sweep, so **22.3 cm range bins** out to 28.6 m; and because the two transmitters
take turns, speeds are unambiguous only within **±8.08 m/s** (6.3 cm/s bins).

Used here: three 30-second sequences with one labelled object each, a
pedestrian (`2019_04_09_pms1000`), a car (`cms1000`) and a cyclist
(`bms1000`), about 900 frames each. Only the radar frames and labels are read
(not the camera images). The download is one 15 GB archive; the three
sequences are about 0.9 GB each.

### Truth

The labels are **independent of the radar**: the authors made them from the
synchronised camera, by object detection plus depth estimation, then corrected
them by hand (Gao et al., RAMP-CNN, IEEE Sensors J. 2021). Depth from one
camera is coarse, so treat the range truth as good to a few tenths of a metre.
The camera judges direction (angle) better.

There are no velocity labels. The truth radial velocity here is the rate at
which the labelled range changes: a straight line through ±7 frames (0.47 s)
of the label track. That is independent of the radar's Doppler but noisy, a
few tenths of a m/s.

Three things the dataset does not state were **measured on the pedestrian
sequence, then held fixed** for the car and the cyclist (a held-out check):
the labels run 2 frames (67 ms) behind the radar frames; the label x axis is
positive to the *left* (RadarBench's azimuth is positive to the right); and
the radar's Doppler needs no sign flip.

### Scoring, and the chance level

For each labelled frame, the radar's answer is the strongest detection (or
the longest-lived confirmed track) inside a gate of ±1 m and ±8° around the
truth. But each frame has 14–20 detections (other objects, clutter, and
several echoes from one object), so some land in the gate **by luck**. To
measure that, every frame is also scored against the label from 7 s earlier:
the **chance** column. A result only means something when "found" is well
above chance.

Velocity is scored on frames where the object moves along the line of sight
faster than 0.5 m/s (slower than that, removing stationary clutter also
removes most of the object).

### Results

| sequence | what | found | chance | range error | angle error | velocity error (moving frames) | velocity sign right |
|---|---|---|---|---|---|---|---|
| pedestrian *(conventions fitted here)* | detections | 100 % | 22 % | −0.19 m | −1.9° | −0.03 m/s (spread 0.36), 521 frames | 94 % |
| | tracks | 100 % | 24 % | −0.17 m | −1.8° | +0.04 m/s (spread 0.44) | 92 % |
| cyclist *(held out)* | detections | 79 % | 0.4 % | +0.40 m | −1.3° | +0.04 m/s (spread 0.36), 569 frames | 97 % |
| | tracks | 80 % | 1.3 % | +0.43 m | −1.0° | +0.06 m/s (spread 0.44) | 95 % |
| car *(held out)* | detections | 91 % | **46 %** | +0.43 m | +3.5° | not meaningful (55 frames) | 71 % |

*Error = radar minus camera truth, median; "spread" = median absolute
deviation. With a tighter gate (±0.75 m, ±5°) the pedestrian's chance level
drops to 10 % and it is still found in 100 % of frames.*

What this shows:

- **The chain finds real moving people and cyclists** in raw data, far above
  chance, and measures their **velocity to within a few cm/s of the camera
  truth**, with the right sign in 92–97 % of moving frames. The remaining spread
  (about 0.4 m/s) is close to the noise of the camera-derived truth itself.
- **Range agrees within about half a metre**, about as well as single-camera
  depth allows; **angle within 1–3.5°**, with an 8-element array whose beam is
  about 14° wide.
- **The tracker follows the object** (tracked in 80–100 % of frames) and keeps
  its radial velocity as accurate as the raw Doppler.

### Failures, honestly

- **One object, many tracks.** A walking person gives 7 confirmed tracks and a
  cyclist 9 (median, inside the gate): the chain tracks each echo (torso, arms,
  legs, wheels) separately. Grouping detections first fixes most of it
  ([section 6](#6-angle-methods-calibration-and-one-track-per-object)).
- **False tracks are not measured here.** Each frame has 18–22 confirmed tracks, but
  only one object is labelled, so we cannot tell how many of the others are real
  (other people, parked cars, poles) and how many are false. CARRADA, where every
  mover is labelled, measures it ([section 7](#7-cfar-false-alarms-and-false-tracks-carrada-77-ghz-maps)).
- **The car sequence proves little.** The car is 9–10.5 m away and mostly crosses
  sideways, moving along the line of sight faster than 0.5 m/s in only 7 % of
  frames. Stationary-clutter removal deletes most of it, and the gate catches
  other things 46 % of the time by chance.
- **The cyclist is found in 79 % of frames,** not 100 %: at 10–14 m and wide angles
  (up to 31° off boresight) it is sometimes outside the gate or too weak.
- **The truth is coarse** (camera depth), so this proves the chain at the level
  of tenths of a metre and tenths of a m/s, not centimetres. A corner reflector at
  tape-measured distances is still needed for that.

Reproduce: `radarbench.validation.raw_adc_awr1843.run_chain`, `score`,
`chance_level` and `fit_conventions` (about 100 s per sequence on one core).

---

## 6. Angle methods, calibration, and one track per object

Same recordings and truth as section 5. Three questions the default chain left open.

### Do the high-resolution angle methods work on real data?

Nine methods, run on *the same* detection in every frame (the strongest one
within 1 m of the labelled range), each compared with the camera's azimuth.
"Found" is the share of labelled frames within 8° of the camera; chance pairs each
frame with the label 7 s away.

| method | pedestrian found | median error | spread (MAD) | cyclist found | median error |
|---|---|---|---|---|---|
| Bartlett (the default), FFT, beamscan | 100 % | −1.9° | 0.8° | 77–78 % | −1.3° |
| MVDR | 100 % | −1.8° | 0.9° | 77 % | −1.1° |
| MUSIC, root-MUSIC | 100 % | −1.9° | 0.8° | 78 % | −1.3° |
| IAA | 100 % | −1.9° | 0.8° | 78 % | −1.2° |
| ESPRIT, unitary ESPRIT | 100 % | **−2.9°** | 0.6–0.7° | 77–78 % | **−2.0°** |
| *chance* | *16 %* | | | *2 %* | |

All nine agree with the camera. The shared −1.3 to −1.9° is the camera and radar
not pointing exactly the same way. **This proves accuracy, not resolution:** each
scene holds one object, so separating two objects closer than a beamwidth (the
selling point of MUSIC and ESPRIT) is still checked only in simulation.

### Why ESPRIT is a degree further off: the board is not calibrated

The residual phase of each antenna, after removing the best-fitting single
angle, should be zero. On the pedestrian recording two of the four receivers sit
about 18° off, whichever way the person walks, so it is the hardware, not motion.
ESPRIT works only from the phase *step* between neighbouring antennas, so it feels
this most.

Test: fit a phase calibration on the pedestrian recording, using the camera's
angle for each snapshot (`raw_adc_awr1843.fit_calibration`, which calls
`estimate_calibration` with one angle per snapshot), then apply it **unchanged**
to the cyclist recording:

| cyclist, held out | Bartlett median | ESPRIT median | gap |
|---|---|---|---|
| uncalibrated | −1.31° | −2.04° | 0.73° |
| calibrated on the pedestrian | +0.76° | +0.86° | **0.10°** |

(The calibration also absorbs the pedestrian recording's camera-to-radar offset,
so the cyclist's own small offset is left over as a shared +0.8°.)

While building this we also fixed the estimator itself: it averaged
`steering / snapshot`, which lets the *weakest* snapshots (small denominators)
dominate. It now fits each channel by least squares, so strong snapshots count
more, and accepts a different reference angle for every snapshot.

### One track per object

Section 5 found 7–9 tracks per object. `radarbench.cluster_detections` merges one
object's detections before the tracker sees them: it seeds a group at the
strongest detection and gathers everything within 1 m, 2 m/s and 10° of it.

| | tracks on the object (mean) | object has a track | all confirmed tracks per frame | track velocity error vs truth | velocity sign right |
|---|---|---|---|---|---|
| pedestrian, no grouping | 7.7 | 100 % | 18.4 | +0.04 m/s | 92 % |
| pedestrian, grouped | **1.5** (median 1) | 99 % | 8.9 | −0.06 m/s | 94 % |
| cyclist, no grouping | 8.5 | 94 % | 21.9 | +0.06 m/s | 95 % |
| cyclist, grouped | **1.5** | 87 % | 9.3 | −0.06 m/s | 91 % |

The cyclist loses a few points of coverage: it sometimes rides next to something
with a stronger echo, and a group wide enough to collect all of the cyclist's own
echoes occasionally takes it in. Wider gaps trade more coverage for fewer tracks:

| grouping of the cyclist | tracks on it | covered |
|---|---|---|
| seeded, 1 m / 1 m/s / 10° | 2.8 | 90 % |
| **seeded, 1 m / 2 m/s / 10° (default)** | **1.5** | **87 %** |
| seeded, 1.5 m / 3 m/s / 10° | 1.1 | 80 % |
| chained (single linkage), 1 m / 1 m/s / 10° | 1.25 | 84 % |

Chaining (link any two detections within the gaps and follow the links) loses
more, because a chain can run from the cyclist into a neighbour. That is why the
default grows groups around a seed instead.

Reproduce: `raw_adc_awr1843.angle_method_errors`, `fit_calibration`,
`run_chain(..., cluster={})` and `track_counts`.

---

## 7. CFAR false alarms and false tracks: CARRADA, 77 GHz maps

### Why another dataset

A CFAR promises a false-alarm rate, and a tracker should make one track per object
and few on nothing. Checking either needs a scene where *every* real object is
labelled, so anything else counts as false. The Gao recordings label one object per
frame; CARRADA labels every mover.

### The dataset

CARRADA (Ouaknine et al., ICPR 2020; CC BY-NC-SA 4.0, used here only for testing,
never redistributed). A 77 GHz TI radar (2 transmitters, 4 receivers) stands still
beside an empty test track while one or two people, cyclists or cars move in front
of it. The public archive holds range-Doppler power maps, 256 range × 64 Doppler
cells (0.20 m and 0.42 m/s each), and a box around each mover in each map. We used
8 of its 30 sequences (3 with cars only, 5 with pedestrians and cyclists, some with
cars too): 2,667 labelled objects.

**The labels are partly made with the radar** (camera object detection, then radar
points clustered around it), so they are *not* used to judge accuracy here, only to
say where the movers are. Two things the dataset does not state were measured from
the labels and held fixed: the range index counts from the far end, and frames are
0.105 s apart (only then does each box's range change at the speed its Doppler says).

### What we count, and what it really is

A **false alarm** is a cell flagged by CFAR outside every box (with a margin of 3
Doppler rows and 4 range cells) and outside the zero-velocity rows, where the static
scene sits (±0.42 m/s). Not all of these are noise: an object's echo spreads beyond
its box (sidelobes, the micro-Doppler of limbs and wheels), multipath makes ghosts,
and small things are not labelled. Those are real echoes, so they put a floor under
the measured rate that no detector removes. A second test scores only cells faster
than about 8 m/s on two sequences with no cars, where no labelled object can be.

### The first result was wrong, and why

Told the radar's 8 channels (`n_integrated=8`), the CFARs looked roughly right at
1e-3 but far too quiet at 1e-2 in the fast cells (0.13x). The maps turned out to be
much *smoother* than 8-channel noise. Measured directly, the noise behaves like an
average of 23–24 independent looks: the archive's processing averages further.
Told 8, CFAR guards against spikes that are not there.

So RadarBench now measures it: `radarbench.cfar.estimate_n_integrated(maps)` divides
each cell by its neighbourhood's average, measures the spread of the log of that
ratio, and returns the K whose Gamma(K) distribution has the same spread, after
setting strong targets aside. In simulation it recovers K = 1 to 64 within 5 % or one look (whichever is larger), also
with targets, a sidelobe ridge and Hann windowing. On CARRADA it reads 23 or 24 on
every sequence.

### Results: CFAR false-alarm rate

With K measured per sequence:

| design rate | where | CA | OS | log | labelled objects found | chance |
|---|---|---|---|---|---|---|
| 1e-2 | all scored cells (36 M) | 0.86x | 0.88x | 1.06x | 99.4–100 % | 52–54 % |
| 1e-2 | fast cells only (7.5 M) | 0.89x | 0.82x | 1.00x | 99.3–100 % | 44–46 % |
| 1e-3 | all scored cells | 2.9x | 3.2x | 4.0x | 98.9–99.9 % | 39–40 % |
| 1e-3 | fast cells only | 2.3x | 2.3x | 2.7x | 98.5–99.9 % | 27–28 % |
| 1e-4 | all scored cells | 19x | 22x | 27x | 98.4–99.5 % | 34–35 % |
| 1e-4 | fast cells only | 14x | 15x | 17x | 97.8–99.3 % | 21–22 % |

*Chance* is how often the same boxes, moved 16 Doppler rows (6.7 m/s) into
cells that hold no object, also catch a detection (`objects_found_chance`). A box
spans dozens of cells, so at a loose setting it often catches a noise crossing by
luck: "found" means something only next to this number.

At 1e-2, where noise crossings far outnumber real echoes, all three detectors land
within 18 % of their promise. Below that the measured rate stops falling and levels
off near 1.5–3 × 10⁻³ (35–50 % of it in a labelled object's own range cells), which
pure noise cannot do: those are real, unlabelled echoes. So this recording proves
the CFAR maths on real noise down to about 1e-2, and cannot test stricter settings
(the library's default is 1e-6), so CFAR stays beta. The 1e-2 result also leans on K,
measured from the same maps: told 3 looks fewer or more, CA-CFAR reads 0.65x or 1.11x.
OS and log-CFAR, which are built to be less masked by strong echoes nearby, pick up
slightly more of those real echoes, and also find slightly more of the labelled
objects.

### Results: tracks per object and false tracks

CFAR (CA, 1e-3), peaks, then the tracker in range-and-velocity mode (the maps have
no angle). A track is *on* an object when it falls inside the object's box widened
by 1 m and 1 m/s. Per labelled frame:

| sequence | objects | tracks per object, raw → grouped | object tracked, raw → grouped | tracks on no labelled object, raw → grouped |
|---|---|---|---|---|
| 2019-09-16-12-52-12 (cars) | 286 | 4.4 → 2.0 | 97 → 93 % | 2.2 → 0.6 |
| 2019-09-16-12-55-51 (cars) | 273 | 4.2 → 2.0 | 95 → 94 % | 1.3 → 0.6 |
| 2019-09-16-13-11-12 (cars) | 219 | 3.4 → 1.4 | 91 → 92 % | 7.9 → 2.6 |
| 2020-02-28-12-16-05 (people, bikes) | 842 | 1.9 → **1.07** | 95 → 95 % | 0.44 → 0.33 |
| 2020-02-28-12-17-57 (people, bikes) | 539 | 1.2 → 0.86 | 80 → 77 % | 0.33 → 0.30 |
| 2020-02-28-13-08-51 (mixed) | 224 | 1.2 → 0.82 | 76 → 71 % | 2.0 → 0.94 |
| 2020-02-28-13-11-45 (car, bike) | 142 | 2.8 → 1.3 | 87 → 82 % | 0.60 → 0.27 |
| 2020-02-28-13-14-35 (car, bike) | 142 | 2.4 → 1.3 | 94 → 89 % | 0.38 → 0.26 |

Grouping roughly halves tracks per object and tracks on nothing, for a loss of 0–5
points of coverage. People and cyclists get about one track each; cars, longer than
the 1 m range gap, still get about two.

### Failures, honestly

- **Objects crossing in front of the radar are often missed.** Moving sideways,
  they have almost no radial speed, so their echo lands in the zero-velocity rows
  with the static scene. In the two weakest sequences 76–89 % of boxes touch those
  rows and about 1 in 9 sit entirely inside them. Our first run used a ±0.84 m/s
  notch and tracked only 31–46 % of those objects; narrowing it to ±0.42 m/s (only
  the centre row really holds the static scene) brought that to 71–80 %. The rest is
  a limit of any Doppler radar with static-clutter removal.
- **Cars get two tracks.** A seed-based group reaches 1 m in range; a car's echo
  spans 4–5 m. A per-class or extent-aware grouping would fix it.
- **Below 1e-2 the false-alarm rate measures the scene, not the detector.**
- **"Tracks on no labelled object" is an upper bound on false tracks:** some follow
  ghosts and sidelobes, which are real echoes.
- **Velocity is not scored here.** CARRADA's boxes were made partly from the radar
  itself, so they are not independent velocity truth. Velocity against independent
  truth is in section 5 (TI AWR1843, camera-derived range rate).

Reproduce: `radarbench.validation.carrada.estimate_n_integrated`,
`false_alarm_rate` and `track_sequence` (about 10 min for all eight sequences on
one core).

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
| heart rate at rest, 20 s windows vs ECG | clinical 24 GHz CW | 91 % within ±5 /min, MAE 1.8 /min, no 2x errors |
| beat-to-beat intervals at rest vs ECG | clinical 24 GHz CW | RMSE 60 ms (13–105 ms per person), 92 % within 50 ms |
| breathing rate vs a thoracic-impedance reference (no firm truth) | clinical 24 GHz CW | agrees within ±2 /min in 93 % of windows |
| full chain on raw ADC: pedestrian found vs camera truth | TI AWR1843 77 GHz | 100 % (chance 22 %), range −0.19 m, angle −1.9° |
| full chain on raw ADC: cyclist found (held out) | TI AWR1843 77 GHz | 79 % (chance 0.4 %), range +0.40 m, angle −1.3° |
| Doppler vs labelled range rate, moving frames | TI AWR1843 77 GHz | median +0.04 / −0.03 m/s, sign right 94–97 % |
| tracker radial velocity vs labelled range rate | TI AWR1843 77 GHz | median +0.04 / +0.06 m/s; 7–9 tracks per object without grouping |
| nine angle methods vs camera azimuth (same detections) | TI AWR1843 77 GHz | all within −1.1 to −2.9°; pedestrian 100 % found (chance 16 %) |
| ESPRIT vs Bartlett, held-out calibration | TI AWR1843 77 GHz | gap 0.73° uncalibrated, 0.10° calibrated |
| tracks per walking person, grouped first | TI AWR1843 77 GHz | 1.5 (was 7.7), tracked 99 %, velocity −0.06 m/s |
| noise averaging measured from the maps | CARRADA 77 GHz | 23–24 looks on all 8 sequences |
| CFAR false-alarm rate at design 1e-2 (CA / OS / log) | CARRADA 77 GHz | 0.86x / 0.88x / 1.06x; objects found 99–100 % (chance 52–54 %); floor of real echoes ~2e-3 |
| tracks per object, grouped (people, bikes / cars) | CARRADA 77 GHz | 0.8–1.3 / 1.4–2.0; 0.3–2.6 tracks on no labelled object per frame |

Reproduce: every number on this page comes from `radarbench.validation`.
`kth_saab.recording_table` + `cross_validate`;
`glasgow.feature_table` + `person_disjoint_cv` / `held_out_test`;
`radarscenes.ego_velocity_validation` and `radarscenes.ego_motion_modes` (per scan,
tracked, multi-sensor; each with `odometry_lag_s=0` and `-0.12`),
`cluster_dataset` + `kth_saab.cross_validate`. Full runs take about 4 min
(KTH/SAAB), 18 min (Glasgow, which parses 15 GB of text), 6 min (RadarScenes
per scan) and 24 min (RadarScenes, all ego-motion modes, one lag) on one or two CPU cores.
Sections 5 and 6: `raw_adc_awr1843` (about 2 min per sequence and method set).
Section 7: `carrada` (about 10 min for eight sequences).
