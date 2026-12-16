# RadarBench on real data

A simulator can only test whether the code does what *we think* radar physics
does. Real recordings test it against what the world actually does: real
noise, real clutter, real people, birds and cars. This page runs RadarBench on
six public datasets and reports the numbers, including the places where
RadarBench does badly.

No data ship with RadarBench, and none ever will: the datasets have their own
licences, so you download them yourself (instructions below). The code lives in
`radarbench.validation`, and `tests/test_validation_real.py`,
`tests/test_validation_raw_adc.py`, `tests/test_validation_carrada.py`, `tests/test_validation_cfar_noise.py`,
`tests/test_validation_two_target_angle.py` and `tests/test_validation_tracking.py` repeat the main checks on smaller slices. Those tests are skipped when the data are missing.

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
| | tracks | 100 % | 20 % | −0.17 m | −1.9° | +0.02 m/s (spread 0.40) | 93 % |
| cyclist *(held out)* | detections | 79 % | 0.4 % | +0.40 m | −1.3° | +0.04 m/s (spread 0.36), 569 frames | 97 % |
| | tracks | 77 % | 0.2 % | +0.34 m | −0.7° | +0.00 m/s (spread 0.51) | 97 % |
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
- **The tracker follows the object** (tracked in 77–100 % of frames; the tracks rows
  were re-run after the December 2026 range-uncertainty fix) and keeps
  its radial velocity as accurate as the raw Doppler.

### Failures, honestly

- **One object, many tracks.** A walking person and a cyclist each get 5–6
  confirmed tracks (median, inside the gate): the chain tracks each echo (torso, arms,
  legs, wheels) separately. Grouping detections first fixes most of it
  ([section 6](#6-angle-methods-calibration-and-one-track-per-object)).
- **False tracks are not measured here.** Each frame has 13–15 confirmed tracks, but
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

Without grouping, one object gets 5–6 tracks. `radarbench.cluster_detections` merges one
object's detections before the tracker sees them: it seeds a group at the
strongest detection and gathers everything within 1 m, 2 m/s and 10° of it.

**How sure is a group's position?** Each detection reports its own range error
(`range_std`), and for a strong echo that is only a few centimetres: it says how
well *that one echo* was measured. But a walking person's strongest echo moves
from torso to leg to arm from one frame to the next, so the group's centre
jumps by tens of centimetres. `uncertainty="spread"` (the default since December
2026) adds the spread of the group's members to its error; `"member"` (the old
default) keeps the single-echo value.

| | tracks on the object (mean) | object has a track | all confirmed tracks per frame | track velocity error vs truth | velocity sign right |
|---|---|---|---|---|---|
| pedestrian, no grouping | 5.5 | 100 % | 13.3 | +0.02 m/s | 93 % |
| pedestrian, grouped (`"member"`, the old default) | 1.1 | **81 %** | 6.3 | −0.02 m/s | 95 % |
| pedestrian, grouped (`"spread"`, the default) | **1.2** (median 1) | 100 % | 6.9 | −0.03 m/s | 95 % |
| cyclist, no grouping | 5.5 | 89 % | 15.3 | +0.00 m/s | 97 % |
| cyclist, grouped (`"member"`, the old default) | 0.4 (median 0) | **31 %** | 5.8 | −0.20 m/s | 99 % |
| cyclist, grouped (`"spread"`, the default) | **1.25** | 86 % | 7.2 | +0.06 m/s | 96 % |

*Until December 2026 these numbers were 7.7 / 1.5 tracks per person and 99 %
tracked with the default grouping. They were flattered by a bug: the pipeline
gave about half of this radar's detections a range error of ~10¹² m, so the
tracker ignored their range, which happened to hide the problem above. With the
bug fixed, the default `"member"` grouping tells the tracker "a few cm" and it
drops the person in 1 frame in 5 and the cyclist in 2 of 3. That is why
`"spread"` became the default.*

**Everything at its defaults** (default pipeline, `cluster_detections()` defaults, the
tracker settings `run_chain` uses), scored where the detector saw the object. *Tracks off
the object* counts confirmed tracks more than 1.5 m or 10° from the labelled object: only
one object is labelled per frame, so some of these follow real but unlabelled things
(other people, parked cars, poles), and the number is an upper bound on false tracks.

| recording | tracked (visible frames) | tracks on the object | tracks off the object per frame | track velocity vs camera range rate | sign right |
|---|---|---|---|---|---|
| pedestrian (`pms1000`) | 100 % (893) | 1.23 | 5.6 | −0.03 m/s (521 moving frames) | 95 % |
| cyclist (`bms1000`) | 98 % (759) | 1.47 | 6.0 | +0.06 m/s (514) | 96 % |
| car (`cms1000`) | 81 % (856) | 1.45 | 6.6 | +0.54 m/s (39; the car mostly crosses) | 74 % |

The cyclist loses a few points of coverage: it sometimes rides next to something
with a stronger echo, and a group wide enough to collect all of the cyclist's own
echoes occasionally takes it in. Wider gaps trade more coverage for fewer tracks
(all with `"spread"`):

| grouping of the cyclist | tracks on it | covered |
|---|---|---|
| seeded, 1 m / 1 m/s / 10° | 2.5 | 88 % |
| **seeded, 1 m / 2 m/s / 10° (default gaps)** | **1.25** | **86 %** |
| seeded, 1.5 m / 3 m/s / 10° | 0.9 | 84 % |
| chained (single linkage), 1 m / 1 m/s / 10° | 0.95 | 84 % |

Chaining (link any two detections within the gaps and follow the links) loses
more, because a chain can run from the cyclist into a neighbour. That is why the
default grows groups around a seed instead.

Reproduce: `raw_adc_awr1843.angle_method_errors`, `fit_calibration`,
`run_chain(..., cluster={})` (defaults) and `track_counts`.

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
(the library's default is 1e-6), so CFAR stays beta. Section 8 measures those
stricter settings on raw receiver noise instead. The 1e-2 result also leans on K,
measured from the same maps: told 3 looks fewer or more, CA-CFAR reads 0.65x or 1.11x.
OS and log-CFAR, which are built to be less masked by strong echoes nearby, pick up
slightly more of those real echoes, and also find slightly more of the labelled
objects.

### Results: tracks per object and false tracks

CFAR (CA, 1e-3), peaks, then the tracker in range-and-velocity mode (the maps have
no angle). A track is *on* an object when it falls inside the object's box widened
by 1 m and 1 m/s. Per labelled frame:

Grouped with the default `cluster_detections()` settings (since December 2026 its
`uncertainty="spread"`: a group's range and velocity error includes how spread out its
detections are). In brackets, the old default `uncertainty="member"` (each group keeps its
strongest echo's own error):

| sequence | objects | tracks per object, raw → grouped | object tracked, raw → grouped | tracks on no labelled object, raw → grouped |
|---|---|---|---|---|
| 2019-09-16-12-52-12 (cars) | 286 | 4.4 → 2.3 (2.0) | 97 → 96 % (93) | 2.2 → 1.4 (0.6) |
| 2019-09-16-12-55-51 (cars) | 273 | 4.1 → 2.3 (2.0) | 95 → 96 % (94) | 1.3 → 1.2 (0.6) |
| 2019-09-16-13-11-12 (cars) | 219 | 3.4 → 2.0 (1.4) | 91 → 93 % (92) | 7.9 → 5.6 (2.6) |
| 2020-02-28-12-16-05 (people, bikes) | 842 | 1.9 → **1.06** (1.07) | 95 → 95 % (95) | 0.44 → 0.46 (0.33) |
| 2020-02-28-12-17-57 (people, bikes) | 539 | 1.2 → 0.89 (0.86) | 80 → 82 % (77) | 0.34 → 0.34 (0.30) |
| 2020-02-28-13-08-51 (mixed) | 224 | 1.2 → 0.92 (0.82) | 76 → 83 % (71) | 2.0 → 1.2 (0.94) |
| 2020-02-28-13-11-45 (car, bike) | 142 | 2.8 → 1.4 (1.3) | 87 → 87 % (82) | 0.61 → 0.54 (0.27) |
| 2020-02-28-13-14-35 (car, bike) | 142 | 2.4 → 1.3 (1.3) | 94 → 94 % (89) | 0.38 → 0.46 (0.26) |

Grouping roughly halves tracks per object and keeps (or raises) coverage. People and
cyclists get about one track each; cars, longer than the 1 m range gap, still get about
two. **The price of the new default:** with only range and Doppler (no angle), the looser
group uncertainty lets the default tracker keep more tracks on unlabelled echoes, so
tracks on nothing barely fall for cars (0.6 with the old default). The tracker settings of
section 10 (merging and sidelobe blanking) bring them down to 0.04–0.17 per frame.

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

## 8. CFAR on real receiver noise: TI AWR1843 and KTH/SAAB

### Why this test

Section 7 could not test CFAR below a design rate of 1e-2, because real but unlabelled
echoes fill the CARRADA maps. The library's default is 1e-6: one noise cell in a million
should cross the threshold. To measure a rate that small you need cells that hold **nothing
but noise**, and many of them: to see about 10 false alarms at 1e-6 you must score about 10
million cells.

### Where to find pure noise

Both radars here watch slow things (people walking, a cyclist, a slow car) but can measure
much faster speeds. A map cell at a high radial speed cannot hold an echo of anything in the
scene, so it holds only receiver noise. That is the whole trick.

- **TI AWR1843 raw ADC** (Gao et al., the data of section 5): 8 virtual channels are summed
  into each map cell, so the noise in a cell behaves like an average of **K = 8** independent
  looks. K comes from the channel count (theory), never from the scored cells. Scored: speeds
  of 4.5 m/s or more, ranges 1.5–26 m, nothing within 2.5 m of the labelled object's range.
  This region was fixed before any rate was looked at. Three recordings (`bms1000`, `cms1000`,
  `pms1000`) set the method; a fourth (`pms2000`, downloaded afterwards) was kept **untouched for
  the CFAR rates** and scored once at the end. (It is not untouched in general: the close-objects
  work of section 9 had already used it.)
- **Saab 77 GHz radar** (KTH/SAAB, section 1): one channel, so K = 1; walking-people
  segments, speeds of 9 m/s or more; plain CFAR (no equalisation) along Doppler only (each
  segment has 5 range cells, too few to equalise across range).

Every rate comes with a Clopper-Pearson (exact binomial) 95 % confidence interval (the range of true
rates that could plausibly give the count we saw). The *ratio* is measured rate ÷ design rate:
1.0x is a perfect promise, 2x means twice as many false alarms as asked for.

### The first result was wrong, and why

Plain CA-CFAR ran hot on the AWR1843: **6.9x at 1e-4 and 34x at 1e-6**. The reason is in the
receiver, not in the maths: the noise floor is not flat across range. The anti-alias filter
rolls it off near the far edge, leakage lifts it near zero range, and a strong still
reflector's phase noise lifts its whole range column. CFAR's training ring spans 21 range
columns, so next to such an edge it averages in quieter columns and sets its threshold too low.

The fix, `equalise=True` (see [tutorial 2](tutorials/02_range_doppler_cfar.md)): divide each
range column by its median over Doppler, which flattens the floor, and raise the threshold by
exactly the amount the median's own noise needs (`cfar.gain_log_variance`).

### A second weakness: range columns whose noise has fewer than 8 looks (December 2026)

After equalising, the excess at strict settings was not spread evenly. Nine range columns
(5.1–5.8 m and 17.6–18.5 m, where strong still reflectors sit; 8.9 % of the scored cells) held
562 of the 2,979 CA false alarms at 1e-4 and 14 of the 53 at 1e-6. Inside them CA read
**2.40x / 4.40x / 5.98x** at 1e-4 / 1e-5 / 1e-6, everywhere else **1.01x / 1.02x / 1.63x**
(`cfar_noise.column_share`).

Why, from first principles: the sum of 8 channels' powers is Gamma(8) noise only if the 8
channels carry *equal and independent* noise. Over the whole map they do (the noise's own
roughness reads 8 looks, `test_awr1843_noise_is_eight_looks`), but in a strong reflector's
column part of the noise is shared, or sits mostly in one receiver. The sum then behaves like
fewer looks, and fewer looks means a heavier tail: with a threshold set for 8 looks, 7.5 looks
gives 2x the false alarms at 1e-6 and 7 looks gives 4x.

The improvement, `looks=` with `cfar.effective_looks` (opt-in; the defaults are unchanged):

1. In every range column, measure the channels' 8 x 8 noise covariance R from the column's own
   Doppler cells (zero-speed rows and cells above 3x the column median, i.e. targets, left out).
2. Its effective number of looks is `tr(R)^2 / tr(R^2)` (Satterthwaite's effective degrees of
   freedom): 8 for 8 equal independent channels, 1 for 8 copies of one signal. A finite sample
   inflates `tr(R^2)` by a known amount, which is subtracted (it needs the Doppler window's
   bin-to-bin correlation, which the pipeline knows).
3. A column gets its measured value only if it is clearly below 8 (more than 4 robust standard
   deviations of the map's columns); otherwise it keeps 8, so ideal noise is left alone.
4. In those columns the threshold is the one for a Gamma(looks) cell under test against
   Gamma(8) training cells (`cfar.alpha_cut_looks`: closed form for CA, quadrature for OS,
   the same simulated estimates as before for log). This is a **second-moment approximation**:
   a Gamma(K_eff) matches the noise's mean and spread, not its far tail. For unequal channels it
   under-corrects (one channel at 4x, seven at 1x: K_eff = 5.26, yet the true tail at that
   threshold is 1.41x / 5.38x / 27.3x the design rate at 1e-2 / 1e-4 / 1e-6, by direct integration,
   `test_matched_gamma_under_corrects_the_far_tail`; in simulation at 1e-3 8 looks read 9.6x,
   measured looks 3.2x, and balanced channels plus measured looks 0.89x, `simulated_looks_study`).
   Use it together with `cfar.balance_channels` (below).

Checks of the change:

- **Simulation** (white noise through the same chain, 1,500 frames, 18.5 M cells,
  `gao_simulated_false_alarms`): only 0.04 % of columns are adjusted; the counts are identical
  at 1e-5 and 1e-6, within one at 1e-4 and 0.01 % lower at 1e-2 (CA 0.95x / 0.90x / 0.92x /
  0.60x at 1e-2 / 1e-4 / 1e-5 / 1e-6, the last 11 alarms where 18.5 were expected, 95 % interval
  0.30–1.07; OS 0.81x and log 0.60x at 1e-6). The chain is slightly conservative on ideal noise,
  with or without the change.
- **Detections of real targets** (the labelled person, cyclist and car in every labelled frame
  of the three method recordings, 2,683 object-frames, flagged within 1 m of the labelled
  range at the default 1e-6, `gao_object_detections`): CA 2,459 before and 2,459 after, OS
  2,501 and 2,500, log 2,493 and 2,493.
- **Maths**: the new thresholds equal the old ones when the looks are equal, and for a Gamma(looks)
  cell match an independent Beta-distribution formula (CA) to 1e-8 (`tests/test_cfar_looks.py`).
  That is exact only for Gamma noise; see the approximation note in step 4.

### The bar (written before the results)

*Changed on 16 Dec 2026 by the owner, after the exams: see "Scope change" below round 3. The text
here is the bar as first written.*

Measured false-alarm rate within 2x of design at 1e-4 and at 1e-6, with the upper 95 % limit
also within 2x, on raw receiver noise from at least two different radars; the method fixed on
tuning recordings, then scored once on an untouched final-exam recording set per radar.
Intervals: the Clopper-Pearson (exact binomial) one treats every cell as independent; the **block
bootstrap** resamples whole units (1-second blocks of 30 frames for the AWR1843, whole
recordings for KTH/SAAB, whole takes for Glasgow), which stays honest when false alarms bunch.
The bar uses the larger of the two upper limits.

### Results: TI AWR1843, the three method recordings (tuning)

26,330,304 scored cells in 2,683 frames, 90 one-second blocks. Count / expected count, ratio,
and 95 % interval (Clopper-Pearson; block bootstrap):

| design rate | CA, 8 looks everywhere | CA, measured looks | OS, measured looks | log, measured looks |
|---|---|---|---|---|
| 1e-2 | 262,893 / 263,303: 1.00x | 0.98x | 0.98x | 0.99x |
| 1e-3 | 1.05x | 1.00x | 1.01x | 1.01x |
| 1e-4 | 2,979 / 2,633: 1.13x (1.09–1.17; 1.08–1.18) | 2,722: **1.03x** (1.00–1.07; 0.99–1.08) | 2,749: 1.04x (1.01–1.08; 1.00–1.09) | 2,761: 1.05x (1.01–1.09; 1.01–1.09) |
| 1e-5 | 347 / 263: 1.32x | 290: 1.10x | 302: 1.15x | 296: 1.12x |
| 1e-6 | 53 / 26.3: 2.01x (1.51–2.63; 1.44–2.61) | 42: **1.60x** (1.15–2.16; 1.14–2.09) | 39: 1.48x (1.05–2.02; 1.02–1.95) | 41: 1.56x (1.12–2.11; 1.10–2.05) |

With 8 looks everywhere OS reads 1.14x and 1.82x (1.34–2.42), log 1.15x and 1.94x (1.44–2.55) at
1e-4 and 1e-6. Plain CA (no equalisation): 6.85x and 33.8x. Measured looks were given to 11 %
of the frame-columns. Inside the nine reflector columns CA now reads 1.55x / 2.39x / 3.42x at
1e-4 / 1e-5 / 1e-6 (was 2.40x / 4.40x / 5.98x), elsewhere 0.98x / 0.98x / 1.42x.

**On the tuning recordings the 1e-6 bar is still missed**: the upper limits are 2.02–2.16x.

### Results: TI AWR1843, the final exam

The method was fixed (`equalise=True`, measured looks) before the exam was scored. Exam set:
`pms2000` (kept untouched for these rates since the first CFAR study) and four more recordings
of the same release, chosen from their labels only before any of their radar data was read
(at most 2 labelled objects per frame, label tracks slower than 4.5 m/s): `css1000`,
`pbms002`, `pbss000`, `pcms005`. 34,968,752 cells in 3,783 frames, 127 blocks. Scored once:

| design rate | CA | OS | log | CA, 8 looks everywhere (reference) |
|---|---|---|---|---|
| 1e-2 | 0.99x | 0.99x | 1.00x | 1.00x |
| 1e-3 | 1.04x | 1.09x | 1.09x | 1.08x |
| 1e-4 | 4,851 / 3,497: **1.39x** (1.35–1.43; 1.06–1.86) | 1.76x (1.71–1.80; 1.08–2.76) | 1.80x (1.76–1.85; 1.06–2.92) | 1.50x |
| 1e-5 | 3.84x | 7.09x | 7.74x | 4.27x |
| 1e-6 | 784 / 35.0: **22.4x** (20.9–24.1; 1.45–53.9) | 53.3x | 59.7x | 25.2x |

**The exam fails.** Almost all of it is one recording: `pcms005` (204 labelled frames, 1.7 M
cells) gave 723 of the 784 CA alarms at 1e-6 (7.3x at 1e-4), in its first two seconds. Looked at
afterwards: in those seconds its labelled car closes from 18 m to 12 m (about 4 m/s), and the
flagged cells lie mostly at 12–26 m and 4.6–8 m/s towards the radar, that is, the car's own
extended echo leaking past the 2.5 m gap into the "noise-only" cells. The label-based choice of recordings should have kept it out and
did not. So that part is a failure of the noise-only rule, not of the threshold, but it was
the rule fixed in advance, so the exam stands as scored. Per recording (CA, after the fact, not an
exam result): `pms2000` 1.04x / 1.66x at 1e-4 / 1e-6, `css1000` 1.08x / 1.03x, `pbms002`
1.11x / 2.98x, `pbss000` 1.11x / 1.84x. Even the four without that car pool to about 1.8x at 1e-6.

### Results: the second radar

- **KTH/SAAB 77 GHz** (one channel, K = 1, plain Doppler-only CFAR on walking-people segments,
  2,649,465 cells, 7 recordings): CA 1.05x / 1.21x / 1.53x / 2.00x at 1e-2 / 1e-3 / 1e-4 / 1e-5
  (1e-4: Clopper-Pearson 1.38–1.68, bootstrap over recordings 1.10–2.98); log 0.93x / 0.89x / 0.83x / 0.68x
  (1e-4: 0.73–0.95; 0.52–1.92). 1e-6 cannot be reached: 2.6 alarms would be expected.
- **University of Glasgow 5.8 GHz FMCW** (section 2; tried here as the second radar). One
  receiver, maps of 128 chirps (±12.4 m/s), people moving their limbs at no more than ~5 m/s.
  Noise-only rule fixed before any rate was seen: speeds of 8 m/s or more, range bins 10–117,
  nothing else excluded; subsets 1–6 to set the method, subset 7 (West Cumbria) kept untouched.
  On a fixed random sample of 25 takes per tuning subset (150 takes, 6,591 maps, 33.5 M cells)
  equalised CA reads **1.84x at 1e-2, 50.6x at 1e-4 and 2,664x at 1e-6** (OS and log worse).
  The cause is in the data: in many takes the fast cells hold narrow Doppler lines at fixed
  ranges (multiples of about 125 Hz), persistent signals rather than noise, and CFAR rightly
  flags them. The strongest line of a take's speed spectrum (`glasgow_doppler_line_db`) is 3 dB
  or more in 43 of the 150 takes (median CA ratio at 1e-4: 117x), 1–3 dB in 60 (32x) and under
  1 dB in 47 (2.0x). A take-level rule to drop the lined takes would still leave lines too weak
  to see but strong enough to dominate a 1e-6 count, so this radar cannot test 1e-6. Subset 7
  was not scored.
- **Others looked at:** RaDICaL (Illinois, raw ADC, CC BY): its smallest data files are
  15 GB, over the disk budget. Rad-R (raw ADC from a cascaded 77 GHz radar, CC BY 4.0): 200
  frames of 64 chirps per capture, a few million cells per capture, too few for a held-out
  1e-6 test. ColoRadar: behind a sign-in file share.

*Chance level* does not apply here (there is nothing to find, only noise to count).

### Round 2 (December 2026): a noise-only rule moving objects cannot fool, channel balancing, a fresh exam

The first exam was burned. Its five recordings joined the three method recordings as **tuning
data** (eight recordings), and a new, untouched exam was chosen. Every exam scoring is logged here:
first exam scored once (round 1, failed, above); second exam scored once (below), then re-analysed once for reporting only (fixed-detector mover flags and a labels-only bound; not re-scored, no decision changed). The full log, with the third exam, is at the end of round 3 below.

**1. A noise-only rule that a moving object cannot fool (rule v2, `GAO_REGION_V2`).** The first
rule only kept cells 2.5 m from each labelled object. Rule v2 leaves out every cell an object
could put echo energy into. It was written down before any rate was computed with it:

- *How fast its echo can be.* The object's ground speed s comes from its labels' positions over
  time (±5 and ±2 frames). Track ids are not used, because in this release they do not hold from
  frame to frame; that is why the first, label-based choice read 0 m/s for pcms005's car. No part
  of a walking person, a bicycle or a car moves faster than about 3 s (a swinging foot, the top of
  a wheel). So its echoes stay at radial speeds |v| ≤ 3 s + 0.5 m/s. Doppler aliasing folds that
  range back in, and beyond ±8.08 m/s every speed is reachable.
- *Where its echo can come from.* Its nearest part is at r − half its length (0.5 m for a person,
  2.5 m for anything else). A path that bounces via the object is longer, never shorter. So all of
  its echoes lie at ranges ≥ r − half length − 2.5 m. That region, at the reachable speeds, is
  left out, together with the old ±2.5 m gap.
- *Objects nobody labelled.* The radar's own detections fill this gap. Two kinds of flag from the
  default CFAR count as objects:
  - flags just below the scored band (2–4.5 m/s);
  - flags that move consistently between neighbouring frames (within 0.5 m of r + v·dt and
    0.5 m/s of v). Independent noise alarms almost never do that: the chance is about 2e-4 per
    alarm.

  The second kind was added after tuning data showed an unlabelled object in `pbms002`, moving
  away at 6 m/s 2.5–3.3 m from the radar, inside the scored band.

  These flags come from **one fixed detector** (equalised CA at 1e-6 with 8 looks) run on the
  un-balanced map, so every method and every `looks` setting is scored on the same cells. In the
  first scoring of the second exam they came from the map being scored (balanced), so the cells
  depended on the method; the re-analysis below fixes that. **Caution:** these are still the
  radar's own alarms. The cells they remove cannot be counted as independent of what is being
  measured, and they hold many alarms (tables below). So every result is also given for rule v2
  **from the labels alone**, a bound that does not lean on the radar.

On the tuning data the rule does what it must (CA at 1e-6, measured looks). `pcms005` reads 3
alarms where 0.69 are expected; under the old rule it read 723 (this count was taken before the
frame-to-frame check was added). `pbms002` reads 4 where 2.35 are expected, against 13 without
the frame-to-frame check. On simulated noise the radar's
checks remove 1.6 % of the cells and confirm no persistent mover (100 frames).

What the rule costs, from labels alone (`label_only_cells`):

- Tuning: 61.3 M cells under the old rule, 41.4 M under rule v2.
- Fresh exam: 83.1 M and 40.9 M.
- Recordings with nobody moving keep everything (`css1000`, `pbss000`). Busy ones keep 30–60 %.

**2. Why the reflector columns run hot, and the fix.** `reflector_column_diagnosis` compares four
reflector columns with four control columns (every 15th frame of the three method recordings):

- The noise's main direction across the 8 channels sits mostly on **one channel**: 82 % of it
  (median; 10–90 %: 44–92 %) against 33 % in the control columns.
- It does **not** line up with the reflector's own channel vector at zero speed. The alignment is
  0.087 in both groups, the level of chance.

So the cause is not the reflector's phase noise or transmit-to-receive leakage, which every channel
would see through the same steering phases. It is one channel carrying extra noise, and in 87 % of
frames some channel is more than 1.5 dB above the mean (2 % in the control columns). A sum of
unequal noise powers has a heavier tail than Gamma(8).

The fix, `cfar.balance_channels` (opt-in, the harness's `looks="balanced"`):

1. In the columns where `effective_looks` finds fewer than 8 looks, scale each channel so that its
   noise level (the median over the column's Doppler cells, targets trimmed) equals the mean.
2. Measure the looks again and pass them as `looks=`.

On the three method recordings (old noise-only rule, CA), the reflector columns read **1.15x /
1.54x / 2.14x** at 1e-4 / 1e-5 / 1e-6. With measured looks alone they read 1.55x / 2.39x / 3.42x,
and with 8 looks everywhere 2.40x / 4.40x / 5.98x. Overall CA reads 1.01x / 1.06x / 1.44x (1e-6:
38 alarms where 26.3 are expected, Clopper-Pearson 1.02–1.98, bootstrap 0.99–1.90). A simulation test checks
that a channel with four times the noise is brought back to the design rate.

**Round-2 tuning results** (eight recordings, rule v2 with the fixed-detector radar checks,
34,654,198 cells in 6,466 frames, 217 one-second blocks, the same cells for every column). Each
cell shows the ratio, then the 95 % Clopper-Pearson interval and the block-bootstrap interval:

| design rate | CA, 8 looks everywhere | CA, balanced | OS, balanced | log, balanced |
|---|---|---|---|---|
| 1e-2 | 1.00x | 0.99x | 0.99x | 0.99x |
| 1e-4 | 4,043 / 3,465: 1.17x (1.13–1.20; 1.12–1.21) | 3,626: **1.05x** (1.01–1.08; 1.01–1.09) | 1.07x (1.04–1.11; 1.03–1.11) | 1.05x (1.02–1.08; 1.01–1.09) |
| 1e-5 | 1.43x | 1.19x | 1.21x | 1.17x |
| 1e-6 | 74 / 34.7: 2.14x (1.68–2.68; 1.66–2.67) | 54: **1.56x** (1.17–2.03; 1.15–2.00) | 53: 1.53x (1.15–2.00; 1.11–1.95) | 54: 1.56x (1.17–2.03; 1.14–1.98) |

With 8 looks everywhere, OS reads 1.18x / 2.05x and log 1.19x / 2.05x at 1e-4 / 1e-6. (Before the
fixed-detector change the balanced column was scored on 36.0 M cells: CA 1.05x / 1.61x.)

- **Removed by the radar's own checks:** 6,742,410 cells, holding 775 CA alarms at 1e-4 (1.15x)
  and 40 at 1e-6 (5.9x) with balancing.
- **Labels alone** (41,396,608 cells, the bound): balanced CA 1.06x at 1e-4 (1.03–1.10;
  1.02–1.11) and 2.27x at 1e-6 (1.83–2.78; 1.38–3.50). With 8 looks everywhere: 1.19x and 3.09x.

Simulation through the same chain (white noise, 1,500 frames, balanced plus the radar's mover
checks): the checks remove 0.5 % of the cells and find no persistent mover. CA reads 0.95x / 0.90x /
0.92x / 0.60x at 1e-2 / 1e-4 / 1e-5 / 1e-6; OS reads 0.82x and log 0.60x at 1e-6. That is the
same as without the change.

The method was then frozen and committed (cf1aebd): `equalise=True`, `looks="balanced"`, rule v2.
(That version took the mover flags from the balanced map; see the re-analysis below.)

**3. The second final exam, scored once.** The rule for choosing it was written from labels only,
before any of its radar data was read: every recording of the release whose radar data had never
entered a CFAR rate and that has at least 600 labelled frames. That gives 12 recordings
(`GAO_EXAM2_SEQUENCES`): `pms3000`, `mlms000`, `mlms001`, `pcms001`, `bm1s007`, `cm1s003`,
`mlms003`, `pbms004`, `pcms002`, `bcms000`, `mlms006` and `pbms007`. Under rule v2 they hold
33,065,490 cells in 10,716 frames (360 blocks). Scored once:

| design rate | CA | OS | log |
|---|---|---|---|
| 1e-2 | 1.02x | 1.02x | 1.02x |
| 1e-3 | 1.05x | 1.07x | 1.06x |
| 1e-4 | 3,890 / 3,307: **1.18x** (1.14–1.21; 1.13–1.22) | 1.19x (1.15–1.23; 1.15–1.23) | 1.18x (1.14–1.22; 1.13–1.23) |
| 1e-5 | 1.22x | 1.27x | 1.23x |
| 1e-6 | 70 / 33.1: **2.12x** (1.65–2.67; 1.62–2.63) | 71: 2.15x (1.68–2.71; 1.63–2.68) | 70: 2.12x (1.65–2.67; 1.64–2.63) |

The alarms are spread across recordings and blocks (the bootstrap interval is no wider than the
Clopper-Pearson one), unlike the first exam's single car.

*Re-analysis for reporting* (after an independent review; logged in the exam log; it changes no
decision and the exam was not re-scored for pass or fail). Mover flags from the fixed detector on
the un-balanced map: 32,309,460 cells. CA reads 1.18x at 1e-4 (3,803 alarms where 3,231 are
expected; Clopper-Pearson 1.14–1.22, bootstrap 1.13–1.22) and **2.10x at 1e-6** (68 where 32.3
are expected; 1.63–2.67, 1.60–2.63). OS reads 1.19x / 2.14x and log 1.18x / 2.10x.

- **Removed by the radar's checks:** 8,476,684 cells, holding 1,979 CA alarms at 1e-4 (2.3x)
  and 832 at 1e-6 (98x). Those cells hold real movers the labels miss, or alarms the rule removed
  because they were alarms; the data cannot tell the two apart.
- **Labels alone** (40,786,144 cells, the bound): CA 1.42x at 1e-4 (Clopper-Pearson 1.38–1.45,
  bootstrap 1.26–1.62) and **22.1x at 1e-6** (20.7–23.6; 10.5–36.9). OS reads 1.60x / 36.9x and
  log 1.57x / 36.1x.

So **at 1e-4 the exam is within 2x, upper limits included, in every version**, the labels-only
bound included. **At 1e-6 it fails in every version**: 2.1x with the radar's checks, 22x
without them. Without the radar's checks, unlabelled movers dominate; with them, the far tail
of this receiver's noise is still heavier than the model, even after equalising and balancing.

**4. A second radar.** None that can be reached qualifies:

- **Rad-R** (Hugging Face `radr-anon-2026/radr`, CC BY 4.0, 2.4 GB, raw IQ of a 4-chip cascaded
  77 GHz radar, 16 receivers) was downloaded and checked (`radr_capture_summary`). Every capture's
  speed spectrum carries lines 6–25 dB above its median, and 3–8 % of the non-zero-speed cells sit
  more than 13 dB above the median (thermal noise: about 1e-8). These are persistent signals, not
  noise. With 200 frames of 64 chirps per capture there would also be too few cells. The file was
  deleted after the check; re-download it to repeat.
- **RaDICaL** (Illinois Data Bank) answers 403 from here.
- **ColoRadar** sits behind a sign-in file share.
- **RADIal** (Valeo; raw ADC on Google Drive, readable member by member) is reachable. It is a
  moving car's radar with Doppler-division multiplexing, so every Doppler bin holds a copy of the
  moving world. No rule fixed in advance could pick noise-only cells there without modelling the
  whole scene, so it was not used.
- **Glasgow** (above) and **KTH/SAAB** (too few cells) were tried before.

### Round 3 (December 2026): where the last alarms at 1e-6 come from

Round 2's best method (equalised, channels balanced, measured looks) read 1.56x at 1e-6 on the
tuning data and 2.10x on the second exam. Before changing anything, round 3 asked *where* the extra
alarms come from. Everything in parts 1-4 uses only the eight round-2 tuning recordings, rule v2 with
the fixed-detector checks, and the same 34,654,198 cells as round 2 (CA reproduces round 2's 3,626
alarms at 1e-4 and 54 at 1e-6 exactly).

**1. The tail, measured against theory.** A CFAR compares each cell with a threshold set for a
design rate. Moving the design rate from 1e-1 down to 1e-7 traces out the whole tail of the test
statistic. Measured alarms ÷ expected alarms (balanced CA):

| design rate | 1e-1 | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 3.2e-6 | 1e-6 | 3.2e-7 | 1e-7 |
|---|---|---|---|---|---|---|---|---|---|
| measured ÷ expected | 0.99 | 0.99 | 1.00 | 1.05 | 1.19 | 1.32 | 1.56 | 1.46 | 1.15 (4 alarms) |

The tail matches theory down to 1e-4 and is too heavy beyond it. A second check leaves the CFAR out
altogether: divide each cell by the median of its own range column (a nearly exact noise level, from
about 240 cells) and compare the result with the Gamma(8) tail directly (columns with 8 looks only).
At tail probabilities of 3e-2 / 8e-4 / 6e-5 / 2.4e-6 / 5e-7 the measured tail is 1.00 / 1.07 / 1.21 /
1.41 / 1.67x the Gamma(8) one. So the excess is in the data, not in the CFAR's training estimate.

**2. Where the alarms are.** The 54 alarms at 1e-6 (34.7 expected, so 19.3 too many), sorted into
causes that do not overlap (expected = cells of that kind x 1e-6; a *persistent hot cell* is one whose
level relative to its CFAR training ring, averaged over its whole recording, is 1.05x or more,
`cfar_noise.long_term_level`; the second row is the reflector columns of section 8 and their
neighbours):

| cause | alarms | expected | ratio | extra alarms | share of the extra |
|---|---|---|---|---|---|
| persistent hot cell (64,229 cells) | 8 | 0.1 | 125x | +7.9 | 41 % |
| within 2 range bins of a column with fewer than 8 looks | 13 | 5.7 | 2.3x | +7.3 | 38 % |
| 1.5-8 m, everything else | 12 | 9.1 | 1.3x | +2.9 | 15 % |
| 8-26 m, everything else | 21 | 19.8 | 1.06x | +1.2 | 6 % |

At 1e-5 (411 alarms, 346.5 expected) the shares are 35 % / 42 % / 22 % / 1 %. Far from the strong
still reflectors (8-26 m) the receiver's noise keeps the promise. Other ways of cutting the same alarms:

- *By recording:* six of the eight read 1.4x or more; no single recording carries the excess.
- *By speed:* 2.2x at 4.5-5.5 m/s (where the hot cells are), 1.3-1.45x faster.
- *By frame:* every alarm at 1e-6 is in a different frame (0.15 frames with two were expected), so
  these are not bursts of interference. At 1e-5, 36 frames hold two or more (13.8 expected).
- *By channel:* the alarms look like noise across the 8 channels. The best single direction captures
  41 % of an alarm cell's power (median; random noise cells: 39 %; an echo from one direction: up
  to 100 %), and the alarms point in every direction.
- *Persistence:* 12 of the 54 have a strong cell (above the 1e-3 threshold) within two bins in a
  neighbouring frame; about 5 would by chance. Four of the 12 are hot cells and three sit in the
  reflector columns.

**3. What the hot cells are.** In `pms2000`, `pbms002` and `pbss000` (more weakly in `pms1000` and
`pcms005`; three recording days) the cells at 3.79 m and -4.9 to -5.1 m/s sit 7-38 % above their ring
for the whole recording. Their channel pattern is steady: one direction holds 47 % of their power
(noise: 12.5 %), so it is a real signal arriving from one direction. It does not move: its range
and speed stay fixed for 30 seconds. It does not line up with the strong still reflector in the same
range bin (alignment 0.11; chance 0.125), so it is not that reflector's own sideband. It is a fixed
spur or something steady that vibrates or rotates; the data cannot tell which. Either way it is not
receiver noise, and a CFAR is right to flag it.

The plan for this round was: if most of the excess came from real, unlabelled objects, stop and
fix the noise-only rule instead. Here the persistent signal is 41 % of the excess (not most), and it
is not a moving object, so round 3 went on with the second cause.

**4. The improvement: balance the neighbouring columns too** (`cfar.balance_channels(...,
neighbours=2)`, opt-in; `cfar_noise.GAO_BALANCE_NEIGHBOURS`). The range FFT uses a Hann window. A
window turns anything that sits in one range bin into a main lobe five bins wide (the bin and two
on each side). So the extra noise of one receiver in a strong reflector's column leaks into the
columns next to it, too weakly there for `effective_looks` to flag them. Measured (every 10th frame):
the noisiest channel's level is 1.88x the channels' mean in a flagged column, 1.25x one column away,
1.16x two away and 1.14x further out (that last value is only the estimate's own scatter). Balancing
two columns either side of each flagged column, each with its own channel levels, treats the whole
main lobe. Neighbours = 2 comes from the window's shape, not from trying values.

Also tried (iteration 1) and **rejected**: a per-cell history (a "clutter map"): each cell's running
median of its own CFAR statistic over earlier frames, the map divided by it where it is clearly
raised. It removed 4 of the 54 alarms at 1e-6, but the labelled people, cyclist and car were found in
8,674 of 9,235 object-frames instead of 8,927 (2.7 % fewer): people who walk back and forth at the
same ranges and speeds look "persistent" too. It would also hide steady real signals, the wrong job
for a noise test.

**5. Before and after on the tuning data** (iteration 2; same 34,654,198 cells; ratio, then the
Clopper-Pearson and block-bootstrap 95 % intervals):

| design rate | CA before | CA after | OS before | OS after | log before | log after |
|---|---|---|---|---|---|---|
| 1e-4 | 3,626: 1.05x (1.01-1.08; 1.01-1.09) | 3,631: 1.05x (1.01-1.08; 1.01-1.09) | 3,715: 1.07x | 3,743: 1.08x (1.05-1.12; 1.04-1.12) | 3,635: 1.05x | 3,639: 1.05x (1.02-1.08; 1.01-1.09) |
| 1e-5 | 411: 1.19x | 408: 1.18x | 418: 1.21x | 418: 1.21x | 405: 1.17x | 402: 1.16x |
| 1e-6 | 54: 1.56x (1.17-2.03; 1.15-2.00) | 49: **1.41x** (1.05-1.87; 1.02-1.83) | 53: 1.53x (1.15-2.00; 1.11-1.95) | 46: **1.33x** (0.97-1.77; 0.97-1.70) | 54: 1.56x (1.17-2.03; 1.14-1.98) | 46: **1.33x** (0.97-1.77; 0.95-1.74) |

From the labels alone (41,396,608 cells, the bound): CA 2.27x → 2.17x at 1e-6. At 1e-4 the change
adds 4-28 alarms (0.1-0.8 %), well inside the intervals.

After the change, range bin 17 (the hot cells) holds 8 of CA's 49 alarms where 0.5 are expected:
7.5 of the 14.3 extra (52 %).
**About half of what is left is that persistent signal**, which belongs in the noise-only rule,
not in CFAR. Everywhere else CA reads 41 alarms where 34.1 are expected (1.20x).

Checks of the change:

- *Detections of real targets* (every labelled frame of the eight tuning recordings, flagged within
  1 m of the labelled range at the default 1e-6, as `gao_object_detections`; 9,235 object-frames): identical with and without neighbours for every
  method: CA 8,927, OS 8,972, log 8,967.
- *Simulated white noise* (1,500 frames through the same chain with the radar's mover checks,
  18.4 M cells): the counts at 1e-6 are identical with and without neighbours (CA 11, OS 15, log 11
  where 18.4 are expected: 0.60x / 0.82x / 0.60x, slightly conservative as before), and at 1e-4 they
  change by at most one alarm (CA 1,664 → 1,665, 0.91x).
- *The coherent-column guard:* with `signal_gate`, a coherent echo's column is not flagged, so there
  is nothing to grow from and the cube is the same with and without neighbours
  (`tests/test_cfar_looks.py`). A simulated channel at 2x in the columns next to a flagged one runs
  1.50x at 1e-3 with the flagged column balanced alone and 1.18x with neighbours = 2.

**6. A second radar: the round-3 search.** Every host was checked from here (HTTP status in
brackets). No dataset qualifies: each needs unprocessed complex data, a noise-only region fixed by
physics or labels, no strong spurs, and about 10 million noise-only cells.

| dataset | radar | reachable? | verdict |
|---|---|---|---|
| RaDelft (4TU) | TI 4-chip cascade, moving car | page yes (200); files need an access request form | needs a request (owner) |
| K-Radar | 4D radar on a moving car | GitHub 403 here; the data is shared on request | needs a request (owner); a moving car, so no simple noise-only rule |
| HuPR | two TI IWR1843 boards | Hugging Face, gated (institutional request) | needs a request; same chip family as the AWR1843, a weak second radar at best |
| MMVR | indoor, MERL | Zenodo 403 here | its paper describes processed heat maps, not complex data |
| mmBody | Arbe 4D imaging radar | OneDrive (403 here) | point clouds only |
| RT-Pose (Hugging Face `tkwer/RT-Pose`) | TI 4-chip cascade (AWR2243), still radar, people | yes, raw ADC, 3.8 GB per sequence | the fastest speed it can measure is about 1.2 m/s (12 transmitters take turns, 65 µs per chirp), slower than a walking person's limbs, so no speed band is free of the person: no noise-only region |
| Radatron | TI cascade | EPFL FTP host does not answer | unreachable |
| RADDet | TI AWR1843 (same chip) | Google Drive closed; OneDrive 403; raw ADC on Baidu (account) | weak second radar anyway; unreachable |
| ColoRadar sample (Hugging Face `Voxel51/ColoRadar-Sample`) | TI cascade + AWR1843, handheld | yes | raw ADC samples left out of this copy (heat maps only); the original still needs a sign-in |
| Indoor FireRescue (Hugging Face `yysd123/indoor_mmwave`) | TI cascade, carried through buildings | yes, 2-5 GB zips | a moving radar sees the still world at many speeds, and 16 chirps per frame give a short speed axis: no noise-only region |
| Gesture radar (Hugging Face `otsol/wearable-mmwave-radar-dataset`) | 60 GHz, 3 receivers | yes | fastest speed it can measure is 2.1 m/s, about a moving hand's: no noise-only region |
| RaDICaL, ColoRadar (originals) | | 403 / sign-in (as in round 2) | unreachable |

**7. The third exam: the rule, written before any of its radar data was read** (2026-12-16 14:11
CST). Every recording of the release (22 in all) whose radar data had never entered a CFAR rate:
not the eight tuning recordings and not the twelve of the second exam. That leaves exactly two,
`cm1s000` and `cm1s014` (`GAO_EXAM3_SEQUENCES`), with a car in every labelled frame and only 88 + 137
labelled frames. From the labels alone rule v2 leaves about 0.70 million cells. **This was known
before scoring: at 1e-6 about 0.7 alarms are expected, and even zero alarms would leave an upper
95 % limit of 5.3x the design rate. The third exam cannot pass 1e-6 whatever happens**; it can test
1e-4 (about 70 alarms expected). Method frozen before scoring: equalise, channels balanced in the
flagged columns and two columns either side, measured looks, rule v2 with the fixed-detector checks,
CA / OS / log, design rates 1e-2 to 1e-6, bootstrap over 1-second blocks. Scored once.

**8. The third exam, scored once** (2026-12-16 15:32 CST, code of the freeze commit 537e28f). Rule v2 with
the fixed-detector checks leaves 575,420 cells in 225 frames (8 blocks, 7 with scored cells; so few blocks make
the bootstrap interval rough). Ratio, then the Clopper-Pearson and block-bootstrap 95 % intervals:

| design rate | CA | OS | log |
|---|---|---|---|
| 1e-2 | 1.00x | 0.99x | 1.00x |
| 1e-3 | 0.97x | 0.99x | 0.97x |
| 1e-4 | 64 / 57.5: **1.11x** (0.86-1.42; 0.61-1.55) | 61: 1.06x (0.81-1.36; 0.61-1.56) | 61: 1.06x (0.81-1.36; 0.59-1.48) |
| 1e-5 | 9: 1.56x (0.72-2.97) | 9: 1.56x | 8: 1.39x |
| 1e-6 | 1 / 0.58: 1.74x (0.04-9.68; 0.00-5.34) | 1: 1.74x | 1: 1.74x |

From the labels alone (696,384 cells): CA 1.12x at 1e-4 (0.89-1.40; 0.71-1.49) and 1 alarm at 1e-6
where 0.7 are expected. The radar's checks removed 120,964 cells holding 14 CA alarms at 1e-4 and none
at 1e-6.

*A gap between the rule and what was run.* The rule says the detector runs over every frame of each
recording in order, but only the 225 labelled frames were downloaded and run. The counts are the same
as if every frame had been run, for three reasons: the harness skips unlabelled frames anyway (they
are never scored); the radar's mover checks pair a frame only with the frames whose id is one higher
or lower, so a missing unlabelled frame means no partner, exactly as when it is skipped; and the frozen
method keeps no history from frame to frame (the per-cell history was rejected), so earlier frames
cannot change a later frame's threshold. One thing does depend on it: the bootstrap's 1-second blocks
were cut from the labelled frames (30 labelled frames per block), and the labelled frames have gaps
(one in `cm1s000`, three in `cm1s014`), so a few blocks span more than one second.

So **at 1e-4 the third exam passes**, upper limits included (1.48-1.56x for every method), the third
untouched set in a row to do so. **At 1e-6 it cannot decide anything**: one alarm where 0.6 were
expected is consistent with anything from 0.04x to 9.7x. As written down before scoring, this exam
was too small for 1e-6; the 1e-6 promise on this radar stays unproven (round 2's exam: 2.10x).

**Exam log** (every scoring of an exam, in order; none was ever re-scored for pass or fail):

1. First exam (`GAO_EXAM_SEQUENCES`, round 1): scored once; failed (22.4x at 1e-6, a car let in by
   the old rule). Now tuning data.
2. Second exam (`GAO_EXAM2_SEQUENCES`, round 2): scored once (2.12x at 1e-6, 1.18x at 1e-4); then
   re-analysed once for reporting only (fixed-detector flags, labels-only bound; 2.10x). It was not
   scored with the round-3 method: that would not be an exam any more.
3. Third exam (`GAO_EXAM3_SEQUENCES`, round 3): scored once (above).

The release has no more unused recordings: **a fourth AWR1843 exam would need new recordings.**

### Scope change (16 Dec 2026, owner decision): the stable bar moves to 1e-3, 1e-4 and 1e-5

**The new bar.** The measured false-alarm rate must be within 2x of the design rate, upper 95 % limit
included (the larger of the Clopper-Pearson and block-bootstrap limits), at **1e-3, 1e-4 and 1e-5**.
The result at 1e-6 is still measured and **reported, but no longer required**. Every other stable box
stays as it was: two different radars, the method fixed on tuning recordings, and an untouched exam
scored once. The bar above, "written before the results", is kept as it was so the history stays
readable.

**Why.** A design rate is a promise *per cell*, and a map has many cells. The default AWR1843 map has
255 speed bins x 128 range bins = 32,640 cells, so the number of false alarms per frame is roughly
32,640 x the design rate:

| design rate | false alarms per frame (32,640 cells) | at 30 frames per second |
|---|---|---|
| 1e-3 | about 33 | about 1,000 per second |
| 1e-4 | about 3 | about 100 per second |
| 1e-5 | about 1 every 3 frames | about 10 per second |
| 1e-6 | about 1 every 31 frames | about 1 per second |

RadarBench is mostly used on short-range radars (a few to a few hundred metres) with a tracker after
the CFAR. A tracker only believes an object after it has been seen in several frames in a row at
consistent positions, and single noise alarms almost never line up like that, so such systems
typically run their CFAR at about 1e-4 to 1e-5 and let the tracker remove the rest: a lower
threshold finds weaker objects. A design rate of 1e-6 is the convention of long-range surveillance
radars, which have far more cells per scan and often report detections without a tracker. So 1e-3 to
1e-5 is where RadarBench's promise matters most.

**This change came after the exams.** It was decided after seeing the second exam fail at 1e-6. The
results at 1e-3 and 1e-5 were part of the second exam's grid of design rates, written down and scored
once with the rest (nothing was chosen using them), and the third exam was scored before this change.
Still, a bar moved after a failure deserves suspicion; judge for yourself.

**The evidence under the new bar** (TI AWR1843; ratio, then the Clopper-Pearson and block-bootstrap
95 % intervals):

| exam | design rate | CA | OS | log |
|---|---|---|---|---|
| second (12 recordings, round-2 method, scored once; fixed-detector re-analysis, 32,309,460 cells) | 1e-3 | 1.05x (1.04-1.06; 1.04-1.07) | 1.07x (1.06-1.08; 1.05-1.08) | 1.06x (1.05-1.07; 1.04-1.08) |
| | 1e-4 | 1.18x (1.14-1.22; 1.13-1.22) | 1.19x (1.15-1.23; 1.15-1.23) | 1.18x (1.14-1.22; 1.13-1.23) |
| | 1e-5 | 1.23x (1.11-1.36; 1.11-1.35) | 1.28x (1.15-1.40; 1.14-1.41) | 1.24x (1.12-1.37; 1.11-1.37) |
| third (2 recordings, round-3 method, scored once; 575,420 cells) | 1e-3 | 0.97x (0.90-1.06; 0.87-1.06) | 0.99x (0.91-1.07; 0.88-1.10) | 0.97x (0.89-1.05; 0.86-1.07) |
| | 1e-4 | 1.11x (0.86-1.42; 0.61-1.55) | 1.06x (0.81-1.36; 0.61-1.56) | 1.06x (0.81-1.36; 0.59-1.48) |
| | 1e-5 | 1.56x (0.72-2.97; 0.14-3.47) | 1.56x (0.72-2.97) | 1.39x (0.60-2.74) |

The second exam's first scoring (flags from the balanced map, 33,065,490 cells) read 1.22x / 1.27x /
1.23x at 1e-5, upper limits 1.35-1.40x. So **on this radar the new bar is met by the second exam at
all three rates, upper limits included (at most 1.41x)**. The third exam agrees at 1e-3 and 1e-4 and
is **undecided at 1e-5**: with 5.8 alarms expected its interval reaches 3x. The second exam was scored
with round 2's method; round 3's neighbour balancing changes the tuning counts at 1e-3 to 1e-5 by
under 1 %.

**The caveat, plainly.** This pass leans on the radar's own mover checks (rule v2's flags of movers the
labels missed) to leave out cells holding moving or reflecting things. From the labels alone the
second exam reads 1.08x at 1e-3 and 1.42x at 1e-4 (upper limit 1.62x, still a pass) but **3.43x at
1e-5** (3.25-3.61; 2.11-5.04): a fail. Those removed cells hold real movers the labels miss, or alarms
the checks removed because they were alarms; the data cannot tell the two apart.

**At 1e-6: reported, not validated.** The second exam gives 2.10x (upper limit 2.67x); the round-3
method is not exam-tested there (the third exam was too small).

**Status: still beta.** The box left open is a second, different radar: no reachable public dataset
qualifies (round 3, part 6). The access-request options are RaDelft, K-Radar and HuPR.

### Failures, honestly

- **At the default 1e-6 the promise is not kept within 2x on this radar.** The second exam reads
  2.12–2.15x (upper limits 2.63–2.71x). With round 3's neighbour balancing the tuning data read
  1.33–1.41x (upper limits 1.77–1.87x, the larger of the Clopper-Pearson and bootstrap limits), but no exam has tested that: the third exam was too small
  to say anything at 1e-6 (one alarm, 0.6 expected), and the release has no unused recordings left.
  The first exam failed for a different reason, a car that the old noise-only rule let in.
- **At 1e-4 the promise is kept**: the second exam reads 1.18–1.19x (upper limits 1.21–1.23x), the
  third 1.06–1.11x (upper limits 1.48–1.56x).
- **About half of the excess left at 1e-6 is not noise.** A few cells at a fixed range and speed (3.79 m,
  about -5 m/s) hold a steady signal from one direction in several recordings (round 3, part 3).
  CFAR is right to flag it; it belongs in the noise-only rule. A per-cell history that would have
  absorbed it cost 2.7 % of the real detections and was rejected.
- **No second radar can be tested.** The Glasgow and Rad-R radars' fast cells carry persistent
  lines. KTH/SAAB has too few cells. RaDICaL and ColoRadar cannot be reached from here. RADIal
  has no noise-only cells that a fixed physical rule could pick.
  Round 3 checked a dozen more (part 6): those with raw data either measure too slow a speed range
  to leave noise-only cells (RT-Pose, 1.2 m/s) or move; RaDelft, K-Radar and HuPR need an access
  request that only the owner can make.
- **Rule v2 costs cells**: about half of a busy recording's cells. It still trusts the labels
  and the radar's own detections to find every mover. A mover that is never labelled, never
  flagged below 4.5 m/s, and never flagged twice in a row could still slip through.
- **The radar's own mover checks are not independent of the count.** They remove cells around
  repeated or near-band alarms, and those cells hold many alarms (exam: 832 CA alarms at 1e-6 in
  8.5 M cells). The labels-only bound reads 22x at 1e-6 on the exam.
- **`looks=` is a second-moment approximation.** For unequal channels it under-corrects the far
  tail (one channel at 4x: 27x at 1e-6 at the matched threshold). Use it with `balance_channels`.
- **Measured looks can hide a real target.** A weak echo spread along a column, seen by every
  channel alike (a small drone's body line inside its own rotor-spread column), lowers the
  column's measured looks and raises its threshold. In simulation (`simulated_looks_study`) a point target
  in that column dropped from 12.5 % detected (8 looks) to 0.5 % (measured looks) and 1.0 %
  (balanced). The opt-in `effective_looks(..., signal_gate=0.5)` keeps 8 looks where the excess is
  spread over the channels, as a coherent echo's is: the target is back at 12.5 %. Extra noise
  in one channel still gets corrected: 0.89x at 1e-3 with balancing, against 9.6x with 8 looks.
  On the three method recordings the gate costs a little: balanced CA 1.03x / 1.09x / 1.60x at
  1e-4 / 1e-5 / 1e-6, against 1.01x / 1.06x / 1.44x without it. Real labelled targets are found
  as often either way (2,458 of 2,683 object-frames; 2,459 with 8 looks).
- **Edge cells:** the `looks=` factor is computed for the full training ring and applied to cells
  whose ring is cut short by an edge or the notch, an approximation there.
- **Plain CFAR (the default, `equalise=False`) runs 7–34x hot on this receiver.** Use
  `equalise=True` (and `looks=`) on real raw data.
- **CARRADA's archived maps can't pin strict rates:** with K = 28 measured on other sequences
  (held out), the equalised CFAR is conservative there, but unlabelled echoes still set a floor.

So CFAR **stays beta**. Under the bar as changed on 16 Dec 2026 (1e-3, 1e-4 and 1e-5 within 2x,
upper limit included; 1e-6 reported only), this radar's second exam passes, leaning on the radar's own
mover checks. To become stable CFAR still needs a second radar: a multi-channel raw-data recording,
from a still radar, with no persistent spurs, and with at least ~10 million (better ~30 million)
noise-only cells, scored once on an untouched exam. Then an independent review.

Reproduce: `radarbench.validation.cfar_noise`. Round 1: `gao_false_alarms` (tuning:
`gao_sequences()`; first exam: `gao_exam_sequences()`, `looks="measured"`), `column_share`,
`gao_simulated_false_alarms`, `gao_object_detections`, `kth_false_alarms`, and `glasgow_false_alarms`
with `glasgow_sample` and `glasgow_doppler_line_db`. Round 2: `gao_false_alarms(...,
looks="balanced", region=GAO_REGION_V2)` on `gao_tuning2_sequences()` and `gao_exam2_sequences()`,
`label_only_cells`, `reflector_column_diagnosis`, `gao_simulated_false_alarms(reach=True)`,
`simulated_looks_study` and `radr_capture_summary` (the fixed-detector re-analysis and the
labels-only bound are the `radar_removed` and `labels_only` entries of `gao_false_alarms`). The checks are in `tests/test_validation_cfar_noise.py` (full counts with
`RADARBENCH_SLOW=1`) and `tests/test_cfar_looks.py`. Round 3: `gao_false_alarms(..., looks="balanced",
region=GAO_REGION_V2, balance_neighbours=GAO_BALANCE_NEIGHBOURS)` on `gao_tuning2_sequences()` and
`gao_exam3_sequences()`, `long_term_level`, and `gao_object_detections(..., balance_neighbours=2)`; the cause
table was built from a dump of the tuning maps (scripts kept outside the package). The exam recordings are read from
`$RADARBENCH_DATA_DIR/gao_exam/`, `gao_exam2/` and `gao_exam3/` (same layout as `gao_rawadc`; the second
and third sets' frames are re-saved as compressed MAT files; the third holds only its labelled frames). Full runs take 30–60 minutes per setting on one core.

## 9. Two objects closer than a beamwidth: TI AWR1843, camera truth

### Why this test

An array of antennas forms a *beam*: the range of angles it cannot tell apart, about
wavelength ÷ array width. For the AWR1843's 8-element virtual array that is **14.3°**. Two
objects at the same range and speed, less than a beam apart, land in the same range-Doppler
cell, and an ordinary beam scan (Bartlett) sees **one** broad peak between them. The
"super-resolution" methods (MUSIC, root-MUSIC, ESPRIT, IAA, maximum-likelihood refinement)
claim to separate them. Section 6 checked them only on one object at a time.

### The data and the truth

The multi-object recordings of the Gao et al. release (people and cyclists walking and riding
together; truth from the camera). A frame counts when two labelled objects are within two range
bins (0.45 m) and 0.5 m/s of each other, both moving, and **2–14° apart**: 246 pairs in 234
frames, median 5.5° apart. They come from only **19 distinct object pairs** (most from one
crowded recording), and the same two people in 30 frames are not 30 independent tests, so
confidence intervals are given both ways.

Two corrections were fitted on data that is **not** scored:

1. **Channel phase.** Each receiver adds its own small phase error (here a ±10° zigzag), which
   looks like a faint copy of every target at a mirrored angle: exactly the "second source" a
   super-resolution method loves to report. It is measured on single objects of a *different*
   recording.
2. **Camera-to-radar angle map.** The two sensors don't point exactly the same way; the offset
   is fitted on isolated single objects only, never on the pairs.

"Resolved" means the method returns two angles, each within 3° of a different true angle.
*Chance* = the same score against the true pair shifted by a random angle (same separation).

### Results

Snapshots from the 27 strongest range-Doppler cells around the pair, with the channel phase
correction:

| method | both angles within 3° | 95 % CI (frames) |
|---|---|---|
| Bartlett (beam scan) | 0.01 | |
| MVDR | 0.10 | |
| MUSIC | 0.23 | |
| IAA | 0.11 | |
| root-MUSIC | 0.48 | |
| ESPRIT | 0.54 | |
| unitary ESPRIT | 0.60 | 0.54–0.66 |
| **IAA + ML refinement with split starts** (`refine=True`) | **0.64** | 0.58–0.70 (by object pair: 0.43–0.78) |
| *chance* | *≤ 0.07* | |

The split starts are new (see [angle finding](angle_finding.md)): IAA often merges a close pair
into one middle peak plus a spurious far one, and plain ML refinement, a local search, could not
escape that. Trying "this peak might be two" as an extra starting point took IAA + ML from 0.11
to 0.64.

### Failures, honestly

- **It depends on non-default settings.** With the pipeline's default 3 × 3-cell snapshots,
  IAA + ML reaches 0.35; without the channel phase correction (27 cells, 3°) 0.30.
- **Only 19 independent object pairs**, mostly from one recording. Counted by object pair, the
  95 % interval is 0.43–0.78: wide.
- **One recording (`pbms007`) reaches only about 0.2.**
- **Counting the objects fails.** MDL (the standard rule for "how many sources are there?")
  says two or more in 87–98 % of frames, because each person's limbs look like extra sources.
  The scores above were told "two".
- **The camera caps the score.** Even single isolated objects are within 3° of the camera only
  64 % of the time, so a perfect method could not reach 1.0.
- **No untouched final-exam recording** was kept back.

So this **stays beta**.

Reproduce: `radarbench.validation.two_target_angle`; `tests/test_validation_two_target_angle.py`.

## 10. Tracking on CARRADA, TI AWR1843 and RadarScenes

### Why this test

Sections 6 and 7 left the tracker with two problems: cars got about two tracks each, and there
were 0.3–2.6 tracks on nothing per frame. Three optional tracker features target them (see
[tracking, section 11c](tracking.md#11c-parts-ghosts-and-spurs)), all **off by default**:
merging tracks that move together as one rigid object (`merge_range`), not starting tracks from
echoes much weaker than another at the same Doppler (sidelobe blanking, `sidelobe_db`), and a
range-rate test (`range_rate_check`). Settings (merging within 5 m and 1 m/s, blanking 6 dB
weaker, 5-of-6 confirmation, grouping with `uncertainty="spread"`;
`carrada.ROBUST_TRACKING`) were chosen on three CARRADA sequences and then applied unchanged to
everything else.

### What we count

- **Visible**: the detector saw the object in that frame (at least one detection inside its
  box, or for the TI data within 1.5 m and 10° of the camera's position). A tracker cannot
  follow what the detector never reports, so coverage is scored over visible frames.
- **Tracked (coverage)**: the share of visible frames with a confirmed track on the object.
- **Tracks per object**: how many tracks sit on it, over the frames where it has at least one.
- **False track** (CARRADA): a confirmed track on no labelled box, faster than 0.84 m/s (slower
  ones sit on the unlabelled static scene), counted only in frames where every object in view is
  labelled. It is an upper bound: some follow real but unlabelled echoes (ghosts, sidelobes).
- **False track** (RadarScenes): a confirmed track not within 2 m and 2 m/s of any labelled
  object and not within 1 m of a point labelled static.

### Results: CARRADA (range and Doppler only)

New settings vs the old tracker (in brackets); velocity is against the boxes' Doppler, which
was made partly with the radar, so it is a consistency check, not independent truth.

| sequence | class, visible frames: tracked, tracks per object, velocity error | false tracks per frame, old → new |
|---|---|---|
| 2019-09-16-12-52-12 *(tuning)* | car 280: 91 % (94), 1.03 (2.18), +0.32 m/s | 0.63 → 0.04 |
| 2019-09-16-12-55-51 | car 259: 92 % (95), 1.05 (2.12), +0.00 m/s | 0.61 → 0.06 |
| 2019-09-16-13-11-12 *(tuning)* | car 212: 90 % (94), 1.03 (1.56), −0.20 m/s | 2.63 → 0.07 |
| 2020-02-28-12-16-05 *(tuning)* | pedestrian 335: 96 % (98), 1.00 (1.08); cyclist 441: 96 % (98), 1.00 (1.16) | 0.22 → 0.15 |
| 2020-02-28-12-17-57 | pedestrian 208: **67 %** (86), 1.00 (1.03); cyclist 169: 91 % (85), 1.00 (1.22) | 0.21 → 0.16 |
| 2020-02-28-13-08-51 | pedestrian 111: **64 %** (73), 1.00 (1.10); car 53: 91 % (94), 1.00 (1.24) | 0.31 → 0.10 |
| 2020-02-28-13-11-45 | cyclist 58: 81 % (88), 1.00 (1.02); car 70: 84 % (89), 1.00 (2.05) | 0.27 → 0.04 |
| 2020-02-28-13-14-35 | cyclist 35: **71 %** (77), 1.00 (1.00); car 87: 94 % (100), 1.17 (1.63) | 0.27 → 0.17 |

Counting only the five held-out sequences (the three marked *tuning* chose the settings, so
their numbers flatter them): tracks on nothing **0.04–0.17 per frame** (old tracker
0.21–0.61); on the one held-out car-only sequence 0.61 → 0.06.

### Results: TI AWR1843 (range, Doppler and angle; camera truth)

Same settings, held out. Velocity is against the camera's range rate (independent truth).

| recording | tracked (visible frames) | tracks per object | track velocity error | sign right | chance |
|---|---|---|---|---|---|
| pedestrian (`pms1000`) | 99 % | 1.06 | −0.02 m/s | 95 % | 14 % |
| cyclist (`bms1000`) | 96 % | 1.08 | +0.05 m/s | 97 % | 0.1 % |
| car (`cms1000`) | **30 %** | 1.04 | (7 moving frames) | | 12 % |

These are after the December 2026 range-uncertainty fix (see the [changelog](https://github.com/fahmeddd/radarbench/blob/main/CHANGELOG.md)).
Before it, with a workaround that discarded the bad values, the same settings gave 99.6 %, 96.6 %
and **56 %** tracked. The car lost most: it is 4–5 m long and its strongest echo jumps between
front, wheels and rear by more than its honest per-echo range error allows.

### Results: RadarScenes (four car radars, hand-labelled road users)

Held out entirely. Three sequences; moving detections only (ego-motion compensated by the
dataset), tracked in each radar's own frame.

| | old tracker | new settings |
|---|---|---|
| tracks on nothing, per scan | 1.8–2.3 | 0.33–0.66 |
| track ids per object over its lifetime | 6.2–11.6 | 2.9–4.6 |
| cars: tracks per object / tracked | 1.9–2.2 / 81–88 % | 1.05–1.10 / **67–81 %** |
| buses, trucks: tracks per object / tracked | 3.2–4.1 / 79–90 % | **1.6–1.9** / 64–78 % |
| pedestrians: tracked | 57–85 % | **23 % (65 scans) – 61 %** |
| two-wheelers: tracked | 80–93 % | 63–80 % |
| radial velocity vs the labelled objects' Doppler | within 0.03 m/s | within 0.04 m/s, sign right 99–100 % |

### Cross-check against Stone Soup, with GOSPA and chance levels

A tracker's score means little alone. So the tracker was compared with three others on **exactly
the same detections** (computed once and reused for each, so any difference comes from the tracker,
not the detector):

- **old**: RadarBench's tracker with its earlier settings (3-of-5 confirmation, no merging or blanking);
- **robust**: the current settings (`carrada.ROBUST_TRACKING`, `raw_adc_awr1843.ROBUST_TRACKER`);
- **Stone Soup GNN / JPDA**: Stone Soup, an open-source tracking framework (Dstl, MIT licence;
  https://github.com/dstl/Stone-Soup), through the optional backend
  `radarbench.tracking_stonesoup` (see [tracking, section 11d](tracking.md#11d-optional-stone-soup-backend)).
  GNN (global nearest neighbour) gives each detection to at most one track; JPDA (joint probabilistic
  data association) lets each track blend all detections that could be its own. Both confirm a track
  after 5 updates.

New terms used in the tables:

- **Coverage**: the share of frames where the detector saw the object *and* a confirmed track was on it.
- **Chance**: the coverage the same tracks would score against the truth of another moment. It is what
  tracks unrelated to the object would get by luck, so real coverage must sit well above it. The shift
  and what is counted differ by dataset, to suit each one's labels:
    - CARRADA: each labelled frame's tracks against the boxes of the labelled frame half the sequence
      away, counting only the boxes the detector saw in that frame (like coverage, which counts only
      boxes the detector saw);
    - TI AWR1843: against the camera position 210 label frames (7 s) later (at most half the recording),
      over the frames where the detector saw the real object;
    - RadarScenes: against the moving labelled objects of the same radar's scan 200 scans later (an
      object is only scored when it has moving detections, so every scored object was seen).
- **GOSPA** (generalised optimal sub-pattern assignment): one number per frame, then averaged.
  It adds up how far each track sits from the object it is paired with, plus a fixed penalty for each
  missed object and for each false track. Lower is better; 0 means every object has exactly one track
  right on it. Settings: p = 1 (distances are added, not squared), alpha = 2, and a cut-off c of 2
  (CARRADA, in range metres and m/s, since it has no angle), 2 m (TI AWR1843) and 3 m (RadarScenes).
  A pair further apart than c counts as one miss plus one false track; each miss or false track costs
  c / 2. RadarBench's `radarbench.tracking.gospa` matches Stone Soup's `GOSPAMetric` to rounding error
  on 300 random cases each for p = 1 and p = 2 (`tests/test_tracking_stonesoup.py`).
- **95 % intervals** (in square brackets) come from a cluster bootstrap
  (`radarbench.validation.tracking_scores.bootstrap_ratio`, 2000 resamples): the data are resampled
  in whole independent units, not single frames, since neighbouring frames are nearly copies of each
  other. For coverage and tracks per object a unit is one continuous pass of one object (on RadarScenes
  one labelled object); for false tracks and GOSPA it is a 2-second block of time; on the TI recordings
  (one object each) it is a 1-second block. CARRADA has only 2-6 passes per class, so its intervals
  are wide.
- **False/frame** (CARRADA): as defined above (complete frames only, tracks slower than 0.84 m/s left out).

Settings were chosen only on CARRADA 2019-09-16-12-52-12, 2019-09-16-13-11-12 and 2020-02-28-12-16-05
and RadarScenes sequence_1. Everything else is held out.

Rows marked † come from an exploratory script, not in the repo; every other number is reproduced by
the functions in `radarbench.validation.tracking_scores` (see "Reproduce" at the end of this section).

**CARRADA, tuning (3 sequences pooled)**

| tracker | coverage ped / cyc / car (chance) | tracks per object ped / cyc / car | false/frame | GOSPA |
|---|---|---|---|---|
| old | .98 / .98 / .94 (.01 / .00 / .09) | 1.08 / 1.16 / 1.91 | 0.85 | 2.12 |
| robust (current) | .96 / .96 / .91 (.01 / .00 / .04) | 1.00 / 1.00 / 1.03 | 0.10 [.04, .17] | **1.00** [.85, 1.15] |
| Stone Soup GNN | .98 / .98 / .93 (.01 / .00 / .11) | 1.00 / 1.00 / 1.76 | 1.06 | 2.19 |
| Stone Soup JPDA † | .98 / .98 / .93 | 1.00 / 1.00 / 1.74 | 0.96 | 2.08 |

RadarBench's tracker with Stone Soup's confirmation rule (5 hits in any window) scored GOSPA 1.01 and
0.115 false tracks per frame (†), so the robust settings stayed.

**CARRADA, held out (5 sequences pooled)**

| tracker | coverage ped / cyc / car (chance) | tracks per object ped / cyc / car | false/frame | GOSPA |
|---|---|---|---|---|
| old | .81 / .84 / .95 (.16 / .15 / .02) | 1.05 / 1.15 / 1.92 | 0.33 | 1.56 |
| **robust (current)** | **.66 / .86 / .91** (.19 / .12 / .00) | 1.00 / 1.00 / 1.06 | **0.119** [.075, .166] | **1.00** [.89, 1.12] |
| Stone Soup GNN | .89 / .94 / .93 (.19 / .14 / .02) | 1.00 / 1.00 / 1.57 | 0.28 | 1.35 |
| RadarBench + Stone Soup confirmation † | .69 / .87 / .91 | 1.00 / 1.00 / 1.07 | 0.128 | 1.00 |

The held-out pedestrians' chance level is high (.19): tracks from half a sequence away often land on
their boxes too. Coverage (.66) is well above it, but by less than for any other class.

Track velocity against the boxes' Doppler (a consistency check, not independent truth; pooled with the
exploratory script †, per sequence in `carrada.track_quality`): median within 0.19 m/s, sign right
95-100 %.

**TI AWR1843, all held out, camera truth (independent)**

| recording | tracker | coverage [95 %] (chance) | tracks per object | GOSPA\* | velocity error / sign right (camera) |
|---|---|---|---|---|---|
| pedestrian | robust | .987 [.96, 1.0] (.30) | 1.06 | 1.60 | −0.02 m/s / 95 % |
| pedestrian | old | .81 (.25) | 1.35 | 5.97 | −0.02 m/s / 95 % |
| pedestrian | Stone Soup GNN | .61 (.12) | 1.08 | 5.23 | −0.03 m/s / 97 % |
| pedestrian | Stone Soup JPDA † | .61 | 1.07 | 3.83 | −0.03 m/s / 97 % |
| cyclist | robust | .958 [.92, .99] (.004) | 1.08 | 2.15 | +0.05 m/s / 97 % |
| cyclist | old | .36 (.01) | 1.23 | 6.41 | −0.20 m/s / 99 % |
| cyclist | Stone Soup GNN | .34 (.01) | 1.13 | 5.80 | +0.08 m/s / 97 % |
| cyclist | Stone Soup JPDA † | .34 | 1.11 | 4.65 | +0.08 m/s / 97 % |
| car | robust | **.30** [.21, .40] (.14) | 1.04 | 1.98 | −0.45 m/s (only 7 moving frames) |
| car | old | .43 (.24) | 1.18 | 6.39 | sign right 54 % |
| car | Stone Soup GNN | .05 (.04) | 1.00 | 5.39 | — |

\*Only one object is labelled per TI recording, so tracks on other real things in the scene count as
false. Use these GOSPA numbers to compare trackers, not as a false-track rate.

**RadarScenes, robust tracker (labels made with the radar's help)**

| data | car coverage [95 %] (chance) | other classes coverage | tracks per car | velocity | false/scan | GOSPA |
|---|---|---|---|---|---|---|
| tuning, sequence_1 | .81 [.57, .91] (.03) | — | 1.05 | sign right 99.9 % | 0.33 [.22, .47] | 1.76 [1.19, 2.43] |
| held out, sequences 10 + 100 | .68 [.65, .72] (.03) | pedestrian .61, pedestrian group .72, two-wheeler .67 | 1.09 | median 0.003 m/s, sign right 99.9 % | 0.62 [.56, .68] | 3.68 [3.38, 3.98] |

Large vehicles get 1.59 tracks each (held out). The old tracker on sequence_1: 1.76 false tracks per
scan, GOSPA 4.93, 2.2 tracks per car. Stone Soup was not finished on RadarScenes: it ran for over 30
CPU-minutes on sequence_1 and was stopped.

**What this shows.** On the same detections the current tracker has the lowest GOSPA wherever the
trackers were compared: CARRADA held-out 1.00 vs Stone Soup GNN 1.35 and the old tracker 1.56 (tied with
RadarBench + Stone Soup confirmation, 1.00); JPDA was compared on the tuning sequences and the TI
recordings only, and Stone Soup not at all on RadarScenes. It also keeps about one track per object.
Its weakness is coverage, not track quality. Plain Stone Soup GNN covers people better on CARRADA
held-out (pedestrians .89 vs .66). That hints that RadarBench's own sidelobe blanking, merging or
birth-exclusion rules cost people coverage; it was seen on held-out data, so it was reported and not
acted on (acting on it would be tuning on the test data).

### Why coverage is lost

Diagnosed on the tuning sequence (RadarScenes sequence_1) only, with an exploratory script (†, not in
the repo). Of the object-scans missed after a track had once been confirmed:

- **422: the object had never had a track yet.** This is the confirmation delay: a new object needs 5
  hits before its track is reported, and objects stay in one radar's view for a median of only about
  36 scans.
- **265: the object's track had been deleted** and a new one was being confirmed.
- **211: a track was alive but off the object.**

Tried on the tuning sequences (also †), none of which moved coverage much (cars +0.5 to 1 point, at the
cost of more false tracks and a higher GOSPA): Stone Soup's any-window confirmation, coasting longer
before deleting a track, larger measurement noise, and score-based (likelihood-ratio) confirmation (real
and spurious tracks had overlapping scores after 2-3 hits).

### Final exam: blocked

A *final exam* is a dataset scored once, with settings frozen beforehand, and never used for any
choice. It is to be RadarScenes sequences 2, 77 and 131, with the settings and the scoring function
(`radarbench.validation.tracking_scores.radarscenes_track_scores`) frozen in
`tests/tracking_final_exam_settings.json` before any attempt. The download was refused (HTTP 403) on
every try, and no other untouched data was at hand, so it has **not been run**.

### Failures, honestly

- **Coverage misses the 90 % bar** for several pedestrian and cyclist sequences (64–71 % on
  CARRADA), for RadarScenes (52–81 % by class) and for the TI car (30 %). Stricter confirmation
  (5 of 6 hits) and merging buy one track per object at the price of following weakly seen
  objects less often.
- **Buses and trucks still get 1.6–1.9 tracks.** They are longer than the 5 m merge distance.
- **The range-rate test never fired on real data**, so it is checked in simulation only.
- **Objects crossing in front of the radar** still vanish into the zero-velocity rows (section 7).
- **The final exam has not been run** (download blocked; settings frozen in
  `tests/tracking_final_exam_settings.json`).
- **CARRADA held-out false tracks are 0.119 per frame**, above the 0.1 bar.

So tracking **stays beta**.

Reproduce (with the data under `RADARBENCH_DATA_DIR`; `RADARBENCH_CACHE_DIR` makes re-runs faster):
`radarbench.validation.tracking_scores.carrada_scores(sequences, tracking)` for the CARRADA tables
(`tracker_factory=` for Stone Soup), `tracking_scores.ti_scores(recording, tracker)` for the TI table
and `tracking_scores.radarscenes_track_scores(sequences, tracking)` for RadarScenes; per sequence,
`carrada.track_quality` and `raw_adc_awr1843.run_chain` with `tracked_where_detected` and
`track_gospa`. Tests: `tests/test_validation_tracking.py`, the Stone Soup cross-check
`tests/test_validation_tracking_stonesoup.py` and `tests/test_tracking_scores.py`.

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
| tracker radial velocity vs labelled range rate | TI AWR1843 77 GHz | median +0.02 / +0.00 m/s; 5–6 tracks per object without grouping |
| nine angle methods vs camera azimuth (same detections) | TI AWR1843 77 GHz | all within −1.1 to −2.9°; pedestrian 100 % found (chance 16 %) |
| ESPRIT vs Bartlett, held-out calibration | TI AWR1843 77 GHz | gap 0.73° uncalibrated, 0.10° calibrated |
| tracks per walking person, all defaults (grouped first) | TI AWR1843 77 GHz | 1.2 (5.5 ungrouped), tracked 100 %, 5.6 tracks off the object per frame, velocity −0.03 m/s |
| noise averaging measured from the maps | CARRADA 77 GHz | 23–24 looks on all 8 sequences |
| CFAR false-alarm rate at design 1e-2 (CA / OS / log) | CARRADA 77 GHz | 0.86x / 0.88x / 1.06x; objects found 99–100 % (chance 52–54 %); floor of real echoes ~2e-3 |
| tracks per object, grouped with defaults (people, bikes / cars) | CARRADA 77 GHz | 0.9–1.4 / 2.0–2.3; 0.3–5.6 tracks on no labelled object per frame |
| CFAR false-alarm rate, equalised + balanced channels, on raw receiver noise (beta) | TI AWR1843 77 GHz | second (untouched) exam, 33.1 M cells, CA / OS / log: 1.18 / 1.19 / 1.18x at 1e-4 (upper limits 1.21–1.23x), 2.12 / 2.15 / 2.12x at 1e-6 (upper 2.63–2.71x): passes 2x at 1e-4, fails at 1e-6; re-analysed with a fixed mover detector 1.18x / 2.10x, labels-only bound 1.42x / 22x; tuning 1.05–1.07x and 1.53–1.56x |
| CFAR false-alarm rate on the fast-speed cells (tried as a second radar) | Glasgow 5.8 GHz | CA 50.6x at 1e-4, 2,664x at 1e-6: persistent Doppler lines, not noise; unusable for this test |
| two objects closer than a beamwidth, both within 3° (beta) | TI AWR1843 77 GHz | IAA + split-start ML 0.64 (0.58–0.70), ESPRIT 0.54, Bartlett 0.01; chance ≤ 0.07; 19 object pairs |
| tracker with merging and blanking (beta) | CARRADA, TI AWR1843, RadarScenes | 1.00–1.17 tracks per object (buses 1.6–1.9); tracks on no labelled object 0.04–0.17 per frame on the held-out CARRADA sequences (was 0.21–0.61; the held-out car sequence 0.61 → 0.06) and 0.33–0.66 per scan on RadarScenes (was 1.8–2.3); coverage 30–99 % |

Reproduce: every number on this page comes from `radarbench.validation`.
`kth_saab.recording_table` + `cross_validate`;
`glasgow.feature_table` + `person_disjoint_cv` / `held_out_test`;
`radarscenes.ego_velocity_validation` and `radarscenes.ego_motion_modes` (per scan,
tracked, multi-sensor; each with `odometry_lag_s=0` and `-0.12`),
`cluster_dataset` + `kth_saab.cross_validate`. Full runs take about 4 min
(KTH/SAAB), 18 min (Glasgow, which parses 15 GB of text), 6 min (RadarScenes
per scan) and 24 min (RadarScenes, all ego-motion modes, one lag) on one or two CPU cores.
Sections 5 and 6: `raw_adc_awr1843` (about 2 min per sequence and method set).
Section 7: `carrada` (about 10 min for eight sequences). Section 8: `cfar_noise`. Section 9:
`two_target_angle`. Section 10: `carrada.track_quality` and `raw_adc_awr1843.run_chain`.
