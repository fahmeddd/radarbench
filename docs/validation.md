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

Every rate comes with an exact 95 % confidence interval (Clopper-Pearson: the range of true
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

### Results

TI AWR1843, the **three method recordings** together (26,330,304 scored cells), `equalise=True`
(95 % intervals in brackets):

| design rate | CA | OS | log | plain CA (no equalisation) |
|---|---|---|---|---|
| 1e-2 | 1.00x | 1.00x | 1.01x | 1.88x |
| 1e-3 | 1.05x | 1.05x | 1.06x | |
| 1e-4 | 1.13x (1.09–1.17) | 1.14x (1.10–1.18) | 1.15x (1.11–1.19) | 6.85x |
| 1e-5 | 1.32x | 1.35x | 1.34x | |
| 1e-6 (the default) | **2.01x** (1.51–2.63) | **1.82x** (1.34–2.42) | **1.94x** (1.44–2.55) | 33.84x |

The recording kept **untouched for the CFAR rates** (`pms2000`, 8,458,128 cells), scored once
at the end:

| design rate | CA | OS | log | plain CA |
|---|---|---|---|---|
| 1e-2 | 0.99x | 0.99x | 0.99x | 1.85x |
| 1e-3 | 1.01x | 1.03x | 1.02x | |
| 1e-4 | 1.10x (1.03–1.17) | 1.14x (1.07–1.22) | 1.10x (1.03–1.17) | 6.87x |
| 1e-5 | 1.30x | 1.28x | 1.35x | |
| 1e-6 | 1.66x (0.90–2.78) | **2.13x** (1.26–3.36) | 1.42x (0.73–2.48) | 35.35x |

The threshold allowance for the noise of the column medians matters: without it, equalised CA
reads 1.32x / 2.66x (three recordings) and 1.27x / 2.25x (`pms2000`) at 1e-4 / 1e-6.

KTH/SAAB (a different radar, K = 1, **plain** Doppler-only CFAR, no equalisation): CA 1.53x
and log 0.83x at 1e-4. 1e-6 cannot be reached there: too few noise cells.

*Chance level* does not apply here (there is nothing to find, only noise to count).

### Failures, honestly

- **At the default 1e-6 the promise is not kept within 2x.** CA reads 2.01x on the three
  method recordings and OS 2.13x on the untouched one; the upper 95 % limits reach 2.4–3.4x.
  The rate climbs steadily as the setting gets stricter: the far tail of real receiver noise is
  a little heavier than the Gamma model.
- **`equalise=True` has no real-data check of detection probability yet.** Flattening the floor
  could also hide a weak target in a loud column; only a synthetic test checks that targets are
  still found.
- **1e-6, and equalisation at all, have been measured on one radar only.** The second radar
  has too few noise cells and too few range cells.
- **On the KTH/SAAB data CA-CFAR runs 1.5x hot already at 1e-4.**
- **Plain CFAR (the default, `equalise=False`) runs 7–34x hot on this receiver.** Use
  `equalise=True` on real raw data.
- **CARRADA's archived maps can't pin strict rates:** with K = 28 measured on other sequences
  (held out), the equalised CFAR is conservative there, but unlabelled echoes still set a floor.

So CFAR **stays beta**. To become stable it needs 1e-6 within 2x (upper limit included) on a
second radar's raw noise, an untouched final-exam recording, and an independent review.

Reproduce: `radarbench.validation.cfar_noise.gao_false_alarms` and `kth_false_alarms`;
`tests/test_validation_cfar_noise.py`.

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

Track velocity against the boxes' Doppler (a consistency check, not independent truth, since the boxes
were drawn partly from the radar; `tracking_scores.carrada_scores`, median error with its 95 % interval
by object pass, boxes faster than 0.5 m/s), robust settings:

| data | pedestrian | cyclist | car | sign right |
|---|---|---|---|---|
| tuning | +0.02 [−0.18, 0.12] m/s | −0.00 [−0.18, 0.04] | +0.21 [−0.19, 0.29] | 99.3–100 % |
| held out | +0.11 [0.03, 0.16] m/s (223 frames) | +0.09 [−0.15, 0.18] (234) | +0.01 [−0.20, 0.16] (442) | 99.1–99.6 % |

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

Velocity against the camera with a 95 % interval (`tracking_scores.ti_scores`, `velocity_error_ci`, 1-s
blocks), robust settings: pedestrian −0.02 [−0.13, 0.09] m/s over 519 moving frames, cyclist +0.05
[−0.13, 0.23] m/s over 501. The car moves radially in only 7 labelled frames, too few to score.

**RadarScenes, robust tracker (labels made with the radar's help)**

| data | car coverage [95 %] (chance) | other classes coverage | tracks per car | velocity | false/scan | GOSPA |
|---|---|---|---|---|---|---|
| tuning, sequence_1 | .81 [.57, .91] (.03) | — | 1.05 | sign right 99.9 % | 0.33 [.22, .47] | 1.76 [1.19, 2.43] |
| held out, sequences 10 + 100 | .68 [.65, .72] (.03) | pedestrian .61, pedestrian group .72, two-wheeler .67 | 1.09 | median 0.003 m/s, sign right 99.9 % | 0.62 [.56, .68] | 3.68 [3.38, 3.98] |

Velocity against the labelled points' median Doppler (`velocity_error_ci`, interval by labelled object):
held-out cars +0.003 [0.000, 0.010] m/s, pedestrians +0.02 [0.00, 0.03] m/s, every class within 0.04 m/s.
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
before deleting a track, larger measurement noise. Score-based confirmation is now in the committed study
below.

Two more causes, found in December 2026 on the tuning data only (diagnosis scripts not in the repo; the
fixes and their effect are in the repo, next subsection):

- **On CARRADA, a young duplicate track took the detection** of an object's confirmed track. The second
  echo of an object starts a tentative track; its prediction is looser, so the one-to-one assignment can
  hand it the object's detection, and the confirmed track misses that frame although the detector saw the
  object. This was the most common reason a seen object's confirmed track went without a detection.
- **On RadarScenes, many false tracks were confirmed tracks coasting** (no detection that scan) with no
  labelled object nearby: tracks kept reporting for up to 3 scans after their object stopped giving
  moving detections. They were mostly well inside the radar's field of view, so it is not objects leaving
  the beam.

### Confirmation and reporting rules (December 2026)

**Why.** Coverage and false tracks move together: confirm sooner and you follow briefly seen objects
better, but you also report more tracks on nothing. So a new rule only helps if it gives more coverage
*at the same false-track rate* than plain M-of-N. The study
`benchmarks/tracking_confirmation_study.py` scores each rule on the tuning data only (CARRADA's three
tuning sequences, RadarScenes sequence_1), on the same detections, on top of the robust settings
(merging, blanking, grouping). Rules:

- **M-of-N** with several M and N: the reference curve.
- **Score-based confirmation**: also report a track once it has 2 hits and its log-likelihood-ratio score
  (section 8 of [tracking](tracking.md#8-track-management-birth-confirmation-death)) reaches a threshold.
  The idea of the sequential probability ratio test: strong, consistent echoes earn their confirmation in
  2-3 frames, weak or erratic ones need more.
- **Clutter map**: the same score, but the false-alarm density in it is learned per cell of measurement
  space from the detections no confirmed track took (a track must show more where false alarms are common).
- **`confirmed_first`** and **`report_misses`**: the two fixes for the causes above (see
  [tracking, section 8](tracking.md#8-track-management-birth-confirmation-death)).

Tuning data (no intervals: this table is for choosing):

| rule | CARRADA coverage ped / cyc / car | CARRADA false/frame | CARRADA GOSPA | RadarScenes coverage car / large / ped | RadarScenes false/scan | RadarScenes GOSPA |
|---|---|---|---|---|---|---|
| M-of-N 3/5 | .982 / .975 / .955 | 0.257 | 1.250 | .863 / .883 / .569 | 1.088 | 3.005 |
| M-of-N 4/5 | .979 / .971 / .935 | 0.123 | 1.026 | .836 / .808 / .400 | 0.529 | 2.092 |
| M-of-N 4/6 | .979 / .971 / .935 | 0.141 | 1.043 | .837 / .804 / .415 | 0.570 | 2.156 |
| **M-of-N 5/6 (robust, current)** | .964 / .961 / .907 | 0.102 | 1.002 | .810 / .708 / .231 | 0.331 | 1.757 |
| M-of-N 5/7 | .973 / .964 / .907 | 0.115 | 1.012 | .814 / .719 / .308 | 0.354 | 1.792 |
| M-of-N 6/7 | .955 / .955 / .850 | 0.098 | 0.988 | .784 / .644 / .200 | 0.218 | 1.583 |
| score ≥ 10, or 5/6 | .979 / .975 / .947 | 0.158 | 1.104 | .862 / .861 / .569 | 0.906 | 2.706 |
| score ≥ 14, or 5/6 | .979 / .973 / .937 | 0.122 | 1.024 | .853 / .847 / .446 | 0.681 | 2.335 |
| clutter map, score ≥ 10, or 5/6 | .979 / .971 / .923 | 0.120 | 1.022 | .844 / .801 / .523 | 0.537 | 2.075 |
| clutter map, score ≥ 14, or 5/6 | .964 / .968 / .915 | 0.110 | 1.011 | .827 / .769 / .400 | 0.404 | 1.854 |
| 5/6 + `confirmed_first` | .967 / .966 / .919 | 0.101 | 0.996 | .813 / .726 / .231 | 0.337 | 1.766 |
| 5/6 + `report_misses=1` | .946 / .934 / .841 | 0.082 | 0.980 | .797 / .669 / .231 | 0.183 | 1.522 |
| **4/5 + `confirmed_first` + `report_misses=1`** | .970 / .966 / .896 | 0.097 | 0.983 | .830 / .776 / .400 | 0.282 | 1.694 |
| *limit: report from the 2nd hit* | .982 / .995 / .980 | 0.798 | 2.116 | .889 / .911 / .615 | 1.077 | 3.298 |
| *limit: report from the 1st detection* | .985 / 1.000 / .998 | 15.2 | 17.1 | .955 / .982 / .908 | 3.399 | 6.874 |

What it shows:

- **Score-based confirmation sits on the M-of-N curve, not above it.** It moves along it: more coverage,
  proportionally more false tracks (e.g. score ≥ 14 is close to 4-of-5 on both datasets). The clutter map
  shifts it up by at most about one point of coverage on RadarScenes and not at all on CARRADA. Neither
  was kept.
- **`confirmed_first` is a small gain for free** on CARRADA (car coverage .907 → .919 with fewer false
  tracks and a lower GOSPA) and neutral on RadarScenes.
- **`report_misses=1` trades coverage for false tracks differently from M-of-N**: on RadarScenes it
  halves the false tracks (0.331 → 0.183) for 1.3 points of car coverage.
- **Combined with 4-of-5 confirmation** (the last row, `carrada.PRIORITY_TRACKING`) it beats the current
  settings on every RadarScenes number and on CARRADA's false tracks and GOSPA, at 1.1 points of CARRADA
  car coverage. It was chosen here, then scored **once** on the held-out data:

**Held out, same detections: current robust settings → `PRIORITY_TRACKING`** (95 % intervals in brackets;
chance level in parentheses; velocity: median error with its interval)

| data | metric | robust | priority |
|---|---|---|---|
| CARRADA (5 sequences) | coverage pedestrian (chance .19) | .661 [.64, .67] | .696 [.69, .70] |
| | coverage cyclist (chance .12) | .863 [.71, .91] | .878 [.83, .90] |
| | coverage car (chance .00) | .908 [.87, .93] | .928 [.89, .95] |
| | tracks per object ped / cyc / car | 1.00 / 1.00 / 1.06 | 1.00 / 1.00 / 1.06 |
| | false tracks per frame | 0.119 [.08, .17] | 0.122 [.08, .17] |
| | GOSPA | 1.003 [.89, 1.12] | 1.004 [.89, 1.12] |
| | velocity vs boxes, ped / cyc / car, m/s | +0.11 / +0.09 / +0.01 | +0.08 [−0.02, 0.17] / +0.09 [−0.15, 0.17] / +0.01 [−0.20, 0.16] |
| TI AWR1843 (camera truth) | coverage pedestrian | .987 [.96, 1.0] (.30) | .985 [.97, 1.0] (.30) |
| | coverage cyclist | .958 [.92, .99] (.004) | .967 [.94, .99] (.009) |
| | coverage car | .297 [.21, .40] (.14) | .383 [.30, .47] (.16) |
| | tracks per object ped / cyc / car | 1.06 / 1.08 / 1.04 | 1.07 / 1.11 / 1.05 |
| | GOSPA\* ped / cyc / car | 1.60 / 2.15 / 1.98 | 1.73 / 2.51 / 2.20 |
| | velocity vs camera ped / cyc, m/s | −0.02 [−0.13, 0.09] / +0.05 [−0.13, 0.23] | −0.03 [−0.12, 0.09] / +0.05 [−0.13, 0.22] |
| RadarScenes (sequences 10, 100) | coverage car (chance .03) | .684 [.65, .72] | .713 [.68, .74] |
| | coverage large vehicle (chance .02) | .751 [.69, .81] | .782 [.72, .83] |
| | coverage pedestrian (chance .00) | .609 [.56, .65] | .661 [.61, .70] |
| | coverage pedestrian group (chance .00) | .720 [.61, .78] | .758 [.67, .81] |
| | coverage two-wheeler (chance .01) | .668 [.52, .77] | .734 [.60, .83] |
| | tracks per car / large vehicle | 1.09 / 1.59 | 1.12 / 1.57 |
| | false tracks per scan | 0.619 [.56, .68] | **0.478** [.43, .53] |
| | GOSPA | 3.685 [3.38, 3.98] | **3.462** [3.17, 3.75] |
| | velocity, car, m/s | +0.003 [0.000, 0.010] | +0.003 [0.000, 0.004] |

\*One labelled object per TI recording: tracks on other real things count as false (see above).

**What this shows.** The candidate generalises: on held-out data it covers every class better (by 0.9–8.6
points) except the TI pedestrian (−0.2 points, inside its interval), cuts RadarScenes false tracks by a fifth and lowers its GOSPA, and leaves
CARRADA's false tracks and GOSPA where they were. On TI AWR1843 it gives slightly more tracks per object
and a higher GOSPA. **It does not reach the bars**: coverage is still below 90 % for CARRADA pedestrians
and cyclists, the TI car and every RadarScenes class, and false tracks are still above 0.1 per frame on
CARRADA (0.12) and RadarScenes (0.48). It is **not the default**: the frozen final exam
(`tests/tracking_final_exam_settings.json`) fixes the robust settings, and switching would need a new
untouched exam frozen for the new settings first. Held-out data were scored once for this change set
(robust and priority in the same run); `tests/test_validation_tracking_priority.py` re-runs every number in
this subsection.

### Final exam: blocked

A *final exam* is a dataset scored once, with settings frozen beforehand, and never used for any
choice. It is to be RadarScenes sequences 2, 77 and 131, with the settings and the scoring function
(`radarbench.validation.tracking_scores.radarscenes_track_scores`) frozen in
`tests/tracking_final_exam_settings.json` before any attempt. The download was refused (HTTP 403) on
every try, and no other untouched data was at hand, so it has **not been run**. Retried on 16 December
2026: Zenodo still answers 403 ("access restricted due to unusual traffic from your network") from the
machine these checks run on, and the dataset's own website links only to Zenodo, so there is no official
mirror to use. The exam is ready to run as soon as sequences 2, 77 and 131 are placed under
`RADARBENCH_DATA_DIR/radarscenes/RadarScenes/data/`.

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
- **CARRADA held-out false tracks are 0.119 per frame**, above the 0.1 bar (0.122 with
  `PRIORITY_TRACKING`); RadarScenes 0.62 per scan (0.48).
- **No confirmation rule found reaches both bars at once** on these detections (previous subsection).
  On RadarScenes tuning data, reporting every track from its 2nd hit covers .889 of the cars with 1.08
  false tracks per scan, and reporting every track from its very first detection (the most any
  confirmation rule could reach with this association) covers .955 with 3.4 (the last two rows of the
  study table). The remaining gap is set by how often and how cleanly the detections show each
  object, so the next step is in detection and grouping (e.g. extended-object measurement models, tracking
  in the ground frame with the radar's own motion), not in the confirmation rule alone.

So tracking **stays beta**.

### The bar for stable: parity with Stone Soup GNN (set 16 December 2026, before the parity results)

The project owner set this bar for tracking only, replacing the absolute coverage and false-track limits
in box 1 (every other box still applies). It was written down and committed **before** any parity result
was computed. The absolute bars stay in this section and keep being reported.

On **every held-out dataset** (CARRADA held-out, TI AWR1843, RadarScenes sequences 10 and 100) **and on the
RadarScenes final exam** once it can run, the default tracker (the settings frozen in
`tests/tracking_final_exam_settings.json`) against Stone Soup GNN, on identical detections:

| metric | pass when |
|---|---|
| coverage, per class | ≥ Stone Soup's − 0.02 |
| false tracks per frame / scan | ≤ 1.10 × Stone Soup's |
| tracks per object | ≤ Stone Soup's + 0.05 |
| GOSPA | ≤ 1.05 × Stone Soup's |
| velocity bias against the truth | no worse than Stone Soup's by more than 0.05 m/s |

Point values with 95 % cluster-bootstrap intervals; coverage must also stay well above its chance level.
If parity holds and boxes 2–10 are met, the status may become stable, with a scope that says near the
top: "Stable by parity with Stone Soup GNN on these datasets; does not yet meet the absolute bars
(coverage ≥ 0.90, ≤ 0.1 false tracks)", followed by the actual numbers. Another tracker setting (such as
`PRIORITY_TRACKING` or a grouping change) can only be the one judged if a new final-exam settings file is
frozen for it first.

### Round 2 (16 December 2026): grouping, and parity with Stone Soup GNN

**Grouping splits objects.** Before tracking, the echoes of one object are grouped into one detection
(`cluster_detections`). RadarScenes labels every point with its object, so splits and joins can be counted
exactly (`benchmarks/grouping_split_study.py`, tuning sequence_1):

| grouping | groups per car | cars split | groups per large vehicle | groups joining two objects |
|---|---|---|---|---|
| default: range 1 m, Doppler 2 m/s, angle 10°, seeded | 2.30 | 71 % | 6.30 | 6 of 48 042 |
| on the ground (`space="xy"`), seeded, 3 m | 1.51 | 39 % | 3.59 | 1 of 41 734 |
| on the ground, chained, 3 m | 1.22 | 17 % | 1.87 | 2 of 39 142 |

The default rule almost never joins two objects, but it splits most cars, because a 1 m range gap is far
shorter than a car, and a fixed angle gap means 0.9 m at 5 m range but 8.7 m at 50 m. The new opt-in
`cluster_detections(space="xy", xy_gap=...)` measures the gap on the ground in metres (plus Doppler), and
can widen each pair's gap by their own position errors (`noise_sigmas`). Chained groups split least, but
on a long vehicle seen at an angle they collect a wide spread of Doppler and their centre jumps from scan
to scan, which lost tracks; seeded 3 m groups were chosen on the tuning data. Tuning sequence_1, robust
tracker, old → ground-plane grouping: car coverage .810 → .809, tracks per car 1.05 → 1.02,
large vehicles .708 → .669 covered with 1.92 → 1.50 tracks each, false tracks 0.331 → 0.295 per scan,
GOSPA 1.757 → 1.658. Held-out numbers are in the parity tables below (rows "+ xy").

**What limits RadarScenes coverage** (tuning sequence_1; diagnosis scripts not in the repo, so no counts
here). Nearly every scan in which a car has moving detections also has a grouped detection on it, so grouping
loses little. Of the scans the trackers then miss, by far the largest share is
the object's first scans (a young track still being confirmed). Smaller shares are detections taken by
a neighbouring object's track, detections blanked as sidelobes, coasting tracks no longer reported, and
births suppressed next to a track that missed.

**False tracks by cause** (tuning sequence_1, the classification from round 1): the largest bucket was
confirmed tracks coasting without detections. That was fixed at its cause by `report_misses`. Next come
tracks on a labelled object's points with the wrong Doppler (split pieces and limb echoes), then tracks
on static-world points. Static returns are already removed using the car's own motion: the harness
keeps only detections whose ego-motion-compensated Doppler (`vr_compensated`, from the dataset) exceeds
0.5 m/s. The rest come from points whose compensation leaves them above that threshold. Raising it is
part of the frozen scoring, so it was not changed.

**The pedestrian gap to Stone Soup on CARRADA.** On the tuning sequences, Stone Soup GNN covers only a
handful of visible frames that RadarBench misses (coverage .979 / .975 / .933 against .964 / .961 / .907
for pedestrians / cyclists / cars). Nearly all of them are a young track that Stone Soup confirms ("5 updates in any window") while RadarBench's 5-of-6 rule
dropped it after two misses. Sidelobe blanking and merging cost the tuning pedestrians nothing. The much
larger held-out gap (below) therefore has no counterpart in the tuning data, and could not be diagnosed
without using held-out data for choices.

**A parity candidate.** Scored against Stone Soup GNN on the tuning data only, 3-of-5 confirmation with
`confirmed_first` and `report_misses=1` (`carrada.PARITY_TRACKING`) passed every parity test on CARRADA
tuning and every test on RadarScenes sequence_1 except "other"-class coverage (0.839 vs limit 0.872; 3
objects). It was frozen in `tests/tracking_final_exam_settings_parity.json` before any held-out scoring.

**Parity on held-out data, identical detections.** *Default* = the settings frozen for the final exam;
*candidate* = `PARITY_TRACKING`; Stone Soup GNN with confirmation after 5 updates
(`tracking_scores.stonesoup_factory`). 95 % intervals in brackets, chance level in parentheses. Velocity:
median error against the truth (CARRADA: box Doppler; TI: camera; RadarScenes: labelled points).
Re-run by `tests/test_validation_tracking_parity.py`.

*CARRADA held-out (5 sequences).* Stone Soup JPDA gave the same coverage as GNN (pedestrians .887,
cyclists .935, cars .930), 0.291 false tracks per frame and GOSPA 1.351.

| | default | candidate | Stone Soup GNN | parity limit (from SS) |
|---|---|---|---|---|
| coverage pedestrian | .661 [.64, .67] (.19) | .781 [.77, .79] (.20) | .887 [.88, .90] (.18) | ≥ .867 |
| coverage cyclist | .863 [.71, .91] (.12) | .908 [.86, .93] (.12) | .935 [.83, 1.0] (.14) | ≥ .915 |
| coverage car | .908 [.87, .93] (.00) | .962 [.93, .98] (.00) | .930 [.90, .96] (.02) | ≥ .910 |
| tracks per object ped / cyc / car | 1.00 / 1.00 / 1.06 | 1.00 / 1.03 / 1.17 | 1.00 / 1.00 / 1.57 | ≤ SS + 0.05 |
| false tracks per frame | 0.119 [.08, .17] | 0.175 [.12, .23] | 0.278 [.18, .39] | ≤ 0.306 |
| GOSPA | 1.003 [.89, 1.12] | 1.096 [.95, 1.25] | 1.346 [1.10, 1.63] | ≤ 1.413 |
| velocity error ped / cyc / car, m/s | +0.11 / +0.09 / +0.01 | +0.16 / +0.11 / +0.03 | +0.16 / +0.13 / +0.00 | within 0.05 of SS |
| **parity** | **fails** coverage of all three classes | **fails** pedestrian and cyclist coverage | | |

*TI AWR1843 (camera truth), coverage (chance) / tracks per object / GOSPA\* / velocity error vs camera.*

| recording | default | candidate | Stone Soup GNN | default + xy | Stone Soup GNN + xy |
|---|---|---|---|---|---|
| pedestrian | .987 [.96, 1.0] (.30) / 1.06 / 1.60 / −0.02 [−0.13, 0.09] | .991 (.30) / 1.11 / 2.42 / −0.03 | .607 [.47, .73] (.12) / 1.08 / 5.23 / −0.03 | .987 (.30) / 1.06 / 0.80 / −0.03 | .998 (.31) / 1.06 / 3.46 / −0.05 |
| cyclist | .958 [.92, .99] (.004) / 1.08 / 2.15 / +0.05 [−0.13, 0.23] | .970 (.005) / 1.21 / 3.43 / +0.05 | .343 [.22, .47] (.005) / 1.13 / 5.80 / +0.08 | .964 (.005) / 1.00 / 1.40 / +0.02 | .979 (.007) / 1.00 / 4.20 / +0.04 |
| car | .297 [.21, .40] (.14) / 1.04 / 1.98 / (7 frames) | .589 (.30) / 1.14 / 2.83 / (18) | .049 [.00, .11] (.04) / 1.00 / 5.39 / (0) | .670 [.57, .76] (.19) / 1.00 / 1.09 / (38) | .809 [.70, .90] (.33) / 1.00 / 4.24 / (38) |
| **parity** | default **passes** on all three | candidate **fails** tracks per object (cyclist 1.21 vs ≤ 1.18, car 1.14 vs ≤ 1.05) | | default + xy vs SS + xy: passes pedestrian and cyclist, **fails** car coverage (.670 vs ≥ .789) | |

\*One labelled object per recording: tracks on other real things count as false.

*RadarScenes held-out (sequences 10 and 100).*

| | default | candidate | Stone Soup GNN | parity limit | default + xy |
|---|---|---|---|---|---|
| coverage car (chance .03–.04) | .684 [.65, .72] | .766 [.74, .79] | .752 [.72, .78] | ≥ .732 | .676 [.64, .71] |
| coverage large vehicle | .751 [.69, .81] | .838 [.79, .87] | .798 [.74, .85] | ≥ .778 | .743 [.68, .80] |
| coverage pedestrian | .609 [.56, .65] | .725 [.67, .77] | .801 [.75, .83] | ≥ .781 | .586 [.52, .64] |
| coverage pedestrian group | .720 [.61, .78] | .808 [.73, .85] | .827 [.74, .86] | ≥ .807 | .732 [.63, .79] |
| coverage two-wheeler | .668 [.52, .77] | .799 [.69, .88] | .703 [.57, .80] | ≥ .683 | .686 [.57, .77] |
| coverage other | .545 [.39, .70] | .679 [.56, .83] | .625 [.37, .77] | ≥ .605 | .535 [.35, .69] |
| tracks per car / large vehicle | 1.09 / 1.59 | 1.19 / 1.74 | 1.63 / 2.89 | ≤ SS + 0.05 | 1.04 / 1.39 |
| false tracks per scan | 0.619 [.56, .68] | 0.754 [.68, .83] | 0.938 [.85, 1.03] | ≤ 1.032 | 0.576 [.52, .64] |
| GOSPA | 3.685 [3.38, 3.98] | 3.956 [3.63, 4.28] | 5.079 [4.66, 5.52] | ≤ 5.333 | 3.487 [3.19, 3.77] |
| velocity error, car, m/s | +0.003 | +0.003 | +0.002 | within 0.05 of SS | +0.002 |
| **parity** | **fails** coverage of all six classes | **fails** pedestrian coverage only (19 of 20 tests pass) | | | |

*RadarScenes held-out, both trackers fed the ground-plane grouping (seeded, 3 m):* Stone Soup GNN + xy
covers cars .734 [.70, .77], large vehicles .766, pedestrians .760, pedestrian groups .834, two-wheelers
.712 and other .577, with 1.16 tracks per car, 0.775 [.70, .85] false tracks per scan and GOSPA 3.868
[3.56, 4.18]. Grouping on the ground cuts Stone Soup's false tracks and duplicates even more than
RadarBench's (0.938 → 0.775 per scan; tracks per car 1.63 → 1.16). Default + xy against Stone Soup + xy:
**fails** coverage for all six classes and the velocity bias of "other" (0.054 vs ≤ 0.051 m/s); passes
false tracks (0.576), tracks per object and GOSPA (3.487).

**Verdict.**
- **Neither tracker meets the absolute bars** (coverage ≥ 0.90, ≤ 0.1 false tracks) on CARRADA held-out
  or RadarScenes. Stone Soup GNN has more false tracks than RadarBench everywhere (CARRADA 0.28 vs 0.12
  per frame, RadarScenes 0.94 vs 0.62 per scan).
- **The default tracker does not reach parity.** It fails coverage on CARRADA (3 classes) and RadarScenes
  (6 classes), and passes on TI AWR1843.
- **The candidate does not reach parity either.** It fails pedestrian coverage on CARRADA (.781 vs .867)
  and RadarScenes (.725 vs .781), cyclist coverage on CARRADA, and tracks per object on two TI recordings.
- **Where each wins.** RadarBench wins on tracks per object, false tracks and GOSPA on every dataset, and
  on coverage on TI with the default grouping. Stone Soup wins on coverage on CARRADA and RadarScenes,
  above all for pedestrians.
- **Ground-plane grouping helps both trackers** on TI (car coverage .297 → .670 for RadarBench, .049 →
  .809 for Stone Soup), and on RadarScenes it lowers RadarBench's duplicates, false tracks and GOSPA, at
  1–2 points of coverage for some classes.

Tracking stays **beta**. The final exam has not run either: RadarScenes is still blocked (Zenodo 403,
retried 16 December 2026). Pedestrians are the class that fails parity on two datasets, and the only
mechanism found for them on tuning data is confirmation timing. A fair next step needs a new tuning set
with pedestrians near other movers. Using these held-out sequences for that would be tuning on the test.

### Round 3 (16 December 2026): where the people coverage gap comes from

**Fresh data first.** By round 3 the five held-out CARRADA sequences had been scored several times, so
they were no longer a clean test. Thirteen more CARRADA sequences were fetched (range-Doppler maps, boxes
and labels only, 541 MB on disk, streamed from the dataset's official archive). Which ones, and what each
would be used for, was fixed by a rule written down before anything was fetched, using only the dataset's
own labels and split: sequences with a pedestrian or cyclist among other movers; the authors' "Train"
split became 9 new **tuning** sequences (`carrada.ROUND3_TUNING_SEQUENCES`), "Test"/"Validation" 4 new
**exam** sequences (`carrada.ROUND3_EXAM_SEQUENCES`), scored once at the end.

**Diagnosis before any change** (`benchmarks/tracking_gap_study.py`, the 12 tuning sequences). For every
pedestrian or cyclist frame that the detector saw, that Stone Soup GNN covers and RadarBench misses, the
one reason (first that applies): (a) no grouped detection near the object; (b) its echo grouped into a
detection centred on another object; (c) its detection taken by another track; (d) a track on it, not yet
confirmed; (e) a confirmed track on it but hidden or deleted for missing; (f) suppressed by a neighbour rule
(blanking, birth exclusion, merging); (g) other.

| class | frames seen | Stone Soup covers, RadarBench misses | (a) | (b) | (c) | (d) | (e) | (f) | (g) |
|---|---|---|---|---|---|---|---|---|---|
| pedestrian | 1154 | 34 | 0 | 0 | 1 | **30** | 0 | 3 | 0 |
| cyclist | 1024 | 32 | 0 | 0 | 0 | **32** | 0 | 0 | 0 |

Then RadarBench with one part switched to Stone Soup's behaviour at a time, everything else fixed (same
tuning sequences, same detections):

| tracker | coverage ped / cyc / car | tracks per object ped / cyc / car | false/frame | GOSPA |
|---|---|---|---|---|
| RadarBench robust (current default) | .929 / .894 / .922 | 1.00 / 1.01 / 1.10 | 0.172 | 1.173 |
| no sidelobe blanking | .931 / .894 / .918 | 1.00 / 1.01 / 1.11 | 0.253 | 1.254 |
| no merging | .930 / .895 / .927 | 1.00 / 1.02 / 1.46 | 0.250 | 1.359 |
| no birth exclusion | .932 / .890 / .910 | 1.00 / 1.01 / 1.09 | 0.161 | 1.150 |
| Stone Soup confirmation (5 hits in any window, confirmed first) | **.939 / .909** / .936 | 1.00 / 1.01 / 1.10 | 0.183 | 1.176 |
| all four (RadarBench made Stone-Soup-like) | .943 / .904 / .934 | 1.00 / 1.02 / 1.62 | 0.542 | 1.695 |
| Stone Soup GNN | .953 / .919 / .955 | 1.00 / 1.05 / 1.72 | 0.680 | 1.876 |

**Conclusion.** On the tuning data the people gap is almost entirely cause (d): a track sits on the person
but has not been confirmed yet. It is not missing detections (cause (a) is zero, so this is not a detector
problem), and not blanking, merging or birth exclusion: switching those off barely moves people's coverage
but multiplies false tracks and duplicates. The one component that explains it is the confirmation rule.
RadarBench's 5-of-6 throws away a tentative track after two scattered misses in its first six frames,
which is exactly what a person's flickering echo does. Stone Soup counts 5 hits at any time and only drops
a held track after two misses *in a row*.

**The change** (opt-in; defaults unchanged): `Tracker(confirm_window=None)` confirms a tentative track at
its M-th hit whenever that comes, and ends it only after `tentative_max_misses` misses in a row. Settings
were tried on the tuning data only, scoring parity against Stone Soup GNN after each change (three
iterations, recorded): 5 hits + `confirmed_first`; 4 hits + `confirmed_first`; the same with
`report_misses=1`. The second passed every CARRADA tuning test and 13 of 14 on RadarScenes sequence_1
(it fails "other"-class coverage, 3 objects). It was frozen as `carrada.ANYWINDOW_TRACKING` in
`tests/tracking_final_exam_settings_r3.json` before being scored anywhere else.

Tuning data, before → after (Stone Soup GNN in brackets):

| data | coverage | tracks per object | false tracks | GOSPA |
|---|---|---|---|---|
| CARRADA, 12 sequences | ped .929 → .947 (.953), cyc .894 → .923 (.919), car .922 → .958 (.955) | car 1.10 → 1.15 (1.72) | 0.172 → 0.203 (0.680) per frame | 1.173 → 1.216 (1.876) |
| RadarScenes sequence_1 | car .810 → .838 (.848), large .708 → .815 (.801), other .778 → .802 (.892), ped .231 → .415 (.308) | car 1.05 → 1.09 (1.97) | 0.331 → 0.575 (0.593) per scan | 1.757 → 2.158 (2.929) |

**The single test** (scored once, no change afterwards). Identical detections; 95 % intervals in
brackets, chance level in parentheses.

*CARRADA round-3 exam set (4 untouched sequences: 804 pedestrian, 189 cyclist, 71 car frames seen; 5, 2
and 1 object passes)*

| | default | candidate | Stone Soup GNN | parity limit |
|---|---|---|---|---|
| coverage pedestrian | .734 [.65, .82] (.12) | .813 [.76, .87] (.14) | .877 [.82, .92] (.16) | ≥ .857 |
| coverage cyclist | .868 [.73, .98] (.08) | .894 [.76, 1.0] (.08) | .894 [.76, 1.0] (.08) | ≥ .874 |
| coverage car | .873 (.00) | .901 (.00) | .944 (.00) | ≥ .924 |
| tracks per object ped / cyc / car | 1.00 / 1.00 / 1.00 | 1.00 / 1.02 / 1.08 | 1.00 / 1.00 / 1.69 | ≤ SS + 0.05 |
| false tracks per frame | 0.198 [.13, .27] | 0.233 [.16, .31] | 0.333 [.23, .46] | ≤ 0.366 |
| GOSPA | 1.026 [.92, 1.13] | 1.033 [.93, 1.15] | 1.188 [1.02, 1.38] | ≤ 1.247 |
| velocity error ped / cyc / car, m/s | −0.03 / +0.01 / −0.20 | −0.03 [−0.09, 0.01] / +0.02 [0.01, 0.05] / −0.17 | −0.01 / +0.01 / −0.19 | within 0.05 of SS |
| **parity** | fails ped, cyc, car coverage | **fails** pedestrian and car coverage (9 of 11 pass) | | |

(The single car is one pass, so its interval is a point.)

*TI AWR1843 held-out, candidate (Stone Soup GNN from the table above):* pedestrian .997 [.99, 1.0] (chance
.31), 1.12 tracks per object, velocity −0.03 [−0.13, 0.09] m/s: **passes**. Cyclist .974 [.95, .99] (.009),
1.18 tracks per object against a limit of 1.179: **fails** tracks per object by 0.003. Car .535 [.44, .63]
(.23), 1.08 tracks per object against 1.05: **fails** tracks per object.

*RadarScenes held-out (10 and 100), candidate:* car .733 [.70, .76], large vehicle .806, two-wheeler .753,
other .625, pedestrian .671 [.62, .71] (limit .781), pedestrian group .785 (limit .807); false tracks 0.922
[.84, 1.01] per scan (Stone Soup 0.938), GOSPA 4.165 (5.079). **Fails** pedestrian and pedestrian-group
coverage (18 of 20 pass).

**What this round shows.** The fix addressed the cause found on the tuning data and raised people's
coverage on fresh data (CARRADA exam pedestrians .734 → .813, cyclists .868 → .894, now equal to Stone
Soup). It does **not** reach parity on any dataset: pedestrians still trail Stone Soup on the CARRADA exam
(.813 vs .877) and on RadarScenes (.671 vs .801). It also spent most of RadarBench's lead on false tracks
on RadarScenes (0.92 vs 0.94 per scan, from 0.62). The tuning data said the confirmation rule explains
the people gap; fresh data say it explains part of it. Tracking stays **beta**. RadarScenes is still
blocked for the final exam (retried once more, 403).

### A port of Stone Soup's GNN tracker: the equivalence bar (set 16 December 2026, before any comparison)

`radarbench.tracking_gnn.GNNTracker` is a port, to plain NumPy and SciPy, of the exact Stone Soup GNN
pipeline that the parity runs above use (`StoneSoupTracker(association="gnn", filter="ekf")` on the
Stone Soup tracking framework, version 1.9.1). Its claim is narrow: **it reproduces Stone Soup**. This
bar was written down and committed before the port was compared with Stone Soup on any data
(machine-readable copy: `tests/gnn_port_equivalence_bar.json`).

Both trackers get identical detections, frame by frame. Every track alive in either one (held
tentative tracks and confirmed tracks) is matched by its birth: the frame and the detection that
started it. On every CARRADA tuning, held-out and round-3 sequence on disk, the three TI AWR1843
recordings and the RadarScenes sequences of the parity harness (1, 10 and 100):

| what | pass when |
|---|---|
| track count, every frame | identical |
| which detection updates which track, every frame | identical |
| track state | within 1e-6 m and 1e-6 m/s, every component |
| track covariance | within 1e-6 relative (largest element difference over the largest element) |
| coverage, false tracks, tracks per object, GOSPA, velocity error | equal to Stone Soup's to within rounding |

**Why not bit-for-bit equality.** A computer rounds every arithmetic step to about 16 significant
digits, and the result depends on the order of the steps. Stone Soup keeps bearings as Python objects
and multiplies matrices element by element; the port uses plain arrays and NumPy's fast routines.
So the last digit or two can differ (about 1e-15 relative). The tolerances are far above that and far
below anything that matters for a radar track. Every mismatch is investigated until it is fixed or
explained (for example an exact tie between two assignments, which Stone Soup breaks by the memory
order of a Python set).

*Result (added after the comparison): bit-exact everywhere, stricter than the bar; exact equality was not
expected but was observed.*

### The GNN port against Stone Soup: results (16 December 2026)

*Credit: `radarbench.tracking_gnn` is adapted from the Stone Soup tracking framework
(https://github.com/dstl/Stone-Soup, version 1.9.1, MIT licence); notice in `THIRD_PARTY_LICENSES`.*

**What is compared.** A tracker keeps, for each object, a *state* (position and velocity) and a
*covariance* (how unsure it is of that state). Each frame it predicts every track forward with a Kalman
filter, *gates* (rules out detections too far from a track's prediction, measured in units of the
expected spread: the Mahalanobis distance), lets GNN (global nearest neighbour) pick the one-to-one
pairing of tracks and detections with the smallest total distance, and updates. Two trackers that do
all this identically must agree, frame by frame, on how many tracks exist, which detection each one
took, and the states and covariances that result. `radarbench.validation.gnn_equivalence.Lockstep` feeds
the same detections to the port and to real Stone Soup (1.9.1, `StoneSoupTracker`, the comparison
settings of `tracking_scores.stonesoup_factory`) and checks all four, every frame, for every track,
including held tentative ones.

**Equivalence.** Not one mismatch, and every difference exactly zero: the port reproduced Stone Soup
bit for bit (better than the 1e-6 the bar allowed), so there was nothing to investigate.

| data | sequences | frames | track states compared | frames with a mismatch (count / assignment / state / covariance / returned tracks) | largest state difference | largest covariance difference |
|---|---|---|---|---|---|---|
| CARRADA tuning | 3 | 2,171 | 41,007 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| CARRADA held-out | 5 | 1,949 | 37,767 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| CARRADA round-3 tuning | 9 | 2,464 | 44,866 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| CARRADA round-3 exam | 4 | 1,720 | 31,277 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| TI AWR1843, default grouping | 3 | 2,693 | 43,848 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| TI AWR1843, ground-plane grouping | 3 | 2,693 | 28,399 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| RadarScenes sequence_1 (tuning), default grouping | 1 (4 radars) | 4,658 scans | 83,707 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| RadarScenes 10 + 100, default grouping | 2 (4 radars each) | 18,672 scans | 353,060 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| RadarScenes 10 + 100, ground-plane grouping | 2 (4 radars each) | 18,672 scans | 300,615 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| **total** | | **55,692** | **964,546** | **0 / 0 / 0 / 0 / 0** | **0** | **0** |

So every score (coverage, chance level, tracks per object, false tracks, GOSPA, velocity error, and their
intervals) came out identical to Stone Soup's, not just to within rounding: the score dictionaries are
equal key by key.

**Real-data performance of the port** (nothing tuned: the Stone Soup comparison settings, confirmation
after 5 updates, the same grouping as RadarBench's tracker). Because of the equivalence these are also
Stone Soup GNN's numbers. Coverage is per class with a 95 % cluster-bootstrap interval (units: object
passes), chance in brackets after it; velocity error is the track's radial velocity minus the truth,
median and 95 % interval.

CARRADA (range and Doppler only; truth = labelled boxes, partly made with the radar, so velocity is a
consistency check):

| set | tracker | pedestrian coverage (chance) | cyclist | car | tracks per car | false tracks per frame | GOSPA | velocity error, pedestrian / cyclist / car (m/s) |
|---|---|---|---|---|---|---|---|---|
| held-out (5) | GNN port | 0.887 [0.880, 0.901] (0.19) | 0.935 [0.828, 1.000] (0.14) | 0.930 [0.901, 0.958] (0.02) | 1.57 [1.34, 1.74] | 0.278 [0.183, 0.394] | 1.35 [1.10, 1.63] | +0.16 [−0.01, 0.20] / +0.13 [−0.19, 0.20] / 0.00 [−0.20, 0.12] |
| held-out (5) | RadarBench | 0.661 [0.640, 0.673] (0.19) | 0.863 [0.714, 0.911] (0.12) | 0.908 [0.875, 0.932] (0.00) | 1.06 [1.00, 1.11] | 0.119 [0.075, 0.166] | 1.00 [0.89, 1.12] | +0.11 [0.03, 0.16] / +0.09 [−0.15, 0.18] / +0.01 [−0.20, 0.16] |
| round-3 exam (4) | GNN port | 0.877 [0.818, 0.922] (0.16) | 0.894 [0.765, 1.000] (0.09) | 0.944 (one pass) (0.00) | 1.69 | 0.333 [0.227, 0.456] | 1.19 [1.02, 1.38] | −0.01 [−0.08, 0.01] / 0.00 [−0.00, 0.07] / −0.19 |
| round-3 exam (4) | RadarBench | 0.734 [0.654, 0.822] (0.12) | 0.868 [0.729, 0.981] (0.09) | 0.873 (one pass) (0.00) | 1.00 | 0.198 [0.130, 0.270] | 1.03 [0.92, 1.13] | −0.03 [−0.10, 0.01] / +0.01 [−0.00, 0.03] / −0.20 |

TI AWR1843 (range, Doppler and angle; truth = camera positions, independent of the radar; one object per
recording, intervals over 1-s blocks; default grouping, then ground-plane grouping `space="xy"`):

| recording | tracker | coverage (chance), default | tracks per object | GOSPA | coverage (chance), ground plane | GOSPA | velocity error vs camera (m/s), ground plane |
|---|---|---|---|---|---|---|---|
| pedestrian (pms1000) | GNN port | 0.607 [0.467, 0.730] (0.12) | 1.08 | 5.23 | 0.998 [0.993, 1.000] (0.31) | 3.46 | −0.05 [−0.14, 0.07] |
| pedestrian (pms1000) | RadarBench | 0.987 [0.964, 0.999] (0.30) | 1.06 | 1.60 | 0.987 [0.964, 0.999] (0.30) | 0.80 | −0.03 [−0.13, 0.09] |
| cyclist (bms1000) | GNN port | 0.343 [0.223, 0.472] (0.01) | 1.13 | 5.80 | 0.979 [0.956, 0.994] (0.01) | 4.20 | +0.04 [−0.13, 0.21] |
| cyclist (bms1000) | RadarBench | 0.958 [0.915, 0.986] (0.00) | 1.08 | 2.15 | 0.964 [0.925, 0.990] (0.01) | 1.40 | +0.02 [−0.15, 0.22] |
| car (cms1000) | GNN port | 0.049 [0.000, 0.114] (0.04) | 1.00 | 5.39 | 0.809 [0.697, 0.902] (0.33) | 4.24 | +0.44 [−0.69, 0.68] (38 frames) |
| car (cms1000) | RadarBench | 0.297 [0.209, 0.400] (0.14) | 1.04 | 1.98 | 0.670 [0.572, 0.764] (0.19) | 1.10 | +0.45 [−0.64, 0.59] (38 frames) |

RadarScenes sequences 10 and 100 (four car radars, range, Doppler and angle; truth = hand labels, so
velocity is against the labelled points' Doppler, a consistency check; interval units: labelled objects;
the frozen grouping `uncertainty="spread"`):

| class (objects) | GNN port coverage (chance) | RadarBench coverage (chance) | tracks per object, GNN / RadarBench |
|---|---|---|---|
| car (350) | 0.752 [0.720, 0.784] (0.04) | 0.684 [0.651, 0.717] (0.03) | 1.63 / 1.09 |
| large vehicle (25) | 0.798 [0.736, 0.846] (0.03) | 0.751 [0.686, 0.805] (0.02) | 2.89 / 1.59 |
| two-wheeler (10) | 0.703 [0.568, 0.797] (0.02) | 0.668 [0.521, 0.771] (0.01) | 1.10 / 1.04 |
| pedestrian (28) | 0.801 [0.750, 0.835] (0.00) | 0.609 [0.558, 0.648] (0.00) | 1.07 / 1.01 |
| pedestrian group (14) | 0.827 [0.743, 0.863] (0.00) | 0.720 [0.613, 0.782] (0.00) | 1.21 / 1.05 |
| other (8) | 0.625 [0.371, 0.775] (0.00) | 0.545 [0.387, 0.696] (0.00) | 1.71 / 1.12 |
| false tracks per scan | 0.938 [0.848, 1.029] | 0.619 [0.557, 0.684] | |
| GOSPA | 5.08 [4.66, 5.52] | 3.68 [3.38, 3.98] | |

Velocity error against the labels (median per class): within ±0.01 m/s for the GNN port and within
±0.04 m/s for RadarBench's tracker in every class. With ground-plane grouping the GNN port has 0.775
false tracks per scan and GOSPA 3.87 (RadarBench 0.576 and 3.49), pedestrians 0.760 (0.586), cars
0.734 (0.676).

**Where it falls short of the absolute bars** (coverage at least 0.90, at most 0.1 false tracks per
frame). False tracks: 0.28 (held-out) and 0.33 (exam) per frame on CARRADA, about 3x the 0.1 limit;
0.94 per scan on RadarScenes 10 and 100, about 9x. Coverage: pedestrians 0.887 and 0.877 on CARRADA, cyclists 0.894 on the exam; on TI with the
default grouping 0.61, 0.34 and 0.05 (a GNN track there is often on a different part of the object than
the camera point, which ground-plane grouping fixes: 0.998, 0.979, 0.809, the car still short); RadarScenes 10 and 100: every class between 0.63 and 0.83.

**The trade-off: when to use which.** The GNN port confirms a track after 5 updates at any time and has
no merging or sidelobe blanking. So it covers people sooner (CARRADA held-out pedestrians 0.887 vs
0.661) but starts more false tracks (0.278 vs 0.119 per frame) and more tracks per car (1.57 vs 1.06),
and its GOSPA is higher everywhere. RadarBench's tracker keeps its advantage of fewer false tracks (RadarScenes 0.62 vs 0.94 per scan) and
loses more people (RadarScenes pedestrians 0.61 vs 0.80). Since 16 December 2026 the GNN port is
RadarBench's default tracker (the owner's decision); RadarBench's tracker stays selectable
(`tracker="radarbench"`). Use
the GNN port when coverage of people matters most, or as a reference anyone can reproduce with a
published framework; use RadarBench's tracker when false tracks and one track per object matter most
(and for its other features: merging, IMM manoeuvre models, JPDA). Velocity: both trackers agree with
the camera on TI within a few cm/s for the pedestrian and cyclist.

**Speed** (time inside each tracker's `update`, same detections, same machine, both under the same
load from other jobs on 2 cores):

| data | Stone Soup | GNN port | faster by |
|---|---|---|---|
| CARRADA 2019-09-16-12-52-12 (1,017 frames, range-Doppler) | 50.6 s | 2.8 s | 18x |
| TI AWR1843 pms1000 (898 frames, with angle) | 126.6 s | 6.6 s | 19x |
| RadarScenes sequence_1 (4,658 scans, 4 radars, with angle) | 1,290 s | 34.6 s | 37x |
| RadarScenes 10 + 100 (18,672 scans, default grouping) | 2,923 s | 82.3 s | 36x |

Reproduce: `tests/test_validation_tracking_gnn.py` (port scores: data only; lockstep with Stone Soup on
one CARRADA sequence and one TI recording; the full sweep with `RADARBENCH_RUN_LONG=1`) and
`tests/test_tracking_gnn.py` (golden Stone Soup output in `tests/gnn_port_golden.json`, written by
`benchmarks/gnn_port_golden.py`; runs without Stone Soup or data).

**The boxes for the port** (claim: "stable as a verified port of Stone Soup's GNN tracker; real-data
results reported, not all absolute bars met"). Status: **stable** (promoted 16 December 2026 after the independent review); RadarBench's own tracker stays beta.

| box | status for the port |
|---|---|
| 1. Bar before results | met: the equivalence bar was committed (16 December 2026, 14:43 CST) before any comparison |
| 2. Real data, independent truth | met: the reference is Stone Soup's own output (a published framework) on real CARRADA, TI and RadarScenes data; performance also against TI camera truth |
| 3. Chance levels | met: beside every coverage above |
| 4. Held-out scoring | met: nothing was tuned; the settings are the earlier comparison settings, scored on held-out and exam sets |
| 5. Untouched final exam, once | met for the port claim: the untouched test was the independent reviewer's fresh synthetic lockstep (crossing targets, ±180° wrap, clutter, forced misses, an empty frame, mixed noise; 10 runs, bit-exact), plus the bar committed before any comparison. Real-data performance is not stable-claimed; the RadarScenes final exam is still blocked |
| 6. Counts and 95 % intervals | met: frame and track counts above; cluster-bootstrap intervals |
| 7. Velocity against truth | met as reporting: TI camera (independent), CARRADA and RadarScenes labels (radar-made) |
| 8. A test that re-runs the evidence | met: `tests/test_validation_tracking_gnn.py`, `tests/test_tracking_gnn.py` |
| 9. Independent review | met: independent review 16 Dec 2026 re-ran equivalence on 2 CARRADA sequences and 1 TI recording, plus the synthetic lockstep; licence and sdist/wheel checked (verdict: approve) |
| 10. Scope | met: the maturity entry |

### The ten boxes for stable (status, December 2026)

| box | status |
|---|---|
| 1. Bar written before the results | met as a written bar: parity with Stone Soup GNN (set 16 December 2026, before the parity results); **not passed**: the default fails on CARRADA and RadarScenes held-out, the round-3 candidate on the round-3 CARRADA exam, TI and RadarScenes (above). The absolute bars (90 % coverage, 0.1 false tracks) are also not met |
| 2. Real data with independent truth | met: TI AWR1843 with camera positions; CARRADA and RadarScenes labels were made partly with the radar (consistency only) |
| 3. Chance level beside every score | met for coverage on all three datasets (table rows above) |
| 4. Held-out scoring | met: settings chosen on 3 CARRADA sequences and RadarScenes sequence_1; scored on 5 CARRADA sequences, 3 TI recordings, RadarScenes 10 and 100 |
| 5. Untouched final exam, used once | **not met** for RadarScenes (three settings files frozen; data still blocked). A fresh CARRADA exam set (4 sequences, chosen by a written rule) was used once in round 3 |
| 6. Counts and 95 % intervals over independent units | met: cluster bootstrap by object pass / labelled object / time block; counts in the tables |
| 7. Velocity against truth | met as reporting: TI pedestrian −0.02 and cyclist +0.05 m/s against the camera, intervals above; the TI car has too few moving frames |
| 8. A test that re-runs the evidence | met: `tests/test_validation_tracking.py`, `tests/test_validation_tracking_priority.py`, `tests/test_validation_tracking_parity.py` (its RadarScenes Stone Soup part, about 2 hours, runs with `RADARBENCH_RUN_LONG=1`), `tests/test_tracking_scores.py`, `tests/test_validation_tracking_stonesoup.py` |
| 9. Independent review | not done |
| 10. Scope and what is not covered | met: see the maturity entry |

And the bar itself (box 1) is **not passed**: parity with Stone Soup GNN fails on CARRADA and RadarScenes held-out, and the absolute coverage and false-track bars are missed as listed above.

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
| CFAR false-alarm rate, equalised, on raw receiver noise (beta) | TI AWR1843 77 GHz | three method recordings (26.3 M cells), CA / OS / log: 1.13 / 1.14 / 1.15x at 1e-4, 2.01 / 1.82 / 1.94x at 1e-6; recording untouched for these rates (8.5 M cells): 1.10 / 1.14 / 1.10x and 1.66 / 2.13 / 1.42x |
| two objects closer than a beamwidth, both within 3° (beta) | TI AWR1843 77 GHz | IAA + split-start ML 0.64 (0.58–0.70), ESPRIT 0.54, Bartlett 0.01; chance ≤ 0.07; 19 object pairs |
| tracker with merging and blanking (beta) | CARRADA, TI AWR1843, RadarScenes | 1.00–1.17 tracks per object (buses 1.6–1.9); tracks on no labelled object 0.04–0.17 per frame on the held-out CARRADA sequences (was 0.21–0.61; the held-out car sequence 0.61 → 0.06) and 0.33–0.66 per scan on RadarScenes (was 1.8–2.3); coverage 30–99 % |
| GNN tracker ported from Stone Soup (the default) vs Stone Soup 1.9.1, identical detections | CARRADA, TI AWR1843, RadarScenes | identical tracks, assignments, states and covariances on 55,692 frames (0 mismatches); held-out CARRADA pedestrians 0.89 covered, 0.28 false tracks per frame |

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
