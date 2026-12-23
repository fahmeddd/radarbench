# RadarBench on real data

A simulator can only test whether the code does what *we think* radar physics
does. Real recordings test it against what the world actually does: real
noise, real clutter, real people, birds and cars. This page runs RadarBench on
seven public datasets and reports the numbers, including the places where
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
  coloradar/{calib/, 2_23_2021_edgar_classroom_run0.zip, ...}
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
  too good. Every split on this page keeps whole recordings, person numbers or objects
  on one side only. That is not perfect: a few people and birds appear under two
  numbers (named in the KTH/SAAB and Glasgow sections).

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

Balanced accuracy is **0.853**; chance is 0.25 (two pairs of bird recordings,
88/98 and 104/105, share identical segments; without all four it is 0.855). "Always multirotor", the most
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
  restart in most sub-datasets, so a person is identified as (sub-dataset,
  number). Correction (22 December 2026): this can give one person two numbers.
  P08 has the same age, height and sex in sub-datasets 5 and 6, and P57 may be
  one person in 1 and 4, so a few test people were also in training. Leaving both
  out gives 0.62, as before. `2P03A02R1` and `2P03A02R2` are also identical
  files; both were used.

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

**The direction was reversed; corrected on 22 December 2026.** The radar's samples are the transmitted signal
times the conjugate of the echo. A person walking away then *adds* phase from chirp to chirp, while RadarBench's
spectrogram expects the phase to *fall*. The loader left out the conjugate that turns one into the other, so
walking away read as a negative speed. Range shows it: in 1-second stretches of walking, the old sign agreed with
the change of range in 8 % (95 % interval 5–12 %, 105 people; chance 44 %), and with the conjugate in about 92 %.
Everything on this page uses the *size* of the speed, so the table above is unchanged. The scores below changed
little, because a few features move slightly when the spectrum is turned round.

The speeds themselves still read low: about 0.8 of the range rate on clean, straight walks. Near-zero echoes
explain part of that. The rest is not explained.

### Classification

Each take gives the same 11 RadarBench micro-Doppler features, fed to the
softmax classifier with class-balanced training. Two honest splits are used:

* **Person-disjoint 5-fold cross-validation** on sub-datasets 1–6 (1,460
  takes, 86 person numbers). Every number is in exactly one fold.
* **Cross-location test.** Train on sub-datasets 1–6, then test on sub-dataset
  7 (Age UK West Cumbria: a new place and 20 new, older people, 289 takes,
  no falls recorded).

**Person-disjoint cross-validation:**

| true \ predicted | walking | sitting down | standing up | picking up | drinking | falling | recall | precision |
|---|---|---|---|---|---|---|---|---|
| **walking** | 250 | 0 | 2 | 0 | 0 | 0 | 0.99 | 0.93 |
| **sitting down** | 2 | 80 | 67 | 49 | 23 | 32 | 0.32 | 0.39 |
| **standing up** | 4 | 78 | 90 | 35 | 32 | 14 | 0.36 | 0.45 |
| **picking up** | 3 | 28 | 16 | 131 | 46 | 28 | 0.52 | 0.49 |
| **drinking** | 2 | 5 | 18 | 33 | 193 | 2 | 0.76 | 0.65 |
| **falling** | 7 | 12 | 8 | 19 | 2 | 149 | 0.76 | 0.66 |

Balanced accuracy is **0.617**. The trivial baseline (always "sitting down",
the most common training class) gets 0.167.

**Cross-location (train sub-datasets 1–6, test West Cumbria):**

| true \ predicted | walking | sitting down | standing up | picking up | drinking | falling | recall | precision |
|---|---|---|---|---|---|---|---|---|
| **walking** | 52 | 0 | 6 | 0 | 2 | 0 | 0.87 | 0.84 |
| **sitting down** | 6 | 24 | 13 | 8 | 4 | 3 | 0.41 | 0.43 |
| **standing up** | 4 | 24 | 14 | 11 | 2 | 2 | 0.25 | 0.30 |
| **picking up** | 0 | 5 | 5 | 34 | 13 | 0 | 0.60 | 0.55 |
| **drinking** | 0 | 3 | 9 | 9 | 36 | 0 | 0.63 | 0.63 |

Balanced accuracy is **0.551** over the five activities present (0.544 before the direction was corrected); the baseline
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
* **Gaussian naive Bayes** is worse again (balanced 0.514 in CV, 0.488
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
the labels run 2 frames (67 ms) behind the radar frames; the radar's Doppler
needs no sign flip; and the label x axis must be negated to match the azimuth
this check computes.

*Correction (22 December 2026).* The last point is not a property of the labels, which are positive to the right. This check's waveform listed the
antennas from left to right, while the board has them from right to left. The code is corrected ([section 18](#18-left-and-right-a-mirror-in-our-own-antenna-list-corrected)), and on this
page a positive azimuth means *right*. Range and radial velocity of detections do not depend on it.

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
| pedestrian *(conventions fitted here)* | detections | 100 % | 22 % | −0.19 m | +1.9° | −0.03 m/s (spread 0.36), 521 frames | 94 % |
| | tracks | 99 % | 20 % | −0.16 m | +1.9° | +0.02 m/s (spread 0.41) | 94 % |
| cyclist *(held out)* | detections | 79 % | 0.4 % | +0.40 m | +1.3° | +0.04 m/s (spread 0.36), 569 frames | 97 % |
| | tracks | 77 % | 0.1 % | +0.36 m | +0.6° | +0.07 m/s (spread 0.54) | 98 % |
| car *(held out)* | detections | 91 % | **46 %** | +0.43 m | −3.5° | not meaningful (55 frames) | 71 % |

*Error = radar minus camera truth, median; "spread" = median absolute
deviation. With a tighter gate (±0.75 m, ±5°) the pedestrian's chance level
drops to 10 % and it is still found in 100 % of frames. The tracks rows were run again with the corrected antenna order, at the
settings they were recorded with (per-peak error bars, no iteration guard).*

**A narrow pass at today's default settings.** The evidence test asks for the right velocity sign in at least 90 % of moving frames. For the walker's
ungrouped tracks the share is **0.906**. With the old antenna order it was 0.923, but that is not a real drop: with 0.00002° of random jitter on the azimuths the
old order gives 0.902 to 0.923 and the new one 0.904 to 0.912. Either order passes by less than one point in some runs. The detections themselves stand at 0.944 in both.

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
| Bartlett (the default), FFT, beamscan | 100 % | +1.9° | 0.8° | 77–78 % | +1.3° |
| MVDR | 100 % | +1.8° | 0.9° | 77 % | +1.1° |
| MUSIC, root-MUSIC | 100 % | +1.9° | 0.8° | 78 % | +1.3° |
| IAA | 100 % | +1.9° | 0.8° | 78 % | +1.2° |
| ESPRIT, unitary ESPRIT | 100 % | **+2.9°** | 0.6–0.7° | 77–78 % | **+2.0°** |
| *chance* | *16 %* | | | *2 %* | |

All nine agree with the camera. The shared +1.3 to +1.9° is the camera and radar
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
| uncalibrated | +1.31° | +2.04° | 0.73° |
| calibrated on the pedestrian | −0.76° | −0.86° | **0.10°** |

(The calibration also absorbs the pedestrian recording's camera-to-radar offset,
so the cyclist's own small offset is left over as a shared −0.8°.)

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

*The track tables of this section are from the old antenna order. Run again with the corrected one they give the same picture (section 18).*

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
| 1e-3 | 34,817: 1.00x | 34,859: 1.01x | 35,134: 1.01x | 35,174: 1.01x | 34,739: 1.00x | 34,860: 1.01x |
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
qualifies (round 3, part 6). The access-request options are RaDelft, K-Radar and HuPR. (Superseded the same day: the second-radar requirement was dropped; see the next scope change.)

### Scope change (16 Dec 2026, owner decision): the second-radar requirement is dropped

**The decision.** The CFAR stable bar no longer asks for a second, different radar. The rest of the
bar stays: within 2x of the design rate, upper 95 % limit included, at 1e-3, 1e-4 and 1e-5, with the
method fixed on tuning recordings and scored once on an untouched exam. Like the change above, this
was decided after the exams, and after round 3 found no reachable public dataset that could serve as
the second radar.

**What this means, honestly.** All of the CFAR false-alarm evidence now comes from **one radar: the TI
AWR1843 (77 GHz), in the Gao et al. recordings.** A false-alarm rate is a property of the detector *and*
of the receiver's noise. Another radar has its own noise: a different number of channels, filter
shape, phase noise, interference and spurs. Round 3 showed how much a single fixed spur can matter at
strict rates, and the two other radars tried (Glasgow 5.8 GHz, Rad-R 77 GHz) carried persistent
lines a CFAR rightly flags. So **other radars are not validated**: on your radar, measure the rate on
noise-only cells before you rely on it. The scope reads: *stable for false-alarm control at 1e-3 to
1e-5 on the TI AWR1843 (Gao et al. recordings) with neighbours=0 and noise-only cells from the camera
labels plus the radar's own mover checks; other radars not validated; 1e-6 reported, not validated.*
`balance_channels(neighbours=2)` is opt-in and outside the stable claim (tested only on the small third
exam, undecided at 1e-5).

**The ten stable boxes for CFAR under this bar** (status 16 Dec 2026, after the independent review; the
level is still **beta**: the review recommends *stable, re-audit pending* with box 1 open, but the
registry allows "re-audit pending" only for parts that were stable before the ten-box ladder, so the
promotion waits for the owner to approve that exception):

| box | status for CFAR |
|---|---|
| 1. Bar written before the results | **Not met for the current bar; open until a new untouched exam (this radar or another) is scored once against it.** The first bar (1e-4 and 1e-6, two radars) was written before any rate was seen. Both scope changes (1e-3 to 1e-5; one radar) came after the exams and are dated and explained here. |
| 2. Real data, independent truth | **Met, with a caveat.** Real raw receiver noise. Which cells hold only noise is decided by camera labels (independent of the radar) plus the radar's own mover checks (not independent; see box 5). |
| 3. Chance level | **Does not apply** to a false-alarm rate (nothing to find, only noise to count; the reference is the design rate itself). Where CFAR finds objects, chance levels are printed (CARRADA: 99-100 % found, chance 44-54 %; section 7). |
| 4. Held-out scoring | **Met.** Every method choice was made on tuning recordings (3, then 8) and scored on others. |
| 5. Untouched exam, used once | **Met by the second exam, with caveats.** Exam 2 (12 recordings, scored once, round-2 method, 32,309,460 cells): CA / OS / log 1.05-1.07x at 1e-3, 1.18-1.19x at 1e-4, 1.23 / 1.28 / 1.24x at 1e-5, upper limits at most 1.41x. Round 3's neighbour balancing is opt-in and changes the tuning counts at these rates by under 1 %; it was examined only on exam 3, which passes 1e-3 and 1e-4 and is undecided at 1e-5 (1.56x, 0.72-2.97x). **The pass depends on the radar's own mover checks:** from the labels alone exam 2 reads 3.43 / 5.01 / 4.86x at 1e-5 for CA / OS / log (a fail). Exam 1 failed (old noise-only rule). |
| 6. Counts and 95 % intervals over independent samples | **Met.** Every rate gives its alarm and cell counts, the Clopper-Pearson interval, and a block bootstrap over 1-second blocks (360 on exam 2); the bar uses the larger upper limit. |
| 7. Velocity against the truth | **Applies only indirectly.** CFAR decides *whether* a cell holds something; it does not measure speed. The speed of what it detects is checked one stage on: in section 5 the detections of the default chain match the camera-derived range rate within a few cm/s (pedestrian -0.03 m/s, cyclist +0.04 m/s median; right sign in 94-97 % of moving frames). That chain used the pipeline's default CFAR, not the equalised, balanced one; for the balanced CFAR only *whether* labelled objects are found was compared (identical counts with and without balancing), not their Doppler. That cannot change a detection's Doppler either: `balance_channels` multiplies each channel by one real gain per range column, after the Doppler FFT, so it never moves energy between Doppler bins. |
| 8. A test that re-runs the evidence | **Met.** `tests/test_validation_cfar_noise.py`: `test_second_exam_reproduces` (with `RADARBENCH_SLOW=1`) re-counts exam 2 at 1e-3 to 1e-6 and checks the bar and the labels-only result; the tuning rounds and exam 3 have their own tests; each skips without its data. |
| 9. Independent review | **Met by the independent review of 16 Dec 2026** (the 1e-3 to 1e-5 change was reviewed and merged earlier the same day). |
| 10. Stated scope and what is not covered | **Met.** Scope: the line above. Not covered: other radars; 1e-6 (reported only, exam 2: 2.10x); 1e-5 without the radar's own mover checks; `balance_channels(neighbours=2)`; KTH/SAAB (seen, not validated); plain CFAR without equalisation (7-34x hot on this receiver); GO/SO-CFAR on real data. |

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
- **No second radar can be tested** (no longer required since 16 Dec 2026, but other radars stay unvalidated). The Glasgow and Rad-R radars' fast cells carry persistent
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

So CFAR is **stable, re-audit pending (box 1 open)**: recommended by the independent review of
16 Dec 2026 and promoted the same day by the owner as the single reviewed exception to the frozen
re-audit list: false-alarm
control at 1e-3 to 1e-5 on the TI AWR1843 with `equalise=True`, measured looks and balanced channels
(neighbours=0), leaning on the radar's own mover checks. Box 1 stays open because the bar was set after
the results; a new untouched exam scored once against it would close it. Other radars stay
unvalidated; a multi-channel raw-data recording from a still radar, with no persistent spurs and ~10-30
million noise-only cells, would be the way to test one.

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
(`tests/evidence/tracking/settings.json`) fixes the robust settings, and switching would need a new
untouched exam frozen for the new settings first. Held-out data were scored once for this change set
(robust and priority in the same run); `tests/test_validation_tracking_priority.py` re-runs every number in
this subsection.

### Final exam: blocked

A *final exam* is a dataset scored once, with settings frozen beforehand, and never used for any
choice. It is to be RadarScenes sequences 2, 77 and 131, with the settings and the scoring function
(`radarbench.validation.tracking_scores.radarscenes_track_scores`) frozen in
`tests/evidence/tracking/settings.json` before any attempt. The download was refused (HTTP 403) on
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
  `tests/evidence/tracking/settings.json`).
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
`tests/evidence/tracking/settings.json`) against Stone Soup GNN, on identical detections:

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
objects). It was frozen in `tests/evidence/tracking/settings_parity.json` before any held-out scoring.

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
`tests/evidence/tracking/settings_r3.json` before being scored anywhere else.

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
(machine-readable copy: `tests/evidence/gnn_port/equivalence_bar.json`).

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

*The three TI recordings in this table were compared with the old, mirrored antenna order. [Section 18](#the-3-hour-gnn-comparison-was-not-run-again) says
what was checked with the corrected one.*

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
| cyclist (bms1000) | RadarBench | 0.957 [0.914, 0.985] (0.00) | 1.07 | 2.14 | 0.964 [0.925, 0.990] (0.01) | 1.40 | +0.02 [−0.15, 0.22] |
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
`tests/test_tracking_gnn.py` (golden Stone Soup output in `tests/evidence/gnn_port/golden.json`, written by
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

## 11. Verified ports of published angle methods (doatools, Acoular, pyroomacoustics)

### Why this test

Sections 6 and 9 check RadarBench's *own* angle code. The owner asked for something stronger: take
methods from reputable, published open-source libraries, port them into RadarBench with credit, prove
the port gives exactly the library's answers, and then see whether any of them beats RadarBench's
default on real data. The same recipe made Stone Soup's GNN tracker the default (section 10).

A few words first (each is explained further in [angle finding](angle_finding.md)):

* **Steering vector.** A wave from angle θ reaches each antenna with a phase that grows along the
  array: element at position x gets `exp(j 2π x sin θ / λ)`. The list of those phases is the steering
  vector `a(θ)`. Every angle method asks "which `a(θ)` best explains the phases I measured?"
* **Beamscan (Bartlett).** Undo each candidate's phases and add the antennas: power `a^H R a`, where
  `R` (the covariance) is the average of `x x^H` over snapshots. Robust, but two objects closer than
  one beamwidth (about λ ÷ array length, 14.3° here) merge into one peak.
* **MVDR (Capon).** For each direction, the weights that pass that direction with gain 1 and let
  through as little else as possible: power `1 / (a^H R^-1 a)`. Sharper, but sensitive to errors.
* **MUSIC, root-MUSIC, Min-Norm.** With K objects and N antennas, `R` has K large eigenvalues and
  N - K small ones (noise). The eigenvectors of the small ones (the *noise subspace*) are exactly
  perpendicular to every object's steering vector, so MUSIC looks for directions where `a(θ)` is
  perpendicular to them. That geometry, not the beamwidth, limits resolution. Root-MUSIC solves the
  same condition as polynomial roots (no grid); Min-Norm uses one special vector of the noise subspace.
* **ESPRIT.** The array minus its last antenna and the array minus its first see each object with the
  same amplitude, shifted in phase by `exp(j 2π d sin θ / λ)`; the shifts, and so the angles, come out
  of a small eigenvalue problem.
* **Maximum likelihood (CML, AML) and WSF.** Search for the set of angles that best explains all the
  data at once (CML: least leftover power; AML: the statistically best fit for random signals; WSF: a
  weighted fit to the signal subspace that is as accurate, faster). They need a starting guess.
* **CLEAN-SC** (from acoustics). Find the strongest beamscan peak, remove everything spatially
  coherent with it from `R`, repeat. Good at a weak source next to a strong one; it does not beat the
  beamwidth for two equal ones.
* **SRP-PHAT** (from acoustics). Beamscan after setting every antenna sample's magnitude to 1 (the
  "phase transform"), so only phases count.
* **Cramér–Rao bound (CRB).** The smallest error spread any unbiased method can reach for a given
  array, SNR and number of snapshots. A method whose error is near the CRB cannot be beaten by much.
* **Coherent sources and smoothing.** Two echoes of the same pulse (a target and its reflection, or
  two parts of one object) keep a fixed phase relation, so together they look like *one* odd source and
  `R` has only one large eigenvalue. Spatial smoothing averages the covariances of overlapping
  sub-arrays; the shift changes the two echoes' relative phase from sub-array to sub-array, which
  restores one eigenvalue per source, at the price of a shorter effective array.

### The bar (set 16 December 2026, committed 17:32:56 CST, before any comparison)

Machine-readable copy: `tests/evidence/beamforming/bar.json` (committed before any port was compared with its
library and before any ported method ran on real data).

**Sources and licences.**

| method | source | licence | port or compare-only |
|---|---|---|---|
| Bartlett, MVDR, MUSIC, Min-Norm, root-MUSIC, ESPRIT (LS, TLS, row weights), spatial smoothing, MDL/AIC, CML, AML, WSF, CRB (deterministic, stochastic, stochastic-uncorrelated) | doatools.py (Mianzhi Wang), commit 9469db2 | MIT | port |
| CLEAN-SC | Acoular 26.08 | BSD-3-Clause | port (narrowband, plane-wave steering) |
| SRP-PHAT | pyroomacoustics 0.11.0 | MIT | port (narrowband) |
| MUSIC | pyroomacoustics 0.11.0 | MIT | compare-only (second reference) |
| Spatial smoothing, forward-backward averaging | Shan, Wax & Kailath 1985; Pillai & Kwon 1989 | papers | compare-only (equations) |
| Toeplitz gain/phase self-calibration | Paulraj & Kailath 1985 | paper | equations (no code exists to copy) |
| Theory: CRB, resolution | Van Trees 2002; Stoica & Moses 2005; Stoica & Nehorai 1989/1990; Smith 2005 | books, papers | compare-only |

No GPL code is copied.

**1. Port correctness.** On seeded random scenarios (4-, 8- and 10-element arrays, 1-3 sources,
1-100 snapshots, −5 to 30 dB, uncorrelated and coherent) and on the real TI pair snapshots: spectra
within 1e-9 relative, angles within 1e-6°, CRBs within 1e-9 relative, the same source counts, ML
estimators within 1e-6° from the same start. One exception, stated now: Acoular keeps its CLEAN-SC map
in 32-bit floats (about 7 digits), so CLEAN-SC must pick the same grid points in the same order with
values within 1e-6 relative. Every mismatch is investigated until fixed or explained.

**2. Theory (simulation, 8-element half-wavelength array).** RadarBench's own CRB equals doatools' to
1e-9. One source at 20° (0, 10, 20 dB) and two equal uncorrelated sources at −3° and +5° (8° apart,
10, 20, 30 dB), 27 snapshots, 400 trials: wherever an estimator resolves at least 95 % of trials,
its RMSE is at most 1.5x the stochastic CRB (root-MUSIC, ESPRIT, the doatools ports, ESPRIT-TLS, WSF,
AML, CML, MUSIC with refinement), and each is above that threshold at the highest SNR. Resolution:
beamscan's 50 % resolution separation within ±15 % of the exact asymptotic limit (where the spectrum
of the true covariance loses its dip); WSF and AML between 0.5x and 2x Smith's statistical resolution
limit (the separation equal to the CRB spread of the separation) at 10 and 20 dB.

**3. Real data (TI AWR1843, camera truth).**

* *Already used for angle (development):* pms1000 (calibration fit), bms1000, cms1000, and the
  a29ca90 pair recordings mlms003, pbms007, pms2000.
* *Untouched for angle:* the other 16 recordings. All 16 were CFAR noise-only exams (section 8), where
  labelled objects are cut out and no angle is computed; no angle method was ever scored on them.
* *Checked from the labels alone, before any scoring:* the a29ca90 pair rule finds **no** pairs in any
  of the 16. **No untouched recording remains for the two-object test.** So two-object separation is
  scored only on the a29ca90 recordings (development data, reported, not an exam), and the untouched
  test for the port claim is the independent reviewer's fresh simulated scenario, as for the GNN port.
* *Single objects (angle accuracy and velocity):* the 14 untouched recordings with isolated moving
  objects, sorted by their number of objects (ties by name), alternate between **held-out** (bm1s007,
  mlms001, pbms004, mlms000, pcms001, cm1s014, cm1s000: used for the decision) and **final exam**
  (pms3000, mlms006, pcms002, pbms002, bcms000, pcms005, cm1s003: scored once, after the decision, for
  the chosen default and the old one).
* *Fixed beforehand, never tuned:* the a29ca90 channel phase correction (from pms1000), 27-cell pair
  snapshots, 3 × 3-cell single snapshots, the a29ca90 camera-to-radar map (singles: fitted on even
  frames, scored on odd frames), library default settings for every ported method.
* *Metrics:* median angle error with a 95 % cluster-bootstrap interval over objects (or object pairs),
  with chance; two-object separation rate (a29ca90 rule) with chance; false-peak rate (an answer more
  than half a beamwidth, 7.15°, from both truths; *note added after scoring: the code computes half the
  14.32° beamwidth as 7.16°, and that is what was used. With 7.15° the default's false-peak rates would be
  0.093 on the pairs (unchanged), 0.1295 on the held-out singles and 0.1385 on the exam (one frame more
  each, instead of 0.1292 and 0.1382); the decision does not depend on it, since every candidate already
  fails on error or separation*); velocity against the labelled range rate for the same
  objects (pairs: separate the two by least squares toward the estimated angles and take each one's
  strongest speed cell; baseline: the labelled mean speed of the pair).

**4. Default-switch rule.** The current default is `estimate_angles(x, wf, K)` (root-MUSIC, no
smoothing). A ported method becomes the default only if its median angle error is no worse, its
separation rate no worse and its false-peak rate no worse, **and** it is strictly better on at least
one of them with non-overlapping 95 % intervals. Otherwise the default stays.

**5. Scope (proposed).** Angle separation: "stable as verified ports of doatools, Acoular and
pyroomacoustics methods on uniform linear arrays; at the CRB in simulation; real-data accuracy and
separation on TI AWR1843 reported, not claimed". Beamforming (adaptive nulling): expected to stay beta,
since no reference implementation with real array data and a known interferer was found.

### Results: port correctness (16 December 2026)

*Credit: `radarbench.angle_doatools` is adapted from doatools.py (Mianzhi Wang, MIT),
`radarbench.angle_cleansc` from Acoular (Acoular Development Team, BSD-3-Clause) and
`radarbench.angle_srp` from pyroomacoustics (EPFL-LCAV, Robin Scheibler and contributors, MIT);
the notices are in `THIRD_PARTY_LICENSES`.*

`radarbench.validation.angle_ports` feeds identical inputs to each port and to the real library
and compares every output.

| inputs | comparisons | mismatches | largest difference |
|---|---|---|---|
| 12 seeded scenarios (4-10 elements, 1-3 sources, 1-100 snapshots, −5 to 30 dB, 3 coherent) | 406 | **0** | doatools: 0 (bit-identical) except one ESPRIT angle at 7e-15°; pyroomacoustics SRP-PHAT 2e-15, MUSIC 2e-12 relative; Acoular CLEAN-SC 1.1e-7 relative, same components |
| all 246 real TI AWR1843 pair snapshots (a29ca90 set) | 8,364 | **0** | doatools: 0 everywhere; SRP-PHAT 1.8e-15, MUSIC 1.3e-13; CLEAN-SC 1.4e-7, same components |

Every doatools output (spectra, picked peaks with and without grid refinement, root-MUSIC,
ESPRIT LS and TLS, spatial smoothing, MDL/AIC, CML, AML, WSF, and the three Cramér–Rao bounds) was
bit-identical. The pyroomacoustics MUSIC comparison is RadarBench's *own* `music_spectrum` against
pyroomacoustics (a second, independent reference): 2e-12 relative, because pyroomacoustics projects
with `I − E_s E_s^H` and RadarBench with `E_n E_n^H`. CLEAN-SC differs only in Acoular's 32-bit map.

**One bug found in doatools, and fixed in the port.** doatools' default ESPRIT (row weights on)
takes the two sub-arrays `Es1` (all rows but the last) and `Es2` (all but the first) as *views* of the
same matrix `Es` and multiplies each in place. So the second multiply also re-weights rows that `Es1`
shows: every row of `Es` ends up weighted by the product of neighbouring row weights, for 8 elements
[1, 1.41, 2.45, 3.46, 3.46, 2.45, 1.41, 1]. `Es1` and `Es2` then carry different weights row by row, and the shift invariance ESPRIT relies on
(`Es2 = Es1 Φ`) is broken. On two sources at −3° and +5° (8 elements, 23 dB, 200
snapshots) doatools returns −6.4° and +8.4°; without row weights −3.0° and +5.0°. The port weights
copies (the textbook formula); it is checked bit for bit against doatools where the bug cannot act
(no row weights, or sub-arrays that do not overlap), and against the textbook formula otherwise
(`tests/test_angle_ports.py::test_doatools_esprit_row_weight_fix`).

RadarBench's own CRB (`angle.crb_angle_deg`, an independent derivation) equals doatools' to 1e-9 on
20 random scenarios, deterministic and stochastic.

### Results: theory (simulation, 8 elements, 27 snapshots)

**RMSE ÷ stochastic CRB** (larger of the two sources; in brackets the fraction of 400 trials
resolved). Bar: at most 1.5 wherever at least 95 % are resolved.

| estimator | A, 0 dB | A, 10 dB | A, 20 dB | B, 10 dB | B, 20 dB | B, 30 dB |
|---|---|---|---|---|---|---|
| root-MUSIC (RadarBench and doatools, identical) | 0.94 (1.00) | 1.06 (1.00) | 0.99 (1.00) | 1.09 (1.00) | 1.03 (1.00) | 1.08 (1.00) |
| ESPRIT (RadarBench, least squares, no weights) | 1.35 (1.00) | 1.38 (1.00) | 1.32 (1.00) | 1.31 (1.00) | 1.25 (1.00) | 1.28 (1.00) |
| ESPRIT (doatools, row weights, fixed) | 1.21 (1.00) | 1.25 (1.00) | 1.15 (1.00) | 1.20 (1.00) | 1.09 (1.00) | 1.15 (1.00) |
| ESPRIT-TLS (doatools) | 1.21 (1.00) | 1.25 (1.00) | 1.15 (1.00) | 1.16 (1.00) | 1.09 (1.00) | 1.15 (1.00) |
| WSF | 0.94 (1.00) | 1.07 (0.99) | 0.98 (0.98) | 1.08 (1.00) | 1.03 (0.96) | 1.06 (0.96) |
| AML | 0.94 (1.00) | 1.06 (0.99) | 0.99 (1.00) | 1.08 (0.99) | 1.03 (0.98) | 1.08 (0.97) |
| CML | 0.94 (1.00) | 1.06 (1.00) | 0.99 (1.00) | 1.08 (0.99) | 1.03 (0.98) | 1.07 (0.96) |
| MUSIC with doatools' grid refinement | 0.94 (1.00) | 1.06 (1.00) | 0.99 (1.00) | 1.17 (1.00) | 1.05 (1.00) | 1.09 (1.00) |

A: one source at 20°. B: two equal uncorrelated sources at −3° and +5°. **Bar met**: the largest
ratio anywhere is 1.38 (ESPRIT). A ratio slightly below 1 is sampling noise in 400 trials. The row
weights are why doatools' ESPRIT beats RadarBench's plain ESPRIT. WSF, AML and CML miss a few
percent of trials at high SNR because SciPy's optimiser reports "abnormal termination" (doatools
then returns nothing, and so does the port); their answers when they finish are at the bound.

**Resolution of two equal sources** (separation at which 50 % of 200 trials are resolved). Theory:
beamscan cannot split them below **12.0°** however much data it has (the exact asymptotic spectrum
loses its dip); Smith's statistical limit is **1.77°** at 10 dB and **1.00°** at 20 dB.

| method | 10 dB | 20 dB | 20 dB ÷ Smith |
|---|---|---|---|
| root-MUSIC (both) | 2.35° | 1.19° | 1.19 |
| ESPRIT / doatools ESPRIT / ESPRIT-TLS | 2.36° / 2.46° / 2.48° | 1.27° / 1.20° / 1.21° | 1.20-1.27 |
| WSF / AML / CML | 2.39° / 2.39° / 2.40° | 1.30° / 1.30° / 1.30° | 1.30 |
| IAA + ML refinement | 2.39° | 1.30° | 1.30 |
| Min-Norm | 3.33° | 1.88° | 1.88 |
| MUSIC (grid; doatools refined) | 4.45° (4.64°) | 2.52° (2.71°) | 2.5-2.7 |
| IAA | 7.56° | 5.33° | 5.3 |
| CLEAN-SC | 10.6° | 10.4° | 10.4 |
| beamscan / SRP-PHAT | 13.0° / 13.2° | 12.9° / 13.0° | 12.9-13.0 |

**Bar met**: beamscan's 12.9° is 8 % above its 12.0° limit (bar ±15 %); WSF and AML at 1.30-1.35x
Smith's limit (bar 0.5-2x). CLEAN-SC and SRP-PHAT do not beat the beamwidth, as expected: both start
from the beamscan picture.

### Results: real data (TI AWR1843, camera truth)

Single objects: 3,275 odd label frames of **72 objects** in the 7 held-out recordings. Pairs: the
a29ca90 set, 246 frames from **18 object pairs** (counted per recording and pair of labels; a29ca90
reported 19). Intervals are 95 % cluster bootstraps over objects or object pairs.

*The real-data numbers of this section were computed again on 22 December 2026, after the antenna order was corrected.
[Section 18](#18-left-and-right-a-mirror-in-our-own-antenna-list-corrected) shows old and new side by side and why some methods moved. The default did not.*

| method | single: median \|error\| (°) | single: \|error\| > 7.16° | pairs: both within 3° (chance) | pairs: false peak | pairs: median \|error\| (°) | pairs: speed error, median and median \|·\| (m/s) |
|---|---|---|---|---|---|---|
| **root-MUSIC (default)** | **1.42 [1.15, 2.20]** | 0.129 | **0.76 [0.49, 0.91] (0.09)** | 0.09 [0.02, 0.24] | 1.25 | +0.03, 0.24 [0.21, 0.30] |
| doatools root-MUSIC | 1.42 (equal to 2e-14) | 0.129 | 0.76 (identical) | 0.09 | 1.25 | +0.03, 0.24 |
| doatools ESPRIT | 1.49 [1.20, 2.25] | 0.132 | **0.62** [0.43, 0.74] (0.07) | 0.07 [0.01, 0.17] | 1.31 | +0.03, 0.24 |
| ESPRIT-TLS | 1.49 [1.20, 2.25] | 0.132 | 0.66 [0.47, 0.77] (0.06) | 0.07 [0.01, 0.17] | 1.13 | +0.03, 0.24 |
| CML | 1.55 [1.23, 2.34] | 0.174 | 0.65 [0.45, 0.81] (0.09) | 0.09 [0.02, 0.23] | 1.25 | +0.03, 0.24 |
| AML | 1.46 [1.17, 2.25] | 0.143 | 0.65 [0.45, 0.81] (0.09) | 0.09 [0.02, 0.23] | 1.30 | +0.03, 0.24 |
| WSF | 1.58 [1.26, 2.48] | 0.189 | 0.65 [0.45, 0.81] (0.09) | 0.09 [0.02, 0.23] | 1.27 | +0.03, 0.24 |
| Min-Norm | 1.54 [1.23, 2.33] | 0.133 | **0.44** [0.31, 0.64] (0.08) | 0.28 [0.12, 0.39] | 2.64 | +0.03, 0.24 |
| doatools MUSIC / MVDR / Bartlett | 1.43 / 1.87 / 1.43 | 0.128-0.149 | 0.19 / 0.11 / 0.01 | 0.76-0.91 | 4.5-6.4 | +0.02-0.03, 0.24-0.25 |
| CLEAN-SC | 1.43 [1.15, 2.17] | 0.129 | 0.10 [0.05, 0.13] (0.04) | **0.03** [0.01, 0.09] | 2.84 | −0.00, 0.23 |
| SRP-PHAT | 1.46 [1.16, 2.17] | 0.132 | 0.01 [0.00, 0.04] (0.00) | 0.90 [0.69, 1.00] | 6.22 | +0.01, 0.24 |
| *RadarBench's others:* ESPRIT | 1.48 | 0.129 | 0.78 [0.59, 0.89] (0.09) | 0.04 | 1.19 | +0.03, 0.24 |
| unitary ESPRIT with smoothing (a29ca90) | 1.41 | 0.124 | 0.60 [0.43, 0.72] (0.09) | 0.16 | 1.41 | +0.03, 0.24 |
| IAA + ML refinement (a29ca90's best) | 1.42 | 0.130 | 0.64 [0.44, 0.78] (0.09) | 0.10 | 1.25 | +0.04, 0.23 |
| root-MUSIC with smoothing (a29ca90) | 1.43 | 0.131 | 0.48 [0.33, 0.62] (0.05) | 0.31 | 1.80 | +0.03, 0.24 |
| *chance* | *15.8* | | *≤ 0.11* | | | *labelled mean speed of the pair (an oracle): 0.03* |

Single-object speed (the strongest cell near the object, against the labelled range rate; the
same for every angle method): median error **−0.00 m/s [−0.05, +0.03]**, median |error| 0.33 m/s,
chance 2.1 m/s.

Per held-out recording (default method; objects, median |angle error|, median speed error, median
|speed error|):

| recording | objects | angle (°) | speed bias (m/s) | speed \|error\| (m/s) |
|---|---|---|---|---|
| bm1s007 | 22 | 3.30 | +0.04 | 0.38 |
| mlms001 | 18 | 1.21 | +0.03 | 0.31 |
| pbms004 | 11 | 1.42 | −0.06 | 0.42 |
| mlms000 | 9 | 1.22 | +0.01 | 0.29 |
| pcms001 | 9 | 1.53 | −0.02 | 0.33 |
| cm1s014 (cars) | 2 | 3.30 | −0.75 | 1.07 |
| cm1s000 (car) | 1 | 8.46 | −0.69 | 1.06 |

Cars are large, and the camera marks one point on them: angle errors of several degrees and a speed
0.7 m/s slower than the label (the strongest cell is not the labelled point). Reported as failures.

What this shows, plainly:

* **On single objects every method is equally good** (1.41-1.58° median error, 1.87° for doatools' MVDR, all intervals
  overlapping, against 15.8° by chance). The error is the camera's, not the radar's: a29ca90
  measured that the camera itself is only within 3° of the radar 64 % of the time.
* **The default, root-MUSIC without smoothing, separates 76 % of the close pairs.** That is new:
  a29ca90 scored root-MUSIC only *with* smoothing (48 %) and found IAA + ML best (64 %). Smoothing
  shortens the array from 8 to 6 elements, which here costs more than it gains; the 27 cells
  apparently already hold different enough mixes of the two people (a29ca90's explanation of why the
  pair covariance has rank two).
* **Speed per object is not solved.** Splitting the pair's cells between the two estimated
  directions and taking each object's strongest speed is 0.24 m/s off; just using the pair's labelled
  mean speed (an oracle: it comes from the truth) is 0.03 m/s off (the pair rule only admits speeds within 0.5 m/s of each other, and limbs
  spread each person over many Doppler cells). Reported as it is.

### Default-switch decision

Applied exactly as written (`tests/evidence/angle_ports/results.json`, "decision"): **no ported method
qualifies, and the default stays root-MUSIC.** Every candidate is worse than the default on the
single-object error or on the separation rate (or both), except doatools' root-MUSIC, which is the
same method and ties to 2e-14 (so it is not strictly better). CLEAN-SC has the fewest false peaks
(0.03 vs 0.09, intervals overlapping) but separates only 10 % of the pairs. No behaviour changed.

### Final exam (scored once, after the decision)

The 7 final-exam recordings (2,584 odd label frames, **64 objects**), scored once with the default
(the chosen and the old default are the same method): median |error| **1.41° [1.18, 1.69]**,
76 % within 3° (chance 14 %, median chance error 17.8°), |error| > 7.16° in 13.8 %
[7.9 %, 20.7 %]; speed error **+0.03 m/s [−0.01, +0.07]**, median |error| 0.37 m/s (chance
1.6 m/s). In line with the held-out result. (The false-peak rate and the chance hit rate are both
357 of 2,584 frames: a coincidence, checked; only 19 frames are in both sets.)

### Channel calibration: before and after

The a29ca90 phase calibration needs the camera. Paulraj & Kailath's Toeplitz method needs nothing:
on a uniform array, uncorrelated sources give a covariance that is constant along each diagonal, and
the receivers' own gain and phase errors are what break that pattern
(`calibration.estimate_calibration_toeplitz`). Fitted blind on pms1000 (all single-object snapshots,
each detection counted once), it finds the same receiver zigzag as the camera fit:

| channel | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| camera fit (a29ca90), phase (°) | 0 | 19.8 | 2.3 | 22.7 | −6.3 | 13.7 | −3.7 | 16.1 |
| Toeplitz, blind, phase (°) | 0 | 18.5 | 0.0 | 17.5 | −10.7 | 11.0 | −5.5 | 16.5 |
| Toeplitz, blind, gain | 1.00 | 1.23 | 1.09 | 1.68 | 0.96 | 1.18 | 1.04 | 1.61 |

| calibration | default: pairs within 3° | default: single median \|error\| | ESPRIT: pairs | IAA + ML: pairs |
|---|---|---|---|---|
| none | 0.52 [0.40, 0.67] | 1.42 | 0.34 | 0.30 |
| camera phase fit on pms1000 (a29ca90, used above) | 0.76 [0.49, 0.91] | 1.42 | 0.78 | 0.64 |
| Toeplitz blind fit on pms1000 | 0.79 [0.53, 0.93] | 1.42 | 0.38 | 0.36 |
| Toeplitz blind fit on each recording itself | 0.72 [0.47, 0.85] | 1.42 | 0.73 | 0.69 |

Calibration matters for pairs (0.52 to 0.76) and not for single objects (the camera map absorbs a
pointing offset). The blind fit reaches the same result for the default without any camera, but it
also corrects gains, which helps some methods and hurts others (ESPRIT and IAA + ML drop with the
pms1000 blind fit). The calibration used by default is unchanged.

### Failures, honestly

- **No untouched recording has close pairs.** Two-object separation is still scored only on the
  a29ca90 recordings, which RadarBench has looked at before, with 18 object pairs. Nothing was tuned
  on them in this round (library defaults, choices fixed in the bar), but they are not an exam.
- **Per-object speed in a pair is worse than the pair's labelled mean speed** (an oracle baseline).
- **The ML-type ports sometimes return nothing** (SciPy reports abnormal termination in 2-4 % of
  high-SNR simulated trials); faithful to doatools, not patched.
- **CLEAN-SC as used here** returns the K strongest CLEAN components; a strong source can take both
  (they land a grid step apart). RadarBench's selection, not Acoular's; it is opt-in and not the
  default.
- **The camera limits every single-object number** (about 1.4° median error for every method).
- **Cars are worse:** 3.3-8.5° median angle error and −0.7 m/s speed bias on the two car recordings
  (3 objects), against 1.2-1.5° and ±0.06 m/s for people.

### The ten boxes

For **"Angle: verified ports of published methods"** (claim: the ports give the libraries'
answers; at the CRB in simulation; real data reported):

| box | status |
|---|---|
| 1. Bar before results | met: `tests/evidence/beamforming/bar.json`, committed 16 Dec 2026 17:32:56 CST (the bar file says 17:35, a slip; the commit time is the record) before any comparison |
| 2. Real data, independent truth | met: the libraries' own outputs (on synthetic and on 246 real TI snapshots); real accuracy against the camera |
| 3. Chance levels | met: beside every real-data score |
| 4. Held-out scoring | met: nothing tuned; decision on 7 held-out recordings |
| 5. Untouched final exam, once | met: the untouched test for the port claim was the independent reviewer's fresh lockstep (3 new 6-element ULA scenarios: close pair, mixed SNR, coherent, T = 7; plus a non-uniform [0, 1, 4, 6, 9, 10] layout; 0 mismatches), as for the GNN port; single-object accuracy: 7-recording exam scored once |
| 6. Counts and 95 % intervals | met: counts above, cluster bootstraps over objects and object pairs |
| 7. Velocity against truth | met as reporting: single objects +0.00 m/s held-out, +0.03 m/s exam; pairs reported (worse than the labelled mean speed) |
| 8. A test that re-runs the evidence | met: `tests/test_angle_ports.py` (golden file, no libraries needed; live when they are), `tests/test_validation_angle_ports.py` (data; the full re-run with `RADARBENCH_RUN_LONG=1`) |
| 9. Independent review | met: independent review 16 Dec 2026: ports read line by line, fresh lockstep, ESPRIT bug reproduced, real-data numbers recomputed, CRB and resolution re-derived, wheel licence checked. Verdict: approve, after one fix (below) |
| 10. Scope | met: the maturity entry |

Status: **stable** (promoted 16 December 2026 after the independent review), as verified ports; real-data
performance is reported, not claimed.

**The review's one blocking point, fixed: the golden-file test across platforms.** The golden test
(`tests/test_angle_ports.py::test_ports_match_golden`) compares the ports with library outputs written on
another machine. It now reads the scenario inputs from the file (it no longer re-draws them and checks a
bitwise fingerprint), and uses its own cross-platform tolerances, because last-digit BLAS/libm differences
are amplified by optimisers and eigensolvers (the reviewer measured, after a one-ulp change of the inputs,
CML moving 3.2e-6° with a flipped success flag, WSF 1.5e-6°, and 9.4e-9 relative on near-zero CRB
off-diagonals): CML/AML/WSF within 1e-3° (at most one optimiser failure skipped per scenario), CRB errors
against `sqrt(C_ii C_jj)`, MUSIC/MVDR spectra within 1e-8, MDL/AIC counts not compared when there are fewer
snapshots than elements; everything else as in the bar. The bar itself and the same-machine checks against
the live libraries are unchanged. With the stored inputs perturbed by one ulp (three draws), the test still
passes with wide margins: ML angles move at most 1.7e-6° (tolerance 1e-3°), spectra 2.3e-11 (1e-9),
root-MUSIC/ESPRIT 1e-10° (1e-6°), smoothing 6e-16 (1e-12), CRBs 2e-15 (1e-9), no optimiser failure
(`test_golden_passes_with_ulp_perturbed_inputs`).

For **"Angle: separating objects closer than a beamwidth (real-data performance)"**: boxes 1, 2,
3, 6, 8 and 10 met; 4 met for this round (nothing tuned); **5 not met** (no untouched pair data);
**7 not met** as a pass (per-object speed is reported and worse than the labelled mean speed); 9: the
review re-derived these numbers, but box 5 and 7 keep it beta.

**Beamforming (adaptive nulling)** stays beta: no reference implementation of adaptive nulling with
real array data and a known interferer was found.

Reproduce (data under `RADARBENCH_DATA_DIR`; for the live library checks doatools.py's source folder,
Acoular and pyroomacoustics importable): `radarbench.validation.angle_ports` (equivalence,
`lockstep(seed, ...)` for a fresh scenario), `radarbench.validation.angle_theory` and
`benchmarks/angle_theory_study.py` (CRB and resolution), `radarbench.validation.angle_real`
(`collect_singles`, `collect_pairs`, `score_singles`, `score_pairs`, `toeplitz_calibration`);
`benchmarks/angle_ports_golden.py` writes the golden file.

---

## 12. Single-target filters: a verified port of FilterPy

### Why this test

A tracker is two things: deciding *which* detection belongs to *which* object (association, section 10),
and turning a sequence of one object's detections into a smooth position and velocity (the *filter*).
Sections 10 and 11 checked RadarBench's tracker as a whole. This section checks the filters on their own,
with the owner's recipe of sections 10 and 11: port a reputable library's methods with credit, prove the
port gives the library's numbers, check the theory, and compare with RadarBench's own filters on real
data under a rule written beforehand. The library is **FilterPy** (Roger R. Labbe Jr, MIT), the most used
Python library of the textbook filters, with Bar-Shalom, Li and Kirubarajan's textbook as the theory.

A few words first ([tracking guide, sections 6, 7, 10 and 10b](tracking.md) explain each fully):

* **Kalman filter.** Keep a best guess (position, velocity) and how unsure it is (the covariance `P`).
  *Predict:* move the guess forward and make it less sure (the target may have accelerated: process
  noise `Q`). *Correct:* move it toward the new measurement, by an amount set by the two uncertainties
  (the Kalman gain): a precise measurement pulls hard, a confident prediction pulls little.
* **EKF and UKF.** Range, angle and Doppler are curved functions of position and velocity. The extended
  filter (EKF) uses a straight-line approximation at the current guess; the unscented filter (UKF) pushes
  a handful of chosen points through the curve instead. RadarBench's own tracker uses an EKF with two
  additions: second-order (curvature) terms and an update repeated until it settles (iterated).
* **Alpha-beta.** A Kalman filter whose gains are frozen at fixed numbers: `x += α × miss`,
  `v += β × miss / dt`. For a steadily moving target the best numbers follow from one ratio, Kalata's
  tracking index.
* **IMM.** One filter per kind of motion (straight, turning), mixed by the probability of each, which
  follows how well each predicted the last measurement.
* **NEES and NIS: is the filter honest?** A filter reports how unsure it is. NEES is the squared error
  *in units of that reported uncertainty* (`eᵀ P⁻¹ e`); if the filter is honest it averages the number of
  state components (4 here). NIS is the same for the measurement miss (`yᵀ S⁻¹ y`; averages the number of
  measured quantities, 3 here) and needs no truth. Too large: the filter is overconfident (it will
  ignore good measurements); too small: underconfident (it will chase noise). Over many simulated runs
  the averages must stay inside chi-square bounds.

### The bar (set 16 December 2026, committed 19:15:50 CST, before any comparison; amended 19:29:48 CST before any held-out scoring; amendment confirmed by the owner on 16 Dec 2026, after the independent review)

Machine-readable copy: `tests/evidence/filters_filterpy/bar.json` (commit 9ac7c60, before any port was compared
with FilterPy, before any theory check and before any filter ran on the real data named there), and its
amendment 1 (commit 1a02d20, after the development results, before any held-out or final-exam scoring).

**Sources and licences.**

| method | source | licence | port or compare-only |
|---|---|---|---|
| KalmanFilter, ExtendedKalmanFilter (predict, update), UnscentedKalmanFilter with MerweScaledSigmaPoints and unscented_transform, IMMEstimator, GHFilter, GHKFilter, Q_discrete_white_noise, Q_continuous_white_noise, the g-h gain helpers, stats.logpdf, stats.NEES | FilterPy 2.0.0 (Roger R. Labbe Jr) | MIT | port (`radarbench.filters_filterpy`, NumPy only) |
| ExtendedKalmanFilter.predict_update | FilterPy 2.0.0 | MIT | not ported (it evaluates the Jacobian before the prediction) |
| steady-state alpha-beta gains (tracking index) | Kalata 1984, via Bar-Shalom et al. 2001 sec. 6.5 | paper, book | compare-only (closed form) |
| IMM equations; NEES/NIS tests; coordinated-turn model | Bar-Shalom et al. 2001, secs. 11.6, 5.4, 11.7 | book | compare-only (equations) |

No GPL code is copied.

**1. Port equivalence** (same machine, live FilterPy): states within 1e-9 relative, covariances (and `S`,
`K`) within 1e-9 relative, log-likelihoods 1e-9, IMM probabilities 1e-9, g-h outputs and gains 1e-12,
`Q` 1e-15, at every step. Why 1e-9: the port uses NumPy where FilterPy uses SciPy (`inv`, `cholesky`,
the Gaussian log-likelihood), which round differently in the last bit, and a Kalman recursion multiplies
such differences by the condition number of `P` over hundreds of steps; 1e-9 leaves a 100x margin and is
still a million times smaller than anything that matters for a radar track. RadarBench's own filters
must meet the same tolerances wherever they are meant to be the same maths. A golden file stores the
inputs and FilterPy's outputs so the test runs without FilterPy, with looser portable tolerances (1e-6)
and a one-ulp perturbation test.

**2. Theory (simulation).** Kalata's gains within 1e-9; a correctly tuned Kalman filter consistent (average
NEES and NIS inside the 95 % chi-square bounds for at least 90 % of 100 steps over 100 runs), and an
overconfident one (`Q` / 100) caught; IMM: averaged over 50 runs, the turning model's probability above
0.5 within 2 s of a turn starting, at least 0.7 during the turn and the straight model's at least 0.7 on
the straight legs (each excluding its first 2 s).

**3. Real data (TI AWR1843, camera truth).** *Segments* (labels only): runs of at least 30 frames in which
one labelled object moves, with no other labelled object within 1.5 m and 25°. *Measurements*: in each
frame, the strongest detection of the standard pipeline within ±1 m and ±8° of the camera truth; the same
sequence goes to every filter, so association plays no part. *Split*: development = the six recordings
tracking was developed on (14 objects); held-out = bm1s007, mlms001, pbms004, mlms000, pcms001, cm1s014,
cm1s000 (29 objects, for the decision); final exam = pms3000, mlms006, pcms002, pbms002, bcms000,
pcms005, cm1s003 (27 objects, scored once after the decision). No tracker or filter had been scored on
the 14 held-out and exam recordings. *Settings, never tuned*: the TI settings of `run_chain`
(`sigma_a` 2 m/s², angle 1°, range 0.1 m and velocity 0.1 m/s unless the detection carries its own),
the same process noise, measurement noise and start for every filter, so only the algorithm differs.
*Metrics*: median position error, radial-velocity error against the labelled range rate (moving frames),
2-D velocity error against the camera (the owner's standing rule: velocity against truth), each with a 95 %
cluster-bootstrap interval over objects and a chance level (every estimate paired with the truth half a
recording away).

**4. Default-switch rule.** The default is the Tracker's own filter (`motion="cv"`, second-order,
iterated). A ported filter (EKF, UKF, IMM) replaces it only if it is no worse on all three metrics and
strictly better on at least one with non-overlapping intervals.

**Amendment 1 (written after the development results, before any held-out scoring).** On the development
recordings the registered set-up gave every filter the pipeline's *per-detection* noise: a few millimetres
in range and a fraction of a mm/s in Doppler (the spread of one peak). A walking person's strongest echo
jumps between body parts by tenths of a metre and tenths of a m/s from frame to frame, so the filters were
told the measurements were up to a thousand times more precise than they are. The innovation test showed
it at once: median NIS about 600 where 3 is expected. With no gate (taken out on purpose here) every
filter is then dragged off course; RadarBench's iterated filter worst (kilometres), the others to about 1 m,
all worse than the raw detections. That measures a wrong noise model, not the filters. So **comparison B**
was added: everything the same, but every detection gets the fixed TI noise (0.1 m, 1°, 0.1 m/s; values
written before any data were seen, not tuned). The registered **comparison A** is still run and
reported, and **a switch now needs the rule to pass in both A and B**, which can only make a switch
harder, never easier.

*Three things the independent review asked to be said plainly.* (1) **The amendment was not
outcome-blind.** The development result of comparison B (`dev_B.json`: every filter tied) was already on
disk at 19:29:30 when amendment 1 was committed at 19:29:48, so its author had seen that B would not
favour any candidate on development data. (2) **B has little power to rank these filters.** On a walking
person at 30 frames a second they all behave almost linearly, and the camera truth limits every position
error at about 0.38 m, so a tie is the expected outcome; "default unchanged" below therefore means *no
evidence for a switch*, not *the default is verified best*. (3) **Amendment 1 was confirmed by the owner on 16 Dec 2026, after the independent review.** The port claim does not depend on it (the reviewer agrees); only the default-filter decision does.

**5. Scope (proposed).** "Stable as a verified port of FilterPy 2.0.0; consistent in simulation;
RadarBench's own EKF, IMM, alpha-beta and process noise equal to FilterPy where they are the same maths;
real-data accuracy on TI AWR1843 single objects reported, not claimed."

### Results: port equivalence (16 December 2026)

*Credit: `radarbench.filters_filterpy` is adapted from FilterPy (Roger R. Labbe Jr, MIT licence); the
notice is in `THIRD_PARTY_LICENSES`.*

`radarbench.validation.filters_ports` feeds identical inputs to the port and to FilterPy and compares
every output of every step.

| inputs | compared | mismatches | largest difference |
|---|---|---|---|
| 50 seeded scenario sets (1-D and 2-D Kalman filters with missed measurements, EKF and UKF on range/angle/Doppler, IMMs of 2 and 3 models through a turn, g-h and g-h-k filters, every Q and gain helper, log-likelihoods, NEES; 200 steps each) | 4,400 outputs (60,000 filter steps) | **0** | linear Kalman filter and g-h filters, gains, Q: **0** (bit-identical); EKF 1.3e-13; UKF 4.0e-12; IMM 1.6e-11 |
| real TI measurement sequences of every segment (development, held-out and exam), comparison B | 28,098 steps × 3 filters | **0** | EKF 1.1e-12, UKF 3.5e-13, IMM 2.6e-10 |
| the same sequences, comparison A (the per-detection noise) | 28,098 steps × 3 filters | EKF 1.4e-9, UKF 1.1e-7, IMM diverges | explained below |

**Comparison A on real data is ill-conditioned, and FilterPy disagrees with itself there too.** With the
per-detection noise the innovations are tens of times their predicted spread and `S` has condition numbers
up to 2 million, so last-bit differences grow. Yardstick: FilterPy against FilterPy, with every measured
range and Doppler changed by one ulp (one part in 10^16), moves by EKF 1.2e-9, UKF 3.0e-7, and its IMM
diverges by the same order: port against FilterPy 27.1 (relative, in the state), FilterPy against itself
14.8 (one draw of the one-ulp change). Both models' likelihoods fall below 10^-308 and are floored, so which
one wins is decided by rounding. The port stays within FilterPy's own sensitivity, so these are explained, not
fixed: no port can do better than the library agrees with itself.

**RadarBench's own filters against FilterPy** (`filters_ports.ours_vs_filterpy`, 50 scenario sets, 750
outputs, 0 mismatches):

| RadarBench | FilterPy | largest difference |
|---|---|---|
| `Tracker(second_order=False, iterations=1)`, `motion="cv"`: predict and Joseph-form update, likelihood | `ExtendedKalmanFilter`, same F, Q, R, H, angle-wrapping residual | 7e-15 (states, covariances), 4e-13 (log-likelihood) |
| `Tracker(motion="imm")` (plain EKF steps): per-model states and covariances, probabilities, combined estimate after an update | `IMMEstimator` of a CV and a CT EKF | 3.6e-10 |
| `AlphaBetaFilter(alpha, beta)` | `GHFilter` | 3.4e-14 |
| `tracking._cv_q(dt, sigma_a)` | `Q_continuous_white_noise(2, dt, sigma_a² dt)` | 2.4e-16 |
| `tracking.nees` | `stats.NEES` | 1.5e-15 |

No RadarBench code needed changing to get there. **Intentional differences** (each shown by a test in
`tests/test_filters_filterpy.py`): the Tracker's default update adds second-order terms and iterates (not
FilterPy's maths, on purpose, section 6 of the tracking guide); after a *prediction* RadarBench combines
the IMM models with the predicted probabilities, FilterPy with the previous ones (about 1e-4 different);
on a frame with no detection RadarBench keeps the predicted model probabilities, FilterPy has no
missed-frame step; when a model's likelihood underflows below 1e-308 FilterPy floors it at that value and
RadarBench lets it be 0 (the comparison stops there; it never happened in the 50 scenario sets once each
run started from a real measurement); `_cv_q` is the continuous white-noise model scaled by `dt`, not
FilterPy's discretised one; `AlphaBetaFilter`'s `gamma` blends in a Doppler measurement, it is not
FilterPy's g-h-k acceleration gain; `motion="adaptive"` is a three-model IMM, not an adaptive-noise
estimator. There is no constant-acceleration model in the tracker (the port has one: `dim=3`).

### Results: theory (simulation)

| check | bar | result |
|---|---|---|
| steady-state alpha-beta gains vs Kalata's closed form (9 tracking indices, 2 time steps) | within 1e-9 | **met**: worst 3.7e-14; Kalata's β(α) relation (AlphaBetaFilter's default β) 1.8e-14; g-h filter vs steady-state Kalman filter 6.8e-14 |
| Kalman filter consistency, 100 runs × 100 steps | ≥ 90 % of steps inside the 95 % bounds | **met**: NEES 94 % (average 4.05, bounds 3.46-4.57), NIS 98 % (2.02, bounds 1.63-2.41) |
| the same filter overconfident (Q / 100) | caught (< 50 % inside) | **met**: 8 % inside, average NEES 134 |
| IMM: turning model's probability above 0.5 after the turn starts | within 2 s | **met**: port 1.1 s, RadarBench 1.2 s |
| IMM: turning model's probability during the turn (after 2 s) | ≥ 0.7 | **not met**: port 0.59, RadarBench 0.59 |
| IMM: straight model's probability on the straight legs (after 2 s) | ≥ 0.7 | **not met**: port 0.66 / 0.65, RadarBench 0.66 / 0.65 |
| textbook IMM written from Bar-Shalom's equations vs the ported IMM (50 steps) | 1e-12 | **met** |
| reported: EKF, UKF and RadarBench's filter on range/angle/Doppler, 100 runs | (no bar) | all roughly honest: NEES inside 90 / 99 / 96 % of steps, NIS 95 / 93 / 93 %; plain EKF 15 % high in its first 10 frames, RadarBench's second-order filter 0 % |

**Why the IMM probabilities stay near the middle.** Both IMMs behave the same (0.59 vs 0.59), so it is
the models, not the code. With `sigma_a` = 2 m/s² the straight model can follow a person-speed turn (5 m/s
at 0.3 rad/s needs 1.5 m/s² sideways), and the turning model with a turn rate near zero *is* the straight
model, so neither is ever much more likely than the other. The IMM still does its job (it follows the
turn); it just cannot say confidently which motion it is in. *Exploratory, after the result, not part of
the bar:* with a quieter straight model (`sigma_a` 0.2 m/s² for it alone) the straight legs reach 0.90 for
both IMMs, but the turn still only 0.52.

### Results: real data (TI AWR1843, camera truth)

Held-out, **comparison B** (fixed noise): 29 objects, 4,199 scored frames; median, 95 % interval over objects.

| filter | position error, m | radial velocity error, m/s | 2-D velocity error, m/s | radial bias, m/s | median NIS (3 = honest) |
|---|---|---|---|---|---|
| **RadarBench (default: iterated, second-order EKF)** | 0.382 [0.283, 0.642] | 0.271 [0.223, 0.358] | 0.597 [0.495, 0.841] | +0.002 | 2.2 |
| FilterPy EKF (port) | 0.382 [0.284, 0.648] | 0.270 [0.222, 0.356] | 0.594 [0.496, 0.837] | +0.003 | 2.3 |
| FilterPy UKF (port) | 0.382 [0.282, 0.642] | 0.270 [0.222, 0.356] | 0.592 [0.493, 0.840] | −0.001 | 2.3 |
| FilterPy IMM (port) | 0.380 [0.284, 0.646] | 0.271 [0.224, 0.361] | 0.602 [0.499, 0.854] | −0.000 | — |
| RadarBench plain EKF / IMM / adaptive (reported) | 0.382 / 0.380 / 0.381 | 0.270 / 0.270 / 0.270 | 0.594 / 0.607 / 0.604 | | |
| raw detections (no filter) | 0.414 [0.314, 0.659] | 0.283 [0.232, 0.369] | — | +0.002 | |
| alpha-beta on range alone (Kalata gains, λ = 0.022) | — | 0.298 [0.233, 0.439] | — | −0.011 | |
| chance | 8.1-8.2 | 2.65-2.69 | 3.1-3.2 | | |

Every filter is about 8 % better than the raw detections in position and 5 % in radial velocity, and gives a
2-D velocity (0.6 m/s off; the raw detections have none), but the filters are **indistinguishable from
each other** (differences of 0.002 m and 0.001 m/s, intervals almost identical). Their innovations are
about as large as they expect (NIS 2.2-2.3).

Held-out, **comparison A** (as registered: per-detection noise; NIS 570-75,000 where 3 is honest):
RadarBench's default diverges (median position error 15 m [3.6, 704]); the FilterPy EKF and UKF and
RadarBench's plain EKF reach 1.8-1.9 m, radial velocity 0.297-0.298 m/s, 2-D velocity 2.9-3.1 m/s; the
IMMs 2.1 m; all far worse than the raw detections (0.41 m). Development data agree in both comparisons
(`tests/evidence/filters_filterpy/results.json`).

### Default-switch decision

* Comparison A alone (as registered) would switch: the FilterPy EKF, UKF and IMM all qualify (no worse
  anywhere; the EKF and UKF strictly better on both velocities, the IMM on all three), and the EKF wins.
  The FilterPy EKF *is* RadarBench's plain EKF (`second_order=False, iterations=1`) to the last digit.
* Comparison B: no candidate is strictly better on anything (the intervals overlap almost completely).
* **Decision under amendment 1: no switch. RadarBench's default filter stays**, and the ports stay opt-in.
  This means *no evidence for a switch* (B cannot rank these filters), not that the default is verified
  best, and it rests on amendment 1, **confirmed by the owner on 16 Dec 2026, after the independent review**. A and B disagree: what A shows is that *without a gate and with a noise model far too optimistic*, the
  iterated update runs away. Inside the Tracker every detection is first gated (section 4 of the tracking
  guide). Whether that protects it is **untested**: with an innovation spread `S` this small the gate may
  instead reject most of a person's detections, so the tracker would lose and restart tracks rather than
  run away. Either way the per-detection noise the pipeline attaches is not the right noise for a person's
  echoes (fed detections: median 3 mm in range and 0.9 mm/s in Doppler; over all detections 13 mm and
  3.9 mm/s here, about 18 mm and 4.9 mm/s in the reviewer's count; real frame-to-frame scatter: tenths of a
  metre and tenths of a m/s).

### Final exam (scored once, after the decision)

The old default and the filter comparison A would have chosen, 7 untouched recordings, 27 objects,
2,474 frames:

| comparison | filter | position error, m | radial velocity error, m/s | 2-D velocity error, m/s | radial bias, m/s | NIS |
|---|---|---|---|---|---|---|
| B | RadarBench default | 0.446 [0.380, 0.505] | 0.331 [0.272, 0.408] | 0.694 [0.604, 0.821] | +0.087 | 4.3 |
| B | FilterPy EKF | 0.438 [0.373, 0.499] | 0.330 [0.269, 0.410] | 0.702 [0.612, 0.863] | +0.089 | 4.5 |
| A | RadarBench default | 36 [14, 458] | 104 [2.9, 3556] | 240 [38, 4159] | +104 | 1.3e7 |
| A | FilterPy EKF | 3.79 [1.80, 5.73] | 0.405 [0.331, 0.491] | 5.01 [3.22, 7.80] | +0.167 | 1,981 |
| | chance | 7.1-8.2 | 1.5 | 2.5-5.7 | | |

The exam confirms both pictures: in B the two filters are the same within their intervals; in A the
default runs away and the plain EKF degrades.

*Since 17 December 2026 (section 13):* the chain's error bars include a floor for an object's wander and the
default filter's iterated update is guarded. This section's numbers are for the error bars and the filter as
they were on 16 December; its harness pins both (`uncertainty_model="crb"`, `iteration_guard=False`) so they
reproduce. With today's defaults, comparison A no longer runs away (0.385 m, a tie with the FilterPy EKF).

### Failures, honestly

- **The IMM switching bar is not met** (0.59 during the turn, 0.65-0.66 on the straight legs, bar 0.7),
  by the port and by RadarBench alike: a property of the `"imm"` preset's models, explained above.
- **The registered real-data set-up was wrong**, and the bar was amended after the development results.
  The amendment was written and committed before any held-out data were scored and can only make a switch
  harder, but it is a change after seeing data (including the development tie in B), and it was
  **confirmed by the owner on 16 Dec 2026, after the independent review**.
- **The pipeline's per-detection noise is far too optimistic for people** (NIS about 600). RadarBench's
  default filter runs away when it is fed such detections without a gate, and the plain EKF does not. What
  happens inside the tracker, with its gate, is untested (the gate may reject most of a person's
  detections instead). This is a finding about the tracker's default
  filter that the tracker's own entry should carry.
- **The camera limits every number** (single-camera depth: tenths of a metre), so 0.38 m position error
  is mostly the truth's error; the filters cannot be ranked below that.
- **NIS on the exam is 4.3-4.5 (3 = honest)**: the fixed TI noise is slightly optimistic there.
- **Single objects only**, people mostly; cars are worse (about 1 m/s radial-velocity error on the two
  short car recordings, as in section 11).
- **No real-data comparison of alpha-beta-gamma**, CT or CA models (the bar reported them only in theory).

### The ten boxes

For **"Single-target filters: verified port of FilterPy"** (claim: the port gives FilterPy's numbers;
RadarBench's own filters equal FilterPy where the maths is the same; consistent in simulation; real data
reported):

| box | status |
|---|---|
| 1. Bar before results | met for the port and theory claims (`tests/evidence/filters_filterpy/bar.json`, commit 9ac7c60, 19:15:50 CST, before any comparison); the real-data part was amended after the development results (the B tie was on disk) and before held-out scoring (commit 1a02d20, 19:29:48 CST); amendment 1 confirmed by the owner on 16 Dec 2026, after the independent review |
| 2. Real data, independent truth | met: FilterPy's own outputs (synthetic and 28,098 real steps); real accuracy against the camera |
| 3. Chance levels | met: beside every real-data score |
| 4. Held-out scoring | met: nothing tuned; decision on 7 held-out recordings (29 objects) |
| 5. Untouched final exam, once | met. Port claim: the independent reviewer's fresh `lockstep(918273)` and `lockstep(31337, 300)` (0 of 88 mismatches each), plus their own constant-acceleration (6-state) fading-memory Kalman filter with misses, an off-origin bearing/range UKF with angle wrapping and a 2-model manoeuvring IMM (39 quantities, 0 over tolerance), and a textbook IMM from Bar-Shalom 11.6.6 (1e-12). Real data: 7 recordings, scored once after the decision |
| 6. Counts and 95 % intervals | met: counts above, cluster bootstrap over objects |
| 7. Velocity against truth | met as reporting: radial velocity against the labelled range rate and 2-D velocity against the camera, every filter, held-out and exam |
| 8. A test that re-runs the evidence | met: `tests/test_filters_filterpy.py` (golden file, no FilterPy needed; live when it is), `tests/test_validation_filters_real.py` (data; full re-run with `RADARBENCH_RUN_LONG=1`) |
| 9. Independent review | met: independent review 16 Dec 2026: port read line by line against FilterPy 2.0.0; fresh locksteps; licence and wheel checked; defaults bit-identical over 4,340 track outputs; real-data medians recomputed. Verdict: approve (with the fixes listed in the CHANGELOG) |
| 10. Scope | met: the maturity entry |

Status: **stable** (promoted 16 December 2026 after the independent review) as a verified port, with a
narrowed scope: the IMM mode-probability levels (one theory item, bar 0.7 not met) and any real-data
ranking of filters are *not covered*; real-data accuracy is reported, not claimed; the default-filter
decision rests on amendment 1 (confirmed by the owner on 16 Dec 2026, after the independent review) and means "no evidence for a switch". The
log-likelihood port has a thin margin on near-singular covariances (the reviewer saw 7.1e-10 against the
1e-9 bar).

For the **multi-target tracker** (`radarbench.Tracker`): it stays beta; its boxes are as in section 10, plus
the untested runaway question above.

Reproduce (data under `RADARBENCH_DATA_DIR`; FilterPy for the live checks):
`radarbench.validation.filters_ports` (`lockstep(seed)`, `ours_vs_filterpy`),
`radarbench.validation.filters_theory` (`kalata_check`, `kf_consistency`, `radar_consistency`,
`imm_switching`), `radarbench.validation.filters_real` (`collect`, `score`, `decide_both`,
`real_lockstep`, `self_sensitivity`); `benchmarks/filters_filterpy_golden.py` writes the golden file.

## 13. Per-detection uncertainty: error bars a tracker can trust

### Why this test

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

### The bar (set 17 December 2026, committed before any calibration statistic, floor or new tracker result)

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
  isolated moving object, so there is no fresh exam; the held-out set and the independent reviewer are
  the safeguards.
* **No regressions:** every stable entry's evidence test passes unchanged; if one cannot, stop and report.

### Results: the floors (tuning recordings only; committed in 04d7bbe before any held-out scoring)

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

### Results: held-out recordings (the decision)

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

### Results: the tracker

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

### Reproducing the older sections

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

### Failures, honestly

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
- **How often the guard acts, and a fix after the review (18 Dec 2026).** In normal gated use (RadarBench's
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

## 14. Track confirmation under realistic error bars

### Why this test

A tracker cannot tell, from one detection, whether it comes from a real object or from noise, clutter or a
sidelobe. So it starts a *tentative* track from every detection that no existing track explains, and keeps
it hidden. Only when the tentative track has shown that it *persists*, i.e. that new detections keep landing
where it predicted, is it **confirmed** and reported. That waiting is **confirmation**. The classic rule is
**M-of-N**: report a track once it has M hits in its first N frames (RadarBench's TI settings use 5 of 6).
A false alarm rarely lands inside the same small window several frames running, so it dies before it is
reported, while a real object keeps feeding its track.

The catch is the word *small*. Each track only accepts detections inside its **gate**, a window sized by the
detections' error bars. Section 13 made those error bars honest, and on real objects that made them tens to
hundreds of times larger. A larger gate catches more of an object's own scattered detections (coverage went
up), but it also catches more unrelated echoes, so a chance run of 5 hits in 6 frames became much more likely.
The M-of-N numbers were chosen when the gates were tiny. Since then both trackers confirm about twice as many
tracks away from every labelled object on the TI recordings (section 13).

A rule that counts hits treats a hit as a hit, whatever the gate size. A **track score** does not: it adds up,
hit by hit, how much better "a real object" explains each detection than "a chance echo" does, and a hit in a
huge gate is weak evidence. That is the idea this section tests.

### The bar (set 21 December 2026, 15:21 CST, committed before any candidate was run or any score of this study computed)

Machine-readable copy: `tests/evidence/track_confirmation/bar.json`; scoring: `radarbench.validation.confirmation_retune`.

* **Trackers.** Today's RadarBench tracker (TI noise settings plus `raw_adc_awr1843.ROBUST_TRACKER`, guard on;
  section 13's gated table) and today's GNN (`tracking_scores.gnn_factory("ti")`). **The GNN's default stays
  the verified Stone Soup port, bit for bit**: any GNN change is opt-in and only reported. No tracker or option
  may use labels, classes or truth.
* **Data.** TI AWR1843 with the camera truth of *every* labelled object, today's chain with spread grouping.
  Split as in sections 12 and 13: tuning (6 recordings: diagnosis and all iterations), held-out (7: the
  decision, scored once after freezing), exam (7: scored once afterwards). **None is fresh**: section 13
  already scored both trackers on the held-out set. CARRADA held-out as a no-harm guard. RadarScenes is not
  used (only two sequences on disk and slow on the shared cores).
* **Metrics.** Coverage per class; **off-object tracks per frame** (more than 2 m from every labelled object)
  split into *static* (radial speed under 0.3 m/s) or *moving*, and *short-lived* (reported for less than 1 s
  in all) or *persistent*; duplicates per object (extra tracks on an object that has one); GOSPA; velocity
  against the truth, radial (median |error| and bias) and 2-D; time to confirm (frames from the detector first
  seeing an object to a confirmed track on it).
* **Static scenery is real.** Only the people, cyclists and cars are labelled. A static, persistent track 30 m
  away is most likely a parked car or a pole, so it is reported, never counted as a false track; a drop of more
  than 30 % in those is flagged as a possible loss of real scenery.
* **Pass (held-out, RadarBench's tracker, against today's defaults on identical detections):** off-object
  *moving short-lived* tracks per frame down by at least 40 % (P1) and duplicates per object down by at least
  40 % (P2), with coverage per class not below today's minus 0.02 (G1), median time to confirm per class at
  most 2 frames later (G2), radial and 2-D velocity errors not worse beyond interval overlap (G3), GOSPA at
  most 1.05 x today's (G4), and on CARRADA held-out coverage per class at most 0.02 lower, false tracks at most
  1.10 x and velocity bias at most 0.05 m/s worse (G5).
* **Process.** A cause table on tuning; at most 3 iterations on tuning, stopping at the first that passes there;
  the candidate's code and settings committed before held-out scoring. If it passes it becomes the RadarBench
  tracker's default (old rule kept as an option); if it fails it stays opt-in.

### Diagnosis: where today's off-object tracks come from (tuning recordings only)

Six tuning recordings, 5,368 labelled frames, today's defaults. Each off-object track-frame is put in one of
the four groups, then described: how far from the radar, whether it sits 2-5 m from a labelled object at that
object's Doppler (a part or ghost of it), whether another confirmed track is within 3 m at the same Doppler,
whether its range slope over its life disagrees with its mean Doppler by more than 0.5 m/s, how long it
lived and its track score when it was confirmed.

| RadarBench's tracker | per frame | within 1 m of the radar | at the range edge (≥ 27.5 m) | part of a labelled object | beside another track | range slope ≠ Doppler | median life, frames | median score at confirmation |
|---|---|---|---|---|---|---|---|---|
| moving, short-lived | 0.58 | 50 % | 15 % | 7 % | 14 % | 44 % | 8 | −5.0 |
| moving, persistent | 0.18 | 11 % | 10 % | 9 % | 0 % | 3 % | 108 | 32.5 |
| static, short-lived | 0.91 | 68 % | 25 % | 7 % | 8 % | 24 % | 14 | −2.3 |
| static, persistent | 0.65 | 15 % | 63 % | 8 % | 0 % | 3 % | 65 | 27.2 |

(The points within 1 m of the radar and at the range edge most likely share one cause, receiver noise: [section 16](#16-false-points-at-0-m-and-how-to-remove-them).)

| GNN (default) | per frame | within 1 m of the radar | at the range edge | beside another track | median life, frames |
|---|---|---|---|---|---|
| moving, short-lived | 0.42 | 40 % | 27 % | 45 % | 15 |
| moving, persistent | 1.60 | 69 % | 16 % | 71 % | 129 |
| static, short-lived | 0.74 | 18 % | 53 % | 33 % | 19 |
| static, persistent | 5.15 | 51 % | 39 % | 57 % | 132 |

What this says:

1. **On these recordings, most short-lived junk sits at the radar itself.** 3.5 detections per frame (after
   grouping) come out of the chain in the first range bin, within about 1 cm of 0 m: 3.49 on tuning, 3.19 on
   held-out, 3.81 on the exam. The cause is
   a near-zero-frequency level that changes from chirp to chirp, separately in each receiver, as slow (1/f-type)
   receiver noise would. A constant offset is ruled out. Leakage is not supported as the main cause, but not
   excluded without a transmitter-off recording.
   Measured on 60 tuning frames: this energy is coherent between the two transmitters in the same receiver (0.72)
   and independent between receivers (0.22, where chance gives about 0.19). Removing the frame-average offset leaves
   5.50 points per frame in the first bin (before grouping); removing each chirp's own mean leaves 0.37. "Most"
   holds on tuning only: on held-out 24 % of the moving and 34 % of the static short-lived tracks sit within 1 m of the radar. A track
   started there is degenerate: at zero range a few centimetres of position error is any bearing at all, so
   every gate is huge and every hit is weak evidence. Its track score shows it: −5 and −2 at confirmation,
   against 25 to 49 (10th to 90th percentile) for the tracks on labelled objects. M-of-N cannot tell.
2. **"Static, so plausibly real scenery" (section 13's reading) is only partly right.** For the GNN, half of the static
   persistent tracks and two thirds of the moving persistent ones are these near-zero-range points, within 1 m of the radar; for
   RadarBench's tracker, 63 % of the static persistent ones sit at the last range bin (28.3 m). Those are most likely
   the same receiver noise, not distant scenery: the FFT is circular, so the last bin is also the neighbour of bin 0 ([section 16](#16-false-points-at-0-m-and-how-to-remove-them)).
   Both are reported, not counted against the bar.
3. **Most duplicates look like limbs, not halves of a car.** 1,662 object-frames had an extra track on the object; 30 % of
   these are a real neighbour (another labelled object), but the rest sit a median 0.56 m from the object's main
   track, 19 dB weaker, with a radial velocity 1.9 m/s different, as swinging arms and legs would give (micro-Doppler).
   That is an inference from distance, strength and Doppler: the labels do not mark limbs.
   The merging rule asks for the same radial velocity (within 1 m/s), so it never joined 83 % of them.

### Iterations (tuning only)

**Iteration 1** answered both causes with principled rules, using textbook constants and nothing fitted ($\alpha$ and
$\beta$ below are design inputs, not measured error rates):

* **Wald's sequential test on the existing track score** (docs/tracking.md, section 8): confirm a tentative
  track only once, besides its 5 hits in 6 frames, its score has reached $\ln\frac{1-\beta}{\alpha} = 13.7$
  ($\alpha = 10^{-6}$, $\beta = 0.1$), and drop it as soon as the score falls below $\ln\frac{\beta}{1-\alpha} = -2.3$.
  (`confirm_score=13.7, delete_score=-2.3`.)
* **Weak parts**: a tentative track within 1 m of a confirmed one whose echo is at least 6 dB weaker is taken
  for a part of that object, whatever its Doppler (`part_range=1.0, part_db=6.0`; 6 dB is the sidelobe rule's value).

On tuning it passed every check: moving short-lived off-object tracks 0.584 → 0.195 per frame (−67 %),
duplicates 0.212 → 0.055 per object (−74 %), coverage per class within +0.004, time to confirm unchanged,
velocity slightly better, GOSPA 3.92 → 3.03; CARRADA tuning unchanged. The iterations stopped there, as the
bar says, and the candidate was frozen (commit 42eef3d, `tests/evidence/track_confirmation/frozen.json`) before any
held-out score.

### Results: held-out recordings (the decision) and exam

Seven held-out recordings (4,700 labelled frames, 135 object passes), scored once; the exam (7 recordings,
5,550 frames, 125 passes) once afterwards. 95 % intervals: one-second blocks for per-frame rates, object
passes otherwise.

| held-out, RadarBench's tracker | today's defaults | frozen candidate | change | bar |
|---|---|---|---|---|
| **off-object, moving, short-lived** (P1) | 1.50 [1.34, 1.67] | 1.05 [0.88, 1.22] | **−30 %** | −40 %: **failed** |
| **duplicates per object** (P2) | 0.333 [0.214, 0.507] | 0.191 [0.109, 0.310] | **−43 %** | −40 %: passed |
| off-object, moving, persistent | 0.78 [0.66, 0.89] | 0.81 [0.70, 0.93] | +4 % | reported |
| off-object, static, short-lived | 1.45 [1.32, 1.59] | 1.15 [1.01, 1.28] | −21 % | reported |
| off-object, static, persistent | 1.32 [1.19, 1.44] | 1.45 [1.33, 1.58] | +11 % | reported |
| all off-object | 5.05 [4.72, 5.37] | 4.46 [4.16, 4.77] | −12 % | |
| coverage: people / cyclists / cars | 0.980 / 0.803 / 0.580 | 0.980 / 0.796 / 0.579 | | ≥ −0.02: passed |
| duplicates per car | 1.03 [0.81, 1.22] | 0.68 [0.52, 0.82] | −34 % | |
| time to confirm, median (people / cyclists / cars) | 0 / 0 / 1 frames | 0 / 0 / 1 frames | | ≤ +2: passed |
| radial velocity, median \|error\| | 0.325 [0.251, 0.492] m/s | 0.303 [0.240, 0.450] m/s | | overlap: passed |
| radial velocity, bias | −0.006 [−0.052, 0.030] m/s | +0.004 [−0.035, 0.048] m/s | | |
| 2-D velocity, median error | 0.612 [0.515, 0.843] m/s | 0.604 [0.507, 0.827] m/s | | overlap: passed |
| GOSPA | 7.36 [6.99, 7.73] | 6.52 [6.18, 6.85] | −11 % | ≤ 1.05x: passed |
| CARRADA held-out: coverage ped / cyc / car, false per frame | 0.661 / 0.863 / 0.908, 0.119 | 0.661 / 0.863 / 0.908, 0.118 | | passed |

| exam (scored once, after the decision) | today's defaults | frozen candidate | change |
|---|---|---|---|
| off-object, moving, short-lived (P1) | 1.30 [1.14, 1.49] | 0.77 [0.62, 0.93] | −41 % (would pass; −39 %, a miss, with the [corrected antenna order](#sections-13-to-16)) |
| duplicates per object (P2) | 0.233 [0.155, 0.320] | 0.162 [0.100, 0.234] | −30 % (would fail) |
| off-object, static, persistent | 1.09 [0.96, 1.22] | 1.37 [1.25, 1.51] | +27 % |
| coverage: people / cyclists / cars | 0.787 / 0.968 / 0.731 | 0.798 / 0.975 / 0.735 | |
| radial velocity \|error\| / 2-D error | 0.406 / 0.774 m/s | 0.396 / 0.764 m/s | |
| GOSPA | 5.58 | 4.82 | −14 % |

**Decision: failed.** On held-out every check passed except P1: the moving short-lived tracks fell by 30 %, not
40 %. The options stay **opt-in**; RadarBench's tracker keeps its defaults (`Tracker()` and
`raw_adc_awr1843.ROBUST_TRACKER` unchanged), and so does the GNN. The exam shows the same picture the other way
round (P1 −41 %, P2 −30 %; with the corrected antenna order P1 is −39 %, a miss, and [rounding decides which](#sections-13-to-16)). The coverage, time-to-confirm and velocity checks passed, but they could not see a
real cost of the weak-part rule, described next. One recording did lose coverage even by the bar's own measure:
the short car recording cm1s000 fell from 0.653 to 0.587 (88 frames, too few to move the pooled figure).

### What the bar could not see: the weak-part rule removes real people

Two people can walk 0.8 m apart, and a person can stand 0.7 m from a car. If one echo is 6 dB weaker, the
weak-part rule takes that person for a limb of the other and removes their track. The bar's metrics missed this for
two reasons. An object counts as *covered* if **any** track is near it, so the neighbour's track covers both. And a
second track near an object counts as a *duplicate*, even when it is the neighbour's own, so removing a real
person's track improved the duplicate score.

**In simulation** (share of frames in which the weaker object has a track of its own; 8 runs each):

| scene | RadarBench today | frozen candidate | GNN today | GNN with the options |
|---|---|---|---|---|
| walker overtakes 0.8 m aside, 1.5 m/s faster, echo 3 dB weaker | 100 % | 100 % | 100 % | 100 % |
| the same, 8 or 15 dB weaker | 100 % | **73 %** | 100 % | 100 % |
| person passing 0.7 m from a car track, 1.5 m/s apart, 10 or 20 dB weaker | 100 % | **66 %** | 100 % | 100 % |
| side by side 0.8 m apart at the same speed, 20 dB weaker | 1 % (already merged) | 0 % | 100 % | **62 %** |

**On the TI recordings**, tracks and labelled objects paired one to one (a track may serve one object only, within
1.5 m), over the object-frames with another labelled object less than 1 m away:

| own track / object-frames | today | score test alone | weak-part rule alone | both (frozen) |
|---|---|---|---|---|
| RadarBench, tuning | 434 / 516 | 433 / 516 | **283 / 516** | 279 / 516 |
| RadarBench, held-out | 27 / 54 | 27 / 54 | 27 / 54 | 27 / 54 |
| RadarBench, exam | 11 / 40 | 12 / 40 | 12 / 40 | 12 / 40 |
| GNN, tuning | 470 / 516 | 470 / 516 | **344 / 516** | 344 / 516 |
| GNN, held-out | 34 / 54 | 34 / 54 | 33 / 54 | 33 / 54 |
| GNN, exam | 31 / 40 | 31 / 40 | 31 / 40 | 31 / 40 |

Nearly all of the loss is in one recording of people walking together (mlms003: 431 → 281 of 512). Held-out and
exam hold too few such frames to confirm or rule out the loss. A caveat: some of the lost second tracks may have
been limb echoes that happened to lie near the neighbour (in one pair of people there, the second track kept
being restarted under a new number and was about 18 dB weaker), so the 151 lost object-frames are an upper estimate
of real people lost. By the same argument, part of the −43 % in duplicates may be real neighbours removed.

**The two rules did different jobs.** The score test alone gives nearly all of the P1 gain, without this loss; the
weak-part rule alone gives the P2 gain, with it:

| held-out | today | score test alone | weak-part rule alone | both (frozen) |
|---|---|---|---|---|
| off-object, moving, short-lived, per frame | 1.503 | 1.074 (−29 %) | 1.453 | 1.046 |
| duplicates per object | 0.333 | 0.346 | 0.188 | 0.191 |

These checks were made after the scoring and are not part of the bar; the recorded results above are unchanged
(`tests/evidence/track_confirmation/close_pairs.json`, `confirmation_retune.close_pairs`).

**Without angle the weak-part rule does nothing.** As first scored it compared range alone there, so it could
delete an object many metres away across the beam (simulated: a pedestrian 15 m from a car at the same range lost
their track in every frame). It is now skipped for tracks without angle, in both trackers.

### Sensitivity check: do the scores depend on rounding?

A tracker makes yes/no choices (which track takes this detection? is it inside the gate?), so a change far below any
measurement error can tip one choice and send a track down another path. To see how much that matters here, a random
±0.00002° was added to every detection's angle before grouping, with five random seeds, and the held-out recordings
were run again with today's defaults and with the frozen candidate. This is a check on the scoring above, not a new
scoring; the recorded numbers and the decision stand.

| held-out | recorded | range over the 5 jittered runs | bar |
|---|---|---|---|
| P1, moving short-lived per frame: today | 1.503 | 1.474 to 1.513 | |
| P1: frozen candidate | 1.046 | 1.036 to 1.047 | |
| **P1 change** | **−30.4 %** | **−29.3 % to −31.1 %** | −40 %: fails in all 5 |
| P2, duplicates per object: today | 0.333 | 0.334 to 0.337 | |
| P2: frozen candidate | 0.191 | 0.190 to 0.191 | |
| **P2 change** | **−42.8 %** | **−42.9 % to −43.6 %** | −40 %: passes in all 5 |
| radial velocity bias: today / candidate | −0.006 / +0.004 m/s | −0.006 to −0.004 / +0.004 m/s | |
| 2-D velocity error: today / candidate | 0.612 / 0.604 m/s | 0.612 to 0.615 / 0.604 m/s | |

**The pass/fail outcomes are robust to it**: all five runs fail P1 and pass every other TI check. Single recordings
move more: the P1 change of mlms001 ranges from −25 % to −32 % and that of mlms000 from −28 % to −35 %, so do not
read a few points' difference in one recording as real. Two limits. The jitter tests rounding only; the wider
uncertainty from having just seven recordings is in the intervals above. The exam's P1 change (−41 %) is within about
one point of the bar. Jittered later, [it does flip](#sections-13-to-16): −39 % to −42 %, on both sides of the limit.

All runs: `tests/evidence/track_confirmation/sensitivity.json`.

### Why P1 fell short, and the GNN

On held-out only a quarter of the moving short-lived tracks sit within 1 m of the radar (half on tuning); the
group's median range is 12 m, where the score test has less to say. The candidate removes most of the near-radar
ones (24 % → 5 % of the group). The remaining ones are either clutter that
looks like a real mover for under a second or real but unlabelled movers; this study cannot tell them apart.

**The GNN, opt-in layer (reported, not part of the rule).** `GNNTracker(confirm_score=13.7, delete_score=-2.3,
part_range=1.0)`: held-out duplicates 0.589 → 0.456 per object, moving short-lived off-object tracks 1.56 → 1.40
per frame (−10 %), coverage by the bar's any-track measure unchanged (0.956; see the loss of close
neighbours above), velocity unchanged; exam −32 % duplicates, −10 % moving
short-lived. On held-out about a third of the GNN's persistent off-object tracks are at the radar itself (half or
more on tuning); they get a hit almost every frame and so pass any persistence test.

**The GNN's port claim is untouched.** The three options default to `None`; with them off, `GNNTracker` runs the
same code as before (the option branches are skipped). The tests that hold the claim pass unchanged: the golden
Stone Soup 1.9.1 output (`tests/evidence/gnn_port/golden.json`, recorded before this change), and the frame-by-frame
lockstep against real Stone Soup 1.9.1 on a CARRADA sequence and a TI recording (`tests/test_validation_tracking_gnn.py`).

All numbers: `tests/evidence/track_confirmation/results.json`; harness `radarbench.validation.confirmation_retune`
(`detections`, `truth`, `run`, `records`, `pooled`, `passes`). Evidence test:
`tests/test_validation_confirmation_retune.py`; simulation tests `tests/test_tracking_confirmation.py`.

### Failures, honestly

- **The bar was missed** (P1 −30 % against −40 % on held-out). No second attempt was made on held-out: the
  iteration rule allowed changes on tuning only, and the candidate had passed there.
- **No fresh data.** All three TI sets had been scored before (section 13); the exam is a seen set.
- **Time to confirm says little here**: the median is 0 frames almost everywhere, because most object passes
  begin when an object comes back into the camera's labels while its track is still alive. A first-appearance
  time would be more telling; it was not in the bar.
- **More persistent static tracks** with the candidate (+11 % held-out, +27 % exam). Part of the rise is the
  near-zero-range points (held-out 0.09 → 0.27 per frame within 1 m); the reason was not traced.
- **The weak-part rule removes real people beside a stronger echo**, and the bar's coverage could not see it (above).
- **$\alpha$ and $\beta$ are design inputs, not measured error rates.** Nothing here shows that one false track in
  a million is confirmed or one real track in ten is dropped; that would need the density below to be right.
- **The score's scale rests on `clutter_density` (1e-3) and `pd` (0.9)**, left at their defaults. They are not the
  TI radar's true values (about 9 detections per frame over the measurement space suggests a density several times
  higher), so 13.7 is a textbook threshold on a score whose zero point is only roughly right.
- **The near-zero-range points themselves are not removed.** 3.2 to 3.8 detections per frame reach both trackers;
  removing each chirp's mean, or a minimum-range cut, in the processing chain would remove most of them at the source. That is a change to the chain,
  outside this study; [section 16](#16-false-points-at-0-m-and-how-to-remove-them) tests it.
- **The range-edge tracks** (last range bin, 28.3 m) are counted as scenery here. [section 16](#16-false-points-at-0-m-and-how-to-remove-them) shows that the default
  chain's points in that bin carry the signature of the noise at 0 m, not of an echo, so most of these tracks are probably false.
- **CARRADA is no test of the score rule**: its detections have small fixed error bars, so the score almost always passes
  (false tracks 0.119 → 0.118 per frame, GOSPA 1.003 → 1.002, coverage unchanged). It is no test of the weak-part
  rule either: its tracks have no angle, so the rule is off, and turning it on changes none of its scores.
- **RadarScenes was not run** (two sequences on disk, slow on the shared cores).

---

## 15. From raw data to points: RadarBench's chain beside TI's documented one

### Why this test

A point cloud is the end of a long chain: raw samples → range FFT → Doppler FFT → detection (CFAR) →
angle → a point \((x, y, z)\) with a speed. Section 5 checked the *end* of that chain against a camera. This
section asks a different question: do the *steps in between* agree with the chain Texas Instruments (TI)
documents for its own radars, on the same raw data? If two independently written chains give the same numbers,
a mistake must have been made twice to go unseen. If they differ, each difference needs a reason.

**What the reference is, and is not.** TI's own source code has a restrictive licence and was not used. The
reference is [OpenRadar](https://github.com/PreSenseRadar/OpenRadar) (Apache-2.0 by its LICENSE file and source headers; its `setup.py` says MIT), a third-party re-creation
of TI's chain in Python. *Agreeing with OpenRadar is not agreeing with TI.* The key steps are therefore also
checked against theory and against the TI documents that could be read: *MIMO Radar*
([SWRA554A](https://www.ti.com/lit/an/swra554a/swra554a.pdf)), the *mmWave SDK User Guide* 3.6 and the SDK
training slides ([SLYP721](https://www.ti.com/lit/ml/slyp721/slyp721.pdf)).

### The bar (set 21 December 2026, committed before either chain was run on the same input)

Machine-readable copy: `tests/evidence/point_cloud/bar.json`. Three separate claims:

* **(a) Steps with one right answer** (virtual-antenna order, range FFT, Doppler FFT, TDM phase
  compensation, angle FFT, conversion to \(x, y, z\)). Same input, same window, after undoing documented
  conventions: largest difference ≤ 1e-9 of the largest value (1e-6 for the TDM step, because OpenRadar uses
  32-bit floats there), the same angle-FFT peak bin, and positions within 1e-9 m. Both must also match theory:
  two chains can be wrong together.
* **(b) Detected points.** The detectors are different algorithms, so numbers cannot match; points can. Two
  points are *partners* if they are within 1 range bin, 1 Doppler bin and 1/32 in \(\sin\theta\) (one bin of a
  64-point angle FFT, 1.8° straight ahead). Pass: at least 95 % partnered on simulated isolated targets, and at
  least 90 % both ways on held-out real frames.
* **(c) Accuracy against the camera, for both chains**: range, azimuth, radial velocity, found rate per class,
  points away from any labelled object, each with a 95 % interval over objects and a chance level. Absolute
  limits (median error): 0.5 m, 3°, 0.5 m/s, with people and cyclists found in at least 80 % of frames. "No worse
  than the reference": within half a range bin, 0.9°, 0.1 m/s and 5 points of found rate.

**Split.** Section 12's: 6 tuning, 7 held-out, 7 exam recordings (exam scored once, afterwards). **None is
untouched**: all were used in earlier sections, so the absolute limits were not set blind.

**Height.** These recordings use one horizontal line of antennas and their labels have no height, so they
cannot test elevation at all. Height is compared in simulation only.

### Results: does each step agree? (part a, 21 December 2026)

First principles of each step, then the largest difference found. "Real" means 26 recorded TI AWR1843 frames
(2 from each tuning and held-out recording); "simulated" means scenes with 2 and 3 transmitters and an even or odd
number of chirps.

* **Virtual antennas.** Two transmitters and four receivers act like eight receivers. A wave from direction
  \(\theta\) travels a little further to each antenna; transmitter \(m\) at \(p_m\) and receiver \(n\) at \(q_n\) give
  the same path as one antenna at \(p_m + q_n\) (SWRA554A, section 3).
* **Range FFT.** An echo from range \(R\) is a tone of frequency \(f_b = 2SR/c\) (S: chirp slope), so an FFT over
  one chirp sorts echoes by range.
* **Doppler FFT.** From one chirp loop to the next (period \(N_{tx}T_c\)) the echo's phase turns by
  \(4\pi v N_{tx} T_c/\lambda\), so an FFT over the loops sorts them by speed.
* **TDM phase compensation.** The transmitters take turns. Transmitter \(m\) fires \(m T_c\) later, and in that time
  the target has moved. The extra phase is

$$
\varphi_m = \frac{4\pi v\, m T_c}{\lambda} = \frac{2\pi k}{N_{tx} N}\, m ,
$$

  where \(k\) is the Doppler bin and \(N\) the number of loops. Left in, it looks like a change of angle.
* **Angle FFT.** Across antennas \(\lambda/2\) apart the phase grows by \(\pi \sin\theta\) per antenna, so a third FFT
  sorts echoes by \(u = \sin\theta\).
* **Position.** With \(u = \sin(az)\cos(el)\) and \(w = \sin(el)\):

$$
x = R\,u, \qquad z = R\,w, \qquad y = \sqrt{R^2 - x^2 - z^2}.
$$

| step | bar | simulated | real | what had to be undone first |
|---|---|---|---|---|
| virtual-antenna order | identical | identical | identical | nothing |
| range FFT | 1e-9 | 0 | 0 | RadarBench stores the complex conjugate |
| Doppler FFT | 1e-9 | 3e-16 | 2e-16 | conjugate; RadarBench's axis runs from approaching to receding |
| TDM phase compensation | 1e-6 | 4e-7 | 2e-7 | conjugate; OpenRadar's table is 32-bit |
| angle FFT, same input | 1e-9 | 5e-16 | 6e-16 | conjugate; left-right sign |
| biggest angle bin | identical | identical | identical | bin 32 means \(u = -1\) and \(+1\) at once |
| \(x, y, z\) from the same \(R, u, w\) | 1e-9 m | 4e-15 m | 9e-15 m | nothing |

**Part (a) passes, against OpenRadar with its defects repaired.** As published, OpenRadar fails the TDM step and the
height step (next heading). Agreement alone proves little, so each chain was also checked against exact truth on 120
simulated single targets: RadarBench's points are within 0.03 bins in range, 0.02 in speed and 0.05 of an angle bin;
the TI-style chain's are within 0.6, 0.5 and 0.5, as expected from a chain that reports bin centres.

**The TDM correction, checked on real hardware without any truth.** The phase step *inside* each group of four
antennas predicts the step *between* the two transmitters' groups; whatever is left must be the motion phase
\(\varphi_1\). On 2,333 strong cells from the tuning recordings the measured motion phase is **0.95 times theory
(95 % interval 0.84 to 1.07)**. So the correction is needed, has the right sign and the right size.

### Differences that are conventions, algorithms or bugs

| difference | what it is | effect |
|---|---|---|
| complex conjugate, Doppler axis order, left-right sign | convention | none once undone |
| fastest Doppler bin with an even number of loops: +v in RadarBench, −v in OpenRadar | convention (both are right: the speed is ambiguous there) | the sign of one bin |
| bin centres (TI style) against interpolation inside the bin, and RadarBench's removal of the small range shift a moving target's Doppler causes | algorithm | up to about 0.6 of a bin |
| clutter removal: TI subtracts the plain mean chirp; RadarBench a mean weighted by the Doppler window, which empties the zero-speed bin exactly | algorithm | changes about 1 in 5 of RadarBench's points on real frames, mostly slow ones |
| detection map: sum of \(\log_2 \lvert X\rvert\) (TI style) against sum of \(\lvert X\rvert^2\) (RadarBench) | algorithm | small beside the next line |
| threshold: 15 dB above the neighbourhood in Doppler and again in range, against one 2-D ring set for one false alarm in a million cells | algorithm | **the main one**: 5 points per frame against 24 (tuning recordings) |
| `fft_angle` mirrored arrays numbered right to left (TI's numbering): −20° for a target at +20° | **RadarBench bug, fixed** | `fft_angle` and `estimate_angle(method="fft")` only; the pipeline never used them. Unevenly spaced and 2-D arrays, where an FFT gives a wrong angle, now raise an error |
| the TI recordings' check lists the antennas left to right, which is mirrored as the board is mounted in these recordings; section 5 blamed the labels | **RadarBench error**; the antenna order was corrected on 22 December 2026 | [section 18](#18-left-and-right-a-mirror-in-our-own-antenna-list-corrected) |
| TDM product computes \(j\,c\,v^*\) instead of \(c\,v\); every object overwritten by the last; transmitters 2 and 3 get the same phase; needs a power-of-two size; raises an error on Python 3 | OpenRadar bug | wrong angles for moving targets |
| `naive_xyz` compares the two antenna rows at two different FFT peaks | OpenRadar bug | a target at height 0 is reported at \(z = -0.375 R\) |
| `beamforming_naive_mixed_xyz` uses \(z = R\tan(el)\), \(y = R\cos(az)\) | OpenRadar bug | a point 10 m away is placed 11.5 m away at 30° elevation |
| `peak_grouping` writes into an array with no rows; `peak_grouping_qualified` keeps only the overall strongest peak | OpenRadar bug | an error; 1 of 3 separate targets kept |
| the index-to-speed rule assumes an even number of loops | OpenRadar bug | bin +127 of 255 read as −128: −8.1 instead of +8.0 m/s |
| its demo program never calls the TDM correction | OpenRadar omission | only 29 % of simulated moving targets land at the right place |

The changed passages of OpenRadar are listed in `radarbench.validation.point_cloud_chain.PATCHES`, and
`tests/test_point_cloud_chain.py::test_live_openradar_defects` shows each defect against theory. Two workarounds sit outside
that list, in the code that calls OpenRadar:

* **Odd number of loops.** The index-to-speed fault (last bug above) is corrected on the indices after peak grouping. *It was found
  on held-out frames*: RadarBench's own TI-style chain and OpenRadar disagreed in 49 frames (72 scored samples), all
  with a point in the last Doppler bin. Those frames were recomputed; no RadarBench output and no setting changed.
* **Two transmitters.** OpenRadar's angle function insists on three, so the missing elevated row is filled with zeros, only its
  \(x\) is used, and \(z = 0\) and \(y = \sqrt{R^2 - x^2}\) are set outside it.

### Results: do they find the same points? (part b)

| | RadarBench points with a partner in the TI-style chain | TI-style points with a partner in RadarBench | bar | chance |
|---|---|---|---|---|
| simulated isolated targets (200 scenes, 1,000 targets) | 99.6 % | 100 % | 95 % | |
| real, held-out (7 recordings) | **17 %** [16, 21] | **86 %** [84, 87] (85 % before the [left/right correction](#sections-13-to-16)) | 90 % | 0.2 % and 1 % |
| real, exam (7 recordings) | **22 %** [18, 26] | **83 %** [77, 89] | 90 % | 0.2 % and 1 % |

**Part (b) passes in simulation and fails on real data.** On clean separate targets the chains agree. On real frames
RadarBench reports four to five times as many points, so most of its points have no partner, and about one TI-style point in
seven has none in RadarBench.

**Why.** On tuning recordings only (190 frames), RadarBench's chain was turned into the TI-style one, one stage at a time:

| chain | points per frame | its points partnered in TI-style | TI-style points partnered in it |
|---|---|---|---|
| RadarBench | 23.8 | 21 % | 90 % |
| + plain-mean clutter removal | 24.4 | 21 % | 94 % |
| + TI's CFAR rule, on summed powers | 6.4 | 73 % | 85 % |
| + TI's CFAR rule, on summed logs | 7.1 | 72 % | 93 % |
| + both clutter removal and CFAR | 5.4 | **98 %** | **98 %** |

With those two stages swapped, the lists match. The FFTs, the TDM step, the angle and the coordinates do not cause the
disagreement; the detector and the clutter removal do. Neither detector is "wrong": they answer different questions. On
receiver noise alone RadarBench gives 0.04 points per frame (it is set for 0.03) and the TI-style chain none in 200 frames.

### Results: accuracy against the camera, both chains (part c)

Median error, with a 95 % interval over objects. *Chance* pairs each frame with the camera truth from 7 s later.

**Held-out (7 recordings)**

| objects | chain | found (chance) | range, m | azimuth, ° | radial velocity, m/s (chance) | points on no labelled object, per frame |
|---|---|---|---|---|---|---|
| people (7 objects, 2,355 frames) | RadarBench | 100 % [100, 100] (20 %) | 0.14 [0.12, 0.16] | 0.9 [0.8, 1.1] | 0.20 [0.18, 0.22] (2.0) | 27.9 [23.5, 31.7] |
| people (7 objects, 2,355 frames) | TI-style | 92 % [90, 94] (14 %) | 0.15 [0.12, 0.17] | 1.3 [0.6, 1.4] | 0.22 [0.20, 0.25] (2.1) | 3.7 [2.5, 5.1] |
| cyclists (9 objects, 1,127 frames) | RadarBench | 100 % [100, 100] (32 %) | 0.20 [0.18, 0.24] | 1.8 [1.4, 2.1] | 0.34 [0.28, 0.37] (1.4) | 22.5 [21.4, 24.0] |
| cyclists (9 objects, 1,127 frames) | TI-style | 98 % [97, 100] (27 %) | 0.22 [0.19, 0.26] | 1.6 [1.4, 2.4] | 0.34 [0.28, 0.37] (1.2) | 2.5 [1.8, 3.7] |
| cars, trucks, buses (13 objects, 1,181 frames) | RadarBench | 95 % [88, 100] (17 %) | 0.49 [0.43, 0.58] | 3.7 [3.1, 4.4] | 0.61 [0.52, 0.73] (1.9) | 36.8 [34.3, 38.9] |
| cars, trucks, buses (13 objects, 1,181 frames) | TI-style | 94 % [86, 99] (10 %) | 0.48 [0.42, 0.58] | 3.6 [2.8, 4.2] | 0.59 [0.52, 0.70] (2.1) | 6.8 [5.7, 8.0] |
| all (29 objects, 4,663 frames) | RadarBench | 99 % [97, 100] (22 %) | 0.20 [0.16, 0.28] | 1.5 [1.1, 2.1] | 0.29 [0.23, 0.38] (1.9) | 28.8 [26.1, 31.8] |
| all (29 objects, 4,663 frames) | TI-style | 94 % [92, 97] (16 %) | 0.22 [0.18, 0.29] | 1.5 [1.3, 2.3] | 0.31 [0.26, 0.39] (1.9) | 4.2 [3.3, 5.3] |

**Exam (7 recordings, scored once, after the held-out numbers were committed)**

| objects | chain | found (chance) | range, m | azimuth, ° | radial velocity, m/s (chance) | points on no labelled object, per frame |
|---|---|---|---|---|---|---|
| people (9 objects, 840 frames) | RadarBench | 99 % [96, 100] (20 %) | 0.16 [0.13, 0.19] | 1.5 [0.7, 3.8] | 0.22 [0.18, 0.31] (1.5) | 16.5 [11.5, 23.4] |
| people (9 objects, 840 frames) | TI-style | 90 % [83, 98] (15 %) | 0.19 [0.13, 0.24] | 1.7 [0.8, 3.5] | 0.25 [0.21, 0.33] (1.3) | 2.6 [0.6, 5.6] |
| cyclists (9 objects, 1,208 frames) | RadarBench | 88 % [59, 100] (14 %) | 0.23 [0.21, 0.25] | 1.4 [1.0, 1.8] | 0.37 [0.34, 0.44] (2.0) | 18.8 [12.6, 30.3] |
| cyclists (9 objects, 1,208 frames) | TI-style | 85 % [56, 99] (11 %) | 0.25 [0.23, 0.28] | 1.3 [1.3, 1.6] | 0.37 [0.35, 0.45] (2.0) | 2.3 [0.4, 6.2] |
| cars, trucks, buses (8 objects, 765 frames) | RadarBench | 91 % [70, 100] (21 %) | 0.38 [0.29, 0.50] | 1.9 [1.0, 3.2] | 0.47 [0.36, 0.90] (1.4) | 29.8 [24.2, 36.1] |
| cars, trucks, buses (8 objects, 765 frames) | TI-style | 90 % [70, 100] (17 %) | 0.37 [0.29, 0.52] | 1.6 [1.3, 3.2] | 0.48 [0.38, 0.90] (1.0) | 8.5 [5.4, 12.3] |
| all (27 objects, 2,846 frames) | RadarBench | 92 % [80, 100] (18 %) | 0.23 [0.20, 0.27] | 1.5 [1.1, 2.1] | 0.35 [0.29, 0.42] (1.6) | 21.1 [16.5, 26.6] |
| all (27 objects, 2,846 frames) | TI-style | 89 % [77, 97] (14 %) | 0.25 [0.23, 0.28] | 1.5 [1.3, 2.2] | 0.36 [0.32, 0.43] (1.4) | 4.0 [2.2, 6.4] |

The TI-style cyclist row was updated on 22 December 2026 (before: found 86 % [58, 99], 0.38 [0.35, 0.46] m/s; [section 18](#sections-13-to-16)).

Chance for the two angle and range columns, held-out: about 0.54 m and 3.3°, the median distance to a random point inside the gate.

RadarBench minus the TI-style chain, all objects, the same objects drawn for both:

| | held-out | exam | bar |
|---|---|---|---|
| range, m | -0.022 [-0.030, -0.012] | -0.027 [-0.039, -0.007] | upper end ≤ 0.112 |
| azimuth, ° | +0.05 [-0.25, +0.19] | +0.03 [-0.24, +0.20] | upper end ≤ 0.9 |
| radial velocity, m/s | -0.020 [-0.030, -0.009] | -0.019 [-0.032, -0.003] | upper end ≤ 0.1 |
| found, points of percent | +4.6 [+2.5, +6.1] | +3.6 [+1.4, +6.9] | lower end ≥ −5 |

The exam column was updated on 22 December 2026 (before: azimuth +0.02 [-0.25, +0.20], radial velocity -0.020 [-0.033, -0.004], found +3.4 [+1.2, +6.8]; [section 18](#sections-13-to-16)).


**Part (c), absolute limits: passes pooled; people and cyclists together also pass; cars alone do not.** The bar did not
say whether the three error limits apply to all objects pooled or to each class. The limits are on the upper end of the 95 %
interval (it must stay at or below 0.5 m, 3° and 0.5 m/s). RadarBench:

| objects | range, m | azimuth, ° | radial velocity, m/s | all three within the limits? |
|---|---|---|---|---|
| all, held-out | 0.20 [0.16, 0.28] | 1.51 [1.14, 2.13] | 0.29 [0.23, 0.38] | yes |
| all, exam | 0.23 [0.20, 0.27] | 1.49 [1.08, 2.12] | 0.35 [0.29, 0.42] | yes |
| people and cyclists, held-out | 0.16 [0.14, 0.19] | 1.18 [0.95, 1.63] | 0.23 [0.20, 0.30] | yes |
| people and cyclists, exam | 0.19 [0.16, 0.22] | 1.42 [1.00, 2.12] | 0.30 [0.24, 0.36] | yes |
| cars, trucks, buses, held-out | 0.49 [0.43, **0.58**] | **3.68** [3.11, **4.40**] | **0.61** [0.52, **0.73**] | **no**, none of the three |
| cars, trucks, buses, exam | 0.38 [0.29, **0.501**] | 1.86 [0.95, **3.24**] | 0.47 [0.36, **0.90**] | **no**, none of the three |

For held-out cars the azimuth error is no better than chance (3.40°). The TI-style chain misses the same limits on cars. A car
is metres long and its strongest echo moves between its corners and wheels, while the camera marks one point; that may be
why, but it was not tested. (People on their own, 9 exam objects, also miss the azimuth limit there: 1.48° [0.73, 3.83].)

**Found rate:** RadarBench finds people and cyclists in 100 % of held-out frames (chance 24 %) and 92 % of exam frames
(interval [76, 100], chance 16 %), above the 80 % limit, which was set for the value itself. One recording, `pcms005`, pulls the
interval's lower end down: both chains find its cyclist and car in 0–3 % of frames. Its labels place them 76° to 86° to the side,
where this array measures angle very poorly; the radar's range agrees with them to 0.17 m, its angle does not. Whether the
labels or the radar are wrong there was not settled; the frames were kept in the score.

**Part (c), against the TI-style chain: RadarBench is no worse**, on held-out and again on the exam. It is a little better in
range and speed, by about 2 cm and 2 cm/s: real, since the intervals leave out zero, but far too small to matter beside a
camera truth good to tenths of a metre.

**Points away from any labelled object** are an upper bound on false points, because parked cars, poles and
unlabelled people count too. RadarBench has 29 per frame on held-out, the TI-style chain 4: the price of
finding people in 100 % of frames instead of 92 %.

### Points at 0 m: range bin 0

Range bin 0 is the first output of the range FFT: a beat frequency of zero, or "0 m". Nothing can be measured there; the
transmitter's signal leaking straight into the receivers lands in it, and so does any slow drift of the receiver itself.
Counted separately, per frame, points on no labelled object:

| | RadarBench | TI-style chain |
|---|---|---|
| held-out: in bin 0 | **4.9 [4.4, 5.3]** | 0.004 |
| held-out: everywhere else | 24.0 [21.1, 27.3] | 4.2 [3.3, 5.3] |
| exam: in bin 0 | **5.9 [5.3, 6.3]** | 0.003 |
| exam: everywhere else | 15.2 [10.8, 20.5] | 4.0 [2.2, 6.4] |

Without bin 0, 20 % (held-out) and 27 % (exam) of RadarBench's points have a partner instead of 17 % and 22 %, and the other direction
does not move: bin 0 is a real defect of the point cloud, but not the reason the two lists differ.

**Which step removes them in the TI-style chain** (90 tuning frames): the first CFAR pass, along Doppler. In bin 0 the noise is 1–3 dB
higher than in bins 1 to 5 even at 4 to 7 m/s, and rises towards zero speed (about 12 dB above bins 2 to 5 at 0.13 m/s). A cell compared
with other *speeds in the same range bin* does not stand out: only 0.2 % of RadarBench's bin-0 points pass that rule. RadarBench's ring
also takes in range bins 1 to 10, which are quieter, so the raised floor looks like targets. The high threshold helps too: at 7 dB
instead of 15 the TI-style chain gives 1.5 per frame. OpenRadar's own demo also drops bin 0 outright (a minimum range of half a bin).

**It is not TI's DC range signature removal.** TI's guide describes one (`calibDcRangeSig`): average the first chirps with nothing near
the radar, then subtract that average from the nearest and farthest range bins. OpenRadar re-creates it
(`dc_range_signature_removal`), but neither of its demos calls it, and as written it averages the four receivers together and
overwrites its running sum. More to the point, it subtracts the *same* value from every chirp of a frame, and clutter removal
already removes anything constant over a frame: with both, the result is identical to 4e-14.

**What is it?** (More evidence: [section 16](#16-false-points-at-0-m-and-how-to-remove-them).) A near-zero-frequency level that changes from chirp to chirp, separately in each receiver, as slow (1/f-type)
receiver noise would. A constant offset is ruled out. Leakage is not supported as the main cause, but not excluded without a
transmitter-off recording. The evidence, on 60 tuning frames:

| what was done to the raw samples | bin-0 points per frame |
|---|---|
| nothing (as recorded) | 5.50 |
| the frame's average offset removed, per receiver | 5.50 |
| each chirp's own mean removed | **0.37** |
| replaced by a constant offset plus white noise (synthetic) | 0 |

So the cause is a level that stays put *within* a chirp and differs *between* chirps. (After grouping with `cluster_detections`,
3.53 points per frame are left as recorded.) *Coherence* tells which channels share it: 1 means two channels carry the same
signal, and unrelated noise gives about 0.19 here. At 0.25–1.3 m/s the same receiver behind the two transmitters gives
0.72, two different receivers 0.22. The two transmitters' chirps are only 60 µs apart, so a slowly drifting receiver looks nearly
the same in both, while leakage that wobbled as a whole would show up in all receivers alike.

**What a minimum range does, and does not do** (nothing was changed here): bin 0 cannot hold a target, so dropping everything closer than half a range
bin removes these points. But it only hides them: the noise stays in the data, still masks slow targets nearby, and still gives false points in the
last range bin. [section 16](#16-false-points-at-0-m-and-how-to-remove-them) compares it with removing the cause. `PipelineSettings(min_range=...)`: 5.5 bin-0 points per frame become 0 on the tuning frames
(20.9 points in all become 15.4). `cfar_equalise=True`, which levels the noise between range bins, only brings them to 3.5, because this
noise also depends on speed.

### Failures, honestly

- **The point lists differ on real data**, well outside the bar. Anyone comparing RadarBench's cloud with a TI board's own
  output should expect several times more points, or use `radarbench.ti_style.ti_style_points`.
- **Not compared with TI itself.** OpenRadar is a third-party re-creation and needed seven changed passages and two workarounds. TI's guide does
  not say how its dB threshold scales with the number of summed channels; 15 dB *per channel* is an assumption, and the
  number of TI-style points depends directly on it. TI's web pages holding the exact \(x, y, z\) and elevation equations refused
  to download, so those two steps were checked against theory only.
- **The camera is too coarse to judge azimuth here.** OpenRadar as shipped, *without* the TDM correction that theory and the
  phase measurement above both require, has an azimuth error against the camera no worse than RadarBench's, and on cars a
  smaller one on held-out (by 1.5°, interval 0.7° to 2.9°), though not on the exam (0.4° *larger*, interval −0.6° to 1.0°).
  The reason was not found.
  So part (c) cannot confirm azimuth for cars, and cannot tell a right TDM correction from a missing one.
- **Cars miss the accuracy limits** on their own, in range, azimuth and speed (part c).
- **No untouched recordings.** All 20 were used in earlier sections. Nothing was tuned here.
- **Only single, isolated, moving objects** are scored, one radar model, two transmitters.
- **Height is not tested on real data at all.** These recordings have one horizontal line of antennas and labels without
  height: every real point has \(z = 0\) by construction. In simulation with an elevated row both chains find the
  height to within 0.007 in \(w\) (0.4°). RadarBench's real-data evidence is for points in a plane, not in 3-D.

### The ten boxes

| box | status |
|---|---|
| 1. Bar before results | met: `tests/evidence/point_cloud/bar.json`, committed 21 December 2026 16:19:40 CST; first comparison afterwards |
| 2. Real data, independent truth | met for people and cyclists: range, azimuth and speed in the horizontal plane (camera). Cars have the same truth but miss the limits; **not** met for height |
| 3. Chance levels | met |
| 4. Held-out scoring | met: nothing tuned; stage swaps on tuning recordings only |
| 5. Untouched final exam, once | **not met**: the exam recordings were scored once here but had been used before |
| 6. Counts and 95 % intervals | met: bootstrap over objects (points: over recordings) |
| 7. Velocity against truth | met: radial speed against the labelled range rate; within the 0.5 m/s limit pooled and for people and cyclists, not for cars alone |
| 8. A test that re-runs the evidence | met: `tests/test_point_cloud_chain.py` (no data or OpenRadar needed), `tests/test_validation_point_cloud.py` (data; everything with `RADARBENCH_RUN_LONG=1`) |
| 9. Independent review | **not met** |
| 10. Stated scope | met: the maturity entry |

Status: **beta**, as before. Part (b) of the bar is also not met on real data, and cars alone miss the limits of part (c).

Reproduce: clone OpenRadar at commit 65bcd62, set `RADARBENCH_OPENRADAR_DIR` to it and `RADARBENCH_DATA_DIR` to the data, then
`RADARBENCH_RUN_LONG=1 python -m pytest tests/test_validation_point_cloud.py` (about half an hour). In code:
`point_cloud_chain.collect`, `hit_table`, `score`, `difference`, `partner_share` and `stage_differences`. Numbers:
`tests/evidence/point_cloud/results.json`.

---

## 16. False points at 0 m, and how to remove them

### Why this test

On the TI AWR1843 recordings the default chain reports about five points per frame in range bin 0, at "0 m", where nothing can be.
This section finds where they come from and compares two ways to remove them.

### The bar (set 21 December 2026, committed before any candidate was scored)

Machine-readable copy: `tests/evidence/zero_range/bar.json`. Two ideas are compared, alone and together:

* **Subtract each chirp's mean** (or its straight-line trend) from the raw samples before the range FFT. An echo from
  range \(R\) is a tone that turns through \(R/\Delta R\) full circles during the chirp (\(\Delta R\): one range bin). A
  tone averages to nearly zero over whole circles; an offset does not. So the mean holds the offset and little of the echo.
* **Report nothing closer than half a range bin** (`min_range`). The false signal stays in the data; its points are dropped.

What must hold on the recordings (tuning for the choice, then held-out once, then the exam once):

* at most 0.1 points per frame in bin 0 (upper end of the interval), before and after grouping, and at most 0.1 more in bin 1,
  so that they are gone and not just moved;
* no labelled object lost: no object's found share down by more than 0.02;
* range, azimuth and **radial velocity** errors against the camera no worse: overlapping intervals, and a paired difference of at
  most 0.02 m, 0.2° and 0.02 m/s (upper end);
* from bin 2 outwards at least 97 % of today's points kept, and at most 5 % more or fewer;
* both trackers' coverage at most 0.02 lower; their tracks away from labelled objects are reported.

**What the recordings cannot show.** The nearest labelled object is 1.49 m away, so harm to closer targets is invisible there.
Simulated targets at 0.3, 0.5, 1 and 1.5 m, still and moving, must be found as often as today (at most 0.02 less), with range and
speed at most a tenth of a bin worse. The noise must stay noise: at most 1.5 times today's false-alarm rate in every group of
range bins from bin 2.

**No recording here is fresh**: all 20 were used in earlier sections. It was also known beforehand that both ideas lower the count in bin 0.
A new default is allowed only if no stable evidence, golden file or documented output changes.

**Amended the same day**, after a first look at tuning frames and before the full tuning scores or any held-out frame: the *last* range
bin turned out to hold the same false signal (next heading), so "points kept from bin 2 outwards" now means bins 2 to 126. The original
reading is reported too, and simulated targets in the last bin were added as a guard. The amendment was made knowing that subtracting the
mean fails the original wording. A second amendment, before any tracker score was read, repeats every tracker score with 0.00002° of
random jitter on the angles, because RadarBench's tracker can react strongly to changes as small as rounding.

### Where the points come from (tuning recordings)

**Why anything lands at 0 m.** In an FMCW radar, range *is* frequency: an echo from range \(R\) gives a tone at \(f_b = 2SR/c\). Something
that does not oscillate during a chirp has frequency zero, so it reads as 0 m. If it is the same in every chirp, its speed is zero too,
and the clutter notch removes it. If it changes slowly from chirp to chirp, it spreads over the slow speeds of range bin 0 and survives.

**It is most likely slow noise made in the receivers.** Three measurements on the six tuning recordings, using the mean of every chirp:

| question | measured | what it means |
|---|---|---|
| Two transmitters take turns. Does one receiver show the same fluctuation in both turns (0.15–0.7 m/s)? | correlation 0.71–0.87 in five recordings, 0.44 in the sixth; between *different* receivers 0.05–0.17 | it belongs to the receiver, not to the transmitted signal |
| Is it stronger where the channel's steady offset is stronger? | no: the steady offset differs 4 to 8 times between channels, the fluctuation at most 1.23 times | it is added noise, not a wobble of the offset or of leakage |
| How does its power depend on speed? | excess over bins 2–5: 13.5 dB at 0.13 m/s, 5 dB at 1 m/s, 1.9 dB at 6 m/s; power × speed stays at 2.2–2.8 m/s | it falls roughly as one over frequency, as *flicker* (1/f) noise from amplifiers and mixers does |

So receiver flicker noise is the most likely cause. The measurements do not support leakage as the main cause. Only a recording with the transmitter switched off
could exclude leakage. The transient at the start of each chirp is real (ten times the power in the first sample) but the same in every
chirp, so the notch removes it.

**The last range bin holds it too.** An FFT is circular: the bin before bin 0 is the last one (127, "28.3 m"). A Hann window
spreads every tone over three bins with weights \(1, -\tfrac12, -\tfrac12\). So the noise at 0 m appears in bins 1 *and* 127 at half
amplitude. Bin 1 is hidden behind its stronger neighbour; bin 127 has no neighbour on its other side and is reported. The ratio
\(X_{127}/X_0\) tells which it is: \(-\tfrac12\) for an offset, \(-2\) for a real echo at 28.3 m. At the default chain's points there it is
**−0.53 to −0.56** in all six recordings. These are 3.5 more false points per frame on tuning, 1.7 on held-out and 3.2 on the exam. (Points or tracks at
the range edge of these recordings should not be read as distant scenery.)

### What the two ideas do

* **Subtracting the mean treats the cause.** Each chirp loses its own offset, so the noise is gone from bins 0, 1 and 127.
* **A minimum range hides the effect.** The noise stays in the data. It still raises the detection threshold of the bins around it, and the
  points in bin 127 stay.

Subtracting the mean has two side effects close to the radar, and both can be computed exactly:

1. **Too little noise.** White noise also has a mean, and it goes too. With window \(w\) and its spectrum \(W_k\), the share of noise power left
   in bin \(k\) is

$$
\frac{P_k^{\text{after}}}{P_k^{\text{before}}} = 1 - \frac{|W_k|^2}{N \sum_n w_n^2} ,
$$

   which for a Hann window is 1/3 in bin 0, 5/6 in bins 1 and 127, and 1 elsewhere. CFAR takes these quiet cells for the noise
   level around them: false alarms in bins 2–11 rose 2.25 times (limit 1.5). So the bins are scaled back to the common level; then the factor is 1.03.

2. **A bent peak.** A tone that makes 1.3 turns per chirp does not average to zero, so a target at 0.3 m loses a little of itself and its range moved by
   0.1 bin. So the range of peaks within 2.5 bins of 0 m is found by comparing with tones put through the same steps (least squares).

These are the two refinements the bar allowed. The option `PipelineSettings(chirp_offset="mean")` does all of it and also reports nothing
from bin 0.

### Choosing (tuning recordings, 2,142 object-frames in 1,818 frames, 14 objects)

| | points per frame: bin 0 | bin 1 | bins 2–126 | last bin | bar |
|---|---|---|---|---|---|
| today | 5.31 | 0.01 | 14.71 | 3.54 | |
| mean, unrefined | 0.53 | 0.00 | 14.78 | 0.45 | fails (bin 0; noise) |
| straight line, unrefined (never refined, so not offered) | 0.38 | 0.25 | 14.78 | 0.77 | fails (bin 0; noise) |
| mean, refined | 0.00 | 1.05 | 14.81 | 0.59 | fails (bin 1: what is left is given a range there) |
| half a bin minimum range | 0.00 | 0.01 | 14.71 | 3.54 | passes |
| **mean, refined, with the half bin** | **0.00** | **0.00** | **14.77** | **0.59** | **passes** |

The two that pass were separated by the bar's rule: which finds weak close targets at the lower signal-to-noise ratio (SNR)? In simulation, with
noise that follows the measured 1/f law, a target at 0.3 m/s is found in 90 % of runs at:

| range | today, and with the half bin | mean + half bin |
|---|---|---|
| 0.3 m | 13.3 dB | 5.7 dB |
| 0.5 m | 8.9 dB | 6.8 dB |
| 0.75 m | 9.8 dB | 7.4 dB |
| 1.0 m | 10.5 dB | 7.8 dB |
| 1.5 m | 9.4 dB | 6.9 dB |

That is 2 to 7.6 dB better (0.7 to 3.1 dB at 1 m/s). Slow targets near the radar were being masked, and a minimum range does not help them.
A first version of this test, with simulated noise only about half as strong as the recordings', showed less than 1 dB; the noise was then
set to the measured law and the test repeated. The choice was frozen (`tests/evidence/zero_range/frozen.json`) before held-out.

### Results: held-out and exam (each scored once, frozen option against today's default)

| | held-out, today | held-out, option | exam, today | exam, option |
|---|---|---|---|---|
| object-frames (one object in one frame); unique frames; objects | 4,663; 2,774; 29 | | 2,846; 2,460; 27 | |
| **bin 0, points per frame** | 4.86 [4.38, 5.29] | **0 [0, 0]** | 5.85 [5.35, 6.33] | **0 [0, 0]** |
| bin 0, after grouping | 3.17 [2.91, 3.41] | **0 [0, 0]** | 3.71 [3.45, 3.97] | **0 [0, 0]** |
| bin 1 | 0.001 | 0.001 | 0.009 | 0.015 |
| last bin | 1.69 | 0.09 | 3.16 | 0.44 |
| bins 2–126 | 36.84 | 37.08 (+0.7 %) | 21.56 | 21.64 (+0.4 %) |
| of today's points in bins 2–126, kept | | 99.996 % | | 99.998 % |
| object found (chance 22 %, 18 %) | 98.8 % [96.5, 99.9] | 98.8 % [96.5, 99.9] | 92.0 % [80.2, 99.5] | 92.0 % [80.2, 99.5] |
| range, median error | 0.196 m [0.165, 0.276] | 0.196 m [0.165, 0.276] | 0.225 m [0.195, 0.274] | 0.225 m [0.195, 0.274] |
| azimuth, median error | 1.51° [1.14, 2.13] | 1.51° [1.14, 2.13] | 1.49° [1.09, 2.12] | 1.49° [1.09, 2.12] |
| **radial velocity, median error** | 0.286 m/s [0.234, 0.379] | 0.286 m/s [0.234, 0.379] | 0.345 m/s [0.295, 0.415] | 0.345 m/s [0.295, 0.415] |

**Every limit of the bar *as amended* is met, on held-out and again on the exam.** Paired differences in range, azimuth and radial velocity are zero to three decimals, no object's
found share changed, and none of the 248 labelled objects was lost. 

**By the bar as first written, the option fails.** In full:

| limit as first written | limit | held-out | exam |
|---|---|---|---|
| today's points from bin 2 outwards (last bin included) still there | at least 97 % | **95.6 %, fails** | **87.2 %, fails** |
| points per frame from bin 2 outwards | at most 5 % more or fewer | 38.52 → 37.17 (−3.5 %) | 24.72 → 22.08 (**−10.7 %, fails**) |
| "exactly the same points" in bins 12 to 116 | at least 99.9 % | **92.6 % equal to 1e-6, fails** | **92.0 %, fails** |

The first two fail because the false points in the last bin go. The third fails because RadarBench's Hann window leaks a constant weakly into
every bin, so removing it moves the other points by tiny amounts. Amendment 1 took the last bin out of the first two limits and **loosened "exactly the same" to equal
within 1e-3** (1 mm, 1 mm/s); by that measure 100 % and 99.998 % are the same. (On tuning, equality at 1e-6 is 96.7 %.)

**Both trackers** (all frames, grouped points; *off-object*: more than 2 m from every labelled object):

| | coverage | off-object tracks per frame | of these within 1 m of the radar | radial velocity error |
|---|---|---|---|---|
| RadarBench's tracker, held-out, today | 0.804 [0.707, 0.877] | 5.05 [4.72, 5.38] | 0.96 | 0.324 m/s |
| the same, option | 0.803 [0.707, 0.876] | **4.02** [3.69, 4.34] | 0.05 | 0.327 m/s |
| GNN (default tracker), held-out, today | 0.956 [0.929, 0.975] | 13.5 [13.0, 14.0] | 3.70 | 0.316 m/s |
| the same, option | 0.955 [0.928, 0.974] | **9.2** [8.7, 9.8] | 0.13 | 0.317 m/s |
| RadarBench's tracker, exam, today | 0.830 [0.756, 0.890] | 4.06 [3.72, 4.43] | 1.03 | 0.406 m/s |
| the same, option | 0.837 [0.765, 0.897] | **2.58** [2.24, 2.95] | 0.01 | 0.407 m/s |
| GNN, exam, today | 0.962 [0.931, 0.982] | 11.4 [10.8, 12.2] | 4.18 | 0.390 m/s |
| the same, option | 0.963 [0.932, 0.983] | **5.2** [4.5, 6.0] | 0.03 | 0.390 m/s |

With rounding-size jitter on the angles (0.00002°, 5 seeds) the off-object numbers move by at most 0.05 per frame, so the drops of 1.0 to 6.2 are real
effects. Coverage changes by at most 0.007 and velocity error by at most 0.003 m/s, far inside the intervals.

### Close targets, where no recording can help (simulation)

* **0.3, 0.5, 1 and 1.5 m**, at 0, 0.3, ±1 and 4 m/s and 15 to 30 dB, 200 runs each: found in 100 % of runs by both, median range error at most
  0.7 cm and speed error at most 0.21 cm/s for both. Still targets were run without the clutter notch, which deletes anything still, at every range.
  With a real (not I/Q) ADC: also 100 %, range at most 0.03 bin worse.
* **Closer than 0.3 m**: at 20 dB, targets from 0.06 m are found in every run, with range errors of about 1 cm. At 0.03 m only 23 % are found at 20 dB (all at 30 dB): such
  an echo turns so little during a chirp that it cannot be told from an offset. Today's default finds these, but reports everything under half a bin (0.11 m) as 0 m.
  With the minimum range alone nothing under half a bin is reported.
* **Targets in the last bin** are found as often as before (100 %).
* **Receiver noise alone**: false alarms in bins 2–11 1.03 times today's, 12 and up 1.00 times; 0.030 points per frame (today 0.031).

### Why the default was not changed

The rule was: no new default if any stable evidence, golden file or documented output changes. With the option as default, these do:

| what changes | by how much |
|---|---|
| CFAR detectors (stable): third-exam test | the noise-only region is chosen from the radar's own detections and shrinks from 575,420 to 375,764 cells; at 1e-4 the rates go from 1.11 / 1.06 / 1.06 times design to 1.20 / 1.17 / 1.14 (CA / OS / log; upper limits 1.57 to 1.65, bar 2) |
| tutorial 1, printed output | a scene that shows "1 detection" shows 2: a ghost (below) |
| a sidelobe-filter test and an Infineon BGT60 reader test | the same ghost |
| section 15 (raw data to points) | its bin-0 rows, the points per frame and the partner shares |

**Stable parts that run the default chain on recordings:** the processing chain, peak grouping, CFAR, angle finding, channel calibration, the
TDM-MIMO waveform and the GNN port (its TI recordings). Their evidence tests were run with the option as default, and only the third-exam CFAR test failed.
**Not run that way:** the six full-data CFAR re-runs (the second exam among them) and the longest GNN comparison, so their numbers may change too.
The detections themselves change in every frame: on the pedestrian recording of section 5 from 17.2 to 7.8 per frame, on the cyclist's from 20.1 to 10.5.
The scores on the labelled person and cyclist do not: found 100 % and 79 %, range −0.19 and +0.40 m, azimuth +1.9° and +1.3°, radial velocity −0.03 and
+0.04 m/s, identical to three decimals. The GNN's coverage there is also identical, and its GOSPA (a single error for missed, false and misplaced tracks) falls from 5.2 to 0.8 and 5.8 to 1.2 m.

So the option is **off by default**: `PipelineSettings(chirp_offset="mean")` turns it on. Pulsed and CW radars refuse it, because there a constant is
not "0 m". No golden file changes.

### Failures, honestly

- **Ordinary echoes leave ghosts in the last range bin.** An echo that does not make a whole number of turns per chirp has a small mean of its own.
  Subtracting it puts a copy into bins 0, 1 and 127, at the echo's speed. So the option removes the old false points in the last bin and *adds new ones*:

    | last range bin | tuning | held-out | exam |
    |---|---|---|---|
    | points per frame, today → option | 3.54 → 0.59 | 1.69 → 0.09 | 3.16 → 0.44 |
    | points left with the option | 1,065 | 255 | 1,086 |
    | of these new (today's output has none there within half a speed bin) | 895 | 239 | 923 |
    | new ones at the speed of an echo at least 15 dB stronger | 812 | 218 | 827 |
    | median SNR of those echoes | 44 dB | 44 dB | 46 dB |

    (With a wider match of 1.5 speed bins, 229 and 826 are new on held-out and exam.) The echoes are not unusual ones, and the ghosts are not always weak: up to 26 dB SNR on
  held-out and 31 dB on the exam. **The averages hide recordings that hardly gain:** exam pms3000 3.40 → 2.51 per frame and pcms002 1.86 → 1.18, held-out
  bm1s007 2.33 → 1.74. In simulation the worst case (an echo halfway between two bins) starts at about 40 dB SNR at 1.5 m and 50 to 60 dB further out.
  The bar did not ask about ghosts; they were found after the choice was frozen, so nothing was changed. A mean weighted by the range window, as the
  clutter notch uses along the other axis, should avoid them; that is untested.
- **Only the Hann window is kept honest.** With a rectangular range window (`range_window="rect"`) nothing is left in bin 0, so its noise level cannot be restored, and
  false alarms in bins 2–11 rise 2.0 times at a design rate of 1e-4 (1.8 at 1e-3, 1.6 at 1e-2). The bar's limit is 1.5.
- **A point near 0 m is still possible.** The minimum range acts on the *bin*. An echo at 28.44 to 28.54 m, just short of the maximum range (28.55 m), wraps around, can peak in
  bin 1 and is then reported at about 0.02 m. Today's default reports such echoes at 0 m too.
- **Tracks from ungrouped points may lose a little speed accuracy.** Section 5 also feeds every single point to RadarBench's tracker, without grouping. There
  the median radial velocity error goes from −0.08 to −0.13 m/s (pedestrian) and −0.07 to −0.12 m/s (cyclist); its limit is 0.15. Six jitter runs of
  today's default span −0.08 to +0.03 m/s, so this may be a real cost; two recordings cannot settle it. With grouping, the normal use, nothing changes (table above).
- **The bar was amended twice**, both times before held-out, once knowing which candidate the old wording would fail. As first written, it is missed (table above).
- **No recording was fresh**, one radar model, two transmitters.
- **The cause is inferred, not proven.** Leakage is not excluded as a part of it.
- **Nothing closer than 1.49 m was tested on real data.** The close-range results are simulated point targets.
- **One target near 0 m is assumed** by the range fit. Two echoes within the first two bins at the same speed would be read as one.

Reproduce: `tests/test_zero_range.py` (no data needed) and `tests/test_validation_zero_range.py` (recordings; all of them with
`RADARBENCH_RUN_LONG=1`). In code: `radarbench.validation.zero_range`. Numbers: `tests/evidence/zero_range/results.json`.

---

## 17. 3-D points from a moving radar: ColoRadar, beside a lidar and the TI board's own points

### Why this test

Section 15 left four things open: height was never tested on real data, the truth was a camera, no recording was
untouched, and RadarBench had never been compared with the points a TI board computes itself.
[ColoRadar](https://arpg.colorado.edu/coloradar/) (Kramer et al. 2022, Apache-2.0) has what is needed. A person carries a rig
through rooms, corridors and outdoors. On the rig: a TI AWR1843 whose raw samples **and** own point clouds were both
recorded, a 64-beam lidar (about 3 cm), and the rig's position and attitude at 10 Hz. The board's third transmitter
sits half a wavelength off the line of the others, so height can be measured.

This is a different job from section 15's. There the radar stood still and looked for moving people. Here the radar
moves and everything else stands still, so nothing may be removed for "not moving".

**Outcome: beta stays.** The held-out recordings passed 61 of the 62 rules written beforehand and missed one. By those same
rules the final exam was therefore not opened. The count alone is not strong evidence: all 62 rules had passed on the tuning
recordings, and most limits are loose (a surface at 60 % of points, for example, where tuning gave 77 %). Read the numbers and their
chance levels, not the count.

### What had to be learnt about the files (two tuning recordings only)

* **The raw samples are read correctly.** The board reports range, speed and direction as bin numbers. Of its points
  beyond 1 m, more than 99 % sit on a Doppler peak of our own FFTs, if its cloud is taken **two frames** after the raw frame's time
  stamp; at any other lag 1 in 4 to 1 in 3 do, which is chance.
* **The board's settings can be read off its output.** Section 15 used a threshold of 15 dB from a published
  configuration. Here the smallest margin of any reported cell over the CFAR's noise is 8.0 dB, along Doppler and
  along range, in both recordings, and only with a Blackman range window and TI's documented window sizes. The board removes
  no clutter, reports a second direction per cell, and **stops at 160 points**, listing receding speeds first. While the rig walks
  forward, the walls ahead approach, so they are what gets cut.
* **The mount is not quite as documented.** The rig's calibration file was measured by hand. The lidar, and separately the
  Doppler speeds, both say that the radar looks 7.5° further right and 9° further down, and that the samples were taken
  0.11 s after their time stamp. Eight fits (two recordings, two truths, two chains) gave 6.5 to 8.2° and 5.5 to 10.5°. These
  three numbers are part of the truth, fixed before held-out. **A constant error in the radar's own angles would look the
  same, so the absolute zero of azimuth and elevation is not tested.**

### The chain: `radarbench.points3d.points_3d` (opt-in)

`RadarPipeline`'s defaults suit a fixed radar looking for movers. On a third of the tuning frames they gave 39 points a frame
where the board gives 131. The new chain was written for the moving case:

1. Range and Doppler FFTs and the TDM correction, with nothing removed.
2. A permissive version (6 dB) of the two CFAR passes picks cells to look at.
3. Directions are found one reflector at a time (below).
4. A direction is kept only if the antennas agree on it (below).

**One reflector at a time.** Two walls of a corridor can share one range and one speed, so one cell can hold two reflectors.
The twelve antenna values \(\mathbf x\) are written as a sum of plane waves plus noise:

$$
\mathbf x = \sum_{k=1}^{K} a_k\, \mathbf s(u_k, w_k) + \mathbf n , \qquad
s_m(u, w) = e^{\,j 2\pi (p_m u + q_m w)/\lambda} ,
$$

with antenna \(m\) at \((p_m, q_m)\), \(u = \sin(az)\cos(el)\) and \(w = \sin(el)\). Find the strongest wave, subtract it, find the
next, then re-fit each with the other removed (the RELAX method of Li and Stoica, 1996). In simulation, for two reflectors 0.3
apart in \(u\), re-fitting cuts the median error of \(w\) from 0.053 to 0.007.

**Do the antennas agree?** With wave power \(P\), receiver noise \(N\), and the power \(E\) that the waves leave unexplained, a
wave is kept if

$$
Q = 10\log_{10}\frac{P}{N} + 10\log_{10}\frac{P}{E} \;\ge\; 42\ \text{dB} .
$$

A strong cell with no clear direction has a large \(E\) and is dropped. A CFAR alone would keep it.

On tuning data, at the board's own number of unsupported points, this found 21 % more surface cells than the board (interval 15 to
28 %). Measured per-channel phase errors (up to 9°, the same within 1° in both recordings) and a third
reflector per cell were also tried; neither helped enough to keep.

### How a point is judged

* **Supported**: a lidar return lies within 0.20 m **and** 3° of azimuth **and** 6° of elevation. The elevation limit comes from theory:
  two rows half a wavelength apart have a beam 57° wide, and at the quality limit the height angle has a standard
  deviation of 2.4°; with 2° for the mount, 6° is about two standard deviations.
* **Chance.** In a room something is always near, so "nearest surface" flatters. Every score is shown beside the same score
  with *only the thing under test* spoiled: the lidar scan of another moment, the rig's velocity of another moment, the
  azimuth mirrored left to right, the height mirrored about level, or the height set to level (a flat cloud).
* **Speed.** Nothing but the rig moves, so a point in direction \(\mathbf u\) must show
  \(v_r = -\mathbf u \cdot \mathbf v_{\text{radar}}\), with the radar's velocity from the poses, lever arm included.
* **Unsupported is not the same as false.** Glass, and anything the lidar cannot see, count as unsupported. The board's points are
  scored the same way.
* **Independent samples** are blocks of three frames (0.3 s), 40 per recording, evenly spaced; the 95 % intervals resample
  blocks. They say nothing about other buildings: held-out is two recordings.

### Results on held-out recordings (`edgar_classroom_run0` and `edgar_army_run5`, scored once)

| | RadarBench `points_3d` | the TI board | chance (RadarBench) |
|---|---|---|---|
| points with a lidar surface there | **0.82** [0.77, 0.87] | 0.74 [0.70, 0.78] | 0.29 |
| speed error, median | **0.061 m/s** [0.051, 0.074] | 0.081 [0.071, 0.094] | 0.39 |
| range error along the line of sight, median, **all** judged points | 0.18 m [0.14, 0.23] | 0.25 [0.21, 0.32] | 1.69 |
| the same, only points within 0.4 m of the surface (the version the rule was scored on) | 0.10 m [0.09, 0.10] | 0.12 [0.12, 0.13] | 0.18 |
| unsupported points per frame | 12.4 [8.7, 16.9] | 17.9 [14.8, 21.5] | |
| distinct surface cells found per frame | 39.5 [35.9, 42.6] | 39.9 [36.5, 43.2] | |
| points claiming to be 12° or more **above** level: surface there | **0.79** [0.74, 0.85] | 0.68 [0.64, 0.72] | 0.60 mirrored, 0.61 level |
| points claiming to be 12° or more **below** level: surface there | **0.80** [0.74, 0.85] | 0.62 [0.57, 0.66] | 0.50 mirrored, 0.72 level |

**The range error needs care.** The rule asked for a median whose interval ends below 0.15 m. It was scored only on points within
0.4 m of the surface seen in that direction, and then it passes. **Over all judged points it would miss** (upper end 0.23 m). The 0.4 m
cut was in the scoring code committed before any held-out recording was opened, but the bar's text does not mention it. The cut
also makes chance look good: points beside another moment's scan give 0.18 m with the cut and 1.69 m without. A number with no cut:
53 % [47, 59] of points are within 0.2 m of the surface (chance 9 %). The rest mostly see something else than the first surface,
or are wrong.

**The bar's checks of the truth.** Computed and stored after scoring; no score depends on the values below, only on whether they pass.

| recording | board points on a Doppler peak, two frames later (other lags) | mount fitted again from the board's points | kept the tuning values? |
|---|---|---|---|
| `edgar_classroom_run0` | 99.8 % (27 %) | yaw −7.6°, pitch 9.1° | yes, within 3° of −7.5° and 9.0° |
| `edgar_army_run5` | 99.8 % (25 to 28 %) | yaw −7.4°, pitch 7.1° | yes |

* **Against the board** (same blocks): the unsupported share is 8.2 points lower [6.1, 10.3]; surface cells found 0.99 times the board's
  [0.96, 1.02]; median speed error 0.020 m/s lower [0.014, 0.026]. Without the board's 160-point limit and at equal numbers
  of unsupported points, RadarBench finds 1.14 times as many cells [1.12, 1.16].
* **Is the board understood?** `ti_style_points` with the settings read off on tuning data (`ti_style.COLORADAR_BOARD`) finds
  99.6 % of the board's range-Doppler cells and 92 % [92, 93] of its points within one angle bin; the other way round 91 %; chance 7 %. So TI's
  own output *can* be reproduced from raw data. `points_3d` differs from it on purpose.
* **Height works against the lidar**: a surface is where the point says more often than at the mirrored height, by 0.20 [0.16, 0.24]
  above and 0.30 [0.23, 0.36] below, and more often than at level height, by 0.18 [0.13, 0.23] and 0.08 [0.02, 0.14]. Below level the gain
  over a flat cloud is small.

### The rule that was missed

*Points above level: the measured height must fit the Doppler speed better than the mirrored height.* The gain was 0.05 with an
interval of **[−0.01, 0.11]**; the rule asked for a lower end above 0.

Looking for the reason afterwards:

* Doppler sees height only through the rig's **vertical** motion. If the rig is carried level, a point and its mirror image predict
  the same speed. On the held-out recordings mirroring changed the predicted speed by 0.06 m/s (median), less than the 0.1 m/s
  the check allows; on the tuning recordings by 0.11 to 0.15 m/s. So the rule could probably not tell right from wrong here.
* That is not the whole story. The same rule **passed** for points below level (0.065 [0.009, 0.124]), on the same recordings and
  with an equally small change of speed (0.058 m/s, against 0.061 above).
* The truth is no better than that. When the rig's velocity is fitted to the radar's own points instead of taken from the poses, the
  median speed error falls from about 0.06 to 0.016 m/s. Most of the error is common to all points of a frame, as an error of the
  pose-derived velocity would be. (This is a diagnosis, not a score: the fit uses the points it judges.)
* Where mirroring does change the speed by more than 0.2 m/s, the check has power, and heights above level still did **not** fit
  better than mirrored ones: −0.07 [−0.29, 0.22] on 364 points in 35 blocks. Below level they did: +0.24 [0.08, 0.37] on 157 points in 28
  blocks. Those are moments of abrupt motion, where the pose-derived velocity may be worst, but this was not shown.
* **Neither speed rule settles height.** Both hang on small details of the truth. The rule for points below level, which passed, has its
  lower end close to 0 and fails if the mount's yaw is changed by +3° (−0.013) or its pitch by −3° (−0.003), or the delay by +0.05 s
  (−0.033); with −3° of yaw it only just holds (0.003). The rule for points above level, which missed, would pass with +3° of pitch
  (0.001) or +0.05 s (0.020). The evidence for height is the comparison with the lidar.

The rule was badly designed. It was still the rule, so the result is a miss, and the rule was not rewritten afterwards. The
second held-out set and the exam (outdoors and a motion-capture hall) were kept unopened for a better-designed bar: section 19.

### The ten boxes

| box | status |
|---|---|
| 1. Bar before results | met: `tests/evidence/points3d/bar.json`, committed before any held-out recording was downloaded |
| 2. Real data, independent truth | met: lidar and rig motion. The mount's angles were corrected using radar data (see above) |
| 3. Chance levels | met |
| 4. Held-out scoring | done, **one rule of 62 missed** |
| 5. Untouched final exam, once | **not met**: not opened |
| 6. Counts and 95 % intervals | met: blocks of 0.3 s; two held-out recordings only |
| 7. Velocity against truth | met for all points; the separate check of heights by speed is the rule that was missed |
| 8. A test that re-runs the evidence | met: `tests/test_validation_point_cloud_coloradar.py` |
| 9. Independent review | **not met** |
| 10. Stated scope | walking speed, static surroundings, 1 to 12 m, TI AWR1843 with 3 × 4 antennas |

**Reproduce.** Download `<sequence>.zip` files and `calib.zip` from the dataset page (`tests/evidence/points3d/split.json` names them), put
them in `$RADARBENCH_DATA_DIR/coloradar/` (unpack `calib/` there; `point_cloud_coloradar.cut_copy` makes a 150 MB copy of the frames used), then
`RADARBENCH_RUN_LONG=1 python -m pytest tests/test_validation_point_cloud_coloradar.py`. In code: `collect`, `evaluate`, `judge`. All
numbers: `tests/evidence/points3d/results.json`.

---

## 18. Left and right: a mirror in our own antenna list, corrected

### What was wrong

A radar with several antennas finds direction from *who hears the echo first*. For an echo from the right, the
antenna furthest to the right is a little closer to the target. With antenna \(m\) at horizontal position \(p_m\) (positive to the
right) and a target at azimuth \(\theta\), the path to that antenna is shorter by \(p_m \sin\theta\), and the phase differs by

$$
\Delta\varphi_m = \frac{2\pi}{\lambda}\, p_m \sin\theta .
$$

The radar measures \(\Delta\varphi_m\). To turn it into an angle we must *tell* it where each antenna is. Write \(-p_m\) instead of \(p_m\),
and the same phases fit the angle \(-\theta\) instead of \(\theta\), exactly as well:

$$
(-p_m)\,\sin(-\theta) = p_m \sin\theta .
$$

So a list written in the wrong direction gives a perfect mirror image. Range comes from the echo's delay and radial velocity from its
change from chirp to chirp; neither uses \(p_m\), so neither can show the mistake.

That happened in `radarbench.validation.raw_adc_awr1843.waveform()`: it lists the antennas from left to right, and the board, as
mounted in these recordings, has them from right to left. A second setting, `CONVENTIONS["x_sign"] = -1`, mirrored the camera's
labels too. Two mirrors cancel, so the scores looked right while every azimuth had the wrong side.

### The pass rule (set 22 December 2026, committed before the correction and before any score with it)

Machine-readable copy: `tests/evidence/left_right/bar.json`.

* **Must not change:** the number of detections, their range and radial velocity (1e-9), and the size of every azimuth error (medians
  within 0.001°).
* **Must flip:** the sign of every azimuth, within 0.0001° for at least 99.9 % of detections. Every exception must be a near tie
  between two directions.
* **Stable claims** must meet the limits they already had. No limit is edited. One miss stops the work.
* **RadarBench's own Tracker** makes yes/no choices that rounding can tip ([section 14](#sensitivity-check-do-the-scores-depend-on-rounding)). It is
  run six times with the old order and six times with the new one: once as it is, and with five seeds of 0.00002° random jitter. The correction counts as
  having no effect if the two ranges overlap. A stored number is replaced only then, and only if every old verdict stays.
* **CFAR** decides before any angle exists. This is to be shown, not re-run.
* **Not run:** the 3-hour comparison of the GNN port with Stone Soup.

### Is it really our mirror? Three independent looks

* **The camera's pictures** (`2019_04_09_pms1000`): in picture 150 the walker is on the left and the label says \(x = -1.7\) m; in
  picture 300 on the right, with \(x = +1.5\) m. The labels are right.
* **TI's own list.** TI's example configuration for its IWR6843ISK board numbers the antennas 0, −1, −2, −3 half wavelengths. (The page does not say which side is
  positive, so this alone proves nothing.)
* **A second rig with the same board, judged by a lidar** ([section 17](#17-3-d-points-from-a-moving-radar-coloradar-beside-a-lidar-and-the-ti-boards-own-points)).
  There a left-to-right list agrees with the lidar, which looks like a contradiction. It is not. Those files hold the complex conjugate of TI's phase:
  comparing the first and second half of each frame, the measured range moves *against* what TI's phase rule says in 74 % and 81 % of strong cells
  (two tuning recordings). With TI's own phase, well under half would. A conjugated phase mirrors an array, so left to right there means **right to left** on the board. Section 17 is right as it is.

The TI file and serial-port readers and `ti_style` read positions from the waveform or from TI's list, and needed no change.

### What came out

**The mirror itself behaves as it should.** On the 20 recordings of section 12, with two chains (32,776 frames, 782,412 detections): the same detections in every
frame, range, radial velocity and SNR equal to the last bit, azimuth mirrored within 0.00006°. Twelve detections are exceptions, all within
0.4° of ±90°, where the two ends of the search are the same direction for this array (equal power within 1e-7 dB). CFAR never sees an antenna position: the range-Doppler
cubes and the false-alarm counts of a sample of frames are identical.

| stable entry | what the evidence test asks | old order | new order | met |
|---|---|---|---|---|
| processing chain, cyclist's detections | found ≥ 75 %; medians: range < 1 m, azimuth < 3°, radial velocity < 0.15 m/s | 79 %, +0.40 m, −1.3°, +0.04 m/s | 79 %, +0.40 m, +1.3°, +0.04 m/s | yes |
| the same, cyclist's tracks | the same | 82 %, +0.38 m, −2.1°, −0.07 m/s | 81 %, +0.37 m, +2.5°, −0.02 m/s | yes |
| peak grouping, TDM-MIMO model: walker's detections | the same, found ≥ 95 % | 100 %, −0.19 m, −1.9°, −0.03 m/s | 100 %, −0.19 m, +1.9°, −0.03 m/s | yes |
| the same, walker's tracks | the same; right velocity sign ≥ 90 % | 100 %, −0.12 m, −1.7°, −0.08 m/s; 0.923 | 100 %, −0.18 m, +1.6°, −0.07 m/s; **0.906** | yes, **narrowly** ([section 5](#5-the-full-chain-on-raw-adc-data-ti-awr1843-77-ghz-car-radar)) |
| angle finding, nine methods | < 3° (ESPRIT 3.5°) | −1.8 to −2.9° | +1.8 to +2.9° | yes |
| channel calibration | ESPRIT's gap above 0.4° before, below 0.25° after | 0.73° → 0.10° | 0.73° → 0.10° | yes |
| angle ports | stored real-data numbers within 1e-4 | | | **missed**, see below |
| GNN port, TI coverage (three recordings, two groupings) | to three decimals | 0.607, 0.343, 0.049; 0.998, 0.979, 0.809 | the same | yes |
| GNN port against Stone Soup, walker | equal to the last bit | equal | equal | yes |
| single-target filters, held-out | stored medians within 0.1 %, same decision | | position 0.38 m, radial velocity 0.27 m/s, as before | yes |

### The point where the pass rule was missed, and what was decided afterwards

The rule asked the angle ports' stored held-out and pair numbers to come back within 1e-4. **They did not, so the bar as first written was missed on this point.**
The default, root-MUSIC, did not move, but some of the others did:

| ported or own method | single: median \|error\|, old → new | pairs: both within 3°, old → new | pairs: median error of the speed, old → new |
|---|---|---|---|
| root-MUSIC (default) | 1.42° → 1.42° | 0.764 → 0.764 | +0.03 → +0.03 m/s |
| ESPRIT, total least squares | 1.49° → 1.49° | 0.659 → 0.659 | +0.03 → +0.03 m/s |
| ESPRIT, least squares (doatools) | 1.49° → 1.49° | 0.728 → **0.618** | +0.03 → +0.03 m/s |
| ESPRIT, least squares (RadarBench) | 1.48° → 1.48° | 0.789 → 0.785 | +0.02 → +0.03 m/s |
| Min-Norm | 1.49° → 1.54° | 0.130 → **0.443** | +0.03 → +0.03 m/s |
| CML | 1.53° → 1.55° | 0.655 → 0.655 | +0.03 → +0.03 m/s |
| AML | 1.45° → 1.46° | 0.655 → 0.650 | +0.03 → +0.03 m/s |
| WSF | 1.58° → 1.58° | 0.655 → 0.655 | +0.03 → +0.03 m/s |

The work stopped there. **The project owner then accepted the new numbers, after seeing them.** That is a decision made after the result, not a pass of the original rule. The reasons:
this entry *reports* real-data scores and does not claim them; what it does claim, that the ports give their libraries' answers, still holds on the same 246 pair frames
(8,364 of 8,364 comparisons); and by the bar's own rule still no ported method becomes the default. `tests/evidence/angle_ports/results.json` now holds the new numbers with the old ones beside
them, and the test compares with the new ones at the same 1e-4. One figure in another entry moves with them, because it comes from the same scores:
in "separating objects closer than a beamwidth" (beta), ESPRIT goes from 0.79 to 0.78, accepted later the same day. So were 15 scores of the comparison
chains in the point-cloud entry (beta), [below](#sections-13-to-16). No other entry was changed this way.

### Why reading a line of antennas from the other end changes some methods

Nothing about the echoes changed: the samples are identical. Listing the antennas from the other end reverses the order in which a method sees them. A method that treats both ends alike
must give the same directions. One that leans on one end need not.

**Methods that treat both ends alike.** A beam scan adds up all eight antennas; a sum does not care about order. MVDR and MUSIC use the
whole covariance matrix or the whole noise subspace. Total-least-squares and unitary ESPRIT share the error between both halves of the array. These gave the same answers, to rounding.

**Min-Norm leans on one antenna.** Of all weight vectors \(\mathbf w\) that ignore the targets (that lie in the noise subspace), it takes the shortest one whose *first* weight is 1:

$$
\min_{\mathbf w}\ \lVert\mathbf w\rVert^2 \quad\text{with}\quad w_1 = 1, \qquad \mathbf w \perp \text{signal subspace} .
$$

Read from the other end, a different antenna is number 1, and the weights are different.

**Least-squares ESPRIT leans on one half.** It splits the array into antennas 1 to 7 and 2 to 8. An echo reaches the second part with a fixed extra phase, so
their signal subspaces \(\mathbf E_1, \mathbf E_2\) are tied by a small matrix \(\boldsymbol\Psi\) whose eigenvalues give the angles:

$$
\mathbf E_1 \boldsymbol\Psi \approx \mathbf E_2 .
$$

Least squares treats \(\mathbf E_1\) as exact and puts all the error on \(\mathbf E_2\). From the other end the two swap. With one target the angle is the
same both ways; with two and noise it is not.

**Smaller causes.** The doatools grid includes −90° but not +90°, which moves its grid answers by up to 0.0008°. AML, CML and WSF search numerically from a starting point and end in
another local optimum in a few frames.

### Is one order better? A simulation

The design was fixed before it was run (`tests/evidence/left_right/bar.json`): two equal targets 3 to 9° apart, 8 antennas, 27 snapshots, 2,000 trials per case, both orders
on the *same* samples (`benchmarks/read_order_study.py`). Share of pairs with both angles within 3°, left to right / right to left, and the difference with its 95 % interval:

| channels | SNR | Min-Norm | ESPRIT, least squares (doatools) | root-MUSIC, TLS ESPRIT |
|---|---|---|---|---|
| ideal | 10 dB | 0.895 / 0.903, +0.008 [−0.007, 0.023] | 0.964 / 0.968, +0.004 [−0.006, 0.014] | identical |
| ideal | 20 dB | 0.997 / 0.999, +0.002 [−0.001, 0.004] | 1.000 / 1.000 | identical |
| random phase errors, 10° | 10 dB | 0.811 / 0.810, −0.001 [−0.020, 0.019] | 0.929 / 0.929, 0.000 [−0.014, 0.014] | identical |
| random phase errors, 10° | 20 dB | 0.939 / 0.931, −0.007 [−0.021, 0.007] | 0.969 / 0.970, +0.001 [−0.008, 0.010] | identical |
| the board's own phase pattern | 10 dB | 0.800 / 0.780, −0.020 [−0.039, −0.002] | 0.928 / 0.921, −0.007 [−0.022, 0.008] | identical |
| the board's own phase pattern | 20 dB | 0.972 / 0.971, −0.001 [−0.011, 0.009] | 0.993 / 0.993, 0.000 [−0.005, 0.005] | identical |
| *added afterwards:* the board's unequal channel strengths | 10 dB | **0.295 / 0.733** | 0.861 / 0.889 | identical |
| *added afterwards:* the board's unequal channel strengths | 20 dB | **0.264 / 0.925** | 0.958 / 0.944 | identical |

**Neither order is better on average.** With ideal channels or random errors the two orders tie, for every method tried. They have to: if nothing favours one end, neither end can win. (One of
AML's differences, +0.005 [0.001, 0.009] with random phases at 20 dB, just leaves out zero; it does not at 10 dB or with ideal channels, so it does not count by the rule set beforehand.) Single answers do
differ, in up to 20 % of the trials for Min-Norm; they differ both ways equally often.

**Min-Norm's jump is particular to this board.** Its channels are not equally strong: the blind fit of section 11 needs gains of 1.68 and 1.61 for channels 4 and 8 and 0.96 to 1.23 for the rest. Put those strengths into
the simulation, and Min-Norm goes from 0.26 to 0.93 when the list is turned round. Turn the *strengths* round as well, and the advantage changes sides (0.94 to 0.26). So the jump on the recordings
says something about which channels of one board are weak. **It is not an improvement of the method**, and a board with other weak channels could lose as much. This case was
added after the first results, to look for the cause; it is an explanation, not a test set beforehand.

**ESPRIT's drop is not explained.** 0.728 to 0.618 on 246 frames of 18 object pairs (intervals 0.50 to 0.85 and 0.43 to 0.74) is more than any simulated case shows (at most 0.03 either way). It may come from these particular pairs.

### RadarBench's own Tracker: no effect beyond rounding

Six runs with each order (one plain, five with 0.00002° of random jitter). The full list is in `tests/evidence/left_right/results.json`. Examples, plain run and [range of the six]:

| score | old order | new order |
|---|---|---|
| walker, ungrouped: right velocity sign | 0.923 [0.902, 0.923] | 0.906 [0.904, 0.912] |
| walker, ungrouped: radial velocity error | −0.08 [−0.08, +0.01] m/s | −0.07 [−0.07, +0.07] m/s |
| cyclist, ungrouped: size of the azimuth error | 2.07° [1.46, 2.75] | 2.49° [1.96, 2.50] |
| cyclist, section 10: coverage | 0.958 [0.957, 0.958] | 0.957 [0.957, 0.958] |
| section 14, held-out: moving short-lived tracks per frame, today | 1.503 [1.474, 1.513] | 1.533 [1.481, 1.533] |
| section 14, held-out: change with the candidate (bar −40 %) | −30 % [−31, −29] | −32 % [−32, −30] |
| section 14, held-out: radial velocity, median \|error\| | 0.325 [0.325, 0.327] m/s | 0.324 [0.324, 0.326] m/s |
| section 16, held-out: tracks off every object per frame | 5.05 [5.03, 5.07] | 5.09 [5.05, 5.09] |

**In 312 of 313 compared scores the two ranges overlap** (at four decimals), azimuth errors compared by size. The exception is in section 13: tracks per object on the held-out recording mlms000, 1.0850 in all six old runs and 1.0861
in all six new ones. By the rule that one counts as changed; its stored value was not replaced.

Two stored tracker scores had to change beyond the track rows of section 5, both coverages of section 10: the cyclist's (0.958 → 0.957) and, with the priority settings, the car's
(0.383 → 0.384). The pedestrian and cyclist track rows of section 5, and the cyclist's interval and track count in section 10, were replaced as the pass rule allows.

### Sections 13 to 16

* **Section 13 (error bars), held-out:** range and radial velocity numbers identical (RMS of error over error bar 1.00 and 1.32), azimuth 1.19 as before; still passes its bar.
* **Section 14 (track confirmation):** the decision is the same: the candidate fails P1 on held-out and passes the rest, in all six runs. On the exam, scored for information,
  the candidate's P1 change was −41 % (a pass) with the old order and is −39 % (a miss) with the new. Six runs of each order give −39 to −42 % and −39 to −41 %, around the limit of −40 %: rounding decides it, as section 14 warned. The exam's
  overall result, a miss because of P2, is the same in all twelve runs. The stored exam scores were left as they were.
* **Section 15 (raw data to points):** RadarBench's own points give the same scores (held-out: found 98.8 %, range 0.20 m, azimuth 1.51°, radial velocity 0.29 m/s). The steps still agree with the reference
  within tolerance. **Some scores of the other two chains moved more than the 0.002 the pass rule allows, so it is missed here.** Held-out: the share of TI-style points
  with a partner, 0.854 → 0.858 (the same without points at 0 m, 0.854 → 0.858), and both shares against OpenRadar as shipped, 0.282 → 0.284 and 0.257 → 0.259. Exam, TI-style chain on cyclists: found 0.858 → 0.853, azimuth 1.35° → 1.34°, radial velocity
  0.378 → 0.374 m/s, points elsewhere 2.272 → 2.278 per frame, and with them the pooled exam numbers (points elsewhere 4.041 → 4.043). The cause is known. That chain's last angle bin means +90° and −90° at once and is always reported as −90°, whichever way the antennas
  are listed; 265 of its 43,797 points sit there, and they are the only ones not mirrored. In five exam frames a cyclist at 83° had been "found" by such a point only because the picture was mirrored. No verdict
  changes (bar 90 %, still missed; the entry stays beta). The rule stays missed. **The project owner accepted the new scores afterwards, after seeing them**: the cause is known, the old
  ones held frames "found" only through the mirror, and RadarBench's own points did not move. `tests/evidence/point_cloud/results.json` now holds the 15 new values with their intervals and counts. The differences between chains were updated to match (middle values move by up to 0.007; every limit is still met). The full list is in `tests/evidence/left_right/results.json`.
* **Section 16 (points at 0 m):** the same scores before the tracker (points at 0 m, found, range, azimuth, radial velocity), the same verdicts.

In the stored results of sections 15 and 16 only the signs of the signed azimuth medians were turned round. A real run gives the same values within the pass rule's 0.001°, except one, which misses it for the reason
given under section 15: the TI-style chain on the exam's people and cyclists together, stored as −0.339°, comes out as −0.348°. It was replaced with them.

### The 3-hour GNN comparison was not run again

Section 10's comparison of the GNN port with Stone Soup covers CARRADA, RadarScenes and three TI recordings. CARRADA and RadarScenes do not use this antenna list. **Its TI part (5,386 of 55,692 frames) was scored with the
old order.** Does that matter? What was checked with the new order:

* the port against live Stone Soup on the walker, frame by frame: equal to the last bit;
* the coverage of both trackers on all three TI recordings with both groupings: the same three decimals as before, for each;
* 30 frames of real detections and their mirror image through the port: the same tracks, positions mirrored within 0.00001 m, radial velocity within 0.00001 m/s. Not exactly, because Stone Soup and the port both take slopes with a
  small step in one direction (+x).

So any change is of the size of rounding in the scores. This does **not** bound the bit-for-bit claim for the other five TI runs: on those, equality with Stone Soup is shown for the old
order only.

---

## 19. 3-D points from a moving radar, second round: a fairer height test, and the final exam

**Outcome: beta stays.** Two new held-out recordings met all 72 rules. The final exam met 94 of 98 and missed four, all for one
reason: outdoors, `points_3d` finds too few of the surfaces. What it does report was right more often than the TI board's own points
in every recording. RadarBench's own TI-style chain also beat it there on surfaces found (37.4 against 28.4 cells per frame) and Chamfer distance (1.84 against 1.96 m).

### What published work measures

| source | what is measured | numbers it gives |
|---|---|---|
| [Roldan et al. 2024](https://arxiv.org/abs/2402.12970) | detection and false-alarm share per cell beside a lidar, Chamfer distance | CFAR chains detect 0.2 to 1.7 % of lidar cells; their learned detector 65 % |
| [DREAM-PCD 2023](https://arxiv.org/abs/2309.15374), ColoRadar among its test sets | Chamfer distance, earth mover's distance, F-score | F-score on ColoRadar 0.01 for the conventional cloud, 0.02 for theirs |
| [TI's people-counting design](https://www.ti.com/lit/pdf/tidue71) | position error of tracked people | 0.18 to 0.35 m |

None gives a pass mark, and the absolute values depend on the scene, the lidar and the distance chosen, so they cannot be compared from paper to
paper. A fair reference is on the same frames: **the points that the sensor's own maker computes.** The *Chamfer distance* is the average distance
from each radar point to the nearest lidar point plus the average distance the other way, so it punishes both wrong points and missing
surfaces. The *F-score* is one number for the share of radar points near a lidar point and the share of lidar points near a radar point.

### The height rule, replaced

Section 17's missed rule compared measured heights with mirrored ones through the speed that the rig's *poses* predict. That speed is wrong by about
0.06 m/s for all points of a frame together, which is as much as mirroring a height changes the prediction. The rule was measuring the poses.

The new check never uses the poses' speed to judge a point. To judge the points *above* level, the rig's velocity \(\mathbf v\) is fitted to the *other*
points of the same frame, from \(v_r = -\mathbf u \cdot \mathbf v\), and the other way round for points below level. Then: does the measured height or its mirror image
leave the smaller error? Chance is one half. A cloud with every height upside down would fool this check, so a second rule asks whether the fitted vertical
speed has the poses' sign.

This rule replaced one that had been missed, after seeing opened recordings. So it was committed (`tests/evidence/points3d/bar2.json`) before any of the
six new recordings was downloaded, the algorithm was not touched, and the other 60 rules stayed. A range rule without section 17's 0.4 m cut, the Chamfer distance and the F-score were
added.

### Results

| | held-out, round 2: ours / board | final exam: ours / board | chance (exam) |
|---|---|---|---|
| rules met | **72 of 72** | **94 of 98** | |
| points with a lidar surface there | 0.84 [0.82, 0.86] / 0.73 | 0.82 [0.80, 0.84] / 0.71 | 0.32 |
| speed error, median, m/s | 0.051 [0.045, 0.058] / 0.068 | 0.034 [0.030, 0.038] / 0.060 | 0.44 |
| range error, median, no cut, m | 0.19 [0.17, 0.21] / 0.35 | 0.21 [0.19, 0.23] / 0.31 | 2.77 |
| heights above level fit the speed better than mirrored | 0.82 [0.79, 0.85] | 0.77 [0.71, 0.83] | 0.5 |
| heights below level, the same | 0.79 [0.74, 0.84] | 0.75 [0.68, 0.82] | 0.5 |
| surface cells found, ours over the board's | 1.04 [1.00, 1.08] | **0.81 [0.78, 0.84]**, limit 0.90 | |
| Chamfer distance, ours over the board's | 0.83 [0.79, 0.86] | **1.03 [1.00, 1.07]**, limit 1.00 | |
| F-score at 0.3 m, ours over the board's | 1.21 [1.17, 1.25] | 1.06 [1.02, 1.10] | |

Held-out: `edgar_classroom_run4`, `ec_hallways_run4`. Exam: `outdoors_run0`, `outdoors_run5`, `aspen_run0`, `aspen_run5`. Each was scored once.
In 4 of the exam's 480 frames `points_3d` gave no point to measure from, and the distances leave those frames out, which flatters it slightly.

### Why the exam was missed

| exam recording | surface cells, ours over the board's | unsupported points per frame, ours / board |
|---|---|---|
| `outdoors_run0` | **0.55** | 3.5 / 17.0 |
| `outdoors_run5` | **0.61** | 3.9 / 19.1 |
| `aspen_run0` (hall) | 1.15 | 15.1 / 18.9 |
| `aspen_run5` (hall) | 1.00 | 15.0 / 19.2 |

Outdoors the chain is too strict. Its quality limit of 42 dB was chosen in rooms, where echoes are strong. Ground and plants echo weakly and fall below it. With the
limit lowered until it reports as many unsupported points as the TI-style chain, it finds 1.06 [1.04, 1.08] times as many cells as that chain over the whole exam. So the information is in
the data; the fixed limit throws it away.

The next step was a better limit (section 21). It had to be proven on recordings that have not been opened: these ten are now used. Narrowing the claim to indoor scenes after seeing the exam would be choosing the question to fit the answer, so that is not done either.

**Reproduce.** As in section 17, with `RADARBENCH_RUN_LONG=1 python -m pytest tests/test_validation_point_cloud_coloradar.py -k round_2`. In code:
`evaluate_round2`, `judge_round2`. All numbers: `tests/evidence/points3d/results.json`, round 2.

---

## 20. Naming road users, with groups found automatically: RadarScenes

**Outcome: stable, within the scope below.** `radarbench.roadusers` met all 23 rules of a bar set beforehand, on 28 recordings that had not been
downloaded when the bar and the model were fixed. They were scored once.

### What was wrong with the earlier test

Until now RadarBench's road-user classifier was scored on groups of points **drawn by people**, which a radar in use does not have. Its plain accuracy (74 %) was below
always answering "car" (80 %), and only 11 % of its "two-wheeler" answers were right. No pass mark had been written beforehand.

### A fair measure

* **F1, averaged over classes.** For one class, *precision* is the share of its answers that are right and *recall* the share of its true points that are
  found; \(F_1 = 2PR/(P+R)\) is high only if both are. The authors of RadarScenes [ask for](https://arxiv.org/abs/2104.02493) the plain average over the classes,
  counted per radar point, so that the many cars do not hide the few cyclists. They count six classes, the static background included.
* **Five moving classes** are averaged here. The background's F1 of 0.99 lifts every score; with it, `roadusers` has 0.811 on all 28 recordings and 0.805 on 22.
* **The reference is what published methods reach** on this dataset: Table I of [Zeller et al.](https://arxiv.org/abs/2212.03690) (22 of the 28 recordings) and
  Table II of [Kopp et al.](https://arxiv.org/abs/2311.07247) ("the validation set").
* **Whole objects** as well, because a user cares about "that is a cyclist", not about points.

### The chain

1. Points moving slower than 0.3 m/s over ground are background.
2. Points of one 0.2 s window that are near each other **and** move alike form a cluster.
3. 25 numbers are measured per cluster: size, count, speeds, reflectivity.
4. Clusters are followed from window to window, and the averages along the track become features.
5. So do 12 numbers about what else moved within 3 m and 8 m.
6. Boosted decision trees (LightGBM) name the cluster, and the answer is averaged along the track.

Only the past is used, with a delay of one window (a test cuts a recording short and checks that nothing before the cut changes). All choices were made by
cross-validation over whole recordings among the 130 training recordings: 0.74 there.

### Result on the 28 untouched recordings

| method | macro F1, five moving classes, per point | scored on |
|---|---|---|
| Kopp et al. 2023, best | **0.782** | the validation set |
| **RadarBench `roadusers`** | 0.774 [0.725, 0.797] | all 28 |
| **RadarBench `roadusers`** | 0.767 [0.70, 0.79] | the 22 of Zeller et al. |
| Gaussian Radar Transformer | 0.758 | the 22 |
| Kopp et al. 2023, single-task network | 0.754 | the validation set |
| RadarPNv2 | 0.702 | a different subset of the data (see below) |
| RadarPNv1 | 0.692 | a different subset of the data |
| Point Transformer | 0.618 | the 22 |
| Point Voxel Transformer | 0.490 | the 22 |

The five-class averages are worked out here from the per-class values that the papers print. This is **level with the good published methods, not better**: the differences are far smaller than the
uncertainty, and the best one found is above RadarBench. The inputs differ too. RadarBench looks back along each track; the three transformers use one scan from each of the four
sensors. Animals and "other" objects are left out of the scores, as is usual; the model calls most of their points a road user, and counting them as background would give 0.768 instead of 0.774.

**A mistake in the bar's reasoning.** The bar explains its limit of 0.70 by the two RadarPN scores "on the same recordings". They are not: Zeller et al. took them from the original authors'
confusion matrices, made on a different subset, and warn that an exact comparison is difficult. The bar also prints 0.489 where the last value is 0.490. The file is left as it was committed; the limit was met either way.

**What "23 of 23" means.** 15 of the rules test the classifier. Five count whether there are enough objects of each class, and three check the dataset's Doppler speeds (below), so the
classifier could not have failed those eight.

All 28 recordings (642,140 moving points; 95 % intervals over recordings):

| | score | reference |
|---|---|---|
| macro F1, moving classes | **0.774** [0.725, 0.797] | everything that moves is a car: 0.10; logistic regression on one window: 0.45 |
| car / large vehicle | 0.82 / 0.77 | |
| two-wheeler | 0.88 [0.68, 0.93] | |
| pedestrian / pedestrian group | 0.63 / 0.77 | |
| objects named correctly (the 935 with at least 20 points; 117 smaller ones are left out) | **81 %** [77, 84] | always "car": 57 % |
| average over classes of objects named correctly | 71 % [63, 79] | guessing: 20 % |

| objects: truth ↓, answer → | car | large vehicle | two-wheeler | pedestrian | group | background | precision |
|---|---|---|---|---|---|---|---|
| car (533) | 484 | 6 | 0 | 0 | 1 | 42 | 95 % |
| large vehicle (55) | 16 | 35 | 0 | 0 | 1 | 3 | 85 % |
| two-wheeler (46) | 11 | 0 | 27 | 0 | 0 | 8 | 100 % |
| pedestrian (154) | 0 | 0 | 0 | 103 | 17 | 34 | 91 % |
| pedestrian group (147) | 0 | 0 | 0 | 10 | 110 | 27 | 85 % |

**Its weak spots.** 11 of 46 two-wheelers were called cars. 34 of 154 pedestrians were called background. The 0.3 m/s limit of step 1 is the main cause:
8,044 of 9,964 missed pedestrian points and 37,300 of 41,395 missed group points move slower than that along the line of sight. Two-wheelers occur in only 8 of the 28 recordings, and two of those hold 61 % of their
points, hence the wide interval. Precision here counts only answers given to real objects; it does not count road users that are not there: 70,101 background points were given a class. Per point, precision is 82 % for cars, 75 % for large vehicles and 60 % for pedestrians.

**Speed.** This checks the measurements that go in, not the classifier: the dataset's Doppler speed (car motion removed) on the labelled objects against how fast the object's position changes along the line of sight (12,130 object-seconds): median difference 0.25 m/s [0.19, 0.33],
no bias (−0.01 m/s), same direction in 98.7 % of cases above 1 m/s. People 0.09, cyclists 0.18, cars 0.40, large vehicles 0.67 m/s. For large vehicles the *positions* are the poor
truth: the echoes wander along the vehicle.

### The ten boxes

| box | status |
|---|---|
| 1. Bar before results | `tests/evidence/roadusers/bar.json`, committed before any of the 28 was downloaded |
| 2. Real data, independent truth | labels drawn by people who saw camera images |
| 3. Chance levels | beside every score above |
| 4. Held-out scoring | choices made on the 130 training recordings only |
| 5. Untouched final exam, once | the 28 official validation recordings |
| 6. Counts and 95 % intervals | over whole recordings |
| 7. Velocity against truth | the input speeds, against position change |
| 8. A test that re-runs the evidence | `tests/test_roadusers.py` (training included) |
| 9. Independent review | separate check, 22 Dec 2026: every number above re-derived with separate scoring code; no leakage found; the text corrections it asked for are made |
| 10. Stated scope | next paragraph |

**Scope.** Moving road users seen by car-mounted 77 GHz radars, with the car's own motion removed, after training on recordings from the same kind of radar. **Not covered:** parked or
standing road users, other radars, animals, other regions, night and bad weather separately, and micro-Doppler classification of drones, birds and human activities
(`radarbench.microdoppler`, still beta).

**How independent is the exam?** No recording, time span or point is shared with the training set. But this is the dataset's own split, and its exam recordings were cut from the same drives: ten of the 28 begin or end within
13 s of a training recording. Scores on new roads may be lower.

**No trained model is included.** RadarScenes is licensed for non-commercial use only (CC BY-NC-SA 4.0), so a model trained on it is not shipped with an MIT-licensed library. Train
your own with `RoadUserClassifier().fit(recordings, labels)`.

---

## 21. 3-D points from a moving radar, third round: strength and agreement checked separately

**Outcome: stable, within the scope below, at the third try.** `points_3d` with `TWO_CHECKS` met all 124 rules on six new held-out recordings and then all 124 on a final exam of six
others, each opened once. The first try missed a held-out rule (section 17) and the second missed the exam (section 19).

### Why a third try, and what keeps it fair

The second bar said there would be no third round on ColoRadar. The project owner reversed that after the miss. Trying again until something passes would prove
nothing, so (`tests/evidence/points3d/bar3.json`, committed before any of the twelve recordings was downloaded):

* **No limit was loosened from the second bar.** The two missed there, surfaces found and Chamfer distance, stay as they were. (The second bar had itself replaced two height rules of the first, one of
  them missed: section 19.)
* **Three were tightened.** A lidar surface at 70 % of points instead of 60 %; a share of unsupported points no higher than the board's, instead of up to 2 points higher; frames without
  any point count as 12 m off, instead of being left out (in the event there were none).
* **Twelve new recordings**, twice as many per step as before, chosen from the file names alone: in each of the six places the unopened run with the lowest number is held-out, the one with the
  highest is exam.

### Are the limits fair, compared with other radars?

| radar (data sheet) | range accuracy | azimuth accuracy | speed accuracy | azimuth beam or separation |
|---|---|---|---|---|
| [Continental ARS 548](https://engineering-solutions.aumovio.com/wp-content/uploads/2025/10/FS_ARS-548-RDI_EN.pdf) | ±0.15 m | ±0.1 to 0.5° | ±0.03 m/s | 1.2 to 1.68° |
| [Continental ARS 408](https://engineering-solutions.aumovio.com/wp-content/uploads/2025/10/121118_FS_ARS-408-21_EN_HS.pdf), near range | ±0.10 m | ±0.3 to 5° | ±0.03 m/s | 3.2 to 12.3° |
| [smartmicro DRVEGRD 166](https://autonomoustuff.com/-/media/Images/Hexagon/Hexagon-Core/autonomousstuff/pdf/DRVEGRD_166_Automotive_Datasheet.ashx), short range | below 0.1 m | 0.25° | below 0.04 m/s | 2° |
| this board, a TI AWR1843 | limit here: 0.15 m | gate here: 3° | limit here: 0.10 m/s | about 13° |

* The data sheets speak of single, strong point targets. Here every point of a cluttered room counts.
* **Range** carries over in part. The 0.15 m limit is of the same size, but it is scored only on points within 0.4 m of a surface. Over all points the median is 0.31 m, about twice the ARS 548's figure.
* **Angles do not.** Accuracy is a fraction of the beam width, and this board's beam is about 8 to 11 times as wide as the ARS 548's in azimuth, and 57° in elevation.
  (The bar file gives 2.3° for the ARS 548's azimuth beam. That is its elevation beam; the file is left as committed.)
* **Speed** cannot be tested more finely: the truth, the rig's logged motion, has errors of its own, which differ between recordings (the median difference to the radar is 0.034 to 0.075 m/s).

So the main yardstick is the fairest one there is: **what the sensor's own maker computes from the same frames**, judged by the same lidar.

### What changed in the algorithm

A point has a strength, its power over the noise \(P/N\), and an agreement, its power over what the fit leaves unexplained \(P/E\). Until now one limit applied to the sum of the two:

$$
10\log_{10}\frac{P}{N} + 10\log_{10}\frac{P}{E} \ge 42\ \text{dB}.
$$

For a faint echo both terms are small, even if every antenna agrees on it, because the unexplained rest is then just noise. Grass and gravel failed. The two questions are now asked
separately:

$$
10\log_{10}\frac{P}{N} \ge 18\ \text{dB} \quad\text{and}\quad 10\log_{10}\frac{P}{E} \ge 6.5\ \text{dB}.
$$

The two numbers were chosen on the ten recordings of rounds 1 and 2.

### Results

| | held-out: ours / board | final exam: ours / board | chance (exam) |
|---|---|---|---|
| rules met | **124 of 124** | **124 of 124** | |
| points with a lidar surface there, of those inside the lidar's vertical view (exam: 77 % of ours, 67 % of the board's) | 0.75 [0.73, 0.77] / 0.71 | 0.75 [0.74, 0.77] / 0.71 | 0.29 |
| speed error, median, m/s | 0.053 [0.048, 0.058] / 0.065 | 0.050 [0.046, 0.055] / 0.067 | 0.32 |
| range error, median, no cut, m | 0.28 [0.25, 0.32] / 0.31 | 0.31 [0.28, 0.34] / 0.37 | 2.43 |
| heights above level fit the speed better than mirrored | 0.86 [0.84, 0.87] | 0.83 [0.81, 0.85] | 0.5 |
| heights below level, the same | 0.78 [0.75, 0.80] | 0.77 [0.74, 0.79] | 0.5 |
| surface cells found, ours over the board's | 1.17 [1.13, 1.21] | 1.13 [1.10, 1.17] | |
| Chamfer distance, ours over the board's | 0.93 [0.91, 0.95] | 0.91 [0.89, 0.93] | |
| F-score at 0.3 m, ours over the board's | 1.13 [1.11, 1.16] | 1.15 [1.12, 1.17] | |

| exam recording | surface cells, ours over the board's | lidar surface there, ours / board | speed error, ours / board, m/s |
|---|---|---|---|
| `arpg_lab_run4` | 1.28 | 0.70 / 0.69 | 0.042 / 0.054 |
| `ec_hallways_run3` | 1.15 | 0.59 / 0.56 | 0.061 / 0.083 |
| `edgar_army_run4` (mine) | 1.04 | 0.90 / 0.83 | 0.058 / 0.076 |
| `edgar_classroom_run5` (mine) | 1.02 | 0.86 / 0.78 | 0.067 / 0.076 |
| `aspen_run11` (hall) | 1.11 | 0.72 / 0.66 | 0.034 / 0.047 |
| `outdoors_run9` | **1.20** | 0.85 / 0.77 | 0.051 / 0.070 |

**Read this with care.**

* **"More surfaces" is true only because the board stops at 160 points.** In the 323 exam frames where it reached that limit, `points_3d` found 1.25 times its cells; in the 397 others **1.00 times** (0.97 in two
  recordings). RadarBench's own TI-style chain without the limit finds as many cells as `points_3d` (ratio 1.02 in the exam, 1.00 held-out). With the limits loosened until the numbers of unsupported points are equal, the ratio is 1.07 [1.06, 1.08] in the
  exam and 1.04 [1.03, 1.05] held-out.
* **What holds in both groups of frames is precision and speed.** Where the board is not at its limit, 0.83 of points have a surface there against the board's 0.75, and Chamfer distance is 0.95 times the board's.
* **More points, and indoors more wrong ones.** 125 points a frame against 116. Unsupported points are level overall (23.7 against 23.0 per frame), but not indoors: 36.9 against 26.4 in `arpg_lab_run4` and 48.5 against
  40.0 in `ec_hallways_run3`.
* **One point in four has no lidar surface there**, and in corridors four in ten, for the board as well. Some may be glass or hidden from the lidar, and walls can act as mirrors; none of this was measured. With the old, stricter limit it was about one in
  six (round 2).
* **In one held-out recording** (`edgar_army_run0`) the speed error was slightly above the board's (0.075 against 0.073 m/s), within the rule's 0.01.

### The ten boxes

| box | status |
|---|---|
| 1. Bar before results | `tests/evidence/points3d/bar3.json` |
| 2. Real data, independent truth | lidar and rig motion (the mount's angles were corrected using radar data, section 17) |
| 3. Chance levels | above |
| 4. Held-out scoring | six recordings |
| 5. Untouched final exam, once | six others |
| 6. Counts and 95 % intervals | 240 blocks of 0.3 s per step |
| 7. Velocity against truth | against the rig's motion |
| 8. A test that re-runs the evidence | `tests/test_validation_point_cloud_coloradar.py` |
| 9. Independent review | separate check, 22 Dec 2026: the exam numbers re-derived on all six recordings with separate scoring code; order of events and frozen algorithm confirmed; the corrections it asked for are made, among them the dependence on the 160-point limit |
| 10. Stated scope | next paragraph |

**Scope.** `points_3d` with its default settings (`TWO_CHECKS`): static surroundings 1 to 12 m away, indoors and outdoors, from a radar carried at walking pace, one TI AWR1843 (3 × 4 antennas) on one rig, in
the six places of the dataset. The new recordings are other runs **in the same places**, so other buildings are not proven. **Not covered:** moving objects, other radars, faster motion, the absolute zero of azimuth and
elevation. Clouds of moving objects from `RadarPipeline` and `ti_style_points` are a separate entry and stay beta (section 15).

---

## 22. A radar that moves: predicting what it sees, and finding its own speed

**Outcome.** Two parts, tested on a car and on a hand-carried rig, on recordings not used for this before:

* **`radarbench.platform`** (where a moving radar is, and what stationary things must look like from it): **stable, at the second bar.** The first bar was missed on held-out by one of 25 rules.
* **`radarbench.egomotion`** (the radar's own velocity from its detections): **stable, now with its boxes ticked.** All 20 rules met on held-out and in the final exam, at the first try.

`radarbench.scanning` (rotating beams) is a different claim and stays beta: no recording from a rotating radar has been used.

### The idea

A radar measures how fast a distance changes. If the radar itself moves with velocity \(\mathbf v\), everything that stands still in direction \(\mathbf u\) seems to move at

$$
v_r = -\,\mathbf v \cdot \mathbf u , \qquad \mathbf v = \mathbf v_{\text{vehicle}} + \boldsymbol\omega \times \mathbf r .
$$

The second equation is about where the radar is mounted. At a distance \(\mathbf r\) from the logged point, a turn at rate \(\boldsymbol\omega\) swings it along as well. `platform` works forwards: from the logged motion to \(v_r\).
`egomotion` works backwards: from many measured \(v_r\) to \(\mathbf v\).

* **The car** (RadarScenes): four radars, 3.7 to 3.9 m ahead of the logged point. Motion from the car's odometry.
* **The rig** (ColoRadar): tilts and bobs in three dimensions, radar 17 cm from the logged point. Motion from its logged poses.
* **Chance:** the same detections with the motion of another moment.

### What real data showed at once: jitter

The first attempt was off by 0.26 m/s on the first car recording, five times the dataset's own compensation. The car's log gives positions on a **1 cm grid every 10 ms**, and `Platform.from_samples` took speeds from neighbouring samples: one grid step in 10 ms is
1 m/s. Simulated motion is smooth, so no earlier test could show it. `from_samples` now takes `smooth_s`: a parabola is fitted through the samples (and measured velocities, if given) in a window that long. With 0.5 s the error fell to 0.034 m/s.
Without it, a warning says when jitter matters. **Anyone who built a platform from a fast position log (8 Hz or more) should pass `smooth_s`.** It is not for a GPS fix every second: a window needs at least four samples.

### The missed rule

The first bar (`tests/evidence/moving_radar/bar.json`) allowed the car a median error of 0.06 m/s, upper interval end. Held-out gave 0.062. The limit was fixed, and had been set from recordings at 8 m/s or less. The error grows with speed, from 0.019 m/s at 2.4 m/s to 0.078 at 17.5, partly because the
check uses the radar's own angles: an angle error of \(\delta\) becomes up to \(v\,\delta\). That is not the whole reason. With the log's own wheel speed and turn rate in place of smoothed positions, the separate check found 0.036 m/s
[0.027, 0.048] in the exam instead of 0.050, inside the old limit: about a third of the error comes from speeds taken from jittery positions. `from_samples(velocities=...)` takes measured speeds; it was not what was scored. The second bar (`tests/evidence/moving_radar/bar2.json`) asks for the error relative to

$$
0.03\ \text{m/s} + v \cdot 0.3^\circ \quad (0.3^\circ \text{ in radians}),
$$

the accuracies that car radars' data sheets state (section 21). Up to 5.7 m/s that is stricter than before, above it is looser. It was committed before six new car recordings were downloaded; they would have met the old limit too (0.056). **The final exam would not** (0.065 against 0.060).

### Results

| prediction (`platform`) | held-out | final exam | limit | chance (exam) |
|---|---|---|---|---|
| car: median error over the allowed error | 0.58 [0.52, 0.64] | **0.70** [0.57, 0.84] | 1 | |
| car: median error, m/s | 0.044 [0.033, 0.056] | 0.051 [0.039, 0.065] | | 2.6 |
| the same with the dataset's own compensation | 0.059 | 0.056 | | |
| car, in turns: error without the mounting offset, over the error with it | 8.8 [5.5, 17.7] | 11.3 [6.4, 21.6] | 2 | |
| rig: median error, m/s | 0.057 [0.048, 0.066] | **0.053** [0.043, 0.070] | 0.08 | 0.37 |
| rig: error without the mounting offset, over the error with it | 1.31 [1.24, 1.39] | 1.27 [1.17, 1.37] | 1.05 | |
| rig: a lidar surface within 0.3 m of where `platform` puts a radar point | 0.79 | 0.77 [0.73, 0.82] | | 0.40 |
| rules met | 12 of 12 (car), 12 of 12 (rig, first bar) | **26 of 26** | | |

| own speed (`egomotion`) | held-out | final exam | limit | chance (exam) |
|---|---|---|---|---|
| car: median error of the speed, one radar, one scan, m/s | 0.030 [0.019, 0.039] | **0.032** [0.021, 0.049] | 0.05 | 4.8 |
| car: scans off by more than 0.5 m/s | 0.35 % | 0.03 % | 1 % | |
| car: stationary points called stationary | 92 % | 95 % [93, 97]; 94 % [91, 96] without the parked recordings | 85 % | |
| car: moving points called moving | 99.9 % | 99.9 % | 95 % | |
| rig, 3-D: root mean square error forward / sideways / up, m/s | 0.093 / 0.106 / 0.100 | **0.103 / 0.107 / 0.130** | 0.135 / 0.159 / 0.249 | 0.77 / 0.50 / 0.31 |
| rules met | 20 of 20 | **20 of 20** | | |

The rig's limits are the worst of three recordings that [Štironja et al.](https://arxiv.org/abs/2406.18850) publish for the same radar and rig. The recordings are not the same ones, so this says "of the same order", not "better".

**Read this with care.**

* **The car's speed results rest on fewer recordings than were chosen.** In three of the nine exam recordings (6, 24, 63) and in one held-out recording (32) the car is parked. They cannot test a prediction of speed, so the
  errors come from 6 exam and 11 held-out recordings. The parked ones do count towards usable scans, stationary points and positions.
* **One margin is thin.** The car's own-speed interval ends at 0.0487 against 0.05, and with six recordings the intervals are wide.
* **Level with the dataset's own compensation, not better.** Pooled 0.051 against 0.056, but worse in 3 of 6 recordings (paired ratio 0.91 [0.74, 1.07]). It also depends on a correction the dataset does not get: the car's
  odometry runs 0.12 s behind the radars, a value found on the tuning recordings. Without it `platform` is worse than the dataset's in all six.
* **The rig's truth was adjusted with radar data.** A 0.11 s delay and a 7.5° and 9° correction of the mount were fitted on two tuning recordings, partly from Doppler speeds (section 17). Without them the rig's error is 0.086 m/s, above the limit.
* **These are medians.** The 90 % point of the car's error is 0.11 to 0.38 m/s by recording, and 1.2 m/s in one. The rig's own-speed errors cover the 97.8 % of frames that the estimator called usable.
* **The car moves in two dimensions here.** Its pitch and roll are not logged.
* **Used before.** The car recordings had served for section 20. Its files kept every point that moved at 0.2 m/s or more after the dataset's compensation, stationary ones included, and it scored them as background. (The bar file says that the stationary points "were
  never looked at". That is wrong; the file is left as committed.) The odometry was new, and nothing here was chosen on these recordings. The rig's recordings were new, but come from the same places as those of sections 17 to 21.

### The ten boxes

| box | status |
|---|---|
| 1. Bar before results | `tests/evidence/moving_radar/bar.json`, `tests/evidence/moving_radar/bar2.json`, `tests/evidence/moving_radar/egomotion_bar.json` |
| 2. Real data, independent truth | car odometry; rig poses; lidar |
| 3. Chance levels | above |
| 4. Held-out scoring | 12 car (one parked) and 5 rig recordings |
| 5. Untouched final exam, once | 9 car (three parked) and 6 rig recordings; see "Used before" |
| 6. Counts and 95 % intervals | over whole recordings |
| 7. Velocity against truth | it is the subject |
| 8. A test that re-runs the evidence | `tests/test_moving_radar.py` |
| 9. Independent review | separate check, 22 Dec 2026: speeds of six car and six rig recordings re-derived with separate code, order of events confirmed; the corrections it asked for are made |
| 10. Stated scope | next paragraph |

**Scope.** Stationary surroundings; a car in traffic (77 GHz, 2-D motion, above 1 m/s) and a radar carried at walking pace (3-D motion). **Not covered:** aircraft and ships, a radar on a car whose pitch and roll matter, moving targets seen from a moving
radar, occlusion, and rotating beams.

---

## Summary

| what | dataset | result |
|---|---|---|
| Doppler bias on a fixed reflector | KTH/SAAB | −3 mm/s (RMS 26 mm/s, 0.13 m/s bins) |
| Doppler of people vs range rate | KTH/SAAB | median \|e\| 0.21 m/s (truth itself ~0.3 m/s) |
| person / bird / multirotor / reflector, per 15 ms | KTH/SAAB | balanced acc. 0.85 (bird precision 0.49) |
| same, per 1 s of scans | KTH/SAAB | balanced acc. 0.96 |
| six indoor activities, person-disjoint | Glasgow | balanced acc. 0.62 (sit vs stand near chance) |
| same, new site and new people | Glasgow | balanced acc. 0.55 (5 activities) |
| ego speed, one radar, one scan | RadarScenes | median 1–2 cm/s; 0.01–0.17 % of scans off by > 0.5 m/s |
| own speed, one radar, one scan, final exam (stable) | RadarScenes / ColoRadar | car 0.032 m/s [0.021, 0.049] (chance 4.8); hand-carried rig, 3-D, 0.10 to 0.13 m/s root mean square per axis (chance 0.31 to 0.77) |
| apparent speed of stationary things predicted from logged motion (`platform`, stable), final exam | RadarScenes / ColoRadar | car 0.051 m/s (chance 2.6); rig 0.053 (chance 0.37) |
| ego speed, four radars combined | RadarScenes | median 0.9–1.6 cm/s (with 120 ms lag fix), 0 scans off by > 0.5 m/s |
| stationary/moving per detection | RadarScenes | 97–99 % agreement with the dataset's compensation |
| road users with automatic groups (`roadusers`, stable), 28 untouched recordings | RadarScenes | macro F1 over 5 moving classes 0.774 [0.725, 0.797] per point (published 0.49 to 0.78; all cars 0.10); 81 % of objects named correctly (always car 57 %) |
| five road-user classes, object-disjoint | RadarScenes | balanced acc. 0.73 (two-wheeler precision 0.11) |
| heart rate at rest, 20 s windows vs ECG | clinical 24 GHz CW | 91 % within ±5 /min, MAE 1.8 /min, no 2x errors |
| beat-to-beat intervals at rest vs ECG | clinical 24 GHz CW | RMSE 60 ms (13–105 ms per person), 92 % within 50 ms |
| breathing rate vs a thoracic-impedance reference (no firm truth) | clinical 24 GHz CW | agrees within ±2 /min in 93 % of windows |
| full chain on raw ADC: pedestrian found vs camera truth | TI AWR1843 77 GHz | 100 % (chance 22 %), range −0.19 m, angle +1.9° |
| full chain on raw ADC: cyclist found (held out) | TI AWR1843 77 GHz | 79 % (chance 0.4 %), range +0.40 m, angle +1.3° |
| Doppler vs labelled range rate, moving frames | TI AWR1843 77 GHz | median +0.04 / −0.03 m/s, sign right 94–97 % |
| tracker radial velocity vs labelled range rate | TI AWR1843 77 GHz | median +0.02 / +0.00 m/s; 5–6 tracks per object without grouping |
| nine angle methods vs camera azimuth (same detections) | TI AWR1843 77 GHz | all within +1.1 to +2.9°; pedestrian 100 % found (chance 16 %) |
| ESPRIT vs Bartlett, held-out calibration | TI AWR1843 77 GHz | gap 0.73° uncalibrated, 0.10° calibrated |
| tracks per walking person, all defaults (grouped first) | TI AWR1843 77 GHz | 1.2 (5.5 ungrouped), tracked 100 %, 5.6 tracks off the object per frame, velocity −0.03 m/s |
| noise averaging measured from the maps | CARRADA 77 GHz | 23–24 looks on all 8 sequences |
| CFAR false-alarm rate at design 1e-2 (CA / OS / log) | CARRADA 77 GHz | 0.86x / 0.88x / 1.06x; objects found 99–100 % (chance 52–54 %); floor of real echoes ~2e-3 |
| tracks per object, grouped with defaults (people, bikes / cars) | CARRADA 77 GHz | 0.9–1.4 / 2.0–2.3; 0.3–5.6 tracks on no labelled object per frame |
| CFAR false-alarm rate, equalised + balanced channels, on raw receiver noise (beta) | TI AWR1843 77 GHz | second (untouched) exam, 33.1 M cells, CA / OS / log: 1.18 / 1.19 / 1.18x at 1e-4 (upper limits 1.21–1.23x), 2.12 / 2.15 / 2.12x at 1e-6 (upper 2.63–2.71x): passes 2x at 1e-4, fails at 1e-6; re-analysed with a fixed mover detector 1.18x / 2.10x, labels-only bound 1.42x / 22x; tuning 1.05–1.07x and 1.53–1.56x |
| CFAR false-alarm rate on the fast-speed cells (tried as a second radar) | Glasgow 5.8 GHz | CA 50.6x at 1e-4, 2,664x at 1e-6: persistent Doppler lines, not noise; unusable for this test |
| two objects closer than a beamwidth, both within 3° (beta) | TI AWR1843 77 GHz | IAA + split-start ML 0.64 (0.58–0.70), ESPRIT 0.54, Bartlett 0.01; chance ≤ 0.07; 19 object pairs |
| tracker with merging and blanking (beta) | CARRADA, TI AWR1843, RadarScenes | 1.00–1.17 tracks per object (buses 1.6–1.9); tracks on no labelled object 0.04–0.17 per frame on the held-out CARRADA sequences (was 0.21–0.61; the held-out car sequence 0.61 → 0.06) and 0.33–0.66 per scan on RadarScenes (was 1.8–2.3); coverage 30–99 % |
| GNN tracker ported from Stone Soup (the default) vs Stone Soup 1.9.1, identical detections | CARRADA, TI AWR1843, RadarScenes | identical tracks, assignments, states and covariances on 55,692 frames (0 mismatches); held-out CARRADA pedestrians 0.89 covered, 0.28 false tracks per frame |
| single-target filters ported from FilterPy vs FilterPy 2.0.0 (stable as a verified port) | simulation, TI AWR1843 77 GHz | 0 mismatches in 4,400 outputs (60,000 steps) and 28,098 real steps (fixed noise), worst 2.6e-10; RadarBench's own EKF, IMM and alpha-beta equal to FilterPy where the maths is the same |
| per-detection error bars vs camera truth, held-out (RMS of error / error bar; 1 = honest) | TI AWR1843 77 GHz | range 1.00, Doppler 1.32 (was 180 and 2,406); 93 % and 97 % within two error bars; people over-, cars under-covered |
| filter position / radial / 2-D velocity error vs camera, held-out single objects, fixed noise (reported, not claimed) | TI AWR1843 77 GHz | 0.38 m / 0.27 m/s / 0.60 m/s for every filter (raw detections 0.41 m / 0.28 m/s; chance 8.2 m / 2.7 m/s / 3.1 m/s); default unchanged (no evidence for a switch) |
| track confirmation by track score + weak-part rule vs today's defaults, held-out (beta, opt-in: bar missed) | TI AWR1843 77 GHz | duplicates per object −43 %, off-object moving short-lived tracks −30 % (bar −40 % each; exam −30 % / −41 %, or −39 % with the corrected antenna order); velocity 0.30 m/s radial, 0.60 m/s 2-D, unchanged; the weak-part rule loses real people beside a stronger echo (own track 434 → 283 of 516 close-pair object-frames, tuning) |
| raw data to points, step by step, vs OpenRadar's re-creation of TI's chain (with its defects repaired) | simulation, TI AWR1843 77 GHz | FFTs, TDM correction, angle FFT and x, y, z agree within 1e-6 or better |
| the same points as the TI-style chain, held-out (beta) | TI AWR1843 77 GHz | **no**: 17 % of RadarBench's points and 86 % of the TI-style ones have a partner (bar 90 %); in simulation 99.6–100 % |
| point error vs camera, held-out: RadarBench / TI-style (beta) | TI AWR1843 77 GHz | range 0.20 / 0.22 m, azimuth 1.5 / 1.5°, radial velocity 0.29 / 0.31 m/s (all classes pooled; cars alone miss the limits); height not tested |
| false points at 0 m, `chirp_offset="mean"` (opt-in) against the default | TI AWR1843 77 GHz | held-out 4.9 → 0 per frame, exam 5.9 → 0; object found, range, azimuth and radial velocity (0.29 and 0.35 m/s) unchanged. Last range bin 1.7 → 0.1 and 3.2 → 0.4, but most of those left are new ghosts of ordinary echoes. Misses the bar as first written |
| 3-D points from a hand-carried radar vs lidar, held-out: `points_3d` / the TI board's own points (first round, beta: 61 of 62 rules met; second round, section 19: final exam missed, 94 of 98; third round, section 21, stable: 124 of 124 twice) | ColoRadar AWR1843 77 GHz | lidar surface there 0.82 / 0.74 (chance 0.29); speed error 0.061 / 0.081 m/s (chance 0.39); height above level right 0.79 / 0.68 (mirrored 0.60, flat 0.61) |
| the same with `TWO_CHECKS` (stable), final exam of six new recordings: ours / the TI board's own points | ColoRadar AWR1843 77 GHz | lidar surface there 0.75 / 0.71 (chance 0.29); speed error 0.050 / 0.067 m/s (chance 0.32); 1.13 times the board's surface cells (1.00 where the board is not at its 160-point limit) |
| the TI board's own point list, reproduced from raw samples | ColoRadar AWR1843 77 GHz | 99.6 % of its range-Doppler cells, 92 % of its points (chance 7 %) |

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
`two_target_angle`. Section 10: `carrada.track_quality` and `raw_adc_awr1843.run_chain`. Section 14:
`confirmation_retune` (about 2 min per TI recording for the detections, then seconds per tracker run).
Section 15: `point_cloud_chain`. Section 16: `zero_range`. Section 17: `point_cloud_coloradar` (about 2 min per recording).
