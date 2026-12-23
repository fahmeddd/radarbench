# 1. People, birds and small multirotor aircraft: KTH/SAAB 77 GHz FMCW

## The dataset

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

## What one segment can and cannot show

256 chirps at 17 kHz give a velocity resolution of `λ / (2 N T)` = **0.13 m/s**
and an unambiguous span of `± λ / (4T)` = **±16.5 m/s**. Faster parts, such as
rotor blade tips at tens of m/s, wrap around (alias) and smear across the whole
velocity axis. That smear is itself a fingerprint. 15 ms is much shorter than a
wing beat (100–300 ms) or a stride (about 1 s), so one segment cannot show wing
or limb *rhythm*. Averaging 10 consecutive segments of one object (1 s of scans)
gives the classifier more to work with. Both results are reported below.

## Velocity (Doppler) vs truth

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

## Classification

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
