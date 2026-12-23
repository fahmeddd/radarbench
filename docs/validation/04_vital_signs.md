# 4. Vital signs: 24 GHz CW radar vs ECG and impedance

**RadarBench is a research and education tool, not a medical device; don't use it for diagnosis or monitoring.**

## The dataset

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

## Truth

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

## Method

`radarbench.vitals.estimate_vitals` on the whole recording, unchanged from
the simulations (no tuning to these people): average the 2 kHz I/Q to 100 Hz,
ellipse/circle correction, arctangent demodulation, breathing harmonics
subtracted, heart-rate track (20 s windows every 5 s; spectral tracker fused
with beat counting), beats timed on chest velocity. Errors are per window
(1142 resting and 207 apnea windows); breathing uses 30 s windows and skips
windows that overlap a breath hold.

## Results (all ten volunteers, every recording)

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

## Compared with the paper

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

## Failures, honestly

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
