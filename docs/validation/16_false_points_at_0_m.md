# 16. False points at 0 m, and how to remove them

## Why this test

On the TI AWR1843 recordings the default chain reports about five points per frame in range bin 0, at "0 m", where nothing can be.
This section finds where they come from and compares two ways to remove them.

## The bar (set 21 December 2026, committed before any candidate was scored)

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

## Where the points come from (tuning recordings)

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

## What the two ideas do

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

## Choosing (tuning recordings, 2,142 object-frames in 1,818 frames, 14 objects)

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

## Results: held-out and exam (each scored once, frozen option against today's default)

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

## Close targets, where no recording can help (simulation)

* **0.3, 0.5, 1 and 1.5 m**, at 0, 0.3, ±1 and 4 m/s and 15 to 30 dB, 200 runs each: found in 100 % of runs by both, median range error at most
  0.7 cm and speed error at most 0.21 cm/s for both. Still targets were run without the clutter notch, which deletes anything still, at every range.
  With a real (not I/Q) ADC: also 100 %, range at most 0.03 bin worse.
* **Closer than 0.3 m**: at 20 dB, targets from 0.06 m are found in every run, with range errors of about 1 cm. At 0.03 m only 23 % are found at 20 dB (all at 30 dB): such
  an echo turns so little during a chirp that it cannot be told from an offset. Today's default finds these, but reports everything under half a bin (0.11 m) as 0 m.
  With the minimum range alone nothing under half a bin is reported.
* **Targets in the last bin** are found as often as before (100 %).
* **Receiver noise alone**: false alarms in bins 2–11 1.03 times today's, 12 and up 1.00 times; 0.030 points per frame (today 0.031).

## Why the default was not changed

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

## Failures, honestly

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
