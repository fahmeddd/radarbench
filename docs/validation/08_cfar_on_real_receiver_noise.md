# 8. CFAR on real receiver noise: TI AWR1843 and KTH/SAAB

## Why this test

Section 7 could not test CFAR below a design rate of 1e-2, because real but unlabelled
echoes fill the CARRADA maps. The library's default is 1e-6: one noise cell in a million
should cross the threshold. To measure a rate that small you need cells that hold **nothing
but noise**, and many of them: to see about 10 false alarms at 1e-6 you must score about 10
million cells.

## Where to find pure noise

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

## The first result was wrong, and why

Plain CA-CFAR ran hot on the AWR1843: **6.9x at 1e-4 and 34x at 1e-6**. The reason is in the
receiver, not in the maths: the noise floor is not flat across range. The anti-alias filter
rolls it off near the far edge, leakage lifts it near zero range, and a strong still
reflector's phase noise lifts its whole range column. CFAR's training ring spans 21 range
columns, so next to such an edge it averages in quieter columns and sets its threshold too low.

The fix, `equalise=True` (see [tutorial 2](../tutorials/02_range_doppler_cfar.md)): divide each
range column by its median over Doppler, which flattens the floor, and raise the threshold by
exactly the amount the median's own noise needs (`cfar.gain_log_variance`).

## A second weakness: range columns whose noise has fewer than 8 looks (December 2026)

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

## The bar (written before the results)

*Changed on 16 Dec 2026 by the owner, after the exams: see "Scope change" below round 3. The text
here is the bar as first written.*

Measured false-alarm rate within 2x of design at 1e-4 and at 1e-6, with the upper 95 % limit
also within 2x, on raw receiver noise from at least two different radars; the method fixed on
tuning recordings, then scored once on an untouched final-exam recording set per radar.
Intervals: the Clopper-Pearson (exact binomial) one treats every cell as independent; the **block
bootstrap** resamples whole units (1-second blocks of 30 frames for the AWR1843, whole
recordings for KTH/SAAB, whole takes for Glasgow), which stays honest when false alarms bunch.
The bar uses the larger of the two upper limits.

## Results: TI AWR1843, the three method recordings (tuning)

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

## Results: TI AWR1843, the final exam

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

## Results: the second radar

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

## Round 2 (December 2026): a noise-only rule moving objects cannot fool, channel balancing, a fresh exam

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

## Round 3 (December 2026): where the last alarms at 1e-6 come from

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

## Scope change (16 Dec 2026, owner decision): the stable bar moves to 1e-3, 1e-4 and 1e-5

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

## Scope change (16 Dec 2026, owner decision): the second-radar requirement is dropped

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

## Failures, honestly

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
