# 15. From raw data to points: RadarBench's chain beside TI's documented one

## Why this test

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

## The bar (set 21 December 2026, committed before either chain was run on the same input)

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

## Results: does each step agree? (part a, 21 December 2026)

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

## Differences that are conventions, algorithms or bugs

| difference | what it is | effect |
|---|---|---|
| complex conjugate, Doppler axis order, left-right sign | convention | none once undone |
| fastest Doppler bin with an even number of loops: +v in RadarBench, −v in OpenRadar | convention (both are right: the speed is ambiguous there) | the sign of one bin |
| bin centres (TI style) against interpolation inside the bin, and RadarBench's removal of the small range shift a moving target's Doppler causes | algorithm | up to about 0.6 of a bin |
| clutter removal: TI subtracts the plain mean chirp; RadarBench a mean weighted by the Doppler window, which empties the zero-speed bin exactly | algorithm | changes about 1 in 5 of RadarBench's points on real frames, mostly slow ones |
| detection map: sum of \(\log_2 \lvert X\rvert\) (TI style) against sum of \(\lvert X\rvert^2\) (RadarBench) | algorithm | small beside the next line |
| threshold: 15 dB above the neighbourhood in Doppler and again in range, against one 2-D ring set for one false alarm in a million cells | algorithm | **the main one**: 5 points per frame against 24 (tuning recordings) |
| `fft_angle` mirrored arrays numbered right to left (TI's numbering): −20° for a target at +20° | **RadarBench bug, fixed** | `fft_angle` and `estimate_angle(method="fft")` only; the pipeline never used them. Unevenly spaced and 2-D arrays, where an FFT gives a wrong angle, now raise an error |
| the TI recordings' check lists the antennas left to right, which is mirrored as the board is mounted in these recordings; section 5 blamed the labels | **RadarBench error**; the antenna order was corrected on 22 December 2026 | [section 18](18_left_and_right.md#18-left-and-right-a-mirror-in-our-own-antenna-list-corrected) |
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

## Results: do they find the same points? (part b)

| | RadarBench points with a partner in the TI-style chain | TI-style points with a partner in RadarBench | bar | chance |
|---|---|---|---|---|
| simulated isolated targets (200 scenes, 1,000 targets) | 99.6 % | 100 % | 95 % | |
| real, held-out (7 recordings) | **17 %** [16, 21] | **86 %** [84, 87] (85 % before the [left/right correction](18_left_and_right.md#sections-13-to-16)) | 90 % | 0.2 % and 1 % |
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

## Results: accuracy against the camera, both chains (part c)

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

The TI-style cyclist row was updated on 22 December 2026 (before: found 86 % [58, 99], 0.38 [0.35, 0.46] m/s; [section 18](18_left_and_right.md#sections-13-to-16)).

Chance for the two angle and range columns, held-out: about 0.54 m and 3.3°, the median distance to a random point inside the gate.

RadarBench minus the TI-style chain, all objects, the same objects drawn for both:

| | held-out | exam | bar |
|---|---|---|---|
| range, m | -0.022 [-0.030, -0.012] | -0.027 [-0.039, -0.007] | upper end ≤ 0.112 |
| azimuth, ° | +0.05 [-0.25, +0.19] | +0.03 [-0.24, +0.20] | upper end ≤ 0.9 |
| radial velocity, m/s | -0.020 [-0.030, -0.009] | -0.019 [-0.032, -0.003] | upper end ≤ 0.1 |
| found, points of percent | +4.6 [+2.5, +6.1] | +3.6 [+1.4, +6.9] | lower end ≥ −5 |

The exam column was updated on 22 December 2026 (before: azimuth +0.02 [-0.25, +0.20], radial velocity -0.020 [-0.033, -0.004], found +3.4 [+1.2, +6.8]; [section 18](18_left_and_right.md#sections-13-to-16)).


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

## Points at 0 m: range bin 0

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

**What is it?** (More evidence: [section 16](16_false_points_at_0_m.md#16-false-points-at-0-m-and-how-to-remove-them).) A near-zero-frequency level that changes from chirp to chirp, separately in each receiver, as slow (1/f-type)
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
last range bin. [section 16](16_false_points_at_0_m.md#16-false-points-at-0-m-and-how-to-remove-them) compares it with removing the cause. `PipelineSettings(min_range=...)`: 5.5 bin-0 points per frame become 0 on the tuning frames
(20.9 points in all become 15.4). `cfar_equalise=True`, which levels the noise between range bins, only brings them to 3.5, because this
noise also depends on speed.

## Failures, honestly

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

## The ten boxes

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
