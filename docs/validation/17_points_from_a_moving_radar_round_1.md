# 17. 3-D points from a moving radar: ColoRadar, beside a lidar and the TI board's own points

## Why this test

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

## What had to be learnt about the files (two tuning recordings only)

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

## The chain: `radarbench.points3d.points_3d` (opt-in)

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

## How a point is judged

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

## Results on held-out recordings (`edgar_classroom_run0` and `edgar_army_run5`, scored once)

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

## The rule that was missed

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

## The ten boxes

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
