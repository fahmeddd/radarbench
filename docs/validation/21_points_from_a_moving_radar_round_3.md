# 21. 3-D points from a moving radar, third round: strength and agreement checked separately

**Outcome: stable, within the scope below, at the third try.** `points_3d` with `TWO_CHECKS` met all 124 rules on six new held-out recordings and then all 124 on a final exam of six
others, each opened once. The first try missed a held-out rule (section 17) and the second missed the exam (section 19).

## Why a third try, and what keeps it fair

The second bar said there would be no third round on ColoRadar. The project owner reversed that after the miss. Trying again until something passes would prove
nothing, so (`tests/evidence/points3d/bar3.json`, committed before any of the twelve recordings was downloaded):

* **No limit was loosened from the second bar.** The two missed there, surfaces found and Chamfer distance, stay as they were. (The second bar had itself replaced two height rules of the first, one of
  them missed: section 19.)
* **Three were tightened.** A lidar surface at 70 % of points instead of 60 %; a share of unsupported points no higher than the board's, instead of up to 2 points higher; frames without
  any point count as 12 m off, instead of being left out (in the event there were none).
* **Twelve new recordings**, twice as many per step as before, chosen from the file names alone: in each of the six places the unopened run with the lowest number is held-out, the one with the
  highest is exam.

## Are the limits fair, compared with other radars?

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

## What changed in the algorithm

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

## Results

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

## The ten boxes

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
