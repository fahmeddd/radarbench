# 19. 3-D points from a moving radar, second round: a fairer height test, and the final exam

**Outcome: beta stays.** Two new held-out recordings met all 72 rules. The final exam met 94 of 98 and missed four, all for one
reason: outdoors, `points_3d` finds too few of the surfaces. What it does report was right more often than the TI board's own points
in every recording. RadarBench's own TI-style chain also beat it there on surfaces found (37.4 against 28.4 cells per frame) and Chamfer distance (1.84 against 1.96 m).

## What published work measures

| source | what is measured | numbers it gives |
|---|---|---|
| [Roldan et al. 2024](https://arxiv.org/abs/2402.12970) | detection and false-alarm share per cell beside a lidar, Chamfer distance | CFAR chains detect 0.2 to 1.7 % of lidar cells; their learned detector 65 % |
| [DREAM-PCD 2023](https://arxiv.org/abs/2309.15374), ColoRadar among its test sets | Chamfer distance, earth mover's distance, F-score | F-score on ColoRadar 0.01 for the conventional cloud, 0.02 for theirs |
| [TI's people-counting design](https://www.ti.com/lit/pdf/tidue71) | position error of tracked people | 0.18 to 0.35 m |

None gives a pass mark, and the absolute values depend on the scene, the lidar and the distance chosen, so they cannot be compared from paper to
paper. A fair reference is on the same frames: **the points that the sensor's own maker computes.** The *Chamfer distance* is the average distance
from each radar point to the nearest lidar point plus the average distance the other way, so it punishes both wrong points and missing
surfaces. The *F-score* is one number for the share of radar points near a lidar point and the share of lidar points near a radar point.

## The height rule, replaced

Section 17's missed rule compared measured heights with mirrored ones through the speed that the rig's *poses* predict. That speed is wrong by about
0.06 m/s for all points of a frame together, which is as much as mirroring a height changes the prediction. The rule was measuring the poses.

The new check never uses the poses' speed to judge a point. To judge the points *above* level, the rig's velocity \(\mathbf v\) is fitted to the *other*
points of the same frame, from \(v_r = -\mathbf u \cdot \mathbf v\), and the other way round for points below level. Then: does the measured height or its mirror image
leave the smaller error? Chance is one half. A cloud with every height upside down would fool this check, so a second rule asks whether the fitted vertical
speed has the poses' sign.

This rule replaced one that had been missed, after seeing opened recordings. So it was committed (`tests/evidence/points3d/bar2.json`) before any of the
six new recordings was downloaded, the algorithm was not touched, and the other 60 rules stayed. A range rule without section 17's 0.4 m cut, the Chamfer distance and the F-score were
added.

## Results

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

## Why the exam was missed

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
