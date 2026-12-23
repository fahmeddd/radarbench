# 18. Left and right: a mirror in our own antenna list, corrected

## What was wrong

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

## The pass rule (set 22 December 2026, committed before the correction and before any score with it)

Machine-readable copy: `tests/evidence/left_right/bar.json`.

* **Must not change:** the number of detections, their range and radial velocity (1e-9), and the size of every azimuth error (medians
  within 0.001°).
* **Must flip:** the sign of every azimuth, within 0.0001° for at least 99.9 % of detections. Every exception must be a near tie
  between two directions.
* **Stable claims** must meet the limits they already had. No limit is edited. One miss stops the work.
* **RadarBench's own Tracker** makes yes/no choices that rounding can tip ([section 14](14_track_confirmation_under_realistic_error_bars.md#sensitivity-check-do-the-scores-depend-on-rounding)). It is
  run six times with the old order and six times with the new one: once as it is, and with five seeds of 0.00002° random jitter. The correction counts as
  having no effect if the two ranges overlap. A stored number is replaced only then, and only if every old verdict stays.
* **CFAR** decides before any angle exists. This is to be shown, not re-run.
* **Not run:** the 3-hour comparison of the GNN port with Stone Soup.

## Is it really our mirror? Three independent looks

* **The camera's pictures** (`2019_04_09_pms1000`): in picture 150 the walker is on the left and the label says \(x = -1.7\) m; in
  picture 300 on the right, with \(x = +1.5\) m. The labels are right.
* **TI's own list.** TI's example configuration for its IWR6843ISK board numbers the antennas 0, −1, −2, −3 half wavelengths. (The page does not say which side is
  positive, so this alone proves nothing.)
* **A second rig with the same board, judged by a lidar** ([section 17](17_points_from_a_moving_radar_round_1.md#17-3-d-points-from-a-moving-radar-coloradar-beside-a-lidar-and-the-ti-boards-own-points)).
  There a left-to-right list agrees with the lidar, which looks like a contradiction. It is not. Those files hold the complex conjugate of TI's phase:
  comparing the first and second half of each frame, the measured range moves *against* what TI's phase rule says in 74 % and 81 % of strong cells
  (two tuning recordings). With TI's own phase, well under half would. A conjugated phase mirrors an array, so left to right there means **right to left** on the board. Section 17 is right as it is.

The TI file and serial-port readers and `ti_style` read positions from the waveform or from TI's list, and needed no change.

## What came out

**The mirror itself behaves as it should.** On the 20 recordings of section 12, with two chains (32,776 frames, 782,412 detections): the same detections in every
frame, range, radial velocity and SNR equal to the last bit, azimuth mirrored within 0.00006°. Twelve detections are exceptions, all within
0.4° of ±90°, where the two ends of the search are the same direction for this array (equal power within 1e-7 dB). CFAR never sees an antenna position: the range-Doppler
cubes and the false-alarm counts of a sample of frames are identical.

| stable entry | what the evidence test asks | old order | new order | met |
|---|---|---|---|---|
| processing chain, cyclist's detections | found ≥ 75 %; medians: range < 1 m, azimuth < 3°, radial velocity < 0.15 m/s | 79 %, +0.40 m, −1.3°, +0.04 m/s | 79 %, +0.40 m, +1.3°, +0.04 m/s | yes |
| the same, cyclist's tracks | the same | 82 %, +0.38 m, −2.1°, −0.07 m/s | 81 %, +0.37 m, +2.5°, −0.02 m/s | yes |
| peak grouping, TDM-MIMO model: walker's detections | the same, found ≥ 95 % | 100 %, −0.19 m, −1.9°, −0.03 m/s | 100 %, −0.19 m, +1.9°, −0.03 m/s | yes |
| the same, walker's tracks | the same; right velocity sign ≥ 90 % | 100 %, −0.12 m, −1.7°, −0.08 m/s; 0.923 | 100 %, −0.18 m, +1.6°, −0.07 m/s; **0.906** | yes, **narrowly** ([section 5](05_the_full_chain_on_raw_adc.md#5-the-full-chain-on-raw-adc-data-ti-awr1843-77-ghz-car-radar)) |
| angle finding, nine methods | < 3° (ESPRIT 3.5°) | −1.8 to −2.9° | +1.8 to +2.9° | yes |
| channel calibration | ESPRIT's gap above 0.4° before, below 0.25° after | 0.73° → 0.10° | 0.73° → 0.10° | yes |
| angle ports | stored real-data numbers within 1e-4 | | | **missed**, see below |
| GNN port, TI coverage (three recordings, two groupings) | to three decimals | 0.607, 0.343, 0.049; 0.998, 0.979, 0.809 | the same | yes |
| GNN port against Stone Soup, walker | equal to the last bit | equal | equal | yes |
| single-target filters, held-out | stored medians within 0.1 %, same decision | | position 0.38 m, radial velocity 0.27 m/s, as before | yes |

## The point where the pass rule was missed, and what was decided afterwards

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

## Why reading a line of antennas from the other end changes some methods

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

## Is one order better? A simulation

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

## RadarBench's own Tracker: no effect beyond rounding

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

## Sections 13 to 16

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

## The 3-hour GNN comparison was not run again

Section 10's comparison of the GNN port with Stone Soup covers CARRADA, RadarScenes and three TI recordings. CARRADA and RadarScenes do not use this antenna list. **Its TI part (5,386 of 55,692 frames) was scored with the
old order.** Does that matter? What was checked with the new order:

* the port against live Stone Soup on the walker, frame by frame: equal to the last bit;
* the coverage of both trackers on all three TI recordings with both groupings: the same three decimals as before, for each;
* 30 frames of real detections and their mirror image through the port: the same tracks, positions mirrored within 0.00001 m, radial velocity within 0.00001 m/s. Not exactly, because Stone Soup and the port both take slopes with a
  small step in one direction (+x).

So any change is of the size of rounding in the scores. This does **not** bound the bit-for-bit claim for the other five TI runs: on those, equality with Stone Soup is shown for the old
order only.
