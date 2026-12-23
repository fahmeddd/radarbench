# 11. Verified ports of published angle methods (doatools, Acoular, pyroomacoustics)

## Why this test

Sections 6 and 9 check RadarBench's *own* angle code. The owner asked for something stronger: take
methods from reputable, published open-source libraries, port them into RadarBench with credit, prove
the port gives exactly the library's answers, and then see whether any of them beats RadarBench's
default on real data. The same recipe made Stone Soup's GNN tracker the default (section 10).

A few words first (each is explained further in [angle finding](../angle_finding.md)):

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

## The bar (set 16 December 2026, committed 17:32:56 CST, before any comparison)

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

## Results: port correctness (16 December 2026)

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

## Results: theory (simulation, 8 elements, 27 snapshots)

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

## Results: real data (TI AWR1843, camera truth)

Single objects: 3,275 odd label frames of **72 objects** in the 7 held-out recordings. Pairs: the
a29ca90 set, 246 frames from **18 object pairs** (counted per recording and pair of labels; a29ca90
reported 19). Intervals are 95 % cluster bootstraps over objects or object pairs.

*The real-data numbers of this section were computed again on 22 December 2026, after the antenna order was corrected.
[Section 18](18_left_and_right.md#18-left-and-right-a-mirror-in-our-own-antenna-list-corrected) shows old and new side by side and why some methods moved. The default did not.*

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

## Default-switch decision

Applied exactly as written (`tests/evidence/angle_ports/results.json`, "decision"): **no ported method
qualifies, and the default stays root-MUSIC.** Every candidate is worse than the default on the
single-object error or on the separation rate (or both), except doatools' root-MUSIC, which is the
same method and ties to 2e-14 (so it is not strictly better). CLEAN-SC has the fewest false peaks
(0.03 vs 0.09, intervals overlapping) but separates only 10 % of the pairs. No behaviour changed.

## Final exam (scored once, after the decision)

The 7 final-exam recordings (2,584 odd label frames, **64 objects**), scored once with the default
(the chosen and the old default are the same method): median |error| **1.41° [1.18, 1.69]**,
76 % within 3° (chance 14 %, median chance error 17.8°), |error| > 7.16° in 13.8 %
[7.9 %, 20.7 %]; speed error **+0.03 m/s [−0.01, +0.07]**, median |error| 0.37 m/s (chance
1.6 m/s). In line with the held-out result. (The false-peak rate and the chance hit rate are both
357 of 2,584 frames: a coincidence, checked; only 19 frames are in both sets.)

## Channel calibration: before and after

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

## Failures, honestly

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

## The ten boxes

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
