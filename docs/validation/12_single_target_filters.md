# 12. Single-target filters: a verified port of FilterPy

## Why this test

A tracker is two things: deciding *which* detection belongs to *which* object (association, section 10),
and turning a sequence of one object's detections into a smooth position and velocity (the *filter*).
Sections 10 and 11 checked RadarBench's tracker as a whole. This section checks the filters on their own,
with the owner's recipe of sections 10 and 11: port a reputable library's methods with credit, prove the
port gives the library's numbers, check the theory, and compare with RadarBench's own filters on real
data under a rule written beforehand. The library is **FilterPy** (Roger R. Labbe Jr, MIT), the most used
Python library of the textbook filters, with Bar-Shalom, Li and Kirubarajan's textbook as the theory.

A few words first ([tracking guide, sections 6, 7, 10 and 10b](../tracking.md) explain each fully):

* **Kalman filter.** Keep a best guess (position, velocity) and how unsure it is (the covariance `P`).
  *Predict:* move the guess forward and make it less sure (the target may have accelerated: process
  noise `Q`). *Correct:* move it toward the new measurement, by an amount set by the two uncertainties
  (the Kalman gain): a precise measurement pulls hard, a confident prediction pulls little.
* **EKF and UKF.** Range, angle and Doppler are curved functions of position and velocity. The extended
  filter (EKF) uses a straight-line approximation at the current guess; the unscented filter (UKF) pushes
  a handful of chosen points through the curve instead. RadarBench's own tracker uses an EKF with two
  additions: second-order (curvature) terms and an update repeated until it settles (iterated).
* **Alpha-beta.** A Kalman filter whose gains are frozen at fixed numbers: `x += α × miss`,
  `v += β × miss / dt`. For a steadily moving target the best numbers follow from one ratio, Kalata's
  tracking index.
* **IMM.** One filter per kind of motion (straight, turning), mixed by the probability of each, which
  follows how well each predicted the last measurement.
* **NEES and NIS: is the filter honest?** A filter reports how unsure it is. NEES is the squared error
  *in units of that reported uncertainty* (`eᵀ P⁻¹ e`); if the filter is honest it averages the number of
  state components (4 here). NIS is the same for the measurement miss (`yᵀ S⁻¹ y`; averages the number of
  measured quantities, 3 here) and needs no truth. Too large: the filter is overconfident (it will
  ignore good measurements); too small: underconfident (it will chase noise). Over many simulated runs
  the averages must stay inside chi-square bounds.

## The bar (set 16 December 2026, committed 19:15:50 CST, before any comparison; amended 19:29:48 CST before any held-out scoring; amendment confirmed by the owner on 16 Dec 2026, after the independent review)

Machine-readable copy: `tests/evidence/filters_filterpy/bar.json` (commit 9ac7c60, before any port was compared
with FilterPy, before any theory check and before any filter ran on the real data named there), and its
amendment 1 (commit 1a02d20, after the development results, before any held-out or final-exam scoring).

**Sources and licences.**

| method | source | licence | port or compare-only |
|---|---|---|---|
| KalmanFilter, ExtendedKalmanFilter (predict, update), UnscentedKalmanFilter with MerweScaledSigmaPoints and unscented_transform, IMMEstimator, GHFilter, GHKFilter, Q_discrete_white_noise, Q_continuous_white_noise, the g-h gain helpers, stats.logpdf, stats.NEES | FilterPy 2.0.0 (Roger R. Labbe Jr) | MIT | port (`radarbench.filters_filterpy`, NumPy only) |
| ExtendedKalmanFilter.predict_update | FilterPy 2.0.0 | MIT | not ported (it evaluates the Jacobian before the prediction) |
| steady-state alpha-beta gains (tracking index) | Kalata 1984, via Bar-Shalom et al. 2001 sec. 6.5 | paper, book | compare-only (closed form) |
| IMM equations; NEES/NIS tests; coordinated-turn model | Bar-Shalom et al. 2001, secs. 11.6, 5.4, 11.7 | book | compare-only (equations) |

No GPL code is copied.

**1. Port equivalence** (same machine, live FilterPy): states within 1e-9 relative, covariances (and `S`,
`K`) within 1e-9 relative, log-likelihoods 1e-9, IMM probabilities 1e-9, g-h outputs and gains 1e-12,
`Q` 1e-15, at every step. Why 1e-9: the port uses NumPy where FilterPy uses SciPy (`inv`, `cholesky`,
the Gaussian log-likelihood), which round differently in the last bit, and a Kalman recursion multiplies
such differences by the condition number of `P` over hundreds of steps; 1e-9 leaves a 100x margin and is
still a million times smaller than anything that matters for a radar track. RadarBench's own filters
must meet the same tolerances wherever they are meant to be the same maths. A golden file stores the
inputs and FilterPy's outputs so the test runs without FilterPy, with looser portable tolerances (1e-6)
and a one-ulp perturbation test.

**2. Theory (simulation).** Kalata's gains within 1e-9; a correctly tuned Kalman filter consistent (average
NEES and NIS inside the 95 % chi-square bounds for at least 90 % of 100 steps over 100 runs), and an
overconfident one (`Q` / 100) caught; IMM: averaged over 50 runs, the turning model's probability above
0.5 within 2 s of a turn starting, at least 0.7 during the turn and the straight model's at least 0.7 on
the straight legs (each excluding its first 2 s).

**3. Real data (TI AWR1843, camera truth).** *Segments* (labels only): runs of at least 30 frames in which
one labelled object moves, with no other labelled object within 1.5 m and 25°. *Measurements*: in each
frame, the strongest detection of the standard pipeline within ±1 m and ±8° of the camera truth; the same
sequence goes to every filter, so association plays no part. *Split*: development = the six recordings
tracking was developed on (14 objects); held-out = bm1s007, mlms001, pbms004, mlms000, pcms001, cm1s014,
cm1s000 (29 objects, for the decision); final exam = pms3000, mlms006, pcms002, pbms002, bcms000,
pcms005, cm1s003 (27 objects, scored once after the decision). No tracker or filter had been scored on
the 14 held-out and exam recordings. *Settings, never tuned*: the TI settings of `run_chain`
(`sigma_a` 2 m/s², angle 1°, range 0.1 m and velocity 0.1 m/s unless the detection carries its own),
the same process noise, measurement noise and start for every filter, so only the algorithm differs.
*Metrics*: median position error, radial-velocity error against the labelled range rate (moving frames),
2-D velocity error against the camera (the owner's standing rule: velocity against truth), each with a 95 %
cluster-bootstrap interval over objects and a chance level (every estimate paired with the truth half a
recording away).

**4. Default-switch rule.** The default is the Tracker's own filter (`motion="cv"`, second-order,
iterated). A ported filter (EKF, UKF, IMM) replaces it only if it is no worse on all three metrics and
strictly better on at least one with non-overlapping intervals.

**Amendment 1 (written after the development results, before any held-out scoring).** On the development
recordings the registered set-up gave every filter the pipeline's *per-detection* noise: a few millimetres
in range and a fraction of a mm/s in Doppler (the spread of one peak). A walking person's strongest echo
jumps between body parts by tenths of a metre and tenths of a m/s from frame to frame, so the filters were
told the measurements were up to a thousand times more precise than they are. The innovation test showed
it at once: median NIS about 600 where 3 is expected. With no gate (taken out on purpose here) every
filter is then dragged off course; RadarBench's iterated filter worst (kilometres), the others to about 1 m,
all worse than the raw detections. That measures a wrong noise model, not the filters. So **comparison B**
was added: everything the same, but every detection gets the fixed TI noise (0.1 m, 1°, 0.1 m/s; values
written before any data were seen, not tuned). The registered **comparison A** is still run and
reported, and **a switch now needs the rule to pass in both A and B**, which can only make a switch
harder, never easier.

*Three things the independent review asked to be said plainly.* (1) **The amendment was not
outcome-blind.** The development result of comparison B (`dev_B.json`: every filter tied) was already on
disk at 19:29:30 when amendment 1 was committed at 19:29:48, so its author had seen that B would not
favour any candidate on development data. (2) **B has little power to rank these filters.** On a walking
person at 30 frames a second they all behave almost linearly, and the camera truth limits every position
error at about 0.38 m, so a tie is the expected outcome; "default unchanged" below therefore means *no
evidence for a switch*, not *the default is verified best*. (3) **Amendment 1 was confirmed by the owner on 16 Dec 2026, after the independent review.** The port claim does not depend on it (the reviewer agrees); only the default-filter decision does.

**5. Scope (proposed).** "Stable as a verified port of FilterPy 2.0.0; consistent in simulation;
RadarBench's own EKF, IMM, alpha-beta and process noise equal to FilterPy where they are the same maths;
real-data accuracy on TI AWR1843 single objects reported, not claimed."

## Results: port equivalence (16 December 2026)

*Credit: `radarbench.filters_filterpy` is adapted from FilterPy (Roger R. Labbe Jr, MIT licence); the
notice is in `THIRD_PARTY_LICENSES`.*

`radarbench.validation.filters_ports` feeds identical inputs to the port and to FilterPy and compares
every output of every step.

| inputs | compared | mismatches | largest difference |
|---|---|---|---|
| 50 seeded scenario sets (1-D and 2-D Kalman filters with missed measurements, EKF and UKF on range/angle/Doppler, IMMs of 2 and 3 models through a turn, g-h and g-h-k filters, every Q and gain helper, log-likelihoods, NEES; 200 steps each) | 4,400 outputs (60,000 filter steps) | **0** | linear Kalman filter and g-h filters, gains, Q: **0** (bit-identical); EKF 1.3e-13; UKF 4.0e-12; IMM 1.6e-11 |
| real TI measurement sequences of every segment (development, held-out and exam), comparison B | 28,098 steps × 3 filters | **0** | EKF 1.1e-12, UKF 3.5e-13, IMM 2.6e-10 |
| the same sequences, comparison A (the per-detection noise) | 28,098 steps × 3 filters | EKF 1.4e-9, UKF 1.1e-7, IMM diverges | explained below |

**Comparison A on real data is ill-conditioned, and FilterPy disagrees with itself there too.** With the
per-detection noise the innovations are tens of times their predicted spread and `S` has condition numbers
up to 2 million, so last-bit differences grow. Yardstick: FilterPy against FilterPy, with every measured
range and Doppler changed by one ulp (one part in 10^16), moves by EKF 1.2e-9, UKF 3.0e-7, and its IMM
diverges by the same order: port against FilterPy 27.1 (relative, in the state), FilterPy against itself
14.8 (one draw of the one-ulp change). Both models' likelihoods fall below 10^-308 and are floored, so which
one wins is decided by rounding. The port stays within FilterPy's own sensitivity, so these are explained, not
fixed: no port can do better than the library agrees with itself.

**RadarBench's own filters against FilterPy** (`filters_ports.ours_vs_filterpy`, 50 scenario sets, 750
outputs, 0 mismatches):

| RadarBench | FilterPy | largest difference |
|---|---|---|
| `Tracker(second_order=False, iterations=1)`, `motion="cv"`: predict and Joseph-form update, likelihood | `ExtendedKalmanFilter`, same F, Q, R, H, angle-wrapping residual | 7e-15 (states, covariances), 4e-13 (log-likelihood) |
| `Tracker(motion="imm")` (plain EKF steps): per-model states and covariances, probabilities, combined estimate after an update | `IMMEstimator` of a CV and a CT EKF | 3.6e-10 |
| `AlphaBetaFilter(alpha, beta)` | `GHFilter` | 3.4e-14 |
| `tracking._cv_q(dt, sigma_a)` | `Q_continuous_white_noise(2, dt, sigma_a² dt)` | 2.4e-16 |
| `tracking.nees` | `stats.NEES` | 1.5e-15 |

No RadarBench code needed changing to get there. **Intentional differences** (each shown by a test in
`tests/test_filters_filterpy.py`): the Tracker's default update adds second-order terms and iterates (not
FilterPy's maths, on purpose, section 6 of the tracking guide); after a *prediction* RadarBench combines
the IMM models with the predicted probabilities, FilterPy with the previous ones (about 1e-4 different);
on a frame with no detection RadarBench keeps the predicted model probabilities, FilterPy has no
missed-frame step; when a model's likelihood underflows below 1e-308 FilterPy floors it at that value and
RadarBench lets it be 0 (the comparison stops there; it never happened in the 50 scenario sets once each
run started from a real measurement); `_cv_q` is the continuous white-noise model scaled by `dt`, not
FilterPy's discretised one; `AlphaBetaFilter`'s `gamma` blends in a Doppler measurement, it is not
FilterPy's g-h-k acceleration gain; `motion="adaptive"` is a three-model IMM, not an adaptive-noise
estimator. There is no constant-acceleration model in the tracker (the port has one: `dim=3`).

## Results: theory (simulation)

| check | bar | result |
|---|---|---|
| steady-state alpha-beta gains vs Kalata's closed form (9 tracking indices, 2 time steps) | within 1e-9 | **met**: worst 3.7e-14; Kalata's β(α) relation (AlphaBetaFilter's default β) 1.8e-14; g-h filter vs steady-state Kalman filter 6.8e-14 |
| Kalman filter consistency, 100 runs × 100 steps | ≥ 90 % of steps inside the 95 % bounds | **met**: NEES 94 % (average 4.05, bounds 3.46-4.57), NIS 98 % (2.02, bounds 1.63-2.41) |
| the same filter overconfident (Q / 100) | caught (< 50 % inside) | **met**: 8 % inside, average NEES 134 |
| IMM: turning model's probability above 0.5 after the turn starts | within 2 s | **met**: port 1.1 s, RadarBench 1.2 s |
| IMM: turning model's probability during the turn (after 2 s) | ≥ 0.7 | **not met**: port 0.59, RadarBench 0.59 |
| IMM: straight model's probability on the straight legs (after 2 s) | ≥ 0.7 | **not met**: port 0.66 / 0.65, RadarBench 0.66 / 0.65 |
| textbook IMM written from Bar-Shalom's equations vs the ported IMM (50 steps) | 1e-12 | **met** |
| reported: EKF, UKF and RadarBench's filter on range/angle/Doppler, 100 runs | (no bar) | all roughly honest: NEES inside 90 / 99 / 96 % of steps, NIS 95 / 93 / 93 %; plain EKF 15 % high in its first 10 frames, RadarBench's second-order filter 0 % |

**Why the IMM probabilities stay near the middle.** Both IMMs behave the same (0.59 vs 0.59), so it is
the models, not the code. With `sigma_a` = 2 m/s² the straight model can follow a person-speed turn (5 m/s
at 0.3 rad/s needs 1.5 m/s² sideways), and the turning model with a turn rate near zero *is* the straight
model, so neither is ever much more likely than the other. The IMM still does its job (it follows the
turn); it just cannot say confidently which motion it is in. *Exploratory, after the result, not part of
the bar:* with a quieter straight model (`sigma_a` 0.2 m/s² for it alone) the straight legs reach 0.90 for
both IMMs, but the turn still only 0.52.

## Results: real data (TI AWR1843, camera truth)

Held-out, **comparison B** (fixed noise): 29 objects, 4,199 scored frames; median, 95 % interval over objects.

| filter | position error, m | radial velocity error, m/s | 2-D velocity error, m/s | radial bias, m/s | median NIS (3 = honest) |
|---|---|---|---|---|---|
| **RadarBench (default: iterated, second-order EKF)** | 0.382 [0.283, 0.642] | 0.271 [0.223, 0.358] | 0.597 [0.495, 0.841] | +0.002 | 2.2 |
| FilterPy EKF (port) | 0.382 [0.284, 0.648] | 0.270 [0.222, 0.356] | 0.594 [0.496, 0.837] | +0.003 | 2.3 |
| FilterPy UKF (port) | 0.382 [0.282, 0.642] | 0.270 [0.222, 0.356] | 0.592 [0.493, 0.840] | −0.001 | 2.3 |
| FilterPy IMM (port) | 0.380 [0.284, 0.646] | 0.271 [0.224, 0.361] | 0.602 [0.499, 0.854] | −0.000 | — |
| RadarBench plain EKF / IMM / adaptive (reported) | 0.382 / 0.380 / 0.381 | 0.270 / 0.270 / 0.270 | 0.594 / 0.607 / 0.604 | | |
| raw detections (no filter) | 0.414 [0.314, 0.659] | 0.283 [0.232, 0.369] | — | +0.002 | |
| alpha-beta on range alone (Kalata gains, λ = 0.022) | — | 0.298 [0.233, 0.439] | — | −0.011 | |
| chance | 8.1-8.2 | 2.65-2.69 | 3.1-3.2 | | |

Every filter is about 8 % better than the raw detections in position and 5 % in radial velocity, and gives a
2-D velocity (0.6 m/s off; the raw detections have none), but the filters are **indistinguishable from
each other** (differences of 0.002 m and 0.001 m/s, intervals almost identical). Their innovations are
about as large as they expect (NIS 2.2-2.3).

Held-out, **comparison A** (as registered: per-detection noise; NIS 570-75,000 where 3 is honest):
RadarBench's default diverges (median position error 15 m [3.6, 704]); the FilterPy EKF and UKF and
RadarBench's plain EKF reach 1.8-1.9 m, radial velocity 0.297-0.298 m/s, 2-D velocity 2.9-3.1 m/s; the
IMMs 2.1 m; all far worse than the raw detections (0.41 m). Development data agree in both comparisons
(`tests/evidence/filters_filterpy/results.json`).

## Default-switch decision

* Comparison A alone (as registered) would switch: the FilterPy EKF, UKF and IMM all qualify (no worse
  anywhere; the EKF and UKF strictly better on both velocities, the IMM on all three), and the EKF wins.
  The FilterPy EKF *is* RadarBench's plain EKF (`second_order=False, iterations=1`) to the last digit.
* Comparison B: no candidate is strictly better on anything (the intervals overlap almost completely).
* **Decision under amendment 1: no switch. RadarBench's default filter stays**, and the ports stay opt-in.
  This means *no evidence for a switch* (B cannot rank these filters), not that the default is verified
  best, and it rests on amendment 1, **confirmed by the owner on 16 Dec 2026, after the independent review**. A and B disagree: what A shows is that *without a gate and with a noise model far too optimistic*, the
  iterated update runs away. Inside the Tracker every detection is first gated (section 4 of the tracking
  guide). Whether that protects it is **untested**: with an innovation spread `S` this small the gate may
  instead reject most of a person's detections, so the tracker would lose and restart tracks rather than
  run away. Either way the per-detection noise the pipeline attaches is not the right noise for a person's
  echoes (fed detections: median 3 mm in range and 0.9 mm/s in Doppler; over all detections 13 mm and
  3.9 mm/s here, about 18 mm and 4.9 mm/s in the reviewer's count; real frame-to-frame scatter: tenths of a
  metre and tenths of a m/s).

## Final exam (scored once, after the decision)

The old default and the filter comparison A would have chosen, 7 untouched recordings, 27 objects,
2,474 frames:

| comparison | filter | position error, m | radial velocity error, m/s | 2-D velocity error, m/s | radial bias, m/s | NIS |
|---|---|---|---|---|---|---|
| B | RadarBench default | 0.446 [0.380, 0.505] | 0.331 [0.272, 0.408] | 0.694 [0.604, 0.821] | +0.087 | 4.3 |
| B | FilterPy EKF | 0.438 [0.373, 0.499] | 0.330 [0.269, 0.410] | 0.702 [0.612, 0.863] | +0.089 | 4.5 |
| A | RadarBench default | 36 [14, 458] | 104 [2.9, 3556] | 240 [38, 4159] | +104 | 1.3e7 |
| A | FilterPy EKF | 3.79 [1.80, 5.73] | 0.405 [0.331, 0.491] | 5.01 [3.22, 7.80] | +0.167 | 1,981 |
| | chance | 7.1-8.2 | 1.5 | 2.5-5.7 | | |

The exam confirms both pictures: in B the two filters are the same within their intervals; in A the
default runs away and the plain EKF degrades.

*Since 17 December 2026 (section 13):* the chain's error bars include a floor for an object's wander and the
default filter's iterated update is guarded. This section's numbers are for the error bars and the filter as
they were on 16 December; its harness pins both (`uncertainty_model="crb"`, `iteration_guard=False`) so they
reproduce. With today's defaults, comparison A no longer runs away (0.385 m, a tie with the FilterPy EKF).

## Failures, honestly

- **The IMM switching bar is not met** (0.59 during the turn, 0.65-0.66 on the straight legs, bar 0.7),
  by the port and by RadarBench alike: a property of the `"imm"` preset's models, explained above.
- **The registered real-data set-up was wrong**, and the bar was amended after the development results.
  The amendment was written and committed before any held-out data were scored and can only make a switch
  harder, but it is a change after seeing data (including the development tie in B), and it was
  **confirmed by the owner on 16 Dec 2026, after the independent review**.
- **The pipeline's per-detection noise is far too optimistic for people** (NIS about 600). RadarBench's
  default filter runs away when it is fed such detections without a gate, and the plain EKF does not. What
  happens inside the tracker, with its gate, is untested (the gate may reject most of a person's
  detections instead). This is a finding about the tracker's default
  filter that the tracker's own entry should carry.
- **The camera limits every number** (single-camera depth: tenths of a metre), so 0.38 m position error
  is mostly the truth's error; the filters cannot be ranked below that.
- **NIS on the exam is 4.3-4.5 (3 = honest)**: the fixed TI noise is slightly optimistic there.
- **Single objects only**, people mostly; cars are worse (about 1 m/s radial-velocity error on the two
  short car recordings, as in section 11).
- **No real-data comparison of alpha-beta-gamma**, CT or CA models (the bar reported them only in theory).

## The ten boxes

For **"Single-target filters: verified port of FilterPy"** (claim: the port gives FilterPy's numbers;
RadarBench's own filters equal FilterPy where the maths is the same; consistent in simulation; real data
reported):

| box | status |
|---|---|
| 1. Bar before results | met for the port and theory claims (`tests/evidence/filters_filterpy/bar.json`, commit 9ac7c60, 19:15:50 CST, before any comparison); the real-data part was amended after the development results (the B tie was on disk) and before held-out scoring (commit 1a02d20, 19:29:48 CST); amendment 1 confirmed by the owner on 16 Dec 2026, after the independent review |
| 2. Real data, independent truth | met: FilterPy's own outputs (synthetic and 28,098 real steps); real accuracy against the camera |
| 3. Chance levels | met: beside every real-data score |
| 4. Held-out scoring | met: nothing tuned; decision on 7 held-out recordings (29 objects) |
| 5. Untouched final exam, once | met. Port claim: the independent reviewer's fresh `lockstep(918273)` and `lockstep(31337, 300)` (0 of 88 mismatches each), plus their own constant-acceleration (6-state) fading-memory Kalman filter with misses, an off-origin bearing/range UKF with angle wrapping and a 2-model manoeuvring IMM (39 quantities, 0 over tolerance), and a textbook IMM from Bar-Shalom 11.6.6 (1e-12). Real data: 7 recordings, scored once after the decision |
| 6. Counts and 95 % intervals | met: counts above, cluster bootstrap over objects |
| 7. Velocity against truth | met as reporting: radial velocity against the labelled range rate and 2-D velocity against the camera, every filter, held-out and exam |
| 8. A test that re-runs the evidence | met: `tests/test_filters_filterpy.py` (golden file, no FilterPy needed; live when it is), `tests/test_validation_filters_real.py` (data; full re-run with `RADARBENCH_RUN_LONG=1`) |
| 9. Independent review | met: independent review 16 Dec 2026: port read line by line against FilterPy 2.0.0; fresh locksteps; licence and wheel checked; defaults bit-identical over 4,340 track outputs; real-data medians recomputed. Verdict: approve (with the fixes listed in the CHANGELOG) |
| 10. Scope | met: the maturity entry |

Status: **stable** (promoted 16 December 2026 after the independent review) as a verified port, with a
narrowed scope: the IMM mode-probability levels (one theory item, bar 0.7 not met) and any real-data
ranking of filters are *not covered*; real-data accuracy is reported, not claimed; the default-filter
decision rests on amendment 1 (confirmed by the owner on 16 Dec 2026, after the independent review) and means "no evidence for a switch". The
log-likelihood port has a thin margin on near-singular covariances (the reviewer saw 7.1e-10 against the
1e-9 bar).

For the **multi-target tracker** (`radarbench.Tracker`): it stays beta; its boxes are as in section 10, plus
the untested runaway question above.

Reproduce (data under `RADARBENCH_DATA_DIR`; FilterPy for the live checks):
`radarbench.validation.filters_ports` (`lockstep(seed)`, `ours_vs_filterpy`),
`radarbench.validation.filters_theory` (`kalata_check`, `kf_consistency`, `radar_consistency`,
`imm_switching`), `radarbench.validation.filters_real` (`collect`, `score`, `decide_both`,
`real_lockstep`, `self_sensitivity`); `benchmarks/filters_filterpy_golden.py` writes the golden file.
