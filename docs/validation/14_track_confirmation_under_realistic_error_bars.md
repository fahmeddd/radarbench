# 14. Track confirmation under realistic error bars

## Why this test

A tracker cannot tell, from one detection, whether it comes from a real object or from noise, clutter or a
sidelobe. So it starts a *tentative* track from every detection that no existing track explains, and keeps
it hidden. Only when the tentative track has shown that it *persists*, i.e. that new detections keep landing
where it predicted, is it **confirmed** and reported. That waiting is **confirmation**. The classic rule is
**M-of-N**: report a track once it has M hits in its first N frames (RadarBench's TI settings use 5 of 6).
A false alarm rarely lands inside the same small window several frames running, so it dies before it is
reported, while a real object keeps feeding its track.

The catch is the word *small*. Each track only accepts detections inside its **gate**, a window sized by the
detections' error bars. Section 13 made those error bars honest, and on real objects that made them tens to
hundreds of times larger. A larger gate catches more of an object's own scattered detections (coverage went
up), but it also catches more unrelated echoes, so a chance run of 5 hits in 6 frames became much more likely.
The M-of-N numbers were chosen when the gates were tiny. Since then both trackers confirm about twice as many
tracks away from every labelled object on the TI recordings (section 13).

A rule that counts hits treats a hit as a hit, whatever the gate size. A **track score** does not: it adds up,
hit by hit, how much better "a real object" explains each detection than "a chance echo" does, and a hit in a
huge gate is weak evidence. That is the idea this section tests.

## The bar (set 21 December 2026, 15:21 CST, committed before any candidate was run or any score of this study computed)

Machine-readable copy: `tests/evidence/track_confirmation/bar.json`; scoring: `radarbench.validation.confirmation_retune`.

* **Trackers.** Today's RadarBench tracker (TI noise settings plus `raw_adc_awr1843.ROBUST_TRACKER`, guard on;
  section 13's gated table) and today's GNN (`tracking_scores.gnn_factory("ti")`). **The GNN's default stays
  the verified Stone Soup port, bit for bit**: any GNN change is opt-in and only reported. No tracker or option
  may use labels, classes or truth.
* **Data.** TI AWR1843 with the camera truth of *every* labelled object, today's chain with spread grouping.
  Split as in sections 12 and 13: tuning (6 recordings: diagnosis and all iterations), held-out (7: the
  decision, scored once after freezing), exam (7: scored once afterwards). **None is fresh**: section 13
  already scored both trackers on the held-out set. CARRADA held-out as a no-harm guard. RadarScenes is not
  used (only two sequences on disk and slow on the shared cores).
* **Metrics.** Coverage per class; **off-object tracks per frame** (more than 2 m from every labelled object)
  split into *static* (radial speed under 0.3 m/s) or *moving*, and *short-lived* (reported for less than 1 s
  in all) or *persistent*; duplicates per object (extra tracks on an object that has one); GOSPA; velocity
  against the truth, radial (median |error| and bias) and 2-D; time to confirm (frames from the detector first
  seeing an object to a confirmed track on it).
* **Static scenery is real.** Only the people, cyclists and cars are labelled. A static, persistent track 30 m
  away is most likely a parked car or a pole, so it is reported, never counted as a false track; a drop of more
  than 30 % in those is flagged as a possible loss of real scenery.
* **Pass (held-out, RadarBench's tracker, against today's defaults on identical detections):** off-object
  *moving short-lived* tracks per frame down by at least 40 % (P1) and duplicates per object down by at least
  40 % (P2), with coverage per class not below today's minus 0.02 (G1), median time to confirm per class at
  most 2 frames later (G2), radial and 2-D velocity errors not worse beyond interval overlap (G3), GOSPA at
  most 1.05 x today's (G4), and on CARRADA held-out coverage per class at most 0.02 lower, false tracks at most
  1.10 x and velocity bias at most 0.05 m/s worse (G5).
* **Process.** A cause table on tuning; at most 3 iterations on tuning, stopping at the first that passes there;
  the candidate's code and settings committed before held-out scoring. If it passes it becomes the RadarBench
  tracker's default (old rule kept as an option); if it fails it stays opt-in.

## Diagnosis: where today's off-object tracks come from (tuning recordings only)

Six tuning recordings, 5,368 labelled frames, today's defaults. Each off-object track-frame is put in one of
the four groups, then described: how far from the radar, whether it sits 2-5 m from a labelled object at that
object's Doppler (a part or ghost of it), whether another confirmed track is within 3 m at the same Doppler,
whether its range slope over its life disagrees with its mean Doppler by more than 0.5 m/s, how long it
lived and its track score when it was confirmed.

| RadarBench's tracker | per frame | within 1 m of the radar | at the range edge (≥ 27.5 m) | part of a labelled object | beside another track | range slope ≠ Doppler | median life, frames | median score at confirmation |
|---|---|---|---|---|---|---|---|---|
| moving, short-lived | 0.58 | 50 % | 15 % | 7 % | 14 % | 44 % | 8 | −5.0 |
| moving, persistent | 0.18 | 11 % | 10 % | 9 % | 0 % | 3 % | 108 | 32.5 |
| static, short-lived | 0.91 | 68 % | 25 % | 7 % | 8 % | 24 % | 14 | −2.3 |
| static, persistent | 0.65 | 15 % | 63 % | 8 % | 0 % | 3 % | 65 | 27.2 |

(The points within 1 m of the radar and at the range edge most likely share one cause, receiver noise: [section 16](16_false_points_at_0_m.md#16-false-points-at-0-m-and-how-to-remove-them).)

| GNN (default) | per frame | within 1 m of the radar | at the range edge | beside another track | median life, frames |
|---|---|---|---|---|---|
| moving, short-lived | 0.42 | 40 % | 27 % | 45 % | 15 |
| moving, persistent | 1.60 | 69 % | 16 % | 71 % | 129 |
| static, short-lived | 0.74 | 18 % | 53 % | 33 % | 19 |
| static, persistent | 5.15 | 51 % | 39 % | 57 % | 132 |

What this says:

1. **On these recordings, most short-lived junk sits at the radar itself.** 3.5 detections per frame (after
   grouping) come out of the chain in the first range bin, within about 1 cm of 0 m: 3.49 on tuning, 3.19 on
   held-out, 3.81 on the exam. The cause is
   a near-zero-frequency level that changes from chirp to chirp, separately in each receiver, as slow (1/f-type)
   receiver noise would. A constant offset is ruled out. Leakage is not supported as the main cause, but not
   excluded without a transmitter-off recording.
   Measured on 60 tuning frames: this energy is coherent between the two transmitters in the same receiver (0.72)
   and independent between receivers (0.22, where chance gives about 0.19). Removing the frame-average offset leaves
   5.50 points per frame in the first bin (before grouping); removing each chirp's own mean leaves 0.37. "Most"
   holds on tuning only: on held-out 24 % of the moving and 34 % of the static short-lived tracks sit within 1 m of the radar. A track
   started there is degenerate: at zero range a few centimetres of position error is any bearing at all, so
   every gate is huge and every hit is weak evidence. Its track score shows it: −5 and −2 at confirmation,
   against 25 to 49 (10th to 90th percentile) for the tracks on labelled objects. M-of-N cannot tell.
2. **"Static, so plausibly real scenery" (section 13's reading) is only partly right.** For the GNN, half of the static
   persistent tracks and two thirds of the moving persistent ones are these near-zero-range points, within 1 m of the radar; for
   RadarBench's tracker, 63 % of the static persistent ones sit at the last range bin (28.3 m). Those are most likely
   the same receiver noise, not distant scenery: the FFT is circular, so the last bin is also the neighbour of bin 0 ([section 16](16_false_points_at_0_m.md#16-false-points-at-0-m-and-how-to-remove-them)).
   Both are reported, not counted against the bar.
3. **Most duplicates look like limbs, not halves of a car.** 1,662 object-frames had an extra track on the object; 30 % of
   these are a real neighbour (another labelled object), but the rest sit a median 0.56 m from the object's main
   track, 19 dB weaker, with a radial velocity 1.9 m/s different, as swinging arms and legs would give (micro-Doppler).
   That is an inference from distance, strength and Doppler: the labels do not mark limbs.
   The merging rule asks for the same radial velocity (within 1 m/s), so it never joined 83 % of them.

## Iterations (tuning only)

**Iteration 1** answered both causes with principled rules, using textbook constants and nothing fitted ($\alpha$ and
$\beta$ below are design inputs, not measured error rates):

* **Wald's sequential test on the existing track score** (docs/tracking.md, section 8): confirm a tentative
  track only once, besides its 5 hits in 6 frames, its score has reached $\ln\frac{1-\beta}{\alpha} = 13.7$
  ($\alpha = 10^{-6}$, $\beta = 0.1$), and drop it as soon as the score falls below $\ln\frac{\beta}{1-\alpha} = -2.3$.
  (`confirm_score=13.7, delete_score=-2.3`.)
* **Weak parts**: a tentative track within 1 m of a confirmed one whose echo is at least 6 dB weaker is taken
  for a part of that object, whatever its Doppler (`part_range=1.0, part_db=6.0`; 6 dB is the sidelobe rule's value).

On tuning it passed every check: moving short-lived off-object tracks 0.584 → 0.195 per frame (−67 %),
duplicates 0.212 → 0.055 per object (−74 %), coverage per class within +0.004, time to confirm unchanged,
velocity slightly better, GOSPA 3.92 → 3.03; CARRADA tuning unchanged. The iterations stopped there, as the
bar says, and the candidate was frozen (commit 42eef3d, `tests/evidence/track_confirmation/frozen.json`) before any
held-out score.

## Results: held-out recordings (the decision) and exam

Seven held-out recordings (4,700 labelled frames, 135 object passes), scored once; the exam (7 recordings,
5,550 frames, 125 passes) once afterwards. 95 % intervals: one-second blocks for per-frame rates, object
passes otherwise.

| held-out, RadarBench's tracker | today's defaults | frozen candidate | change | bar |
|---|---|---|---|---|
| **off-object, moving, short-lived** (P1) | 1.50 [1.34, 1.67] | 1.05 [0.88, 1.22] | **−30 %** | −40 %: **failed** |
| **duplicates per object** (P2) | 0.333 [0.214, 0.507] | 0.191 [0.109, 0.310] | **−43 %** | −40 %: passed |
| off-object, moving, persistent | 0.78 [0.66, 0.89] | 0.81 [0.70, 0.93] | +4 % | reported |
| off-object, static, short-lived | 1.45 [1.32, 1.59] | 1.15 [1.01, 1.28] | −21 % | reported |
| off-object, static, persistent | 1.32 [1.19, 1.44] | 1.45 [1.33, 1.58] | +11 % | reported |
| all off-object | 5.05 [4.72, 5.37] | 4.46 [4.16, 4.77] | −12 % | |
| coverage: people / cyclists / cars | 0.980 / 0.803 / 0.580 | 0.980 / 0.796 / 0.579 | | ≥ −0.02: passed |
| duplicates per car | 1.03 [0.81, 1.22] | 0.68 [0.52, 0.82] | −34 % | |
| time to confirm, median (people / cyclists / cars) | 0 / 0 / 1 frames | 0 / 0 / 1 frames | | ≤ +2: passed |
| radial velocity, median \|error\| | 0.325 [0.251, 0.492] m/s | 0.303 [0.240, 0.450] m/s | | overlap: passed |
| radial velocity, bias | −0.006 [−0.052, 0.030] m/s | +0.004 [−0.035, 0.048] m/s | | |
| 2-D velocity, median error | 0.612 [0.515, 0.843] m/s | 0.604 [0.507, 0.827] m/s | | overlap: passed |
| GOSPA | 7.36 [6.99, 7.73] | 6.52 [6.18, 6.85] | −11 % | ≤ 1.05x: passed |
| CARRADA held-out: coverage ped / cyc / car, false per frame | 0.661 / 0.863 / 0.908, 0.119 | 0.661 / 0.863 / 0.908, 0.118 | | passed |

| exam (scored once, after the decision) | today's defaults | frozen candidate | change |
|---|---|---|---|
| off-object, moving, short-lived (P1) | 1.30 [1.14, 1.49] | 0.77 [0.62, 0.93] | −41 % (would pass; −39 %, a miss, with the [corrected antenna order](18_left_and_right.md#sections-13-to-16)) |
| duplicates per object (P2) | 0.233 [0.155, 0.320] | 0.162 [0.100, 0.234] | −30 % (would fail) |
| off-object, static, persistent | 1.09 [0.96, 1.22] | 1.37 [1.25, 1.51] | +27 % |
| coverage: people / cyclists / cars | 0.787 / 0.968 / 0.731 | 0.798 / 0.975 / 0.735 | |
| radial velocity \|error\| / 2-D error | 0.406 / 0.774 m/s | 0.396 / 0.764 m/s | |
| GOSPA | 5.58 | 4.82 | −14 % |

**Decision: failed.** On held-out every check passed except P1: the moving short-lived tracks fell by 30 %, not
40 %. The options stay **opt-in**; RadarBench's tracker keeps its defaults (`Tracker()` and
`raw_adc_awr1843.ROBUST_TRACKER` unchanged), and so does the GNN. The exam shows the same picture the other way
round (P1 −41 %, P2 −30 %; with the corrected antenna order P1 is −39 %, a miss, and [rounding decides which](18_left_and_right.md#sections-13-to-16)). The coverage, time-to-confirm and velocity checks passed, but they could not see a
real cost of the weak-part rule, described next. One recording did lose coverage even by the bar's own measure:
the short car recording cm1s000 fell from 0.653 to 0.587 (88 frames, too few to move the pooled figure).

## What the bar could not see: the weak-part rule removes real people

Two people can walk 0.8 m apart, and a person can stand 0.7 m from a car. If one echo is 6 dB weaker, the
weak-part rule takes that person for a limb of the other and removes their track. The bar's metrics missed this for
two reasons. An object counts as *covered* if **any** track is near it, so the neighbour's track covers both. And a
second track near an object counts as a *duplicate*, even when it is the neighbour's own, so removing a real
person's track improved the duplicate score.

**In simulation** (share of frames in which the weaker object has a track of its own; 8 runs each):

| scene | RadarBench today | frozen candidate | GNN today | GNN with the options |
|---|---|---|---|---|
| walker overtakes 0.8 m aside, 1.5 m/s faster, echo 3 dB weaker | 100 % | 100 % | 100 % | 100 % |
| the same, 8 or 15 dB weaker | 100 % | **73 %** | 100 % | 100 % |
| person passing 0.7 m from a car track, 1.5 m/s apart, 10 or 20 dB weaker | 100 % | **66 %** | 100 % | 100 % |
| side by side 0.8 m apart at the same speed, 20 dB weaker | 1 % (already merged) | 0 % | 100 % | **62 %** |

**On the TI recordings**, tracks and labelled objects paired one to one (a track may serve one object only, within
1.5 m), over the object-frames with another labelled object less than 1 m away:

| own track / object-frames | today | score test alone | weak-part rule alone | both (frozen) |
|---|---|---|---|---|
| RadarBench, tuning | 434 / 516 | 433 / 516 | **283 / 516** | 279 / 516 |
| RadarBench, held-out | 27 / 54 | 27 / 54 | 27 / 54 | 27 / 54 |
| RadarBench, exam | 11 / 40 | 12 / 40 | 12 / 40 | 12 / 40 |
| GNN, tuning | 470 / 516 | 470 / 516 | **344 / 516** | 344 / 516 |
| GNN, held-out | 34 / 54 | 34 / 54 | 33 / 54 | 33 / 54 |
| GNN, exam | 31 / 40 | 31 / 40 | 31 / 40 | 31 / 40 |

Nearly all of the loss is in one recording of people walking together (mlms003: 431 → 281 of 512). Held-out and
exam hold too few such frames to confirm or rule out the loss. A caveat: some of the lost second tracks may have
been limb echoes that happened to lie near the neighbour (in one pair of people there, the second track kept
being restarted under a new number and was about 18 dB weaker), so the 151 lost object-frames are an upper estimate
of real people lost. By the same argument, part of the −43 % in duplicates may be real neighbours removed.

**The two rules did different jobs.** The score test alone gives nearly all of the P1 gain, without this loss; the
weak-part rule alone gives the P2 gain, with it:

| held-out | today | score test alone | weak-part rule alone | both (frozen) |
|---|---|---|---|---|
| off-object, moving, short-lived, per frame | 1.503 | 1.074 (−29 %) | 1.453 | 1.046 |
| duplicates per object | 0.333 | 0.346 | 0.188 | 0.191 |

These checks were made after the scoring and are not part of the bar; the recorded results above are unchanged
(`tests/evidence/track_confirmation/close_pairs.json`, `confirmation_retune.close_pairs`).

**Without angle the weak-part rule does nothing.** As first scored it compared range alone there, so it could
delete an object many metres away across the beam (simulated: a pedestrian 15 m from a car at the same range lost
their track in every frame). It is now skipped for tracks without angle, in both trackers.

## Sensitivity check: do the scores depend on rounding?

A tracker makes yes/no choices (which track takes this detection? is it inside the gate?), so a change far below any
measurement error can tip one choice and send a track down another path. To see how much that matters here, a random
±0.00002° was added to every detection's angle before grouping, with five random seeds, and the held-out recordings
were run again with today's defaults and with the frozen candidate. This is a check on the scoring above, not a new
scoring; the recorded numbers and the decision stand.

| held-out | recorded | range over the 5 jittered runs | bar |
|---|---|---|---|
| P1, moving short-lived per frame: today | 1.503 | 1.474 to 1.513 | |
| P1: frozen candidate | 1.046 | 1.036 to 1.047 | |
| **P1 change** | **−30.4 %** | **−29.3 % to −31.1 %** | −40 %: fails in all 5 |
| P2, duplicates per object: today | 0.333 | 0.334 to 0.337 | |
| P2: frozen candidate | 0.191 | 0.190 to 0.191 | |
| **P2 change** | **−42.8 %** | **−42.9 % to −43.6 %** | −40 %: passes in all 5 |
| radial velocity bias: today / candidate | −0.006 / +0.004 m/s | −0.006 to −0.004 / +0.004 m/s | |
| 2-D velocity error: today / candidate | 0.612 / 0.604 m/s | 0.612 to 0.615 / 0.604 m/s | |

**The pass/fail outcomes are robust to it**: all five runs fail P1 and pass every other TI check. Single recordings
move more: the P1 change of mlms001 ranges from −25 % to −32 % and that of mlms000 from −28 % to −35 %, so do not
read a few points' difference in one recording as real. Two limits. The jitter tests rounding only; the wider
uncertainty from having just seven recordings is in the intervals above. The exam's P1 change (−41 %) is within about
one point of the bar. Jittered later, [it does flip](18_left_and_right.md#sections-13-to-16): −39 % to −42 %, on both sides of the limit.

All runs: `tests/evidence/track_confirmation/sensitivity.json`.

## Why P1 fell short, and the GNN

On held-out only a quarter of the moving short-lived tracks sit within 1 m of the radar (half on tuning); the
group's median range is 12 m, where the score test has less to say. The candidate removes most of the near-radar
ones (24 % → 5 % of the group). The remaining ones are either clutter that
looks like a real mover for under a second or real but unlabelled movers; this study cannot tell them apart.

**The GNN, opt-in layer (reported, not part of the rule).** `GNNTracker(confirm_score=13.7, delete_score=-2.3,
part_range=1.0)`: held-out duplicates 0.589 → 0.456 per object, moving short-lived off-object tracks 1.56 → 1.40
per frame (−10 %), coverage by the bar's any-track measure unchanged (0.956; see the loss of close
neighbours above), velocity unchanged; exam −32 % duplicates, −10 % moving
short-lived. On held-out about a third of the GNN's persistent off-object tracks are at the radar itself (half or
more on tuning); they get a hit almost every frame and so pass any persistence test.

**The GNN's port claim is untouched.** The three options default to `None`; with them off, `GNNTracker` runs the
same code as before (the option branches are skipped). The tests that hold the claim pass unchanged: the golden
Stone Soup 1.9.1 output (`tests/evidence/gnn_port/golden.json`, recorded before this change), and the frame-by-frame
lockstep against real Stone Soup 1.9.1 on a CARRADA sequence and a TI recording (`tests/test_validation_tracking_gnn.py`).

All numbers: `tests/evidence/track_confirmation/results.json`; harness `radarbench.validation.confirmation_retune`
(`detections`, `truth`, `run`, `records`, `pooled`, `passes`). Evidence test:
`tests/test_validation_confirmation_retune.py`; simulation tests `tests/test_tracking_confirmation.py`.

## Failures, honestly

- **The bar was missed** (P1 −30 % against −40 % on held-out). No second attempt was made on held-out: the
  iteration rule allowed changes on tuning only, and the candidate had passed there.
- **No fresh data.** All three TI sets had been scored before (section 13); the exam is a seen set.
- **Time to confirm says little here**: the median is 0 frames almost everywhere, because most object passes
  begin when an object comes back into the camera's labels while its track is still alive. A first-appearance
  time would be more telling; it was not in the bar.
- **More persistent static tracks** with the candidate (+11 % held-out, +27 % exam). Part of the rise is the
  near-zero-range points (held-out 0.09 → 0.27 per frame within 1 m); the reason was not traced.
- **The weak-part rule removes real people beside a stronger echo**, and the bar's coverage could not see it (above).
- **$\alpha$ and $\beta$ are design inputs, not measured error rates.** Nothing here shows that one false track in
  a million is confirmed or one real track in ten is dropped; that would need the density below to be right.
- **The score's scale rests on `clutter_density` (1e-3) and `pd` (0.9)**, left at their defaults. They are not the
  TI radar's true values (about 9 detections per frame over the measurement space suggests a density several times
  higher), so 13.7 is a textbook threshold on a score whose zero point is only roughly right.
- **The near-zero-range points themselves are not removed.** 3.2 to 3.8 detections per frame reach both trackers;
  removing each chirp's mean, or a minimum-range cut, in the processing chain would remove most of them at the source. That is a change to the chain,
  outside this study; [section 16](16_false_points_at_0_m.md#16-false-points-at-0-m-and-how-to-remove-them) tests it.
- **The range-edge tracks** (last range bin, 28.3 m) are counted as scenery here. [section 16](16_false_points_at_0_m.md#16-false-points-at-0-m-and-how-to-remove-them) shows that the default
  chain's points in that bin carry the signature of the noise at 0 m, not of an echo, so most of these tracks are probably false.
- **CARRADA is no test of the score rule**: its detections have small fixed error bars, so the score almost always passes
  (false tracks 0.119 → 0.118 per frame, GOSPA 1.003 → 1.002, coverage unchanged). It is no test of the weak-part
  rule either: its tracks have no angle, so the rule is off, and turning it on changes none of its scores.
- **RadarScenes was not run** (two sequences on disk, slow on the shared cores).
