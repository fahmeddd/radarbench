# 10. Tracking on CARRADA, TI AWR1843 and RadarScenes

## Why this test

Sections 6 and 7 left the tracker with two problems: cars got about two tracks each, and there
were 0.3–2.6 tracks on nothing per frame. Three optional tracker features target them (see
[tracking, section 11c](../tracking.md#11c-parts-ghosts-and-spurs)), all **off by default**:
merging tracks that move together as one rigid object (`merge_range`), not starting tracks from
echoes much weaker than another at the same Doppler (sidelobe blanking, `sidelobe_db`), and a
range-rate test (`range_rate_check`). Settings (merging within 5 m and 1 m/s, blanking 6 dB
weaker, 5-of-6 confirmation, grouping with `uncertainty="spread"`;
`carrada.ROBUST_TRACKING`) were chosen on three CARRADA sequences and then applied unchanged to
everything else.

## What we count

- **Visible**: the detector saw the object in that frame (at least one detection inside its
  box, or for the TI data within 1.5 m and 10° of the camera's position). A tracker cannot
  follow what the detector never reports, so coverage is scored over visible frames.
- **Tracked (coverage)**: the share of visible frames with a confirmed track on the object.
- **Tracks per object**: how many tracks sit on it, over the frames where it has at least one.
- **False track** (CARRADA): a confirmed track on no labelled box, faster than 0.84 m/s (slower
  ones sit on the unlabelled static scene), counted only in frames where every object in view is
  labelled. It is an upper bound: some follow real but unlabelled echoes (ghosts, sidelobes).
- **False track** (RadarScenes): a confirmed track not within 2 m and 2 m/s of any labelled
  object and not within 1 m of a point labelled static.

## Results: CARRADA (range and Doppler only)

New settings vs the old tracker (in brackets); velocity is against the boxes' Doppler, which
was made partly with the radar, so it is a consistency check, not independent truth.

| sequence | class, visible frames: tracked, tracks per object, velocity error | false tracks per frame, old → new |
|---|---|---|
| 2019-09-16-12-52-12 *(tuning)* | car 280: 91 % (94), 1.03 (2.18), +0.32 m/s | 0.63 → 0.04 |
| 2019-09-16-12-55-51 | car 259: 92 % (95), 1.05 (2.12), +0.00 m/s | 0.61 → 0.06 |
| 2019-09-16-13-11-12 *(tuning)* | car 212: 90 % (94), 1.03 (1.56), −0.20 m/s | 2.63 → 0.07 |
| 2020-02-28-12-16-05 *(tuning)* | pedestrian 335: 96 % (98), 1.00 (1.08); cyclist 441: 96 % (98), 1.00 (1.16) | 0.22 → 0.15 |
| 2020-02-28-12-17-57 | pedestrian 208: **67 %** (86), 1.00 (1.03); cyclist 169: 91 % (85), 1.00 (1.22) | 0.21 → 0.16 |
| 2020-02-28-13-08-51 | pedestrian 111: **64 %** (73), 1.00 (1.10); car 53: 91 % (94), 1.00 (1.24) | 0.31 → 0.10 |
| 2020-02-28-13-11-45 | cyclist 58: 81 % (88), 1.00 (1.02); car 70: 84 % (89), 1.00 (2.05) | 0.27 → 0.04 |
| 2020-02-28-13-14-35 | cyclist 35: **71 %** (77), 1.00 (1.00); car 87: 94 % (100), 1.17 (1.63) | 0.27 → 0.17 |

Counting only the five held-out sequences (the three marked *tuning* chose the settings, so
their numbers flatter them): tracks on nothing **0.04–0.17 per frame** (old tracker
0.21–0.61); on the one held-out car-only sequence 0.61 → 0.06.

## Results: TI AWR1843 (range, Doppler and angle; camera truth)

Same settings, held out. Velocity is against the camera's range rate (independent truth).

| recording | tracked (visible frames) | tracks per object | track velocity error | sign right | chance |
|---|---|---|---|---|---|
| pedestrian (`pms1000`) | 99 % | 1.06 | −0.02 m/s | 95 % | 14 % |
| cyclist (`bms1000`) | 96 % | 1.08 | +0.05 m/s | 97 % | 0.1 % |
| car (`cms1000`) | **30 %** | 1.04 | (7 moving frames) | | 12 % |

These are after the December 2026 range-uncertainty fix (see the [changelog](https://github.com/fahmeddd/radarbench/blob/main/CHANGELOG.md)).
Before it, with a workaround that discarded the bad values, the same settings gave 99.6 %, 96.6 %
and **56 %** tracked. The car lost most: it is 4–5 m long and its strongest echo jumps between
front, wheels and rear by more than its honest per-echo range error allows.

## Results: RadarScenes (four car radars, hand-labelled road users)

Held out entirely. Three sequences; moving detections only (ego-motion compensated by the
dataset), tracked in each radar's own frame.

| | old tracker | new settings |
|---|---|---|
| tracks on nothing, per scan | 1.8–2.3 | 0.33–0.66 |
| track ids per object over its lifetime | 6.2–11.6 | 2.9–4.6 |
| cars: tracks per object / tracked | 1.9–2.2 / 81–88 % | 1.05–1.10 / **67–81 %** |
| buses, trucks: tracks per object / tracked | 3.2–4.1 / 79–90 % | **1.6–1.9** / 64–78 % |
| pedestrians: tracked | 57–85 % | **23 % (65 scans) – 61 %** |
| two-wheelers: tracked | 80–93 % | 63–80 % |
| radial velocity vs the labelled objects' Doppler | within 0.03 m/s | within 0.04 m/s, sign right 99–100 % |

## Cross-check against Stone Soup, with GOSPA and chance levels

A tracker's score means little alone. So the tracker was compared with three others on **exactly
the same detections** (computed once and reused for each, so any difference comes from the tracker,
not the detector):

- **old**: RadarBench's tracker with its earlier settings (3-of-5 confirmation, no merging or blanking);
- **robust**: the current settings (`carrada.ROBUST_TRACKING`, `raw_adc_awr1843.ROBUST_TRACKER`);
- **Stone Soup GNN / JPDA**: Stone Soup, an open-source tracking framework (Dstl, MIT licence;
  https://github.com/dstl/Stone-Soup), through the optional backend
  `radarbench.tracking_stonesoup` (see [tracking, section 11d](../tracking.md#11d-optional-stone-soup-backend)).
  GNN (global nearest neighbour) gives each detection to at most one track; JPDA (joint probabilistic
  data association) lets each track blend all detections that could be its own. Both confirm a track
  after 5 updates.

New terms used in the tables:

- **Coverage**: the share of frames where the detector saw the object *and* a confirmed track was on it.
- **Chance**: the coverage the same tracks would score against the truth of another moment. It is what
  tracks unrelated to the object would get by luck, so real coverage must sit well above it. The shift
  and what is counted differ by dataset, to suit each one's labels:
    - CARRADA: each labelled frame's tracks against the boxes of the labelled frame half the sequence
      away, counting only the boxes the detector saw in that frame (like coverage, which counts only
      boxes the detector saw);
    - TI AWR1843: against the camera position 210 label frames (7 s) later (at most half the recording),
      over the frames where the detector saw the real object;
    - RadarScenes: against the moving labelled objects of the same radar's scan 200 scans later (an
      object is only scored when it has moving detections, so every scored object was seen).
- **GOSPA** (generalised optimal sub-pattern assignment): one number per frame, then averaged.
  It adds up how far each track sits from the object it is paired with, plus a fixed penalty for each
  missed object and for each false track. Lower is better; 0 means every object has exactly one track
  right on it. Settings: p = 1 (distances are added, not squared), alpha = 2, and a cut-off c of 2
  (CARRADA, in range metres and m/s, since it has no angle), 2 m (TI AWR1843) and 3 m (RadarScenes).
  A pair further apart than c counts as one miss plus one false track; each miss or false track costs
  c / 2. RadarBench's `radarbench.tracking.gospa` matches Stone Soup's `GOSPAMetric` to rounding error
  on 300 random cases each for p = 1 and p = 2 (`tests/test_tracking_stonesoup.py`).
- **95 % intervals** (in square brackets) come from a cluster bootstrap
  (`validation.tracking_scores.bootstrap_ratio`, 2000 resamples): the data are resampled
  in whole independent units, not single frames, since neighbouring frames are nearly copies of each
  other. For coverage and tracks per object a unit is one continuous pass of one object (on RadarScenes
  one labelled object); for false tracks and GOSPA it is a 2-second block of time; on the TI recordings
  (one object each) it is a 1-second block. CARRADA has only 2-6 passes per class, so its intervals
  are wide.
- **False/frame** (CARRADA): as defined above (complete frames only, tracks slower than 0.84 m/s left out).

Settings were chosen only on CARRADA 2019-09-16-12-52-12, 2019-09-16-13-11-12 and 2020-02-28-12-16-05
and RadarScenes sequence_1. Everything else is held out.

Rows marked † come from an exploratory script, not in the repo; every other number is reproduced by
the functions in `validation.tracking_scores` (see "Reproduce" at the end of this section).

**CARRADA, tuning (3 sequences pooled)**

| tracker | coverage ped / cyc / car (chance) | tracks per object ped / cyc / car | false/frame | GOSPA |
|---|---|---|---|---|
| old | .98 / .98 / .94 (.01 / .00 / .09) | 1.08 / 1.16 / 1.91 | 0.85 | 2.12 |
| robust (current) | .96 / .96 / .91 (.01 / .00 / .04) | 1.00 / 1.00 / 1.03 | 0.10 [.04, .17] | **1.00** [.85, 1.15] |
| Stone Soup GNN | .98 / .98 / .93 (.01 / .00 / .11) | 1.00 / 1.00 / 1.76 | 1.06 | 2.19 |
| Stone Soup JPDA † | .98 / .98 / .93 | 1.00 / 1.00 / 1.74 | 0.96 | 2.08 |

RadarBench's tracker with Stone Soup's confirmation rule (5 hits in any window) scored GOSPA 1.01 and
0.115 false tracks per frame (†), so the robust settings stayed.

**CARRADA, held out (5 sequences pooled)**

| tracker | coverage ped / cyc / car (chance) | tracks per object ped / cyc / car | false/frame | GOSPA |
|---|---|---|---|---|
| old | .81 / .84 / .95 (.16 / .15 / .02) | 1.05 / 1.15 / 1.92 | 0.33 | 1.56 |
| **robust (current)** | **.66 / .86 / .91** (.19 / .12 / .00) | 1.00 / 1.00 / 1.06 | **0.119** [.075, .166] | **1.00** [.89, 1.12] |
| Stone Soup GNN | .89 / .94 / .93 (.19 / .14 / .02) | 1.00 / 1.00 / 1.57 | 0.28 | 1.35 |
| RadarBench + Stone Soup confirmation † | .69 / .87 / .91 | 1.00 / 1.00 / 1.07 | 0.128 | 1.00 |

The held-out pedestrians' chance level is high (.19): tracks from half a sequence away often land on
their boxes too. Coverage (.66) is well above it, but by less than for any other class.

Track velocity against the boxes' Doppler (a consistency check, not independent truth, since the boxes
were drawn partly from the radar; `tracking_scores.carrada_scores`, median error with its 95 % interval
by object pass, boxes faster than 0.5 m/s), robust settings:

| data | pedestrian | cyclist | car | sign right |
|---|---|---|---|---|
| tuning | +0.02 [−0.18, 0.12] m/s | −0.00 [−0.18, 0.04] | +0.21 [−0.19, 0.29] | 99.3–100 % |
| held out | +0.11 [0.03, 0.16] m/s (223 frames) | +0.09 [−0.15, 0.18] (234) | +0.01 [−0.20, 0.16] (442) | 99.1–99.6 % |

**TI AWR1843, all held out, camera truth (independent)**

| recording | tracker | coverage [95 %] (chance) | tracks per object | GOSPA\* | velocity error / sign right (camera) |
|---|---|---|---|---|---|
| pedestrian | robust | .987 [.96, 1.0] (.30) | 1.06 | 1.60 | −0.02 m/s / 95 % |
| pedestrian | old | .81 (.25) | 1.35 | 5.97 | −0.02 m/s / 95 % |
| pedestrian | Stone Soup GNN | .61 (.12) | 1.08 | 5.23 | −0.03 m/s / 97 % |
| pedestrian | Stone Soup JPDA † | .61 | 1.07 | 3.83 | −0.03 m/s / 97 % |
| cyclist | robust | .958 [.92, .99] (.004) | 1.08 | 2.15 | +0.05 m/s / 97 % |
| cyclist | old | .36 (.01) | 1.23 | 6.41 | −0.20 m/s / 99 % |
| cyclist | Stone Soup GNN | .34 (.01) | 1.13 | 5.80 | +0.08 m/s / 97 % |
| cyclist | Stone Soup JPDA † | .34 | 1.11 | 4.65 | +0.08 m/s / 97 % |
| car | robust | **.30** [.21, .40] (.14) | 1.04 | 1.98 | −0.45 m/s (only 7 moving frames) |
| car | old | .43 (.24) | 1.18 | 6.39 | sign right 54 % |
| car | Stone Soup GNN | .05 (.04) | 1.00 | 5.39 | — |

\*Only one object is labelled per TI recording, so tracks on other real things in the scene count as
false. Use these GOSPA numbers to compare trackers, not as a false-track rate.

Velocity against the camera with a 95 % interval (`tracking_scores.ti_scores`, `velocity_error_ci`, 1-s
blocks), robust settings: pedestrian −0.02 [−0.13, 0.09] m/s over 519 moving frames, cyclist +0.05
[−0.13, 0.23] m/s over 501. The car moves radially in only 7 labelled frames, too few to score.

**RadarScenes, robust tracker (labels made with the radar's help)**

| data | car coverage [95 %] (chance) | other classes coverage | tracks per car | velocity | false/scan | GOSPA |
|---|---|---|---|---|---|---|
| tuning, sequence_1 | .81 [.57, .91] (.03) | — | 1.05 | sign right 99.9 % | 0.33 [.22, .47] | 1.76 [1.19, 2.43] |
| held out, sequences 10 + 100 | .68 [.65, .72] (.03) | pedestrian .61, pedestrian group .72, two-wheeler .67 | 1.09 | median 0.003 m/s, sign right 99.9 % | 0.62 [.56, .68] | 3.68 [3.38, 3.98] |

Velocity against the labelled points' median Doppler (`velocity_error_ci`, interval by labelled object):
held-out cars +0.003 [0.000, 0.010] m/s, pedestrians +0.02 [0.00, 0.03] m/s, every class within 0.04 m/s.
Large vehicles get 1.59 tracks each (held out). The old tracker on sequence_1: 1.76 false tracks per
scan, GOSPA 4.93, 2.2 tracks per car. Stone Soup was not finished on RadarScenes: it ran for over 30
CPU-minutes on sequence_1 and was stopped.

**What this shows.** On the same detections the current tracker has the lowest GOSPA wherever the
trackers were compared: CARRADA held-out 1.00 vs Stone Soup GNN 1.35 and the old tracker 1.56 (tied with
RadarBench + Stone Soup confirmation, 1.00); JPDA was compared on the tuning sequences and the TI
recordings only, and Stone Soup not at all on RadarScenes. It also keeps about one track per object.
Its weakness is coverage, not track quality. Plain Stone Soup GNN covers people better on CARRADA
held-out (pedestrians .89 vs .66). That hints that RadarBench's own sidelobe blanking, merging or
birth-exclusion rules cost people coverage; it was seen on held-out data, so it was reported and not
acted on (acting on it would be tuning on the test data).

## Why coverage is lost

Diagnosed on the tuning sequence (RadarScenes sequence_1) only, with an exploratory script (†, not in
the repo). Of the object-scans missed after a track had once been confirmed:

- **422: the object had never had a track yet.** This is the confirmation delay: a new object needs 5
  hits before its track is reported, and objects stay in one radar's view for a median of only about
  36 scans.
- **265: the object's track had been deleted** and a new one was being confirmed.
- **211: a track was alive but off the object.**

Tried on the tuning sequences (also †), none of which moved coverage much (cars +0.5 to 1 point, at the
cost of more false tracks and a higher GOSPA): Stone Soup's any-window confirmation, coasting longer
before deleting a track, larger measurement noise. Score-based confirmation is now in the committed study
below.

Two more causes, found in December 2026 on the tuning data only (diagnosis scripts not in the repo; the
fixes and their effect are in the repo, next subsection):

- **On CARRADA, a young duplicate track took the detection** of an object's confirmed track. The second
  echo of an object starts a tentative track; its prediction is looser, so the one-to-one assignment can
  hand it the object's detection, and the confirmed track misses that frame although the detector saw the
  object. This was the most common reason a seen object's confirmed track went without a detection.
- **On RadarScenes, many false tracks were confirmed tracks coasting** (no detection that scan) with no
  labelled object nearby: tracks kept reporting for up to 3 scans after their object stopped giving
  moving detections. They were mostly well inside the radar's field of view, so it is not objects leaving
  the beam.

## Confirmation and reporting rules (December 2026)

**Why.** Coverage and false tracks move together: confirm sooner and you follow briefly seen objects
better, but you also report more tracks on nothing. So a new rule only helps if it gives more coverage
*at the same false-track rate* than plain M-of-N. The study
`benchmarks/tracking_confirmation_study.py` scores each rule on the tuning data only (CARRADA's three
tuning sequences, RadarScenes sequence_1), on the same detections, on top of the robust settings
(merging, blanking, grouping). Rules:

- **M-of-N** with several M and N: the reference curve.
- **Score-based confirmation**: also report a track once it has 2 hits and its log-likelihood-ratio score
  (section 8 of [tracking](../tracking.md#8-track-management-birth-confirmation-death)) reaches a threshold.
  The idea of the sequential probability ratio test: strong, consistent echoes earn their confirmation in
  2-3 frames, weak or erratic ones need more.
- **Clutter map**: the same score, but the false-alarm density in it is learned per cell of measurement
  space from the detections no confirmed track took (a track must show more where false alarms are common).
- **`confirmed_first`** and **`report_misses`**: the two fixes for the causes above (see
  [tracking, section 8](../tracking.md#8-track-management-birth-confirmation-death)).

Tuning data (no intervals: this table is for choosing):

| rule | CARRADA coverage ped / cyc / car | CARRADA false/frame | CARRADA GOSPA | RadarScenes coverage car / large / ped | RadarScenes false/scan | RadarScenes GOSPA |
|---|---|---|---|---|---|---|
| M-of-N 3/5 | .982 / .975 / .955 | 0.257 | 1.250 | .863 / .883 / .569 | 1.088 | 3.005 |
| M-of-N 4/5 | .979 / .971 / .935 | 0.123 | 1.026 | .836 / .808 / .400 | 0.529 | 2.092 |
| M-of-N 4/6 | .979 / .971 / .935 | 0.141 | 1.043 | .837 / .804 / .415 | 0.570 | 2.156 |
| **M-of-N 5/6 (robust, current)** | .964 / .961 / .907 | 0.102 | 1.002 | .810 / .708 / .231 | 0.331 | 1.757 |
| M-of-N 5/7 | .973 / .964 / .907 | 0.115 | 1.012 | .814 / .719 / .308 | 0.354 | 1.792 |
| M-of-N 6/7 | .955 / .955 / .850 | 0.098 | 0.988 | .784 / .644 / .200 | 0.218 | 1.583 |
| score ≥ 10, or 5/6 | .979 / .975 / .947 | 0.158 | 1.104 | .862 / .861 / .569 | 0.906 | 2.706 |
| score ≥ 14, or 5/6 | .979 / .973 / .937 | 0.122 | 1.024 | .853 / .847 / .446 | 0.681 | 2.335 |
| clutter map, score ≥ 10, or 5/6 | .979 / .971 / .923 | 0.120 | 1.022 | .844 / .801 / .523 | 0.537 | 2.075 |
| clutter map, score ≥ 14, or 5/6 | .964 / .968 / .915 | 0.110 | 1.011 | .827 / .769 / .400 | 0.404 | 1.854 |
| 5/6 + `confirmed_first` | .967 / .966 / .919 | 0.101 | 0.996 | .813 / .726 / .231 | 0.337 | 1.766 |
| 5/6 + `report_misses=1` | .946 / .934 / .841 | 0.082 | 0.980 | .797 / .669 / .231 | 0.183 | 1.522 |
| **4/5 + `confirmed_first` + `report_misses=1`** | .970 / .966 / .896 | 0.097 | 0.983 | .830 / .776 / .400 | 0.282 | 1.694 |
| *limit: report from the 2nd hit* | .982 / .995 / .980 | 0.798 | 2.116 | .889 / .911 / .615 | 1.077 | 3.298 |
| *limit: report from the 1st detection* | .985 / 1.000 / .998 | 15.2 | 17.1 | .955 / .982 / .908 | 3.399 | 6.874 |

What it shows:

- **Score-based confirmation sits on the M-of-N curve, not above it.** It moves along it: more coverage,
  proportionally more false tracks (e.g. score ≥ 14 is close to 4-of-5 on both datasets). The clutter map
  shifts it up by at most about one point of coverage on RadarScenes and not at all on CARRADA. Neither
  was kept.
- **`confirmed_first` is a small gain for free** on CARRADA (car coverage .907 → .919 with fewer false
  tracks and a lower GOSPA) and neutral on RadarScenes.
- **`report_misses=1` trades coverage for false tracks differently from M-of-N**: on RadarScenes it
  halves the false tracks (0.331 → 0.183) for 1.3 points of car coverage.
- **Combined with 4-of-5 confirmation** (the last row, `carrada.PRIORITY_TRACKING`) it beats the current
  settings on every RadarScenes number and on CARRADA's false tracks and GOSPA, at 1.1 points of CARRADA
  car coverage. It was chosen here, then scored **once** on the held-out data:

**Held out, same detections: current robust settings → `PRIORITY_TRACKING`** (95 % intervals in brackets;
chance level in parentheses; velocity: median error with its interval)

| data | metric | robust | priority |
|---|---|---|---|
| CARRADA (5 sequences) | coverage pedestrian (chance .19) | .661 [.64, .67] | .696 [.69, .70] |
| | coverage cyclist (chance .12) | .863 [.71, .91] | .878 [.83, .90] |
| | coverage car (chance .00) | .908 [.87, .93] | .928 [.89, .95] |
| | tracks per object ped / cyc / car | 1.00 / 1.00 / 1.06 | 1.00 / 1.00 / 1.06 |
| | false tracks per frame | 0.119 [.08, .17] | 0.122 [.08, .17] |
| | GOSPA | 1.003 [.89, 1.12] | 1.004 [.89, 1.12] |
| | velocity vs boxes, ped / cyc / car, m/s | +0.11 / +0.09 / +0.01 | +0.08 [−0.02, 0.17] / +0.09 [−0.15, 0.17] / +0.01 [−0.20, 0.16] |
| TI AWR1843 (camera truth) | coverage pedestrian | .987 [.96, 1.0] (.30) | .985 [.97, 1.0] (.30) |
| | coverage cyclist | .958 [.92, .99] (.004) | .967 [.94, .99] (.009) |
| | coverage car | .297 [.21, .40] (.14) | .383 [.30, .47] (.16) |
| | tracks per object ped / cyc / car | 1.06 / 1.08 / 1.04 | 1.07 / 1.11 / 1.05 |
| | GOSPA\* ped / cyc / car | 1.60 / 2.15 / 1.98 | 1.73 / 2.51 / 2.20 |
| | velocity vs camera ped / cyc, m/s | −0.02 [−0.13, 0.09] / +0.05 [−0.13, 0.23] | −0.03 [−0.12, 0.09] / +0.05 [−0.13, 0.22] |
| RadarScenes (sequences 10, 100) | coverage car (chance .03) | .684 [.65, .72] | .713 [.68, .74] |
| | coverage large vehicle (chance .02) | .751 [.69, .81] | .782 [.72, .83] |
| | coverage pedestrian (chance .00) | .609 [.56, .65] | .661 [.61, .70] |
| | coverage pedestrian group (chance .00) | .720 [.61, .78] | .758 [.67, .81] |
| | coverage two-wheeler (chance .01) | .668 [.52, .77] | .734 [.60, .83] |
| | tracks per car / large vehicle | 1.09 / 1.59 | 1.12 / 1.57 |
| | false tracks per scan | 0.619 [.56, .68] | **0.478** [.43, .53] |
| | GOSPA | 3.685 [3.38, 3.98] | **3.462** [3.17, 3.75] |
| | velocity, car, m/s | +0.003 [0.000, 0.010] | +0.003 [0.000, 0.004] |

\*One labelled object per TI recording: tracks on other real things count as false (see above).

**What this shows.** The candidate generalises: on held-out data it covers every class better (by 0.9–8.6
points) except the TI pedestrian (−0.2 points, inside its interval), cuts RadarScenes false tracks by a fifth and lowers its GOSPA, and leaves
CARRADA's false tracks and GOSPA where they were. On TI AWR1843 it gives slightly more tracks per object
and a higher GOSPA. **It does not reach the bars**: coverage is still below 90 % for CARRADA pedestrians
and cyclists, the TI car and every RadarScenes class, and false tracks are still above 0.1 per frame on
CARRADA (0.12) and RadarScenes (0.48). It is **not the default**: the frozen final exam
(`tests/evidence/tracking/settings.json`) fixes the robust settings, and switching would need a new
untouched exam frozen for the new settings first. Held-out data were scored once for this change set
(robust and priority in the same run); `tests/test_validation_tracking_priority.py` re-runs every number in
this subsection.

## Final exam: blocked

A *final exam* is a dataset scored once, with settings frozen beforehand, and never used for any
choice. It is to be RadarScenes sequences 2, 77 and 131, with the settings and the scoring function
(`validation.tracking_scores.radarscenes_track_scores`) frozen in
`tests/evidence/tracking/settings.json` before any attempt. The download was refused (HTTP 403) on
every try, and no other untouched data was at hand, so it has **not been run**. Retried on 16 December
2026: Zenodo still answers 403 ("access restricted due to unusual traffic from your network") from the
machine these checks run on, and the dataset's own website links only to Zenodo, so there is no official
mirror to use. The exam is ready to run as soon as sequences 2, 77 and 131 are placed under
`RADARBENCH_DATA_DIR/radarscenes/RadarScenes/data/`.

## Failures, honestly

- **Coverage misses the 90 % bar** for several pedestrian and cyclist sequences (64–71 % on
  CARRADA), for RadarScenes (52–81 % by class) and for the TI car (30 %). Stricter confirmation
  (5 of 6 hits) and merging buy one track per object at the price of following weakly seen
  objects less often.
- **Buses and trucks still get 1.6–1.9 tracks.** They are longer than the 5 m merge distance.
- **The range-rate test never fired on real data**, so it is checked in simulation only.
- **Objects crossing in front of the radar** still vanish into the zero-velocity rows (section 7).
- **The final exam has not been run** (download blocked; settings frozen in
  `tests/evidence/tracking/settings.json`).
- **CARRADA held-out false tracks are 0.119 per frame**, above the 0.1 bar (0.122 with
  `PRIORITY_TRACKING`); RadarScenes 0.62 per scan (0.48).
- **No confirmation rule found reaches both bars at once** on these detections (previous subsection).
  On RadarScenes tuning data, reporting every track from its 2nd hit covers .889 of the cars with 1.08
  false tracks per scan, and reporting every track from its very first detection (the most any
  confirmation rule could reach with this association) covers .955 with 3.4 (the last two rows of the
  study table). The remaining gap is set by how often and how cleanly the detections show each
  object, so the next step is in detection and grouping (e.g. extended-object measurement models, tracking
  in the ground frame with the radar's own motion), not in the confirmation rule alone.

So tracking **stays beta**.

## The bar for stable: parity with Stone Soup GNN (set 16 December 2026, before the parity results)

The project owner set this bar for tracking only, replacing the absolute coverage and false-track limits
in box 1 (every other box still applies). It was written down and committed **before** any parity result
was computed. The absolute bars stay in this section and keep being reported.

On **every held-out dataset** (CARRADA held-out, TI AWR1843, RadarScenes sequences 10 and 100) **and on the
RadarScenes final exam** once it can run, the default tracker (the settings frozen in
`tests/evidence/tracking/settings.json`) against Stone Soup GNN, on identical detections:

| metric | pass when |
|---|---|
| coverage, per class | ≥ Stone Soup's − 0.02 |
| false tracks per frame / scan | ≤ 1.10 × Stone Soup's |
| tracks per object | ≤ Stone Soup's + 0.05 |
| GOSPA | ≤ 1.05 × Stone Soup's |
| velocity bias against the truth | no worse than Stone Soup's by more than 0.05 m/s |

Point values with 95 % cluster-bootstrap intervals; coverage must also stay well above its chance level.
If parity holds and boxes 2–10 are met, the status may become stable, with a scope that says near the
top: "Stable by parity with Stone Soup GNN on these datasets; does not yet meet the absolute bars
(coverage ≥ 0.90, ≤ 0.1 false tracks)", followed by the actual numbers. Another tracker setting (such as
`PRIORITY_TRACKING` or a grouping change) can only be the one judged if a new final-exam settings file is
frozen for it first.

## Round 2 (16 December 2026): grouping, and parity with Stone Soup GNN

**Grouping splits objects.** Before tracking, the echoes of one object are grouped into one detection
(`cluster_detections`). RadarScenes labels every point with its object, so splits and joins can be counted
exactly (`benchmarks/grouping_split_study.py`, tuning sequence_1):

| grouping | groups per car | cars split | groups per large vehicle | groups joining two objects |
|---|---|---|---|---|
| default: range 1 m, Doppler 2 m/s, angle 10°, seeded | 2.30 | 71 % | 6.30 | 6 of 48 042 |
| on the ground (`space="xy"`), seeded, 3 m | 1.51 | 39 % | 3.59 | 1 of 41 734 |
| on the ground, chained, 3 m | 1.22 | 17 % | 1.87 | 2 of 39 142 |

The default rule almost never joins two objects, but it splits most cars, because a 1 m range gap is far
shorter than a car, and a fixed angle gap means 0.9 m at 5 m range but 8.7 m at 50 m. The new opt-in
`cluster_detections(space="xy", xy_gap=...)` measures the gap on the ground in metres (plus Doppler), and
can widen each pair's gap by their own position errors (`noise_sigmas`). Chained groups split least, but
on a long vehicle seen at an angle they collect a wide spread of Doppler and their centre jumps from scan
to scan, which lost tracks; seeded 3 m groups were chosen on the tuning data. Tuning sequence_1, robust
tracker, old → ground-plane grouping: car coverage .810 → .809, tracks per car 1.05 → 1.02,
large vehicles .708 → .669 covered with 1.92 → 1.50 tracks each, false tracks 0.331 → 0.295 per scan,
GOSPA 1.757 → 1.658. Held-out numbers are in the parity tables below (rows "+ xy").

**What limits RadarScenes coverage** (tuning sequence_1; diagnosis scripts not in the repo, so no counts
here). Nearly every scan in which a car has moving detections also has a grouped detection on it, so grouping
loses little. Of the scans the trackers then miss, by far the largest share is
the object's first scans (a young track still being confirmed). Smaller shares are detections taken by
a neighbouring object's track, detections blanked as sidelobes, coasting tracks no longer reported, and
births suppressed next to a track that missed.

**False tracks by cause** (tuning sequence_1, the classification from round 1): the largest bucket was
confirmed tracks coasting without detections. That was fixed at its cause by `report_misses`. Next come
tracks on a labelled object's points with the wrong Doppler (split pieces and limb echoes), then tracks
on static-world points. Static returns are already removed using the car's own motion: the harness
keeps only detections whose ego-motion-compensated Doppler (`vr_compensated`, from the dataset) exceeds
0.5 m/s. The rest come from points whose compensation leaves them above that threshold. Raising it is
part of the frozen scoring, so it was not changed.

**The pedestrian gap to Stone Soup on CARRADA.** On the tuning sequences, Stone Soup GNN covers only a
handful of visible frames that RadarBench misses (coverage .979 / .975 / .933 against .964 / .961 / .907
for pedestrians / cyclists / cars). Nearly all of them are a young track that Stone Soup confirms ("5 updates in any window") while RadarBench's 5-of-6 rule
dropped it after two misses. Sidelobe blanking and merging cost the tuning pedestrians nothing. The much
larger held-out gap (below) therefore has no counterpart in the tuning data, and could not be diagnosed
without using held-out data for choices.

**A parity candidate.** Scored against Stone Soup GNN on the tuning data only, 3-of-5 confirmation with
`confirmed_first` and `report_misses=1` (`carrada.PARITY_TRACKING`) passed every parity test on CARRADA
tuning and every test on RadarScenes sequence_1 except "other"-class coverage (0.839 vs limit 0.872; 3
objects). It was frozen in `tests/evidence/tracking/settings_parity.json` before any held-out scoring.

**Parity on held-out data, identical detections.** *Default* = the settings frozen for the final exam;
*candidate* = `PARITY_TRACKING`; Stone Soup GNN with confirmation after 5 updates
(`tracking_scores.stonesoup_factory`). 95 % intervals in brackets, chance level in parentheses. Velocity:
median error against the truth (CARRADA: box Doppler; TI: camera; RadarScenes: labelled points).
Re-run by `tests/test_validation_tracking_parity.py`.

*CARRADA held-out (5 sequences).* Stone Soup JPDA gave the same coverage as GNN (pedestrians .887,
cyclists .935, cars .930), 0.291 false tracks per frame and GOSPA 1.351.

| | default | candidate | Stone Soup GNN | parity limit (from SS) |
|---|---|---|---|---|
| coverage pedestrian | .661 [.64, .67] (.19) | .781 [.77, .79] (.20) | .887 [.88, .90] (.18) | ≥ .867 |
| coverage cyclist | .863 [.71, .91] (.12) | .908 [.86, .93] (.12) | .935 [.83, 1.0] (.14) | ≥ .915 |
| coverage car | .910 [.88, .93] (.00) | .962 [.93, .98] (.00) | .930 [.90, .96] (.02) | ≥ .910 |
| tracks per object ped / cyc / car | 1.00 / 1.00 / 1.06 | 1.00 / 1.03 / 1.17 | 1.00 / 1.00 / 1.57 | ≤ SS + 0.05 |
| false tracks per frame | 0.119 [.08, .17] | 0.175 [.12, .23] | 0.288 [.18, .42] | ≤ 0.317 |
| GOSPA | 1.003 [.89, 1.12] | 1.100 [.95, 1.26] | 1.354 [1.10, 1.65] | ≤ 1.422 |
| velocity error ped / cyc / car, m/s | −0.11 / −0.09 / −0.01 | −0.16 / −0.11 / −0.03 | −0.16 / −0.13 / −0.00 | within 0.05 of SS |
| **parity** | **fails** pedestrian and cyclist coverage | **fails** pedestrian and cyclist coverage | | |

*TI AWR1843 (camera truth), coverage (chance) / tracks per object / GOSPA\* / velocity error vs camera.*

| recording | default | candidate | Stone Soup GNN | default + xy | Stone Soup GNN + xy |
|---|---|---|---|---|---|
| pedestrian | .987 [.96, 1.0] (.30) / 1.06 / 1.60 / −0.02 [−0.13, 0.09] | .991 (.30) / 1.11 / 2.42 / −0.03 | .607 [.47, .73] (.12) / 1.08 / 5.23 / −0.03 | .987 (.30) / 1.06 / 0.80 / −0.03 | .998 (.31) / 1.06 / 3.46 / −0.05 |
| cyclist | .958 [.92, .99] (.004) / 1.08 / 2.15 / +0.05 [−0.13, 0.23] | .970 (.005) / 1.21 / 3.43 / +0.05 | .343 [.22, .47] (.005) / 1.13 / 5.80 / +0.08 | .964 (.005) / 1.00 / 1.40 / +0.02 | .979 (.007) / 1.00 / 4.20 / +0.04 |
| car | .297 [.21, .40] (.14) / 1.04 / 1.98 / (7 frames) | .589 (.30) / 1.14 / 2.83 / (18) | .049 [.00, .11] (.04) / 1.00 / 5.39 / (0) | .670 [.57, .76] (.19) / 1.00 / 1.09 / (38) | .809 [.70, .90] (.33) / 1.00 / 4.24 / (38) |
| **parity** | default **passes** on all three | candidate **fails** tracks per object (cyclist 1.21 vs ≤ 1.18, car 1.14 vs ≤ 1.05) | | default + xy vs SS + xy: passes pedestrian and cyclist, **fails** car coverage (.670 vs ≥ .789) | |

\*One labelled object per recording: tracks on other real things count as false.

*RadarScenes held-out (sequences 10 and 100).*

| | default | candidate | Stone Soup GNN | parity limit | default + xy |
|---|---|---|---|---|---|
| coverage car (chance .03–.04) | .684 [.65, .72] | .766 [.74, .79] | .752 [.72, .78] | ≥ .732 | .676 [.64, .71] |
| coverage large vehicle | .751 [.69, .81] | .838 [.79, .87] | .798 [.74, .85] | ≥ .778 | .743 [.68, .80] |
| coverage pedestrian | .609 [.56, .65] | .725 [.67, .77] | .801 [.75, .83] | ≥ .781 | .586 [.52, .64] |
| coverage pedestrian group | .720 [.61, .78] | .808 [.73, .85] | .827 [.74, .86] | ≥ .807 | .732 [.63, .79] |
| coverage two-wheeler | .668 [.52, .77] | .799 [.69, .88] | .703 [.57, .80] | ≥ .683 | .686 [.57, .77] |
| coverage other | .545 [.39, .70] | .679 [.56, .83] | .625 [.37, .77] | ≥ .605 | .535 [.35, .69] |
| tracks per car / large vehicle | 1.09 / 1.59 | 1.19 / 1.74 | 1.63 / 2.89 | ≤ SS + 0.05 | 1.04 / 1.39 |
| false tracks per scan | 0.619 [.56, .68] | 0.754 [.68, .83] | 0.938 [.85, 1.03] | ≤ 1.032 | 0.576 [.52, .64] |
| GOSPA | 3.685 [3.38, 3.98] | 3.956 [3.63, 4.28] | 5.079 [4.66, 5.52] | ≤ 5.333 | 3.487 [3.19, 3.77] |
| velocity error, car, m/s | +0.003 | +0.003 | +0.002 | within 0.05 of SS | +0.002 |
| **parity** | **fails** coverage of all six classes | **fails** pedestrian coverage only (19 of 20 tests pass) | | | |

*RadarScenes held-out, both trackers fed the ground-plane grouping (seeded, 3 m):* Stone Soup GNN + xy
covers cars .734 [.70, .77], large vehicles .766, pedestrians .760, pedestrian groups .834, two-wheelers
.712 and other .577, with 1.16 tracks per car, 0.775 [.70, .85] false tracks per scan and GOSPA 3.868
[3.56, 4.18]. Grouping on the ground cuts Stone Soup's false tracks and duplicates even more than
RadarBench's (0.938 → 0.775 per scan; tracks per car 1.63 → 1.16). Default + xy against Stone Soup + xy:
**fails** coverage for all six classes and the velocity bias of "other" (0.054 vs ≤ 0.051 m/s); passes
false tracks (0.576), tracks per object and GOSPA (3.487).

**Verdict.**
- **Neither tracker meets the absolute bars** (coverage ≥ 0.90, ≤ 0.1 false tracks) on CARRADA held-out
  or RadarScenes. Stone Soup GNN has more false tracks than RadarBench everywhere (CARRADA 0.28 vs 0.12
  per frame, RadarScenes 0.94 vs 0.62 per scan).
- **The default tracker does not reach parity.** It fails coverage on CARRADA (3 classes) and RadarScenes
  (6 classes), and passes on TI AWR1843.
- **The candidate does not reach parity either.** It fails pedestrian coverage on CARRADA (.781 vs .867)
  and RadarScenes (.725 vs .781), cyclist coverage on CARRADA, and tracks per object on two TI recordings.
- **Where each wins.** RadarBench wins on tracks per object, false tracks and GOSPA on every dataset, and
  on coverage on TI with the default grouping. Stone Soup wins on coverage on CARRADA and RadarScenes,
  above all for pedestrians.
- **Ground-plane grouping helps both trackers** on TI (car coverage .297 → .670 for RadarBench, .049 →
  .809 for Stone Soup), and on RadarScenes it lowers RadarBench's duplicates, false tracks and GOSPA, at
  1–2 points of coverage for some classes.

Tracking stays **beta**. The final exam has not run either: RadarScenes is still blocked (Zenodo 403,
retried 16 December 2026). Pedestrians are the class that fails parity on two datasets, and the only
mechanism found for them on tuning data is confirmation timing. A fair next step needs a new tuning set
with pedestrians near other movers. Using these held-out sequences for that would be tuning on the test.

## Round 3 (16 December 2026): where the people coverage gap comes from

**Fresh data first.** By round 3 the five held-out CARRADA sequences had been scored several times, so
they were no longer a clean test. Thirteen more CARRADA sequences were fetched (range-Doppler maps, boxes
and labels only, 541 MB on disk, streamed from the dataset's official archive). Which ones, and what each
would be used for, was fixed by a rule written down before anything was fetched, using only the dataset's
own labels and split: sequences with a pedestrian or cyclist among other movers; the authors' "Train"
split became 9 new **tuning** sequences (`carrada.ROUND3_TUNING_SEQUENCES`), "Test"/"Validation" 4 new
**exam** sequences (`carrada.ROUND3_EXAM_SEQUENCES`), scored once at the end.

**Diagnosis before any change** (`benchmarks/tracking_gap_study.py`, the 12 tuning sequences). For every
pedestrian or cyclist frame that the detector saw, that Stone Soup GNN covers and RadarBench misses, the
one reason (first that applies): (a) no grouped detection near the object; (b) its echo grouped into a
detection centred on another object; (c) its detection taken by another track; (d) a track on it, not yet
confirmed; (e) a confirmed track on it but hidden or deleted for missing; (f) suppressed by a neighbour rule
(blanking, birth exclusion, merging); (g) other.

| class | frames seen | Stone Soup covers, RadarBench misses | (a) | (b) | (c) | (d) | (e) | (f) | (g) |
|---|---|---|---|---|---|---|---|---|---|
| pedestrian | 1154 | 34 | 0 | 0 | 1 | **30** | 0 | 3 | 0 |
| cyclist | 1024 | 32 | 0 | 0 | 0 | **32** | 0 | 0 | 0 |

Then RadarBench with one part switched to Stone Soup's behaviour at a time, everything else fixed (same
tuning sequences, same detections):

| tracker | coverage ped / cyc / car | tracks per object ped / cyc / car | false/frame | GOSPA |
|---|---|---|---|---|
| RadarBench robust (current default) | .929 / .894 / .922 | 1.00 / 1.01 / 1.10 | 0.172 | 1.173 |
| no sidelobe blanking | .931 / .894 / .918 | 1.00 / 1.01 / 1.11 | 0.253 | 1.254 |
| no merging | .930 / .895 / .927 | 1.00 / 1.02 / 1.46 | 0.250 | 1.359 |
| no birth exclusion | .932 / .890 / .910 | 1.00 / 1.01 / 1.09 | 0.161 | 1.150 |
| Stone Soup confirmation (5 hits in any window, confirmed first) | **.939 / .909** / .936 | 1.00 / 1.01 / 1.10 | 0.183 | 1.176 |
| all four (RadarBench made Stone-Soup-like) | .943 / .904 / .934 | 1.00 / 1.02 / 1.62 | 0.542 | 1.695 |
| Stone Soup GNN | .953 / .919 / .955 | 1.00 / 1.05 / 1.72 | 0.680 | 1.876 |

**Conclusion.** On the tuning data the people gap is almost entirely cause (d): a track sits on the person
but has not been confirmed yet. It is not missing detections (cause (a) is zero, so this is not a detector
problem), and not blanking, merging or birth exclusion: switching those off barely moves people's coverage
but multiplies false tracks and duplicates. The one component that explains it is the confirmation rule.
RadarBench's 5-of-6 throws away a tentative track after two scattered misses in its first six frames,
which is exactly what a person's flickering echo does. Stone Soup counts 5 hits at any time and only drops
a held track after two misses *in a row*.

**The change** (opt-in; defaults unchanged): `Tracker(confirm_window=None)` confirms a tentative track at
its M-th hit whenever that comes, and ends it only after `tentative_max_misses` misses in a row. Settings
were tried on the tuning data only, scoring parity against Stone Soup GNN after each change (three
iterations, recorded): 5 hits + `confirmed_first`; 4 hits + `confirmed_first`; the same with
`report_misses=1`. The second passed every CARRADA tuning test and 13 of 14 on RadarScenes sequence_1
(it fails "other"-class coverage, 3 objects). It was frozen as `carrada.ANYWINDOW_TRACKING` in
`tests/evidence/tracking/settings_r3.json` before being scored anywhere else.

Tuning data, before → after (Stone Soup GNN in brackets):

| data | coverage | tracks per object | false tracks | GOSPA |
|---|---|---|---|---|
| CARRADA, 12 sequences | ped .929 → .947 (.953), cyc .894 → .923 (.919), car .922 → .958 (.955) | car 1.10 → 1.15 (1.72) | 0.172 → 0.203 (0.680) per frame | 1.173 → 1.216 (1.876) |
| RadarScenes sequence_1 | car .810 → .838 (.848), large .708 → .815 (.801), other .778 → .802 (.892), ped .231 → .415 (.308) | car 1.05 → 1.09 (1.97) | 0.331 → 0.575 (0.593) per scan | 1.757 → 2.158 (2.929) |

**The single test** (scored once, no change afterwards). Identical detections; 95 % intervals in
brackets, chance level in parentheses.

*CARRADA round-3 exam set (4 untouched sequences: 804 pedestrian, 189 cyclist, 71 car frames seen; 5, 2
and 1 object passes)*

| | default | candidate | Stone Soup GNN | parity limit |
|---|---|---|---|---|
| coverage pedestrian | .734 [.65, .82] (.12) | .813 [.76, .87] (.14) | .877 [.82, .92] (.16) | ≥ .857 |
| coverage cyclist | .868 [.73, .98] (.08) | .894 [.76, 1.0] (.08) | .894 [.76, 1.0] (.08) | ≥ .874 |
| coverage car | .873 (.00) | .901 (.00) | .944 (.00) | ≥ .924 |
| tracks per object ped / cyc / car | 1.00 / 1.00 / 1.00 | 1.00 / 1.02 / 1.08 | 1.00 / 1.00 / 1.69 | ≤ SS + 0.05 |
| false tracks per frame | 0.198 [.13, .27] | 0.233 [.16, .31] | 0.333 [.23, .46] | ≤ 0.366 |
| GOSPA | 1.026 [.92, 1.13] | 1.033 [.93, 1.15] | 1.188 [1.02, 1.38] | ≤ 1.247 |
| velocity error ped / cyc / car, m/s | −0.03 / +0.01 / −0.20 | −0.03 [−0.09, 0.01] / +0.02 [0.01, 0.05] / −0.17 | −0.01 / +0.01 / −0.19 | within 0.05 of SS |
| **parity** | fails ped, cyc, car coverage | **fails** pedestrian and car coverage (9 of 11 pass) | | |

(The single car is one pass, so its interval is a point.)

*TI AWR1843 held-out, candidate (Stone Soup GNN from the table above):* pedestrian .997 [.99, 1.0] (chance
.31), 1.12 tracks per object, velocity −0.03 [−0.13, 0.09] m/s: **passes**. Cyclist .974 [.95, .99] (.009),
1.18 tracks per object against a limit of 1.179: **fails** tracks per object by 0.003. Car .535 [.44, .63]
(.23), 1.08 tracks per object against 1.05: **fails** tracks per object.

*RadarScenes held-out (10 and 100), candidate:* car .733 [.70, .76], large vehicle .806, two-wheeler .753,
other .625, pedestrian .671 [.62, .71] (limit .781), pedestrian group .785 (limit .807); false tracks 0.922
[.84, 1.01] per scan (Stone Soup 0.938), GOSPA 4.165 (5.079). **Fails** pedestrian and pedestrian-group
coverage (18 of 20 pass).

**What this round shows.** The fix addressed the cause found on the tuning data and raised people's
coverage on fresh data (CARRADA exam pedestrians .734 → .813, cyclists .868 → .894, now equal to Stone
Soup). It does **not** reach parity on any dataset: pedestrians still trail Stone Soup on the CARRADA exam
(.813 vs .877) and on RadarScenes (.671 vs .801). It also spent most of RadarBench's lead on false tracks
on RadarScenes (0.92 vs 0.94 per scan, from 0.62). The tuning data said the confirmation rule explains
the people gap; fresh data say it explains part of it. Tracking stays **beta**. RadarScenes is still
blocked for the final exam (retried once more, 403).

## A port of Stone Soup's GNN tracker: the equivalence bar (set 16 December 2026, before any comparison)

`radarbench.tracking_gnn.GNNTracker` is a port, to plain NumPy and SciPy, of the exact Stone Soup GNN
pipeline that the parity runs above use (`StoneSoupTracker(association="gnn", filter="ekf")` on the
Stone Soup tracking framework, version 1.9.1). Its claim is narrow: **it reproduces Stone Soup**. This
bar was written down and committed before the port was compared with Stone Soup on any data
(machine-readable copy: `tests/evidence/gnn_port/equivalence_bar.json`).

Both trackers get identical detections, frame by frame. Every track alive in either one (held
tentative tracks and confirmed tracks) is matched by its birth: the frame and the detection that
started it. On every CARRADA tuning, held-out and round-3 sequence on disk, the three TI AWR1843
recordings and the RadarScenes sequences of the parity harness (1, 10 and 100):

| what | pass when |
|---|---|
| track count, every frame | identical |
| which detection updates which track, every frame | identical |
| track state | within 1e-6 m and 1e-6 m/s, every component |
| track covariance | within 1e-6 relative (largest element difference over the largest element) |
| coverage, false tracks, tracks per object, GOSPA, velocity error | equal to Stone Soup's to within rounding |

**Why not bit-for-bit equality.** A computer rounds every arithmetic step to about 16 significant
digits, and the result depends on the order of the steps. Stone Soup keeps bearings as Python objects
and multiplies matrices element by element; the port uses plain arrays and NumPy's fast routines.
So the last digit or two can differ (about 1e-15 relative). The tolerances are far above that and far
below anything that matters for a radar track. Every mismatch is investigated until it is fixed or
explained (for example an exact tie between two assignments, which Stone Soup breaks by the memory
order of a Python set).

*Result (added after the comparison): bit-exact everywhere, stricter than the bar; exact equality was not
expected but was observed.*

## The GNN port against Stone Soup: results (16 December 2026)

*Credit: `radarbench.tracking_gnn` is adapted from the Stone Soup tracking framework
(https://github.com/dstl/Stone-Soup, version 1.9.1, MIT licence); notice in `THIRD_PARTY_LICENSES`.*

**What is compared.** A tracker keeps, for each object, a *state* (position and velocity) and a
*covariance* (how unsure it is of that state). Each frame it predicts every track forward with a Kalman
filter, *gates* (rules out detections too far from a track's prediction, measured in units of the
expected spread: the Mahalanobis distance), lets GNN (global nearest neighbour) pick the one-to-one
pairing of tracks and detections with the smallest total distance, and updates. Two trackers that do
all this identically must agree, frame by frame, on how many tracks exist, which detection each one
took, and the states and covariances that result. `validation.gnn_equivalence.Lockstep` feeds
the same detections to the port and to real Stone Soup (1.9.1, `StoneSoupTracker`, the comparison
settings of `tracking_scores.stonesoup_factory`) and checks all four, every frame, for every track,
including held tentative ones.

**Equivalence.** Not one mismatch, and every difference exactly zero: the port reproduced Stone Soup
bit for bit (better than the 1e-6 the bar allowed), so there was nothing to investigate.

| data | sequences | frames | track states compared | frames with a mismatch (count / assignment / state / covariance / returned tracks) | largest state difference | largest covariance difference |
|---|---|---|---|---|---|---|
| CARRADA tuning | 3 | 2,171 | 41,007 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| CARRADA held-out | 5 | 1,949 | 37,767 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| CARRADA round-3 tuning | 9 | 2,464 | 44,866 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| CARRADA round-3 exam | 4 | 1,720 | 31,277 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| TI AWR1843, default grouping | 3 | 2,693 | 43,848 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| TI AWR1843, ground-plane grouping | 3 | 2,693 | 28,399 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| RadarScenes sequence_1 (tuning), default grouping | 1 (4 radars) | 4,658 scans | 83,707 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| RadarScenes 10 + 100, default grouping | 2 (4 radars each) | 18,672 scans | 353,060 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| RadarScenes 10 + 100, ground-plane grouping | 2 (4 radars each) | 18,672 scans | 300,615 | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| **total** | | **55,692** | **964,546** | **0 / 0 / 0 / 0 / 0** | **0** | **0** |

*The three TI recordings in this table were compared with the old, mirrored antenna order. [Section 18](18_left_and_right.md#the-3-hour-gnn-comparison-was-not-run-again) says
what was checked with the corrected one.*

So every score (coverage, chance level, tracks per object, false tracks, GOSPA, velocity error, and their
intervals) came out identical to Stone Soup's, not just to within rounding: the score dictionaries are
equal key by key.

**Real-data performance of the port** (nothing tuned: the Stone Soup comparison settings, confirmation
after 5 updates, the same grouping as RadarBench's tracker). Because of the equivalence these are also
Stone Soup GNN's numbers. Coverage is per class with a 95 % cluster-bootstrap interval (units: object
passes), chance in brackets after it; velocity error is the track's radial velocity minus the truth,
median and 95 % interval.

CARRADA (range and Doppler only; truth = labelled boxes, partly made with the radar, so velocity is a
consistency check):

| set | tracker | pedestrian coverage (chance) | cyclist | car | tracks per car | false tracks per frame | GOSPA | velocity error, pedestrian / cyclist / car (m/s) |
|---|---|---|---|---|---|---|---|---|
| held-out (5) | GNN port | 0.887 [0.880, 0.901] (0.19) | 0.935 [0.828, 1.000] (0.14) | 0.930 [0.901, 0.958] (0.02) | 1.57 [1.34, 1.74] | 0.288 [0.184, 0.422] | 1.35 [1.10, 1.65] | −0.16 [−0.20, 0.01] / −0.13 [−0.20, 0.19] / 0.00 [−0.12, 0.20] |
| held-out (5) | RadarBench | 0.661 [0.640, 0.673] (0.19) | 0.863 [0.714, 0.911] (0.12) | 0.910 [0.878, 0.932] (0.00) | 1.06 [1.00, 1.11] | 0.119 [0.075, 0.166] | 1.00 [0.89, 1.12] | −0.11 [−0.16, −0.03] / −0.09 [−0.18, 0.15] / −0.01 [−0.16, 0.20] |
| round-3 exam (4) | GNN port | 0.877 [0.818, 0.922] (0.16) | 0.894 [0.765, 1.000] (0.09) | 0.944 (one pass) (0.00) | 1.69 | 0.333 [0.227, 0.456] | 1.19 [1.02, 1.38] | −0.01 [−0.08, 0.01] / 0.00 [−0.00, 0.07] / −0.19 |
| round-3 exam (4) | RadarBench | 0.734 [0.654, 0.822] (0.12) | 0.868 [0.729, 0.981] (0.09) | 0.873 (one pass) (0.00) | 1.00 | 0.198 [0.130, 0.270] | 1.03 [0.92, 1.13] | −0.03 [−0.10, 0.01] / +0.01 [−0.00, 0.03] / −0.20 |

*Until 27 December 2026 we read CARRADA with near and far, and approaching and moving away, both swapped. The two mistakes hide each
other. The held-out rows here and in the parity table above are scored again the right way round. What moved: car coverage with
RadarBench's tracker (0.910, was 0.908), which now just reaches the parity limit; false tracks per frame of the GNN port (0.288, was 0.278);
GOSPA of the GNN port (1.354, was 1.346) and of the parity candidate (1.100, was 1.096); and every velocity error changed its sign, not its
size. The round-3 exam rows, and other CARRADA figures on this page and in sections 7 and 14, are from the old reading and may be off by
about as much.*

TI AWR1843 (range, Doppler and angle; truth = camera positions, independent of the radar; one object per
recording, intervals over 1-s blocks; default grouping, then ground-plane grouping `space="xy"`):

| recording | tracker | coverage (chance), default | tracks per object | GOSPA | coverage (chance), ground plane | GOSPA | velocity error vs camera (m/s), ground plane |
|---|---|---|---|---|---|---|---|
| pedestrian (pms1000) | GNN port | 0.607 [0.467, 0.730] (0.12) | 1.08 | 5.23 | 0.998 [0.993, 1.000] (0.31) | 3.46 | −0.05 [−0.14, 0.07] |
| pedestrian (pms1000) | RadarBench | 0.987 [0.964, 0.999] (0.30) | 1.06 | 1.60 | 0.987 [0.964, 0.999] (0.30) | 0.80 | −0.03 [−0.13, 0.09] |
| cyclist (bms1000) | GNN port | 0.343 [0.223, 0.472] (0.01) | 1.13 | 5.80 | 0.979 [0.956, 0.994] (0.01) | 4.20 | +0.04 [−0.13, 0.21] |
| cyclist (bms1000) | RadarBench | 0.957 [0.914, 0.985] (0.00) | 1.07 | 2.14 | 0.964 [0.925, 0.990] (0.01) | 1.40 | +0.02 [−0.15, 0.22] |
| car (cms1000) | GNN port | 0.049 [0.000, 0.114] (0.04) | 1.00 | 5.39 | 0.809 [0.697, 0.902] (0.33) | 4.24 | +0.44 [−0.69, 0.68] (38 frames) |
| car (cms1000) | RadarBench | 0.297 [0.209, 0.400] (0.14) | 1.04 | 1.98 | 0.670 [0.572, 0.764] (0.19) | 1.10 | +0.45 [−0.64, 0.59] (38 frames) |

RadarScenes sequences 10 and 100 (four car radars, range, Doppler and angle; truth = hand labels, so
velocity is against the labelled points' Doppler, a consistency check; interval units: labelled objects;
the frozen grouping `uncertainty="spread"`):

| class (objects) | GNN port coverage (chance) | RadarBench coverage (chance) | tracks per object, GNN / RadarBench |
|---|---|---|---|
| car (350) | 0.752 [0.720, 0.784] (0.04) | 0.684 [0.651, 0.717] (0.03) | 1.63 / 1.09 |
| large vehicle (25) | 0.798 [0.736, 0.846] (0.03) | 0.751 [0.686, 0.805] (0.02) | 2.89 / 1.59 |
| two-wheeler (10) | 0.703 [0.568, 0.797] (0.02) | 0.668 [0.521, 0.771] (0.01) | 1.10 / 1.04 |
| pedestrian (28) | 0.801 [0.750, 0.835] (0.00) | 0.609 [0.558, 0.648] (0.00) | 1.07 / 1.01 |
| pedestrian group (14) | 0.827 [0.743, 0.863] (0.00) | 0.720 [0.613, 0.782] (0.00) | 1.21 / 1.05 |
| other (8) | 0.625 [0.371, 0.775] (0.00) | 0.545 [0.387, 0.696] (0.00) | 1.71 / 1.12 |
| false tracks per scan | 0.938 [0.848, 1.029] | 0.619 [0.557, 0.684] | |
| GOSPA | 5.08 [4.66, 5.52] | 3.68 [3.38, 3.98] | |

Velocity error against the labels (median per class): within ±0.01 m/s for the GNN port and within
±0.04 m/s for RadarBench's tracker in every class. With ground-plane grouping the GNN port has 0.775
false tracks per scan and GOSPA 3.87 (RadarBench 0.576 and 3.49), pedestrians 0.760 (0.586), cars
0.734 (0.676).

**Where it falls short of the absolute bars** (coverage at least 0.90, at most 0.1 false tracks per
frame). False tracks: 0.28 (held-out) and 0.33 (exam) per frame on CARRADA, about 3x the 0.1 limit;
0.94 per scan on RadarScenes 10 and 100, about 9x. Coverage: pedestrians 0.887 and 0.877 on CARRADA, cyclists 0.894 on the exam; on TI with the
default grouping 0.61, 0.34 and 0.05 (a GNN track there is often on a different part of the object than
the camera point, which ground-plane grouping fixes: 0.998, 0.979, 0.809, the car still short); RadarScenes 10 and 100: every class between 0.63 and 0.83.

**The trade-off: when to use which.** The GNN port confirms a track after 5 updates at any time and has
no merging or sidelobe blanking. So it covers people sooner (CARRADA held-out pedestrians 0.887 vs
0.661) but starts more false tracks (0.288 vs 0.119 per frame) and more tracks per car (1.57 vs 1.06),
and its GOSPA is higher everywhere. RadarBench's tracker keeps its advantage of fewer false tracks (RadarScenes 0.62 vs 0.94 per scan) and
loses more people (RadarScenes pedestrians 0.61 vs 0.80). Since 16 December 2026 the GNN port is
RadarBench's default tracker (the owner's decision); RadarBench's tracker stays selectable
(`tracker="radarbench"`). Use
the GNN port when coverage of people matters most, or as a reference anyone can reproduce with a
published framework; use RadarBench's tracker when false tracks and one track per object matter most
(and for its other features: merging, IMM manoeuvre models, JPDA). Velocity: both trackers agree with
the camera on TI within a few cm/s for the pedestrian and cyclist.

**Speed** (time inside each tracker's `update`, same detections, same machine, both under the same
load from other jobs on 2 cores):

| data | Stone Soup | GNN port | faster by |
|---|---|---|---|
| CARRADA 2019-09-16-12-52-12 (1,017 frames, range-Doppler) | 50.6 s | 2.8 s | 18x |
| TI AWR1843 pms1000 (898 frames, with angle) | 126.6 s | 6.6 s | 19x |
| RadarScenes sequence_1 (4,658 scans, 4 radars, with angle) | 1,290 s | 34.6 s | 37x |
| RadarScenes 10 + 100 (18,672 scans, default grouping) | 2,923 s | 82.3 s | 36x |

Reproduce: `tests/test_validation_tracking_gnn.py` (port scores: data only; lockstep with Stone Soup on
one CARRADA sequence and one TI recording; the full sweep with `RADARBENCH_RUN_LONG=1`) and
`tests/test_tracking_gnn.py` (golden Stone Soup output in `tests/evidence/gnn_port/golden.json`, written by
`benchmarks/gnn_port_golden.py`; runs without Stone Soup or data).

**The boxes for the port** (claim: "stable as a verified port of Stone Soup's GNN tracker; real-data
results reported, not all absolute bars met"). Status: **stable** (promoted 16 December 2026 after the separate check); RadarBench's own tracker stays beta.

| box | status for the port |
|---|---|
| 1. Bar before results | met: the equivalence bar was committed (16 December 2026, 14:43 CST) before any comparison |
| 2. Real data, independent truth | met: the reference is Stone Soup's own output (a published framework) on real CARRADA, TI and RadarScenes data; performance also against TI camera truth |
| 3. Chance levels | met: beside every coverage above |
| 4. Held-out scoring | met: nothing was tuned; the settings are the earlier comparison settings, scored on held-out and exam sets |
| 5. Untouched final exam, once | met for the port claim: the untouched test was the separate check's fresh synthetic lockstep (crossing targets, ±180° wrap, clutter, forced misses, an empty frame, mixed noise; 10 runs, bit-exact), plus the bar committed before any comparison. Real-data performance is not stable-claimed; the RadarScenes final exam is still blocked |
| 6. Counts and 95 % intervals | met: frame and track counts above; cluster-bootstrap intervals |
| 7. Velocity against truth | met as reporting: TI camera (independent), CARRADA and RadarScenes labels (radar-made) |
| 8. A test that re-runs the evidence | met: `tests/test_validation_tracking_gnn.py`, `tests/test_tracking_gnn.py` |
| 9. Separate check | met: separate check 16 Dec 2026 re-ran equivalence on 2 CARRADA sequences and 1 TI recording, plus the synthetic lockstep; licence and sdist/wheel checked (verdict: approve) |
| 10. Scope | met: the maturity entry |

## The ten boxes for stable (status, December 2026)

| box | status |
|---|---|
| 1. Bar written before the results | met as a written bar: parity with Stone Soup GNN (set 16 December 2026, before the parity results); **not passed**: the default fails on CARRADA and RadarScenes held-out, the round-3 candidate on the round-3 CARRADA exam, TI and RadarScenes (above). The absolute bars (90 % coverage, 0.1 false tracks) are also not met |
| 2. Real data with independent truth | met: TI AWR1843 with camera positions; CARRADA and RadarScenes labels were made partly with the radar (consistency only) |
| 3. Chance level beside every score | met for coverage on all three datasets (table rows above) |
| 4. Held-out scoring | met: settings chosen on 3 CARRADA sequences and RadarScenes sequence_1; scored on 5 CARRADA sequences, 3 TI recordings, RadarScenes 10 and 100 |
| 5. Untouched final exam, used once | **not met** for RadarScenes (three settings files frozen; data still blocked). A fresh CARRADA exam set (4 sequences, chosen by a written rule) was used once in round 3 |
| 6. Counts and 95 % intervals over independent units | met: cluster bootstrap by object pass / labelled object / time block; counts in the tables |
| 7. Velocity against truth | met as reporting: TI pedestrian −0.02 and cyclist +0.05 m/s against the camera, intervals above; the TI car has too few moving frames |
| 8. A test that re-runs the evidence | met: `tests/test_validation_tracking.py`, `tests/test_validation_tracking_priority.py`, `tests/test_validation_tracking_parity.py` (its RadarScenes Stone Soup part, about 2 hours, runs with `RADARBENCH_RUN_LONG=1`), `tests/test_tracking_scores.py`, `tests/test_validation_tracking_stonesoup.py` |
| 9. Separate check | not done |
| 10. Scope and what is not covered | met: see the maturity entry |

And the bar itself (box 1) is **not passed**: parity with Stone Soup GNN fails on CARRADA and RadarScenes held-out, and the absolute coverage and false-track bars are missed as listed above.

Reproduce (with the data under `RADARBENCH_DATA_DIR`; `RADARBENCH_CACHE_DIR` makes re-runs faster):
`validation.tracking_scores.carrada_scores(sequences, tracking)` for the CARRADA tables
(`tracker_factory=` for Stone Soup), `tracking_scores.ti_scores(recording, tracker)` for the TI table
and `tracking_scores.radarscenes_track_scores(sequences, tracking)` for RadarScenes; per sequence,
`carrada.track_quality` and `raw_adc_awr1843.run_chain` with `tracked_where_detected` and
`track_gospa`. Tests: `tests/test_validation_tracking.py`, the Stone Soup cross-check
`tests/test_validation_tracking_stonesoup.py` and `tests/test_tracking_scores.py`.
