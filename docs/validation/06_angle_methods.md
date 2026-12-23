# 6. Angle methods, calibration, and one track per object

Same recordings and truth as section 5. Three questions the default chain left open.

## Do the high-resolution angle methods work on real data?

Nine methods, run on *the same* detection in every frame (the strongest one
within 1 m of the labelled range), each compared with the camera's azimuth.
"Found" is the share of labelled frames within 8° of the camera; chance pairs each
frame with the label 7 s away.

| method | pedestrian found | median error | spread (MAD) | cyclist found | median error |
|---|---|---|---|---|---|
| Bartlett (the default), FFT, beamscan | 100 % | +1.9° | 0.8° | 77–78 % | +1.3° |
| MVDR | 100 % | +1.8° | 0.9° | 77 % | +1.1° |
| MUSIC, root-MUSIC | 100 % | +1.9° | 0.8° | 78 % | +1.3° |
| IAA | 100 % | +1.9° | 0.8° | 78 % | +1.2° |
| ESPRIT, unitary ESPRIT | 100 % | **+2.9°** | 0.6–0.7° | 77–78 % | **+2.0°** |
| *chance* | *16 %* | | | *2 %* | |

All nine agree with the camera. The shared +1.3 to +1.9° is the camera and radar
not pointing exactly the same way. **This proves accuracy, not resolution:** each
scene holds one object, so separating two objects closer than a beamwidth (the
selling point of MUSIC and ESPRIT) is still checked only in simulation.

## Why ESPRIT is a degree further off: the board is not calibrated

The residual phase of each antenna, after removing the best-fitting single
angle, should be zero. On the pedestrian recording two of the four receivers sit
about 18° off, whichever way the person walks, so it is the hardware, not motion.
ESPRIT works only from the phase *step* between neighbouring antennas, so it feels
this most.

Test: fit a phase calibration on the pedestrian recording, using the camera's
angle for each snapshot (`raw_adc_awr1843.fit_calibration`, which calls
`estimate_calibration` with one angle per snapshot), then apply it **unchanged**
to the cyclist recording:

| cyclist, held out | Bartlett median | ESPRIT median | gap |
|---|---|---|---|
| uncalibrated | +1.31° | +2.04° | 0.73° |
| calibrated on the pedestrian | −0.76° | −0.86° | **0.10°** |

(The calibration also absorbs the pedestrian recording's camera-to-radar offset,
so the cyclist's own small offset is left over as a shared −0.8°.)

While building this we also fixed the estimator itself: it averaged
`steering / snapshot`, which lets the *weakest* snapshots (small denominators)
dominate. It now fits each channel by least squares, so strong snapshots count
more, and accepts a different reference angle for every snapshot.

## One track per object

Without grouping, one object gets 5–6 tracks. `radarbench.cluster_detections` merges one
object's detections before the tracker sees them: it seeds a group at the
strongest detection and gathers everything within 1 m, 2 m/s and 10° of it.

**How sure is a group's position?** Each detection reports its own range error
(`range_std`), and for a strong echo that is only a few centimetres: it says how
well *that one echo* was measured. But a walking person's strongest echo moves
from torso to leg to arm from one frame to the next, so the group's centre
jumps by tens of centimetres. `uncertainty="spread"` (the default since December
2026) adds the spread of the group's members to its error; `"member"` (the old
default) keeps the single-echo value.

| | tracks on the object (mean) | object has a track | all confirmed tracks per frame | track velocity error vs truth | velocity sign right |
|---|---|---|---|---|---|
| pedestrian, no grouping | 5.5 | 100 % | 13.3 | +0.02 m/s | 93 % |
| pedestrian, grouped (`"member"`, the old default) | 1.1 | **81 %** | 6.3 | −0.02 m/s | 95 % |
| pedestrian, grouped (`"spread"`, the default) | **1.2** (median 1) | 100 % | 6.9 | −0.03 m/s | 95 % |
| cyclist, no grouping | 5.5 | 89 % | 15.3 | +0.00 m/s | 97 % |
| cyclist, grouped (`"member"`, the old default) | 0.4 (median 0) | **31 %** | 5.8 | −0.20 m/s | 99 % |
| cyclist, grouped (`"spread"`, the default) | **1.25** | 86 % | 7.2 | +0.06 m/s | 96 % |

*Until December 2026 these numbers were 7.7 / 1.5 tracks per person and 99 %
tracked with the default grouping. They were flattered by a bug: the pipeline
gave about half of this radar's detections a range error of ~10¹² m, so the
tracker ignored their range, which happened to hide the problem above. With the
bug fixed, the default `"member"` grouping tells the tracker "a few cm" and it
drops the person in 1 frame in 5 and the cyclist in 2 of 3. That is why
`"spread"` became the default.*

*The track tables of this section are from the old antenna order. Run again with the corrected one they give the same picture (section 18).*

**Everything at its defaults** (default pipeline, `cluster_detections()` defaults, the
tracker settings `run_chain` uses), scored where the detector saw the object. *Tracks off
the object* counts confirmed tracks more than 1.5 m or 10° from the labelled object: only
one object is labelled per frame, so some of these follow real but unlabelled things
(other people, parked cars, poles), and the number is an upper bound on false tracks.

| recording | tracked (visible frames) | tracks on the object | tracks off the object per frame | track velocity vs camera range rate | sign right |
|---|---|---|---|---|---|
| pedestrian (`pms1000`) | 100 % (893) | 1.23 | 5.6 | −0.03 m/s (521 moving frames) | 95 % |
| cyclist (`bms1000`) | 98 % (759) | 1.47 | 6.0 | +0.06 m/s (514) | 96 % |
| car (`cms1000`) | 81 % (856) | 1.45 | 6.6 | +0.54 m/s (39; the car mostly crosses) | 74 % |

The cyclist loses a few points of coverage: it sometimes rides next to something
with a stronger echo, and a group wide enough to collect all of the cyclist's own
echoes occasionally takes it in. Wider gaps trade more coverage for fewer tracks
(all with `"spread"`):

| grouping of the cyclist | tracks on it | covered |
|---|---|---|
| seeded, 1 m / 1 m/s / 10° | 2.5 | 88 % |
| **seeded, 1 m / 2 m/s / 10° (default gaps)** | **1.25** | **86 %** |
| seeded, 1.5 m / 3 m/s / 10° | 0.9 | 84 % |
| chained (single linkage), 1 m / 1 m/s / 10° | 0.95 | 84 % |

Chaining (link any two detections within the gaps and follow the links) loses
more, because a chain can run from the cyclist into a neighbour. That is why the
default grows groups around a seed instead.

Reproduce: `raw_adc_awr1843.angle_method_errors`, `fit_calibration`,
`run_chain(..., cluster={})` (defaults) and `track_counts`.
