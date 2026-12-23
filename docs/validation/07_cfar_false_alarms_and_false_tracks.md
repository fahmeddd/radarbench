# 7. CFAR false alarms and false tracks: CARRADA, 77 GHz maps

## Why another dataset

A CFAR promises a false-alarm rate, and a tracker should make one track per object
and few on nothing. Checking either needs a scene where *every* real object is
labelled, so anything else counts as false. The Gao recordings label one object per
frame; CARRADA labels every mover.

## The dataset

CARRADA (Ouaknine et al., ICPR 2020; CC BY-NC-SA 4.0, used here only for testing,
never redistributed). A 77 GHz TI radar (2 transmitters, 4 receivers) stands still
beside an empty test track while one or two people, cyclists or cars move in front
of it. The public archive holds range-Doppler power maps, 256 range × 64 Doppler
cells (0.20 m and 0.42 m/s each), and a box around each mover in each map. We used
8 of its 30 sequences (3 with cars only, 5 with pedestrians and cyclists, some with
cars too): 2,667 labelled objects.

**The labels are partly made with the radar** (camera object detection, then radar
points clustered around it), so they are *not* used to judge accuracy here, only to
say where the movers are. Two things the dataset does not state were measured from
the labels and held fixed: the range index counts from the far end, and frames are
0.105 s apart (only then does each box's range change at the speed its Doppler says).

## What we count, and what it really is

A **false alarm** is a cell flagged by CFAR outside every box (with a margin of 3
Doppler rows and 4 range cells) and outside the zero-velocity rows, where the static
scene sits (±0.42 m/s). Not all of these are noise: an object's echo spreads beyond
its box (sidelobes, the micro-Doppler of limbs and wheels), multipath makes ghosts,
and small things are not labelled. Those are real echoes, so they put a floor under
the measured rate that no detector removes. A second test scores only cells faster
than about 8 m/s on two sequences with no cars, where no labelled object can be.

## The first result was wrong, and why

Told the radar's 8 channels (`n_integrated=8`), the CFARs looked roughly right at
1e-3 but far too quiet at 1e-2 in the fast cells (0.13x). The maps turned out to be
much *smoother* than 8-channel noise. Measured directly, the noise behaves like an
average of 23–24 independent looks: the archive's processing averages further.
Told 8, CFAR guards against spikes that are not there.

So RadarBench now measures it: `radarbench.cfar.estimate_n_integrated(maps)` divides
each cell by its neighbourhood's average, measures the spread of the log of that
ratio, and returns the K whose Gamma(K) distribution has the same spread, after
setting strong targets aside. In simulation it recovers K = 1 to 64 within 5 % or one look (whichever is larger), also
with targets, a sidelobe ridge and Hann windowing. On CARRADA it reads 23 or 24 on
every sequence.

## Results: CFAR false-alarm rate

With K measured per sequence:

| design rate | where | CA | OS | log | labelled objects found | chance |
|---|---|---|---|---|---|---|
| 1e-2 | all scored cells (36 M) | 0.86x | 0.88x | 1.06x | 99.4–100 % | 52–54 % |
| 1e-2 | fast cells only (7.5 M) | 0.89x | 0.82x | 1.00x | 99.3–100 % | 44–46 % |
| 1e-3 | all scored cells | 2.9x | 3.2x | 4.0x | 98.9–99.9 % | 39–40 % |
| 1e-3 | fast cells only | 2.3x | 2.3x | 2.7x | 98.5–99.9 % | 27–28 % |
| 1e-4 | all scored cells | 19x | 22x | 27x | 98.4–99.5 % | 34–35 % |
| 1e-4 | fast cells only | 14x | 15x | 17x | 97.8–99.3 % | 21–22 % |

*Chance* is how often the same boxes, moved 16 Doppler rows (6.7 m/s) into
cells that hold no object, also catch a detection (`objects_found_chance`). A box
spans dozens of cells, so at a loose setting it often catches a noise crossing by
luck: "found" means something only next to this number.

At 1e-2, where noise crossings far outnumber real echoes, all three detectors land
within 18 % of their promise. Below that the measured rate stops falling and levels
off near 1.5–3 × 10⁻³ (35–50 % of it in a labelled object's own range cells), which
pure noise cannot do: those are real, unlabelled echoes. So this recording proves
the CFAR maths on real noise down to about 1e-2, and cannot test stricter settings
(the library's default is 1e-6), so CFAR stays beta. Section 8 measures those
stricter settings on raw receiver noise instead. The 1e-2 result also leans on K,
measured from the same maps: told 3 looks fewer or more, CA-CFAR reads 0.65x or 1.11x.
OS and log-CFAR, which are built to be less masked by strong echoes nearby, pick up
slightly more of those real echoes, and also find slightly more of the labelled
objects.

## Results: tracks per object and false tracks

CFAR (CA, 1e-3), peaks, then the tracker in range-and-velocity mode (the maps have
no angle). A track is *on* an object when it falls inside the object's box widened
by 1 m and 1 m/s. Per labelled frame:

Grouped with the default `cluster_detections()` settings (since December 2026 its
`uncertainty="spread"`: a group's range and velocity error includes how spread out its
detections are). In brackets, the old default `uncertainty="member"` (each group keeps its
strongest echo's own error):

| sequence | objects | tracks per object, raw → grouped | object tracked, raw → grouped | tracks on no labelled object, raw → grouped |
|---|---|---|---|---|
| 2019-09-16-12-52-12 (cars) | 286 | 4.4 → 2.3 (2.0) | 97 → 96 % (93) | 2.2 → 1.4 (0.6) |
| 2019-09-16-12-55-51 (cars) | 273 | 4.1 → 2.3 (2.0) | 95 → 96 % (94) | 1.3 → 1.2 (0.6) |
| 2019-09-16-13-11-12 (cars) | 219 | 3.4 → 2.0 (1.4) | 91 → 93 % (92) | 7.9 → 5.6 (2.6) |
| 2020-02-28-12-16-05 (people, bikes) | 842 | 1.9 → **1.06** (1.07) | 95 → 95 % (95) | 0.44 → 0.46 (0.33) |
| 2020-02-28-12-17-57 (people, bikes) | 539 | 1.2 → 0.89 (0.86) | 80 → 82 % (77) | 0.34 → 0.34 (0.30) |
| 2020-02-28-13-08-51 (mixed) | 224 | 1.2 → 0.92 (0.82) | 76 → 83 % (71) | 2.0 → 1.2 (0.94) |
| 2020-02-28-13-11-45 (car, bike) | 142 | 2.8 → 1.4 (1.3) | 87 → 87 % (82) | 0.61 → 0.54 (0.27) |
| 2020-02-28-13-14-35 (car, bike) | 142 | 2.4 → 1.3 (1.3) | 94 → 94 % (89) | 0.38 → 0.46 (0.26) |

Grouping roughly halves tracks per object and keeps (or raises) coverage. People and
cyclists get about one track each; cars, longer than the 1 m range gap, still get about
two. **The price of the new default:** with only range and Doppler (no angle), the looser
group uncertainty lets the default tracker keep more tracks on unlabelled echoes, so
tracks on nothing barely fall for cars (0.6 with the old default). The tracker settings of
section 10 (merging and sidelobe blanking) bring them down to 0.04–0.17 per frame.

## Failures, honestly

- **Objects crossing in front of the radar are often missed.** Moving sideways,
  they have almost no radial speed, so their echo lands in the zero-velocity rows
  with the static scene. In the two weakest sequences 76–89 % of boxes touch those
  rows and about 1 in 9 sit entirely inside them. Our first run used a ±0.84 m/s
  notch and tracked only 31–46 % of those objects; narrowing it to ±0.42 m/s (only
  the centre row really holds the static scene) brought that to 71–80 %. The rest is
  a limit of any Doppler radar with static-clutter removal.
- **Cars get two tracks.** A seed-based group reaches 1 m in range; a car's echo
  spans 4–5 m. A per-class or extent-aware grouping would fix it.
- **Below 1e-2 the false-alarm rate measures the scene, not the detector.**
- **"Tracks on no labelled object" is an upper bound on false tracks:** some follow
  ghosts and sidelobes, which are real echoes.
- **Velocity is not scored here.** CARRADA's boxes were made partly from the radar
  itself, so they are not independent velocity truth. Velocity against independent
  truth is in section 5 (TI AWR1843, camera-derived range rate).

Reproduce: `radarbench.validation.carrada.estimate_n_integrated`,
`false_alarm_rate` and `track_sequence` (about 10 min for all eight sequences on
one core).
