# 9. Two objects closer than a beamwidth: TI AWR1843, camera truth

## Why this test

An array of antennas forms a *beam*: the range of angles it cannot tell apart, about
wavelength ÷ array width. For the AWR1843's 8-element virtual array that is **14.3°**. Two
objects at the same range and speed, less than a beam apart, land in the same range-Doppler
cell, and an ordinary beam scan (Bartlett) sees **one** broad peak between them. The
"super-resolution" methods (MUSIC, root-MUSIC, ESPRIT, IAA, maximum-likelihood refinement)
claim to separate them. Section 6 checked them only on one object at a time.

## The data and the truth

The multi-object recordings of the Gao et al. release (people and cyclists walking and riding
together; truth from the camera). A frame counts when two labelled objects are within two range
bins (0.45 m) and 0.5 m/s of each other, both moving, and **2–14° apart**: 246 pairs in 234
frames, median 5.5° apart. They come from only **19 distinct object pairs** (most from one
crowded recording), and the same two people in 30 frames are not 30 independent tests, so
confidence intervals are given both ways.

Two corrections were fitted on data that is **not** scored:

1. **Channel phase.** Each receiver adds its own small phase error (here a ±10° zigzag), which
   looks like a faint copy of every target at a mirrored angle: exactly the "second source" a
   super-resolution method loves to report. It is measured on single objects of a *different*
   recording.
2. **Camera-to-radar angle map.** The two sensors don't point exactly the same way; the offset
   is fitted on isolated single objects only, never on the pairs.

"Resolved" means the method returns two angles, each within 3° of a different true angle.
*Chance* = the same score against the true pair shifted by a random angle (same separation).

## Results

Snapshots from the 27 strongest range-Doppler cells around the pair, with the channel phase
correction:

| method | both angles within 3° | 95 % CI (frames) |
|---|---|---|
| Bartlett (beam scan) | 0.01 | |
| MVDR | 0.10 | |
| MUSIC | 0.23 | |
| IAA | 0.11 | |
| root-MUSIC | 0.48 | |
| ESPRIT | 0.54 | |
| unitary ESPRIT | 0.60 | 0.54–0.66 |
| **IAA + ML refinement with split starts** (`refine=True`) | **0.64** | 0.58–0.70 (by object pair: 0.43–0.78) |
| *chance* | *≤ 0.07* | |

The split starts are new (see [angle finding](../angle_finding.md)): IAA often merges a close pair
into one middle peak plus a spurious far one, and plain ML refinement, a local search, could not
escape that. Trying "this peak might be two" as an extra starting point took IAA + ML from 0.11
to 0.64.

## Failures, honestly

- **It depends on non-default settings.** With the pipeline's default 3 × 3-cell snapshots,
  IAA + ML reaches 0.35; without the channel phase correction (27 cells, 3°) 0.30.
- **Only 19 independent object pairs**, mostly from one recording. Counted by object pair, the
  95 % interval is 0.43–0.78: wide.
- **One recording (`pbms007`) reaches only about 0.2.**
- **Counting the objects fails.** MDL (the standard rule for "how many sources are there?")
  says two or more in 87–98 % of frames, because each person's limbs look like extra sources.
  The scores above were told "two".
- **The camera caps the score.** Even single isolated objects are within 3° of the camera only
  64 % of the time, so a perfect method could not reach 1.0.
- **No untouched final-exam recording** was kept back.

So this **stays beta**.

Reproduce: `radarbench.validation.two_target_angle`; `tests/test_validation_two_target_angle.py`.
