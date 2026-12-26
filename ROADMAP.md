# RadarBench roadmap

Where RadarBench is heading, roughly in order. Dates are deliberately left off: this is a
side project, and quality comes before speed. Every item ships with tests that check its
results against the truth, reporting **velocity next to range**, the same as the rest of the
toolkit.

Want to help with something here? Open an issue or a Discussion first so we can agree on the
approach, then see [CONTRIBUTING.md](CONTRIBUTING.md).

## Now

- **Tracker accuracy.** A tracker smooths a target's measurements over time. It should never
  make a speed estimate worse than the raw Doppler measurement, and it should improve noisy
  ones.
- **Fewer short-lived false tracks under the realistic error bars.** Since 17 Dec 2026 each detection's
  error bars include the wander of a real object's echo (docs/validation.md section 13), and both
  trackers confirm about twice as many tracks away from every labelled object on the TI recordings. A
  first re-tune (21 Dec 2026, section 14) added two opt-in rules: confirmation by track score, and a
  weak-part rule against limbs' echoes. Together they missed their bar (moving short-lived tracks −30 %
  against −40 %), and the weak-part rule turned out to remove real people beside a stronger echo, which
  the bar's coverage could not see. Next:
    - judge the score test and the weak-part rule **separately**. The score test alone already took moving
      short-lived tracks from 1.503 to 1.074 per frame on held-out, without that loss;
    - use **one-to-one coverage** (a track may serve one object only) and a **close-pairs guard** (objects
      with a neighbour under 1 m away must keep their own tracks) in the next bar;
    - remove the near-zero-range points in the processing chain (3.2 to 3.8 detections per frame in the
      first range bin). Their cause is
      a near-zero-frequency level that changes from chirp to chirp, separately in each receiver, as
      slow (1/f-type) receiver noise would. A constant offset is ruled out. Leakage is not supported
      as the main cause, but not excluded without a transmitter-off recording. The opt-in
      `PipelineSettings(chirp_offset="mean")` does this (docs/validation.md section 16), but leaves ghosts of ordinary echoes
      in the last range bin: try a mean weighted by the range window, against its own bar, before any new default;
    - estimate the clutter density from the data instead of a fixed default, and score on labelled
      recordings that have not been seen, with more people walking close together.
- **Target injection, checked against a real target.** Adding simulated targets to a real recording
  already works (see [Done](#done)). Still to do: compare an injected target with a real target of the
  same kind.

## Next

- **First real-hardware results.** Recordings from an off-the-shelf mmWave evaluation board,
  with a corner reflector at measured distances and a target moving at a known speed. Results
  go in the README.
- **Live streaming in RadarBench Studio** from boards the library can already receive data
  from.
- **A browser demo with nothing to install.** Drag a target around a web page and watch the
  range-Doppler map, detections and measured-vs-true range and velocity update live.
- **A "MATLAB to RadarBench" guide** that pairs common MATLAB radar tasks with their
  RadarBench equivalent.
- **More realistic simulation for testing processing:** phase noise and channel mismatch. Clutter,
  multipath and interference are in (see [Done](#done)), but still have to be compared with real
  recordings.

## Later

- **Antenna array design:** element patterns. Tapering, null steering and a mutual-coupling matrix
  are in (see [Done](#done)).
- **More detection and tracking methods:** monopulse, space-time adaptive processing (STAP) for
  moving platforms, and multi-target tracking with track scoring in Studio.
- **Vital signs:** moving people, radar frequencies other than 24 GHz, and a firm truth for
  breathing rate. Breathing and heart rate for people at rest are in (see [Done](#done)).
- **A public benchmark:** fixed scenarios where anyone can submit a detector or tracker and
  compare scores for detections, false alarms, and range and velocity error.
- **Faster backends,** tested on real GPUs, for large data and live use.
- **1.0:** a stable API with a promise not to break existing code.

## Done

These were on this list and now ship. How far to trust each one is in
[What's proven, and what's not yet](docs/maturity.md).

- **Synthetic target injection** (`radarbench.inject`, beta): add targets with known range, speed and
  angle to a recording, then score detectors against that truth.
- **Clutter, multipath and interference in simulation** (`radarbench.clutter`, `radarbench.multipath`,
  `radarbench.interference`, all beta): ground, sea and rain clutter, two-ray multipath and other radars.
- **Interference mitigation** (`radarbench.interference`, beta): find the corrupted samples, then blank,
  fill in or cancel them.
- **Array tapering, null steering and mutual coupling** (`radarbench.beamforming`, beta).
- **Vital signs** (`radarbench.vitals`, stable, re-audit pending): breathing and heart rate from the tiny
  phase changes in the echo. For research and education only, not a medical device.

## Not planned

- **Detailed 3-D target simulation with ray tracing.** Dedicated simulators already do this
  well. RadarBench reads their output arrays and processes them instead.
- **Code generation for C or FPGAs.**
