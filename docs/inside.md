# What's inside

Every part of RadarBench, how far to trust it, and the conventions they share. For how the files fit together, see
[how the code is organised](architecture.md).

## Module map

Every part sits on one of three levels, each earned by checkable evidence:

- *Alpha* = exists and runs; don't trust its numbers yet (it has tests that it runs, nothing more).
- *Beta* = matches theory; not yet proven on real data (its numbers are checked against theory or a
  simulation whose right answer is known, with a stated tolerance).
- **Stable** = proven on real radar data within a stated scope, by ten checks (a pass mark written
  before the results, truth independent of the radar, chance levels, held-out and final-exam data,
  confidence intervals, velocity vs truth, a re-runnable test, a separate check, a stated scope),
  or pure maths checked against published results.

The ladder is new (December 2026). Parts marked **stable** below are still *re-audit pending*, meaning some of the ten boxes are not yet ticked, except the verified ports (the GNN tracker, the
angle ports `angle_doatools`, `angle_cleansc`, `angle_srp`, and `filters_filterpy`) and the four parts proven on real recordings kept for a final exam on 22 December 2026 (`roadusers`, `points3d`, `platform`, `egomotion`); the maturity page lists
which boxes are open, part by part.
Details and what would move each part up: **[What's proven, and what's not yet](maturity.md)**.

RadarBench is for research, teaching and testing. It is not certified or intended for safety-critical use.

| Module | What's in it | Status |
|---|---|---|
| `waveforms` | `FMCW`, `TDMMIMO`, `Pulsed` (+ `RectPulse`, `LFMPulse`, `NLFMPulse`, `PhaseCodedPulse`, `barker`, `frank`, `p4`), `SteppedFrequency`, `PMCW` (Hadamard code-division MIMO), `CWDoppler`; `codes` (P1/P2/P3, Zadoff-Chu, minimum-sidelobe binary, m-sequences), least-squares `MismatchedFilter`; arrays `ula`, `ura` | FMCW, CW, TDM-MIMO: **stable**; pulsed, stepped, PMCW: *beta* |
| `processing` | windows (Hann … Taylor, Chebyshev, Kaiser), static-clutter notch, MTI cancellers, Doppler, range–Doppler | **stable** |
| `cfar` | CA, OS, GO, SO and log detectors, 1-D and 2-D, thresholds from exact Pfa maths, noise averaging measured from a map (`estimate_n_integrated`), range-floor equalisation for uneven noise (`equalise=True`) | **stable** (re-audit pending: TI AWR1843, 1e-3 to 1e-5, `equalise=True`; box 1 open, bar set after the results) |
| `angle` | steering vectors for any array, beamscan, MVDR with diagonal-loading control, MUSIC, root-MUSIC, ESPRIT, unitary ESPRIT (1-D and 2-D), IAA single-snapshot super-resolution, spatial smoothing, ML refinement (with split starts for close pairs), Cramér–Rao bound, MDL source counting, beam patterns | **stable** (separating close objects: *beta*) |
| `angle_doatools` | ports of doatools.py (MIT): MUSIC, Min-Norm, root-MUSIC, ESPRIT (LS/TLS), MVDR, CML, AML, WSF, spatial smoothing, MDL/AIC, Cramér–Rao bounds; `estimate_angles(method=...)`; checked against doatools | **stable** (verified port; real-data performance reported, not claimed) |
| `angle_cleansc` | CLEAN-SC ported from Acoular (BSD-3): a weak source next to a strong one | **stable** (verified port; real-data performance reported, not claimed) |
| `angle_srp` | SRP-PHAT ported from pyroomacoustics (MIT) | **stable** (verified port; real-data performance reported, not claimed) |
| `beamforming` | adaptive beamformers (MVDR, LCMV, sidelobe canceller), sparse arrays, beam squint vs true time delay | *beta* |
| `clutter`, `multipath`, `interference` | ground, sea and rain clutter; two-ray multipath; other radars as interferers and ways to remove them | *beta* |
| `shapes3d` | echoes from 3-D models (STL, OBJ, or built-in car, drone, corners): shadows, multiple bounces, materials, ground, spinning blades; compared with measured real objects | *beta* |
| `antenna`, `phasenoise` | antenna patterns and oscillator phase noise for the simulator | *beta* |
| `platform` | a radar on a moving vehicle: where it is, what it should see | **stable** |
| `scanning` | a rotating or stepped antenna beam | *beta* |
| `egomotion` | the radar's own velocity from stationary detections, one or several radars | **stable** |
| `vitals` | breathing and heart rate from echo phase (research and education only, not a medical device) | **stable** |
| `inject` | add simulated targets with known truth to a real recording | *beta* |
| `validation` | the real-data checks behind the stable tags (a folder of the repository, not part of the installed package) | **stable** |
| `maturity` | the alpha / beta / stable level of every part, its evidence and the boxes still open | **stable** |
| `accel` | optional Numba and GPU engines for the heaviest loops | **stable** (GPU engine: *alpha*) |
| `ml` | labelled datasets (micro-Doppler spectrograms/features, range-Doppler maps, point clouds) with class/range/velocity/angle labels, seeded splits, .npz export, optional PyTorch Dataset + tiny CNN (needs the `[ml]` extra) | *beta* |
| `detection` | peak grouping, sub-bin interpolation, `Detection` (x, y, z), grouping one object's detections (`cluster_detections`) | **stable** |
| `pointcloud` | `PointCloud`, multi-frame accumulation, DBSCAN on position + velocity, PCD/CSV export | *beta* |
| `points3d` | 3-D point clouds of static surroundings from a radar that itself moves | **stable** |
| `tracking_gnn` | **the default tracker**: global nearest neighbour tracker ported from the Stone Soup tracking framework (no extra package needed; same tracks as Stone Soup, checked frame by frame on real data) | **stable** (verified port) |
| `tracking` | RadarBench's own EKF multi-target tracker (optional: fewer false tracks), alpha–beta filter; merging of one object's tracks, sidelobe blanking, IMM, JPDA | *beta* |
| `filters_filterpy` | opt-in port of FilterPy (MIT): Kalman, extended and unscented Kalman, IMM, alpha-beta (g-h) and alpha-beta-gamma filters, process-noise helpers; checked against FilterPy, and RadarBench's own filters checked against it | **stable** (verified port; real-data ranking of filters and IMM probability levels not covered) |
| `microdoppler` | spectrograms, drone/bird/person/vehicle models with measured parameters, features, classifiers | *beta* |
| `roadusers` | names moving radar points: car, large vehicle, two-wheeler, pedestrian, group; you train it on your recordings; for research and offline analysis, not for use in a vehicle | **stable** |
| `dronebird` | drone or not, from the Doppler picture of one object averaged along its track; trained models (from public recordings) are in the GitHub repository (`tests/evidence/dronebird/`), not in the pip package; **known fault: takes visible background noise for a drone** | *beta* |
| `twoviews` | names an object from its points **and** its range-Doppler picture; also in ROS 2 messages (`devices.ros_naming`) | *beta* |
| `sar` | synthetic-aperture imaging by backprojection | **stable** |
| `ambiguity` | staggered-PRF unwrapping, ambiguity function | **stable** |
| `calibration` | receive-channel calibration from a reference target (fixed or moving), or blind from many detections (Toeplitz, Paulraj & Kailath; *beta*) | **stable** |
| `budget` | radar equation, noise, processing gain, Albersheim, detectability factor, max range per target type | **stable** |
| `detection_theory` | exact Pd vs SNR for Swerling 0–4 (coherent/non-coherent), ROC, required SNR (exact + Shnidman), integration and fluctuation loss, M-of-N | **stable** |
| `simulate` | raw data for every radar type (motion, folding, blind range, 3-D, MIMO) | **stable** |
| `pipeline` | `RadarPipeline`: raw frame → detections, with pluggable stages | **stable** |
| `registry` | register your own clutter / CFAR / angle / detection-filter stage | **stable** |
| `bench` | score a chain against truth (Pd, false alarms, range / velocity / angle RMSE), A/B compare | **stable** |
| `metrics` | match detections and tracks to truth; range, velocity and angle errors | **stable** |
| `devices` | adapters for real radars and datasets (see below) | coffee-can: **stable**; others *alpha* |
| `datasets`, `coffeecan`, `aeris10`, `live` | raw-file readers, MIT coffee-can radar, AERIS-10 stream, live DCA1000 capture | coffeecan: **stable**; live *alpha*; others *beta* |
| `plotting` | range–Doppler, range–angle, spectrograms, RTI, SAR, point clouds, tracks | **stable** |
| `view` | open a recording and see what moves: the `radarbench view` command | *beta* |
| `studio` | RadarBench Studio desktop app (A/B testing); its numbers come from the library parts it calls | *beta* |

## Which tracker should I use?

Two trackers turn detections into tracks. **The default is the GNN tracker** (`tracker="gnn"`,
`radarbench.tracking_gnn.GNNTracker`), a port of the Stone Soup tracking framework's global nearest
neighbour tracker. It keeps hold of more objects, people especially, but makes more fake tracks.
**RadarBench's own tracker** (`tracker="radarbench"`, `radarbench.Tracker`, beta) makes fewer fake tracks
and fewer duplicate tracks per car, but loses more people. On the untouched round-3 CARRADA exam
(4 sequences, same detections):

| | pedestrians covered | cyclists | cars | fake tracks per frame | tracks per car |
|---|---|---|---|---|---|
| GNN (default) | 0.88 | 0.89 | 0.94 | 0.33 | 1.69 |
| RadarBench (`carrada.ROBUST_TRACKING`) | 0.73 | 0.87 | 0.87 | 0.20 | 1.00 |

Neither meets the absolute bars (0.90 coverage, 0.1 fake tracks per frame). Pick the GNN when missing
an object is worse than a fake track; pick RadarBench's tracker when fake tracks and duplicates are
worse. Details: [tracking guide, section 11e](tracking.md).

## Conventions

Positive radial velocity = moving **away**. Right-handed frame: `x` right,
`y` along boresight, `z` up; azimuth from boresight, elevation up. Echo phase
`exp(−j2π·fc·τ)`. For FMCW, `fc` is the frequency at the first ADC sample;
velocity and angle use the wavelength at the centre of the sampled sweep
(`FMCW.centre_frequency`, [theory §19](theory.md#19-which-frequency-sets-the-velocity-in-fmcw)).
Simulated noise has unit power per sample.
