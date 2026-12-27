<p align="center">
  <img src="https://raw.githubusercontent.com/fahmeddd/radarbench/main/docs/img/brand/radarbench_logo.png" alt="RadarBench logo: Blip the pixel robot at a lab bench with a wrench and an oscilloscope" width="480">
</p>

# RadarBench — open-source radar toolkit

**Radar signal processing in pure Python and NumPy, from raw samples to tracked objects,
with every result checked against the truth, for range *and* speed.**

<p align="center">
  <img src="https://raw.githubusercontent.com/fahmeddd/radarbench/main/docs/img/studio_ab.gif" alt="Animated RadarBench Studio window: a busy simulated street processed by two chains side by side; range-Doppler maps, CFAR thresholds, a top-down view and a metrics table update frame by frame" width="900">
</p>
<p align="center"><sub>RadarBench Studio comparing the stock CFAR detector (chain A, blue) with a trimmed-mean plug-in (chain B, orange) on the same simulated street: B finds 97 % of the targets, A 82 %.</sub></p>

**New here? → [Start here](https://github.com/fahmeddd/radarbench/blob/main/docs/start_here.md)**:
install, your first A/B comparison and your first ten lines of Python, in five minutes, no radar background needed.

- **Honest labels.** Every part says how far to trust it: *alpha* (runs; numbers not yet trusted),
  *beta* (matches theory and simulation) or **stable** (proven on real radar data, or pure maths).
  The stable parts are being re-audited against a stricter ten-box bar; the evidence is listed
  part by part in [What's proven, and what's not yet](https://fahmeddd.github.io/radarbench/maturity/).
- **Verified methods.** Small, independent, tested building blocks behind one function-style API
  (waveforms, FFTs, CFAR, angle finding, beamforming, tracking, micro-Doppler, SAR, vital signs,
  clutter and interference). Every tutorial runs in the test suite and checks **velocity as well as
  range** against the simulated truth; ported methods are checked against their reference code.
- **Studio A/B.** A desktop app that runs a new algorithm next to the stock one on identical
  frames and scores both against the truth, so you can see whether a change really helps.

**Install.** *No Python:* download RadarBench Studio for Windows, macOS or Linux from the
[Releases page](https://github.com/fahmeddd/radarbench/releases) (see [Install Studio](#install-studio) for the Windows and macOS warnings).
*Python 3.10+:* `pip install radarbench`.

**Created by [Fahim Ahmed](https://github.com/fahmeddd)**, an RF and microwave
engineer. Fahim conceived RadarBench, set its scope and physics conventions,
chose the radars it supports and the checks it must pass, and directed and
reviewed its development. Developed with AI-assisted coding.

- **Radar types:** FMCW, TDM-MIMO FMCW, pulsed (plain, LFM, NLFM, Barker / Frank / P4
  codes), stepped frequency, PMCW (code-division MIMO), CW Doppler
- **Dependency:** NumPy only (matplotlib for plots, PySide6 + pyqtgraph for Studio)
- **License:** MIT · **Python:** 3.10+ · **Version:** 0.5.0
- **Documentation site:** <https://fahmeddd.github.io/radarbench/>
- **Docs in the repository:** [start here](https://github.com/fahmeddd/radarbench/blob/main/docs/start_here.md), [tutorials](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/01_first_frame.md), [theory](https://github.com/fahmeddd/radarbench/blob/main/docs/theory.md),
  [supported radars](https://github.com/fahmeddd/radarbench/blob/main/docs/devices.md), [Studio guide](https://github.com/fahmeddd/radarbench/blob/main/docs/studio.md),
  [SAR guide](https://github.com/fahmeddd/radarbench/blob/main/docs/sar.md), [target injection guide](https://github.com/fahmeddd/radarbench/blob/main/docs/injection.md),
  [real-data results](https://github.com/fahmeddd/radarbench/blob/main/docs/validation.md), [what's proven](https://github.com/fahmeddd/radarbench/blob/main/docs/maturity.md),
  [references](https://github.com/fahmeddd/radarbench/blob/main/docs/references.md)

---

## Quickstart

```bash
pip install radarbench   # NumPy is the only dependency
```

(Extras: `[plot]` for matplotlib
plots, `[studio]` for RadarBench Studio, `[stonesoup]` for the optional Stone Soup tracker
used as a cross-check. To follow the tutorials or contribute, clone
the repository and run `pip install -e ".[dev]"` in its folder.)

Simulate a 77 GHz radar looking down a street, detect what is there, and check
every detection against the truth, for **range and velocity**:

```python
import radarbench as rb

# A 77 GHz car radar (FMCW: frequency-swept "chirps") with 8 receive antennas
radar = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)
street = [rb.Target(range=12, velocity=1.4, angle_deg=-10, snr_db=0, label="pedestrian"),
          rb.Target(range=22, velocity=4.5, angle_deg=20, snr_db=5, label="cyclist"),
          rb.Target(range=30, velocity=-11, angle_deg=5, snr_db=10, label="car")]  # + = moving away
raw = rb.simulate_frame(radar, street, rng=0)       # raw ADC cube, same shape a real radar gives
result = rb.RadarPipeline(radar).process(raw)       # FFTs -> CFAR detection -> angle
truth = [t.at(radar.dwell_time / 2) for t in street]  # where each one was mid-frame
for m, t in zip(rb.match_detections(result.detections, truth), truth):
    print(f"{t.label:<10} range {t.range + m.range_error:6.3f} m (truth {t.range:6.3f})  "
          f"velocity {t.velocity + m.velocity_error:+7.3f} m/s (truth {t.velocity:+7.3f})")
```

```text
pedestrian range 12.004 m (truth 12.004)  velocity  +1.395 m/s (truth  +1.400)
cyclist    range 22.011 m (truth 22.014)  velocity  +4.497 m/s (truth  +4.500)
car        range 29.967 m (truth 29.965)  velocity -11.004 m/s (truth -11.000)
```

Range is right to a few millimetres and velocity to a few millimetres per second,
although each range "bin" of this radar is 19.5 cm wide and each velocity bin
30 cm/s: the pipeline interpolates between bins. Range comes from how long the echo
takes to return; velocity comes from how the echo's phase shifts from one chirp to
the next (the Doppler effect). [Tutorial 1](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/01_first_frame.md)
derives both from scratch. `tests/test_readme_quickstart.py` runs this block and
checks it still prints these numbers.

<p align="center">
  <img src="https://raw.githubusercontent.com/fahmeddd/radarbench/main/docs/img/readme_range_doppler.gif" alt="Animated range-Doppler map: a car approaches the radar over several frames; a detection box follows it, with a caption comparing measured and true range and velocity" width="720">
</p>

The map above is a **range-Doppler map**, the radar's basic picture: distance across,
radial speed up, brightness = echo strength. A car drives towards the radar (negative
velocity) while a pedestrian walks away; each orange box is what the detector found, and
the caption compares the car's measured range and velocity with the truth every frame.
Made by [`scripts/make_readme_gif.py`](https://github.com/fahmeddd/radarbench/blob/main/scripts/make_readme_gif.py).

Every stage is also a function you can call on its own, cv2-style:

```text
rd    = rb.range_doppler(raw, radar)                 # two FFTs
power = rb.noncoherent_power(rd)                     # sum over antennas
hits  = rb.ca_cfar_2d(power, pfa=1e-6, n_integrated=radar.n_rx)
print(rb.functions())                                # the curated top-level API
```

**New to radar?** Start with [Tutorial 1: your first radar frame](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/01_first_frame.md).

---

## Tutorials

All 13 are runnable; `tests/test_docs.py` executes every code block and its
checks of range and velocity against the truth. **Open in Colab** runs a
tutorial in your browser with nothing to install (the notebooks in
`notebooks/` are generated from the tutorial pages and add plots).

| # | Tutorial | You learn | Run it |
|---|---|---|---|
| 1 | [Your first radar frame](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/01_first_frame.md) *(beta)* | range from beat frequency, velocity from phase steps, checking against truth | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/01_first_frame.ipynb) |
| 2 | [Range-Doppler and CFAR](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/02_range_doppler_cfar.md) *(stable, re-audit pending)* | noise statistics, CA/OS-CFAR, clutter removal, masking | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/02_range_doppler_cfar.ipynb) |
| 3 | [Angle finding and point clouds](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/03_angle_point_clouds.md) *(beta)* | phase across antennas, beamforming, MUSIC, 3-D clouds, DBSCAN | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/03_angle_point_clouds.ipynb) |
| 4 | [Tracking](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/04_tracking.md) *(beta)* | alpha–beta and Kalman filters, recovering 2-D velocity | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/04_tracking.ipynb) |
| 5 | [Micro-Doppler classification](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/05_micro_doppler.md) | rotor blade-tip speed and flashes, spectrograms, a classifier | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/05_micro_doppler.ipynb) |
| 6 | [The MIT coffee-can radar](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/06_coffee_can.md) | Doppler, ranging and SAR modes from sound-card WAV files | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/06_coffee_can.ipynb) |
| 7 | [Reading a real recording](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/07_real_recordings.md) *(alpha)* | AERIS-10, TI DCA1000 and CW-module WAV files, known-target checks | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/07_real_recordings.ipynb) |
| 8 | [Writing a Studio plug-in](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/08_studio_plugin.md) *(alpha)* | A/B testing a new CFAR against the stock one | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/08_studio_plugin.ipynb) |
| 9 | [Synthetic aperture radar (SAR)](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/09_sar.md) | images from a moving radar: backprojection vs omega-k, moving targets, autofocus | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/09_sar.ipynb) |
| 10 | [Injecting synthetic targets](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/10_injection.md) *(beta)* | add known-truth targets to a real recording; score detection, range AND velocity; Pd vs SNR; ADC clipping | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/10_injection.ipynb) |
| 11 | [Clutter and multipath](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/11_clutter_multipath.md) *(beta)* | ground, sea and rain clutter vs the radar equation; why spiky clutter multiplies CFAR false alarms; MTI; a target found in clutter with range AND velocity vs truth; two-ray multipath: fading at predicted ranges, low-angle elevation error, roughness, Brewster | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/11_clutter_multipath.ipynb) |
| 12 | [Beamforming](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/12_beamforming.md) *(beta)* | beam patterns, beamwidth and grating lobes; tapers and nulls; adaptive MVDR and the Reed-Mallett-Brennan snapshot rule; a target under a 30 dB interferer recovered with range AND velocity vs truth; beam squint vs true time delay | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/12_beamforming.ipynb) |
| 13 | [Vital signs](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/13_vital_signs.md) | chest displacement from phase (λ/4π); DC/I-Q imbalance by circle/ellipse fit; breathing and heart rate and beat intervals vs truth, chest velocity vs truth; breathing harmonics posing as heartbeats; FMCW chest-bin pick next to a stronger wall; not a medical device | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/13_vital_signs.ipynb) |

---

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
Details and what would move each part up: **[What's proven, and what's not yet](https://fahmeddd.github.io/radarbench/maturity/)**.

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
| `validation` | the real-data checks behind the stable tags | **stable** |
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
| `datasets`, `coffeecan`, `aeris10`, `live` | raw-file readers, MIT coffee-can radar, AERIS-10 stream, live DCA1000 capture | coffeecan: **stable**; others *alpha* |
| `plotting` | range–Doppler, range–angle, spectrograms, RTI, SAR, point clouds, tracks | **stable** |
| `studio` | RadarBench Studio desktop app (A/B testing); its numbers come from the library parts it calls | *alpha* |

---

### Which tracker should I use?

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
worse. Details: [tracking guide, section 11e](https://github.com/fahmeddd/radarbench/blob/main/docs/tracking.md).

## Supported radars

Device adapters read files (and some live streams) from: **TI mmWave** boards
(DCA1000 raw ADC and the UART demo output), **Infineon BGT60**, **Acconeer
A121**, the **Analog Devices CN0566 Phaser**, **AERIS-10**, **OmniPreSense
OPS24x**, CW Doppler modules through a sound card (HB100, CDM324), the **MIT
coffee-can radar**, SDR recordings in **SigMF**, ROS 2 bags, generic **CSV** detection lists,
simulations saved from **RadarSimPy**, and public datasets (nuScenes,
View-of-Delft, RadarScenes, Oxford Radar RobotCar, CARRADA / RADDet maps).

The full list, file formats, settings and what to check first on real
hardware: **[Supported radars](https://github.com/fahmeddd/radarbench/blob/main/docs/devices.md)**.

> **Hardware status (alpha):** every adapter was written from vendor documentation and
> tested with files built in that format. Only the **MIT coffee-can** readers have been checked
> against real recordings (MIT's own); **every other reader is alpha** (`hardware_verified = False`)
> until a real file from that radar has been read. Check
> range *and* velocity (including its sign) on a known target before trusting
> a new radar — [Tutorial 7](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/07_real_recordings.md) shows how.

---

## RadarBench Studio

![RadarBench Studio: chain A (cell-averaging CFAR) against chain B (trimmed-mean CFAR plug-in) on a crowded street](https://raw.githubusercontent.com/fahmeddd/radarbench/main/docs/img/studio/01_scenario_ab.png)

Studio runs two processing chains on exactly the same frames and scores both
against the truth: probability of detection, false alarms, range error,
**velocity error (Doppler vs truth)**, angle error and time per frame. Above:
a trimmed-mean CFAR plug-in (chain B) finds all 11 movers on a crowded street,
where the stock cell-averaging CFAR (chain A) loses two weak targets to
stronger neighbours, with the same false-alarm rate.

```bash
pip install "radarbench[studio]"
# from a source checkout (the plug-in file lives in examples/plugins/):
radarbench-studio --scenario crowded_street_77ghz --plugin examples/plugins/trimmed_mean_cfar.py --b cfar=trimmed_mean
radarbench-studio --batch ...        # same comparison without a window (CI)
```

Studio is **alpha**. It fits screens from a 1024-pixel laptop (including a Dell XPS at Windows'
150 % scaling) to 4K, has two looks (**View > Theme**: Modern, or a green-phosphor Apple II
terminal), and Blip, the mascot, explains each result in plain words.

### Install Studio

**No Python needed:** go to the [Releases page](https://github.com/fahmeddd/radarbench/releases),
download the file for your computer under **Assets**, and install it like any app. Each file
holds its own copy of Python, NumPy, SciPy, Qt and RadarBench (downloads, measured: Windows
about 82 MB, Apple-silicon Mac about 91 MB, Intel Mac about 101 MB, Linux about 154 MB).
The `RadarBenchStudio-v*.zip` files on the same page are the bare app folder: no installer,
and no SciPy inside. Most people want the files below.

- **Windows:** `...-windows-x64-setup.exe`. If Windows says *"Windows protected your PC"*, click
  **More info**, then **Run anyway** (the app is not code-signed). It installs for you only, with a
  Start-menu entry and an uninstaller.
- **macOS:** `...-macos-arm64.dmg` (Apple silicon) or `...-macos-x64.dmg` (Intel). Drag the app to
  Applications. The first time, **right-click it > Open**, or (macOS 15 and later) try once and
  then click **System Settings > Privacy & Security > Open Anyway**.
- **Linux:** `...-linux-x64.tar.gz`. Unpack, run `./RadarBenchStudio/RadarBenchStudio`, or
  `./install.sh` for a menu entry.

**Programmers:** `pip install "radarbench[studio]"` as above. Step by step, with every warning
explained: [Studio guide, section 2](https://github.com/fahmeddd/radarbench/blob/main/docs/studio.md#2-install-and-launch).

Write your own stage as a small Python file: [Tutorial 8](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/08_studio_plugin.md)
and the [Studio guide](https://github.com/fahmeddd/radarbench/blob/main/docs/studio.md).

---

## Verified behaviour

What the test suite and tutorials check, on simulated data with an ideal,
calibrated array unless stated. Velocity is always checked next to range.
Results on **real recordings** (KTH/SAAB, Glasgow, RadarScenes, a clinical
vital-signs set, raw TI AWR1843 car-radar data and MIT's coffee-can files) are on
[RadarBench on real data](https://fahmeddd.github.io/radarbench/validation/).

| Check | Range | Velocity (Doppler vs truth) | Other |
|---|---|---|---|
| FMCW, pulsed and CW radars, single target | error < 0.3 range bin | error < ¼ Doppler bin, same sign for every radar type (+ = moving away) | angle < 1° |
| 77 GHz FMCW pedestrian (tutorial 1) | 0.7 cm (bin 19.5 cm) | 0.2 cm/s (bin 30 cm/s) | — |
| Wide sweep, 60 GHz + 4 GHz (tutorial 1, theory §19) | — | exact with the centre-of-sweep wavelength; using the start frequency would read 3.3 % fast | — |
| CFAR (tutorial 2) | cyclist, car and a masked child all within 0.03 m | within 0.04 m/s | measured Pfa 1.1 × 10⁻³ for 10⁻³ requested |
| 3-D point cloud, 8 × 4 array on a pole (tutorial 3) | pedestrian centroid 3 cm, car 1.1 m (corners seen unequally) | cluster velocity within 1 cm/s | MUSIC splits sources 7° apart that beamforming merges |
| EKF tracker, crossing car + pedestrian (tutorial 4) | tracks within a few cm | radial velocity rms ≈ 1 cm/s; **full 2-D velocity within 4 cm/s** although Doppler sees only the radial part | — |
| TDM-MIMO, 3 TX × 4 RX | — | Doppler-induced phase compensated (else a 5 m/s target's angle is ~3.5° off) | 12 virtual channels |
| Micro-Doppler, 24 GHz CW (tutorial 5) | — | drone body within one 0.49 m/s bin; rotor band reaches the 52 m/s blade-tip speed (within 2–3 m/s) | blade flash 138 Hz vs 140 Hz predicted |
| Coffee-can radar via WAV (tutorial 6) | SAR peaks at the true positions; two targets 1.5 m apart at 40 m separated (theory 1.0 m) | Doppler speed 12.00 vs 12 m/s; walker range rate 1.003 vs 1.000 m/s | wall removed by 2-pulse canceller |
| AERIS-10 stream (tutorial 7) | reported at the 24 m bin centre | 55.00 vs 55 m/s, unwrapped from two staggered PRFs (each alone folds above 43 m/s) | hardware Doppler sign unconfirmed (`doppler_sign`) |
| TI DCA1000 file (tutorial 7) | 6.012 vs 6.000 m | +0.899 vs +0.900 m/s | angle −10.0° vs −10° |
| CW module I/Q WAV (tutorial 7) | — | +1.500 vs +1.500 m/s, sign correct | — |
| Toolbox | — | staggered PRFs unwrap 63 m/s from readings that each fold below 20 m/s | Taylor/Chebyshev windows hit −35/−60 dB; calibration removes 30° channel phase errors |
| Classifier (tutorial 5) | — | — | ~90 % on simulated drone/bird/person/vehicle (chance 25 %); **on real KTH/SAAB recordings 0.85 balanced accuracy per 15 ms, 0.96 per second** |
| Ego speed on a real car (RadarScenes) | — | median error 1–2 cm/s per scan; four radars combined, no scan off by > 0.5 m/s | — |
| Heart rate on real people (clinical 24 GHz CW vs ECG) | — | — | 91 % of 20 s windows within 5 beats/min, no double-rate errors |
| Full chain on real raw ADC (TI AWR1843 vs camera truth) | pedestrian found 100 % of frames (chance 22 %), held-out cyclist 79 % (chance 0.4 %); within ~0.4 m | Doppler within 0.04 m/s of the labelled range rate, sign right 94–97 % | angle within 1–3.5° |
| Angle methods on real raw ADC (same data) | — | — | all nine (Bartlett to ESPRIT) within +1.1 to +2.9° of the camera; a calibration fitted on one recording cuts ESPRIT's extra offset from 0.73° to 0.10° on another |
| Tracking on real raw ADC, everything at its defaults (detections grouped first) *(beta)* | pedestrian / cyclist / car: tracked in 100 / 98 / 81 % of the frames the detector saw them, 1.2 / 1.5 / 1.5 tracks on the object; 5.6–6.6 tracks per frame off the labelled object (some are real, unlabelled objects) | person and cyclist within 0.03 / 0.06 m/s of the camera's range rate, sign right 95–96 % (car: 0.54 m/s, only 39 moving frames) | — |
| CFAR false alarms on real 77 GHz maps (CARRADA) | CA / OS / log: 0.86x / 0.88x / 1.06x the design rate of 1e-2, with the maps' noise averaging measured from the data | — | 99–100 % of labelled movers found (chance 52–54 %) |
| CFAR on real raw receiver noise (TI AWR1843), `equalise=True` *(beta)* | three method recordings (26.3 M noise-only cells), CA / OS / log: 1.13 / 1.14 / 1.15x the design rate at 1e-4, 2.01 / 1.82 / 1.94x at the default 1e-6; plain CA 6.85x and 33.8x on the same cells | — | recording kept untouched for these rates (8.5 M cells): 1.10 / 1.14 / 1.10x at 1e-4, 1.66 / 2.13 / 1.42x at 1e-6 |
| Two objects closer than a beamwidth, real raw ADC vs camera *(beta)* | 246 pairs (19 distinct object pairs), median 5.5° apart, beam 14.3° | — | both angles within 3°: IAA + split-start ML 0.64 (95 % CI 0.58–0.70), ESPRIT 0.54, MUSIC 0.23, Bartlett 0.01; chance ≤ 0.07 |
| Tracking with merging and sidelobe blanking, CARRADA / TI AWR1843 / RadarScenes *(beta)* | 1.00–1.17 tracks per object (buses, trucks 1.6–1.9); tracks on nothing 0.04–0.17 per frame on held-out CARRADA (was 0.21–0.61), 0.33–0.66 per scan on RadarScenes (was 1.8–2.3) | TI: within 0.02–0.05 m/s of the camera's range rate, sign right 95–97 % | coverage below the 90 % bar for several people/cyclist sequences (61–71 %), RadarScenes (52–81 %) and the TI car (30 %) |

---

## Known limitations

- **Much is still beta or alpha, and "stable" is being re-audited.** Only part of RadarBench has been
  checked on real recorded data. The main processing chain, the angle methods and channel calibration
  have been checked on real 77 GHz data (TI AWR1843 raw ADC with camera truth); the camera truth is
  coarse (tenths of a metre). Apart from the default GNN tracker (stable as a verified port of Stone
  Soup's GNN) and the angle ports (stable as verified ports of doatools.py, Acoular CLEAN-SC and
  pyroomacoustics SRP-PHAT) and the single-target filters (stable as a verified port of FilterPy; opt-in),
  all re-checked in a separate pass on 16 December 2026, after they were written, and `roadusers`, `points3d`, `platform` and `egomotion` (final exams of 22 December 2026), none of the stable parts has yet had an
  untouched final-exam dataset or a separate check that re-derived its numbers, so each is marked
  *re-audit pending*.
- **CFAR is stable, re-audit pending, on one radar, with the bar set after the results** (the single exception, 16 Dec 2026). With `equalise=True`
  (`PipelineSettings(cfar_equalise=True)`), measured looks and balanced channels it holds its design
  false-alarm rate within 2x (upper 95 % limits included, at most 1.41x) at 1e-3, 1e-4 and 1e-5 on an
  untouched exam of TI AWR1843 raw noise, but only with the radar's own mover checks defining the noise
  cells (labels alone: 3.4-5.0x at 1e-5). The bar was moved to those rates, and the second-radar
  requirement dropped, after the exams (16 Dec 2026, owner decision). The separate check recommends
  *stable, re-audit pending* (box 1 open); that needs the owner to approve an exception to the rule that
  only parts stable before the ladder may be *re-audit pending*. Other
  radars are not validated. At the default 1e-6 it reads 2.1x (reported, not validated). Without
  `equalise=True` (the default) an uneven noise floor makes CFAR run 7-34x hot on raw data, which also
  applies to the stable processing chain.
- **Separating two objects closer than a beamwidth is beta.** On real recordings the best method gets
  both angles within 3° for 64 % of pairs, but only with a channel calibration and larger snapshots than
  the default, from just 19 distinct object pairs; source counting (MDL) over-counts people.
- **RadarBench's own tracker is beta** (the default GNN tracker is stable only as a verified port: its
  real-data performance misses the absolute bars too, with about 3-9x the false-track limit). With merging and sidelobe blanking it makes about one track per object, but
  buses and trucks still get 1.6–1.9, and it follows people and cyclists in only 61–71 % of the frames
  where the detector sees them in several sequences (the bar is 90 %). With everything at its defaults it
  keeps 5–7 tracks per frame off the one labelled object on the TI recordings, and on CARRADA's
  range-Doppler maps the default grouping (`uncertainty="spread"`) leaves 0.3–5.6 tracks on nothing per
  frame unless merging and blanking are turned on.
- **Only two device readers are hardware-verified:** the MIT coffee-can readers, on MIT's own
  recordings. Every other reader, the live DCA1000 capture, the RadarSimPy bridge, the GPU engine and
  RadarBench Studio are alpha: they run, but have never met real hardware (see [Supported radars](#supported-radars)).
- **Simulated point targets have a fixed radar cross-section,** with no Swerling-style fluctuation;
  3-D shapes glint as they turn, but leave out edge diffraction. Clutter (ground, sea, rain), two-ray multipath, interference and moving or scanning
  radars can be added as effects, but their realism has not been compared with real recordings.
- **Zero-velocity blind zone:** static-clutter removal also deletes anything
  at zero radial velocity — a hovering drone's body, a person crossing exactly
  sideways. Rotor micro-Doppler survives; turn clutter removal off when needed.
  On real CARRADA recordings this is the main reason the tracker misses objects
  (people walking across the radar's view).
- **Flat antenna element pattern;** MIMO is time-division (TDM) or code-division (PMCW); no DDMA
  or BPM.
- **Tracker** works in the range–azimuth plane, does not unwrap aliased
  velocity (open issue [#23](https://github.com/fahmeddd/radarbench/issues/23)), and skips detections
  without range (CW).
- **Range sidelobes:** strong targets show matched-filter or window sidelobes
  (Barker −22 dB, Hann-tapered LFM ≈ −30 dB) that a CFAR can detect as extra
  targets at the target's own speed.
- **Coffee-can sweep band is a parameter** (default 2.402–2.495 GHz, from the course's scripts): measure
  your unit's sweep; it sets the range scale.
- **Speed:** NumPy by default; the Numba engine (`pip install "radarbench[fast]"`) speeds up OS-CFAR
  and SAR backprojection, and a GPU engine (CuPy) exists but is alpha. OS-CFAR calibrates its
  threshold once per process (seconds to tens of seconds), then runs ~0.1 s per 128 × 256 frame;
  CA-CFAR is faster. SAR offers backprojection (exact, slowest), omega-k and polar-format imaging.
- **Real-data results have weak spots,** all listed on [RadarBench on real data](https://fahmeddd.github.io/radarbench/validation/):
  telling sitting from standing (Glasgow) is near chance; for two of the ten people in the vital-signs
  data the heart rate reads about 3 beats/min high in a quarter of windows while marked "good"; and
  beat-to-beat timing (60 ms RMS) is less precise than the dataset authors' own processing.

---

## Conventions

Positive radial velocity = moving **away**. Right-handed frame: `x` right,
`y` along boresight, `z` up; azimuth from boresight, elevation up. Echo phase
`exp(−j2π·fc·τ)`. For FMCW, `fc` is the frequency at the first ADC sample;
velocity and angle use the wavelength at the centre of the sampled sweep
(`FMCW.centre_frequency`, [theory §19](https://github.com/fahmeddd/radarbench/blob/main/docs/theory.md#19-which-frequency-sets-the-velocity-in-fmcw)).
Simulated noise has unit power per sample.

---

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q tests          # every test checks a physics prediction
python -m pytest -q -m "not slow and not realdata" tests   # quick tier while you work (CONTRIBUTING.md)
pip install -e ".[docs]" && mkdocs build --strict   # the documentation site
```

Examples in `examples/` (run from the repository folder): `toolbox_tour.py`, `asterix_in_out.py`,
`coffee_can.py`, `all_radars.py`, `point_cloud_3d.py`,
`micro_doppler_classify.py`, `track_targets.py`, `real_data.py`, and Studio
plug-ins in `examples/plugins/`. See [CONTRIBUTING.md](https://github.com/fahmeddd/radarbench/blob/main/CONTRIBUTING.md),
and [ROADMAP.md](https://github.com/fahmeddd/radarbench/blob/main/ROADMAP.md) for what's coming next.

---

## How it was made

RadarBench is Fahim Ahmed's project. He defined what it should be (an open-source
radar toolkit for learning and testing radar processing), which radars and recordings it must work with, the conventions it
follows, and the standard it is held to: every result checked against physics,
with velocity verified alongside range. Development was AI-assisted.

The test suite, the "verified behaviour" table above and the
[real-data page](https://fahmeddd.github.io/radarbench/validation/) say exactly what has been checked.
Parts are proven on real recordings from public datasets and MIT's coffee-can radar, but none yet on
radar hardware of the project's own, so most of the processing chain is still **beta**. Bug reports,
reviews and real recordings with known truth are very welcome.

## Meet Blip

<img src="https://raw.githubusercontent.com/fahmeddd/radarbench/main/docs/img/brand/radarbench_mascot.png" alt="Blip, the RadarBench mascot" width="128" align="right">

Blip is RadarBench's mascot: a little lab robot with a radar dish for a head
and a screen for a face, working at a test bench with a wrench in hand and an
oscilloscope showing a radar return. That's what RadarBench is for: putting
radar processing on the bench to build, measure and test it. The logo, icon
and social card are in [docs/img/brand](https://github.com/fahmeddd/radarbench/tree/main/docs/img/brand) and are covered by the
same MIT license as the code.

## Acknowledgements

RadarBench builds on other people's work, credited in detail in
[docs/references.md](https://github.com/fahmeddd/radarbench/blob/main/docs/references.md):

- **The MIT coffee-can radar** course by Gregory L. Charvat and colleagues
  (MIT Lincoln Laboratory, MIT OpenCourseWare RES.LL-003, CC BY-NC-SA). No
  course files are included in this repository.
- **AERIS-10**, the open-source pulsed-LFM phased-array radar by Nawfal Motii
  (MIT license), for its documented data format.
- **OpenRadar** by PreSense, whose TI DCA1000 data format we studied; our
  reader is an independent implementation.
- **Stone Soup**, the Stone Soup tracking framework (https://github.com/dstl/Stone-Soup,
  MIT licence): `radarbench.tracking_gnn` is a port of its global nearest neighbour
  tracker (version 1.9.1), adapted with credit; its licence notice is in
  [THIRD_PARTY_LICENSES](https://github.com/fahmeddd/radarbench/blob/main/THIRD_PARTY_LICENSES).
- **doatools.py** by Mianzhi Wang (https://github.com/morriswmz/doatools.py, MIT licence):
  `radarbench.angle_doatools` ports its direction finding methods (MUSIC, root-MUSIC, ESPRIT,
  Min-Norm, MVDR, CML, AML, WSF, spatial smoothing, MDL/AIC) and Cramér–Rao bounds.
- **Acoular** by the Acoular Development Team (https://github.com/acoular/acoular, BSD 3-Clause
  licence): `radarbench.angle_cleansc` ports its CLEAN-SC deconvolution.
- **pyroomacoustics** by EPFL-LCAV, Robin Scheibler and contributors
  (https://github.com/LCAV/pyroomacoustics, MIT licence): `radarbench.angle_srp` ports its SRP-PHAT.
  These three ports are checked against the libraries' own outputs (docs/validation.md, section 11);
  their licence notices are in THIRD_PARTY_LICENSES.
- **asterix-specs** by Zoran Bošnjak and contributors
  (https://github.com/zoranbosnjak/asterix-specs, BSD 3-Clause licence): the item layouts in
  `radarbench.devices.asterix` are made from its definitions of EUROCONTROL's public standard.
- **FilterPy** by Roger R. Labbe Jr (https://github.com/rlabbe/filterpy, MIT licence):
  `radarbench.filters_filterpy` ports its Kalman, extended and unscented Kalman, IMM and g-h
  (alpha-beta) filters and its process-noise helpers (version 2.0.0), checked against FilterPy itself
  (docs/validation.md, section 12); its licence notice is in THIRD_PARTY_LICENSES. Roger Labbe's book
  *Kalman and Bayesian Filters in Python* is the best free introduction to these filters.
- **Published measurements** used by the simulators (Barbosa et al.,
  Semkin et al., Ritchie et al. / UCL NetRAD, Pennycuick, MITRE gait studies)
  and the **textbooks** behind the standard methods (Richards, Skolnik,
  Rohling, Schmidt, Roy & Kailath, Carrara/Goodman/Majewski, Bar-Shalom and
  others).
- **Manufacturer documentation** from Texas Instruments, Infineon, Acconeer,
  OmniPreSense and Analog Devices for the device readers.
- **Public datasets** used to test RadarBench on real data: KTH/SAAB 77 GHz
  (people, birds, multirotors), the University of Glasgow human-activity set,
  RadarScenes, the clinical radar vital-signs dataset by Schellenberger et
  al., and the raw-ADC automotive dataset by Xiangyu Gao et al. (none are included in this repository; see the real-data page for licences).
- **Contributors:** [ShashankS1011](https://github.com/ShashankS1011) (log-CFAR, CSV
  detection reader, speed-limit warning, truth overlays, report units, doc examples,
  Tutorial 1 exercise), [kanalia7355](https://github.com/kanalia7355) (Oxford Radar
  RobotCar reader, velocity unfolding from a speed hint),
  [madireis](https://github.com/madireis) (CSV detection writer) and
  [jay23606](https://github.com/jay23606) (Blackman-Harris and Nuttall windows).
  Thank you!

## How to cite

If RadarBench helps your work, please cite it:

```bibtex
@software{radarbench,
  author  = {Ahmed, Fahim},
  title   = {{RadarBench}: an open-source radar signal-processing toolkit in Python},
  year    = {2026},
  version = {0.5.0},
  url     = {https://github.com/fahmeddd/radarbench},
  license = {MIT},
  note    = {AI-assisted development}
}
```

GitHub's "Cite this repository" button uses [CITATION.cff](https://github.com/fahmeddd/radarbench/blob/main/CITATION.cff).

The methods are textbook and published ones; please also cite the original
sources listed in [docs/references.md](https://github.com/fahmeddd/radarbench/blob/main/docs/references.md) for the specific
methods and measured parameters you rely on.
