# What's proven, and what's beta

RadarBench marks every part as **stable** or **beta**:

- **Stable**: checked against real recorded data with a known truth or a published reference (see
  [RadarBench on real data](validation.md)), or pure mathematics checked against published
  closed-form results.
- **Beta**: checked against theory and RadarBench's simulator, with range *and* velocity compared
  to the truth, but not yet run on a real radar's recording and compared with an independent
  truth. Beta does not mean "probably wrong"; it means "not yet proven outside simulation".

Each beta part says what would prove it. If you have the hardware or data to do that check,
please [open an issue](https://github.com/fahmeddd/radarbench/issues/new/choose): that is the
most valuable contribution there is.

In Python: `radarbench.maturity.status("tracking")` returns `"stable"` or `"beta"`.
This page is generated from `radarbench/maturity.py`.

## Stable (24)

| Part | Where | Evidence |
|---|---|---|
| FMCW waveform model | `radarbench.waveforms.FMCW` | Real FMCW recordings at 77 GHz (KTH/SAAB), 5.8 GHz (Glasgow) and 2.4 GHz (MIT coffee-can): a fixed reflector's Doppler is unbiased to 3 mm/s (1/50 of a velocity bin). |
| CW Doppler waveform model | `radarbench.waveforms.CWDoppler` | Clinical 24 GHz CW recordings (vital signs vs ECG) and the MIT coffee-can radar's Doppler mode. |
| Signal processing (windows, FFTs, static-clutter removal) | `radarbench.processing` | Used on every real recording above; fixed-reflector Doppler bias 3 mm/s (KTH/SAAB). |
| Micro-Doppler spectrograms, features and classifiers | `radarbench.microdoppler` | KTH/SAAB people/birds/multirotors/reflector: balanced accuracy 0.85 per 15 ms, 0.96 per second; Glasgow activities 0.62 (people the classifier never saw). |
| Machine-learning datasets and classifiers | `radarbench.ml` | Classifiers scored on KTH/SAAB, Glasgow and RadarScenes (road users, balanced accuracy 0.73). |
| Ego-motion (the radar's own speed) | `radarbench.egomotion` | RadarScenes: median error 1-2 cm/s per scan; four radars combined, no scan off by more than 0.5 m/s; stationary/moving per detection agrees with the dataset in 97-99 %. |
| Vital signs (breathing, heart rate) | `radarbench.vitals` | Clinical 24 GHz radar vs ECG: 91 % of 20 s windows within 5 beats/min, no double-rate errors. Research and education only, not a medical device. |
| MIT coffee-can radar (WAV reader and processing) | `radarbench.coffeecan` | MIT's own ranging, Doppler and SAR recordings reproduce MIT's published figures. |
| SAR imaging (rail SAR) | `radarbench.sar` | MIT's coffee-can SAR recording reproduces MIT's published image (7 of 8 bright spots within 2 ft). |
| Real-data validation | `radarbench.validation` | This is the evidence: every number on the real-data page comes from it. |
| Detection theory (Swerling, ROC, required SNR) | `radarbench.detection_theory` | Pure maths: matches published closed-form results and Monte-Carlo simulation. |
| Radar equation and link budget | `radarbench.budget` | Pure maths: matches the radar equation and published Albersheim/Shnidman results. |
| Ambiguity function and staggered-PRF unwrapping | `radarbench.ambiguity` | Pure maths: matches closed-form ambiguity functions and the Chinese-remainder unwrapping. |
| Pulse-compression codes | `radarbench.waveforms.codes` | Pure maths: sidelobe levels match the published values for each code family. |
| Truth matching and scores | `radarbench.metrics / radarbench.bench` | Pure bookkeeping, checked by hand-worked examples. |
| Simulator (point targets) | `radarbench.simulate` | Echo delay, Doppler and phase match closed-form physics for every waveform; it is the reference the other parts are tested against. |
| Plugin registry, plotting, RadarBench's own file format | `radarbench.registry / plotting / devices.native` | Tooling with no physical claim; round-trip tested. |
| This stable / beta registry | `radarbench.maturity` | Bookkeeping; tests keep it consistent with the code, the docs banners and the README. |
| Speed-ups: NumPy reference and Numba engine | `radarbench.accel` | Same results as the plain-NumPy reference (bit-exact selections, ~1e-9 relative sums), checked in CI with Numba installed. |
| Processing chain (raw frame to detections) | `radarbench.pipeline` | Real raw ADC from a TI AWR1843 car radar (Gao et al.), default settings, against camera-derived truth: a pedestrian found in 100 % of frames and a held-out cyclist in 79 % (chance 22 % and 0.4 %); range within ~0.4 m (camera depth is coarse), angle within 1-3.5 deg, Doppler within 0.04 m/s of the labelled range rate with the right sign in 94-97 % of moving frames. |
| Peak grouping and sub-bin interpolation | `radarbench.detection` | Part of the chain checked on real raw TI AWR1843 data (see the processing-chain entry): range, angle and Doppler of real people and cyclists agree with camera-derived truth. |
| TDM-MIMO FMCW waveform model | `radarbench.waveforms.TDMMIMO` | Real raw data from a TI AWR1843 (2 transmitters x 4 receivers): angles within 1-3.5 deg and Doppler within 0.04 m/s of camera-derived truth, including the transmitters' time-division phase correction. |
| Device reader: coffeecan-doppler | `radarbench.devices (CoffeeCanDoppler)` | MIT's own recording: identical samples to the proven decoder; the pipeline's median traffic speed (9.25 m/s) agrees with the coffee-can speed tracker (9.08 m/s). |
| Device reader: coffeecan-ranging | `radarbench.devices (CoffeeCanRanging)` | MIT's own recording: identical ramps to the proven coffee-can decoder (whose results match MIT's published figures), including the inverted sync MIT describes. |

## Beta (36)

| Part | Where | Checked so far | What would prove it |
|---|---|---|---|
| CFAR detectors | `radarbench.cfar` | False-alarm rates match exact theory (CA, OS, GO/SO, log-CFAR) in noise and in modelled clutter. The default CA-CFAR finds real moving people and cyclists in raw TI AWR1843 data, but its false-alarm rate on real data is unmeasured (only one object per frame is labelled). | False-alarm rate on a real recording where every object is labelled; the other CFAR variants on real data. |
| Angle finding (beamscan, MVDR, MUSIC, ESPRIT, ...) | `radarbench.angle` | The chain's default (FFT beamscan) agrees with camera-derived angles within 1-3.5 deg on real raw TI AWR1843 data (8-element array, ~14 deg beam). The high-resolution methods match the Cramer-Rao bound in simulation only. | MVDR, MUSIC and ESPRIT on a real multi-antenna recording with targets at measured angles. |
| Beamforming (adaptive nulling, arrays, beam squint) | `radarbench.beamforming` | Nulls, gains and the Reed-Mallett-Brennan rule match theory in simulation. | A real array recording with a known interferer or target directions. |
| Point clouds from raw data | `radarbench.pointcloud` | Positions and velocities match the truth in simulation (classifying real point clouds is stable, see the ML entry). | Point clouds from a real raw recording compared with measured target positions. |
| Tracking (EKF, IMM, adaptive, alpha-beta) | `radarbench.tracking` | On real raw TI AWR1843 data the default tracker follows a pedestrian (100 % of frames) and a cyclist (80 %), with radial velocity within 0.06 m/s of the labelled range rate. But it gives 7-9 confirmed tracks per object (each echo tracked separately), and false tracks could not be measured. | Group detections from one object before tracking, then measure track count and false tracks on a fully labelled real recording. |
| Channel calibration | `radarbench.calibration` | Recovers known gain and phase errors in simulation. | Calibrate a real multi-channel radar on a corner reflector and check the angle error drops. |
| Clutter models (ground, sea, rain) | `radarbench.clutter` | Strength and statistics match published models; realism against real clutter not checked. | Compare simulated clutter statistics with a real clutter recording. |
| Multipath (two-ray) | `radarbench.multipath` | Fade pattern matches the textbook two-ray model. | A real low-elevation target over water or ground showing the predicted fades. |
| Interference from other radars, and its removal | `radarbench.interference` | Burst timing and ghost positions match theory; removal measured in simulation. | A real recording with a second radar nearby. |
| Moving and scanning radars | `radarbench.platform / radarbench.scanning` | Geometry and Doppler of a moving or rotating radar match theory in simulation. | A real moving-radar recording with ground truth (e.g. vehicle odometry). |
| Synthetic target injection | `radarbench.inject` | Injected targets come out at the injected range and velocity in simulation. | Inject into a real recording and compare with a real target of the same kind. |
| Pulsed, stepped-frequency and PMCW waveforms | `radarbench.waveforms` | Checked against theory and the simulator; no real recording from these radar types yet. | A real recording from each radar type with a known target. |
| Raw-file readers and live DCA1000 capture | `radarbench.datasets / radarbench.live / radarbench.aeris10` | Tested on files and network packets built byte for byte from the vendors' documents. | Read a real file (or stream) and find a known target at the right range and velocity. |
| RadarSimPy bridge | `radarbench.devices.radarsimpy` | Tested on arrays built in RadarSimPy's documented layout; RadarSimPy itself is never imported. | Run check_convention() with a real RadarSimPy install. |
| GPU speed-up (CuPy engine) | `radarbench.accel._cupy` | Written to match the NumPy reference; never run on a real NVIDIA GPU in CI. | Run the backend tests on a machine with an NVIDIA GPU and CuPy installed. |
| RadarBench Studio (desktop app) | `radarbench.studio` | Automated tests on Windows, Mac and Linux; layout checked at screen sizes from 1024 px to 4K. | Use by real people on their own computers; report what breaks. |
| Device reader: acconeer-a121 | `radarbench.devices (AcconeerA121)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: adi-phaser | `radarbench.devices (PhaserNPY)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: aeris10 | `radarbench.devices (Aeris10Capture)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: csv-detections | `radarbench.devices (CSVDetections)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: cw-audio | `radarbench.devices (CWAudio)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: cw-audio-speed | `radarbench.devices (CWAudioSpeed)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: infineon-bgt60 | `radarbench.devices (InfineonBGT60)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: infineon-bgt60-fifo | `radarbench.devices (InfineonBGT60Fifo)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: npy_maps | `radarbench.devices (NpyMaps)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: nuscenes_radar | `radarbench.devices (NuScenesRadar)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: omnipresense-ops | `radarbench.devices (OmniPreSenseOPS)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: oxford-radar | `radarbench.devices (OxfordRadar)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: radarscenes | `radarbench.devices (RadarScenes)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: radarsimpy | `radarbench.devices (RadarSimPyFile)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: raw-binary | `radarbench.devices (RawBinary)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: rosbag2 | `radarbench.devices (Rosbag2Radar)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: sigmf | `radarbench.devices (SigMFRadar)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: ti-dca1000 | `radarbench.devices (TIDCA1000)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: ti-uart | `radarbench.devices (TIUart)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |
| Device reader: vod_radar | `radarbench.devices (ViewOfDelftRadar)` | Tested on files built byte for byte from the documented format; never on a real file. | Read a real file from this radar and find a known target at the right range and velocity (including the velocity's sign). |

