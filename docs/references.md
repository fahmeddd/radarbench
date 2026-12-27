# Where the numbers come from

RadarBench's simulators use parameters taken from published measurements wherever
one was available. This page lists each source, what it is used for, and where
the library uses it. Values are paraphrased; see the originals for details.
The processing methods are textbook ones; the last sections list standard
references for them and for the devices used in the tutorials.

## Drone rotors and micro-Doppler

**Barbosa et al., "Use of the Micro-Doppler Effect in Classifying and
Differentiating Drones from Birds", *Journal of Microwaves, Optoelectronics and
Electromagnetic Applications* (SciELO).**
<https://www.scielo.br/j/jmoea/a/bKyX54S8ZjFSX3vYVkgDqdf/>

- Measured rotor rates of 70 rev/s (DJI Phantom 4), 80 rev/s (FIMI X8 SE),
  up to 100 rev/s on a large enterprise quadcopter, and 70 / 140 rev/s (Hercules 500).
- Blade lengths from 10.5 cm (FIMI X8 SE) to 26.6 cm (a large enterprise quadcopter).
- Used for: `microdoppler.DRONE_PRESETS`, and the 70–140 rev/s and 10–27 cm
  ranges in `microdoppler.REAL_RANGES`.
- The Phantom 4 blade radius (0.12 m) comes from its 9.4-inch propeller.

**Ritchie et al., multistatic micro-Doppler measurements of birds and a drone
with the NetRAD S-band radar (UCL).**
<https://discovery.ucl.ac.uk/id/eprint/1492763/1/Radar_2016_Birds_Paper_Final_Draft.pdf>

- Rotor-blade peaks about 10 dB below the drone body return.
- Used for: the default `DroneModel.blade_amplitude` (−10 dB) and the
  −16 to −6 dB blade-level range.

**DST Group TR-3481 (helicopter rotor detection at 9.5 GHz).**
<https://www.dst.defence.gov.au/sites/default/files/publications/documents/DST-Group-TR-3481.pdf>

- Blade flashes last well under a millisecond, so seeing individual flashes
  needs STFT windows of ~0.5–1 ms; longer windows show the averaged rotor band.
- Used for: guidance on `spectrogram(window_len=...)`.

## Drone radar cross section

**Semkin et al., "Compact-Range RCS Measurements and Modeling of Small Drones at
15 GHz and 25 GHz" (arXiv:1911.05926 / 2102.11954).**
<https://arxiv.org/pdf/2102.11954>

- Mean RCS between about −17 dBsm (DJI Mavic Pro) and −7 dBsm (a large
  hexacopter at 25 GHz); DJI Phantom 4 Pro about −15 dBsm at 15 GHz.
- Used for: `rcs_dbsm` in `DRONE_PRESETS`, the RCS range in `REAL_RANGES`, and
  `DroneModel` examples. These were measured at 15/25 GHz; at other frequencies
  treat them as the right order of magnitude only.

## Birds

**Pennycuick, "Wingbeat frequency of birds in steady cruising flight: new data
and improved predictions", *Journal of Experimental Biology* 199 (1996).**
<https://cob.silverchair.com/jeb/article/150/1/171/5695/Predicting-Wingbeat-Frequency-and-Wavelength-of>

- Wingbeat frequency f = 1.08 m^(1/3) g^(1/2) b^(−1) S^(−1/4) ρ^(−1/3), fitted to
  32 species from about 20 g to 5 kg.
- Used for: `microdoppler.pennycuick_wingbeat_hz` and the bird draws in
  `random_model`. The span and wing-area allometry in `bird_from_mass` is an
  approximate textbook scaling, not from this paper; replace it with species
  data for your site.

## People

**Otero, "Application of a continuous wave radar for human gait recognition"
(MITRE, 10.525 GHz CW radar).** <https://mitre.org/sites/default/files/pdf/05_0330.pdf>

- Leg-swing cadence of about 1.8–2 Hz and a walking speed of about 1.4 m/s.
- Used for: `REAL_RANGES["human_step_rate_hz"]` and `["human_speed_mps"]`.

## Public datasets to test against

The simulators are a starting point. These open datasets contain real
measurements of drones and birds:

- Millimetre-wave 60 GHz radar measurements of UAS and birds (IEEE DataPort):
  <https://ieee-dataport.org/open-access/millimeter-wave-60-ghz-radar-measurements-uas-and-birds>
- Zenodo record of radar micro-Doppler data: <https://zenodo.org/records/5511912>

Their formats vary; load them with `datasets.read_raw_cube` (raw ADC) or build
features from their spectrograms with `microdoppler.extract_features`, then
train with `datasets.FeatureSet`.

## MIT coffee-can radar

**MIT OpenCourseWare RES.LL-003, "Build a Small Radar System Capable of Sensing
Range, Doppler, and Synthetic Aperture Radar Imaging" (MIT Lincoln Laboratory,
IAP 2011).**
<https://ocw.mit.edu/courses/res-ll-003-build-a-small-radar-system-capable-of-sensing-range-doppler-and-synthetic-aperture-radar-imaging-january-iap-2011/pages/projects>
and the project notes
<https://ocw.mit.edu/courses/res-ll-003-build-a-small-radar-system-capable-of-sensing-range-doppler-and-synthetic-aperture-radar-imaging-january-iap-2011/12391162c1f8fe2b3e2844a8c5794fde_MITRES_LL_003IAP11_proj_in.pdf>

- 2.4 GHz ISM band, about 10 mW, about 1 km range for a 10 dBsm target.
- XR-2206 triangle modulation with a 20 ms up-ramp (40 ms period) and a sync
  output; laptop sound card records left = sync, right = video; 15 kHz
  anti-alias low-pass.
- Doppler mode: Vtune at DC, sync inhibited, 4410-sample blocks.
- Ranging mode: ramp starts from rising sync edges; 2-pulse canceller; RTI plot.
- SAR mode: 2-inch steps over an 8–10 ft rail, sync blanked while moving.
- Used for: `radarbench.coffeecan` presets, reader and all three modes. The course
  uses the range-migration algorithm for SAR; radarbench uses backprojection
  (`radarbench.sar`), which forms the same image without its approximations.
- Default sweep 2402–2495 MHz (ranging/SAR) and 2495 MHz (Doppler mode), from
  the course's MATLAB processing scripts by Gregory L. Charvat (MIT OCW
  RES.LL-003, CC BY-NC-SA): `read_data_RTI.m` (ISM sweep 2402–2495 MHz, 20 ms
  ramp; its example recording used 2260–2590 MHz) and `read_data_doppler.m`
  (ISM carrier 2495 MHz with Vtune at 3.2 V; example 2590 MHz at +5 V;
  0.25 s blocks). Both scripts note that the recorded input "appears to be
  inverted". RadarBench only reads these parameters; no code was copied.
  Every unit differs, so `f_start`/`f_stop` remain parameters.

Also: Charvat's write-up of the original Lincoln Lab laptop radar,
<https://web.stanford.edu/~kimth/www-mit/radar> (a student's build notes: 44.1 kHz
audio, about 9 ft rail), and IEEE Spectrum's overview,
<https://spectrum.ieee.org/coffeecan-radar>.

## Textbook processing methods

These are the standard references for the methods the library implements and
the tutorials explain. Every method in RadarBench is a generic, published one.

- **Radar signal processing in general** (range/Doppler FFTs, windows, MTI,
  CFAR, pulse compression, ambiguity function): M. A. Richards,
  *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014;
  M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001.
  Used in: `processing`, `cfar`, `waveforms`, tutorials 1–2.
- **FMCW principles** (beat frequency, range resolution, range–Doppler
  coupling): S. Rao, *Introduction to mmWave Sensing: FMCW Radars*, Texas
  Instruments mmWave training series, 2017. Used in: `waveforms.fmcw`, tutorial 1.
  The centre-of-sweep wavelength for velocity (theory §19) is derived from first
  principles in the theory notes.
- **Ordered-statistic CFAR:** H. Rohling, "Radar CFAR thresholding in clutter
  and multiple target situations", *IEEE Trans. Aerospace and Electronic
  Systems* 19(4), 1983. Used in: `cfar.os_cfar_2d`, tutorial 2.
- **Greatest-of / smallest-of CFAR:** G. V. Trunk, "Range resolution of
  targets using automatic detectors", *IEEE Trans. AES* 14(5), 1978; see also
  Richards (above), ch. 7. Used in: `cfar.cfar_1d(method="go"/"so")`,
  tutorial 8.
- **Log-CFAR (cell averaging on log power, i.e. a geometric mean):** Richards
  (above), ch. 7. Used in: `cfar.cfar_1d(method="log")`, `cfar.log_cfar_2d`, and the
  `"log"` pipeline stage (contributed by GitHub user ShashankS1011, PR #14).
- **Albersheim's equation:** W. J. Albersheim, "A closed-form approximation to
  Robertson's detection characteristics", *Proc. IEEE* 69(7), 1981. Used in:
  `budget.albersheim_snr_db`; compared against the exact result in `detection_theory`.
- **MUSIC:** R. O. Schmidt, "Multiple emitter location and signal parameter
  estimation", *IEEE Trans. Antennas and Propagation* 34(3), 1986. Used in:
  `angle.music_spectrum`, tutorial 3.
- **ESPRIT:** R. Roy and T. Kailath, "ESPRIT — estimation of signal parameters
  via rotational invariance techniques", *IEEE Trans. ASSP* 37(7), 1989. Used
  in: `angle.esprit`.
- **MVDR (Capon) beamformer:** J. Capon, "High-resolution frequency-wavenumber
  spectrum analysis", *Proc. IEEE* 57(8), 1969. Used in: `angle.mvdr_spectrum`.
- **MDL source counting:** M. Wax and T. Kailath, "Detection of signals by
  information theoretic criteria", *IEEE Trans. ASSP* 33(2), 1985. Used in:
  `angle.estimate_n_sources`, tutorial 3.
- **DBSCAN:** M. Ester, H.-P. Kriegel, J. Sander and X. Xu, "A density-based
  algorithm for discovering clusters in large spatial databases with noise",
  *Proc. KDD-96*, 1996. Used in: `pointcloud.dbscan`, tutorial 3.
- **Kalman / extended Kalman filter tracking:** Y. Bar-Shalom, X. R. Li and
  T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*,
  Wiley, 2001. Used in: `tracking.Tracker` (EKF, second-order EKF for
  Doppler, coordinated turn, IMM, NEES/NIS consistency checks), tutorial 4,
  [tracking guide](tracking.md).
- **Alpha–beta filter gains:** P. R. Kalata, "The tracking index: a
  generalized parameter for α-β and α-β-γ target trackers", *IEEE Trans. AES*
  20(2), 1984. Used in: `tracking.AlphaBetaFilter`, tutorial 4.
- **Micro-Doppler:** V. C. Chen, *The Micro-Doppler Effect in Radar*, Artech
  House, 2011 (rotor and gait signatures). Used in: `microdoppler`, tutorial 5,
  alongside the measurements listed above.
- **Windows for the DFT** (Hann, Hamming, Blackman, Blackman-Harris, Kaiser; sidelobes and
  losses): F. J. Harris, "On the use of windows for harmonic analysis with the
  discrete Fourier transform", *Proc. IEEE* 66(1), 51–83, 1978. Used in:
  `processing.get_window`, `sar`.
- **Very-low-sidelobe 4-term window (Nuttall):** A. H. Nuttall, "Some windows with
  very good sidelobe behavior", *IEEE Trans. Acoust., Speech, Signal Process.*
  29(1), 84–91, 1981. Used in: `processing.get_window` (`nuttall`).

- **Array processing (angle finding):**
  - H. L. Van Trees, *Optimum Array Processing*, Wiley, 2002. Used in: beamscan, MVDR and the Cramér–Rao bound in `angle`.
  - A. J. Barabell, "Improving the resolution performance of eigenstructure-based direction-finding algorithms", *Proc. IEEE ICASSP*, 1983. Used in: `angle.root_music`.
  - M. Haardt and J. A. Nossek, "Unitary ESPRIT: how to obtain increased estimation accuracy with a reduced computational burden", *IEEE Trans. Signal Processing* 43(5), 1995. Used in: `angle.unitary_esprit`.
  - M. D. Zoltowski, M. Haardt and C. P. Mathews, "Closed-form 2-D angle estimation with rectangular arrays in element space or beamspace via unitary ESPRIT", *IEEE Trans. Signal Processing* 44(2), 1996. Used in: `angle.unitary_esprit_2d`.
  - T. Yardibi, J. Li, P. Stoica, M. Xue and A. B. Baggeroer, "Source localization and sensing: a nonparametric iterative adaptive approach based on weighted least squares", *IEEE Trans. AES* 46(1), 2010. Used in: `angle.iaa_spectrum`.
  - T.-J. Shan, M. Wax and T. Kailath, "On spatial smoothing for direction-of-arrival estimation of coherent signals", *IEEE Trans. ASSP* 33(4), 1985; and S. U. Pillai and B. H. Kwon, "Forward/backward spatial smoothing techniques for coherent signal identification", *IEEE Trans. ASSP* 37(1), 1989. Used in: `angle.spatial_smoothing`.
  - P. Stoica and A. Nehorai, "MUSIC, maximum likelihood, and Cramér–Rao bound", *IEEE Trans. ASSP* 37(5), 1989, and "Performance study of conditional and unconditional direction-of-arrival estimation", *IEEE Trans. ASSP* 38(10), 1990. Used in: `angle.crb_angle_deg`.
  - I. Ziskind and M. Wax, "Maximum likelihood localization of multiple sources by alternating projection", *IEEE Trans. ASSP* 36(10), 1988. Used in: `angle.ml_refine`.
  - B. D. Carlson, "Covariance matrix estimation errors and diagonal loading in adaptive arrays", *IEEE Trans. AES* 24(4), 1988. Used in: `angle.diagonal_loading`.

## Devices used in the tutorials

- **Oxford Radar RobotCar Dataset** (Navtech CTS350-X polar scan PNG format:
  11 metadata columns, encoder size 5600, 4.38 cm range bins): Barnes et al.,
  "The Oxford Radar RobotCar Dataset: A Radar Extension to the Oxford
  RobotCar Dataset", ICRA 2020, and the dataset documentation
  <https://oxford-robotics-institute.github.io/radar-robotcar-dataset/documentation>.
  Used in: `radarbench.devices.oxford_radar`.

- **AERIS-10 / PLFM_RADAR** (open-source 10.5 GHz pulsed radar; USB packet
  format, staggered PRF): <https://github.com/NawfalMotii79/PLFM_RADAR>.
  Used in: `radarbench.aeris10`, tutorial 7.
- **TI mmWave** `.cfg` commands and DCA1000 raw data format: TI's mmWave SDK
  user guide and DCA1000 documentation (links in `radarbench.devices.ti_mmwave`
  and [Supported radars](devices.md)). Used in: tutorial 7.
- **HB100 CW Doppler module** datasheet (10.525 GHz carrier):
  <https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/6360/HB100.pdf>.
  Used in: `radarbench.devices.cw_audio`, tutorial 7.

## Detection theory

- J. I. Marcum, "A statistical theory of target detection by pulsed radar",
  *IRE Trans. Information Theory* IT-6(2), 1960. Used in: `detection_theory` (steady target).
- P. Swerling, "Probability of detection for fluctuating targets", *IRE Trans.
  Information Theory* IT-6(2), 1960. Used in: Swerling cases 1–4.
- J. V. DiFranco and W. L. Rubin, *Radar Detection*, Prentice-Hall, 1968. Used in:
  closed forms for cases 1 and 4.
- D. P. Meyer and H. A. Mayer, *Radar Target Detection*, Academic Press, 1973.
  Used in: case 3 closed form.
- D. A. Shnidman, "Binary integration for Swerling target fluctuations", *IEEE
  Trans. AES* 34(3), 1998. Used in: `optimal_m` comparison.
- D. A. Shnidman, "Determination of required SNR values", *IEEE Trans. AES*
  38(3), 2002. Used in: `shnidman_snr_db`.
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., ch. 6, and
  M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., ch. 2: fluctuating
  targets, integration, detectability factor and fluctuation loss.

## Synthetic aperture radar

Cited in the [SAR guide](sar.md), tutorial 9 and the `radarbench.sar` docstrings.

- M. Soumekh, *Synthetic Aperture Radar Signal Processing with MATLAB
  Algorithms*, Wiley, 1999. Backprojection and the wavenumber (omega-k)
  algorithm. Used in: `sar.backproject`, `sar.omega_k`, tutorials 6 and 9.
- W. G. Carrara, R. S. Goodman and R. M. Majewski, *Spotlight Synthetic
  Aperture Radar: Signal Processing Algorithms*, Artech House, 1995.
- I. G. Cumming and F. H. Wong, *Digital Processing of Synthetic Aperture
  Radar Data: Algorithms and Implementation*, Artech House, 2005.
- C. V. Jakowatz Jr., D. E. Wahl, P. H. Eichel, D. C. Ghiglia and
  P. A. Thompson, *Spotlight-Mode Synthetic Aperture Radar: A Signal Processing
  Approach*, Kluwer, 1996.
- D. E. Wahl, P. H. Eichel, D. C. Ghiglia and C. V. Jakowatz Jr., "Phase
  gradient autofocus — a robust tool for high resolution SAR phase
  correction", *IEEE Trans. Aerospace and Electronic Systems* 30(3), 827–835,
  1994. Used in: `sar` autofocus (`pga`), tutorial 9.
- R. K. Raney, "Synthetic aperture imaging radar and moving targets",
  *IEEE Trans. AES* 7(3), 499–505, 1971. The cross-range shift of a moving
  target used to measure its radial velocity in tutorial 9.
- J. W. Goodman, "Some fundamental properties of speckle", *J. Opt. Soc. Am.*
  66(11), 1145–1150, 1976.
- M. A. Richards, *Fundamentals of Radar Signal Processing* (listed above), and
  F. J. Harris on windows (listed above).
- G. L. Charvat, *Build a Small Radar System Capable of Sensing Range, Doppler,
  and Synthetic Aperture Radar Imaging*, MIT OpenCourseWare RES.LL-003, 2011
  (CC BY-NC-SA); see [MIT coffee-can radar](#mit-coffee-can-radar) above. Its
  example recordings are not bundled with RadarBench.

## Multi-target tracking

Used in: `tracking.Tracker` / `TrackScorer`, the [tracking guide](tracking.md).

- S. Blackman and R. Popoli, *Design and Analysis of Modern Tracking Systems*,
  Artech House, 1999. Track score, M-of-N confirmation, GNN assignment.
- H. A. P. Blom and Y. Bar-Shalom, "The interacting multiple model algorithm
  for systems with Markovian switching coefficients", *IEEE Trans. Automatic
  Control* 33(8), 1988.
- T. E. Fortmann, Y. Bar-Shalom and M. Scheffe, "Sonar tracking of multiple
  targets using joint probabilistic data association", *IEEE J. Oceanic
  Engineering* 8(3), 1983.
- R. J. Fitzgerald, "Development of practical PDA logic for multitarget
  tracking by microprocessor", 1985 (inexpensive approximate JPDA).
- H. A. P. Blom and E. A. Bloem, "Probabilistic data association avoiding
  track coalescence", *IEEE Trans. Automatic Control* 45(2), 2000.
- D. Schuhmacher, B.-T. Vo and B.-N. Vo, "A consistent metric for performance
  evaluation of multi-object filters", *IEEE Trans. Signal Processing* 56(8),
  2008 (OSPA).
- A. S. Rahmathullah, Á. F. García-Fernández and L. Svensson, "Generalized
  optimal sub-pattern assignment metric", *FUSION* 2017 (GOSPA).
- K. Bernardin and R. Stiefelhagen, "Evaluating multiple object tracking
  performance: the CLEAR MOT metrics", *EURASIP J. Image and Video Processing*,
  2008.
- The Stone Soup tracking framework, https://github.com/dstl/Stone-Soup (MIT
  licence), version 1.9.1. `tracking_gnn.GNNTracker` is a port of its global
  nearest neighbour pipeline (`GNNWith2DAssignment`, `DistanceHypothesiser`,
  extended Kalman filter, `MultiMeasurementInitiator`, `UpdateTimeStepsDeleter`);
  its licence notice is in `THIRD_PARTY_LICENSES`. The optional
  `tracking_stonesoup` backend runs Stone Soup itself.

## Ported single-target filters (FilterPy)

Used in: `radarbench.filters_filterpy` and [section 12 of the real-data page](validation.md). The
port is checked against FilterPy's own output; the licence notice is in `THIRD_PARTY_LICENSES`.

- FilterPy, R. R. Labbe Jr, https://github.com/rlabbe/filterpy (MIT licence), version 2.0.0:
  KalmanFilter, ExtendedKalmanFilter, UnscentedKalmanFilter (MerweScaledSigmaPoints,
  unscented_transform), IMMEstimator, GHFilter, GHKFilter, Q_discrete_white_noise,
  Q_continuous_white_noise and the g-h gain helpers. R. R. Labbe Jr, *Kalman and Bayesian Filters
  in Python*, https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python.
- P. R. Kalata, "The tracking index: a generalized parameter for alpha-beta and alpha-beta-gamma
  target trackers", *IEEE Trans. AES* 20(2), 1984 (steady-state alpha-beta gains).
- R. van der Merwe, *Sigma-point Kalman filters for probabilistic inference in dynamic state-space
  models*, PhD thesis, OGI, 2004 (scaled sigma points).
- Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking and
  Navigation*, Wiley, 2001: NEES/NIS consistency (sec. 5.4), steady-state alpha-beta filters
  (sec. 6.5), the IMM estimator (sec. 11.6) and the coordinated-turn model (sec. 11.7).

## Ported angle methods (doatools.py, Acoular, pyroomacoustics)

Used in: `radarbench.angle_doatools`, `radarbench.angle_cleansc`, `radarbench.angle_srp`,
`radarbench.calibration.estimate_calibration_toeplitz` and
[section 11 of the real-data page](validation.md). Each port is checked against the library's own
output; the licence notices are in `THIRD_PARTY_LICENSES`.

- doatools.py, M. Wang, https://github.com/morriswmz/doatools.py (MIT licence), commit 9469db2:
  MUSIC, Min-Norm, root-MUSIC, ESPRIT (LS, TLS, row weights), MVDR, Bartlett, spatial smoothing,
  MDL/AIC, CML, AML and WSF estimators, and the deterministic, stochastic and
  stochastic-uncorrelated Cramér–Rao bounds.
- Acoular, the Acoular Development Team, https://github.com/acoular/acoular (BSD 3-Clause
  licence), version 26.08: CLEAN-SC. P. Sijtsma, "CLEAN based on spatial source coherence",
  *Int. J. Aeroacoustics* 6(4), 2007.
- pyroomacoustics, R. Scheibler, E. Bezzam and I. Dokmanić, "Pyroomacoustics: a Python package
  for audio room simulation and array processing algorithms", *ICASSP* 2018;
  https://github.com/LCAV/pyroomacoustics (MIT licence), version 0.11.0: SRP-PHAT.
- R. Schmidt, "Multiple emitter location and signal parameter estimation", *IEEE Trans.
  Antennas Propag.* 34(3), 1986 (MUSIC). R. Kumaresan and D. W. Tufts, "Estimating the angles of
  arrival of multiple plane waves", *IEEE Trans. AES* 19(1), 1983 (Min-Norm).
- R. Roy and T. Kailath, "ESPRIT: estimation of signal parameters via rotational invariance
  techniques", *IEEE Trans. ASSP* 37(7), 1989.
- M. Viberg and B. Ottersten, "Sensor array processing based on subspace fitting", *IEEE Trans.
  Signal Processing* 39(5), 1991 (WSF). P. Stoica and K. C. Sharman, "Maximum likelihood methods
  for direction-of-arrival estimation", *IEEE Trans. ASSP* 38(7), 1990.
- P. Stoica and A. Nehorai, "Performance study of conditional and unconditional
  direction-of-arrival estimation", *IEEE Trans. ASSP* 38(10), 1990 (the CRBs).
- S. T. Smith, "Statistical resolution limits and the complexified Cramér–Rao bound", *IEEE
  Trans. Signal Processing* 53(5), 2005 (the resolution limit used in section 11).
- A. Paulraj and T. Kailath, "Direction of arrival estimation by eigenstructure methods with
  unknown sensor gain and phase", *ICASSP* 1985 (Toeplitz self-calibration). A. J. Weiss and B.
  Friedlander, "Eigenstructure methods for direction finding with sensor gain and phase
  uncertainties", *Circuits, Systems and Signal Processing* 9(3), 1990 (considered).
- S. U. Pillai and B. H. Kwon, "Forward/backward spatial smoothing techniques for coherent signal
  identification", *IEEE Trans. ASSP* 37(1), 1989.

## Performance / algorithms

Used in: `radarbench.accel` and the [performance guide](performance.md). The
optional backends give results identical to the pure-NumPy code.

- C. A. R. Hoare, "Algorithm 65: Find", *Communications of the ACM* 4(7),
  321–322, 1961. Quickselect: the k-th smallest of N values in O(N) average
  time; used for OS-CFAR's ordered statistic.
- T. S. Huang, G. J. Yang and G. Y. Tang, "A fast two-dimensional median
  filtering algorithm", *IEEE Trans. ASSP* 27(1), 13–18, 1979. Sliding-window
  order statistics that update only the cells entering and leaving the window,
  as the Numba OS-CFAR kernel does with a sorted rank window.
- S. K. Lam, A. Pitrou and S. Seibert, "Numba: a LLVM-based Python JIT
  compiler", *Proc. LLVM-HPC*, 2015. The optional JIT (compiled CPU) backend.
- R. Okuta, Y. Unno, D. Nishino, S. Hido and C. Loomis, "CuPy: a
  NumPy-compatible library for NVIDIA GPU calculations", *LearningSys workshop,
  NIPS* 2017. The optional GPU backend.


## Radar waveforms and pulse compression

Used in: `radarbench.waveforms.codes`, `NLFMPulse`, `SteppedFrequency`, `PMCW`,
and the [waveforms guide](waveforms.md). Every code is recomputed by
`tests/test_waveforms_v2.py` against the property quoted from these sources.

- N. Levanon and E. Mozeson, *Radar Signals*, Wiley, 2004: matched filter,
  ambiguity function and its volume/symmetry properties, LFM range-Doppler
  coupling, stepped-frequency trains, phase codes (Barker, minimum peak sidelobe,
  Frank, P1-P4, Chu) and mismatched filters.
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed.,
  McGraw-Hill, 2014: pulse compression, LFM and phase codes, stepped frequency,
  NLFM by stationary phase, range sidelobes and windows.
- M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001:
  pulse compression, Barker codes, sidelobe reduction.
- R. H. Barker, "Group synchronizing of binary digital systems", in
  *Communication Theory*, Butterworth, 1953 (Barker codes).
- R. L. Frank, "Polyphase codes with good nonperiodic correlation properties",
  *IEEE Trans. Information Theory* 9(1), 43-45, 1963.
- B. L. Lewis and F. F. Kretschmer, "A new class of polyphase pulse compression
  codes and techniques", *IEEE Trans. AES* 17(3), 364-372, 1981 (P1, P2); and
  "Linear frequency modulation derived polyphase pulse compression codes",
  *IEEE Trans. AES* 18(5), 637-641, 1982 (P3, P4).
- D. C. Chu, "Polyphase codes with good periodic correlation properties",
  *IEEE Trans. Information Theory* 18(4), 531-532, 1972; R. L. Frank and S. A.
  Zadoff, *IRE Trans. Information Theory* 8(6), 381-382, 1962 (Zadoff-Chu).
- A. N. Leukhin and E. N. Potekhin, "Binary sequences with minimum peak sidelobe
  level up to length 68", arXiv:1212.4930, 2012 (the MPS table used here), extending
  G. E. Coxson and J. Russo, "Efficient exhaustive search for optimal-peak-sidelobe
  binary codes", *IEEE Trans. AES* 41(1), 2005, and C. J. Nunn and G. E. Coxson,
  "Best-known autocorrelation peak sidelobe levels for binary codes of length 71
  to 105", *IEEE Trans. AES* 44(1), 2008.
- S. W. Golomb, *Shift Register Sequences*, Holden-Day, 1967 (m-sequences and
  their two-valued periodic autocorrelation).
- E. N. Fowle, "The design of FM pulse compression signals", *IEEE Trans.
  Information Theory* 10(1), 61-67, 1964 (stationary-phase NLFM design; our
  iterative spectral correction is a refinement of it).
- M. H. Ackroyd and F. Ghani, "Optimum mismatched filters for sidelobe
  suppression", *IEEE Trans. AES* 9(2), 214-218, 1973 (least-squares mismatched
  filter).
- D. R. Wehner, *High-Resolution Radar*, 2nd ed., Artech House, 1995 (stepped
  frequency: synthetic range profile, range ambiguity, range-Doppler coupling).
- A. Bourdoux, U. Ahmad, D. Guermandi, S. Brebels, A. Dewilde and W. Van Thillo,
  "PMCW waveform and MIMO technique for a 79 GHz CMOS automotive radar", *IEEE
  Radar Conference*, 2016 (PMCW with outer Hadamard code-division MIMO).

## Multipath and surface reflection

Used in `radarbench.multipath` and [the multipath guide](multipath.md).

- M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001, sec. 8.2.
- L. V. Blake, *Radar Range-Performance Analysis*, Artech House, 1986, ch. 6.
- P. Beckmann and A. Spizzichino, *The Scattering of Electromagnetic Waves from Rough Surfaces*, Pergamon, 1963.
- W. S. Ament, "Toward a theory of reflection by a rough surface," *Proc. IRE*, 41(1), 1953.
- A. R. Miller, R. M. Brown and E. Vegh, "New derivation for the rough-surface reflection coefficient and for the distribution of sea-wave elevations," *IEE Proc. H*, 131(2), 1984.
- ITU-R Recommendation P.2040, *Effects of building materials and structures on radiowave propagation*, Table 3.
- L. A. Klein and C. T. Swift, "An improved model for the dielectric constant of sea water at microwave frequencies," *IEEE Trans. Antennas Propag.*, 25(1), 1977.
- D. K. Barton, *Radar System Analysis and Modeling*, Artech House, 2005.
- M. Abramowitz and I. A. Stegun, *Handbook of Mathematical Functions*, 1964, 9.8.1–9.8.2.

## Clutter

Used in `radarbench.clutter` and [the clutter guide](clutter.md).

- M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001 (MTI, clutter).
- M. A. Richards, J. A. Scheer and W. A. Holm, *Principles of Modern Radar: Basic Principles*, SciTech, 2010, ch. 5, 16, 17.
- F. E. Nathanson, *Radar Design Principles*, 2nd ed., McGraw-Hill, 1991.
- V. Gregers-Hansen and R. Mital, "An improved empirical model for radar sea clutter reflectivity," *IEEE Trans. Aerosp. Electron. Syst.*, 48(4), 2012, pp. 3512–3524; NRL/MR/5310--14-9553.
- J. B. Billingsley, *Low-Angle Radar Land Clutter*, SciTech/William Andrew, 2002.
- K. D. Ward, R. J. A. Tough and S. Watts, *Sea Clutter: Scattering, the K Distribution and Radar Performance*, 2nd ed., IET, 2013.
- E. Jakeman and P. N. Pusey, "A model for non-Rayleigh sea echo," *IEEE Trans. Antennas Propag.*, 24(6), 1976.
- R. J. Doviak and D. S. Zrnić, *Doppler Radar and Weather Observations*, 2nd ed., Academic Press, 1993.
- J. S. Marshall and W. M. Palmer, "The distribution of raindrops with size," *J. Meteorology*, 5, 1948.

## Mutual interference between radars

Used in `radarbench.interference` and [the interference guide](interference.md).

- G. M. Brooker, "Mutual interference of millimeter-wave radar systems," *IEEE Trans. Electromagnetic Compatibility*, 49(1), 170-181, 2007.
- M. Kunert, "The EU project MOSARIM: a general overview of project objectives and conducted work," *EuRAD*, 2012.
- M. Goppelt, H.-L. Blöcher and W. Menzel, "Automotive radar - investigation of mutual interference mechanisms," *Advances in Radio Science*, 8, 55-60, 2010.
- M. Toth, P. Meissner, A. Melzer and K. Witrisal, "Analytical investigation of non-coherent mutual FMCW radar interference," *EuRAD*, 2018.
- M. Toth, P. Meissner, A. Melzer and K. Witrisal, "Performance comparison of mutual automotive radar interference mitigation algorithms," *IEEE Radar Conference*, 2019.
- J. Bechter, C. Sippel and C. Waldschmidt, "Bats-inspired frequency hopping for mitigation of interference between automotive radars," *ICMIM*, 2016.
- J. P. Burg, *Maximum Entropy Spectral Analysis*, PhD thesis, Stanford University, 1975; S. M. Kay, *Modern Spectral Estimation*, Prentice Hall, 1988.
- B. Widrow et al., "Adaptive noise cancelling: principles and applications," *Proc. IEEE*, 63(12), 1692-1716, 1975.
- H. T. Friis, "A note on a simple transmission formula," *Proc. IRE*, 34(5), 1946.

## Beamforming and arrays

Used in `radarbench.beamforming` and [its guide](beamforming.md).

* H. L. Van Trees, *Optimum Array Processing*, Wiley, 2002 (patterns, MVDR, LCMV, GSC, loading).
* R. A. Monzingo, R. L. Haupt, T. W. Miller, *Introduction to Adaptive Arrays*, 2nd ed., SciTech, 2011 (sidelobe canceller, SMI).
* R. J. Mailloux, *Phased Array Antenna Handbook*, 3rd ed., Artech House, 2017 (tapers, grating lobes, squint, errors).
* J. Li, P. Stoica (eds.), *Robust Adaptive Beamforming*, Wiley, 2006; J. Li, P. Stoica, Z. Wang, "On robust Capon beamforming and diagonal loading", IEEE Trans. SP 51(7), 2003.
* I. S. Reed, J. D. Mallett, L. E. Brennan, "Rapid convergence rate in adaptive arrays", IEEE Trans. AES 10(6), 1974.
* H. Cox, "Resolving power and sensitivity to mismatch of optimum array processors", JASA 54(3), 1973.
* B. D. Carlson, "Covariance matrix estimation errors and diagonal loading in adaptive arrays", IEEE Trans. AES 24(4), 1988.
* L. J. Griffiths, C. W. Jim, "An alternative approach to linearly constrained adaptive beamforming", IEEE Trans. AP 30(1), 1982.
* D. D. Feldman, L. J. Griffiths, "A projection approach for robust adaptive beamforming", IEEE Trans. SP 42(4), 1994.
* S. A. Vorobyov, A. B. Gershman, Z.-Q. Luo, "Robust adaptive beamforming using worst-case performance optimization", IEEE Trans. SP 51(2), 2003.
* C. L. Dolph, 1946; T. T. Taylor, "Design of line-source antennas for narrow beamwidth and low side lobes", IRE Trans. AP, 1955.
* P. Pal, P. P. Vaidyanathan, "Nested arrays", IEEE Trans. SP 58(8), 2010; "Coprime sampling and the MUSIC algorithm", IEEE DSP Workshop, 2011.
* A. T. Moffet, "Minimum-redundancy linear arrays", IEEE Trans. AP 16(2), 1968.

## Scanning radars

Used in `radarbench.scanning` and [its guide](scanning.md).

* M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001: ch. 2
  (integration of pulses, hits per scan, beam-shape loss) and ch. 8 (phased arrays).
* L. V. Blake, *Radar Range-Performance Analysis*, Artech House, 1986 (beam-shape loss).
* D. K. Barton, *Radar Equations for Modern Radar*, Artech House, 2013 (beam-shape loss,
  coherent and non-coherent integration).
* R. J. Mailloux, *Phased Array Antenna Handbook*, 2nd ed., Artech House, 2005 (beam
  broadening and gain when steered).

## Moving platforms

Used in `radarbench.platform` and [its guide](platform.md).

* M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014,
  ch. 2 and 8 (Doppler as range rate; clutter from a moving platform).
* M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001, ch. 3
  (MTI from a moving platform, clutter spectrum).
* J. Diebel, "Representing Attitude: Euler Angles, Unit Quaternions, and Rotation
  Vectors", Stanford tech. report, 2006 (rotation sequences and their inverses).
* D. H. Titterton and J. L. Weston, *Strapdown Inertial Navigation Technology*, 2nd ed.,
  IET, 2004, ch. 3 (lever arm velocity `omega x r`).
* T. L. Kay and J. T. Kajiya, "Ray Tracing Complex Scenes", SIGGRAPH 1986 (slab method
  for ray-box intersection).
* F. N. Fritsch and R. E. Carlson, "Monotone Piecewise Cubic Interpolation", SIAM J.
  Numer. Anal. 17(2), 1980 (cubic Hermite interpolation).
* J. S. Marshall and W. McK. Palmer, "The distribution of raindrops with size",
  J. Meteorology 5, 1948 (`Z = 200 R^1.6`).

## Ego-motion estimation

Used in `radarbench.egomotion` and [its guide](egomotion.md).

- D. Kellner, M. Barjenbruch, J. Klappstein, J. Dickmann, K. Dietmayer,
  "Instantaneous ego-motion estimation using Doppler radar", *IEEE ITSC*, 2013.
- M. A. Fischler, R. C. Bolles, "Random sample consensus", *Comm. ACM* 24(6), 1981.
- P. H. S. Torr, A. Zisserman, "MLESAC: a new robust estimator with application
  to estimating image geometry", *CVIU* 78, 2000 (MSAC scoring).
- R. Hartley, A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed.,
  2004, sec. 4.7 (number of RANSAC samples).
- D. Kellner, M. Barjenbruch, J. Klappstein, J. Dickmann, K. Dietmayer,
  "Instantaneous ego-motion estimation using multiple Doppler radars", *IEEE
  ICRA*, 2014.
- P. J. Rousseeuw, A. M. Leroy, *Robust Regression and Outlier Detection*, 1987
  (LMedS scale).
- H. White, "A heteroskedasticity-consistent covariance matrix estimator",
  *Econometrica* 48, 1980; J. G. MacKinnon, H. White, *J. Econometrics* 29,
  1985 (HC3).
- S. M. Kay, *Fundamentals of Statistical Signal Processing: Estimation Theory*,
  1993, ch. 3-4 and 8 (Cramer-Rao bound, least squares).
- J. Orear, "Least squares when both variables have uncertainties", *Am. J.
  Phys.* 50, 1982 (effective variance).
- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to
  Tracking and Navigation*, 2001 (EKF, chi-square tests).

## Real-data validation (datasets)

Used in `validation` and [RadarBench on real data](validation.md). The data are not
redistributed with RadarBench; download them from their owners under their own licences.

- O. Schumann, M. Hahn, N. Scheiner, F. Weishaupt, J. F. Tilly, J. Dickmann and C. Wöhler,
  "RadarScenes: A Real-World Radar Point Cloud Data Set for Automotive Applications," FUSION 2021.
  Data: Zenodo 4559821, CC BY-NC-SA 4.0.
- A. Karlsson, M. Jansson and M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional
  Neural Networks," IEEE Radar Conference 2022. Data: A. Karlsson, Zenodo, 2021,
  doi:10.5281/zenodo.5511912, CC BY 4.0.
- F. Fioranelli, S. A. Shah, H. Li, A. Shrestha, S. Yang and J. Le Kernec, *Radar signatures of human
  activities*, University of Glasgow, 2019, doi:10.5525/gla.researchdata.848, CC BY 4.0.

## Vital signs

- Droitcour, Boric-Lubecke, Kovacs (2009). Signal-to-noise ratio in Doppler radar system for heart and respiratory rate measurements. IEEE Trans. MTT 57(10).
- Park, Boric-Lubecke, Lubecke (2007). Arctangent demodulation with DC offset compensation in quadrature Doppler radar receiver systems. IEEE Trans. MTT 55(5).
- Singh, Gao, Yavari et al. (2013). Data-based quadrature imbalance compensation for a CW Doppler radar system. IEEE Trans. MTT 61(4).
- Fitzgibbon, Pilu, Fisher (1999). Direct least square fitting of ellipses. IEEE Trans. PAMI 21(5); Halir, Flusser (1998). Numerically stable direct least squares fitting of ellipses. WSCG.
- Hermes (1988). Measurement of pitch by subharmonic summation. J. Acoust. Soc. Am. 83(1).
- Pan, Tompkins (1985). A real-time QRS detection algorithm. IEEE Trans. Biomed. Eng. 32(3).
- Gao, Xing, Roy, Liu (2021). RAMP-CNN: a novel neural network for enhanced automotive radar object recognition. IEEE Sensors Journal 21(4). Dataset: Raw ADC data of 77 GHz mmWave radar for automotive object detection, IEEE DataPort, doi:10.21227/xm40-jx59 (format: github.com/Xiangyu-Gao/Raw_ADC_radar_dataset_for_automotive_object_detection, MIT). Used in `validation.raw_adc_awr1843`.
- Ouaknine, Newson, Rebut, Tupin, Pérez (2021). CARRADA dataset: camera and automotive radar with range-angle-Doppler annotations. ICPR 2020 (IEEE, 2021). Data under CC BY-NC-SA 4.0 (github.com/valeoai/carrada_dataset). Used in `validation.carrada`.
- Schellenberger, Shi, Steigleder, Malessa, Michler, Hameyer, Neumann, Lurz, Weigel, Ostgathe, Koelpin (2020). A dataset of clinically recorded radar vital signs with synchronised reference sensor signals. Scientific Data 7, 291. doi:10.1038/s41597-020-00629-5; data doi:10.6084/m9.figshare.12186516 (CC BY 4.0).

## 3-D points from a moving radar

Used in: `radarbench.points3d`, `validation.point_cloud_coloradar` and [section 17 of the real-data page](validation.md).

- J. Li and P. Stoica, "Efficient mixed-spectrum estimation with applications to target feature extraction", IEEE Trans.
  Signal Processing 44(2), 281-295, 1996: the RELAX method (find a wave, subtract it, re-fit the others).
- A. Kramer, K. Harlow, C. Williams and C. Heckman, "ColoRadar: The direct 3D millimeter wave radar dataset",
  Int. J. Robotics Research, 2022, arXiv:2103.04510; data at https://arpg.colorado.edu/coloradar/ (Apache-2.0). The authors'
  reader scripts were read for the file formats; none of their code is included.

## TI's mmWave chain and OpenRadar (compared with, not copied)

Used in: `radarbench.ti_style`, `validation.point_cloud_chain` and
[section 15 of the real-data page](validation.md).

- Texas Instruments, *MIMO Radar*, application report SWRA554A, 2017, revised July 2018,
  https://www.ti.com/lit/an/swra554a/swra554a.pdf: virtual array, TDM-MIMO, the order of the steps.
- Texas Instruments, *mmWave SDK User Guide*, version 03.06.00.00-LTS, 2021: the `cfarCfg`, `clutterRemoval`
  and peak-grouping commands.
- Texas Instruments, mmWave SDK training slides, SLYP721, https://www.ti.com/lit/ml/slyp721/slyp721.pdf: CFAR
  first along Doppler, then along range.
- MathWorks, "Create a Digital Twin of a TI mmWave Radar" (Radar Toolbox example): prints a TI demo
  configuration, the source of the CFAR values.
- E. Pan, J. Tang, D. Kosaka, R. Yao and A. Gupta, *OpenRadar*, 2019,
  https://github.com/PreSenseRadar/OpenRadar (Apache License 2.0), commit 65bcd62: a third-party re-creation of
  TI's chain in Python. RadarBench calls it for comparison and stores some of its outputs as test data; it includes
  none of its files, only a few modified lines (the patches). Its LICENSE file says Apache-2.0, its `setup.py` MIT.

## Drone or not

Used in: `radarbench.dronebird`, `validation.st_andrews` and [section 23 of the real-data page](validation/23_drone_or_not.md).

- Z. Guo, "MathWorks Radar Drone Classification Project Training Dataset", Zenodo, 2025, https://doi.org/10.5281/zenodo.15224888 (CC BY 4.0): the Doppler pictures
  for training and exam. The trained model in `tests/evidence/dronebird/model/` was made from them.
- S. Rahman, "St Andrews drone and bird dataset and codes from MathWorks project", Zenodo, 2026, https://doi.org/10.5281/zenodo.18507635 (CC BY 4.0; code MIT,
  copyright Z. Guo): raw recordings, flight notes, and the settings of the pictures that `doppler_picture` follows.

## Road users from radar points

Used in: `radarbench.roadusers`, `validation.radarscenes_auto` and [section 20 of the real-data page](validation.md).

- O. Schumann, M. Hahn, N. Scheiner, F. Weishaupt, J. F. Tilly, J. Dickmann and C. Wöhler, "RadarScenes: A Real-World Radar Point Cloud Data
  Set for Automotive Applications", FUSION 2021, arXiv:2104.02493; data https://zenodo.org/records/4559821 (CC BY-NC-SA 4.0): the recordings, the
  official split, and the class-averaged F1 per point.
- M. Zeller, J. Behley, M. Heidingsfeld and C. Stachniss, "Gaussian Radar Transformer for Semantic Segmentation in Noisy Radar Data", arXiv:2212.03690:
  published scores used as reference (Table I).
- J. Kopp, D. Kellner, A. Piroli, V. Dallabetta and K. Dietmayer, "Simultaneous Clutter Detection and Semantic Segmentation of Moving
  Objects for Automotive Radar Data", 2023, arXiv:2311.07247: published scores on RadarScenes used as reference (Table II), the best found.
- N. Scheiner, N. Appenrodt, J. Dickmann and B. Sick, "Radar-based Feature Design and Multiclass Classification for Road User Recognition",
  arXiv:1905.11256: clusters, hand-made features and a classifier, the approach followed here.
- G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", NIPS 2017 (software: MIT licence).

## 3-D shapes

Used in: `radarbench.shapes3d` and [3-D shapes](shapes3d.md).

- P. Ya. Ufimtsev, "Fundamentals of the Physical Theory of Diffraction", Wiley, 2007 (first published in Russian, 1962): the edge's own wave.
- J. B. Keller, "Geometrical Theory of Diffraction", J. Opt. Soc. Am. 52, 1962; A. Sommerfeld, Mathematische Annalen 47, 1896: the wedge.
- E. F. Knott and T. B. A. Senior, "Comparison of three high-frequency diffraction techniques", Proc. IEEE 62, 1974: edges as lines of sources.
- R. F. Harrington, "Field Computation by Moment Methods", 1968: the brute-force solution that the edges are checked against.
- H. Ling, R.-C. Chou and S.-W. Lee, "Shooting and Bouncing Rays: Calculating the RCS of an Arbitrarily Shaped Cavity", IEEE Trans.
  Antennas and Propagation 37(2), 1989, pp. 194-205: following ray tubes through several bounces.
- E. F. Knott, J. F. Shaeffer and M. T. Tuley, *Radar Cross Section*, 2nd ed., SciTech, 2004: physical optics, and the formulas for plates,
  corners, balls and cylinders.
- Austin RCS Benchmark Suite, problem IIB, https://github.com/UTAustinCEMGroup/AustinCEMBenchmarks: the measured plate.
- Advances in Radio Science 17, 2019, pp. 197-203, https://ars.copernicus.org/articles/17/197/2019/ (CC BY 4.0): the metal corner reflector turned
  in front of a 76.5 GHz radar.
- arXiv:2407.13749, Fig. 10: the metal ball with the listener moved round it. arXiv:2401.14287: the propeller. arXiv:2312.11148: the corner
  reflector over a road.
- https://doi.org/10.1017/S1759078725102468 (CC BY): the dihedral with crossed polarisation at 77 GHz.
- US Department of Transportation, https://rosap.ntl.bts.gov/view/dot/79093, Fig. 16: echoes of a 2022 Nissan Rogue all round at 76-77 GHz.
- Tesla Model Y owner's manual and 2025 rescue sheet: dimensions.
