# Changelog

All notable changes to this project are written down here, newest first.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and version
numbers follow [Semantic Versioning](https://semver.org/): while the version starts with
`0.`, any minor release (0.3 -> 0.4) may change the API; patch releases (0.3.0 -> 0.3.1)
never break existing code: they fix bugs.

## [Unreleased]

## [0.6.0] - 2026-12-29

**Three things can need a change in your code:** `radarbench.validation` moved, `plot_range_doppler` has velocity along the bottom, and a
few functions nothing used were removed (see *Changed* and *Removed*).

### Added
- Pictures in twelve of the tutorials, drawn by the pages' own code (`scripts/make_tutorial_pictures.py`).
- The first words a newcomer meets (decibel, frame, bin, boresight) are explained at the top of tutorial 1.
- **`radarbench view recording.bin`**: one command that opens a recording, follows the moving objects, and shows them in a window, or
  writes a film (`--save walk.gif`). For Python: `radarbench.view`. `radarbench devices` lists what can be read.
  Indoors it marks which objects are likely echoes of a person by way of a wall: 7.2 objects per frame became 2.6 on 18 one-person recordings.
- `PipelineSettings.for_recordings(waveform)`: settings for real radars, which hear their own transmitter. On ten recordings of people
  walking and running, points closer than 0.5 m went from 17.2 to 0.0 per frame. Also new: `PipelineSettings(max_range=...)`.
- Studio leaves out a real radar's own leakage when you open a raw recording ("Real radar" in each chain, `real_data=off` in batch mode).
- Studio: **Present mode** (F5): one plot on the whole screen in large letters, with each object's measured distance and speed beside it.
- The live ROS 2 node takes a moving robot's odometry (`--odom`, `--mount`), so walls stand still and tracks have speeds over ground.
- `radarbench.shapes3d` (beta): echoes from 3-D models instead of single points, with shadows, several bounces, materials, thin plastic, a
  reflecting ground, spinning parts and any movement. Built-in crossover car, folding quadcopter, plates, corners, balls and cylinders, or your
  own STL/OBJ file. `rcs()` gives the size of the echo, also for a separate receiver or crossed polarisation; `lidar()` shows what a laser
  scanner would see. Compared with published measurements of real objects. Sharp metal edges send back a wave of their own (diffraction),
  checked against a brute-force solution, with misses (docs/shapes3d.md); `edges=False` switches it off.
- `GNNTracker(v_max=...)` (beta, off by default): right speeds for objects faster than the radar's limit, found from how their range changes.
  Marks and results: tests/evidence/speed_wraps; guide: docs/tracking.md, section 11f.
- `simulate_frame(antenna=...)`: antenna patterns, and `simulate_frame(phase_noise=...)`: the oscillator's phase noise (beta).
- A shorter README; the module map, limits, credits and full tutorial list now have their own pages in the docs.
- `DDMMIMO` (beta): all transmitters at once, told apart by Doppler.
- `scripts/check_radarsimpy.py`: checks the RadarSimPy bridge against your own RadarSimPy install, comparing range, velocity
  and angle with a known target. Works with RadarSimPy's free trial.
- `radarbench.devices.matlab`: reads raw data from MATLAB `.mat` files (v5 to 7.3) and writes files MATLAB opens; a guide pairs MATLAB
  functions with RadarBench's (docs/matlab.md).
- `python -m radarbench.devices.ros_live` (alpha): plays a recording, or a TI board as it measures, into ROS 2 as points, range-Doppler
  picture and tracks for RViz (docs/ros2.md).
- `ti-dca1000` reads mmWave Studio's own log for the settings, captures split over several files, and chirps with all transmitters on.
- docs/glossary.md: 44 radar terms in plain words, each with a link to the tutorial that explains it (thanks to @Anshieee, #33), and five more.
- `PipelineSettings(wrapped_angles=True)`: with transmitters that take turns, `GNNTracker(v_max=...)` now also gets the angle of objects
  beyond the speed limit right (docs/tracking.md, section 11f).

### Changed
- For contributors: the tracker's file is a third shorter (motion models, statistics and scoring have their own files), and the fit of the
  radar's own speed and the decoder of TI's messages are split into small functions. Results are the same to the last bit.
- For contributors: Studio's two files of 3,100 and 2,700 lines are now 14 files, one per subject, and its 620-line window builder is one short
  method per part. What it shows is the same to the pixel; `radarbench.studio.core` still has the names you import.
- With 20 objects and 3 transmitters the processing of a frame takes 55 ms instead of 151 ms, with the same results to the last digit, and
  the default tracker no longer stops for 0.2 s at its first objects.
- The live ROS 2 node uses `PipelineSettings.for_recordings` and counts echoes that belong together as one object.
- Range-Doppler maps show **radial velocity along the bottom and range up the side**, in Studio, in `plotting.plot_range_doppler`, in the
  tutorials and in all pictures. If you draw on the axes that `plot_range_doppler` returns, swap x and y.
- **Out of alpha:** RadarBench Studio and five file readers are now beta, by marks written first (tests/evidence/readers): flat binary,
  AERIS-10, `npy_maps` (CARRADA maps), `radarscenes` and `matlab`. The last two needed a second try; both misses are written down.
- `ti-dca1000` moves from alpha to beta: range and velocity confirmed on real IWR6843 recordings (docs/validation/25_a_real_ti_board.md).
- **`radarbench.validation` is now the folder `validation/` of the repository**, no longer part of the installed package, which
  is a fifth smaller. To use it, clone the repository and write `import validation` instead of `import radarbench.validation`.
- `match_beats` and `ibi_agreement` (radar heartbeats against a reference) are now in `radarbench.vitals`.
- `simulate_scene` takes `antenna=` and `phase_noise=`, like `simulate_frame`.
- For contributors: a map of the folders in docs/architecture.md, a one-page set of rules for radar readers, and shorter
  `RadarPipeline.process` and `simulate_frame` (results are bit for bit the same).

### Fixed
- Pulsed radars: an object just past the blind zone (closer than half a range step to it) was dropped, or placed at one of its own side
  echoes. Found with a million random radars, of which 999,901 came out right; `tests/test_any_radar.py` now tries 225 with every change.
- A target at a negative distance is an error now; the simulator used to accept it.
- `ti-dca1000` warns when a file does not fit its settings (a frame cut off, or more frames than planned). Read with the settings of
  another recording, it used to give scrambled frames without a word.
- Tutorial 10's notebook drew the circle around the injected target in the wrong place.
- **Found by trying RadarBench the way seven kinds of new user would** (tests/test_user_reports.py keeps each one fixed):
  - `link_budget` and `max_detection_range_target` promised too much for several receivers: 90 % where the pipeline finds 34 %. They now count
    the receivers as `RadarPipeline` combines them; for one beam pointed at the target pass `coherent_rx=True` (the old numbers).
  - `match_tracks` could count one track for two targets, so a missed one looked found. Each track now counts once, and its speed must fit too.
  - Raw samples that are NaN or infinite are an error; before, one of them silently hid every target.
  - `Tracker(ego="estimate")` says so when it cannot tell the radar's own speed, and how to fix it; before, it silently took it as 0.
  - A longer FFT (`range_fft_size`, `doppler_fft_size`) can make strong targets hide themselves: there is now a warning with the right guard size.
  - `write_matlab` gave twice the true speed limit for transmitters in turn; it now also writes `n_tx`.
  - File readers refuse options they do not know (a typo was ignored), and explain a wrong device name or a missing `.cfg`.
  - `plot_tracks` draws every tracker's tracks; `plot_range_doppler` places each cell exactly (it was up to half a cell off).
  - Studio: "Any radar" is the first choice when you open a recording, TI captures use the log beside them, old results go away when you pick
    another scene, the key no longer covers far objects, and two chains with the same settings are no longer given a winner.
  - Tutorial 1's exercise works at any spacing, the example plug-in works with several receivers, and pages that disagreed now agree.
- `npy_maps`: velocities of CARRADA's range-Doppler maps had the wrong sign (approaching objects read as moving away). If you worked
  round it with `doppler_sign=-1`, take that out.
- Studio: when the radar itself moves, the score table's numbers stood one row below their labels.
- Slow targets with a **real-valued ADC** (`complex_adc=False`) were read up to 1.2 speed cells too fast, and could appear
  twice: the correction for clutter removal ran for I/Q data only. Range was not affected.

### Removed
- Functions nothing used: `ambiguity.max_unambiguous`, `clutter.gaussian_spectrum`, `clutter.clutter_frame`,
  `coffeecan.ramp_starts`, `maturity.is_alpha`, `maturity.is_beta`, `Cluster.to_detection`, and two small file-writing helpers.

## [0.5.0] - 2026-12-26

### Added
- `radarbench.devices.asterix` (alpha): read and write ASTERIX category 048 (detections) and 062 (tracks), from plain files and pcap
  captures, for exchanging results with displays, trackers and recorders. Every field agrees with two independent decoders, and on a
  real recording the motion of 114 aircraft agrees with what they reported themselves. Alpha because no public recording with the
  Doppler item was found. See docs/devices.md and `examples/asterix_in_out.py`.

## [0.4.1] - 2026-12-26

Documentation fixes only; the library behaves exactly as in 0.4.0.

### Documentation
- README: the snippet after the quickstart now runs as written; examples in the docs use `import radarbench as rb` throughout.
- The ninth requirement for "stable" is now worded as a separate check that works the headline numbers out again, instead of a check by someone
  who did not write the code. Older entries here are reworded to match. No part changed its status.
- Stated plainly: for research, teaching and testing, not for safety-critical use or for use in a vehicle.
- Contributor list completed; download sizes, tutorial count and roadmap brought up to date.

## [0.4.0] - 2026-12-25

First release with downloadable Studio installers (Windows setup.exe, macOS .dmg for Apple silicon and
Intel, Linux .tar.gz), attached to the GitHub release, and the first release on PyPI: `pip install radarbench`.

### Known fault (found 25 Dec 2026)
- The models that come with `radarbench.dronebird` (beta) take visible background noise for a drone: with 6 to 10 dB of it added to the pictures, 76 to 97 % of birds, all scenery and 71 to 98 % of empty air are called drones.
  Keep empty air black (`floor_db` above the noise) and check on empty air first. See docs/validation.md section 23.

### Fixed (jittery position logs, 22 Dec 2026)
- `Platform.from_samples` took speeds from neighbouring samples, so jitter in a real position log became large speed errors (1 cm of rounding every 10 ms: up to 1 m/s; 0.26 m/s median on a real car's log). The new `smooth_s` fits a
  parabola through a window of samples (0.034 m/s on the same log), and a warning says when a log needs it. Results without `smooth_s` are unchanged. **If you built a platform from a position log of 8 Hz or more, pass `smooth_s=0.5`.** It is not for a GPS fix every second, and says so.

### Added (drone or not, 23 Dec 2026; docs/validation.md section 23)
- `radarbench.dronebird` (**beta**): tells a drone from birds, scenery and noise by its Doppler picture, averaged over about 2 s of its track. Trained on faint copies as well, because blades sink into the noise before
  the body does. On 64 exam recordings of the University of St Andrews at 24 GHz: 98.1 % right on average over drones and others (chance 50 %), all hovering drones found, 3.8 % of birds called a drone. Beta, because training and exam share the site, the days
  and some flights: 96.2 % of moving drones are found, but only 85 % (42 % when faint) without the shared flying session. The trained model is in the GitHub repository, not in the pip package.
- `dronebird.fade_blades`: training copies with fainter blades beside the same body, as measured in flight. With whole flying sessions held out, moving drones found at 24 GHz go from 87 to 91 %, and from 49 to 60 % when 5 to 25 dB weaker;
  more scenery is called a drone at 94 GHz (2.5 to 16 %, five recordings). `validation.st_andrews.flight_folds` and `cross_validate` keep whole flights apart.

### Added (two views of one object, and ROS 2; docs/validation.md section 24)
- `radarbench.twoviews` (**beta**): names an object from its points and its range-Doppler picture. People, cyclists and cars on 22 TI AWR1843 recordings, whole days held out: 80 % right, against 75 % with the points and 74 % with the picture alone.
- ROS 2: `devices.ros` reads and writes `sensor_msgs/Image` and `vision_msgs/Detection3DArray`; `devices.ros_naming.ObjectNamer` names the objects in a recorded bag without ROS installed; `examples/ros2_object_namer.py` is a live node (not yet run on a ROS 2 system).

### Changed (moving radars, 22 Dec 2026; docs/validation.md section 22)
- `radarbench.platform` moves from beta to **stable**, at the second bar (the first was missed by one of 25 rules, a fixed limit that the final exam would have missed too): it predicts the apparent speed of stationary things within 0.051 m/s on a car and 0.053 m/s on a hand-carried rig (medians, final exam).
- `radarbench.egomotion` is no longer *re-audit pending*: all 20 rules met on held-out and in the final exam (0.032 m/s from one scan; 3-D on the rig).
- `radarbench.scanning` is an entry of its own and stays beta.

### Faster
- `points3d.points_3d`: 54 to 23 ms per frame on one core of a small machine, same points. `roadusers.prepare`: about 5 times, same features to 1e-16 (128 of the exam's 642,140 points change class, scores move by 0.0001).

### Changed (layout, for contributors)
- One results page per section under `docs/validation/`, and `docs/architecture.md`, a map of the code for contributors. Imports sorted, lines limited, both checked by `ruff`. Tests can use every core (`-n auto`): about 8 minutes instead of 20 on two.
- Pass marks and results moved from `tests/` to `tests/evidence/<topic>/`; `tests/evidence/README.md` explains them. The ColoRadar scoring is a package of five short modules (same imports), and `radarbench.validation.evidence` holds the shared pass/fail helper.

### Changed (3-D points from a moving radar are stable, 22 Dec 2026; docs/validation.md section 21)
- `points3d.points_3d` now uses `points3d.TWO_CHECKS` by default: a point must be strong enough (18 dB over the noise) *and* its antennas must agree (6.5 dB), instead of one limit on the
  sum, which dropped faint outdoor surfaces. `points3d.ONE_LIMIT` holds the old settings.
- **Third try.** With no limit loosened since the second bar and three tightened, it met all 124 rules on six new held-out recordings and all 124 on a final exam of six others: 1.13 [1.10, 1.17] times the surface cells of the TI board's own
  points (1.00 in frames where the board is not at its limit of 160 points), 0.75 of points on a lidar surface (board 0.71), median speed error 0.050 m/s (board 0.067). Scope: static surroundings, 1 to 12 m, walking pace, one TI AWR1843.
- Clouds of moving objects (`RadarPipeline`, `ti_style_points`) stay beta.

### Added (road-user classification, stable, 22 Dec 2026; docs/validation.md section 20)
- `radarbench.roadusers`: finds moving groups of radar points by itself, follows them, and names them (car, large vehicle, two-wheeler, pedestrian,
  pedestrian group). Opt-in, needs `pip install "radarbench[trees]"`. You train it on your own recordings: no trained model is included, because
  RadarScenes is licensed for non-commercial use.
- Final exam on 28 RadarScenes recordings never opened before: F1 averaged over five moving classes 0.774 [0.725, 0.797]. Published
  methods on this dataset reach 0.49 to 0.78, the best one above RadarBench. 81 % of objects named correctly (always "car": 57 %).
- `radarbench.validation.radarscenes_auto`: the scoring. `radarbench.microdoppler` and `radarbench.ml` stay beta.

### Tested (3-D points from a moving radar, second round, missed, 22 Dec 2026; docs/validation.md section 19)
- The height rule missed on 21 Dec was replaced, before any new recording was opened, by one that does not depend on the rig's logged speed. `points_3d` itself
  is unchanged. Two new held-out recordings met all 72 rules. **The final exam missed 4 of 98**: outdoors `points_3d` finds only 0.55 and 0.61 times
  the surface cells of the TI board's own points (limit 0.90), because its fixed quality limit, chosen indoors, drops weak echoes.

### Fixed (towards and away swapped in the Glasgow loader, 22 Dec 2026)
- `radarbench.validation.glasgow.slow_time_signal` left out a complex conjugate, so in `take_spectrogram` and `body_velocity_track` a person walking away
  had a *negative* velocity. Positive now means moving away, as everywhere else. **If you saved signed velocities from these functions, flip their sign.**
  The processing chain, other loaders and speeds without a sign are not affected. New-site activity score 0.544 to 0.551; the other one stays 0.617.
- `microdoppler.spectrogram` now says which phase it expects: raw FMCW beat samples (`tx * conj(rx)`) must be conjugated first, or towards and away swap.

### Changed (classification is beta, 22 Dec 2026)
- `radarbench.microdoppler` and `radarbench.ml` move from stable to **beta**. Their re-audit reproduced the stored scores, but the evidence does not fill
  the ten boxes: no pass rule was written before the scores, no untouched test was kept back, and no intervals were given. No code changed.
- Corrections in docs/validation.md: a few people and birds were on both sides of a split under two numbers (scores move by less than 0.01 without them);
  RadarScenes has 448 objects, not 458; the RadarScenes classifier's plain accuracy (74 %) is below "always car" (80 %).
- Tutorial 5 and the theory page: a rotor with an odd number of blades flashes at `2 × n_blades × f_r`, not `n_blades × f_r`.

### Fixed (left and right swapped in one validation helper, 22 Dec 2026; docs/validation.md section 18)
- `radarbench.validation.raw_adc_awr1843.waveform()` listed the TI AWR1843's antennas from left to right; on the board, as mounted in
  those recordings, they run from right to left. Every azimuth computed with it had the wrong sign: positive meant *left*. It now means *right*, as
  everywhere else in RadarBench. `CONVENTIONS["x_sign"]` changes with it, from −1 to +1.
- **Who is affected:** anyone who called this helper, or `run_chain`, `truth`, `fit_calibration`, `ti_scores` or another function of
  `radarbench.validation` that uses these recordings. **What to do:** flip the sign of azimuths, x and sideways speeds saved from older runs, and drop
  any `x_sign=-1` or minus sign you added to match them. Do not mix saved old azimuths with new labels. Range, radial velocity,
  detection counts and per-channel calibration phases need no change.
- **The evidence was run again.** Every stable limit holds except one: the angle ports' stored real-data numbers did not come back within 1e-4, because some ported methods
  (least-squares ESPRIT, Min-Norm and, slightly, others) lean on one end of the array. The pass rule was missed there; the project owner accepted the new numbers afterwards, because this entry reports real-data
  scores and does not claim them (the ports still equal their libraries: 8,364 of 8,364 comparisons). `tests/angle_ports_results.json` holds old and new side by side. The default, root-MUSIC, did not
  move. In simulation neither order is better; Min-Norm's rise on pairs (0.130 to 0.443) comes from this board's unequal channels and is not an improvement.
- The right velocity sign of the walker's ungrouped tracks is a narrow pass: 0.906 against a limit of 0.90 (old order 0.923; rounding alone moves it between 0.90 and 0.92).
- In the beta point-cloud entry, scores of the TI-style chains moved by up to 0.008, more than the pass rule's 0.002 (cause known, section 18); RadarBench's own did not. The project owner accepted the 15
  new values (and the differences between chains that follow from them) afterwards; old and new are side by side in `tests/left_right_results.json`.
- **Who is not affected:** everyone else. Waveforms you build with `FMCW` or `TDMMIMO` still number antennas from left to right unless you
  pass positions. The TI file and serial-port readers (`radarbench.devices.ti_mmwave`) and the ColoRadar check (section 17) already had the right side.

### Added (false points at 0 m, 21 Dec 2026; docs/validation.md section 16)
- `PipelineSettings(chirp_offset="mean")` (FMCW only, **off by default**): subtracts each chirp's mean before the range FFT, keeps the
  noise level and the range of close echoes right (Hann window), and reports nothing from range bin 0. On the TI AWR1843 recordings the
  default chain reports about 5 false points per frame at 0 m, and 1.7 (held-out) to 3.5 (tuning) in the last range bin, most likely from slow, roughly
  1/f receiver noise. With the option there are none at 0 m, and every labelled object's found share and the median range, azimuth and radial velocity errors
  stay the same.
- **Known costs of the option.** (1) *Ghosts:* it removes the old points in the last range bin but adds new ones: echoes of ordinary strength (median 44 to
  46 dB SNR) can leave a false point there at their own speed. The average falls (1.7 to 0.1 per frame held-out, 3.2 to 0.4 exam), but
  some recordings keep most of theirs (3.4 to 2.5, 2.3 to 1.7, 1.9 to 1.2). (2) *Points tracked without grouping:* the median radial velocity error
  grew from −0.08 to −0.13 and from −0.07 to −0.12 m/s on two recordings; tracks from grouped points did not change.
- The option misses the bar as first written (section 16 says where); it passes the bar as amended before held-out scoring.
- `processing.remove_chirp_offset`, `processing.chirp_offset_noise` and the scoring module `radarbench.validation.zero_range`.

### Fixed (project checks)
- GitHub sometimes has no free macOS machine and cancels the job after 15 minutes, which showed the whole run as failed
  although no test had failed. `.github/workflows/retry-no-runner.yml` now starts those jobs again (up to 3 times). It
  leaves the run alone if any job really failed.

### Added (3-D points from a moving radar, 21 Dec 2026; docs/validation.md section 17)
- `radarbench.points3d.points_3d` (opt-in): raw MIMO-FMCW samples to a 3-D point cloud for a radar that itself moves. Nothing is removed
  for standing still; each range-Doppler cell is split into up to two reflectors (RELAX), and a reflector is kept only if it stands
  out from the noise *and* from what the fit leaves unexplained. `RadarPipeline` is unchanged. Samples that are not finite, or too
  few antennas to check a direction (a horizontal line needs 6, or 3 with `max_sources=1`), raise a `ValueError`.
- `ti_style.TIStyleSettings` gains `grouping`, `second_peak`, `max_points` and `first_range_bin` (all off by default, output
  unchanged), and `ti_style.COLORADAR_BOARD`, the settings of a real TI board worked out from its output. With them
  `ti_style_points` reproduces 99.6 % of that board's range-Doppler cells and 92 % of its points on held-out recordings.
- `radarbench.validation.point_cloud_coloradar`: scoring against a lidar, the rig's motion and the board's own points on ColoRadar.
  Split, bar and results: `tests/point_cloud_coloradar_{split,bar,results}.json`.

### Not changed (the bar was missed)
- "Point clouds from raw data" stays **beta**. On held-out ColoRadar recordings `points_3d` met 61 of 62 rules: a lidar surface at
  82 % of points (the TI board 74 %, chance 29 %), median speed error 0.061 m/s (board 0.081), heights right more often than
  mirrored or flat ones. The missed rule asked heights above level to fit the Doppler speed better than mirrored heights: gain
  0.05 [-0.01, 0.11]. The rig was probably carried too level for that check to tell, but that does not explain everything: where
  mirroring changes the speed by more than 0.2 m/s, heights above level still did not fit better (-0.07 [-0.29, 0.22]; below level
  +0.24 [0.08, 0.37]), and the same rule passed below level, narrowly, with an equally small speed change. The final exam was
  not opened. All 62 rules had passed on tuning and most limits are loose, so the count alone is not strong evidence.

### Added (track confirmation under realistic error bars, 21 Dec 2026; docs/validation.md section 14)
- `Tracker(confirm_score=..., delete_score=...)`: Wald's sequential probability ratio test on the existing track
  score (Blackman and Popoli). A tentative track is confirmed only once it has its M-of-N hits **and** a score of
  `confirm_score`, and dropped when its score falls below `delete_score`; ln(0.9 / 1e-6) = 13.7 and ln(0.1) = −2.3
  are the textbook thresholds for the design inputs alpha = 1e-6 and beta = 0.1 (not measured error rates). Unlike M-of-N, the score gives a hit inside a huge gate (wide error bars, or a track
  right next to the radar) little weight.
- `Tracker(part_range=..., part_db=...)`: a tentative track within `part_range` metres of a confirmed one whose
  echo is at least `part_db` dB weaker is taken for a part of that object (a limb's micro-Doppler echo), whatever
  its Doppler, and is not confirmed; two confirmed tracks in that relation for `merge_frames` frames lose the
  weaker. It needs angle and does nothing for range-only tracks. **Known loss: it removes a real, weaker object
  beside a stronger one.** Simulated: a walker overtaking 0.8 m aside, 8-15 dB weaker, keeps their own track in
  73 % of frames instead of 100 %; a person 0.7 m from a car 66 % instead of 100 %. TI tuning recordings: objects
  with a labelled neighbour under 1 m away had their own track in 283 of 516 object-frames instead of 434 (433 with
  the score test alone; GNN 470 to 344); held-out 27 of 54 before and after, exam 11 to 12 of 40. Some of the lost
  second tracks may have been limb echoes.
- `confirm_score` also holds with `confirm_hits=1`, and a `birth_density` so low that `delete_score` would delete
  every track at birth is refused with a `ValueError`.
- `GNNTracker` takes the same three options as an **opt-in layer** (with `pd`, `clutter_density`); all default to
  `None`, and with them off it is the verified Stone Soup 1.9.1 port, unchanged (golden and lockstep tests pass
  unchanged).
- `radarbench.validation.confirmation_retune`: TI AWR1843 scoring against every labelled object, with off-object
  tracks split static/moving and short-lived/persistent, duplicates, GOSPA, radial and 2-D velocity and time to
  confirm; and `close_pairs`, one-to-one coverage of objects standing next to each other. Bar `tests/confirmation_retune_bar.json` (set before any result), frozen candidate
  `tests/confirmation_retune_frozen.json`, results `tests/confirmation_retune_results.json`,
  close pairs `tests/confirmation_retune_close_pairs.json`.

### Not changed (the bar was missed)
- All of the above are **off by default**. On the held-out TI recordings `confirm_score=13.7, delete_score=-2.3,
  part_range=1.0` cut duplicates per object by 43 % and short-lived moving tracks away from labelled objects by
  30 %; the bar asked for 40 % on both (exam: 30 % and 41 %). The bar's coverage, delay and velocity checks passed,
  but its coverage counts any nearby track and so could not see the loss of close neighbours above. RadarBench's tracker and the GNN keep their defaults. The outcome does not hang on rounding: with ±0.00002°
  of random angle jitter (5 seeds) the two cuts stay at 29-31 % and 43-44 %.
- Found on the way: the TI recordings give 3.2 to 3.8 detections per frame in the first range bin. The cause is
  a near-zero-frequency level that changes from chirp to chirp, separately in each receiver, as slow (1/f-type)
  receiver noise would. A constant offset is ruled out. Leakage is not supported as the main cause, but not
  excluded without a transmitter-off recording.
  Most short-lived
  off-object tracks sit there on the tuning recordings (24 % of the moving and 34 % of the static ones on held-out),
  and so do half of the GNN's persistent "static" tracks on tuning. Removing them belongs in the processing chain
  (ROADMAP).

### Added (raw data to points, beside TI's documented chain, 21 Dec 2026; docs/validation.md section 15)
- `radarbench.ti_style.ti_style_points`: the detection and angle steps TI documents for its mmWave demo (sum of
  logs, CFAR in dB along Doppler then range, 64-point angle FFT, two-row height), as an opt-in second chain. The
  default chain is unchanged.
- `radarbench.validation.point_cloud_chain`: RadarBench's chain beside OpenRadar, a third-party re-creation of TI's
  chain. The FFTs, TDM correction, angle FFT and x, y, z agree; the detected points agree in simulation but **not** on
  real recordings (different detector and clutter removal); against the camera RadarBench is no worse. The accuracy
  limits pass for people and cyclists but not for cars alone. Height was not tested on real data, and the point-cloud entry stays beta.

### Fixed
- `angle.fft_angle` and `estimate_angle(..., method="fft")` mirrored every angle for arrays whose elements are numbered
  right to left, as TI boards are (−20° for a target at +20°), and were wrong for other orders. The channels are now put in
  order of position first. Arrays numbered left to right give the same numbers; the pipeline never used this function.
- The same two functions now raise a `ValueError` for unevenly spaced and 2-D arrays, where an FFT across the channels
  returned a wrong angle without saying so (12.8° for a target at 20° on an array with a gap). Use `"bartlett"` there.
- Documentation: the TI recordings' label x axis is positive to the *right*. The real-data page said left; the mirror is in
  that check's own antenna order, as the board is mounted in these recordings. The existing scores are unaffected.

### Fixed (per-detection uncertainty, 17 Dec 2026; docs/validation.md section 13)
- Owner decision (18 Dec 2026, after the separate check): the realistic error bars are the default;
  re-tuning the trackers' confirmation rule for them is an open item in ROADMAP.
- **Per-detection error bars are now realistic for real objects.** `RadarPipeline` gave each detection a
  `range_std`, `velocity_std` and `angle_std_deg` describing only how precisely one spectral peak is located
  (a Cramér–Rao-type value, about resolution / √(2·SNR)): medians of 3 mm, 0.9 mm/s and 0.06° on the TI AWR1843
  people and cyclists, where the real error against camera truth is tenths of a metre, tenths of a m/s and
  degrees (RMS of error / error bar 180, 2,400 and 112 on held-out recordings, where 1 is honest). A real
  object's echo is several scatterers whose strongest one changes from frame to frame, so its detection wanders
  whatever the SNR. Each error bar now adds, in quadrature, a floor for that wander: 0.35 m, 0.8 m/s and 2.2°,
  fitted on six tuning recordings only (the values that make the RMS of error / error bar 1 there). On seven
  held-out recordings (29 objects, 4,607 samples): RMS 1.00 [0.82, 1.25] in range and 1.32 [0.84, 1.94] in
  Doppler, 92.8 % and 96.8 % within two error bars (bar: RMS 0.7-1.5, 90-99 %). The floors include some camera
  error, so they lean pessimistic.
- **The Tracker's iterated update can no longer run away.** Fed detections whose noise is far smaller than their
  real scatter, without a gate, the default iterated second-order update was dragged 15 m (held-out) and 36 m
  (exam) off course. Each Gauss–Newton pass is now kept only if it lowers the update's cost (backtracking line
  search, up to 8 halvings), and the plain EKF answer is used whenever its cost is lower. With the old error
  bars the held-out median position error falls from 15.3 m to 1.19 m (FilterPy's plain EKF: 1.91 m); with the
  new ones the default ties the plain EKF (0.385 m) and beats the raw detections (0.414 m); with fixed noise and
  in simulation nothing changes.

### Changed
- `PipelineSettings.uncertainty_model` (new, default `"extended"`) with `range_std_floor`, `velocity_std_floor`,
  `angle_std_floor_deg` (defaults 0.35 m, 0.8 m/s, 2.2°). **Old behaviour:**
  `PipelineSettings(uncertainty_model="crb")`, bit-identical to before (use it for simulated point targets,
  where the per-peak value is the whole error). Detections themselves (range, Doppler, angle, SNR) are unchanged;
  only their error bars differ. Everything that reads the error bars sees the new values: the Tracker and the
  GNN tracker's measurement noise, `cluster_detections` (spread and `noise_sigmas`), scanning-radar plot
  combining, CSV export, Studio.
- `Tracker(iteration_guard=True)` (new, on by default). **Old behaviour:** `Tracker(iteration_guard=False)`.
- **Trackers on real data behave differently with the new error bars.** On the seven held-out TI recordings the
  wider (honest) gate keeps more of each object's detections, so coverage rises or stays (RadarBench tracker:
  e.g. a car 0.56 to 0.65; GNN port, the default tracker: 0.07-0.82 to 0.80-1.00), but confirmed tracks more
  than 2 m from every labelled object about double (RadarBench 1.3-3.2 to 2.8-6.6 per frame; GNN 3.6-6.9 to
  9.8-15.4). The confirmation settings have not been re-tuned for the new error bars. One floor serves every
  object: people's error bars are now too large (held-out RMS of error / error bar 0.55), cars' too small (1.6).
- Validation harnesses reproduce the records made with the old error bars: `filters_real.pipeline_detections`
  and `tracking_scores.ti_scores` default to `PipelineSettings(uncertainty_model="crb")` (both take
  `settings=`), `tracking_scores` builds RadarBench's Tracker with `RECORD_TRACKER` (`iteration_guard=False`)
  under the caller's settings, and section 12's `radarbench_ekf` is the unguarded filter
  (`radarbench_ekf_guarded` is today's default). Two beta tracking tests that call `run_chain` directly now pin
  the same old configuration. With today's error bars Stone Soup GNN covers the TI cyclist 0.98 (record: 0.34)
  and RadarBench's tracker 0.91 (record 0.96): the old TI comparison favoured RadarBench's tracker mostly
  because the GNN's gate choked on the over-precise error bars.
- Studio: chain key `uncertainty` (`extended`, default; `crb`), e.g. `--b uncertainty=crb`, and an "Uncertainty"
  drop-down in each chain panel.
- Guard, after the separate check (18 Dec 2026): it acts on about 20 % of gated updates (mostly young tracks); where its
  damped passes stalled or the line search gave up, it could end with a higher cost than the unguarded passes
  (1.9 % of updates on TI pbms004). Now the lowest-cost answer of the guarded passes, the unguarded passes
  and the plain EKF is kept, and when the plain EKF wins its own gain and linearisation point set the covariance.
  Ungated held-out with the old error bars: 1.19 m (was 1.21 m); exam 1.80 m (was 1.60 m).
- Detections whose error bar is `None` get no floor; the tracker uses its own `range_std` / `velocity_std`. New: `radarbench.validation.detection_uncertainty`, `tests/detection_uncertainty_bar.json`,
  `tests/detection_uncertainty_results.json`.

### Fixed (Studio review, 16 Dec 2026)
- **Studio's CFAR maturity lines now follow the registry's whole CFAR scope.** They said "within CFAR's stable
  claim" for single options (e.g. looks=balanced) even at Studio's default Pfa 1e-6, which the claim does not
  cover (1e-6 is reported, not validated). Now `core.cfar_claim` judges the whole chain against
  `core.CFAR_STABLE_SCOPE` (built-in CFAR, equalise on, looks balanced, neighbours 0, no signal gate, Pfa 1e-3 to
  1e-5; the Pfa range is re-read from the "CFAR detectors" entry and a test checks every phrase against it), and a
  tooltip says "within its stable claim" only when all hold, otherwise it lists what differs (e.g. "Pfa 1e-6:
  reported, not validated; looks=channels: outside the stable claim"). help.py no longer states the claim itself.
- release.yml's release notes point to README "Install Studio" and mention macOS 15+ "Open Anyway".
- **Studio opens without a console window.** The installers' app has two launchers sharing one folder:
  `RadarBenchStudio` (windowed; Start menu, macOS .app, Linux menu entry) and `RadarBenchStudio-cli` (console;
  `--batch`, the smoke tests). Every start writes `startup.log` in the user's log folder (`packaging/studio_entry.py`),
  and a failed windowed start shows a message box naming it. The smoke test runs the cli launcher and checks the
  windowed one exists, starts, and logs "exit code 0".
- Installer workflow: the Windows uninstall check polls up to 60 s instead of sleeping 3 s; ISCC.exe is found under
  "Inno Setup 7" or "6" or on PATH before falling back to Chocolatey; `workflow_dispatch` takes an optional `tag` to
  attach to an existing release; the Linux job installs Qt's X11 helper libraries so they are bundled, and checks
  they are; `install.sh` escapes paths for sed. Download sizes in the docs are now measured (run 49979499939):
  Windows about 81 MB, macOS arm64 about 87 MB, macOS Intel about 97 MB, Linux about 153 MB (run 49982612861,
  where all four installers, Intel Mac included, passed their install-and-run smoke tests).

### Added (Studio: today's library options, and installers, 16 Dec 2026)
- **Studio installers for people without Python**: a Windows setup `.exe` (Inno Setup: Start-menu entry,
  uninstaller, per-user, no administrator password), macOS `.dmg` files (Apple silicon arm64 and Intel x64;
  not universal2, as NumPy and SciPy ship no universal2 wheels) and a Linux `.tar.gz` (app folder plus an
  `install.sh` that adds a menu entry). Each bundles Python, NumPy, SciPy, Qt and RadarBench (PyInstaller,
  `packaging/studio.spec`), carries Blip as its icon (`packaging/make_icons.py` makes the `.ico` / `.icns` /
  `.png`) and ships `LICENSE` and `THIRD_PARTY_LICENSES`. `.github/workflows/installers.yml` builds them by hand
  (workflow_dispatch) or for a published release (and is called by `release.yml`), installs or opens each one
  and runs `packaging/smoke_test.py` (offscreen launch, one built-in A/B scenario, licence files) before upload.
  Linux, measured locally: 133 MB download, 357 MB unpacked. The builds are unsigned: README and `docs/studio.md`
  ("Install Studio") explain SmartScreen's "More info -> Run anyway" and macOS's "Open" / "Open Anyway".
- **Studio chain options** (GUI, `--a` / `--b key=value`, batch, `ChainSpec`), each off by default:
  `angle_method` (`default`, or a ported method from `angle.PORTED_METHODS`, called through
  `estimate_angles(method=...)` on the cell and its 3x3 neighbours), and the CFAR options `equalise`,
  `looks` (`channels` / `measured` / `balanced`), `neighbours` and `signal_gate`. Every tooltip and drop-down
  entry ends with one line of maturity from `radarbench.maturity` (for CFAR, judged on the whole chain: see
  "Fixed" above). The tracker's motion help names the verified FilterPy filters (not wired into the trackers).
  The Blackman-Harris and Nuttall windows (#32) are in both window lists. `--size WxH` for `--screenshot`.
- `PipelineSettings.cfar_looks` (`"channels"` default, `"measured"`, `"balanced"`), `cfar_balance_neighbours`
  (0) and `cfar_signal_gate` (None), and `StageContext.looks`: opt-in, so the pipeline can run the measured-looks
  and balanced-channels CFAR scored in docs/validation.md section 8 (the built-in CA / OS / log CFARs take
  `looks=`). The defaults leave every output bit-identical (tests; the default Studio A/B summaries and
  per-frame power, thresholds and detections match 386f8ed on three scenarios).

### Changed
- README: Studio is labelled alpha, as in `radarbench.maturity` (it said beta). Studio stays alpha.

### Added
- Blackman-Harris and Nuttall 4-term windows (`get_window("blackmanharris")`, `get_window("nuttall")`), in the
  library and Studio's window menu: highest sidelobes about -92 dB and -98 dB. Contributed by @jay23606 (#32, fixes #29).

### Changed (FilterPy port promoted, 16 Dec 2026, after the separate check)
- **"Single-target filters: verified port of FilterPy" (`radarbench.filters_filterpy`) is stable**, as a verified
  port of FilterPy 2.0.0 (Kalman, EKF, UKF, IMM, g-h, Q and gain helpers, logpdf, NEES). Not covered: the IMM
  mode-probability levels (bar 0.7 not met) and any real-data ranking of filters; real-data accuracy is
  reported, not claimed. The multi-target Tracker stays beta. No default changed.
- Bar amendment 1 (fixed-noise comparison B) was confirmed by the owner on 16 Dec 2026, after the separate
  check. The docs now say that the development tie under B was known when it was written, and that
  "default unchanged" means no evidence for a switch (B has little power to rank these filters).

### Fixed (FilterPy port review)
- `Tracker._r` docstring no longer claims the per-detection range/velocity stds match real scatter: on real
  people they are far too optimistic (docs only; behaviour unchanged). Tracking guide section 10b explains the
  ungated runaway seen in the real-data test and that the gated case is untested.
- Validation section 12: the IMM divergence under comparison A is "the same order" as FilterPy's own (27.1
  vs 14.8), not "just as far"; the amendment's time is the commit time (19:29:48).
- `test_full_held_out_reproduces_the_results_file` no longer checks the chaotic comparison-A medians of the
  default and IMM rows (only EKF/UKF and the A decision); `test_short_recordings_fixed_noise` uses rel=1e-3
  (a CFAR flip on another platform can change the detection set).

### Added (single-target filters ported from FilterPy, 16 Dec 2026)
- **`radarbench.filters_filterpy`**: an opt-in NumPy port of FilterPy 2.0.0 (Roger R. Labbe Jr, MIT):
  `KalmanFilter`, `ExtendedKalmanFilter`, `UnscentedKalmanFilter` with `MerweScaledSigmaPoints` and
  `unscented_transform`, `IMMEstimator`, `GHFilter`, `GHKFilter`, `Q_discrete_white_noise`,
  `Q_continuous_white_noise` and the g-h gain helpers, plus Kalata's steady-state alpha-beta gains
  (`kalata_gains`, `tracking_index`) and `NIS`. Checked against FilterPy (0 mismatches; bar in
  `tests/filters_filterpy_bar.json`); licence notice in `THIRD_PARTY_LICENSES`; credit in the README and docs.
- `radarbench.validation.filters_ports`, `filters_theory`, `filters_real`; `benchmarks/filters_filterpy_golden.py`;
  `docs/validation.md` section 12; tracking guide section 10b.
- RadarBench's own filters (the Tracker's plain EKF and IMM steps, `AlphaBetaFilter`, `_cv_q`, `nees`) are shown
  equal to FilterPy where the maths is the same; the intentional differences are listed. No behaviour changed.

### Changed (maturity)
- The beta entry "Tracking (EKF, IMM, adaptive, alpha-beta)" is split: "Multi-target tracker (RadarBench's own)"
  (unchanged evidence) and "Single-target filters: verified port of FilterPy" (new). No default changed: on
  held-out TI AWR1843 single objects every filter ties, so the Tracker keeps its filter.

### Changed (CFAR promoted, 16 Dec 2026, owner decision)
- **CFAR is now "Stable -- re-audit pending" (box 1 open)**, as the single exception to the frozen
  re-audit list (`PENDING_REAUDIT_ALLOWED`), after the separate check recommended it. Scope: false-alarm
  control at 1e-3 to 1e-5 on the TI AWR1843 with `equalise=True`, measured looks and balanced channels
  (neighbours=0), noise-only cells from the camera labels plus the radar's own mover checks. Box 1 stays open
  because the bar was set after the results; a new untouched exam scored once against it would close it.

### Fixed
- Angle-port tests on macOS and Windows CI: the golden test now allows one skipped optimiser run per
  ML method (CML, AML, WSF) per scenario, not one in total, and the `estimate_angles(method=...)` test accepts
  an empty answer from these three when SciPy's L-BFGS-B reports an abnormal termination (as doatools does).
  Any answer they do give must still be right; all other comparisons are unchanged.
- The GNN port's golden-file test failed on other platforms by about 1e-6 (last-digit floating-point differences,
  amplified by the finite-difference Jacobian). It now uses its own cross-platform tolerance (1e-4), while track
  counts, ids, ages and assignments must still match exactly. The same-machine equivalence bar against live Stone
  Soup (1e-6; observed bit-exact) is unchanged.

### Changed (angle ports promoted, 16 Dec 2026, after the separate check)
- **"Angle: verified ports of published methods" (`angle_doatools`, `angle_cleansc`, `angle_srp`) is stable**,
  as verified ports of doatools.py, Acoular CLEAN-SC and pyroomacoustics SRP-PHAT; real-data performance is
  reported, not claimed. Two-object separation on real data and beamforming stay beta. No default changed.
- `estimate_calibration_toeplitz` is labelled beta (reported; not part of the stable channel-calibration claim).

### Fixed (angle ports golden test across platforms)
- The angle ports' golden-file test re-drew its random inputs and checked a bitwise fingerprint, and used the
  same-machine tolerances; last-digit BLAS/libm differences (amplified by optimisers and eigensolvers) could
  fail it on another platform. The inputs are now stored in `tests/angle_ports_golden.json`, and the test
  has its own cross-platform tolerances (CML/AML/WSF 1e-3 deg with at most one optimiser failure skipped
  per scenario, CRBs against `sqrt(C_ii C_jj)`, MUSIC/MVDR spectra 1e-8, no MDL/AIC count with fewer
  snapshots than elements). It passes with one-ulp-perturbed inputs. The bar and the same-machine checks
  against the live libraries are unchanged. `angle_ports.lockstep` and `make_scenario` accept one SNR per
  source.

### Added (verified ports of published angle methods, 16 Dec 2026)
- **`radarbench.angle_doatools`**: a port of doatools.py (Mianzhi Wang, MIT): MUSIC, Min-Norm,
  root-MUSIC, ESPRIT (least squares and total least squares, row weights), MVDR, Bartlett, spatial
  smoothing, MDL/AIC, CML, AML and WSF, and the deterministic, stochastic and stochastic-uncorrelated
  Cramér–Rao bounds. **`radarbench.angle_cleansc`**: CLEAN-SC from Acoular (BSD-3).
  **`radarbench.angle_srp`**: SRP-PHAT from pyroomacoustics (MIT). Licence notices in
  `THIRD_PARTY_LICENSES`; credit in the README and docs.
- `angle.estimate_angles(..., method=...)` accepts the ported methods (`angle.PORTED_METHODS`; opt-in,
  uniform linear arrays): `"doatools_bartlett"`, `"doatools_mvdr"`, `"doatools_music"`, `"min_norm"`,
  `"doatools_root_music"`, `"doatools_esprit"`, `"esprit_tls"`, `"cml"`, `"aml"`, `"wsf"`, `"clean_sc"`,
  `"srp_phat"`.
- Equivalence with the libraries, under a bar committed before any comparison
  (`tests/beamforming_bar.json`): 0 mismatches in 406 comparisons on seeded scenarios and 8,364 on the 246
  real TI AWR1843 pair snapshots (doatools bit-identical). `tests/angle_ports_golden.json`
  (`benchmarks/angle_ports_golden.py`) lets `tests/test_angle_ports.py` run without the libraries.
- A bug in doatools' row-weighted ESPRIT is fixed in the port and shown in a test: it weights two in-place
  views of the signal subspace, so each row ends up weighted by a product of neighbouring weights
  ([1, 1.41, 2.45, 3.46, 3.46, 2.45, 1.41, 1] for 8 elements), the two sub-arrays get different weights and
  shift invariance breaks.
- `radarbench.validation.angle_ports` (lockstep against the libraries), `angle_theory` (RMSE against the
  CRB, resolution against the beamscan and Smith limits), `angle_real` (single objects, pairs and per-object
  speed on the TI AWR1843 with camera truth; cluster-bootstrap intervals).
- `calibration.estimate_calibration_toeplitz`: blind gain and phase calibration of a uniform linear array
  (Paulraj & Kailath 1985); on the TI data it finds the same receiver phase pattern as the camera-based fit.
- Results (docs/validation.md, section 11): every estimator within 1.38x the CRB; no port beats the
  default on real data, so **the default is unchanged** (root-MUSIC). New finding: root-MUSIC *without*
  smoothing separates 76 % of the close real pairs (a29ca90's best was 64 %). (Promoted after the separate check: see
  "Changed" above.)

### Changed (CFAR stable bar, 16 Dec 2026, owner decision)
- **Scope change (16 Dec 2026, owner decision): the second-radar requirement is dropped.** All CFAR false-alarm
  evidence comes from one radar, the TI AWR1843 (77 GHz, Gao et al. recordings); other radars are not validated
  (their noise and spurs may differ). Scope: stable-bar evidence for false-alarm control at 1e-3 to 1e-5 on the
  TI AWR1843; 1e-6 reported, not validated. The ten stable boxes are gone through in docs/validation.md
  (section 8). `test_second_exam_reproduces` now also checks 1e-3 and 1e-5, that the upper limit at 1e-6 is above
  2x, and the labels-only results at 1e-5 (CA / OS / log 1,398 / 2,042 / 1,984 alarms: 3.43 / 5.01 / 4.86x).
- **CFAR: recommended for "Stable -- re-audit pending"** (box 1 open: the bar was set after the results) by the
  separate check of 16 Dec 2026; still beta, because the registry lets only parts stable before the ten-box
  ladder be "re-audit pending" and an exception needs the owner's approval. Proposed scope: false-alarm control at 1e-3 to 1e-5 on the TI AWR1843 (77 GHz, Gao et
  al. recordings) for CA, OS and log-CFAR with equalise=True, measured looks and balanced channels, neighbours=0
  (the round-2 configuration scored on the second exam), with noise-only cells defined by the camera labels plus
  the radar's own mover checks. Not covered: balance_channels(neighbours=2) (opt-in; tested only on the
  0.58-million-cell third exam, undecided at 1e-5); on labels alone 1e-5 fails (CA / OS / log 3.43 / 5.01 /
  4.86x); other radars not validated; 1e-6 reported, not validated.
- **The CFAR stable bar is now 1e-3, 1e-4 and 1e-5** (measured false-alarm rate within 2x of design, upper 95 %
  limit included); 1e-6 is reported, not required. Why: RadarBench is mostly used on short-range radars with a
  tracker after CFAR, which typically run at 1e-4 to 1e-5 (on a 32,640-cell map, 1e-5 is about one false alarm
  every 3 frames); 1e-6 is the long-range surveillance convention. The change was decided after seeing the
  second exam fail at 1e-6; its 1e-3 and 1e-5 results were part of that exam's pre-registered grid. Under the new
  bar the TI AWR1843 second exam passes (at most 1.41x), but only with the radar's own mover checks (labels alone:
  CA / OS / log 3.43 / 5.01 / 4.86x at 1e-5); the third exam is undecided at 1e-5. 1e-6: reported, not validated
  (2.10x). (At the time CFAR stayed beta for want of a second radar; that requirement was dropped the same day.)

### Added (CFAR round 3: where the last alarms at 1e-6 come from)
- **`cfar.balance_channels(..., neighbours=)`** (opt-in; the default 0 is unchanged). The range FFT's Hann
  window spreads one receiver's extra noise from a strong reflector's column into the two columns on each side,
  too weakly there to be flagged; `neighbours=2` balances them too. On the eight round-2 tuning recordings
  (same 34.7 M cells) CA goes from 1.56x to 1.41x at 1e-6, OS and log from 1.53-1.56x to 1.33x; simulated
  noise and detections of the labelled people, cyclist and car are unchanged, and 1e-4 moves by under 1 %.
- **Diagnosis of the remaining excess** (docs/validation.md, section 8, round 3): the tail matches theory down
  to 1e-4; beyond it, 41 % of the extra alarms come from a few persistent hot cells (a steady signal from one
  direction at a fixed range and speed, not receiver noise) and 38 % from the reflector columns' neighbours.
  After the change about half of what is left is the persistent signal, which a noise-only rule must handle, not
  CFAR. `cfar_noise.long_term_level`, `GAO_BALANCE_NEIGHBOURS`, `gao_exam3_sequences`, and
  `balance_neighbours=` on the AWR1843 harness functions.
- A per-cell history ("clutter map") was tried and rejected: it cost 2.7 % of the real detections.
- **Third TI AWR1843 exam** (`gao_exam3_sequences`: the last two unused recordings of the release), rule written
  and method frozen before scoring, scored once: 1.06-1.11x at 1e-4 (passes 2x, upper limits included); too
  small to test 1e-6 (one alarm, 0.6 expected), as stated before scoring. Every exam scoring is listed in the
  exam log in docs/validation.md.
- No second radar qualifies yet (round-3 survey of a dozen public datasets in docs/validation.md). CFAR stays
  beta.

### Added (CFAR: measured looks; stricter real-noise validation)
- **`cfar.effective_looks` and `looks=` on `ca_cfar_2d`, `os_cfar_2d` and `log_cfar_2d`** (opt-in; defaults
  unchanged). A CFAR set for K looks runs hot in a range column whose noise the K channels partly share (or that
  sits mostly in one receiver): such noise behaves like fewer looks and has a heavier tail. `effective_looks`
  measures each column's looks from the channels, `tr(R)^2 / tr(R^2)` of their noise covariance, corrected for
  the finite sample and kept at K unless clearly lower; `looks=` then uses the threshold for a Gamma(looks)
  cell under test (`cfar.alpha_cut_looks`). That is a second-moment approximation: for unequal channels it
  under-corrects the far tail, so use it with `balance_channels`. On raw TI AWR1843 noise (three tuning recordings, 26.3 M cells)
  equalised CA goes from 1.13x to 1.03x at 1e-4 and from 2.01x to 1.60x at 1e-6; simulated noise and detections
  of the labelled people, cyclist and car are unchanged.
- **`radarbench.validation.cfar_noise`**: block-bootstrap intervals (1 s blocks, recordings, takes) beside the
  Clopper-Pearson (exact binomial) ones; `gao_exam_sequences` (an untouched final exam of five recordings); `gao_simulated_false_alarms`;
  `gao_object_detections`; `column_share`; and `glasgow_false_alarms` / `glasgow_doppler_line_db`.

- **`cfar.balance_channels`** (opt-in): in range columns where `effective_looks` finds too few looks, give
  every channel the same noise level before the powers are added. On raw TI AWR1843 data the cause there is
  one channel carrying extra noise (not the reflector's phase noise); the reflector columns go from 3.42x to
  2.14x at 1e-6 (8 looks everywhere: 5.98x).
- **Noise-only rule v2 for the real-noise checks** (`cfar_noise.GAO_REGION_V2`, `reach_excluded`,
  `label_speeds`): every cell a labelled object could put echo into is left out (speeds up to 3x its
  label-measured ground speed, from its nearest part outwards), and so are unlabelled movers the radar itself
  sees. A second, untouched exam of 12 recordings (`gao_exam2_sequences`), scored once: 1.18x at 1e-4 (passes
  2x, upper limit included), 2.12x at 1e-6 (fails). `radr_capture_summary` and `reflector_column_diagnosis`.

- **Review fixes (CFAR)**: the real-noise harness takes its mover flags from one fixed detector on the
  un-balanced map, so every method is scored on the same cells, and reports the cells the radar's own checks
  removed (with their alarms) and a labels-only bound; `effective_looks(signal_gate=)` (opt-in) keeps K in a
  column whose excess is spread over all channels, so a target inside a coherent echo's column is not hidden;
  `looks=` is documented as a second-moment approximation that under-corrects unequal channels (use it with
  `balance_channels`); `simulated_looks_study`.

### Not changed: CFAR stays beta
- The first exam failed (an approaching car leaked into the noise-only cells); the second passes at 1e-4 but
  reads 2.1x at 1e-6 (upper limit 2.6x). No second radar qualifies: the Glasgow 5.8 GHz and Rad-R 77 GHz radars'
  fast cells hold persistent Doppler lines, KTH/SAAB has too few cells, RaDICaL and ColoRadar cannot be reached.
  See docs/validation.md, section 8.
### Changed (behaviour change: the default tracker)
- **The default tracker is now the Stone Soup GNN port** (`radarbench.tracking_gnn.GNNTracker`), with
  exactly the settings verified against Stone Soup (`sigma_a=2`, `range_std=0.1`, `angle_std_deg=1`,
  `velocity_std=0.1`, `min_points=5`). It applies to `bench.run_chain` / `bench.compare` with
  `track=True` or a `track` dict without `"tracker"`, RadarBench Studio (new `tracker` chain key and
  "Tracker" box; GUI, batch and CLI) and the new `radarbench.make_tracker()`. It keeps hold of more objects,
  people especially, but makes more fake tracks: on the round-3 CARRADA exam pedestrians 0.88 vs 0.73
  covered, 0.33 vs 0.20 fake tracks per frame, 1.69 vs 1.00 tracks per car.
- **To get the old tracker back:** `track={"tracker": "radarbench", ...}` in the bench (a `track` dict
  with RadarBench-only settings such as `confirm_hits` and no `"tracker"` now raises a `TypeError` saying
  so), `--b tracker=radarbench` in Studio (setting `association=` or `motion=` also selects it),
  `radarbench.make_tracker("radarbench")`, or `radarbench.Tracker(...)`, which is unchanged. RadarBench's
  tracker stays beta, now described as the optional low-false-track tracker. The validation harnesses keep
  it as their default (their frozen settings files describe it); pass `tracker="gnn"` there.
- `GNNTracker(use_angle="auto")` (used by `make_tracker`) decides once, on the first usable frame, whether the
  radar measures angle. The GNN tracker needs range; CW Doppler-only radars need `tracker="radarbench"`.

### Added (GNN tracker ported from Stone Soup)
- **`radarbench.tracking_gnn.GNNTracker`**: a NumPy port (SciPy optional) of the Stone Soup tracking
  framework's GNN pipeline, version 1.9.1 (MIT licence; adapted with credit, notice in the file header and
  in the new `THIRD_PARTY_LICENSES`, which the sdist and wheel now ship): constant-velocity EKF with the
  same finite-difference Jacobian and bearing wrapping, Mahalanobis gating with `missed_distance`,
  `GNNWith2DAssignment`, `MultiMeasurementInitiator` and `UpdateTimeStepsDeleter`. Same `update(detections, t)`
  call and track fields as `StoneSoupTracker`; no `stonesoup` package needed; 18-37x faster.
- **Equivalence with real Stone Soup**, bar committed before any comparison
  (`tests/gnn_port_equivalence_bar.json`): with identical detections the port gave the same tracks,
  assignments, states and covariances, bit for bit, on every CARRADA, TI AWR1843 and RadarScenes sequence of
  the parity runs, so every score equals Stone Soup's. `radarbench.validation.gnn_equivalence` (lockstep
  comparison), golden reference `tests/gnn_port_golden.json` (`benchmarks/gnn_port_golden.py`), tests
  `tests/test_tracking_gnn.py` (no Stone Soup needed) and `tests/test_validation_tracking_gnn.py` (real data).
- **`tracker="gnn"`** in `carrada.track_quality`, `raw_adc_awr1843.run_chain` and `tracking_scores.ti_scores`,
  `tracker_factory="gnn"` / `"stonesoup"` in `carrada_scores` and `radarscenes_track_scores`;
  `tracking_scores.gnn_factory`, `tracker_factory`. Defaults unchanged.
- New maturity entry, **stable** after a separate check (16 December 2026; scope "verified port of
  Stone Soup 1.9.1's GNN; real-data performance reported, absolute bars not all met"), real-data
  results in docs/validation.md section 10, and when to use which tracker in docs/tracking.md, section 11e.

### Added (tracking round 3: the people coverage gap)
- **`Tracker(confirm_window=None)`**: M hits at any time; a tentative track ends only after
  `tentative_max_misses` misses in a row. Opt-in; default unchanged.
- **`benchmarks/tracking_gap_study.py`**: cause of every pedestrian/cyclist frame Stone Soup GNN covers and
  RadarBench misses, and component swaps. On 12 tuning sequences the gap is tracks not yet confirmed, not
  missing detections.
- **13 more CARRADA sequences** used, chosen by a written label-only rule: 9 tuning
  (`carrada.ROUND3_TUNING_SEQUENCES`), 4 exam (`carrada.ROUND3_EXAM_SEQUENCES`, scored once);
  `carrada.HELD_OUT_SEQUENCES` now names the five held-out sequences explicitly.
- **`carrada.ANYWINDOW_TRACKING`** (frozen in `tests/tracking_final_exam_settings_r3.json`): raises people
  coverage on the untouched exam set (pedestrians 0.73 -> 0.81) but does not reach parity with Stone Soup
  GNN; tracking stays beta. `tests/test_validation_tracking_round3.py` re-runs the numbers.

### Added (tracking round 2: grouping, parity with Stone Soup)
- **Tracking bar for stable is now parity with Stone Soup GNN** on identical detections (set before the
  results; tracking only). Coverage per class within 0.02, false tracks at most 1.10 x, tracks per object
  at most +0.05, GOSPA at most 1.05 x, velocity bias at most 0.05 m/s worse; on every held-out dataset and
  the final exam. Not met: the default tracker fails coverage on CARRADA and RadarScenes held-out; tracking
  stays beta. See docs/validation.md, section 10.
- **`cluster_detections(space="xy", xy_gap=..., noise_sigmas=...)`**: opt-in grouping by distance on the
  ground (metres) and Doppler, optionally widened by each detection's position error. The default rule
  splits most RadarScenes cars into 2+ groups; on the TI AWR1843 car, coverage rises from 0.30 to 0.67.
- **`tracking_scores.parity_check`, `PARITY`, `stonesoup_factory`**; `carrada.PARITY_TRACKING` (a candidate,
  frozen in `tests/tracking_final_exam_settings_parity.json` before held-out scoring);
  `benchmarks/grouping_split_study.py`; `tests/test_validation_tracking_parity.py` (realdata, slow; its
  Stone Soup RadarScenes part runs with `RADARBENCH_RUN_LONG=1`).

### Added (tracking: confirmation and reporting rules)
- **`Tracker(confirmed_first=True)`**: track-priority association. Confirmed tracks are paired with
  detections first and tentative tracks share the rest, so a young duplicate track can no longer take the
  detection its object's confirmed track needed. Off by default.
- **`Tracker(report_misses=m)`**: a confirmed track is reported only while it has missed at most `m` frames
  in a row; it is still kept until `max_misses`, so it resumes with the same id. Off by default.
- **`carrada.PRIORITY_TRACKING`**: the robust settings plus both rules and 4-of-5 confirmation, chosen on the
  tuning data. Scored once on held-out data: coverage up for every class except the TI pedestrian (CARRADA
  pedestrians 0.66 -> 0.70, cyclists 0.86 -> 0.88, cars 0.91 -> 0.93; TI car 0.30 -> 0.38; RadarScenes cars
  0.68 -> 0.71), RadarScenes false tracks 0.62 -> 0.48 per scan, CARRADA false tracks unchanged (0.12). It
  still misses the stable bars, and is not the default (the frozen final exam fixes `ROBUST_TRACKING`).
  Tracking stays beta. See docs/validation.md, section 10.
- **`benchmarks/tracking_confirmation_study.py`**: M-of-N, score-based (likelihood-ratio) and clutter-map
  confirmation, and the two new rules, compared on the tuning data at matched false-track rates. Score-based
  and clutter-map confirmation were no better than M-of-N and were not added to the tracker.
- **Velocity against truth with 95 % intervals** in `tracking_scores`: `carrada_scores` now reports each
  class's velocity error (median with a cluster-bootstrap interval by object pass) and sign agreement;
  `ti_scores` and `radarscenes_track_scores` add `velocity_error_ci` (the frozen RadarScenes outputs are
  unchanged). New `tracking_scores.bootstrap_median`.
- `tests/test_validation_tracking_priority.py` (realdata, slow) re-runs every new number.

### Changed (tracking)
- `Tracker`: the confirmation, tentative-deletion and clutter-density decisions are now small methods
  (`_evidence_enough`, `_tentative_dead`, `_clutter_at`) so other rules can be studied by subclassing;
  results are unchanged.

### Added (Stone Soup cross-check, detection cache, test tiers)
- **`unfold_velocity(v_measured, v_max, v_hint)`** (`radarbench.ambiguity`, also top-level): recovers a
  target's true velocity from its aliased measurement when a hint (a tracker prediction, a second chirp
  rate) is within `v_max` of the truth, returning the unfolded speed and the alias number `k`. Accepts
  arrays as well as single numbers.
- **Optional Stone Soup tracking backend** (`radarbench.tracking_stonesoup`, extra `[stonesoup]`, not part of
  `[all]`). `StoneSoupTracker` runs Stone Soup, an open-source tracking framework (Dstl, MIT licence;
  https://github.com/dstl/Stone-Soup), with the same `update(detections, t)` call and track fields as
  `radarbench.Tracker`, so both can be run on the same detections as a cross-check. Tracking stays beta.
- **GOSPA and chance-level coverage** in `carrada.track_quality` and `raw_adc_awr1843` (`track_gospa`,
  `tracked_chance`). GOSPA is one number per frame: how far tracks sit from objects plus a fixed penalty per
  missed object and per false track. The chance level is the coverage the same tracks score against the truth
  of another moment (CARRADA: half the sequence away, over the boxes the detector saw there; TI AWR1843: 7 s
  later; RadarScenes: 200 scans later). `run_chain` and `track_quality` now accept a ready tracker object as
  `tracker=`.
- **`radarbench.validation.tracking_scores`**: the scoring behind the tracking tables in docs/validation.md,
  pooled over recordings with 95 % cluster-bootstrap intervals (`bootstrap_ratio`, `carrada_scores`,
  `ti_scores`, `radarscenes_track_scores`, the last also named by the frozen final-exam settings).
- **Opt-in detection cache** (`RADARBENCH_CACHE_DIR`): the real-data checks save each recording's detections
  once and reuse them, bit for bit, while the inputs, settings and detection code are unchanged. The code is
  hashed as loaded in memory, and the cache turns itself off if a package file changed after import. Off
  unless the variable is set.
- **`slow` and `realdata` test tiers** (pytest markers). `python -m pytest -m "not slow and not realdata" tests`
  is the quick everyday run; see CONTRIBUTING.md, "Running the tests".

### Changed
- **Faster tracker and notch refinement, same numbers.** `Tracker` remembers the birth-exclusion
  chi-square threshold instead of recomputing it for every track in every frame, and builds its Jacobians from
  plain floats: 4.3x faster on the TI AWR1843 recordings, 5.0x on CARRADA. The pipeline's notch refinement keeps
  its noise model between frames and reads only the fitted Doppler bins: 1.3x faster. Tracks, detections and
  every validation metric are bit-identical to before.
- **`cluster_detections` now defaults to `uncertainty="spread"`** (was `"member"`). A car or a person is not a
  point: its strongest echo jumps between parts (torso, legs, wheels) from frame to frame, so a group's range and
  velocity uncertainty should include how spread out its detections are, not just how well one echo was measured.
  On TI AWR1843 data with everything at its defaults the walking person is tracked in 100 % of frames (81 % with
  `"member"`) and the cyclist in 98 % (31 %). The cost: on CARRADA's range-Doppler maps the default tracker keeps
  more tracks on unlabelled echoes near cars (1.2-5.6 per frame, was 0.6-2.6); merging and sidelobe blanking
  bring them to 0.04-0.17. Pass `uncertainty="member"` for the old behaviour.

### Changed (maturity ladder)
- **Three levels instead of two** (`radarbench.maturity`, docs page "What's proven, and what's not yet").
  *Alpha*: exists and runs; don't trust its numbers yet. *Beta*: matches theory (quantitative tests against theory
  or a simulation with known truth, each with a stated tolerance); real-data results reported even when they miss.
  *Stable*: proven on real radar data within a stated scope, by ten checkable boxes (a bar set before the results,
  independent truth, chance levels, held-out scoring, an untouched final-exam dataset, 95 % intervals on independent
  samples, velocity vs truth, a test that re-runs the evidence, a separate check, a stated scope). Pure maths
  and tooling earn stable against closed-form or published results instead of boxes 2-7.
- Each entry now records its scope, bar, datasets, evidence test, final-exam dataset, separate check, what is not covered
  and what would move it up; tests check that every stable entry fills them and that every named test file exists.
- **Every part that was stable is now "Stable — re-audit pending"**, shown visibly on the maturity page with the
  boxes it has not yet ticked (by default 1, 3, 4, 5, 6, 7 and 9 until someone checks them; no part yet has an
  untouched final-exam dataset or a separate check). The list of parts allowed this flag is frozen
  (`PENDING_REAUDIT_ALLOWED`); every box not listed as open must have its evidence field filled. Each will be
  re-audited or moved down.
- Moved to **alpha** (they have never met real hardware): the GPU (CuPy) engine, every device reader not yet
  verified on a real file (all but the two coffee-can readers), the raw-file readers and AERIS-10 reader, live
  DCA1000 capture, the RadarSimPy bridge, and RadarBench Studio (its tests check that it runs and lays out, not
  its numbers against theory). Their docs pages carry an "Alpha" banner (also in the notebooks), and
  Studio calls an unverified reader "alpha".

### Added (CFAR on real receiver noise; close objects; tracking)
- `cfar`: `equalise=True` on `ca_cfar_2d`, `os_cfar_2d` and `log_cfar_2d` flattens the noise floor across range
  (`range_floor_gain`: each range column divided by its median over Doppler) and raises the threshold by what the
  gain estimate's own noise needs (`gain_log_variance`); `estimate_n_integrated(..., equalise=True)`.
  `PipelineSettings(cfar_equalise=True)` turns it on in `RadarPipeline` (default off, so nothing changes).
- `radarbench.validation.cfar_noise`: false-alarm rates on noise-only cells of real raw data with exact 95 %
  intervals, K = 8 from the channel count. TI AWR1843, equalised, the three method recordings (26.3 M cells):
  CA / OS / log 1.13 / 1.14 / 1.15x at 1e-4, 2.01 (1.51-2.63) / 1.82 (1.34-2.42) / 1.94 (1.44-2.55)x at 1e-6;
  plain CA on the same cells 6.85x and 33.8x. The recording kept untouched for these rates (8.5 M cells): 1.10 /
  1.14 / 1.10x at 1e-4, 1.66 (0.90-2.78) / 2.13 (1.26-3.36) / 1.42 (0.73-2.48)x at 1e-6. KTH/SAAB (plain
  Doppler-only CFAR): CA 1.53x, log 0.83x at 1e-4. CARRADA: `n_integrated="held_out"` (K measured on the other
  sequences). **CFAR stays beta** (1e-6 on one radar only and not within 2x; detection with equalisation not
  checked on real targets).
- `angle.estimate_angles(refine=True)` also refines from "split" starts (a merged peak tried as two) and keeps the
  best maximum-likelihood fit (`angle.ml_residual`). `radarbench.validation.two_target_angle`: two objects 2-14 deg
  apart (beam 14.3 deg) in real TI AWR1843 recordings vs camera, 246 pairs from 19 distinct object pairs: both
  angles within 3 deg for IAA + ML 0.64 (95 % CI 0.58-0.70; by object pair 0.43-0.78), ESPRIT 0.54, MUSIC 0.23,
  Bartlett 0.01, chance <= 0.07. Needs a channel phase calibration and 27-cell snapshots (default 3 x 3: 0.35).
  **Stays beta.**
- `Tracker`: extended-object merging (`merge_range`, `merge_velocity`, `merge_frames`), sidelobe birth blanking
  (`sidelobe_db`, `sidelobe_velocity`) and a Doppler / range-rate consistency test (`range_rate_check`,
  `range_rate_span`), all off by default. `cluster_detections(uncertainty="spread")`. `carrada.track_quality`,
  `label_consistency`, `incompletely_labelled_frames`, `ROBUST_TRACKING`; `raw_adc_awr1843.run_chain(tracker=)`,
  `tracked_where_detected`, `ROBUST_TRACKER`. On CARRADA, TI AWR1843 and RadarScenes: 1.00-1.17 tracks per object
  (buses, trucks 1.6-1.9), tracks on nothing 0.04-0.17 per frame on the held-out CARRADA sequences (was 0.21-0.61)
  and 0.33-0.66 per scan on RadarScenes (was 1.8-2.3), but coverage below the 90 %
  bar for several people/cyclist sequences (61-71 %), RadarScenes (52-81 %) and the TI car (30 %). **Stays beta.**
- Real-data page sections 8 (CFAR on receiver noise), 9 (two objects closer than a beamwidth) and 10 (tracking on
  three datasets), each with "Failures, honestly"; tracking guide section "Parts, ghosts and spurs".

### Fixed
- **Processing chain (stable, re-audit pending): TDM-MIMO detections reported a range uncertainty of up to
  ~1e12 m.** `TDMMIMO` has no `slope` of its own, so the pipeline modelled its range peak as an unwindowed one,
  whose 3-point interpolation error explodes for a peak exactly on a bin; on TI AWR1843 data the median
  `range_std` was 2.8e12 m and trackers ignored range for about half the detections. The base chirp's window is now
  used (median 2 cm, at most 4 cm there), and `detection.interpolation_std` is bounded: expected bin powers include
  the noise floor, and the result never exceeds a uniform guess inside the peak bin. The same function sets
  `velocity_std`, which changes too (by up to about 15 % on TI AWR1843 frames). Consequence: with the honest few-cm
  range error, grouping with the old `"member"` uncertainty made the tracker drop a walking person in ~1 frame in 5
  (the published "1.5 tracks per person, 99 % tracked" had been helped by the bug), hence the new
  `cluster_detections` default above. With the tracking settings above the TI car's coverage fell from 56 % to
  30 %. `run_chain(max_range_std=)` is kept but no longer needed.
- `Tracker` with merging on: a confirmed track removed in a hand-over to a stronger new track stayed in the track
  list for the rest of that update and could be recorded in `deleted_tracks` twice. It is now skipped at once.
- `Tracker`: the M-of-N rule no longer deletes a track that met M of N but is still waiting to confirm.
- `angle.estimate_angles(forward_backward=True)` crashed (the argument shadowed the function).
- `raw_adc_awr1843.read_labels` reads ids written as `167.00`; `cfar_noise` now uses it instead of its own copy.

### Added (false alarms, angle methods, one track per object)
- `radarbench.cfar.estimate_n_integrated`: measures how many independent looks a power map averages, from the map
  itself (spread of log power against its neighbourhood, strong targets set aside). Recovers K = 1-64 within 5 % or one look in
  simulation, also with targets, sidelobe ridges and windowing. A CFAR needs this number; for maps made by someone
  else it is often unknown (CARRADA's maps average 23-24 looks, not the radar's 8 channels).
- `radarbench.cluster_detections` (`radarbench.detection`): merges one object's detections (extended objects,
  micro-Doppler) before tracking. Seed-based by default (a weak object beside a strong one keeps its detection);
  `method="chain"` for single linkage; centroid or peak position.
- `radarbench.validation.carrada`: CFAR false-alarm rates and tracker false tracks on CARRADA (Ouaknine et al.), where
  every mover is labelled. CA / OS / log-CFAR at 0.86x / 0.88x / 1.06x their design rate of 1e-2, finding 99-100 %
  of labelled objects (chance 52-54 %, `objects_found_chance`); 2-4x and 14-27x at 1e-3 and 1e-4, where real
  unlabelled echoes dominate; tracks per object halved by grouping. Tests in `tests/test_validation_carrada.py`.
- `raw_adc_awr1843.angle_method_errors`, `fit_calibration`, `track_counts` and `run_chain(cluster=...)`: nine angle
  methods on the same real detections (all within -1.1 to -2.9 deg of the camera), a calibration fitted on one
  recording and applied to another (ESPRIT's extra offset 0.73 -> 0.10 deg), and 1.5 tracks per walking person
  (was 7.7). Sections 6 and 7 of the real-data page.
- Now **stable**: angle finding (one object; separating close objects is a new beta entry) and channel
  calibration. CFAR and tracking stay beta with the new numbers (CFAR is proven on real maps at a design rate of
  1e-2 only; the default is 1e-6).

### Changed
- `estimate_calibration` fits each channel by least squares (strong snapshots count more; it used to average
  `steering / snapshot`, which let the weakest snapshots dominate) and accepts one reference angle per snapshot.
  A single snapshot gives the same answer as before.

### Added (real raw ADC)
- `radarbench.validation.raw_adc_awr1843`: the full standard chain (FFTs, clutter removal, CFAR, angle, tracker) on
  real raw ADC from a TI AWR1843 car radar (Gao et al., camera-derived truth). Pedestrian found in 100 % of frames
  (chance 22 %), held-out cyclist 79 % (chance 0.4 %); range within ~0.4 m, angle within 1-3.5 deg, Doppler within
  0.04 m/s of the labelled range rate (sign right 94-97 %); tracker velocity as good, but 7-9 tracks per object.
  Section 5 of the real-data page; tests in `tests/test_validation_raw_adc.py`.
- Now **stable**: the processing chain (`pipeline`), peak grouping (`detection`) and the TDM-MIMO waveform model.
  CFAR, angle finding and tracking stay beta, with the new evidence and what is still missing.

### Changed (maturity)
- **Every part is now tagged stable or beta** (`radarbench.maturity`, docs page "What's proven, and what's beta").
  Stable = checked on real recorded data with a known truth or a published reference, or pure maths checked against
  published results; beta = checked against theory and simulation only. Beta parts carry a banner on their docs
  pages and tutorials (also in the Colab notebooks), a Status column in the README's module map, and a note in
  Studio when a recording is opened with an unverified reader. Each beta entry says what would prove it.
- The MIT coffee-can readers (`coffeecan-ranging`, `coffeecan-doppler`) are now `hardware_verified`: on MIT's own
  recordings they deliver exactly what the proven coffee-can decoder does. They are the first verified readers.

### Changed
- RadarBench Studio has a modern look and fits every screen: one theme (`radarbench.studio.theme`) for widgets and plots, rounded cards, a segmented source picker and a highlighted Run button. The plots reflow from two columns to one scrolling column on narrow windows, the settings column is resizable and never clips its contents, the window opens sized to the screen, table rows follow the font size, and fractional display scaling (125 %, 150 %) stays sharp. It works from 1024 px wide to 4K.
- Optional Apple II terminal look for Studio (**View > Theme**, or `--theme apple2`): green phosphor on black, monospace text, square corners, a blinking `]` prompt cursor, inverse-video highlights, green range-Doppler and SAR colour maps, and optional CRT scanlines. Chain colours stay the same in both looks. The choice is remembered.
- Blip follows Studio's look (rounded cyan bubble in Modern; square green bubble and a phosphor-green Blip in the Apple II look) and takes less room: a half-size sprite (still crisp pixels), a speech bubble that hugs its text, and a narrower panel.

### Added
- `write_detections_csv` in `radarbench.devices.csv_detections`: writes detections (pairs, triples, `Frame`s or pipeline results) to a CSV that the `csv-detections` reader reads back exactly, with unmeasured values left empty so they return as NaN, never 0. A frame with no detections writes no row. (madireis, PR #30)
- `oxford-radar` device adapter (`OxfordRadar`, kind `"rd"`) for Oxford Radar RobotCar polar scan PNGs (Navtech CTS350-X): per-azimuth timestamp/sweep-counter/valid metadata decoded, range-azimuth power map with invalid rows masked, and velocity reported as unavailable (NaN, never 0) since the radar measures no Doppler. Pillow is imported lazily. Range bins are labelled at their centres and only rows flagged 255 count as valid, as in the dataset SDK. (kanalia7355, PR #21)
- Vital signs (`radarbench.vitals`): breathing and heart rate from radar phase for CW and FMCW (chest range-bin pick), DC/I-Q-imbalance correction by circle/ellipse fit, arctangent demodulation, breathing-harmonic subtraction, harmonic-sum + autocorrelation rates, sliding-window tracker fused with beat counting, beat-to-beat intervals, quality flag; `ChestMotion`/`ChestTarget`/`ChestEffect` chest simulator. Tutorial 13, docs/vitals.md.
- Validation on clinical 24 GHz radar data (Schellenberger et al. 2020, CC BY 4.0; `radarbench.validation.vitals_clinical`, own Pan-Tompkins ECG truth): resting heart rate 91 % of 20 s windows within ±5 /min (MAE 1.8), no 2x errors; beat intervals RMSE 60 ms; breathing agrees with a thoracic-impedance reference (no firm truth) in 93 % of windows. Research/education only, not a medical device.

### Changed
- `radarbench.report()` now places units in every range, velocity, and angle column header (`range bias (m)`, `range rms (m)`, `vel bias (m/s)`, `vel rms (m/s)`, `ang rms (deg)`), prints plain aligned numbers in rows, and accepts `explain: bool = True` to include a three-line legend for `Pd`, `bias`, and `rms`. (ShashankS1011, PR #20)
- **Renamed from RadarForge to RadarBench** (package `radarbench`, repo `fahmeddd/radarbench`). Recordings
  saved under the previous names still open.

### Added
- `csv-detections` device adapter (`CSVDetections`, kind `"points"`) for generic CSV detection tables with custom
  column mapping, unit conversion, `doppler_sign` and `azimuth_sign`, optional 1-sigma std columns, and RadarBench's
  own point-cloud CSVs. Contributed by GitHub user ShashankS1011 (PR #15).
- `cfar_1d(..., method="log")`, `log_cfar_2d`, and built-in pipeline stage `cfar_method="log"` (log-CFAR: CA-CFAR on
  log power, i.e. a geometric-mean noise estimate that resists strong neighbours). Contributed by GitHub user
  ShashankS1011 (PR #14).
- `radarbench.platform`: a radar on the move (car, ship with roll/pitch/heave, waypoints, recorded tracks) with
  mounting and lever arm; `simulate_frame(platform=, blockers=)`; targets appearing, disappearing and hidden behind
  objects; clutter and multipath that follow the platform; time-varying conditions; `Track.from_platform` for SAR.
- `radarbench.egomotion`: the radar's own velocity from stationary detections (robust RANSAC/MSAC at the
  Cramer-Rao bound), a scan-to-scan ego tracker, a joint multi-radar solve (velocity and yaw rate),
  stationary/moving classification, and world-frame tracking. Scoring now reports ground velocity too.
- `radarbench.scanning`: rotating and electronically scanned beams, scan modulation, hits per scan, beam-shape
  and steering losses, plot extraction and scan-to-scan tracking, PPI images; `simulate_frame(scan=)`.
- `radarbench.beamforming`: tapers on any array, nulls, MVDR/LCMV/GSC/SMI with Reed-Mallett-Brennan and loading
  theory, robust Capon and eigenspace beamformers, sidelobe canceller, nested/coprime/MIMO arrays, beam squint,
  calibration-error and mutual-coupling effects; pipeline stage "beamform" and angle stage "adaptive".
- `radarbench.interference`: other radars (FMCW, pulsed, CW) as simulator effects, ghosts from equal slopes,
  and mitigation by zeroing, windowed zeroing, Burg interpolation, adaptive noise cancellation and spatial
  nulling; chirp randomization (`HoppingFMCW`).
- `radarbench.devices.radarsimpy`: process RadarSimPy simulations by data only (RadarSimPy is GPL and is never
  imported): waveform from its Radar settings, layout/axis/sign conversion with a self-check, `.rsim.npz`
  recordings openable in Studio.
- `radarbench.validation` and "RadarBench on real data": results on RadarScenes, KTH/SAAB and the Glasgow
  human-activity dataset, failures included.
- Studio scenarios: moving car in traffic, rolling boat in a harbour, rotating radar on a boat, a street with
  several radar-equipped cars. Tutorial 12 (beamforming); guides for each new module.
- `simulate_frame` now emits a `UserWarning` when a target's speed exceeds `wf.max_velocity`, explaining the Doppler phase wrap and the aliased speed `v - 2*v_max*round(v / (2*v_max))`. (ShashankS1011, PR #16)
- `plot_range_doppler(..., truth=...)` in `radarbench/plotting.py` to overlay ground-truth targets, labels, matched error lines, and CW truth velocity lines. (ShashankS1011, PR #19)
- Tutorial 1 (`docs/tutorials/01_first_frame.md` and `notebooks/01_first_frame.ipynb`): section 6.5 "Try it yourself" hands-on resolution exercise for range bandwidth and chirp count. (ShashankS1011, PR #17)
- Runnable doctest `Examples` sections (with mid-frame truth explanation) on `match_detections` and `report` in `radarbench/metrics.py`. (ShashankS1011, PR #18)
- `radarbench.clutter`: ground (constant-gamma), sea (NRL 2012 by sea state) and rain clutter as simulator effects,
  with Rayleigh/Weibull/log-normal/K statistics, internal-motion Doppler spectra (Gaussian, Billingsley), platform
  motion, radar-equation CNR predictions, MTI improvement factor and CA-CFAR false-alarm rate in K clutter.
- `radarbench.multipath`: two-ray multipath (flat or 4/3 earth) with Fresnel reflection for sea, fresh water,
  ground and concrete, Ament/Miller-Brown roughness and divergence; image echoes with their own range and Doppler.
- Simulator: an `effects=` hook for extra echoes on every waveform family, a fast exact FMCW renderer, and echoes
  that follow true target motion through the dwell (raw Doppler on crossing or accelerating targets was biased by
  up to ~0.14 m/s vs mid-dwell truth; now ~0.001 m/s). `Target.acceleration`, `CartesianTarget.ax/ay/az`.
- Studio scenarios: ground-clutter street, sea-clutter harbour, rain, low boat over water with multipath.
- Tutorial 11 (clutter and multipath), clutter, multipath and simulator guides.
- Blip, the RadarBench robot, is now a tutorial guide: a welcome and 4–5 tips in every tutorial and Colab
  notebook, and an optional Studio panel (View > Blip) with context tips, result explanations (range and
  velocity, and whether a difference is real or noise), an idle animation and a reduce-motion option.
- `radarbench.inject`: synthetic target injection. Add noise-free simulated targets (FMCW, pulsed, CW, stepped,
  TDM-MIMO, PMCW) to a real recording, with strength set by SNR against the recording's own noise floor or by RCS
  through the radar equation and an ADC scale calibrated from a corner reflector (`calibrate_adc_scale`); clipping
  guard for int16/ADC-limited data; `InjectionRecord` (JSON) holds the exact injected truth; `score` reports
  detection plus range AND velocity error against it. `from_external_cube` / `inject_echo` take raw baseband arrays
  from other simulators as data only; `suggest_convention` checks their axis, conjugation and Doppler-sign
  conventions from one known target. Injection guide and Tutorial 10.
- Tracker: iterated EKF update (`iterations=10`) so tracked radial velocity is no worse than raw Doppler (it was
  ~20x worse); per-detection `range_std`; continuous white-noise process noise; opt-in `motion="adaptive"` IMM that
  improves noisy targets (radial velocity 18.7 -> 12.4 mm/s in the test bench).
- README quickstart (tested), animated range-Doppler GIF, "Help test my radar" issue form, ROADMAP.md.
- Studio: tracker motion `adaptive` in the chain menu, `--b motion=adaptive` in batch mode, with help text.
  On the weak-target scenario it cuts radial-velocity error 5.37 -> 3.95 cm/s and range error 1.97 -> 1.68 cm.
- `sar.load_coffeecan_sar(rail_direction="+x"|"-x")`: says which way the cart moved along the rail
  (a recording can't tell). `"-x"` reproduces MIT's published warehouse image, which was previously mirrored.
- `sar.Track.velocity_x`: signed platform velocity along x. `moving_target_shift` and
  `radial_velocity_from_shift` now take signed velocity, so the shift flips correctly with travel direction.
- `detection_theory`: exact detection probability for Swerling 0–4 targets
  (coherent and non-coherent integration), ROC curves, required SNR (exact and
  Shnidman), integration and fluctuation loss, binary M-of-N integration.
- `budget`: maximum detection range per target type from the detectability factor.
- `angle`: beamscan, diagonal-loading control, root-MUSIC, unitary ESPRIT (1-D/2-D), IAA, spatial smoothing,
  ML refinement, Cramér–Rao bound; new pipeline angle stages; golden-section peak refinement.
- `ml`: labelled datasets with seeded splits, .npz export and optional PyTorch support (`[ml]` extra).
- New waveforms (phase codes, stepped frequency, NLFM, PMCW, mismatched filters); native and SigMF
  recordings can store them.
- `FMCW.chirps_reversed`: keeps range-Doppler coupling correct when an adapter reverses chirp order.

### Fixed
- Recordings written under the project's previous package name open again (native and SigMF).
- Flipping the Doppler sign no longer shifts range by the range-Doppler coupling term.
- Velocity uncertainty inside the clutter notch now uses the true correlated-noise covariance
  (it was 15–20 % too large).

### Changed
- `budget.albersheim_snr_db` docstring now states its measured error against the exact result.

## [0.3.0] - first public release

The project was developed privately under the name **openrad** and is published as
**RadarBench** (`pip install radarbench`, `import radarbench`). There is no separate
`openrad` package on PyPI; if you used a private copy, replace `openrad` with `radarbench`
in your imports.

### Added
- Radar types: FMCW, TDM-MIMO, pulsed (rectangular, LFM and phase-coded pulses: Barker,
  Frank, P4) and CW Doppler, with uniform linear / rectangular arrays.
- Simulation of raw data for every radar type, with targets defined in polar or Cartesian
  coordinates.
- Processing: range compression, windows, static-clutter removal, MTI, Doppler processing.
- CFAR detectors (CA, OS, GO, SO) with thresholds computed exactly from the noise statistics.
- Angle finding: Bartlett, MVDR, MUSIC, ESPRIT, source counting, azimuth + elevation.
- Detections, 3-D point clouds, DBSCAN clustering, PCD/CSV export.
- Micro-Doppler spectrograms, features and classifiers.
- Multi-target EKF tracker and alpha-beta filter.
- SAR backprojection, staggered-PRF unwrapping, ambiguity function, receiver calibration,
  radar-equation link budgets.
- `RadarPipeline` with a stage registry for plugging in your own clutter filter, CFAR,
  angle estimator or post-filter; `bench` for scoring a chain against truth (detection
  probability, false alarms, range, velocity and angle errors).
- Device and file readers: TI mmWave (DCA1000 and UART), Infineon, Acconeer, ADI Phaser,
  OmniPreSense, AERIS-10, SigMF, CW audio, ROS 2 messages / rosbag2 / MCAP, public datasets,
  and a native recording format.
- The MIT coffee-can radar: WAV reader, Doppler, range-time-intensity and SAR modes.
- **Studio**: a desktop app (PySide6 + pyqtgraph) for A/B testing two processing chains on
  the same data, with plug-ins, batch mode and offscreen screenshots. Command:
  `radarbench-studio`. Ready-to-run apps for Windows, macOS and Linux are attached to each
  GitHub release.
- Documentation site with tutorials and an API reference generated from the docstrings.
- Continuous integration on Linux, Windows and macOS with Python 3.10 to 3.13.

[Unreleased]: https://github.com/fahmeddd/radarbench/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/fahmeddd/radarbench/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/fahmeddd/radarbench/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/fahmeddd/radarbench/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/fahmeddd/radarbench/releases/tag/v0.4.0
[0.3.0]: https://github.com/fahmeddd/radarbench/releases/tag/v0.3.0
