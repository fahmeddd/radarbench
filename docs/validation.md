# RadarBench on real data

A simulator can only test whether the code does what *we think* radar physics
does. Real recordings test it against what the world actually does: real
noise, real clutter, real people, birds and cars. This page runs RadarBench on
eight public datasets and reports the numbers, including the places where
RadarBench does badly.

No data ship with RadarBench, and none ever will: the datasets have their own
licences, so you download them yourself (instructions below). The code lives in
`validation`, and `tests/test_validation_real.py`,
`tests/test_validation_raw_adc.py`, `tests/test_validation_carrada.py`, `tests/test_validation_cfar_noise.py`,
`tests/test_validation_two_target_angle.py` and `tests/test_validation_tracking.py` repeat the main checks on smaller slices. Those tests are skipped when the data are missing.

```text
$RADARBENCH_DATA_DIR/
  kth_saab/data_SAAB_SIRS_77GHz_FMCW.mat
  glasgow848/x/1 December 2017 Dataset/ ... 7 March 2019 West Cumbria Dataset/
  radarscenes/RadarScenes/data/sensors.json, sequence_1/, sequence_10/, ...
  gao_rawadc/Automotive/2019_04_09_pms1000/{radar_raw_frame/, text_labels/}, ...
  carrada/Carrada/2020-02-28-12-16-05/{range_doppler_raw/, annotations/box/}, ...
  coloradar/{calib/, 2_23_2021_edgar_classroom_run0.zip, ...}
  st_andrews/drone_project/data/{24GHz/, 94GHz/}
```

```bash
export RADARBENCH_DATA_DIR=/path/to/your/data
python -m pytest -q tests/test_validation_real.py
```

Some words used below:

* **Radial velocity / Doppler.** Only motion *along the line of sight* changes
  the echo's phase from one chirp to the next. That phase change is the
  Doppler shift, and it gives the radial velocity. In RadarBench, positive
  means moving away.
* **Bias, RMS, percentiles.** For an error `e = measured - truth`: the bias is
  the mean of `e` (a systematic offset), RMS is `sqrt(mean(e^2))` (the typical
  size, dominated by the worst cases), and "p50 |e|" / "p95 |e|" mean half / 95 %
  of the errors are smaller than this.
* **Precision and recall.** For one class, say "person": recall is the share of
  the real people that were called "person". Precision is the share of the
  "person" answers that really were people. A **confusion matrix** counts every
  (true, predicted) pair: rows are the truth, columns the answer.
* **Balanced accuracy** is the mean of the recalls. Guessing scores 1 / (number
  of classes) on it however unbalanced the classes are. Plain accuracy can look
  great just by always answering the most common class.
* **Leakage.** If pieces of the same recording (the same person on the same
  day, the same car) are in both the training and the test set, the classifier
  can recognise the *recording* instead of the *class*, and the scores come out
  too good. Every split on this page keeps whole recordings, person numbers or objects
  on one side only. That is not perfect: a few people and birds appear under two
  numbers (named in the KTH/SAAB and Glasgow sections).

---

## The tests, one page each

| section | subject |
|---|---|
| 1 | [People, birds and small multirotor aircraft: KTH/SAAB 77 GHz FMCW](validation/01_people_birds_multirotors.md) |
| 2 | [Everyday human activities: University of Glasgow, 5.8 GHz FMCW](validation/02_everyday_human_activities.md) |
| 3 | [A moving car: RadarScenes, 77 GHz automotive radar](validation/03_a_moving_car.md) |
| 4 | [Vital signs: 24 GHz CW radar vs ECG and impedance](validation/04_vital_signs.md) |
| 5 | [The full chain on raw ADC data: TI AWR1843, 77 GHz car radar](validation/05_the_full_chain_on_raw_adc.md) |
| 6 | [Angle methods, calibration, and one track per object](validation/06_angle_methods.md) |
| 7 | [CFAR false alarms and false tracks: CARRADA, 77 GHz maps](validation/07_cfar_false_alarms_and_false_tracks.md) |
| 8 | [CFAR on real receiver noise: TI AWR1843 and KTH/SAAB](validation/08_cfar_on_real_receiver_noise.md) |
| 9 | [Two objects closer than a beamwidth: TI AWR1843, camera truth](validation/09_two_objects_closer_than_a_beamwidth.md) |
| 10 | [Tracking on CARRADA, TI AWR1843 and RadarScenes](validation/10_tracking.md) |
| 11 | [Verified ports of published angle methods (doatools, Acoular, pyroomacoustics)](validation/11_ported_angle_methods.md) |
| 12 | [Single-target filters: a verified port of FilterPy](validation/12_single_target_filters.md) |
| 13 | [Per-detection uncertainty: error bars a tracker can trust](validation/13_per_detection_uncertainty.md) |
| 14 | [Track confirmation under realistic error bars](validation/14_track_confirmation_under_realistic_error_bars.md) |
| 15 | [From raw data to points: RadarBench's chain beside TI's documented one](validation/15_from_raw_data_to_points.md) |
| 16 | [False points at 0 m, and how to remove them](validation/16_false_points_at_0_m.md) |
| 17 | [3-D points from a moving radar: ColoRadar, beside a lidar and the TI board's own points](validation/17_points_from_a_moving_radar_round_1.md) |
| 18 | [Left and right: a mirror in our own antenna list, corrected](validation/18_left_and_right.md) |
| 19 | [3-D points from a moving radar, second round: a fairer height test, and the final exam](validation/19_points_from_a_moving_radar_round_2.md) |
| 20 | [Naming road users, with groups found automatically: RadarScenes](validation/20_naming_road_users.md) |
| 21 | [3-D points from a moving radar, third round: strength and agreement checked separately](validation/21_points_from_a_moving_radar_round_3.md) |
| 22 | [A radar that moves: predicting what it sees, and finding its own speed](validation/22_a_radar_that_moves.md) |
| 23 | [Drone or not, from the Doppler picture: St Andrews, 24 and 94 GHz](validation/23_drone_or_not.md) |
| 24 | [Points and range-Doppler picture together: people, cyclists and cars](validation/24_two_views.md) |

Earlier texts, release notes and comments in the code say "section 14 of the real-data page": the numbers are those of this table.

## Summary

| what | dataset | result |
|---|---|---|
| Doppler bias on a fixed reflector | KTH/SAAB | −3 mm/s (RMS 26 mm/s, 0.13 m/s bins) |
| Doppler of people vs range rate | KTH/SAAB | median \|e\| 0.21 m/s (truth itself ~0.3 m/s) |
| person / bird / multirotor / reflector, per 15 ms | KTH/SAAB | balanced acc. 0.85 (bird precision 0.49) |
| same, per 1 s of scans | KTH/SAAB | balanced acc. 0.96 |
| six indoor activities, person-disjoint | Glasgow | balanced acc. 0.62 (sit vs stand near chance) |
| same, new site and new people | Glasgow | balanced acc. 0.55 (5 activities) |
| ego speed, one radar, one scan | RadarScenes | median 1–2 cm/s; 0.01–0.17 % of scans off by > 0.5 m/s |
| own speed, one radar, one scan, final exam (stable) | RadarScenes / ColoRadar | car 0.032 m/s [0.021, 0.049] (chance 4.8); hand-carried rig, 3-D, 0.10 to 0.13 m/s root mean square per axis (chance 0.31 to 0.77) |
| apparent speed of stationary things predicted from logged motion (`platform`, stable), final exam | RadarScenes / ColoRadar | car 0.051 m/s (chance 2.6); rig 0.053 (chance 0.37) |
| ego speed, four radars combined | RadarScenes | median 0.9–1.6 cm/s (with 120 ms lag fix), 0 scans off by > 0.5 m/s |
| stationary/moving per detection | RadarScenes | 97–99 % agreement with the dataset's compensation |
| person, cyclist or car, from points and range-Doppler picture together (`twoviews`, beta), whole days held out | TI AWR1843 77 GHz | 80 % right (points alone 75 %, picture alone 74 %, chance 33 %); gain over the points 5.4 [0.8, 11.0] points; not an exam |
| drone or not, from 2 s of Doppler pictures (`dronebird`, beta), 64 exam recordings | St Andrews 24 GHz | drones found and others left alone 98.1 % on average [94.6, 100.0] (chance 50 %); birds called a drone 3.8 %; moving drones 96.2 %, but 85 % (42 % when faint) without the flying session that training and exam share; with faded blades in training 91 % (60 %) on a flight held out |
| road users with automatic groups (`roadusers`, stable), 28 untouched recordings | RadarScenes | macro F1 over 5 moving classes 0.774 [0.725, 0.797] per point (published 0.49 to 0.78; all cars 0.10); 81 % of objects named correctly (always car 57 %) |
| five road-user classes, object-disjoint | RadarScenes | balanced acc. 0.73 (two-wheeler precision 0.11) |
| heart rate at rest, 20 s windows vs ECG | clinical 24 GHz CW | 91 % within ±5 /min, MAE 1.8 /min, no 2x errors |
| beat-to-beat intervals at rest vs ECG | clinical 24 GHz CW | RMSE 60 ms (13–105 ms per person), 92 % within 50 ms |
| breathing rate vs a thoracic-impedance reference (no firm truth) | clinical 24 GHz CW | agrees within ±2 /min in 93 % of windows |
| full chain on raw ADC: pedestrian found vs camera truth | TI AWR1843 77 GHz | 100 % (chance 22 %), range −0.19 m, angle +1.9° |
| full chain on raw ADC: cyclist found (held out) | TI AWR1843 77 GHz | 79 % (chance 0.4 %), range +0.40 m, angle +1.3° |
| Doppler vs labelled range rate, moving frames | TI AWR1843 77 GHz | median +0.04 / −0.03 m/s, sign right 94–97 % |
| tracker radial velocity vs labelled range rate | TI AWR1843 77 GHz | median +0.02 / +0.00 m/s; 5–6 tracks per object without grouping |
| nine angle methods vs camera azimuth (same detections) | TI AWR1843 77 GHz | all within +1.1 to +2.9°; pedestrian 100 % found (chance 16 %) |
| ESPRIT vs Bartlett, held-out calibration | TI AWR1843 77 GHz | gap 0.73° uncalibrated, 0.10° calibrated |
| tracks per walking person, all defaults (grouped first) | TI AWR1843 77 GHz | 1.2 (5.5 ungrouped), tracked 100 %, 5.6 tracks off the object per frame, velocity −0.03 m/s |
| noise averaging measured from the maps | CARRADA 77 GHz | 23–24 looks on all 8 sequences |
| CFAR false-alarm rate at design 1e-2 (CA / OS / log) | CARRADA 77 GHz | 0.86x / 0.88x / 1.06x; objects found 99–100 % (chance 52–54 %); floor of real echoes ~2e-3 |
| tracks per object, grouped with defaults (people, bikes / cars) | CARRADA 77 GHz | 0.9–1.4 / 2.0–2.3; 0.3–5.6 tracks on no labelled object per frame |
| CFAR false-alarm rate, equalised + balanced channels, on raw receiver noise (beta) | TI AWR1843 77 GHz | second (untouched) exam, 33.1 M cells, CA / OS / log: 1.18 / 1.19 / 1.18x at 1e-4 (upper limits 1.21–1.23x), 2.12 / 2.15 / 2.12x at 1e-6 (upper 2.63–2.71x): passes 2x at 1e-4, fails at 1e-6; re-analysed with a fixed mover detector 1.18x / 2.10x, labels-only bound 1.42x / 22x; tuning 1.05–1.07x and 1.53–1.56x |
| CFAR false-alarm rate on the fast-speed cells (tried as a second radar) | Glasgow 5.8 GHz | CA 50.6x at 1e-4, 2,664x at 1e-6: persistent Doppler lines, not noise; unusable for this test |
| two objects closer than a beamwidth, both within 3° (beta) | TI AWR1843 77 GHz | IAA + split-start ML 0.64 (0.58–0.70), ESPRIT 0.54, Bartlett 0.01; chance ≤ 0.07; 19 object pairs |
| tracker with merging and blanking (beta) | CARRADA, TI AWR1843, RadarScenes | 1.00–1.17 tracks per object (buses 1.6–1.9); tracks on no labelled object 0.04–0.17 per frame on the held-out CARRADA sequences (was 0.21–0.61; the held-out car sequence 0.61 → 0.06) and 0.33–0.66 per scan on RadarScenes (was 1.8–2.3); coverage 30–99 % |
| GNN tracker ported from Stone Soup (the default) vs Stone Soup 1.9.1, identical detections | CARRADA, TI AWR1843, RadarScenes | identical tracks, assignments, states and covariances on 55,692 frames (0 mismatches); held-out CARRADA pedestrians 0.89 covered, 0.28 false tracks per frame |
| single-target filters ported from FilterPy vs FilterPy 2.0.0 (stable as a verified port) | simulation, TI AWR1843 77 GHz | 0 mismatches in 4,400 outputs (60,000 steps) and 28,098 real steps (fixed noise), worst 2.6e-10; RadarBench's own EKF, IMM and alpha-beta equal to FilterPy where the maths is the same |
| per-detection error bars vs camera truth, held-out (RMS of error / error bar; 1 = honest) | TI AWR1843 77 GHz | range 1.00, Doppler 1.32 (was 180 and 2,406); 93 % and 97 % within two error bars; people over-, cars under-covered |
| filter position / radial / 2-D velocity error vs camera, held-out single objects, fixed noise (reported, not claimed) | TI AWR1843 77 GHz | 0.38 m / 0.27 m/s / 0.60 m/s for every filter (raw detections 0.41 m / 0.28 m/s; chance 8.2 m / 2.7 m/s / 3.1 m/s); default unchanged (no evidence for a switch) |
| track confirmation by track score + weak-part rule vs today's defaults, held-out (beta, opt-in: bar missed) | TI AWR1843 77 GHz | duplicates per object −43 %, off-object moving short-lived tracks −30 % (bar −40 % each; exam −30 % / −41 %, or −39 % with the corrected antenna order); velocity 0.30 m/s radial, 0.60 m/s 2-D, unchanged; the weak-part rule loses real people beside a stronger echo (own track 434 → 283 of 516 close-pair object-frames, tuning) |
| raw data to points, step by step, vs OpenRadar's re-creation of TI's chain (with its defects repaired) | simulation, TI AWR1843 77 GHz | FFTs, TDM correction, angle FFT and x, y, z agree within 1e-6 or better |
| the same points as the TI-style chain, held-out (beta) | TI AWR1843 77 GHz | **no**: 17 % of RadarBench's points and 86 % of the TI-style ones have a partner (bar 90 %); in simulation 99.6–100 % |
| point error vs camera, held-out: RadarBench / TI-style (beta) | TI AWR1843 77 GHz | range 0.20 / 0.22 m, azimuth 1.5 / 1.5°, radial velocity 0.29 / 0.31 m/s (all classes pooled; cars alone miss the limits); height not tested |
| false points at 0 m, `chirp_offset="mean"` (opt-in) against the default | TI AWR1843 77 GHz | held-out 4.9 → 0 per frame, exam 5.9 → 0; object found, range, azimuth and radial velocity (0.29 and 0.35 m/s) unchanged. Last range bin 1.7 → 0.1 and 3.2 → 0.4, but most of those left are new ghosts of ordinary echoes. Misses the bar as first written |
| 3-D points from a hand-carried radar vs lidar, held-out: `points_3d` / the TI board's own points (first round, beta: 61 of 62 rules met; second round, section 19: final exam missed, 94 of 98; third round, section 21, stable: 124 of 124 twice) | ColoRadar AWR1843 77 GHz | lidar surface there 0.82 / 0.74 (chance 0.29); speed error 0.061 / 0.081 m/s (chance 0.39); height above level right 0.79 / 0.68 (mirrored 0.60, flat 0.61) |
| the same with `TWO_CHECKS` (stable), final exam of six new recordings: ours / the TI board's own points | ColoRadar AWR1843 77 GHz | lidar surface there 0.75 / 0.71 (chance 0.29); speed error 0.050 / 0.067 m/s (chance 0.32); 1.13 times the board's surface cells (1.00 where the board is not at its 160-point limit) |
| the TI board's own point list, reproduced from raw samples | ColoRadar AWR1843 77 GHz | 99.6 % of its range-Doppler cells, 92 % of its points (chance 7 %) |

Reproduce: every number on this page comes from the `validation/` folder of the [repository](https://github.com/fahmeddd/radarbench). It is not part of the installed package: clone the repository to run it.
`kth_saab.recording_table` + `cross_validate`;
`glasgow.feature_table` + `person_disjoint_cv` / `held_out_test`;
`radarscenes.ego_velocity_validation` and `radarscenes.ego_motion_modes` (per scan,
tracked, multi-sensor; each with `odometry_lag_s=0` and `-0.12`),
`cluster_dataset` + `kth_saab.cross_validate`. Full runs take about 4 min
(KTH/SAAB), 18 min (Glasgow, which parses 15 GB of text), 6 min (RadarScenes
per scan) and 24 min (RadarScenes, all ego-motion modes, one lag) on one or two CPU cores.
Sections 5 and 6: `raw_adc_awr1843` (about 2 min per sequence and method set).
Section 7: `carrada` (about 10 min for eight sequences). Section 8: `cfar_noise`. Section 9:
`two_target_angle`. Section 10: `carrada.track_quality` and `raw_adc_awr1843.run_chain`. Section 14:
`confirmation_retune` (about 2 min per TI recording for the detections, then seconds per tracker run).
Section 15: `point_cloud_chain`. Section 16: `zero_range`. Section 17: `point_cloud_coloradar` (about 2 min per recording).
Section 23: `st_andrews` (about 1 min per 6,000 pictures on four cores).
