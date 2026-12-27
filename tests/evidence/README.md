# Evidence: pass marks and results

Every claim that a part of RadarBench works on real recordings is backed by files in one of these folders. The sections are those of
[docs/validation.md](../../docs/validation.md).

| file | what it is | may it change? |
|---|---|---|
| `bar.json` (`bar2.json`, ...) | the pass marks, committed **before** the recordings were scored | **never.** A bar that proves wrong gets a successor, and both stay |
| `split.json` | which recordings are for tuning, for the held-out step and for the final exam | only by adding a round |
| `frozen.json` | the settings (or the fingerprint of the model) that were scored | never |
| `results.json` | the scores, and which rules were missed | only if a bug in the scoring is found; old values stay beside the new |
| `golden.json` | outputs of a reference library, to compare a port with | when the reference version changes |

These files keep the names of their day: what they call `radarbench.validation` is now the folder `validation/`.

A test named in `radarbench/maturity.py` (`evidence_test`) computes the stored scores again wherever the recordings are present. How a part earns its label is explained in
[docs/maturity.md](../../docs/maturity.md).

| folder | subject | files (name before 23 December 2026) |
|---|---|---|
| `angle_ports/` | Ported angle methods against their original libraries | `golden.json` (`angle_ports_golden.json`), `results.json` (`angle_ports_results.json`) |
| `beamforming/` | Beamforming (adaptive nulling) | `bar.json` (`beamforming_bar.json`) |
| `detection_uncertainty/` | Error bars of detections (section 13) | `bar.json` (`detection_uncertainty_bar.json`), `results.json` (`detection_uncertainty_results.json`) |
| `dronebird/` | Drone or not, from the Doppler picture (section 23) | `bar.json`, `split.json`, `results.json`, `model/` (the trained model that was scored), `fading.json` and `model_faded/` (training with fainter blades, whole flights held out), all new |
| `filters_filterpy/` | Kalman filters against FilterPy | `bar.json` (`filters_filterpy_bar.json`), `golden.json` (`filters_filterpy_golden.json`), `results.json` (`filters_filterpy_results.json`) |
| `gnn_port/` | The GNN tracker against Stone Soup | `equivalence_bar.json` (`gnn_port_equivalence_bar.json`), `golden.json` (`gnn_port_golden.json`) |
| `left_right/` | The mirrored antenna list, corrected (section 18) | `bar.json` (`left_right_bar.json`), `results.json` (`left_right_results.json`) |
| `moving_radar/` | A radar that moves, and its own speed (section 22) | `egomotion_bar.json` (`egomotion_bar.json`), `bar.json` (`moving_radar_bar.json`), `bar2.json` (`moving_radar_bar2.json`), `results.json` (`moving_radar_results.json`) |
| `point_cloud/` | Raw data to points beside the TI-style chain (section 15) | `bar.json` (`point_cloud_bar.json`), `golden.json` (`point_cloud_golden.json`), `results.json` (`point_cloud_results.json`) |
| `points3d/` | 3-D points from a moving radar (sections 17, 19, 21) | `bar.json` (`point_cloud_coloradar_bar.json`), `bar2.json` (`point_cloud_coloradar_bar2.json`), `bar3.json` (`point_cloud_coloradar_bar3.json`), `results.json` (`point_cloud_coloradar_results.json`), `split.json` (`point_cloud_coloradar_split.json`) |
| `roadusers/` | Naming road users (section 20) | `bar.json` (`roadusers_bar.json`), `frozen.json` (`roadusers_frozen.json`), `results.json` (`roadusers_results.json`) |
| `track_confirmation/` | When a track counts as confirmed (section 14) | `bar.json` (`confirmation_retune_bar.json`), `close_pairs.json` (`confirmation_retune_close_pairs.json`), `frozen.json` (`confirmation_retune_frozen.json`), `results.json` (`confirmation_retune_results.json`), `sensitivity.json` (`confirmation_retune_sensitivity.json`) |
| `tracking/` | RadarBench's own tracker: settings frozen for its final exams | `settings.json` (`tracking_final_exam_settings.json`), `settings_parity.json` (`tracking_final_exam_settings_parity.json`), `settings_r3.json` (`tracking_final_exam_settings_r3.json`) |
| `twoviews/` | Points and range-Doppler picture together (section 24) | `results.json`, new; a comparison, so no bar |
| `zero_range/` | False points at 0 m (section 16) | `bar.json` (`zero_range_bar.json`), `frozen.json` (`zero_range_frozen.json`), `results.json` (`zero_range_results.json`) |

Older commit messages, and the texts inside the bar files themselves, use the old names: a bar is not edited after the fact, not even its wording.
