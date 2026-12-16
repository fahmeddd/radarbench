"""Test tiers. The fast tier, ``python -m pytest -m "not slow and not realdata" tests``, leaves out:

* ``realdata`` tests, which need a downloaded dataset (marked where each test checks for its data), and
* ``slow`` tests, listed below: those measured over about 10 s (``python -m pytest --durations=0``,
  2 CPU cores). A listed id that no longer exists only means that test runs in the fast tier again.

CI runs the full suite, so the marks change what runs locally, never what is checked before a merge.
"""
import pytest

#: Test ids (``file::function``, optionally with ``[parameters]``) marked ``slow``.
SLOW = (
    "test_egomotion.py::test_world_frame_tracking_crossing_car_and_pedestrian",
    "test_egomotion.py::test_world_frame_warns_when_radar_turns_without_attitude",
    "test_ml.py::test_ml_doc_runs",
    "test_ml.py::test_tiny_cnn_trains_deterministically_and_beats_chance",
    "test_notebooks.py::test_notebook_runs_clean[08_studio_plugin]",
    "test_review_v2.py::test_tutorial_output_matches_the_text_shown_to_the_reader[08_studio_plugin]",
    "test_review_v2.py::test_tutorial_output_matches_the_text_shown_to_the_reader[11_clutter_multipath]",
    "test_review_v4.py::test_sar_moving_target_shift_matches_r_vr_over_signed_v",
    "test_review_v5.py::test_every_family_crossing_target_unbiased_through_pipeline[mimo]",
    "test_studio.py::test_screenshot_and_window_use_the_given_recording",
    # real-data tests (also marked realdata)
    "test_validation_carrada.py::test_cfar_false_alarm_rate_on_real_noise[os]",
    "test_validation_carrada.py::test_grouping_halves_tracks_per_object",
    "test_validation_cfar_noise.py::test_awr1843_equalised_cfar_at_design_rate[ca]",
    "test_validation_cfar_noise.py::test_saab_doppler_cfar_near_design_rate",
    "test_validation_raw_adc.py::test_calibration_fitted_on_one_recording_fixes_esprit_on_another",
    "test_validation_raw_adc.py::test_cyclist_held_out_accuracy",
    "test_validation_raw_adc.py::test_every_angle_method_matches_the_camera",
    "test_validation_raw_adc.py::test_grouping_detections_gives_about_one_track_per_person",
    "test_validation_raw_adc.py::test_pedestrian_conventions_and_accuracy",
    "test_validation_real.py::test_glasgow_activity_classification_person_disjoint",
    "test_validation_real.py::test_kth_doppler_sign_and_velocity",
    "test_validation_real.py::test_radarscenes_tracked_and_multi_sensor",
    "test_validation_tracking.py::test_gao_cyclist_one_track_with_camera_velocity",
    "test_validation_tracking.py::test_radarscenes_cars_one_track_and_fewer_false_tracks",
    "test_validation_two_target_angle.py::test_real_two_people_closer_than_a_beamwidth",
    "test_vitals.py::test_real_all_recordings_pooled",
)


def pytest_collection_modifyitems(config, items):
    for item in items:
        nodeid = item.nodeid.split("tests/", 1)[-1]
        if any(nodeid == s or nodeid.startswith(s + "[") for s in SLOW):
            item.add_marker(pytest.mark.slow)
