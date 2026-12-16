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
    "test_ml.py::test_tiny_cnn_trains_deterministically_and_beats_chance",
    "test_notebooks.py::test_notebook_runs_clean[08_studio_plugin]",
    "test_review_v2.py::test_tutorial_output_matches_the_text_shown_to_the_reader[08_studio_plugin]",
    "test_review_v2.py::test_tutorial_output_matches_the_text_shown_to_the_reader[11_clutter_multipath]",
    "test_review_v4.py::test_sar_moving_target_shift_matches_r_vr_over_signed_v",
    "test_review_v5.py::test_every_family_crossing_target_unbiased_through_pipeline[mimo]",
    "test_studio.py::test_screenshot_and_window_use_the_given_recording",
)


def pytest_collection_modifyitems(config, items):
    for item in items:
        nodeid = item.nodeid.split("tests/", 1)[-1]
        if any(nodeid == s or nodeid.startswith(s + "[") for s in SLOW):
            item.add_marker(pytest.mark.slow)
