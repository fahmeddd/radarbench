"""Preset scenarios with the radar on a moving platform (bench + Studio).

Each run reports range, radial velocity relative to the radar AND ground
(ego-compensated, world-frame) velocity against truth.
"""

import math

import numpy as np
import pytest

from radarbench.bench import SCENARIOS, compare_table, run_chain
from radarbench.platform import MovingRadarScenario, RelativeTruth, ground_velocity_summary
from radarbench.studio import core

NAMES = ["moving_car_traffic_77ghz", "rolling_boat_harbour_9ghz", "rotating_radar_boat_9ghz"]
FRAMES = {"moving_car_traffic_77ghz": 3, "rolling_boat_harbour_9ghz": 3, "rotating_radar_boat_9ghz": 8}


def test_presets_are_listed_in_bench_and_studio():
    listed = dict(core.scenario_names())
    for n in NAMES:
        assert isinstance(SCENARIOS[n], MovingRadarScenario)
        assert n in listed and len(listed[n]) > 200  # a real beginner description


@pytest.mark.parametrize("name", NAMES)
def test_preset_scores_range_radial_and_ground_velocity(name):
    sc = SCENARIOS[name].with_(n_frames=FRAMES[name])
    run = run_chain(sc, None, keep_frames="none")
    s = run.summary
    assert all(isinstance(t, RelativeTruth) for tr in run.truth for t in tr)
    g = ground_velocity_summary(run.scores, run.truth)
    print(f"{name}: pd {s['pd']:.3f}, range RMSE {s['range_rmse']:.3f} m, radial velocity RMSE "
          f"{s['velocity_rmse']:.3f} m/s, ground velocity RMSE {s['ground_velocity_rmse']:.3f} m/s "
          f"(bias {s['ground_velocity_bias']:+.3f}), angle RMSE {s['angle_rmse']:.2f} deg, "
          f"false/frame {s['false_per_frame']:.1f}")
    assert s["ground_velocity_rmse"] == pytest.approx(g["ground_velocity_rmse"])
    assert s["pd"] >= 0.9
    assert s["range_rmse"] < 0.5 * s["range_bin"]
    assert s["velocity_rmse"] < 0.2 * s["velocity_bin"]
    assert s["ground_velocity_rmse"] < 0.2 * s["velocity_bin"]
    assert "ground velocity RMSE" in compare_table(s, s)


def test_truth_obeys_minus_ego_velocity_for_parked_objects():
    sc = SCENARIOS["moving_car_traffic_77ghz"]
    for tr in sc.truth_at(0.35):
        if np.allclose(tr.ground_velocity, 0):
            # stationary: v_r = -v_radar . u, with u from the truth's own azimuth/elevation
            assert tr.ground_radial_from(tr.velocity, tr.angle_deg) == pytest.approx(0.0, abs=1e-9)
            assert tr.velocity < -8  # a parked car ahead closes at about -12 cos(angle) m/s


def test_pedestrian_is_hidden_by_the_van_then_appears():
    sc = SCENARIOS["moving_car_traffic_77ghz"]
    seen = [any(t.label == "pedestrian behind van" for t in sc.truth_at(k * sc.frame_period))
            for k in range(sc.n_frames)]
    assert not seen[0] and seen[-1]


def test_rotating_radar_truth_only_in_the_beam():
    sc = SCENARIOS["rotating_radar_boat_9ghz"]
    counts = [len(sc.truth_at(k * sc.frame_period + sc.waveform.dwell_time / 2)) for k in range(sc.n_frames)]
    assert 0 < sum(counts) < 4 * sc.n_frames / 2  # boats come and go as the beam passes them
    for k in range(sc.n_frames):
        for tr in sc.truth_at(k * sc.frame_period + sc.waveform.dwell_time / 2):
            assert abs(tr.angle_deg) <= sc.scan.beamwidth_deg / 2  # angle measured from the beam axis


@pytest.mark.parametrize("name", NAMES)
def test_replays_are_bit_identical(name):
    sc = SCENARIOS[name]
    n = 2 if name != "rotating_radar_boat_9ghz" else 8
    a = [raw for _, raw, _, _ in sc.frames_full(n)]
    b = [raw for _, raw, _, _ in sc.frames_full(n)]
    c = [raw for _, raw, _, _ in SCENARIOS[name].frames_full(n)]  # a fresh copy of the preset
    assert all(np.array_equal(x, y) and np.array_equal(x, z) for x, y, z in zip(a, b, c))


@pytest.mark.parametrize("name", NAMES)
def test_studio_ab_batch_completes(name):
    lines = []
    res = core.run_batch(name, core.parse_chain_arg(""), core.parse_chain_arg("cfar=os"), n_frames=FRAMES[name],
                         out=lines.append)
    text = "\n".join(lines)
    assert "ground_velocity_rmse" in text and "velocity_rmse" in text and "range_rmse" in text
    assert math.isfinite(res["a"]["ground_velocity_rmse"]) and math.isfinite(res["b"]["ground_velocity_rmse"])


def test_tables_without_a_platform_are_unchanged():
    s = {"pd": 1.0, "false_per_frame": 0.0, "range_rmse": 0.01, "velocity_rmse": 0.01, "angle_rmse": 0.1,
         "detections_per_frame": 3.0, "mean_ms": 5.0, "n_frames": 2, "pd_per_target": {}}
    assert "ground" not in compare_table(s, s)
    assert "ground" not in core.format_table(s, s)
    assert [r[0] for r in core.summary_rows(s, s)][:5] == ["pd", "false_per_frame", "range_rmse [m]",
                                                         "velocity_rmse [m/s]", "angle_rmse [deg]"]
