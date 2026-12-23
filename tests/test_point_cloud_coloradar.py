"""The ColoRadar scoring code on a made-up recording in the dataset's own file format: axes, mounts, time offset,
velocity with lever arm, chance levels, statistics and the verdict. Needs no downloaded data."""

from __future__ import annotations

import json
import math
import zipfile

import numpy as np
import pytest

import radarbench as rb
from radarbench.validation import point_cloud_coloradar as cr

pytest.importorskip("scipy")
RULE = {"blocks": 2, "frames_per_block": 1, "pose_margin_s": 0.2}
VEL = np.array([0.9, 0.2, 0.1])  # rig velocity in the world, m/s
POINTS = [(4.0, 25.0, 25.0), (6.0, -30.0, 5.0), (8.0, 10.0, -12.0)]  # range, azimuth (right +), elevation, radar axes


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """A rig moving and turning past three reflectors. Every file is written from the *forward* geometry below, which is
    independent of the code under test except for the simulator."""
    from scipy.spatial.transform import Rotation

    d = tmp_path_factory.mktemp("coloradar")
    (d / "calib" / "transforms").mkdir(parents=True)
    arm, q = np.array([-0.145, 0.09, -0.025]), [0.0, 0.0, 0.7071067811865476, 0.7071067811865476]
    for name, t, r in (("single_chip", arm, q), ("lidar", [-0.075, -0.02, 0.036], [0, 0, 0.7, -0.7])):
        (d / "calib" / "transforms" / f"base_to_{name}.txt").write_text(
            " ".join(map(str, t)) + "\n" + " ".join(map(str, r)) + "\n"
        )
    a = cr.ALIGNMENT
    turn = np.array([0.0, 0.0, 0.3])  # rad/s
    stamps = np.arange(0, 3.0, 0.1)

    def pose(t):
        return VEL * t, Rotation.from_rotvec(turn * t)

    def mount(yaw=a.yaw_deg, pitch=a.pitch_deg):
        return Rotation.from_quat(q) * Rotation.from_euler("zyx", [yaw, pitch, a.roll_deg], degrees=True)

    adc_t = stamps - a.delay_s  # stamped before the samples were taken
    t0 = stamps[2]
    pos, rot = pose(t0)
    local = np.array(
        [
            [
                r * math.cos(math.radians(el)) * math.cos(math.radians(az)),
                -r * math.cos(math.radians(el)) * math.sin(math.radians(az)),
                r * math.sin(math.radians(el)),
            ]
            for r, az, el in POINTS
        ]
    )  # ColoRadar's axes: x ahead, y left, z up
    world = rot.apply(mount().apply(local) + arm) + pos
    wf = cr.waveform()
    seq = "made_up_run0"
    with zipfile.ZipFile(d / f"{seq}.zip", "w", zipfile.ZIP_DEFLATED) as z:

        def text(name, rows):
            z.writestr(f"{seq}/{name}", "\n".join(" ".join(f"{v:.9f}" for v in np.atleast_1d(r)) for r in rows))

        text("single_chip/adc_samples/timestamps.txt", adc_t)
        text("single_chip/pointclouds/timestamps.txt", adc_t + 0.005)
        text("lidar/timestamps.txt", adc_t + 0.02)
        text("groundtruth/timestamps.txt", stamps)
        text("groundtruth/groundtruth_poses.txt", [np.r_[pose(t)[0], pose(t)[1].as_quat()] for t in stamps])
        rng = np.random.default_rng(0)
        lr = Rotation.from_quat([0, 0, 0.7, -0.7])
        for _, k in cr.chosen_frames(adc_t, stamps, RULE):
            t = adc_t[k] + a.delay_s
            pos, rot = pose(t)
            p = mount().inv().apply(rot.inv().apply(world - pos) - arm)
            v_radar = mount().inv().apply(rot.inv().apply(VEL) + np.cross(turn, arm))
            r = np.linalg.norm(p, axis=1)
            targets = [
                rb.Target(
                    ri,
                    float(p_i @ v_radar / ri),
                    math.degrees(math.atan2(-p_i[1], p_i[0])),
                    elevation_deg=math.degrees(math.asin(p_i[2] / ri)),
                    snr_db=-5.0,
                )
                for ri, p_i in zip(r, p)
            ]
            # Target(v) is the speed in stored (reversed) order: stored -v_r, so that the pipeline reports v_r = -u.v
            raw = rb.simulate_frame(wf, targets, rng=rng)[:, ::-1]
            x = raw.reshape(4, 128, 3, 128).transpose(2, 0, 1, 3)
            flat = np.round(np.stack([x.real, x.imag], axis=-1) * 200).astype("<i2")
            z.writestr(f"{seq}/single_chip/adc_samples/data/frame_{k}.bin", flat.tobytes())
            b = np.column_stack([p, np.full(3, 20.0), -(p @ v_radar) / r]).astype("<f4")
            z.writestr(f"{seq}/single_chip/pointclouds/data/radar_pointcloud_{k + cr.BOARD_LAG}.bin", b.tobytes())
            i = int(np.argmin(np.abs(adc_t + 0.02 - adc_t[k])))
            pos, rot = pose(adc_t[i] + 0.02)
            cloud = lr.inv().apply(rot.inv().apply(world - pos) - np.array([-0.075, -0.02, 0.036]))
            z.writestr(
                f"{seq}/lidar/pointclouds/lidar_pointcloud_{i}.bin",
                np.column_stack([cloud, np.ones(3)]).astype("<f4").tobytes(),
            )
    return d / f"{seq}.zip"


def test_made_up_recording_end_to_end(recording):
    """Radar points land on the lidar's points, and v_r = -u . v_radar holds, through both mounts, the turning rig's lever
    arm, the reversed chirps and the 0.11 s time offset. The board's cloud is found two frames later."""
    c = cr.collect(recording, rule=RULE)
    t = cr.Table([c], "radarbench", cr.candidate_quality_db())
    strong = t["q"] > 60
    assert strong.sum() >= 6
    assert np.all(t["support"][strong] == 1)
    assert np.max(np.abs(t["ev"][strong])) < 0.03
    b = cr.Table([c], "board")
    assert len(b.p) == 6 and np.all(b["support"] == 1) and np.max(np.abs(b["ev"])) < 0.01
    # the 25 deg point is 16 deg above level: a height claim, true where it says and false when mirrored
    up = strong & (t["claim_el"] > 0) & (t["r"] < 5)
    assert up.sum() >= 2 and np.all(t["el_map"][up] == 1) and not np.any(t["el_map_mirror"][up])


def test_wrong_alignment_is_noticed(recording):
    """With the mount's correction left out nothing is where the lidar says."""
    c = cr.collect(recording, rule=RULE, alignment=cr.Alignment(0.11, 0.0, 0.0, 0.0))
    t = cr.Table([c], "radarbench", 60.0)
    assert np.mean(t["support"]) < 0.2


def test_cut_copy_reads_the_same(recording, tmp_path):
    copy = cr.cut_copy(recording, tmp_path, RULE)
    a, b = cr.Recording(recording, rule=RULE), cr.Recording(copy, calib=recording.parent / "calib", rule=RULE)
    assert a.frames == b.frames
    for _, k in a.frames:
        assert np.array_equal(a.raw(k), b.raw(k)) and np.array_equal(a.board(k), b.board(k))
    with pytest.raises(ValueError, match="overwrite"):
        cr.cut_copy(recording, recording.parent)


def test_chosen_frames_follow_the_committed_rule():
    adc = np.arange(0, 100, 0.1)
    f = cr.chosen_frames(adc, np.array([1.0, 90.0]), cr.split()["frames"])
    assert len(f) == 120 and len({b for b, _ in f}) == 40
    k = np.array([k for _, k in f])
    assert adc[k[0]] >= 1.2 - 1e-9 and adc[k[-1]] <= 89.8 + 1e-9
    assert np.all(np.diff(k.reshape(40, 3), axis=1) == 1)


def _fake(rng, n_blocks=30, per=40, good=0.8):
    """Rows of cr.COLUMNS with a known supported share, one recording."""
    n = n_blocks * per
    p = np.zeros((n, len(cr.COLUMNS)))
    col = {c: i for i, c in enumerate(cr.COLUMNS)}
    p[:, col["block"]] = np.repeat(np.arange(n_blocks), per)
    p[:, col["frame"]] = p[:, col["block"]]
    p[:, col["r"]], p[:, col["q"]], p[:, col["in_fov"]] = 5.0, 50.0, 1
    p[:, col["support"]] = rng.random(n) < good
    p[:, col["support_chance"]] = rng.random(n) < 0.3
    p[:, col["ev"]] = rng.normal(0, 0.05, n)
    p[:, col["ev_chance"]] = rng.normal(0, 0.5, n)
    p[:, col["cell"]] = np.tile(np.arange(per), n_blocks)
    p[:, col["los"]] = p[:, col["los_chance"]] = np.nan
    return {
        "seq": "x",
        "rec": 0,
        "frames": [(b, b) for b in range(n_blocks)],
        "speed": [1.0],
        "points": {"a": p, "b": p},
    }


def test_statistics_on_known_numbers():
    c = _fake(np.random.default_rng(0))
    t = cr.Table([c], "a")
    s = cr.summary(t, n_boot=300)
    assert s["support"]["value"] == pytest.approx(0.8, abs=0.04)
    lo, hi = s["support"]["ci"]
    # binomial: 1.96 sqrt(0.8 x 0.2 / 1200) = 0.023 half-width when points in a block are independent, as here
    assert 0.03 < hi - lo < 0.065
    assert s["support"]["chance"] == pytest.approx(0.3, abs=0.04)
    assert s["velocity_median_abs"]["value"] == pytest.approx(0.0337, abs=0.004)  # 0.6745 sigma
    same = cr.versus(t, cr.Table([c], "b"), n_boot=50)
    assert same["supported_cells_ratio"] == {"value": 1.0, "ci": [1.0, 1.0]}
    assert same["unsupported_share_difference"]["ci"] == [0.0, 0.0]


def test_committed_results_match_the_verdict():
    """The stored scores, judged again by the committed bar, give the stored verdict: tuning passes, held-out misses one
    rule. Round 2 has its own bar and test (tests/test_validation_point_cloud_coloradar.py)."""
    from pathlib import Path

    r = json.loads((Path(__file__).parent / "evidence/points3d/results.json").read_text())["rounds"]
    assert list(r) == ["1", "2", "3"]
    assert set(r["1"]) == {"candidate_commit", "tuning", "held_out", "held_out_after_scoring"}
    assert all(v["passed"] for v in r["1"]["held_out_after_scoring"]["prechecks"].values())
    for name, n_failed in (("tuning", 0), ("held_out", 1)):
        verdict = cr.judge(r["1"][name]["scores"])
        failed = [v[0] for v in verdict if not v[1]]
        assert len(verdict) == r["1"][name]["rules"] == 62
        assert failed == [f[0] for f in r["1"][name]["failed"]] and len(failed) == n_failed
    assert failed == ["pooled: height_up speed minus mirrored, low"]
