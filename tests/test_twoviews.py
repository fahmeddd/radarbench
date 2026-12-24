"""Two views of one object (radarbench.twoviews) and naming in ROS 2 messages (radarbench.devices.ros_naming)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from radarbench import twoviews as tv
from radarbench.devices import ros
from radarbench.devices.ros_naming import ObjectNamer
from radarbench.validation.evidence import load

N, M, DV, DR = 128, 100, 0.12, 0.25


def scene(limbs: bool, seed: int, wide: bool):
    """Points (x, y, speed, SNR) and a range-Doppler power map of one object 10 m ahead that leaves at 1.2 m/s."""
    r = np.random.default_rng(seed)
    n = 6 if wide else 2
    p = np.c_[r.normal(1, 1.0 if wide else 0.1, n), r.normal(10, 0.2, n), r.normal(1.2, 0.05, n), r.uniform(15, 25, n)]
    power = r.exponential(1.0, (N, M))
    power[N // 2 + 10, 40] += 1e4
    if limbs:
        power[N // 2 - 5 : N // 2 + 25, 39:42] += 60
    return p, power


def features(limbs, seed, wide):
    p, power = scene(limbs, seed, wide)
    return tv.point_features(p), tv.doppler_features(tv.doppler_patch(power, 40, N // 2 + 10), DV)


@pytest.fixture(scope="module")
def trained():
    """Three classes that need both views: 0 small + still limbs, 1 small + limbs, 2 wide + still limbs."""
    pytest.importorskip("lightgbm")
    rows = [(c, features(c == 1, 10 * i + c, c == 2)) for i in range(80) for c in range(3)]
    y = np.array([c for c, _ in rows])
    a, b = (np.array([tv.over_track(f[j]) for _, f in rows]) for j in (0, 1))
    return tv.TwoViewClassifier(("post", "walker", "car")).fit(a, b, y, np.arange(len(y)) % 8)


def test_points_are_grouped_by_place_and_speed():
    p = np.array([[0, 10, 1, 20], [1, 10, 1, 20], [2, 10, 1, 20], [2, 10.2, 9, 20], [9, 10, 1, 20]], float)
    assert tv.group_points(p).tolist() == [0, 0, 0, 1, 2]


def test_features_have_their_names():
    a, b = features(True, 0, True)
    assert len(a) == len(tv.POINT_FEATURES) and len(b) == len(tv.DOPPLER_FEATURES)
    assert np.isfinite(a).all() and np.isfinite(b).all()


def test_patch_puts_the_body_in_the_middle_even_across_the_doppler_edge():
    power = np.ones((N, M))
    power[3, 0] = 1e6
    q = tv.doppler_patch(power, 0, 3)
    assert q.shape == (13, N) and np.unravel_index(q.argmax(), q.shape)[1] == N // 2


def test_limbs_widen_the_doppler_view():
    still, limbs = (dict(zip(tv.DOPPLER_FEATURES, features(k, 1, False)[1])) for k in (False, True))
    assert limbs["band3_weaker"] > still["band3_weaker"] + 8 and limbs["far_cells"] > still["far_cells"]


def test_follower_keeps_numbers_and_forgets():
    f = tv.Follower(gate=1.0, patience=0.4, looks=2)
    assert f.update(0.0, [(0, 10), (5, 10)]) == [0, 1]
    assert f.update(0.1, [(5.2, 10), (0.2, 10)]) == [1, 0]
    for v in (1, 2, 3):
        kept = f.remember(0, "a", [v])
    assert kept[:, 0].tolist() == [2, 3]
    assert f.update(1.0, [(0.2, 10)]) == [2]


def test_each_view_adds_what_the_other_cannot_see(trained):
    y, both, alone = [], [], []
    for i in range(1000, 1060):
        for c in range(3):
            a, b = (tv.over_track(f)[None] for f in features(c == 1, 10 * i + c, c == 2))
            y.append(c)
            both.append(trained.scores(a, b)[0].argmax())
            alone.append(trained.scores(a)[0].argmax())
    y, both, alone = map(np.array, (y, both, alone))
    assert (both == y).mean() > 0.95 and (alone == y).mean() < 0.8


def test_a_missing_view_leaves_the_decision_to_the_other(trained, tmp_path):
    a, b = (tv.over_track(f)[None] for f in features(True, 5, False))
    gone = np.full_like(b, np.nan)
    np.testing.assert_allclose(trained.scores(a, gone), trained.scores(a))
    np.testing.assert_allclose(trained.scores(np.full_like(a, np.nan), gone), -np.log(3))
    trained.save(tmp_path)
    np.testing.assert_allclose(tv.TwoViewClassifier.load(tmp_path).scores(a, b), trained.scores(a, b), atol=1e-9)
    with pytest.raises(ValueError, match="no view"):
        trained.scores()


def test_images_and_named_objects_survive_ros_encoding():
    a = np.random.default_rng(0).normal(size=(5, 7)).astype("f4")
    h = ros.Header(12, 34, "radar")
    d = ros.Detection3DArray(
        h, [ros.named_object({"cyclist": 0.7, "person": 0.3}, 2, 10, 0.5, (0.6, 1.8, 1.7), "track 7")]
    )
    for big in (False, True):
        np.testing.assert_array_equal(
            ros.deserialize_image(ros.serialize_image(ros.array_to_image(a, h), big)).to_array(), a
        )
        back = ros.deserialize_detections(ros.serialize_detections(d, big)).detections[0]
        assert back.name == "cyclist" and back.position == (10, -2, 0.5) and back.size == (1.8, 0.6, 1.7)
        assert back.id == "track 7"
    with pytest.raises(ValueError, match="32FC1"):
        ros.Image(encoding="rgb8").to_array()


def test_bytes_are_what_an_independent_ros_library_reads():
    """Skipped unless ``rosbags`` is installed; the definitions are vision_msgs' own."""
    pytest.importorskip("rosbags")
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore

    store, new = get_typestore(Stores.ROS2_HUMBLE), {}
    for name, text in {
        "ObjectHypothesis": "string class_id\nfloat64 score",
        "ObjectHypothesisWithPose": "ObjectHypothesis hypothesis\ngeometry_msgs/PoseWithCovariance pose",
        "BoundingBox3D": "geometry_msgs/Pose center\ngeometry_msgs/Vector3 size",
        "Detection3D": "std_msgs/Header header\nObjectHypothesisWithPose[] results\nBoundingBox3D bbox\nstring id",
        "Detection3DArray": "std_msgs/Header header\nDetection3D[] detections",
    }.items():
        new.update(get_types_from_msg(text, f"vision_msgs/msg/{name}"))
    store.register(new)
    kind = "vision_msgs/msg/Detection3DArray"
    d = ros.Detection3DArray(ros.Header(1, 2, "radar"), [ros.named_object({"car": 1.0}, -3, 20, id=4)] * 2)
    ours = ros.serialize_detections(d)
    theirs = store.deserialize_cdr(ours, kind)
    assert (
        theirs.detections[1].results[0].hypothesis.class_id == "car"
        and theirs.detections[0].bbox.center.position.y == 3
    )
    assert bytes(store.serialize_cdr(theirs, kind)) == ours
    image = ros.serialize_image(ros.array_to_image(np.eye(3)))
    assert (
        bytes(store.serialize_cdr(store.deserialize_cdr(image, "sensor_msgs/msg/Image"), "sensor_msgs/msg/Image"))
        == image
    )


def messages(limbs, wide, picture=True, looks=6):
    out = []
    for k in range(looks):
        p, power = scene(limbs, 7000 + k, wide)
        t = ros.Header.from_time(k * 0.1, "radar")
        cloud = np.zeros(len(p), [(n, "f4") for n in ("x", "y", "z", "velocity", "snr")])
        cloud["x"], cloud["y"], cloud["velocity"], cloud["snr"] = p[:, 1], -p[:, 0], p[:, 2], p[:, 3]  # ROS axes
        if picture:
            out.append(("/rd", "sensor_msgs/msg/Image", int(t.t * 1e9), ros.array_to_image(10 * np.log10(power), t)))
        out.append(("/points", "sensor_msgs/msg/PointCloud2", int(t.t * 1e9) + 1, ros.array_to_pointcloud2(cloud, t)))
    return out


def test_a_recorded_bag_is_named(trained, tmp_path):
    for limbs, wide, name in ((True, False, "walker"), (False, True, "car"), (False, False, "post")):
        bag = ros.write_mcap(tmp_path / f"{name}.mcap", messages(limbs, wide))
        namer, last = ObjectNamer(trained, range_step=DR, speed_step=DV), None
        for topic, *_, msg in ros.read_bag(bag):
            if topic == "/rd":
                namer.picture(msg)
            else:
                last = namer.points(msg)
        best = max(last.detections, key=lambda d: max(d.scores.values()))
        assert best.name == name and best.id == last.detections[0].id
        assert best.position[0] == pytest.approx(10, abs=0.7) and last.header.frame_id == "radar"


def test_points_alone_still_give_names_and_old_pictures_are_not_used(trained):
    a = ObjectNamer(trained, range_step=DR, speed_step=DV)
    a.picture(messages(True, False)[0][3])
    late = messages(True, False, picture=False)[-1][3]
    b = ObjectNamer(trained)
    assert a.points(late).detections[0].scores == b.points(late).detections[0].scores
    with pytest.raises(ValueError, match="range_step"):
        b.picture(messages(True, False)[0][3])
    assert (
        b.points(
            ros.array_to_pointcloud2(np.zeros(0, [(n, "f4") for n in ("x", "y", "z", "velocity", "snr")]))
        ).detections
        == []
    )


def test_a_cloud_without_strength_is_refused(trained):
    cloud = np.zeros(2, [(n, "f4") for n in ("x", "y", "z", "velocity")])
    with pytest.raises(ValueError, match="strength"):
        ObjectNamer(trained).points(ros.array_to_pointcloud2(cloud))


def test_the_live_node_is_valid_python_and_uses_what_exists():
    text = (Path(__file__).parents[1] / "examples/ros2_object_namer.py").read_text(encoding="utf-8")
    used = {
        n.attr
        for n in ast.walk(ast.parse(text))
        if isinstance(n, ast.Attribute) and getattr(n.value, "id", "") == "ros"
    }
    assert used and all(hasattr(ros, name) for name in used)


def test_stored_comparison_says_what_the_page_says():
    r = load("tests/evidence/twoviews/results.json")["whole days held out"]
    views = {v: r[v]["average"] for v in ("points only", "range-Doppler only", "both")}
    assert views["both"] == max(views.values()) and views["both"] > 1 / 3
