"""The live ROS 2 node. What it sends is checked here without ROS; with ROS 2 installed, the node itself is run too."""

import numpy as np
import pytest

import radarbench as rb
from radarbench.devices import Frame, ros
from radarbench.devices import ros_live as live


def _frames(n=8):
    wf = rb.FMCW(77e9, 600e6, 40e-6, 8e6, 256, 64, 10e-6, 4)
    for k in range(n):
        scene = [rb.Target(20 - 3 * 0.1 * k, -3.0, 20.0, snr_db=5)]  # to the right, coming closer
        yield Frame(t=0.1 * k, raw=rb.simulate_frame(wf, scene, rng=k), waveform=wf)


def test_messages_carry_range_velocity_and_side():
    f = next(_frames())
    result = rb.RadarPipeline(f.waveform).process(f.raw)
    cloud, picture = live.frame_messages(result, f.waveform, 12.25, "front_radar")
    cloud = ros.deserialize_pointcloud2(ros.serialize_pointcloud2(cloud))
    assert (cloud.header.sec, cloud.header.nanosec, cloud.header.frame_id) == (12, 250_000_000, "front_radar")
    pc, _ = ros.pointcloud2_to_pointcloud(cloud)
    k = int(np.argmax(pc.snr_db))
    assert pc.range[k] == pytest.approx(20, abs=0.1) and pc.velocity[k] == pytest.approx(-3, abs=0.1)
    assert np.degrees(np.arctan2(pc.x[k], pc.y[k])) == pytest.approx(20, abs=1.5)  # RadarBench: + to the right
    raw = np.frombuffer(cloud.data, np.uint8).reshape(-1, cloud.point_step)[k]
    at = {q.name: float(raw[q.offset : q.offset + 4].view("<f4")[0]) for q in cloud.fields if q.name in "xy"}
    assert at["x"] > 0 > at["y"]  # ROS: x ahead, y to the left

    a = ros.deserialize_image(ros.serialize_image(picture)).to_array()
    row, column = np.unravel_index(a.argmax(), a.shape)
    assert (row - a.shape[0] // 2) * f.waveform.velocity_resolution == pytest.approx(-3, abs=f.waveform.velocity_resolution)
    assert result.range_axis[column] == pytest.approx(20, abs=f.waveform.range_resolution)


def test_arguments_and_missing_ros(capsys):
    for wrong in ([], ["a.bin", "--dca1000", "--cfg", "b"], ["--dca1000"]):
        with pytest.raises(SystemExit):
            live.main(wrong)
    capsys.readouterr()
    try:
        import rclpy  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="source its setup file"):
            live.publish(_frames(1))


def test_loop_plays_on_without_a_gap(tmp_path, monkeypatch):
    from radarbench.devices.native import save_frames

    path = save_frames(tmp_path / "a.orad.npz", [Frame(t=1.7e9 + f.t, raw=f.raw, waveform=f.waveform) for f in _frames(3)])
    seen = []
    monkeypatch.setattr(live, "publish", lambda frames, *a, **k: [seen.append(next(frames).t) for _ in range(7)] and 7)
    live.main([str(path), "--loop"])
    assert seen == pytest.approx([0.1 * k for k in range(7)], abs=1e-5)


def test_node_with_ros_2_installed():
    rclpy = pytest.importorskip("rclpy")
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from visualization_msgs.msg import MarkerArray

    rclpy.init()
    node = rclpy.create_node("radarbench_test")
    clouds, marks = [], []
    node.create_subscription(PointCloud2, "/r/points", clouds.append, qos_profile_sensor_data)
    node.create_subscription(MarkerArray, "/r/tracks", marks.append, 10)
    try:
        assert live.publish(_frames(), "r", realtime=True, node=node) == 8
        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    assert len(clouds) >= 6
    assert any(m.text.endswith("-3.0 m/s") for a in marks for m in a.markers)


def test_live_frames_from_a_ti_capture_card():
    """Packets as a DCA1000 sends them, over this computer's own network."""
    import socket
    import threading

    from radarbench.devices.ti_mmwave import encode_dca1000, parse_cfg
    from radarbench.live import make_packet

    cfg = "\n".join(
        [
            "channelCfg 15 1 0",
            "adcCfg 2 1",
            "profileCfg 0 77 100 6 60 0 0 40 1 128 6000 0 0 30",
            "chirpCfg 0 0 0 0 0 0 0 1",
            "frameCfg 0 0 32 0 100 1 0",
        ]
    )
    wf = parse_cfg(cfg).waveform()
    sent = [np.round(rb.simulate_frame(wf, [rb.Target(5.0, 1.0, snr_db=10)], rng=k) * 40) for k in range(3)]
    ports = []
    for _ in range(2):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(("127.0.0.1", 0))
            ports.append(s.getsockname()[1])

    def send():
        data = b"".join(encode_dca1000(x, 1).tobytes() for x in sent)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for k, i in enumerate(range(0, len(data), 1456)):
                s.sendto(make_packet(k + 1, i, data[i : i + 1456]), ("127.0.0.1", ports[0]))
                threading.Event().wait(0.0005)

    timer = threading.Timer(0.5, send)
    timer.start()
    got = list(live.dca1000_frames(cfg, 3, timeout=5.0, host_ip="127.0.0.1", data_port=ports[0], config_port=ports[1]))
    timer.join()
    assert [f.meta["lost_bytes"] for f in got] == [0, 0, 0] and [f.t for f in got] == pytest.approx([0, 0.1, 0.2])
    for f, x in zip(got, sent):
        np.testing.assert_array_equal(f.raw, x)
