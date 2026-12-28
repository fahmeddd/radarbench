"""Live ROS 2 node: any radar RadarBench can read, or a TI board as it measures, shown in RViz.

    source /opt/ros/jazzy/setup.bash                       # your ROS 2, with rclpy
    python -m radarbench.devices.ros_live adc_data_Raw_0.bin                      # replay a recording at its own speed
    python -m radarbench.devices.ros_live run1.mat --device matlab --loop
    python -m radarbench.devices.ros_live --dca1000 --cfg profile.cfg             # live from a TI board + DCA1000
    python -m radarbench.devices.ros_live --dca1000 --cfg profile.cfg --odom /odom --mount 0.2 0 0.3 0     # on a robot

It publishes, for every radar frame,

=======================  ===============================  ======================================================
topic                    message                          what it holds
=======================  ===============================  ======================================================
``radar/points``         ``sensor_msgs/PointCloud2``      detections: x, y, z, velocity (m/s, + = away), snr (dB)
``radar/range_doppler``  ``sensor_msgs/Image`` (32FC1)    power in dB: a row per speed (most negative first), a
                                                          column per range
``radar/tracks``         ``visualization_msgs/``          an arrow per tracked object, as long as it moves in one
                         ``MarkerArray``                  second, and its number, distance and speed
=======================  ===============================  ======================================================

Axes follow ROS (REP 103): x ahead, y to the left, z up, in the frame ``radar`` (``--frame``). In RViz set *Fixed Frame*
to it and add the topics. Only the last of these messages needs a type RadarBench does not build itself.

**On a robot that moves**, give its odometry with ``--odom``, and where the radar sits on it with ``--mount`` (x ahead, y
left, z up in metres, and the direction it looks in degrees, + = to the left). Without it, everything that stands still
seems to move toward the robot. With it, tracks are in the odometry's frame, with speeds over ground.

First principles: ROS 2 programs do not call each other. Each *publishes* messages on named topics, and whoever
*subscribes* to a topic gets them, on the same computer or another. So this node needs to know nothing about RViz, a robot
or a recorder: they pick up what they need.

:func:`frame_messages` makes the messages without ROS, for use in your own node.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Iterable, Iterator

import numpy as np

from ..pointcloud import PointCloud
from . import Frame, ros

__all__ = ["frame_messages", "dca1000_frames", "publish", "main"]


def frame_messages(result, waveform, stamp: float, frame_id: str = "radar"):
    """``(PointCloud2, Image or None)`` for a processed frame; ``stamp`` in seconds. The picture has zero speed in row
    ``height // 2``, as :class:`radarbench.devices.ros_naming.ObjectNamer` expects."""
    header = ros.Header.from_time(stamp, frame_id)
    cloud = ros.pointcloud_to_pointcloud2(PointCloud.from_detections(result.detections, t=stamp), header)
    picture = None
    if getattr(waveform, "measures_range", False) and result.power is not None and np.ndim(result.power) == 2:
        order = np.argsort(result.velocity_axis)
        zero = int(np.argmin(np.abs(result.velocity_axis[order])))
        order = np.roll(order, len(order) // 2 - zero)  # the fastest speed, which could be either sign, goes first
        picture = ros.array_to_image(10 * np.log10(np.maximum(result.power[order], 1e-12)), header)
    return cloud, picture


def dca1000_frames(cfg, max_frames: int | None = None, timeout: float = 5.0, **network) -> Iterator[Frame]:
    """Frames from a TI board as it measures. ``cfg`` is the radar's ``.cfg`` or mmWave Studio's log; start the radar with
    TI's tools. ``network`` goes to :class:`radarbench.live.DCA1000Stream` (``host_ip``, ``data_port``, ...)."""
    from ..live import DCA1000Stream
    from .ti_mmwave import parse_cfg

    c = parse_cfg(cfg)
    wf = c.waveform()
    with DCA1000Stream(c.n_samples, c.n_loops, c.n_rx, c.n_tx, layout="physical", **network) as stream:
        for k, raw, lost in stream.frames(timeout=timeout, max_frames=max_frames):
            yield Frame(t=k * c.frame_period, raw=raw, waveform=wf, meta={"frame_number": k, "lost_bytes": lost})


def publish(
    frames: Iterable[Frame],
    namespace: str = "radar",
    frame_id: str = "radar",
    realtime: bool = True,
    track: bool = True,
    settings=None,
    node=None,
    odometry: str | None = None,
    mount=(0.0, 0.0, 0.0, 0.0),
) -> int:
    """Process raw frames and publish them until they end; returns how many were sent. Needs a sourced ROS 2.

    ``realtime`` waits so that a recording plays at the speed it was made. ``node`` is your own rclpy node, if you have one.
    ``odometry`` is the topic with the robot's own motion (``nav_msgs/Odometry``) and ``mount`` the radar's place on it:
    x, y, z in m and the direction it looks in degrees. Raw data and odometry must come from the same moment, so replay
    both or neither.
    """
    try:
        import rclpy
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import Image, PointCloud2
        from visualization_msgs.msg import Marker, MarkerArray
    except ImportError as e:
        raise ImportError(
            "this needs ROS 2 with rclpy, sensor_msgs and visualization_msgs: source its setup file first"
        ) from e
    from rclpy.qos import qos_profile_sensor_data

    from ..detection import cluster_detections
    from ..pipeline import PipelineSettings, RadarPipeline
    from ..tracking import Tracker
    from ..tracking_gnn import GNNTracker

    own = node is None
    if own:
        rclpy.init()
        node = rclpy.create_node("radarbench")
    points = node.create_publisher(PointCloud2, f"{namespace}/points", qos_profile_sensor_data)
    pictures = node.create_publisher(Image, f"{namespace}/range_doppler", qos_profile_sensor_data)
    marks = node.create_publisher(MarkerArray, f"{namespace}/tracks", 10)
    pipeline, tracker, start, sent, late = None, None, None, 0, False
    motion = _Odometry(node, odometry, mount) if odometry else None
    try:
        for f in frames:
            if not rclpy.ok():
                break
            if f.raw is None or f.waveform is None:
                raise ValueError("this recording holds no raw data: only raw recordings can be processed live")
            if pipeline is None or f.waveform != pipeline.wf:
                # on the move nothing stands still for the radar, so there is no standing clutter to remove
                still = {} if motion is None else {"static_clutter_removal": False}
                pipeline = RadarPipeline(f.waveform, settings or PipelineSettings.for_recordings(f.waveform, **still))
                tracker = None
                if track and f.waveform.measures_range:
                    tracker = GNNTracker() if motion is None else Tracker(frame="world")
                if not f.waveform.measures_range:
                    node.get_logger().warning(
                        "this radar measures speed but no distance: there are no points or tracks to show"
                    )
            known = False
            if motion is not None:  # how the robot moves as this frame arrives, not after the work on it
                rclpy.spin_once(node, timeout_sec=0.0)
                known, ego = motion.fresh(), motion.ego
            result = pipeline.process(f.raw)
            if start is None:
                start = time.monotonic() - f.t
            wait = start + f.t - time.monotonic()
            if realtime and wait > 0:
                time.sleep(wait)
            elif realtime and wait < -1.0 and not late:
                late = True
                node.get_logger().warning("processing is slower than the radar: frames go out late")
            now = node.get_clock().now()
            cloud, picture = frame_messages(result, f.waveform, now.nanoseconds * 1e-9, frame_id)
            points.publish(deserialize_message(ros.serialize_pointcloud2(cloud), PointCloud2))
            if picture is not None:
                pictures.publish(deserialize_message(ros.serialize_image(picture), Image))
            if tracker is not None and motion is None:
                tracks = tracker.update(cluster_detections(result.detections), f.t)
                marks.publish(_markers(tracks, now.to_msg(), frame_id, Marker, MarkerArray))
            elif tracker is not None and known:  # without the robot's motion a wall looks like a runner: wait
                tracks = tracker.update(cluster_detections(result.detections), f.t, ego=ego)
                marks.publish(_markers(tracks, now.to_msg(), motion.frame, Marker, MarkerArray))
            sent += 1
            rclpy.spin_once(node, timeout_sec=0.0)
    finally:
        if own:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
    return sent


class _Odometry:
    """Listens to the robot's odometry and keeps the radar's newest own motion."""

    max_age = 0.5  # s

    def __init__(self, node, topic: str, mount):
        from nav_msgs.msg import Odometry
        from rclpy.qos import QoSProfile, ReliabilityPolicy

        if len(mount) != 4:
            raise ValueError("mount is x, y, z (m) and the direction the radar looks (degrees)")
        self.node, self.topic, self.mount = node, topic, tuple(map(float, mount))
        self.ego, self.frame, self.when, self.warned = None, "odom", -math.inf, False
        newest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)  # an older one is of no use
        self.subscription = node.create_subscription(Odometry, topic, self.heard, newest)

    def heard(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        v, w = msg.twist.twist.linear, msg.twist.twist.angular
        self.ego = ros.ego_from_odometry(
            (p.x, p.y, p.z), (q.x, q.y, q.z, q.w), (v.x, v.y, v.z), (w.x, w.y, w.z), self.mount[:3], self.mount[3]
        )
        self.frame, self.when = msg.header.frame_id or "odom", time.monotonic()

    def fresh(self) -> bool:
        """Whether the last message is recent. Says once when it is not."""
        ok = time.monotonic() - self.when < self.max_age
        if not ok and not self.warned:
            self.node.get_logger().warning(f"no recent odometry on {self.topic}: no tracks until it comes")
        self.warned = not ok
        return ok


def _markers(tracks, stamp, frame_id, Marker, MarkerArray):
    from geometry_msgs.msg import Point

    out = MarkerArray()
    clear = Marker()
    clear.action = Marker.DELETEALL
    clear.header.frame_id, clear.header.stamp = frame_id, stamp
    out.markers.append(clear)
    for tr in tracks:
        x, y, vx, vy = (float(v) for v in np.asarray(tr.state)[:4])
        if not all(map(math.isfinite, (x, y, vx, vy))):
            continue
        ahead, left, v_ahead, v_left = y, -x, vy, -vx
        moving = math.hypot(vx, vy) > 0.3 or not hasattr(tr, "frame")  # parked things only show up from a moving radar
        for kind, ns in ((Marker.ARROW, "speed"), (Marker.TEXT_VIEW_FACING, "label")):
            m = Marker()
            m.header.frame_id, m.header.stamp = frame_id, stamp
            m.ns, m.id, m.type, m.action = ns, int(tr.id) % 2**31, kind, Marker.ADD
            m.color.r, m.color.g, m.color.b, m.color.a = (1.0, 0.45, 0.1, 1.0) if moving else (0.6, 0.6, 0.6, 0.7)
            if kind == Marker.ARROW:
                m.points = [Point(x=ahead, y=left, z=0.0), Point(x=ahead + v_ahead, y=left + v_left, z=0.0)]
                m.scale.x, m.scale.y, m.scale.z = 0.08, 0.2, 0.2  # shaft and head widths, m
            else:
                m.pose.position.x, m.pose.position.y, m.pose.position.z = ahead, left, 0.6
                m.pose.orientation.w = 1.0
                m.scale.z = 0.35
                m.text = f"{tr.id}: {tr.range:.1f} m, {tr.radial_velocity:+.1f} m/s"
            out.markers.append(m)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m radarbench.devices.ros_live", description=__doc__.splitlines()[0])
    ap.add_argument("recording", nargs="?", help="a raw recording RadarBench can read")
    ap.add_argument("--device", help="which reader, if several fit (see radarbench.devices.list_devices)")
    ap.add_argument("--cfg", help="TI: the .cfg file, or mmWave Studio's _LogFile.txt")
    ap.add_argument("--dca1000", action="store_true", help="live from a TI DCA1000 board instead of a recording")
    ap.add_argument("--host-ip", default="192.168.33.30", help="this computer's address on the DCA1000's network")
    ap.add_argument("--namespace", default="radar")
    ap.add_argument("--frame", default="radar", help="ROS frame of the radar")
    ap.add_argument("--odom", metavar="TOPIC", help="on a moving robot: the topic with its nav_msgs/Odometry")
    ap.add_argument(
        "--mount",
        type=float,
        nargs=4,
        default=(0, 0, 0, 0),
        metavar=("X", "Y", "Z", "YAW"),
        help="where the radar sits on the robot (m; x ahead, y left) and looks (degrees, + = left)",
    )
    ap.add_argument("--loop", action="store_true", help="start the recording again when it ends")
    ap.add_argument("--fast", action="store_true", help="as fast as possible instead of at the recording's speed")
    ap.add_argument("--no-tracks", action="store_true")
    a = ap.parse_args(argv)
    if bool(a.recording) == a.dca1000:
        ap.error("give either a recording or --dca1000")
    if a.dca1000 and not a.cfg:
        ap.error("--dca1000 needs --cfg")

    def frames():
        from . import open_recording

        shift = 0.0
        while True:
            times = []
            for f in open_recording(a.recording, device=a.device, **({"cfg": a.cfg} if a.cfg else {})):
                times.append(f.t)
                f.t = f.t - times[0] + shift  # some recordings count from 1970, and none needs to
                yield f
            if not a.loop or len(times) < 2:
                return
            shift += times[-1] - times[0] + (times[-1] - times[0]) / (len(times) - 1)

    source = dca1000_frames(a.cfg, host_ip=a.host_ip) if a.dca1000 else frames()
    try:
        n = publish(
            source,
            a.namespace,
            a.frame,
            realtime=not (a.fast or a.dca1000),
            track=not a.no_tracks,
            odometry=a.odom,
            mount=a.mount,
        )
    except KeyboardInterrupt:
        return 0
    print(f"{n} frames published")
    return 0


if __name__ == "__main__":
    sys.exit(main())
