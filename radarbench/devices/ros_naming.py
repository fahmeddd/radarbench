"""Name the objects in ROS 2 messages: point cloud and range-Doppler picture in, named objects out.

:class:`ObjectNamer` works on the message objects of :mod:`radarbench.devices.ros`, so it runs on recorded bags without
ROS. ``examples/ros2_object_namer.py`` wraps it in a live node (needs ROS 2 with ``rclpy`` and ``vision_msgs``).

In: ``sensor_msgs/PointCloud2`` with x, y, a speed and a strength field (dB), ROS axes; and, if the radar has it,
``sensor_msgs/Image`` (``32FC1``): range-Doppler power in dB, rows = speed from the most negative to the most positive with
zero in row ``height // 2``, columns = range from 0. Positive speed is away from the radar, in both.
Out: ``vision_msgs/Detection3DArray``, the likeliest name first."""

from __future__ import annotations

import numpy as np

from .. import twoviews as tv
from . import ros


class ObjectNamer:
    """``range_step`` (m) and ``speed_step`` (m/s) are the cell sizes of the range-Doppler picture; ``max_age`` (s) is how
    far apart in time the two messages may be. Without a fitting picture the points decide alone."""

    def __init__(self, classifier, range_step=None, speed_step=None, max_age: float = 0.06, doppler_sign: int = 1):
        self.classifier, self.range_step, self.speed_step = classifier, range_step, speed_step
        self.max_age, self.doppler_sign = max_age, doppler_sign
        self.follow = tv.Follower()
        self._picture = None

    def picture(self, msg: ros.Image) -> None:
        """Keep the latest range-Doppler picture."""
        if not self.range_step or not self.speed_step:
            raise ValueError("range_step and speed_step are needed to read a range-Doppler picture")
        self._picture = msg.header.t, 10 ** (msg.to_array().astype(float) / 10)

    def points(self, msg: ros.PointCloud2) -> ros.Detection3DArray:
        """Name every object in this cloud."""
        pc, _ = ros.pointcloud2_to_pointcloud(msg, doppler_sign=self.doppler_sign)
        speed, strength = ros._pick_fields([f.name for f in msg.fields])
        for what, name in (("speed", speed), ("strength", strength)):
            if name is None:  # zeros in its place would give a confident wrong name
                raise ValueError(f"the cloud has no {what} field; its fields are {[f.name for f in msg.fields]}")
        p = np.c_[pc.x, pc.y, pc.velocity, pc.snr_db]
        out = ros.Detection3DArray(msg.header)
        p = p[np.isfinite(p).all(1)]
        if not len(p):
            self.follow.update(msg.header.t, [])
            return out
        t, label = msg.header.t, tv.group_points(p)
        groups = [p[label == g] for g in range(label.max() + 1)]
        middle = [tv.centre(g) for g in groups]
        for g, (x, y, v), track in zip(groups, middle, self.follow.update(t, [m[:2] for m in middle])):
            seen = tv.over_track(self.follow.remember(track, "points", tv.point_features(g)))[None]
            moves = self._doppler(t, track, np.hypot(x, y), v)
            score = self.follow.remember(track, "score", self.classifier.scores(seen, moves)[0]).mean(0)
            names = dict(zip(self.classifier.classes, tv.probabilities(score)))
            size = (np.ptp(g[:, 0]), np.ptp(g[:, 1]), 0.0)
            out.detections.append(ros.named_object(names, x, y, size=size, id=track))
        return out

    def _doppler(self, t, track, distance, speed):
        if self._picture is None or abs(t - self._picture[0]) > self.max_age or "doppler" not in self.classifier.models:
            return None
        power = self._picture[1]
        n, m = power.shape
        row, column = int(round(n // 2 + speed / self.speed_step)) % n, int(round(distance / self.range_step))
        if column >= m:
            return None
        f = tv.doppler_features(tv.doppler_patch(power, column, row), self.speed_step)
        return tv.over_track(self.follow.remember(track, "doppler", f))[None]
