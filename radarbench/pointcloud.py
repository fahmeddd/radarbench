"""Radar point clouds: detections as 3-D points, accumulation, clustering, export.

First principles
----------------
Each detection is a measurement of *where* something is (range, azimuth,
elevation) plus *how fast it moves toward or away from us* (radial velocity)
and *how strong* it is (SNR). Converting the angles to Cartesian coordinates
gives a point:

    x = R cos(el) sin(az)      (to the side)
    y = R cos(el) cos(az)      (along boresight)
    z = R sin(el)              (up)

A collection of such points is a **point cloud**, the same kind of data a lidar
produces, but sparser and with a velocity on every point. Three things make
radar point clouds useful:

* **Accumulation.** A single frame of a small target is one or two points;
  stacking the last few frames gives a denser picture (at the cost of smearing
  moving objects).
* **Clustering.** A car or a person returns several points (bumpers, wheels,
  limbs). DBSCAN groups points that are close in space *and* in velocity, so
  two objects side by side but moving differently stay separate. Each cluster's
  centroid becomes one detection for the tracker.
* **Export.** PCD and CSV files open in PCL, Open3D, CloudCompare and ROS tools.

With a horizontal linear array, elevation cannot be measured and every point
lies at z = 0. Use a 2-D array (:func:`radarbench.waveforms.ura`) for real 3-D.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .detection import Detection

_FIELDS = ("x", "y", "z", "range", "velocity", "azimuth_deg", "elevation_deg", "snr_db", "frame", "time")


@dataclass
class PointCloud:
    """Column-oriented point cloud. Every attribute is a 1-D array of equal length."""

    x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0))
    z: np.ndarray = field(default_factory=lambda: np.zeros(0))
    range: np.ndarray = field(default_factory=lambda: np.zeros(0))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(0))
    azimuth_deg: np.ndarray = field(default_factory=lambda: np.zeros(0))
    elevation_deg: np.ndarray = field(default_factory=lambda: np.zeros(0))
    snr_db: np.ndarray = field(default_factory=lambda: np.zeros(0))
    frame: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    time: np.ndarray = field(default_factory=lambda: np.zeros(0))

    # ---- construction -----------------------------------------------------
    @classmethod
    def from_detections(cls, detections: Sequence[Detection], t: float = 0.0, frame: int = 0) -> "PointCloud":
        """Points from detections; detections without a range (CW radar) are skipped."""
        dets = [d for d in detections if math.isfinite(d.range)]
        n = len(dets)
        return cls(
            x=np.array([d.x for d in dets], dtype=float),
            y=np.array([d.y for d in dets], dtype=float),
            z=np.array([d.z for d in dets], dtype=float),
            range=np.array([d.range for d in dets], dtype=float),
            velocity=np.array([d.velocity for d in dets], dtype=float),
            azimuth_deg=np.array([d.angle_deg for d in dets], dtype=float),
            elevation_deg=np.array([d.elevation_deg for d in dets], dtype=float),
            snr_db=np.array([d.snr_db for d in dets], dtype=float),
            frame=np.full(n, frame, dtype=int),
            time=np.full(n, t, dtype=float),
        )

    @classmethod
    def from_frame(cls, result, t: float = 0.0, frame: int = 0) -> "PointCloud":
        """Points from a :class:`~radarbench.pipeline.FrameResult`."""
        return cls.from_detections(result.detections, t, frame)

    @classmethod
    def concatenate(cls, clouds: Iterable["PointCloud"]) -> "PointCloud":
        clouds = list(clouds)
        if not clouds:
            return cls()
        return cls(**{f: np.concatenate([getattr(c, f) for c in clouds]) for f in _FIELDS})

    # ---- basic operations -------------------------------------------------
    def __len__(self) -> int:
        return len(self.x)

    def select(self, mask) -> "PointCloud":
        """Subset of points by boolean mask or index array."""
        return PointCloud(**{f: getattr(self, f)[mask] for f in _FIELDS})

    def xyz(self) -> np.ndarray:
        """``(N, 3)`` array of positions."""
        return np.column_stack([self.x, self.y, self.z])

    def to_array(self) -> np.ndarray:
        """``(N, 10)`` float array with columns in the order of ``FIELDS``."""
        return (
            np.column_stack([getattr(self, f).astype(float) for f in _FIELDS])
            if len(self)
            else np.zeros((0, len(_FIELDS)))
        )

    FIELDS = _FIELDS

    # ---- clustering -------------------------------------------------------
    def cluster(self, eps: float = 3.0, min_samples: int = 2, velocity_weight: float = 1.0) -> np.ndarray:
        """DBSCAN cluster labels (``-1`` = noise).

        Distance is Euclidean over ``(x, y, z, velocity * velocity_weight)``,
        so with ``velocity_weight=1`` a 1 m/s velocity difference counts like
        1 m of distance. ``eps`` is the neighbourhood radius in those units.
        """
        feats = np.column_stack([self.x, self.y, self.z, self.velocity * velocity_weight])
        return dbscan(feats, eps, min_samples)

    def clusters(self, labels: np.ndarray | None = None, **cluster_kwargs) -> list["Cluster"]:
        """Summaries of every cluster (noise points excluded)."""
        if labels is None:
            labels = self.cluster(**cluster_kwargs)
        out = []
        for lab in sorted(set(labels.tolist()) - {-1}):
            m = labels == lab
            w = 10 ** (self.snr_db[m] / 10)  # weight centroid by signal power
            c = np.average(self.xyz()[m], axis=0, weights=w)
            out.append(
                Cluster(
                    label=int(lab),
                    n_points=int(m.sum()),
                    centroid=c,
                    velocity=float(np.average(self.velocity[m], weights=w)),
                    extent=np.ptp(self.xyz()[m], axis=0),
                    snr_db=float(self.snr_db[m].max()),
                )
            )
        return out

    # ---- export -----------------------------------------------------------
    def to_csv(self, path: str) -> None:
        """Write a CSV with a header row."""
        np.savetxt(path, self.to_array(), delimiter=",", header=",".join(_FIELDS), comments="", fmt="%.6g")

    def to_pcd(self, path: str) -> None:
        """Write an ASCII PCD v0.7 file (PCL / Open3D / ROS), with velocity and SNR as extra fields."""
        cols = ("x", "y", "z", "velocity", "snr_db", "frame")
        n = len(self)
        header = "\n".join(
            [
                "# .PCD v0.7 - written by radarbench",
                "VERSION 0.7",
                "FIELDS " + " ".join(cols),
                "SIZE 4 4 4 4 4 4",
                "TYPE F F F F F F",
                "COUNT 1 1 1 1 1 1",
                f"WIDTH {n}",
                "HEIGHT 1",
                "VIEWPOINT 0 0 0 1 0 0 0",
                f"POINTS {n}",
                "DATA ascii",
            ]
        )
        data = np.column_stack([getattr(self, c).astype(float) for c in cols]) if n else np.zeros((0, 6))
        with open(path, "w") as fh:
            fh.write(header + "\n")
            np.savetxt(fh, data, fmt="%.6g")


@dataclass
class Cluster:
    """Summary of one cluster of points."""

    label: int
    n_points: int
    centroid: np.ndarray  # (x, y, z), m
    velocity: float  # mean radial velocity, m/s
    extent: np.ndarray  # size along x, y, z, m
    snr_db: float

    def to_detection(self) -> Detection:
        """Turn the cluster into a single detection (for the tracker)."""
        x, y, z = self.centroid
        r = float(math.sqrt(x * x + y * y + z * z))
        az = math.degrees(math.atan2(x, y))
        el = math.degrees(math.atan2(z, math.hypot(x, y)))
        return Detection(r, self.velocity, az, self.snr_db, 10 ** (self.snr_db / 10), -1, -1, el)


class PointCloudAccumulator:
    """Keep the last ``n_frames`` clouds and return them merged."""

    def __init__(self, n_frames: int = 5):
        self.buffer: deque[PointCloud] = deque(maxlen=n_frames)

    def push(self, cloud: PointCloud) -> PointCloud:
        self.buffer.append(cloud)
        return PointCloud.concatenate(self.buffer)


def dbscan(points: np.ndarray, eps: float, min_samples: int = 2) -> np.ndarray:
    """Density-based clustering (DBSCAN) in pure NumPy.

    A point is a *core* point if at least ``min_samples`` points (itself
    included) lie within ``eps``. Clusters grow outward from core points;
    points reachable from none are noise (label -1). Memory is O(chunk x N),
    fine for the few thousand points of a radar cloud.
    """
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    labels = np.full(n, -1, dtype=int)
    if n == 0:
        return labels
    eps2 = eps * eps
    neighbours = []
    for i in range(0, n, 512):
        d2 = ((pts[i : i + 512, None, :] - pts[None, :, :]) ** 2).sum(-1)
        neighbours.extend(np.flatnonzero(row <= eps2) for row in d2)
    core = np.array([len(nb) >= min_samples for nb in neighbours])
    cid = 0
    for i in range(n):
        if labels[i] != -1 or not core[i]:
            continue
        labels[i] = cid
        stack = [i]
        while stack:
            j = stack.pop()
            if not core[j]:
                continue
            for k in neighbours[j]:
                if labels[k] == -1:
                    labels[k] = cid
                    stack.append(k)
        cid += 1
    return labels
