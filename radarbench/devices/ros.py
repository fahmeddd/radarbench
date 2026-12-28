"""ROS-compatible radar messages without ROS: PointCloud2, RadarScan, RadarTracks, rosbag2.

First principles
----------------
ROS (Robot Operating System) passes data between programs as typed
*messages*. Three message types carry almost all radar data in ROS:

* ``sensor_msgs/PointCloud2`` — a generic point cloud. It is a table of
  points stored as raw bytes: ``fields`` says which named columns exist
  (``x``, ``y``, ``velocity``...), where each sits inside a point
  (``offset`` in bytes), its type (``datatype``: 1=INT8 2=UINT8 3=INT16
  4=UINT16 5=INT32 6=UINT32 7=FLOAT32 8=FLOAT64) and how many values
  (``count``). ``point_step`` is the size of one point in bytes (it may be
  larger than the fields need: *padding*), ``row_step`` the size of one row
  (``width`` points, possibly plus padding), ``height`` the number of rows
  (1 for an unordered cloud), ``is_bigendian`` the byte order and
  ``is_dense`` whether invalid (NaN) points have been removed.
* ``radar_msgs/RadarScan`` — a list of ``RadarReturn`` (range, azimuth,
  elevation, doppler_velocity, amplitude), i.e. detections in polar form.
* ``radar_msgs/RadarTracks`` — a list of ``RadarTrack`` (UUID, position,
  velocity, acceleration, size, classification, covariances).

Sources (field layouts copied from the official ``.msg`` definitions):

* https://github.com/ros2/common_interfaces/blob/rolling/sensor_msgs/msg/PointCloud2.msg
* https://github.com/ros2/common_interfaces/blob/rolling/sensor_msgs/msg/PointField.msg
* https://github.com/ros-perception/radar_msgs/blob/ros2/msg/RadarReturn.msg
* https://github.com/ros-perception/radar_msgs/blob/ros2/msg/RadarScan.msg
* https://github.com/ros-perception/radar_msgs/blob/ros2/msg/RadarTrack.msg
* https://github.com/ros-perception/radar_msgs/blob/ros2/msg/RadarTracks.msg
* REP-103 (axes): https://www.ros.org/reps/rep-0103.html

Coordinate frames
-----------------
ROS sensor frames follow REP-103: **x forward, y left, z up**, angles
counter-clockwise positive (so a positive ``RadarReturn.azimuth`` is to the
LEFT). radarbench uses **x right, y boresight, z up**, azimuth positive toward
+x (right). Conversion (``frame="ros"``, the default)::

    x_radarbench = -y_ros     y_radarbench = x_ros     z_radarbench = z_ros
    azimuth_radarbench_deg = -degrees(azimuth_ros)

Pass ``frame="radarbench"`` for clouds that are already in radarbench axes (e.g.
written by :func:`pointcloud_to_pointcloud2` with ``frame="radarbench"``).

Doppler sign: ``RadarReturn.doppler_velocity`` is documented only as "the
doppler speeds (m/s) of the return"; the sign is not stated. PointCloud2
velocity fields are driver-specific. We assume + = receding (range rate)
and every reader takes ``doppler_sign=+1|-1`` to flip it.

Wire format (CDR) and rosbag2
-----------------------------
ROS 2 serialises messages with OMG CDR (XCDR1): a 4-byte encapsulation
header (``00 01`` little-endian / ``00 00`` big-endian, then 2 option bytes),
then every field in .msg order, each primitive aligned to its own size
(max 8) counted from the end of the header; strings are ``uint32`` length
(including the trailing NUL) + bytes + NUL; sequences ``uint32`` count +
elements; fixed arrays have no count. Spec: OMG DDS-XTypes 1.3 section 7.4
(https://www.omg.org/spec/DDSI-RTPS/ and https://www.omg.org/spec/DDS-XTypes/).

A rosbag2 recording with the sqlite3 storage plugin is a ``.db3`` SQLite
database with tables ``topics(id, name, type, serialization_format, ...)``
and ``messages(id, topic_id, timestamp, data)``; ``data`` holds the CDR
bytes. Schema: https://github.com/ros2/rosbag2/blob/rolling/rosbag2_storage_sqlite3/src/rosbag2_storage_sqlite3/sqlite_storage.cpp
:func:`read_rosbag2` reads it with Python's built-in ``sqlite3``.

MCAP (``.mcap``, the default rosbag2 storage from ROS 2 Iron on) is read by
:func:`read_mcap` from the spec https://mcap.dev/spec: magic
``89 4D 43 41 50 30 0D 0A``, then records ``opcode u8 | length u64 | content``
(little-endian); Schema (0x03), Channel (0x04), Message (0x05) and Chunk
(0x06) records are used, others skipped. Uncompressed chunks need nothing;
``zstd`` / ``lz4`` chunks need the optional ``zstandard`` / ``lz4`` packages.

Gaps: ROS 1 ``.bag`` files are not read. Only the three message types above
are decoded; other topics are yielded as raw CDR bytes.

``hardware_verified = False``: tested against byte buffers built from the
specifications, not yet against a bag recorded by a real ROS driver. On real
data first check (1) a target to the right comes out with x > 0, (2) an
approaching target comes out with velocity < 0 (else ``doppler_sign=-1``).
"""

from __future__ import annotations

import math
import sqlite3
import struct
import uuid as _uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from ..pointcloud import PointCloud
from . import Adapter, Frame, register_device

# --------------------------------------------------------------------------
# PointField / PointCloud2
# --------------------------------------------------------------------------

INT8, UINT8, INT16, UINT16, INT32, UINT32, FLOAT32, FLOAT64 = range(1, 9)
_DT = {INT8: "i1", UINT8: "u1", INT16: "i2", UINT16: "u2", INT32: "i4", UINT32: "u4", FLOAT32: "f4", FLOAT64: "f8"}
_DT_INV = {np.dtype(v).str[1:]: k for k, v in _DT.items()}
ROS_CONVENTION = "ROS REP-103 sensor frame (x forward, y left, z up, azimuth + left); doppler sign undocumented"


@dataclass
class Header:
    """std_msgs/Header: builtin_interfaces/Time stamp (int32 sec, uint32 nanosec) + string frame_id."""

    sec: int = 0
    nanosec: int = 0
    frame_id: str = ""

    @property
    def t(self) -> float:
        return self.sec + self.nanosec * 1e-9

    @classmethod
    def from_time(cls, t: float, frame_id: str = "") -> "Header":
        sec = int(math.floor(t))
        return cls(sec, int(round((t - sec) * 1e9)), frame_id)


@dataclass
class PointField:
    """sensor_msgs/PointField."""

    name: str
    offset: int
    datatype: int
    count: int = 1


@dataclass
class PointCloud2:
    """sensor_msgs/PointCloud2 (fields in .msg order)."""

    header: Header = field(default_factory=Header)
    height: int = 1
    width: int = 0
    fields: list = field(default_factory=list)
    is_bigendian: bool = False
    point_step: int = 0
    row_step: int = 0
    data: bytes = b""
    is_dense: bool = True

    def dtype(self) -> np.dtype:
        """NumPy structured dtype of one point (offsets and padding included)."""
        bo = ">" if self.is_bigendian else "<"
        names, formats, offsets = [], [], []
        for f in self.fields:
            if f.datatype not in _DT:
                raise ValueError(f"PointField {f.name!r}: unknown datatype {f.datatype}")
            names.append(f.name)
            base = np.dtype(bo + _DT[f.datatype])
            formats.append(base if f.count == 1 else (base, (f.count,)))
            offsets.append(f.offset)
        return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": self.point_step})

    def to_array(self) -> np.ndarray:
        """Structured array of shape ``(height * width,)``; row padding is skipped."""
        dt = self.dtype()
        need = self.width * self.point_step
        if self.row_step < need:
            raise ValueError(f"row_step {self.row_step} < width * point_step {need}")
        if self.height and len(self.data) < (self.height - 1) * self.row_step + need:
            raise ValueError("PointCloud2 data is shorter than height * row_step")
        buf = np.frombuffer(self.data, dtype=np.uint8)
        rows = [buf[r * self.row_step : r * self.row_step + need] for r in range(self.height)]
        flat = np.concatenate(rows) if rows else np.zeros(0, np.uint8)
        return flat.view(dt) if flat.size else np.zeros(0, dt)


def array_to_pointcloud2(
    arr: np.ndarray,
    header: Header | None = None,
    is_bigendian: bool = False,
    point_step: int | None = None,
    height: int = 1,
    row_padding: int = 0,
    is_dense: bool = True,
) -> PointCloud2:
    """Pack a structured array into a PointCloud2 (optional point and row padding)."""
    bo = ">" if is_bigendian else "<"
    fields, off = [], 0
    names, formats, offsets = [], [], []
    for name in arr.dtype.names:
        sub = arr.dtype.fields[name][0]
        base, shape = sub.subdtype if sub.subdtype else (sub, ())
        count = int(np.prod(shape)) if shape else 1
        key = np.dtype(base).str[1:]
        if key not in _DT_INV:
            raise ValueError(f"field {name}: dtype {base} has no PointField datatype")
        size = np.dtype(base).itemsize
        off = (off + size - 1) // size * size  # natural alignment, as PCL does
        fields.append(PointField(name, off, _DT_INV[key], count))
        names.append(name)
        formats.append(np.dtype(bo + key) if count == 1 else (np.dtype(bo + key), shape))
        offsets.append(off)
        off += size * count
    step = point_step or off
    if step < off:
        raise ValueError("point_step smaller than the fields")
    dt = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": step})
    out = np.zeros(len(arr), dtype=dt)
    for n in names:
        out[n] = arr[n]
    width = len(arr) // height
    raw = out.tobytes()
    row_bytes = width * step
    data = b"".join(raw[r * row_bytes : (r + 1) * row_bytes] + b"\0" * row_padding for r in range(height))
    return PointCloud2(
        header or Header(), height, width, fields, is_bigendian, step, row_bytes + row_padding, data, is_dense
    )


_VEL_NAMES = ("velocity", "doppler", "doppler_velocity", "v_r", "vr", "radial_velocity", "vel")
_SNR_NAMES = ("snr", "snr_db", "intensity", "power", "rcs", "amplitude")


def _pick_fields(names, velocity_field=None, snr_field=None):
    vf = velocity_field or next((n for n in _VEL_NAMES if n in names), None)
    sf = snr_field or next((n for n in _SNR_NAMES if n in names), None)
    return vf, sf


def snr_field_used(msg: PointCloud2, snr_field: str | None = None) -> str | None:
    """Name of the PointCloud2 field that :func:`pointcloud2_to_pointcloud` puts in ``snr_db``."""
    return _pick_fields([f.name for f in msg.fields], None, snr_field)[1]


def pointcloud2_to_pointcloud(
    msg: PointCloud2,
    frame: str = "ros",
    doppler_sign: int = 1,
    velocity_field: str | None = None,
    snr_field: str | None = None,
    frame_number: int = 0,
):
    """PointCloud2 -> (radarbench PointCloud, extras dict of all other fields).

    ``velocity_field`` / ``snr_field`` default to the first present of the
    usual names (velocity, doppler, v_r...; snr, intensity, power, rcs...).
    NaN points are dropped when ``is_dense`` is False.
    """
    a = msg.to_array()
    names = a.dtype.names or ()
    vf, sf = _pick_fields(names, velocity_field, snr_field)
    get = lambda n: a[n].astype(float) if n in names else np.zeros(len(a))  # noqa: E731
    xr, yr, z = get("x"), get("y"), get("z")
    if frame == "ros":
        x, y = -yr, xr
    elif frame == "radarbench":
        x, y = xr, yr
    else:
        raise ValueError("frame must be 'ros' or 'radarbench'")
    v = doppler_sign * get(vf) if vf else np.zeros(len(a))
    snr = get(sf) if sf else np.zeros(len(a))
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if not msg.is_dense:
        x, y, z, v, snr = x[keep], y[keep], z[keep], v[keep], snr[keep]
        a = a[keep]
    rng = np.sqrt(x * x + y * y + z * z)
    pc = PointCloud(
        x=x,
        y=y,
        z=z,
        range=rng,
        velocity=v,
        azimuth_deg=np.degrees(np.arctan2(x, y)),
        elevation_deg=np.degrees(np.arctan2(z, np.hypot(x, y))),
        snr_db=snr,
        frame=np.full(len(x), frame_number, dtype=int),
        time=np.full(len(x), msg.header.t),
    )
    extras = {n: np.array(a[n]) for n in names if n not in ("x", "y", "z", vf)}
    return pc, extras


def pointcloud_to_pointcloud2(
    pc: PointCloud,
    header: Header | None = None,
    frame: str = "ros",
    extras: dict | None = None,
    is_bigendian: bool = False,
    dtype=np.float32,
) -> PointCloud2:
    """radarbench PointCloud -> PointCloud2 with fields x, y, z, velocity, snr (dB), range (+ extras).

    ``frame="ros"`` writes REP-103 axes (x forward, y left); velocity keeps the
    radarbench sign (+ = receding).
    """
    if frame == "ros":
        cx, cy = pc.y, -pc.x
    elif frame == "radarbench":
        cx, cy = pc.x, pc.y
    else:
        raise ValueError("frame must be 'ros' or 'radarbench'")
    cols = {"x": cx, "y": cy, "z": pc.z, "velocity": pc.velocity, "snr": pc.snr_db, "range": pc.range}
    for k, v in (extras or {}).items():
        cols[k] = np.asarray(v)
    dt = np.dtype([(k, dtype if np.asarray(v).dtype.kind == "f" else np.asarray(v).dtype) for k, v in cols.items()])
    arr = np.zeros(len(pc), dtype=dt)
    for k, v in cols.items():
        arr[k] = v
    return array_to_pointcloud2(arr, header, is_bigendian)


# --------------------------------------------------------------------------
# radar_msgs: RadarReturn / RadarScan / RadarTrack / RadarTracks
# --------------------------------------------------------------------------


@dataclass
class RadarReturn:
    """radar_msgs/RadarReturn: float32 range (m), azimuth (rad, + anticlockwise),
    elevation (rad, + up), doppler_velocity (m/s), amplitude (dB)."""

    range: float
    azimuth: float
    elevation: float
    doppler_velocity: float
    amplitude: float


@dataclass
class RadarScan:
    header: Header = field(default_factory=Header)
    returns: list = field(default_factory=list)


# RadarTrack.classification constants (RadarTrack.msg); vendor values start at 32000.
NO_CLASSIFICATION, STATIC, DYNAMIC = 0, 1, 2


@dataclass
class RadarTrack:
    """radar_msgs/RadarTrack. position/velocity/acceleration/size are float64 (geometry_msgs);
    covariances are float32[6] upper triangles (xx, xy, xz, yy, yz, zz)."""

    uuid: bytes = b"\0" * 16
    position: tuple = (0.0, 0.0, 0.0)
    velocity: tuple = (0.0, 0.0, 0.0)
    acceleration: tuple = (0.0, 0.0, 0.0)
    size: tuple = (0.0, 0.0, 0.0)
    classification: int = NO_CLASSIFICATION
    position_covariance: tuple = (0.0,) * 6
    velocity_covariance: tuple = (0.0,) * 6
    acceleration_covariance: tuple = (0.0,) * 6
    size_covariance: tuple = (0.0,) * 6


@dataclass
class RadarTracks:
    header: Header = field(default_factory=Header)
    tracks: list = field(default_factory=list)


def radarscan_to_pointcloud(scan: RadarScan, doppler_sign: int = 1, frame_number: int = 0) -> PointCloud:
    """RadarScan -> radarbench PointCloud (azimuth mirrored: ROS + left -> radarbench + right).

    ``snr_db`` holds the return's ``amplitude`` (dB)."""
    r = np.array([x.range for x in scan.returns], dtype=float)
    az = -np.degrees(np.array([x.azimuth for x in scan.returns], dtype=float))
    el = np.degrees(np.array([x.elevation for x in scan.returns], dtype=float))
    v = doppler_sign * np.array([x.doppler_velocity for x in scan.returns], dtype=float)
    amp = np.array([x.amplitude for x in scan.returns], dtype=float)
    ce = np.cos(np.radians(el))
    n = len(r)
    return PointCloud(
        x=r * ce * np.sin(np.radians(az)),
        y=r * ce * np.cos(np.radians(az)),
        z=r * np.sin(np.radians(el)),
        range=r,
        velocity=v,
        azimuth_deg=az,
        elevation_deg=el,
        snr_db=amp,
        frame=np.full(n, frame_number, dtype=int),
        time=np.full(n, scan.header.t),
    )


def pointcloud_to_radarscan(pc: PointCloud, header: Header | None = None) -> RadarScan:
    """radarbench PointCloud -> RadarScan (amplitude = snr_db)."""
    return RadarScan(
        header or Header(),
        [
            RadarReturn(float(r), -math.radians(float(a)), math.radians(float(e)), float(v), float(s))
            for r, a, e, v, s in zip(pc.range, pc.azimuth_deg, pc.elevation_deg, pc.velocity, pc.snr_db)
        ],
    )


def ego_from_odometry(position, orientation, linear, angular=(0.0, 0.0, 0.0), mount=(0.0, 0.0, 0.0), mount_yaw_deg=0.0):
    """The radar's own motion, for ``Tracker(frame="world")``, from a robot's ``nav_msgs/Odometry``.

    ``position`` and ``orientation`` (quaternion x, y, z, w) are the message's ``pose``; ``linear`` and ``angular`` its
    ``twist``, which ROS gives in the robot's own axes. ``mount`` is where the radar sits on the robot (x ahead, y left,
    z up, m) and ``mount_yaw_deg`` where it looks (+90 = to the robot's left).

    First principles: a radar measures how fast an object comes closer *to the radar*. When the radar drives at 1 m/s, a
    wall ahead reads -1 m/s. Knowing the radar's own velocity tells wall and pedestrian apart. That velocity is not quite
    the robot's: when the robot turns at ``w``, a radar mounted ``d`` away from its centre is swung round at ``w x d``.
    """
    from ..egomotion import EgoState

    x, y, z, w = np.asarray(orientation, float) / max(float(np.linalg.norm(orientation)), 1e-12)
    if x == y == z == w == 0:
        raise ValueError("the odometry's orientation is all zeros: it holds no heading")
    robot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )  # turns the robot's axes into the odometry frame's
    a, arm = math.radians(mount_yaw_deg), np.asarray(mount, float)
    turned = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    velocity = turned.T @ (np.asarray(linear, float) + np.cross(np.asarray(angular, float), arm))
    place = np.asarray(position, float) + robot @ arm
    # ROS has x ahead and y left, RadarBench x right and y ahead
    swap = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return EgoState(swap @ velocity, swap @ robot @ turned @ swap.T, swap @ place)


def _ros_to_or(p):
    return (-float(p[1]), float(p[0]), float(p[2]))


def _or_to_ros(p):
    return (float(p[1]), -float(p[0]), float(p[2]))


def radartracks_to_tracks(msg: RadarTracks) -> list:
    """RadarTracks -> radarbench track dicts (id, x, y, z, vx, vy, vz in radarbench axes, + extras)."""
    out = []
    for tr in msg.tracks:
        x, y, z = _ros_to_or(tr.position)
        vx, vy, vz = _ros_to_or(tr.velocity)
        ax, ay, az = _ros_to_or(tr.acceleration)
        sx, sy, sz = abs(tr.size[1]), abs(tr.size[0]), abs(tr.size[2])
        out.append(
            {
                "id": _uuid.UUID(bytes=bytes(tr.uuid)).hex,
                "x": x,
                "y": y,
                "z": z,
                "vx": vx,
                "vy": vy,
                "vz": vz,
                "ax": ax,
                "ay": ay,
                "az": az,
                "size": (sx, sy, sz),
                "classification": int(tr.classification),
                "uuid": bytes(tr.uuid),
                "position_covariance_ros": tuple(tr.position_covariance),
                "velocity_covariance_ros": tuple(tr.velocity_covariance),
            }
        )
    return out


def tracks_to_radartracks(tracks: Sequence[dict], header: Header | None = None) -> RadarTracks:
    """radarbench track dicts -> RadarTracks. Integer ids become UUIDs ``int(id)``; hex strings are parsed."""
    msgs = []
    for t in tracks:
        tid = t.get("uuid") or t.get("id", 0)
        if isinstance(tid, (bytes, bytearray)):
            ub = bytes(tid)
        elif isinstance(tid, str):
            ub = _uuid.UUID(hex=tid).bytes
        else:
            ub = int(tid).to_bytes(16, "big")
        sx, sy, sz = t.get("size", (0.0, 0.0, 0.0))
        msgs.append(
            RadarTrack(
                ub,
                _or_to_ros((t["x"], t["y"], t.get("z", 0.0))),
                _or_to_ros((t.get("vx", 0.0), t.get("vy", 0.0), t.get("vz", 0.0))),
                _or_to_ros((t.get("ax", 0.0), t.get("ay", 0.0), t.get("az", 0.0))),
                (float(sy), float(sx), float(sz)),
                int(t.get("classification", NO_CLASSIFICATION)),
            )
        )
    return RadarTracks(header or Header(), msgs)


# --------------------------------------------------------------------------
# CDR (XCDR1) serialisation
# --------------------------------------------------------------------------


class CdrWriter:
    def __init__(self, big_endian: bool = False):
        self.bo = ">" if big_endian else "<"
        self.buf = bytearray(b"\x00\x00\x00\x00" if big_endian else b"\x00\x01\x00\x00")

    def _align(self, n):
        pad = (-(len(self.buf) - 4)) % n
        self.buf += b"\0" * pad

    def prim(self, fmt: str, v):
        n = struct.calcsize(fmt)
        self._align(n)
        self.buf += struct.pack(self.bo + fmt, v)

    def string(self, s: str):
        b = s.encode("utf-8") + b"\0"
        self.prim("I", len(b))
        self.buf += b

    def octets(self, b: bytes, with_len: bool = True):
        if with_len:
            self.prim("I", len(b))
        self.buf += bytes(b)

    def array(self, fmt: str, vals):
        for v in vals:
            self.prim(fmt, v)

    def header(self, h: Header):
        self.prim("i", h.sec)
        self.prim("I", h.nanosec)
        self.string(h.frame_id)


class CdrReader:
    def __init__(self, data: bytes):
        data = bytes(data)
        if len(data) < 4:
            raise ValueError("CDR buffer shorter than its 4-byte encapsulation header")
        kind = data[1]
        if data[0] != 0 or kind not in (0, 1):
            raise ValueError(f"unsupported CDR encapsulation {data[:2].hex()} (only plain CDR BE/LE)")
        self.bo = "<" if kind == 1 else ">"
        self.d = data
        self.pos = 4

    def _align(self, n):
        self.pos += (-(self.pos - 4)) % n

    def prim(self, fmt: str):
        n = struct.calcsize(fmt)
        self._align(n)
        if self.pos + n > len(self.d):
            raise ValueError("CDR buffer truncated")
        (v,) = struct.unpack_from(self.bo + fmt, self.d, self.pos)
        self.pos += n
        return v

    def string(self) -> str:
        n = self.prim("I")
        if self.pos + n > len(self.d):
            raise ValueError("CDR string runs past the end of the buffer")
        b = self.d[self.pos : self.pos + n]
        self.pos += n
        return b.rstrip(b"\0").decode("utf-8")

    def octets(self, n: int | None = None) -> bytes:
        if n is None:
            n = self.prim("I")
        if self.pos + n > len(self.d):
            raise ValueError("CDR sequence runs past the end of the buffer")
        b = self.d[self.pos : self.pos + n]
        self.pos += n
        return b

    def array(self, fmt: str, n: int) -> tuple:
        return tuple(self.prim(fmt) for _ in range(n))

    def header(self) -> Header:
        return Header(self.prim("i"), self.prim("I"), self.string())


def serialize_pointcloud2(msg: PointCloud2, big_endian: bool = False) -> bytes:
    w = CdrWriter(big_endian)
    w.header(msg.header)
    w.prim("I", msg.height)
    w.prim("I", msg.width)
    w.prim("I", len(msg.fields))
    for f in msg.fields:
        w.string(f.name)
        w.prim("I", f.offset)
        w.prim("B", f.datatype)
        w.prim("I", f.count)
    w.prim("?", msg.is_bigendian)
    w.prim("I", msg.point_step)
    w.prim("I", msg.row_step)
    w.octets(msg.data)
    w.prim("?", msg.is_dense)
    return bytes(w.buf)


def deserialize_pointcloud2(data: bytes) -> PointCloud2:
    r = CdrReader(data)
    h = r.header()
    height, width = r.prim("I"), r.prim("I")
    fields = [PointField(r.string(), r.prim("I"), r.prim("B"), r.prim("I")) for _ in range(r.prim("I"))]
    return PointCloud2(
        h, height, width, fields, bool(r.prim("?")), r.prim("I"), r.prim("I"), r.octets(), bool(r.prim("?"))
    )


def serialize_radarscan(msg: RadarScan, big_endian: bool = False) -> bytes:
    w = CdrWriter(big_endian)
    w.header(msg.header)
    w.prim("I", len(msg.returns))
    for x in msg.returns:
        w.array("f", (x.range, x.azimuth, x.elevation, x.doppler_velocity, x.amplitude))
    return bytes(w.buf)


def deserialize_radarscan(data: bytes) -> RadarScan:
    r = CdrReader(data)
    h = r.header()
    return RadarScan(h, [RadarReturn(*r.array("f", 5)) for _ in range(r.prim("I"))])


def serialize_radartracks(msg: RadarTracks, big_endian: bool = False) -> bytes:
    w = CdrWriter(big_endian)
    w.header(msg.header)
    w.prim("I", len(msg.tracks))
    for t in msg.tracks:
        w.octets(bytes(t.uuid).ljust(16, b"\0")[:16], with_len=False)  # unique_identifier_msgs/UUID: uint8[16]
        for vec in (t.position, t.velocity, t.acceleration, t.size):  # geometry_msgs Point/Vector3: 3 x float64
            w.array("d", vec)
        w.prim("H", t.classification)
        for cov in (t.position_covariance, t.velocity_covariance, t.acceleration_covariance, t.size_covariance):
            w.array("f", cov)
    return bytes(w.buf)


def deserialize_radartracks(data: bytes) -> RadarTracks:
    r = CdrReader(data)
    h = r.header()
    out = []
    for _ in range(r.prim("I")):
        u = r.octets(16)
        vecs = [r.array("d", 3) for _ in range(4)]
        cls = r.prim("H")
        covs = [r.array("f", 6) for _ in range(4)]
        out.append(RadarTrack(u, *vecs, cls, *covs))
    return RadarTracks(h, out)


# --------------------------------------------------------------------------
# sensor_msgs/Image: a range-Doppler picture; vision_msgs/Detection3DArray: named objects
# --------------------------------------------------------------------------


@dataclass
class Image:
    """sensor_msgs/Image (fields in .msg order). ``32FC1``: one float per pixel."""

    header: Header = field(default_factory=Header)
    height: int = 0
    width: int = 0
    encoding: str = "32FC1"
    is_bigendian: int = 0
    step: int = 0
    data: bytes = b""

    def to_array(self) -> np.ndarray:
        """``(height, width)`` floats."""
        if self.encoding != "32FC1":
            raise ValueError(f"only 32FC1 images hold a range-Doppler picture, not {self.encoding!r}")
        if self.step < 4 * self.width or len(self.data) < self.height * self.step:
            raise ValueError("Image data is shorter than its height and width say")
        rows = np.frombuffer(self.data, np.uint8)[: self.height * self.step].reshape(self.height, self.step)
        kind = ">f4" if self.is_bigendian else "<f4"
        return np.ascontiguousarray(rows[:, : 4 * self.width]).view(kind).astype(np.float32)


def array_to_image(a, header: Header | None = None) -> Image:
    """A 2-D array (say speed rows by range columns, in dB) as a ``32FC1`` image."""
    a = np.ascontiguousarray(a, "<f4")
    if a.ndim != 2:
        raise ValueError(f"an image has two dimensions, got {a.ndim}")
    return Image(header or Header(), a.shape[0], a.shape[1], "32FC1", 0, 4 * a.shape[1], a.tobytes())


@dataclass
class NamedObject:
    """One vision_msgs/Detection3D: what it is, how sure, where. Position and size in ROS axes (x forward, y left)."""

    scores: dict = field(default_factory=dict)
    position: tuple = (0.0, 0.0, 0.0)
    size: tuple = (0.0, 0.0, 0.0)
    id: str = ""

    @property
    def name(self) -> str:
        return max(self.scores, key=self.scores.get) if self.scores else ""


@dataclass
class Detection3DArray:
    """vision_msgs/Detection3DArray, the usual ROS 2 message for named objects (version 4: ``id`` in each detection)."""

    header: Header = field(default_factory=Header)
    detections: list = field(default_factory=list)


def named_object(scores: dict, x: float, y: float, z: float = 0.0, size=(0.0, 0.0, 0.0), id="") -> NamedObject:
    """From radarbench axes (x right, y forward; ``size`` along x, y, z) to ROS axes."""
    sx, sy, sz = (float(v) for v in size)
    scores = {str(k): float(v) for k, v in scores.items()}
    return NamedObject(scores, (float(y), -float(x), float(z)), (sy, sx, sz), str(id))


def serialize_image(msg: Image, big_endian: bool = False) -> bytes:
    w = CdrWriter(big_endian)
    w.header(msg.header)
    w.prim("I", msg.height)
    w.prim("I", msg.width)
    w.string(msg.encoding)
    w.prim("B", int(msg.is_bigendian))
    w.prim("I", msg.step)
    w.octets(msg.data)
    return bytes(w.buf)


def deserialize_image(data: bytes) -> Image:
    r = CdrReader(data)
    return Image(r.header(), r.prim("I"), r.prim("I"), r.string(), r.prim("B"), r.prim("I"), r.octets())


def serialize_detections(msg: Detection3DArray, big_endian: bool = False) -> bytes:
    w = CdrWriter(big_endian)
    w.header(msg.header)
    w.prim("I", len(msg.detections))
    for d in msg.detections:
        pose = (*d.position, 0.0, 0.0, 0.0, 1.0)  # no rotation
        w.header(msg.header)
        w.prim("I", len(d.scores))
        for name, score in sorted(d.scores.items(), key=lambda kv: -kv[1]):  # most likely first
            w.string(name)
            w.prim("d", score)
            w.array("d", pose)
            w.array("d", (0.0,) * 36)  # covariance: unknown
        w.array("d", pose)
        w.array("d", d.size)
        w.string(d.id)
    return bytes(w.buf)


def deserialize_detections(data: bytes) -> Detection3DArray:
    r = CdrReader(data)
    out = Detection3DArray(r.header())
    for _ in range(r.prim("I")):
        r.header()
        scores = {}
        for _ in range(r.prim("I")):
            name, scores_value = r.string(), r.prim("d")
            scores[name] = scores_value
            r.array("d", 7 + 36)
        pose, size = r.array("d", 7), r.array("d", 3)
        out.detections.append(NamedObject(scores, pose[:3], size, r.string()))
    return out


SERIALIZERS = {
    "sensor_msgs/msg/Image": (serialize_image, deserialize_image),
    "vision_msgs/msg/Detection3DArray": (serialize_detections, deserialize_detections),
    "sensor_msgs/msg/PointCloud2": (serialize_pointcloud2, deserialize_pointcloud2),
    "radar_msgs/msg/RadarScan": (serialize_radarscan, deserialize_radarscan),
    "radar_msgs/msg/RadarTracks": (serialize_radartracks, deserialize_radartracks),
}


# --------------------------------------------------------------------------
# rosbag2 (sqlite3 storage)
# --------------------------------------------------------------------------


def _db3_files(path) -> list[Path]:
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.db3"))
        if not files:
            raise FileNotFoundError(f"no .db3 or .mcap files in {p}")
        return files
    return [p]


def write_rosbag2(path, messages: Sequence[tuple], qos: str = "") -> Path:
    """Write ``(topic, type, timestamp_ns, msg_object)`` tuples to a sqlite3 rosbag2 ``.db3``
    (schema of rosbag2_storage_sqlite3; for tests and for exporting to ROS 2 tools)."""
    path = Path(path)
    con = sqlite3.connect(path)
    try:
        con.execute("CREATE TABLE schema(schema_version INTEGER PRIMARY KEY, ros_distro TEXT NOT NULL)")
        con.execute("INSERT INTO schema VALUES (3, 'humble')")
        con.execute(
            "CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL, "
            "serialization_format TEXT NOT NULL, offered_qos_profiles TEXT NOT NULL)"
        )
        con.execute(
            "CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER NOT NULL, "
            "timestamp INTEGER NOT NULL, data BLOB NOT NULL)"
        )
        topic_ids: dict = {}
        for topic, typ, ts, msg in messages:
            if topic not in topic_ids:
                topic_ids[topic] = len(topic_ids) + 1
                con.execute("INSERT INTO topics VALUES (?, ?, ?, 'cdr', ?)", (topic_ids[topic], topic, typ, qos))
            data = msg if isinstance(msg, (bytes, bytearray)) else SERIALIZERS[typ][0](msg)
            con.execute(
                "INSERT INTO messages(topic_id, timestamp, data) VALUES (?, ?, ?)",
                (topic_ids[topic], int(ts), sqlite3.Binary(bytes(data))),
            )
        con.commit()
    finally:
        con.close()
    return path


def list_rosbag2_topics(path) -> list[tuple[str, str, int]]:
    """``[(topic, type, n_messages), ...]`` of a sqlite3 rosbag2."""
    out = {}
    for f in _db3_files(path):
        con = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
        try:
            for name, typ, n in con.execute(
                "SELECT t.name, t.type, COUNT(m.id) FROM topics t LEFT JOIN messages m "
                "ON m.topic_id = t.id GROUP BY t.id"
            ):
                prev = out.get(name, (typ, 0))
                out[name] = (typ, prev[1] + n)
        finally:
            con.close()
    return sorted((k, v[0], v[1]) for k, v in out.items())


def read_rosbag2(path, topics: Sequence[str] | None = None, decode: bool = True) -> Iterator[tuple]:
    """Yield ``(topic, type, timestamp_ns, msg)`` in time order from a sqlite3 rosbag2
    (a ``.db3`` file or a bag directory). Messages of the three supported types are
    decoded (``decode=True``); others are yielded as raw CDR bytes."""
    for f in _db3_files(path):
        con = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
        try:
            tmap = {
                tid: (name, typ, fmt)
                for tid, name, typ, fmt in con.execute("SELECT id, name, type, serialization_format FROM topics")
            }
            for tid, ts, data in con.execute("SELECT topic_id, timestamp, data FROM messages ORDER BY timestamp, id"):
                name, typ, fmt = tmap[tid]
                if topics is not None and name not in topics:
                    continue
                msg = bytes(data)
                if decode and typ in SERIALIZERS and fmt == "cdr":
                    msg = SERIALIZERS[typ][1](msg)
                yield name, typ, int(ts), msg
        finally:
            con.close()


MCAP_MAGIC = b"\x89MCAP0\r\n"


def _mcap_str(b: bytes, o: int):
    n = struct.unpack_from("<I", b, o)[0]
    return b[o + 4 : o + 4 + n].decode("utf-8"), o + 4 + n


def _mcap_records(buf: bytes, start: int, end: int):
    o = start
    while o + 9 <= end:
        op, n = struct.unpack_from("<BQ", buf, o)
        if o + 9 + n > end:
            raise ValueError("MCAP record runs past the end of the file (truncated?)")
        yield op, buf[o + 9 : o + 9 + n]
        o += 9 + n


def _mcap_decompress(kind: str, data: bytes, size: int) -> bytes:
    if kind == "":
        return data
    if kind == "zstd":
        try:
            import zstandard  # optional
        except ImportError as e:
            raise ImportError("MCAP chunk is zstd-compressed: pip install zstandard") from e
        return zstandard.ZstdDecompressor().decompress(data, max_output_size=size)
    if kind == "lz4":
        try:
            import lz4.frame  # optional
        except ImportError as e:
            raise ImportError("MCAP chunk is lz4-compressed: pip install lz4") from e
        return lz4.frame.decompress(data)
    raise ValueError(f"unknown MCAP chunk compression {kind!r}")


def read_mcap(path, topics: Sequence[str] | None = None, decode: bool = True) -> Iterator[tuple]:
    """Yield ``(topic, type, log_time_ns, msg)`` from a ROS 2 MCAP file, in file order
    (rosbag2 writes messages in time order)."""
    buf = Path(path).read_bytes()
    if not buf.startswith(MCAP_MAGIC):
        raise ValueError(f"{Path(path).name}: not an MCAP file (bad magic)")
    schemas: dict = {}
    channels: dict = {}

    def walk(b, start, end):
        for op, c in _mcap_records(b, start, end):
            if op == 0x03:  # Schema: id u16, name, encoding, data (u32 len)
                sid = struct.unpack_from("<H", c, 0)[0]
                name, o = _mcap_str(c, 2)
                schemas[sid] = name
            elif op == 0x04:  # Channel: id u16, schema_id u16, topic, message_encoding, metadata
                cid, sid = struct.unpack_from("<HH", c, 0)
                topic, o = _mcap_str(c, 4)
                enc, o = _mcap_str(c, o)
                channels[cid] = (topic, schemas.get(sid, ""), enc)
            elif op == 0x05:  # Message: channel u16, sequence u32, log_time u64, publish_time u64, data
                cid, _seq, log_t, _pub = struct.unpack_from("<HIQQ", c, 0)
                if cid not in channels:
                    raise ValueError(f"MCAP message on unknown channel {cid}")
                topic, typ, enc = channels[cid]
                if topics is not None and topic not in topics:
                    continue
                msg = bytes(c[22:])
                if decode and enc == "cdr" and typ in SERIALIZERS:
                    msg = SERIALIZERS[typ][1](msg)
                yield topic, typ, int(log_t), msg
            elif op == 0x06:  # Chunk: start u64, end u64, usize u64, crc u32, compression, records (u64 len)
                _s, _e, usize, _crc = struct.unpack_from("<QQQI", c, 0)
                comp, o = _mcap_str(c, 28)
                n = struct.unpack_from("<Q", c, o)[0]
                inner = _mcap_decompress(comp, bytes(c[o + 8 : o + 8 + n]), usize)
                yield from walk(inner, 0, len(inner))
            elif op == 0x0F:  # Data End: summary section follows (duplicates schemas/channels only)
                return

    yield from walk(buf, len(MCAP_MAGIC), len(buf) - len(MCAP_MAGIC))


def write_mcap(path, messages: Sequence[tuple], chunked: bool = True) -> Path:
    """Write ``(topic, type, timestamp_ns, msg)`` tuples as a minimal ROS 2 MCAP file
    (profile 'ros2', uncompressed chunk). For tests and export."""

    def s_(x: str) -> bytes:
        b = x.encode("utf-8")
        return struct.pack("<I", len(b)) + b

    def rec(op, content):
        return struct.pack("<BQ", op, len(content)) + content

    body = b""
    schema_ids: dict = {}
    chan_ids: dict = {}
    t0 = t1 = 0
    for topic, typ, ts, msg in messages:
        if typ not in schema_ids:
            schema_ids[typ] = len(schema_ids) + 1
            body += rec(0x03, struct.pack("<H", schema_ids[typ]) + s_(typ) + s_("ros2msg") + struct.pack("<I", 0))
        if topic not in chan_ids:
            chan_ids[topic] = len(chan_ids) + 1
            body += rec(
                0x04,
                struct.pack("<HH", chan_ids[topic], schema_ids[typ]) + s_(topic) + s_("cdr") + struct.pack("<I", 0),
            )
        data = msg if isinstance(msg, (bytes, bytearray)) else SERIALIZERS[typ][0](msg)
        body += rec(0x05, struct.pack("<HIQQ", chan_ids[topic], 0, int(ts), int(ts)) + bytes(data))
        t0 = min(t0 or ts, ts)
        t1 = max(t1, ts)
    out = MCAP_MAGIC + rec(0x01, s_("ros2") + s_("radarbench"))
    if chunked:
        out += rec(0x06, struct.pack("<QQQI", t0, t1, len(body), 0) + s_("") + struct.pack("<Q", len(body)) + body)
    else:
        out += body
    out += rec(0x0F, struct.pack("<I", 0)) + rec(0x02, struct.pack("<QQI", 0, 0, 0)) + MCAP_MAGIC
    Path(path).write_bytes(out)
    return Path(path)


def read_bag(path, topics: Sequence[str] | None = None, decode: bool = True) -> Iterator[tuple]:
    """Read a ROS 2 bag of either storage: ``.mcap`` file, ``.db3`` file, or a bag directory."""
    p = Path(path)
    if p.is_dir():
        mc = sorted(p.glob("*.mcap"))
        if mc and not list(p.glob("*.db3")):
            for f in mc:
                yield from read_mcap(f, topics, decode)
            return
    if p.suffix.lower() == ".mcap":
        yield from read_mcap(p, topics, decode)
    else:
        yield from read_rosbag2(p, topics, decode)


@register_device
class Rosbag2Radar(Adapter):
    name = "rosbag2"
    description = "ROS 2 bag (.db3 sqlite3 or .mcap): PointCloud2, radar_msgs RadarScan / RadarTracks"
    kind = "points"
    file_patterns = ("*.db3", "*.mcap")
    vendor_docs = (
        "https://github.com/ros2/common_interfaces/blob/rolling/sensor_msgs/msg/PointCloud2.msg",
        "https://github.com/ros2/common_interfaces/blob/rolling/sensor_msgs/msg/PointField.msg",
        "https://github.com/ros-perception/radar_msgs/tree/ros2/msg",
        "https://www.ros.org/reps/rep-0103.html",
        "https://github.com/ros2/rosbag2/tree/rolling/rosbag2_storage_sqlite3",
        "https://www.omg.org/spec/DDS-XTypes/1.3/",
        "https://mcap.dev/spec",
    )
    hardware_verified = False

    def open(
        self, path, topics: Sequence[str] | None = None, frame: str = "ros", doppler_sign: int = 1
    ) -> Iterator[Frame]:
        """One Frame per supported message: PointCloud2/RadarScan -> points, RadarTracks -> tracks.

        ``frame``: axes of PointCloud2 data ('ros' REP-103 or 'radarbench')."""
        k = 0
        for topic, typ, ts, msg in read_bag(path, topics):
            meta = {
                "frame_number": k,
                "device_convention": ROS_CONVENTION,
                "topic": topic,
                "type": typ,
                "bag_timestamp_ns": ts,
            }
            if isinstance(msg, PointCloud2):
                pc, extras = pointcloud2_to_pointcloud(msg, frame, doppler_sign, frame_number=k)
                meta.update(frame_id=msg.header.frame_id, point_extras=extras)
                sf = snr_field_used(msg)
                if sf not in ("snr", "snr_db"):  # contract v3: absent only when the field is an SNR (dB,
                    meta["snr_db_is"] = sf or "none (zeros)"  # as radarbench's own pointcloud_to_pointcloud2 writes)
                fr = Frame(t=msg.header.t, points=pc, meta=meta)
            elif isinstance(msg, RadarScan):
                meta.update(frame_id=msg.header.frame_id, snr_db_is="amplitude_dB")
                fr = Frame(t=msg.header.t, points=radarscan_to_pointcloud(msg, doppler_sign, k), meta=meta)
            elif isinstance(msg, RadarTracks):
                meta["frame_id"] = msg.header.frame_id
                fr = Frame(t=msg.header.t, tracks=radartracks_to_tracks(msg), meta=meta)
            else:
                continue
            k += 1
            yield fr
