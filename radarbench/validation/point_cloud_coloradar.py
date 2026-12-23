r"""Raw samples to 3-D points on ColoRadar: beside a lidar, the rig's own motion, and the TI board's own points.

Docs: docs/validation.md, section 17. Split: ``tests/point_cloud_coloradar_split.json``; bar:
``tests/point_cloud_coloradar_bar.json``.

ColoRadar (Kramer et al., IJRR 2022, https://arpg.colorado.edu/coloradar/, Apache-2.0) is a rig carried by hand
through buildings and outdoors. This module uses four of its streams: the raw samples of a TI AWR1843, the points
that the *board itself* computed from the same frames, a 64-beam lidar, and the rig's pose.

Axes
----
Everything here is in RadarBench's radar axes: x to the right, y along boresight, z up. ColoRadar's radar axes are x
forward, y left, z up, so ``(x, y, z) = (-y_c, x_c, z_c)``.

What was learnt about the files, on the two tuning recordings only (docs/validation.md, section 17, has the evidence)
---------------------------------------------------------------------------------------------------------------------
* A frame is ``int16`` I, Q, shape (transmitter slot, receiver, loop, sample). Slot 0 and slot 1 make the horizontal
  row of eight virtual antennas; slot 2 is the raised transmitter.
* Range grows with FFT frequency, as RadarBench expects, but the phase from chirp to chirp turns *backwards* (an
  approaching object gives a positive Doppler frequency). :meth:`Recording.raw` therefore hands the chirps over in
  reverse order and :func:`waveform` says so (``chirps_reversed=True``, see :class:`radarbench.FMCW`).
* The board's points for the frame stored at time t are in the cloud stamped about 0.2 s later (:data:`BOARD_LAG`).
* The lidar and the Doppler speeds, two separate truths, both say that the radar looks about 7.5 deg to the right of and
  9 deg below what ``base_to_single_chip.txt`` says, and that the samples were taken 0.11 s after their time stamp
  (:data:`ALIGNMENT`). A constant error of the radar's own angles would look the same, so the absolute zero of azimuth and
  elevation is **not** tested here; everything relative to it is.
"""
from __future__ import annotations

import json
import math
import os
import zipfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

C = 299792458.0
#: ``calib/single_chip/waveform_cfg.txt`` and ``antenna_cfg.txt`` of the dataset.
CHIRP = {"start_hz": 77.0e9, "slope": 100e12, "adc_start_s": 7e-6, "ramp_end_s": 20e-6, "idle_s": 110e-6,
         "sample_rate": 10.666e6, "samples": 128, "loops": 128, "rx": 4, "tx": 3, "design_hz": 76.8e9}
BOARD_LAG = 2           # board cloud = the one nearest in time to the samples' stamp, plus this many frames
SPLIT_FILE = "tests/point_cloud_coloradar_split.json"


@dataclass(frozen=True)
class Alignment:
    """Truth alignment: seconds from an ADC stamp to the measurement, and the rotation (degrees, about ColoRadar's
    z, y, x radar axes, in that order) from the measured radar axes to those of ``base_to_single_chip.txt``."""

    delay_s: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0


LEVEL_DEG = 9.0         # elevation, in the radar's axes, of a level direction straight ahead (= the pitch below)
ALIGNMENT = Alignment(0.11, -7.5, 9.0, 0.0)


def waveform(reverse: bool = True):
    """The recordings' :class:`~radarbench.TDMMIMO` waveform, for the raw layout of :meth:`Recording.raw`.

    The sampled part of the ramp starts ``adc_start`` after the ramp does, so the first sampled frequency is
    77 GHz + 100 MHz/us x 7 us = 77.7 GHz. Antennas are spaced half a wavelength at 76.8 GHz (1.95 mm).
    """
    from ..waveforms import FMCW, TDMMIMO

    c = CHIRP
    d = C / c["design_hz"] / 2
    ramp = c["ramp_end_s"] - c["adc_start_s"]
    base = FMCW(fc=c["start_hz"] + c["slope"] * c["adc_start_s"], bandwidth=c["slope"] * ramp, chirp_duration=ramp,
                sample_rate=c["sample_rate"], n_samples=c["samples"], n_chirps=c["tx"] * c["loops"], n_rx=c["rx"],
                idle_time=c["idle_s"] + c["adc_start_s"], rx_positions=tuple((i * d, 0.0) for i in range(4)),
                chirps_reversed=reverse)
    tx = ((0.0, 0.0), (4 * d, 0.0), (2 * d, -d))
    return TDMMIMO(base=base, tx_positions=tx[::-1] if reverse else tx)


def split(path=None) -> dict:
    """The committed split and frame rule."""
    p = Path(path) if path else Path(__file__).resolve().parents[2] / SPLIT_FILE
    return json.loads(p.read_text(encoding="utf-8"))


def find(seq: str, root=None) -> Path | None:
    """``<root>/coloradar/<seq>.zip`` (root defaults to ``RADARBENCH_DATA_DIR``), or None."""
    root = root or os.environ.get("RADARBENCH_DATA_DIR")
    p = Path(root) / "coloradar" / f"{seq}.zip" if root else None
    return p if p is not None and p.is_file() else None


def _to_radarbench(p):
    p = np.asarray(p, float)
    return np.column_stack([-p[:, 1], p[:, 0], p[:, 2]])


def chosen_frames(adc_t, pose_t, rule: dict) -> list[tuple[int, int]]:
    """``(block, ADC frame)`` by the committed rule: evenly spaced blocks, from time stamps alone."""
    m, nb, nf = rule["pose_margin_s"], rule["blocks"], rule["frames_per_block"]
    ok = np.flatnonzero((adc_t >= pose_t[0] + m) & (adc_t <= pose_t[-1] - m))
    n = len(ok)
    return [(b, int(ok[0] + math.floor(b * (n - nf) / (nb - 1) + 0.5) + j)) for b in range(nb) for j in range(nf)]


class Recording:
    """One sequence, read straight from its zip (the dataset's own file, or a cut-down copy with the same names)."""

    def __init__(self, path, calib=None, alignment: Alignment = ALIGNMENT, rule: dict | None = None):
        self.path = Path(path)
        self.seq = self.path.stem
        self._zip = zipfile.ZipFile(self.path)
        self._names = set(self._zip.namelist())
        self.calib = Path(calib) if calib else self.path.parent / "calib"
        self.alignment = alignment
        self.adc_t = self._times("single_chip/adc_samples")
        self.board_t = self._times("single_chip/pointclouds")
        self.lidar_t = self._times("lidar")
        self.pose_t = self._times("groundtruth")
        self.frames = chosen_frames(self.adc_t, self.pose_t, rule or split()["frames"])

    # ---- files
    def _read(self, name: str) -> bytes:
        return self._zip.read(f"{self.seq}/{name}")

    def _times(self, folder):
        return np.array([float(v) for v in self._read(f"{folder}/timestamps.txt").split()])

    def _transform(self, name):
        from scipy.spatial.transform import Rotation

        v = (self.calib / "transforms" / f"base_to_{name}.txt").read_text().split()
        v = np.array(v, float)
        return v[:3], Rotation.from_quat(v[3:7])

    @cached_property
    def radar_mount(self):
        """``(position, rotation)`` of the radar on the rig, with the alignment's correction."""
        from scipy.spatial.transform import Rotation

        t, r = self._transform("single_chip")
        a = self.alignment
        return t, r * Rotation.from_euler("zyx", [a.yaw_deg, a.pitch_deg, a.roll_deg], degrees=True)

    @cached_property
    def lidar_mount(self):
        return self._transform("lidar")

    def raw(self, k: int) -> np.ndarray:
        """ADC frame k as RadarBench's (receiver, chirp, sample), chirps in reverse (see the module's notes)."""
        c = CHIRP
        v = np.frombuffer(self._read(f"single_chip/adc_samples/data/frame_{k}.bin"), "<i2")
        want = 2 * c["tx"] * c["rx"] * c["loops"] * c["samples"]
        if v.size != want:
            raise ValueError(f"frame {k} has {v.size} numbers, expected {want}")
        x = (v[0::2] + 1j * v[1::2]).reshape(c["tx"], c["rx"], c["loops"], c["samples"])
        return x.transpose(1, 2, 0, 3).reshape(c["rx"], -1, c["samples"])[:, ::-1]

    def board_index(self, k: int, lag: int = BOARD_LAG) -> int:
        return int(np.argmin(np.abs(self.board_t - self.adc_t[k]))) + lag

    def board(self, k: int, lag: int = BOARD_LAG) -> np.ndarray | None:
        """The board's own points for ADC frame k: rows (range, radial velocity, x, y, z, intensity)."""
        name = f"single_chip/pointclouds/data/radar_pointcloud_{self.board_index(k, lag)}.bin"
        if f"{self.seq}/{name}" not in self._names:
            return None
        p = np.frombuffer(self._read(name), "<f4").reshape(-1, 5).astype(float)
        xyz = _to_radarbench(p[:, :3])
        return np.column_stack([np.linalg.norm(xyz, axis=1), p[:, 4], xyz, p[:, 3]])

    # ---- truth
    @cached_property
    def _poses(self):
        from scipy.spatial.transform import Rotation, Slerp

        g = np.array(self._read("groundtruth/groundtruth_poses.txt").split(), float).reshape(-1, 7)
        t = self.pose_t
        ok = np.r_[True, np.diff(t) > 1e-4]
        return t[ok], g[ok, :3], Slerp(t[ok], Rotation.from_quat(g[ok, 3:]))

    def pose(self, t: float):
        """``(position, rotation)`` of the rig in the world at time t, interpolated."""
        pt, p, s = self._poses
        t = float(np.clip(t, pt[0], pt[-1]))
        return np.array([np.interp(t, pt, p[:, j]) for j in range(3)]), s(t)

    def radar_time(self, k: int) -> float:
        return float(self.adc_t[k] + self.alignment.delay_s)

    def radar_velocity(self, k: int, half_step: float = 0.1) -> np.ndarray:
        """The radar's own velocity (m/s, radar axes) from the poses, lever arm included.

        ``v_radar = R_mount^T (R_rig^T dp/dt + w x lever)``, differences over ``2 half_step``.
        """
        t, (lo, hi) = self.radar_time(k), self._poses[0][[0, -1]]
        a, b = max(t - half_step, lo), min(t + half_step, hi)
        (pa, ra), (pb, rb), (_, r) = self.pose(a), self.pose(b), self.pose(t)
        w = (ra.inv() * rb).as_rotvec() / (b - a)
        arm, mount = self.radar_mount
        v = mount.inv().apply(r.inv().apply((pb - pa) / (b - a)) + np.cross(w, arm))
        return _to_radarbench(v[None])[0]

    def scan_world(self, i: int) -> np.ndarray:
        """Lidar scan i in world axes (0.6 to 30 m from the lidar; nearer returns are the rig and its carrier)."""
        p = np.frombuffer(self._read(f"lidar/pointclouds/lidar_pointcloud_{i}.bin"), "<f4").reshape(-1, 4)[:, :3]
        r = np.linalg.norm(p, axis=1)
        p = p[(r > 0.6) & (r < 30.0)].astype(float)
        arm, mount = self.lidar_mount
        pos, rot = self.pose(self.lidar_t[i])
        return rot.apply(mount.apply(p) + arm) + pos

    def scan_index(self, k: int) -> int:
        """The lidar scan nearest in time to the *stamp* of ADC frame k (the committed rule)."""
        return int(np.argmin(np.abs(self.lidar_t - self.adc_t[k])))

    def to_radar(self, world: np.ndarray, k: int) -> np.ndarray:
        """World points in the radar's axes at the time of ADC frame k."""
        pos, rot = self.pose(self.radar_time(k))
        arm, mount = self.radar_mount
        return _to_radarbench(mount.inv().apply(rot.inv().apply(world - pos) - arm))

    @cached_property
    def surface_map(self) -> np.ndarray:
        """All the chosen lidar scans in world axes, one point per 5 cm cube."""
        out = []
        for i in sorted({self.scan_index(k) for _, k in self.frames}):
            p = self.scan_world(i)
            out.append(p[np.unique(np.floor(p / 0.05).astype(np.int64), axis=0, return_index=True)[1]])
        p = np.concatenate(out)
        return p[np.unique(np.floor(p / 0.05).astype(np.int64), axis=0, return_index=True)[1]]


# -------------------------------------------------------------------------------------------------- chains

def rows(cloud, quality=None) -> np.ndarray:
    """A :class:`~radarbench.PointCloud` as rows (range, radial velocity, x, y, z, quality or SNR)."""
    return np.column_stack([cloud.range, cloud.velocity, cloud.x, cloud.y, cloud.z,
                            cloud.snr_db if quality is None else quality])


SWEEP_FROM_DB = 25.0


def chains(wf=None) -> dict:
    """``{name: raw -> rows}``: the candidate (its last column is the quality Q; it is run with a low limit so that the
    limit can be applied, or swept, afterwards) and the TI-style chain with the board's settings, without its
    160-point limit."""
    from dataclasses import replace

    from ..points3d import ONE_LIMIT, points_3d
    from ..pointcloud import PointCloud
    from ..ti_style import COLORADAR_BOARD, ti_style_points

    wf = wf or waveform()
    low = replace(ONE_LIMIT, min_quality_db=SWEEP_FROM_DB)
    free = replace(COLORADAR_BOARD, max_points=None)

    def candidate(raw):
        r = points_3d(raw, wf, low)
        return rows(r.cloud, r.quality_db)

    return {"radarbench": candidate,
            "ti_style": lambda raw: rows(PointCloud.from_detections(ti_style_points(raw, wf, free).detections))}


# ------------------------------------------------------------------------------------------ scoring one frame

RANGE = (1.0, 12.0)                      # m, the ranges scored
GATE = np.array([0.20, 3.0, 6.0])        # m, deg azimuth, deg elevation: "a lidar surface is there"
LIDAR_FOV_DEG = 15.0                     # the lidar sees +-16.6 deg; points outside have no single-scan truth
CLAIM_EL = (12.0, 45.0)                  # deg from level: "this point claims a height"
CLAIM_AZ = (15.0, 60.0)                  # deg from boresight: "this point claims a side"
V_OK = 0.10                              # m/s
COLUMNS = ("rec", "block", "frame", "r", "az", "el", "q", "in_fov", "support", "support_chance", "ev", "ev_chance",
           "claim_el", "el_map", "el_map_mirror", "el_map_level", "el_v", "el_v_mirror",
           "claim_az", "az_scan", "az_scan_mirror", "az_v", "az_v_mirror", "los", "los_chance", "cell")
_I = {c: i for i, c in enumerate(COLUMNS)}


def cut_copy(source, folder, rule: dict | None = None) -> Path:
    """Write the chosen frames of a downloaded sequence (4 to 18 GB) to ``<folder>/<seq>.zip`` (about 150 MB). ``source`` is
    the dataset's own zip; the copy has the same file names, so :class:`Recording` reads either."""
    rec = Recording(source, calib=Path(source).parent, rule=rule)
    keep = {f"single_chip/adc_samples/data/frame_{k}.bin" for _, k in rec.frames}
    keep |= {f"single_chip/pointclouds/data/radar_pointcloud_{rec.board_index(k, lag)}.bin"
             for _, k in rec.frames for lag in range(5)}
    keep |= {f"lidar/pointclouds/lidar_pointcloud_{rec.scan_index(k)}.bin" for _, k in rec.frames}
    keep |= {n[len(rec.seq) + 1:] for n in rec._names if n.endswith(".txt") and "cascade" not in n}
    out = Path(folder) / f"{rec.seq}.zip"
    if out.resolve() == Path(source).resolve():
        raise ValueError("the copy would overwrite the original")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(keep):
            if f"{rec.seq}/{name}" in rec._names:
                z.writestr(f"{rec.seq}/{name}", rec._read(name))
    return out


def polar(p: np.ndarray) -> np.ndarray:
    """(x right, y ahead, z up) -> (range m, azimuth deg, elevation deg)."""
    p = np.atleast_2d(p)
    r = np.linalg.norm(p, axis=1)
    return np.column_stack([r, np.degrees(np.arctan2(p[:, 0], p[:, 1])),
                            np.degrees(np.arcsin(np.clip(p[:, 2] / np.maximum(r, 1e-9), -1, 1)))])


def direction(az_deg, el_deg) -> np.ndarray:
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.column_stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def _tree(points):
    from scipy.spatial import cKDTree

    return cKDTree(points / GATE)


def surface_near(tree, q) -> np.ndarray:
    """For polar points q: is there a surface within :data:`GATE` in range, azimuth **and** elevation?"""
    if not len(q):
        return np.zeros(0, bool)
    return np.isfinite(tree.query(q / GATE, p=np.inf, distance_upper_bound=1.0)[0])


def _line_of_sight(polar_scan, q):
    """Radar range minus the lidar's range in the same direction (within 1.5 deg, 2 deg), where the lidar sees one surface
    there (at least 4 returns, 80 % of them within 0.4 m); NaN elsewhere."""
    from scipy.spatial import cKDTree

    out = np.full(len(q), np.nan)
    if not len(q):
        return out
    w = np.array([1.5, 2.0])
    for j, ix in enumerate(cKDTree(polar_scan[:, 1:] / w).query_ball_point(q[:, 1:] / w, 1.0, p=np.inf)):
        if len(ix) >= 4:
            r = np.sort(polar_scan[ix, 0])
            if r[int(0.9 * len(r))] - r[int(0.1 * len(r))] <= 0.4:
                out[j] = q[j, 0] - np.median(r)
    return out


@dataclass
class FrameTruth:
    """Lidar scan and map (polar, radar axes), the radar's velocity, and the same of the frame used for chance."""

    scan: np.ndarray
    scan_tree: object
    map_tree: object
    velocity: np.ndarray
    lidar_elevation: object  # function: radar-axes xyz -> elevation in the lidar's axes


def frame_truth(rec: Recording, k: int) -> FrameTruth:
    def cut(world):
        p = rec.to_radar(world, k)
        return polar(p[(p[:, 1] > 0) & (np.linalg.norm(p, axis=1) < RANGE[1] + 2)])

    scan = cut(rec.scan_world(rec.scan_index(k)))
    m = cut(rec.surface_map)
    m = m[np.unique(np.floor(m / [0.1, 1.5, 2.0]).astype(int), axis=0, return_index=True)[1]]
    arm, mount = rec.radar_mount
    arm_l, mount_l = rec.lidar_mount

    def lidar_elevation(xyz):
        p = mount_l.inv().apply(mount.apply(np.column_stack([xyz[:, 1], -xyz[:, 0], xyz[:, 2]])) + arm - arm_l)
        return polar(np.column_stack([-p[:, 1], p[:, 0], p[:, 2]]))[:, 2]

    return FrameTruth(scan, _tree(scan), _tree(m), rec.radar_velocity(k), lidar_elevation)


def score_points(x: np.ndarray, truth: FrameTruth, other: FrameTruth, rec: int, block: int, frame: int) -> np.ndarray:
    """One row of :data:`COLUMNS` per point of ``x`` inside :data:`RANGE`. ``other`` is the truth of a frame a third of the
    recording away: what the same points would score by luck."""
    x = x[(x[:, 0] >= RANGE[0]) & (x[:, 0] < RANGE[1])]
    n = len(x)
    out = np.full((n, len(COLUMNS)), np.nan)
    if not n:
        return out
    q = polar(x[:, 2:5])
    u = x[:, 2:5] / x[:, :1]

    def put(name, v):
        out[:, _I[name]] = v

    def doppler_ok(unit):
        return np.abs(x[:, 1] + unit @ truth.velocity) < V_OK

    for name, v in (("rec", rec), ("block", block), ("frame", frame), ("r", q[:, 0]), ("az", q[:, 1]), ("el", q[:, 2]),
                    ("q", x[:, 5])):
        put(name, v)
    fov = np.abs(truth.lidar_elevation(x[:, 2:5])) < LIDAR_FOV_DEG
    put("in_fov", fov)
    put("support", surface_near(truth.scan_tree, q))
    put("support_chance", surface_near(other.scan_tree, q))
    put("ev", x[:, 1] + u @ truth.velocity)
    put("ev_chance", x[:, 1] + u @ other.velocity)
    # height: is the surface where the point says, or where it would be mirrored about the level direction, or level?
    off = q[:, 2] - LEVEL_DEG
    put("claim_el", np.where((np.abs(off) >= CLAIM_EL[0]) & (np.abs(off) < CLAIM_EL[1]), np.sign(off), 0))
    mirror, level = q.copy(), q.copy()
    mirror[:, 2], level[:, 2] = 2 * LEVEL_DEG - q[:, 2], LEVEL_DEG
    for name, p in (("el_map", q), ("el_map_mirror", mirror), ("el_map_level", level)):
        put(name, surface_near(truth.map_tree, p))
    put("el_v", doppler_ok(u))
    put("el_v_mirror", doppler_ok(direction(mirror[:, 1], mirror[:, 2])))
    # side: the same with the azimuth mirrored about boresight
    put("claim_az", fov & (np.abs(q[:, 1]) >= CLAIM_AZ[0]) & (np.abs(q[:, 1]) < CLAIM_AZ[1]))
    side = q * [1, -1, 1]
    put("az_scan", surface_near(truth.scan_tree, q))
    put("az_scan_mirror", surface_near(truth.scan_tree, side))
    put("az_v", doppler_ok(u))
    put("az_v_mirror", doppler_ok(u * [-1, 1, 1]))
    los = np.full((n, 2), np.nan)
    los[fov, 0], los[fov, 1] = _line_of_sight(truth.scan, q[fov]), _line_of_sight(other.scan, q[fov])
    put("los", los[:, 0])
    put("los_chance", los[:, 1])
    c = np.floor(np.column_stack([q[:, 0] / 0.25, u[:, 0] * 8 + 8, u[:, 2] * 4 + 4])).astype(int)
    put("cell", c[:, 0] * 10000 + c[:, 1] * 100 + c[:, 2])
    return out


def collect(path, make=None, alignment: Alignment = ALIGNMENT, rec_index: int = 0, rule=None,
            every: int = 1) -> dict:
    """Run every chain on every chosen frame of one recording (or on every ``every``-th block) and score it.

    Returns ``{"seq", "frames", "points": {chain: rows of COLUMNS}, "board": agreement per frame}``. The chain
    ``"board"`` is the TI board's own cloud.
    """
    rec = Recording(path, alignment=alignment, rule=rule)
    make = make or chains()
    frames = [f for f in rec.frames if f[0] % every == 0]
    truths = [frame_truth(rec, k) for _, k in frames]
    points: dict = {"board": []}
    agree = []
    for i, (b, k) in enumerate(frames):
        raw = rec.raw(k)
        board = rec.board(k)
        clouds = {"board": np.zeros((0, 6)) if board is None else board, **{n: f(raw) for n, f in make.items()}}
        other = truths[(i + len(frames) // 3) % len(frames)]
        for n, x in clouds.items():
            points.setdefault(n, []).append(score_points(x, truths[i], other, rec_index, b, i))
        if "ti_style" in clouds and board is not None:
            old = rec.board(frames[(i + len(frames) // 3) % len(frames)][1])
            agree.append((rec_index, b, i, *board_agreement(board, clouds["ti_style"], old)))
    return {"seq": rec.seq, "rec": rec_index, "frames": [(b, i) for i, (b, _) in enumerate(frames)],
            "speed": [float(np.linalg.norm(t.velocity)) for t in truths],
            "points": {n: np.concatenate(v) for n, v in points.items()}, "board": np.array(agree, float)}


# --------------------------------------------------------------------- the board's list beside the TI-style chain

BOARD_BIN_M, BOARD_BIN_MPS, BOARD_POINTS = 0.125008, 0.03902, 160


def _bins(x, dr, dv, spacing):
    """Range bin, Doppler bin and (unrounded) angle-FFT bin of each point; ``spacing`` = antenna spacing in wavelengths."""
    return np.column_stack([np.round(x[:, 0] / dr), np.round(x[:, 1] / dv), 64 * spacing * x[:, 2] / x[:, 0]])


def _matched(a, b, angle_bins):
    if not len(a) or not len(b):
        return np.zeros(len(a), bool)
    d = np.abs(a[:, None] - b[None])
    d[..., 1] = np.minimum(d[..., 1], 128 - d[..., 1])
    d[..., 2] = np.minimum(d[..., 2], 64 - d[..., 2])
    return ((d[..., 0] < 0.5) & (d[..., 1] < 0.5) & (d[..., 2] <= angle_bins)).any(axis=1)


def board_agreement(board, ours, other) -> tuple:
    """``(board points, of them with our cell, with our cell and angle, by chance; our points, with the board's cell and
    angle; capped)``. The board turns bins into metres and m/s with its own constants (half a wavelength of antenna
    spacing, 77 GHz), so bins are compared, not metres; one angle bin of difference is allowed."""
    wf = waveform()
    dv = wf.velocity_axis(None)
    b = _bins(board, BOARD_BIN_M, BOARD_BIN_MPS, 0.5)
    o = _bins(ours[ours[:, 0] < 102.5 * BOARD_BIN_M], wf.range_axis(None)[1], dv[1] - dv[0],
              wf.element_spacing / wf.wavelength)
    c = _bins(other, BOARD_BIN_M, BOARD_BIN_MPS, 0.5) if other is not None else b[:0]
    return (len(b), _matched(b, o, 99).sum(), _matched(b, o, 1.5).sum(), _matched(b, c, 1.5).sum(), len(o),
            _matched(o, b, 1.5).sum(), len(b) >= BOARD_POINTS - 1)


def board_lag(rec: Recording, lags=range(5), step: int = 3) -> dict:
    """Share of the board's points beyond 1 m that sit on a Doppler peak of the raw frame, per lag in frames: near 1 at
    the lag where samples and points belong together, about 1/4 elsewhere."""
    from ..processing import doppler_process

    wf = waveform()
    va = wf.velocity_axis(None)
    out = {lag: [] for lag in lags}
    for _, k in rec.frames[::step]:
        rd = doppler_process(wf.range_compress(wf.to_virtual(rec.raw(k)), "blackman", None), "hann")
        s = np.sum(np.log2(np.maximum(np.abs(rd), 1e-300)), axis=0)
        peak = (s >= np.roll(s, 1, 0)) & (s >= np.roll(s, -1, 0))
        for lag in lags:
            b = rec.board(k, lag)
            if b is None:
                continue
            b = b[(b[:, 0] > 1) & (b[:, 0] < 15)]
            d = np.round(b[:, 1] / BOARD_BIN_MPS).astype(int) - int(round(va[0] / (va[1] - va[0])))
            out[lag].append(peak[d % len(va), np.round(b[:, 0] / BOARD_BIN_M).astype(int)])
    return {lag: float(np.mean(np.concatenate(v))) if v else float("nan") for lag, v in out.items()}


def fit_alignment(rec: Recording, start: Alignment = ALIGNMENT, step: int = 3) -> tuple[Alignment, float]:
    """Yaw and pitch of the mount from the **board's** points against the lidar (never from RadarBench's points):
    maximise the mean of ``exp(-d^2 / (2 (0.1 m)^2))``, d = distance to the nearest lidar return. Also the score."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    arm, mount = rec._transform("single_chip")
    items = []
    for _, k in rec.frames[::step]:
        b = rec.board(k)
        if b is None:
            continue
        b = b[(b[:, 0] > 1.2) & (b[:, 0] < 10)]
        pos, rot = rec.pose(rec.adc_t[k] + start.delay_s)
        items.append((np.column_stack([b[:, 3], -b[:, 2], b[:, 4]]), pos, rot,
                      cKDTree(rec.scan_world(rec.scan_index(k)))))

    def cost(p):
        m = mount * Rotation.from_euler("zyx", [p[0], p[1], start.roll_deg], degrees=True)
        d = np.concatenate([t.query(rot.apply(m.apply(x) + arm) + pos)[0] for x, pos, rot, t in items])
        return -float(np.mean(np.exp(-0.5 * (d / 0.1) ** 2)))

    z = np.array([start.yaw_deg, start.pitch_deg])
    o = minimize(cost, z, method="Nelder-Mead", options={"initial_simplex": np.array([z, z + [5, 0], z + [0, 5]]),
                                                        "maxiter": 60, "xatol": 0.05, "fatol": 1e-4})
    return Alignment(start.delay_s, float(o.x[0]), float(o.x[1]), start.roll_deg), -float(o.fun)


# ------------------------------------------------------------------------------------------------ statistics

N_BOOT = 1000


class Table:
    """The scored points of one chain over some recordings, grouped by block for the bootstrap."""

    def __init__(self, collected: list, chain: str, min_quality: float | None = None):
        p = np.concatenate([c["points"][chain] for c in collected])
        self.p = p if min_quality is None else p[p[:, _I["q"]] >= min_quality]
        self.blocks = [(c["rec"], b) for c in collected for b in sorted({b for b, _ in c["frames"]})]
        self.frames_per_block = np.array([sum(bb == b for bb, _ in c["frames"]) for c in collected
                                          for b in sorted({b for b, _ in c["frames"]})])
        index = {key: i for i, key in enumerate(self.blocks)}
        self.group = np.array([index[(int(a), int(b))] for a, b in self.p[:, :2]], int)
        self.rec = np.array([a for a, _ in self.blocks])

    def __getitem__(self, name):
        return self.p[:, _I[name]]

    def sums(self, values, mask=None):
        """Per block: sum of ``values`` over the points in ``mask``."""
        v = np.asarray(values, float)
        v = np.broadcast_to(v, len(self.p)) if v.ndim == 0 else v
        if mask is not None:
            v = np.where(mask, v, 0.0)
        return np.bincount(self.group, weights=np.nan_to_num(v), minlength=len(self.blocks))

    def cells(self):
        """Per block: number of distinct (frame, range 0.25 m, azimuth, elevation) cells holding a supported point."""
        ok = (self["support"] > 0) & (self["in_fov"] > 0)
        key = np.unique(np.column_stack([self.group[ok], self["frame"][ok], self["cell"][ok]]), axis=0)
        return np.bincount(key[:, 0].astype(int), minlength=len(self.blocks)).astype(float)


def draws(table: Table, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """How often each block is drawn, (n_boot, blocks): blocks are resampled with replacement within each recording."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, len(table.blocks)))
    for r in np.unique(table.rec):
        ix = np.flatnonzero(table.rec == r)
        out[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), n_boot)
    return out


def ratio(num, den, w) -> dict:
    """Pooled ``sum(num) / sum(den)`` with the 95 % block-bootstrap interval; ``num`` may be a difference."""
    with np.errstate(all="ignore"):
        b = (w @ num) / (w @ den)
        v = float(np.sum(num) / np.sum(den)) if np.sum(den) else float("nan")
    b = b[np.isfinite(b)]
    ci = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [float("nan")] * 2
    return {"value": v, "ci": ci}


def median_abs(table: Table, values, mask, w) -> dict:
    """Median of |values| over the points in ``mask``, with the block-bootstrap interval (weighted medians)."""
    ok = mask & np.isfinite(values)
    v, g = np.abs(values[ok]), table.group[ok]
    if not len(v):
        return {"value": float("nan"), "ci": [float("nan")] * 2}
    o = np.argsort(v)
    v, g = v[o], g[o]
    b = []
    for row in w:
        c = np.cumsum(row[g])
        if c[-1] > 0:
            b.append(v[np.searchsorted(c, 0.5 * c[-1])])
    return {"value": float(np.median(v)), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


BANDS_R = ((1.0, 4.0), (4.0, 8.0), (8.0, 12.0))
BANDS_EL = ((-90.0, -10.0), (-10.0, 10.0), (10.0, 90.0))  # degrees from level


def summary(t: Table, mask=None, n_boot: int = N_BOOT) -> dict:
    """Every score of one chain (bar items a, b and d) over the points in ``mask``: value, interval and chance."""
    w = draws(t, n_boot)
    m = np.ones(len(t.p), bool) if mask is None else mask
    fov = m & (t["in_fov"] > 0)
    n_fov, n_all = t.sums(1.0, fov), t.sums(1.0, m)
    frames = t.frames_per_block.astype(float)
    up, down = m & (t["claim_el"] > 0), m & (t["claim_el"] < 0)
    side = m & (t["claim_az"] > 0)
    los = fov & np.isfinite(t["los"])
    losc = fov & np.isfinite(t["los_chance"])
    near = los & (np.abs(t["los"]) < 0.4)
    vok, vch = np.abs(t["ev"]) < V_OK, np.abs(t["ev_chance"]) < V_OK

    def share(name, k):
        return ratio(t.sums(t[name], k), t.sums(1.0, k), w)

    def gain(a, b, k):
        return ratio(t.sums(t[a] - t[b], k), t.sums(1.0, k), w)

    out = {
        "frames": int(frames.sum()), "blocks": len(t.blocks), "points": int(n_all.sum()),
        "points_per_frame": ratio(n_all, frames, w), "in_lidar_view": ratio(n_fov, n_all, w),
        "support": {**share("support", fov), "chance": share("support_chance", fov)["value"]},
        "support_minus_chance": gain("support", "support_chance", fov),
        "unsupported_per_frame": ratio(n_fov - t.sums(t["support"], fov), frames, w),
        "supported_cells_per_frame": ratio(t.cells(), frames, w) if mask is None else None,
        "velocity_median_abs": {**median_abs(t, t["ev"], m, w), "chance": median_abs(t, t["ev_chance"], m, w[:2])["value"]},
        "velocity_signed_median": float(np.median(t["ev"][m])) if m.any() else float("nan"),
        "velocity_ok": {**ratio(t.sums(vok, m), n_all, w), "chance": ratio(t.sums(vch, m), n_all, w)["value"]},
        "velocity_ok_minus_chance": ratio(t.sums(vok.astype(float) - vch, m), n_all, w),
        "range_los": {"points": int(los.sum()), "within_0.2m": ratio(t.sums(np.abs(t["los"]) < 0.2, los), t.sums(1.0, los), w),
                      "chance": float(np.mean(np.abs(t["los_chance"][losc]) < 0.2)) if losc.any() else float("nan"),
                      "signed_median_m": float(np.median(t["los"][near])) if near.any() else float("nan"),
                      "median_abs_m": median_abs(t, t["los"], near, w)},
    }
    for name, k in (("height_up", up), ("height_down", down)):
        out[name] = {"points": int(k.sum()), "measured": share("el_map", k), "mirrored": share("el_map_mirror", k)["value"],
                     "level": share("el_map_level", k)["value"], "minus_mirrored": gain("el_map", "el_map_mirror", k),
                     "minus_level": gain("el_map", "el_map_level", k), "speed_ok": share("el_v", k),
                     "speed_ok_minus_mirrored": gain("el_v", "el_v_mirror", k)}
    out["side"] = {"points": int(side.sum()), "measured": share("az_scan", side),
                   "mirrored": share("az_scan_mirror", side)["value"],
                   "minus_mirrored": gain("az_scan", "az_scan_mirror", side), "speed_ok": share("az_v", side),
                   "speed_ok_minus_mirrored": gain("az_v", "az_v_mirror", side)}
    return out


def bands(t: Table, n_boot: int = N_BOOT) -> dict:
    """Support and velocity per range band and per band of elevation from level."""
    out = {}
    lvl = t["el"] - LEVEL_DEG
    for name, v, bs in (("range", t["r"], BANDS_R), ("elevation", lvl, BANDS_EL)):
        for lo, hi in bs:
            s = summary(t, (v >= lo) & (v < hi), n_boot)
            out[f"{name} {lo:g}..{hi:g}"] = {k: s[k] for k in ("points", "support", "support_minus_chance",
                                                               "velocity_median_abs", "velocity_ok_minus_chance")}
    return out


def versus(a: Table, b: Table, n_boot: int = N_BOOT) -> dict:
    """Chain ``a`` against chain ``b`` on the same blocks (paired): unsupported share, supported cells, velocity."""
    w = draws(a, n_boot)

    def miss(t):
        f = t["in_fov"] > 0
        n = t.sums(1.0, f)
        return n - t.sums(t["support"], f), n

    (ua, na), (ub, nb) = miss(a), miss(b)
    with np.errstate(all="ignore"):
        d = (w @ ua) / (w @ na) - (w @ ub) / (w @ nb)
        q = (w @ a.cells()) / (w @ b.cells())
    va, vb = median_abs(a, a["ev"], np.ones(len(a.p), bool), w), median_abs(b, b["ev"], np.ones(len(b.p), bool), w)
    med = []
    sa, sb = np.argsort(np.abs(a["ev"])), np.argsort(np.abs(b["ev"]))
    for row in w:
        m = []
        for t, o in ((a, sa), (b, sb)):
            c = np.cumsum(row[t.group[o]])
            m.append(np.abs(t["ev"][o[np.searchsorted(c, 0.5 * c[-1])]]))
        med.append(m[0] - m[1])

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    return {"unsupported_share_difference": {"value": float(ua.sum() / na.sum() - ub.sum() / nb.sum()), "ci": ci(d)},
            "supported_cells_ratio": {"value": float(a.cells().sum() / b.cells().sum()), "ci": ci(q)},
            "velocity_median_difference": {"value": va["value"] - vb["value"], "ci": ci(med)}}


def equal_false_points(collected: list, chain: str, against: str, n_boot: int = N_BOOT) -> dict:
    """Lower ``chain``'s quality limit until it has as many unsupported points as ``against``; compare the cells found."""
    ref = Table(collected, against)
    bad = float(np.sum((ref["in_fov"] > 0) & (ref["support"] == 0)))
    t = Table(collected, chain)
    wrong = np.sort(t["q"][(t["in_fov"] > 0) & (t["support"] == 0)])[::-1]
    limit = float(wrong[int(bad) - 1]) if len(wrong) >= bad else SWEEP_FROM_DB
    return {"quality_limit_db": limit, "reached": bool(len(wrong) >= bad),
            **versus(Table(collected, chain, limit), ref, n_boot)}


def agreement(collected: list, n_boot: int = N_BOOT) -> dict:
    """The board's own list beside the TI-style chain with its settings (bar item c1)."""
    a = np.concatenate([c["board"] for c in collected])
    blocks = [(c["rec"], b) for c in collected for b in sorted({b for b, _ in c["frames"]})]
    index = {k: i for i, k in enumerate(blocks)}
    g = np.array([index[(int(r), int(b))] for r, b in a[:, :2]])
    rng = np.random.default_rng(0)
    w = np.zeros((n_boot, len(blocks)))
    rec = np.array([r for r, _ in blocks])
    for r in np.unique(rec):
        ix = np.flatnonzero(rec == r)
        w[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), n_boot)

    def s(col, mask=None):
        return np.bincount(g, weights=a[:, col] * (1 if mask is None else mask), minlength=len(blocks))

    free = a[:, 9] == 0
    return {"frames": len(a), "capped_frames": int((~free).sum()), "board_points": int(a[:, 3].sum()),
            "board_cells_found": ratio(s(4), s(3), w), "board_points_found": ratio(s(5), s(3), w),
            "chance": ratio(s(6), s(3), w)["value"],
            "ours_found_on_uncapped_frames": ratio(s(8, free), s(7, free), w)}


# ------------------------------------------------------------------------------------- why the speed check is weak

def self_fitted_speed(rec: Recording, collected: dict) -> dict:
    """The speed errors again, with the rig's velocity fitted per frame to the radar's **own** points (robust least
    squares, frames with at least 20 points) instead of taken from the poses. Not a truth: it shows how much of the error
    is shared by all the points of a frame, which is what an error of the pose-derived velocity looks like."""
    p = Table([collected], "radarbench", candidate_quality_db())
    u, f = direction(p["az"], p["el"]), p["frame"].astype(int)
    pose = np.array([rec.radar_velocity(k) for _, k in rec.frames])
    vr = p["ev"] - np.sum(u * pose[f], axis=1)
    fit = np.full(len(f), np.nan)
    for i in np.unique(f):
        k = f == i
        if k.sum() < 20:
            continue
        a, b, w = u[k], vr[k], pose[i].copy()
        for width in (0.3, 0.2, 0.1, 0.06, 0.06, 0.06):
            g = np.exp(-0.5 * ((b + a @ w) / width) ** 2) + 1e-9
            w = np.linalg.solve((a * g[:, None]).T @ a + 1e-3 * np.eye(3), -(a * g[:, None]).T @ b + 1e-3 * w)
        fit[k] = b + a @ w
    ok = np.isfinite(fit)
    return {"median_abs_pose_mps": float(np.median(np.abs(p["ev"][ok]))),
            "median_abs_self_fitted_mps": float(np.median(np.abs(fit[ok])))}


def _speeds(rec: Recording, collected: dict, chain: str):
    """The table of one recording, its unit directions, their mirror images about level, and the measured speeds."""
    p = Table([collected], chain, candidate_quality_db() if chain == "radarbench" else None)
    u = direction(p["az"], p["el"])
    m = direction(p["az"], 2 * LEVEL_DEG - p["el"])
    pose = np.array([rec.radar_velocity(k) for _, k in rec.frames])[p["frame"].astype(int)]
    return p, u, m, p["ev"] - np.sum(u * pose, axis=1), pose


def prechecks(paths) -> dict:
    """The bar's checks of the truth, per recording: board frames matched at each lag, and the mount fitted again from the
    board's own points."""
    out = {}
    for path in paths:
        rec = Recording(path)
        lag = board_lag(rec, step=1)
        a, _ = fit_alignment(rec)
        near = max(abs(a.yaw_deg - ALIGNMENT.yaw_deg), abs(a.pitch_deg - ALIGNMENT.pitch_deg)) <= 3
        out[rec.seq] = {"board_lag_share": {str(k): v for k, v in lag.items()}, "fitted_yaw_deg": a.yaw_deg,
                        "fitted_pitch_deg": a.pitch_deg, "tuning_alignment_kept": near,
                        "passed": max(lag, key=lag.get) == BOARD_LAG and lag[BOARD_LAG] >= 0.9}
    return out


def range_error_medians(collected: list, n_boot: int = N_BOOT) -> dict:
    """Median |range error| along the line of sight per chain, over all judged points and over those within 0.4 m, with the
    same two medians against another moment's scan (chance). The bar's rule was scored on the 0.4 m version."""
    out = {}
    for chain, q in (("radarbench", candidate_quality_db()), ("board", None)):
        t = Table(collected, chain, q)
        w = draws(t, n_boot)
        fov = t["in_fov"] > 0
        res = {}
        for name, col in (("", "los"), ("chance_", "los_chance")):
            res[f"{name}all"] = median_abs(t, t[col], fov, w)
            res[f"{name}within_0.4m"] = median_abs(t, t[col], fov & (np.abs(t[col]) < 0.4), w)
        out[chain] = res
    return out


def speed_check_of_heights(recs: list, collected: list, n_boot: int = N_BOOT) -> dict:
    """The bar's two "speed minus mirrored" rules taken apart: how far mirroring moves the predicted speed, the gain on the
    claims where it moves by more than twice :data:`V_OK`, and the gain with a slightly different truth alignment."""
    data = [_speeds(r, c, "radarbench") for r, c in zip(recs, collected)]
    t = Table(collected, "radarbench", candidate_quality_db())
    w = draws(t, n_boot)
    u, m, vr, pose = (np.concatenate([d[i] for d in data]) for i in (1, 2, 3, 4))
    gap = np.abs(np.sum((u - m) * pose, axis=1))

    def gain(v, mask):
        a, b = (np.abs(vr + np.sum(x * v, axis=1)) < V_OK for x in (u, m))
        return ratio(t.sums(a.astype(float) - b, mask), t.sums(1.0, mask), w)

    def velocity(**change):
        from dataclasses import replace

        out = []
        for r, d in zip(recs, data):
            old = r.alignment
            r.alignment = replace(old, **{k: getattr(old, k) + v for k, v in change.items()})
            r.__dict__.pop("radar_mount", None)
            out.append(np.array([r.radar_velocity(k) for _, k in r.frames])[d[0]["frame"].astype(int)])
            r.alignment = old
            r.__dict__.pop("radar_mount", None)
        return np.concatenate(out)

    shifted = {f"{k} {v:+g}": velocity(**{k: v}) for k, v in (
        ("yaw_deg", -3.0), ("yaw_deg", 3.0), ("pitch_deg", -3.0), ("pitch_deg", 3.0), ("delay_s", -0.05), ("delay_s", 0.05))}
    out = {}
    for name, side in (("up", 1), ("down", -1)):
        k = t["claim_el"] == side
        strong = k & (gap > 2 * V_OK)
        out[name] = {"claims": int(k.sum()), "median_change_mps": float(np.median(gap[k])), "gain": gain(pose, k),
                     "claims_change_above_0.2": int(strong.sum()), "blocks_change_above_0.2": len(np.unique(t.group[strong])),
                     "gain_change_above_0.2": gain(pose, strong),
                     "gain_if_alignment_changes": {n: gain(v, k) for n, v in shifted.items()}}
    return out


# ------------------------------------------------------------------------------------------------ the verdict

BAR_FILE = "tests/point_cloud_coloradar_bar.json"


def bar(path=None) -> dict:
    p = Path(path) if path else Path(__file__).resolve().parents[2] / BAR_FILE
    return json.loads(p.read_text(encoding="utf-8"))


def candidate_quality_db() -> float:
    from ..points3d import ONE_LIMIT

    return ONE_LIMIT.min_quality_db


def evaluate(collected: list, n_boot: int = N_BOOT) -> dict:
    """Every number of the bar for some recordings: pooled, per recording, per band, beside the board and the TI chain."""
    q = candidate_quality_db()

    def one(c):
        mine = Table(c, "radarbench", q)
        return {"candidate": summary(mine, None, n_boot), "board": summary(Table(c, "board"), None, n_boot),
                "against_board": versus(mine, Table(c, "board"), n_boot)}

    out = {"recordings": [c["seq"] for c in collected], "pooled": one(collected),
           "bands": bands(Table(collected, "radarbench", q), n_boot),
           "bands_board": bands(Table(collected, "board"), n_boot),
           "ti_style": summary(Table(collected, "ti_style"), None, n_boot),
           "equal_false_points_against_ti_style": equal_false_points(collected, "radarbench", "ti_style", n_boot),
           "ti_style_reproduces_board": agreement(collected, n_boot),
           "each": {c["seq"]: {**one([c]), "rig_speed_5_50_95": [float(v) for v in np.percentile(c["speed"], [5, 50, 95])],
                               "ti_style_reproduces_board": agreement([c], n_boot)}
                    for c in collected}}
    return out


def judge(result: dict, rules: dict | None = None) -> list[tuple[str, bool, float, float]]:
    """``(rule, passed, measured, limit)`` for every rule of the bar."""
    r = rules or bar()["rules"]
    out = []

    def low(name, value, limit, strict=False):
        out.append((name, bool(value > limit if strict or limit == 0 else value >= limit), float(value), float(limit)))

    def high(name, value, limit):
        out.append((name, bool(value <= limit), float(value), float(limit)))

    p, c = r["pooled"], result["pooled"]["candidate"]
    low("pooled: supported share, low", c["support"]["ci"][0], p["support_low"])
    low("pooled: supported minus chance, low", c["support_minus_chance"]["ci"][0], p["support_minus_chance_low"])
    high("pooled: |speed error| median, high", c["velocity_median_abs"]["ci"][1], p["velocity_median_abs_high"])
    low("pooled: speed within 0.1 m/s minus chance, low", c["velocity_ok_minus_chance"]["ci"][0],
        p["velocity_ok_minus_chance_low"])
    los = c["range_los"]
    high("pooled: |range bias|", abs(los["signed_median_m"]), p["range_bias_abs"])
    high("pooled: |range error| median, high", los["median_abs_m"]["ci"][1], p["range_median_abs_high"])
    low("pooled: range within 0.2 m minus chance, low", los["within_0.2m"]["ci"][0] - los["chance"],
        p["range_within_minus_chance_low"])
    for h in ("height_up", "height_down"):
        low(f"pooled: {h} surface there, low", c[h]["measured"]["ci"][0], p["height_measured_low"])
        low(f"pooled: {h} minus mirrored, low", c[h]["minus_mirrored"]["ci"][0], p["height_minus_mirrored_low"])
        low(f"pooled: {h} minus level, low", c[h]["minus_level"]["ci"][0], p["height_minus_level_low"])
        low(f"pooled: {h} speed minus mirrored, low", c[h]["speed_ok_minus_mirrored"]["ci"][0],
            p["height_speed_minus_mirrored_low"])
    low("pooled: side minus mirrored, low", c["side"]["minus_mirrored"]["ci"][0], p["side_minus_mirrored_low"])
    low("pooled: side speed minus mirrored, low", c["side"]["speed_ok_minus_mirrored"]["ci"][0],
        p["side_speed_minus_mirrored_low"])
    e = r["each_recording"]
    for seq, v in result["each"].items():
        c = v["candidate"]
        low(f"{seq}: supported share", c["support"]["value"], e["support"])
        low(f"{seq}: supported minus chance, low", c["support_minus_chance"]["ci"][0], e["support_minus_chance_low"])
        high(f"{seq}: |speed error| median, high", c["velocity_median_abs"]["ci"][1], e["velocity_median_abs_high"])
        low(f"{seq}: speed within 0.1 m/s minus chance, low", c["velocity_ok_minus_chance"]["ci"][0],
            e["velocity_ok_minus_chance_low"])
        for h in ("height_up", "height_down"):
            low(f"{seq}: {h} minus mirrored, low", c[h]["minus_mirrored"]["ci"][0], e["height_minus_mirrored_low"])
        low(f"{seq}: side minus mirrored, low", c["side"]["minus_mirrored"]["ci"][0], e["side_minus_mirrored_low"])
    b = r["each_band"]
    for name, v in result["bands"].items():
        if v["points"] < b["min_points"]:
            continue
        low(f"{name}: supported minus chance, low", v["support_minus_chance"]["ci"][0], b["support_minus_chance_low"])
        high(f"{name}: |speed error| median, high", v["velocity_median_abs"]["ci"][1], b["velocity_median_abs_high"])
        low(f"{name}: speed within 0.1 m/s minus chance, low", v["velocity_ok_minus_chance"]["ci"][0],
            b["velocity_ok_minus_chance_low"])
    a = r["against_the_board"]
    t = result["ti_style_reproduces_board"]
    low("TI-style chain finds the board's cells, low", t["board_cells_found"]["ci"][0], a["ti_style_cells_low"])
    low("TI-style chain finds the board's points, low", t["board_points_found"]["ci"][0], a["ti_style_points_low"])
    low("board has the TI-style chain's points, low", t["ours_found_on_uncapped_frames"]["ci"][0],
        a["ti_style_reverse_low"])
    for name, v, end in [("pooled", result["pooled"]["against_board"], True)] + \
            [(s, x["against_board"], False) for s, x in result["each"].items()]:
        d, q, m = (v[k] for k in ("unsupported_share_difference", "supported_cells_ratio", "velocity_median_difference"))
        high(f"{name}: unsupported share minus the board's", d["ci"][1] if end else d["value"],
             a["unsupported_share_difference_high"])
        low(f"{name}: supported cells over the board's", q["ci"][0] if end else q["value"],
            a["supported_cells_ratio_low"])
        high(f"{name}: |speed error| median minus the board's", m["ci"][1] if end else m["value"],
             a["velocity_median_difference_high"])
    low("equal false points: supported cells over the TI-style chain's, low",
        result["equal_false_points_against_ti_style"]["supported_cells_ratio"]["ci"][0], a["equal_false_cells_ratio_low"])
    return out


# --------------------------------------------------------------------------------- round 2 (docs, section 19)

BAR2_FILE = "tests/point_cloud_coloradar_bar2.json"
GAP_MPS = 0.05  # mirroring must move the predicted speed by at least this much, or the check has nothing to measure


def _fit_velocity(u, vr, start, prior: float = 1e-2):
    """Radar velocity w that best explains ``vr = -u . w`` (robust least squares, held weakly to ``start``)."""
    w = np.array(start, float)
    for width in (0.3, 0.2, 0.1, 0.06, 0.06, 0.06):
        g = np.exp(-0.5 * ((vr + u @ w) / width) ** 2) + 1e-9
        w = np.linalg.solve((u * g[:, None]).T @ u + prior * np.eye(3), -(u * g[:, None]).T @ vr + prior * np.asarray(start))
    return w


def heights_by_fitted_speed(recs: list, collected: list, chain: str = "radarbench", n_boot: int = N_BOOT) -> dict:
    """Do measured heights explain the Doppler speeds better than the same heights mirrored about level?

    The rig's velocity is not taken from the poses, whose error (about 0.06 m/s) hides the effect. It is fitted, frame by frame, to
    *other* points: claims above level are judged with a velocity fitted to the points that make no such claim, and the other
    way round. No judged point takes part in its own fit. Per side: the share of claims whose measured height leaves the smaller
    speed error (chance 0.5), over the claims where mirroring moves the predicted speed by more than :data:`GAP_MPS`.

    If every height had the wrong sign, the fitted vertical speed would have it too and this share would not notice.
    ``vertical_sign`` closes that hole: how often the fitted vertical speed has the sign of the poses' one (where that is above 0.1 m/s).
    """
    t = Table(collected, chain, candidate_quality_db() if chain == "radarbench" else None)
    w = draws(t, n_boot)
    data = [_speeds(r, c, chain) for r, c in zip(recs, collected)]
    u, m, vr, pose = (np.concatenate([d[i] for d in data]) for i in (1, 2, 3, 4))
    frame = np.unique(np.column_stack([t["rec"], t["frame"]]), axis=0, return_inverse=True)[1].ravel()
    up = np.array([0.0, -math.sin(math.radians(LEVEL_DEG)), math.cos(math.radians(LEVEL_DEG))])
    out, signs = {}, np.zeros((2, len(t.blocks)))
    for name, side in (("up", 1), ("down", -1)):
        claim = t["claim_el"] == side
        v = np.full((len(u), 3), np.nan)
        for f in np.unique(frame[claim]):
            k = frame == f
            others = k & ~claim
            if others.sum() < 20:
                continue
            v[k] = _fit_velocity(u[others], vr[others], pose[k][0])
            a, b = float(v[k][0] @ up), float(pose[k][0] @ up)
            if abs(b) > 0.1:
                signs[:, t.group[k][0]] += (a * b > 0, 1)
        k = claim & np.isfinite(v[:, 0]) & (np.abs(np.sum((u - m) * v, axis=1)) > GAP_MPS)
        e, e_mirror = np.abs(vr + np.sum(u * v, axis=1)), np.abs(vr + np.sum(m * v, axis=1))
        out[name] = {"claims": int(k.sum()), "blocks": len(np.unique(t.group[k])),
                     "share": ratio(t.sums(e < e_mirror, k), t.sums(1.0, k), w), "chance": 0.5,
                     "median_error_mps": float(np.median(e[k])), "median_error_mirrored_mps": float(np.median(e_mirror[k]))}
    out["vertical_sign"] = {"frames": int(signs[1].sum()), "share": ratio(signs[0], signs[1], w), "chance": 0.5}
    return out


def cloud_distances(path, make=None, rec_index: int = 0, rule=None, alignment: Alignment = ALIGNMENT,
                    empty_frames_count: bool = False) -> dict:
    """The distances behind the Chamfer distance and F-score of the literature, per frame, for every chain and the board.

    Accuracy: from each point to the nearest lidar return (m). Completeness: from each lidar return to the nearest point. Only what both
    sensors can see counts: 1 to 12 m, within 60 deg of boresight, inside the lidar's vertical view. A frame without a point is left out, which flatters
    a sparse chain, or with ``empty_frames_count`` (round 3) scored as 12 m off both ways.
    """
    from scipy.spatial import cKDTree

    rec = Recording(path, rule=rule, alignment=alignment)
    make = make or chains()
    q = candidate_quality_db()
    out: dict = {}
    for i, (b, k) in enumerate(rec.frames):
        truth, board, raw = frame_truth(rec, k), rec.board(k), rec.raw(k)
        s = truth.scan
        s = s[(s[:, 0] >= RANGE[0]) & (s[:, 0] < RANGE[1]) & (np.abs(s[:, 1]) < 60)]
        lidar = s[:, :1] * direction(s[:, 1], s[:, 2])
        lidar = lidar[np.abs(truth.lidar_elevation(lidar)) < LIDAR_FOV_DEG] if len(lidar) else lidar
        for name, x in {"board": np.zeros((0, 6)) if board is None else board, **{n: f(raw) for n, f in make.items()}}.items():
            if name == "radarbench":
                x = x[x[:, 5] >= q]
            x = x[(x[:, 0] >= RANGE[0]) & (x[:, 0] < RANGE[1]), 2:5]
            if len(x):
                x = x[(np.abs(polar(x)[:, 1]) < 60) & (np.abs(truth.lidar_elevation(x)) < LIDAR_FOV_DEG)]
            if not len(lidar) or (not len(x) and not empty_frames_count):
                continue
            if not len(x):  # nothing reported: as far off as anything scored can be
                out.setdefault(name, []).append((rec_index, b, RANGE[1], RANGE[1], 0.0, 0.0))
                continue
            a, c = cKDTree(lidar).query(x)[0], cKDTree(x).query(lidar)[0]
            out.setdefault(name, []).append((rec_index, b, a.mean(), c.mean(), np.mean(a < 0.3), np.mean(c < 0.3)))
    return {n: np.array(v) for n, v in out.items()}


def distance_summary(parts: list, n_boot: int = N_BOOT) -> dict:
    """Frame averages of :func:`cloud_distances` with block-bootstrap intervals, and the candidate's ratio to the board's."""
    names = [n for n in parts[0]]
    all_ = {n: np.concatenate([p[n] for p in parts]) for n in names}
    keys = sorted({(int(a), int(b)) for v in all_.values() for a, b in v[:, :2]})
    index, rec = {k: i for i, k in enumerate(keys)}, np.array([k[0] for k in keys])
    rng = np.random.default_rng(0)
    w = np.zeros((n_boot, len(keys)))
    for r in np.unique(rec):
        ix = np.flatnonzero(rec == r)
        w[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), n_boot)
    sums, out = {}, {}
    for n, v in all_.items():
        g = np.array([index[(int(a), int(b))] for a, b in v[:, :2]])
        cnt = np.bincount(g, minlength=len(keys)).astype(float)
        f = 2 * v[:, 4] * v[:, 5] / np.maximum(v[:, 4] + v[:, 5], 1e-9)
        cols = {"point_to_lidar_m": v[:, 2], "lidar_to_point_m": v[:, 3], "chamfer_m": v[:, 2] + v[:, 3], "f_score_0.3m": f}
        sums[n] = {c: (np.bincount(g, x, len(keys)), cnt) for c, x in cols.items()}
        out[n] = {"frames": len(v), **{c: ratio(*sums[n][c], w) for c in cols}}
    if "radarbench" in out and "board" in out:
        out["candidate_over_board"] = {}
        for c in ("point_to_lidar_m", "lidar_to_point_m", "chamfer_m", "f_score_0.3m"):
            (a, na), (b, nb) = sums["radarbench"][c], sums["board"][c]
            boot = ((w @ a) / (w @ na)) / ((w @ b) / (w @ nb))
            out["candidate_over_board"][c] = {"value": float((a.sum() / na.sum()) / (b.sum() / nb.sum())),
                                              "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    return out


def evaluate_round2(paths: list, n_boot: int = N_BOOT, make=None, empty_frames_count: bool = False) -> dict:
    """Every number of the second bar for some recordings: round 1's, plus heights by fitted speed, uncut range errors and
    the distances of the literature. The mount is first fitted again from the board's points; if it is more than 3 deg from the
    tuning value, the fitted one is used for that recording, as the first bar says."""
    checks = prechecks(paths)
    use = []
    for p in paths:
        v = checks[Path(p).stem]
        use.append(ALIGNMENT if v["tuning_alignment_kept"] else
                   Alignment(ALIGNMENT.delay_s, v["fitted_yaw_deg"], v["fitted_pitch_deg"], 0.0))
    recs = [Recording(p, alignment=a) for p, a in zip(paths, use)]
    c = [collect(p, make, alignment=a, rec_index=i) for i, (p, a) in enumerate(zip(paths, use))]
    out = evaluate(c, n_boot)
    out["heights_by_fitted_speed"] = {
        "pooled": heights_by_fitted_speed(recs, c, n_boot=n_boot),
        "board": heights_by_fitted_speed(recs, c, "board", n_boot=n_boot),
        "each": {r.seq: heights_by_fitted_speed([r], [x], n_boot=n_boot) for r, x in zip(recs, c)}}
    out["range_error_medians"] = range_error_medians(c, n_boot)
    out["distances"] = distance_summary([cloud_distances(p, make, rec_index=i, alignment=a,
                                                          empty_frames_count=empty_frames_count)
                                          for i, (p, a) in enumerate(zip(paths, use))], n_boot)
    out["prechecks"] = checks
    return out


def judge_round2(result: dict, bar2: dict | None = None) -> list[tuple[str, bool, float, float]]:
    """Round 1's rules, without its two speed checks of heights by poses, plus the second bar's own."""
    b = bar2 or bar(Path(__file__).resolve().parents[2] / BAR2_FILE)
    r = b["added_rules"]
    first = bar()["rules"]
    for group, limits in b.get("tightened_rules", {}).items():
        first[group].update(limits)
    out = [v for v in judge(result, first) if v[0] not in b["dropped_rules"]]

    def low(name, value, limit):
        out.append((name, bool(value >= limit), float(value), float(limit)))

    def high(name, value, limit):
        out.append((name, bool(value <= limit), float(value), float(limit)))

    h = result["heights_by_fitted_speed"]
    for side in ("up", "down"):
        low(f"pooled: heights {side} by fitted speed, low", h["pooled"][side]["share"]["ci"][0], r["height_speed_share_low"])
        for seq, v in h["each"].items():
            if v[side]["blocks"] >= r["height_speed_min_blocks"]:
                low(f"{seq}: heights {side} by fitted speed", v[side]["share"]["value"], r["height_speed_share_each"])
    low("pooled: sign of the fitted vertical speed, low", h["pooled"]["vertical_sign"]["share"]["ci"][0], r["vertical_sign_low"])
    e = result["range_error_medians"]
    high("pooled: range error median, no cut, minus the board's", e["radarbench"]["all"]["value"] - e["board"]["all"]["value"],
         r["range_median_all_minus_board"])
    d = result["distances"]["candidate_over_board"]
    high("pooled: Chamfer distance over the board's, high", d["chamfer_m"]["ci"][1], r["chamfer_over_board_high"])
    low("pooled: F-score at 0.3 m over the board's, low", d["f_score_0.3m"]["ci"][0], r["f_score_over_board_low"])
    for seq, v in result["prechecks"].items():
        low(f"{seq}: board frame found again", v["board_lag_share"][str(BOARD_LAG)], 0.9)
    return out


# --------------------------------------------------------------------------------- round 3 (docs, section 21)

BAR3_FILE = "tests/point_cloud_coloradar_bar3.json"


def chains_round3(wf=None) -> dict:
    """As :func:`chains`, for :data:`radarbench.points3d.TWO_CHECKS`. The last column is made so that the usual limit on it picks exactly the points that
    pass both checks: the limit plus the smaller of the two margins. That margin can be swept like Q before."""
    from dataclasses import replace

    from ..points3d import ONE_LIMIT, TWO_CHECKS, points_3d

    wf = wf or waveform()
    low, limit = replace(ONE_LIMIT, min_quality_db=0.0), candidate_quality_db()

    def candidate(raw):
        res = points_3d(raw, wf, low)
        snr = np.asarray(res.cloud.snr_db, float)
        margin = np.minimum(snr - TWO_CHECKS.min_snr_db, np.asarray(res.quality_db) - snr - TWO_CHECKS.min_fit_db)
        return rows(res.cloud, limit + margin)

    return {"radarbench": candidate, "ti_style": chains(wf)["ti_style"]}


def evaluate_round3(paths: list, n_boot: int = N_BOOT) -> dict:
    """:func:`evaluate_round2` for the two separate checks, with frames that hold no point counted."""
    return evaluate_round2(paths, n_boot, chains_round3(), True)


def judge_round3(result: dict) -> list[tuple[str, bool, float, float]]:
    return judge_round2(result, bar(Path(__file__).resolve().parents[2] / BAR3_FILE))
