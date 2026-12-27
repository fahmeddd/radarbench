"""Reading ColoRadar: raw samples, the board's own points, lidar, poses, and how the radar sits on the rig."""

from __future__ import annotations

import math
import os
import zipfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from radarbench.waveforms.base import C

from ..evidence import load

#: ``calib/single_chip/waveform_cfg.txt`` and ``antenna_cfg.txt`` of the dataset.
CHIRP = {
    "start_hz": 77.0e9,
    "slope": 100e12,
    "adc_start_s": 7e-6,
    "ramp_end_s": 20e-6,
    "idle_s": 110e-6,
    "sample_rate": 10.666e6,
    "samples": 128,
    "loops": 128,
    "rx": 4,
    "tx": 3,
    "design_hz": 76.8e9,
}
BOARD_LAG = 2  # board cloud = the one nearest in time to the samples' stamp, plus this many frames
SPLIT_FILE = "tests/evidence/points3d/split.json"


@dataclass(frozen=True)
class Alignment:
    """Truth alignment: seconds from an ADC stamp to the measurement, and the rotation (degrees, about ColoRadar's
    z, y, x radar axes, in that order) from the measured radar axes to those of ``base_to_single_chip.txt``."""

    delay_s: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0


LEVEL_DEG = 9.0  # elevation, in the radar's axes, of a level direction straight ahead (= the pitch below)
ALIGNMENT = Alignment(0.11, -7.5, 9.0, 0.0)


def waveform(reverse: bool = True):
    """The recordings' :class:`~radarbench.TDMMIMO` waveform, for the raw layout of :meth:`Recording.raw`.

    The sampled part of the ramp starts ``adc_start`` after the ramp does, so the first sampled frequency is
    77 GHz + 100 MHz/us x 7 us = 77.7 GHz. Antennas are spaced half a wavelength at 76.8 GHz (1.95 mm).
    """
    from radarbench.waveforms import FMCW, TDMMIMO

    c = CHIRP
    d = C / c["design_hz"] / 2
    ramp = c["ramp_end_s"] - c["adc_start_s"]
    base = FMCW(
        fc=c["start_hz"] + c["slope"] * c["adc_start_s"],
        bandwidth=c["slope"] * ramp,
        chirp_duration=ramp,
        sample_rate=c["sample_rate"],
        n_samples=c["samples"],
        n_chirps=c["tx"] * c["loops"],
        n_rx=c["rx"],
        idle_time=c["idle_s"] + c["adc_start_s"],
        rx_positions=tuple((i * d, 0.0) for i in range(4)),
        chirps_reversed=reverse,
    )
    tx = ((0.0, 0.0), (4 * d, 0.0), (2 * d, -d))
    return TDMMIMO(base=base, tx_positions=tx[::-1] if reverse else tx)


def split(path=None) -> dict:
    """The committed split and frame rule."""
    return load(path or SPLIT_FILE)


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


def cut_copy(source, folder, rule: dict | None = None) -> Path:
    """Write the chosen frames of a downloaded sequence (4 to 18 GB) to ``<folder>/<seq>.zip`` (about 150 MB). ``source`` is
    the dataset's own zip; the copy has the same file names, so :class:`Recording` reads either."""
    rec = Recording(source, calib=Path(source).parent, rule=rule)
    keep = {f"single_chip/adc_samples/data/frame_{k}.bin" for _, k in rec.frames}
    keep |= {
        f"single_chip/pointclouds/data/radar_pointcloud_{rec.board_index(k, lag)}.bin"
        for _, k in rec.frames
        for lag in range(5)
    }
    keep |= {f"lidar/pointclouds/lidar_pointcloud_{rec.scan_index(k)}.bin" for _, k in rec.frames}
    keep |= {n[len(rec.seq) + 1 :] for n in rec._names if n.endswith(".txt") and "cascade" not in n}
    out = Path(folder) / f"{rec.seq}.zip"
    if out.resolve() == Path(source).resolve():
        raise ValueError("the copy would overwrite the original")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(keep):
            if f"{rec.seq}/{name}" in rec._names:
                z.writestr(f"{rec.seq}/{name}", rec._read(name))
    return out
