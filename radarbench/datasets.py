"""Bring real recordings into the library: raw ADC files, labelled features, point clouds.

Simulation is for building and testing; decisions need real data. This module
covers the three places real data enters:

1. **Raw ADC files -> the data cube** the pipeline expects,
   ``(n_rx, n_pulses, n_fast)`` per dwell. :func:`read_raw_cube` handles any flat
   binary layout you can describe; :func:`read_ti_dca1000` handles TI mmWave
   radars captured with a DCA1000 board.
2. **Labelled micro-Doppler features** from your own tracks, saved to and
   loaded from CSV (:class:`FeatureSet`), so classifiers are trained on what
   your radar actually sees rather than on the simulator.
3. **Point clouds** exported by other software (CSV with any column names)
   into a :class:`~radarbench.pointcloud.PointCloud`.

Always verify a new loader against a known target first (a corner reflector at
a measured range, a walker at a known speed): if the peak lands at the right
range and velocity, the layout is right.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import numpy as np

from .microdoppler import FEATURE_NAMES, extract_features, extract_slow_time, spectrogram
from .pointcloud import PointCloud

# --------------------------------------------------------------------------
# raw ADC
# --------------------------------------------------------------------------

_SAMPLE_FORMATS = {
    "complex64": (np.complex64, 1),
    "complex128": (np.complex128, 1),
    "int16_iq": (np.int16, 2),  # I, Q interleaved per sample
    "float32_iq": (np.float32, 2),
    "int16_real": (np.int16, 1),  # real ADC (FMCW with complex_adc=False)
    "float32_real": (np.float32, 1),
}


def read_raw_cube(
    path: str,
    n_rx: int,
    n_pulses: int,
    n_fast: int,
    sample_format: str = "complex64",
    order: str = "pulse,rx,fast",
    offset_bytes: int = 0,
    max_frames: int | None = None,
) -> Iterator[np.ndarray]:
    """Yield dwells ``(n_rx, n_pulses, n_fast)`` from a flat binary file.

    ``order`` is the storage order of the three axes, slowest first, e.g.
    ``"pulse,rx,fast"`` means: for each pulse, for each receiver, all samples.
    ``sample_format`` is one of ``complex64``, ``complex128``, ``int16_iq``,
    ``float32_iq``, ``int16_real``, ``float32_real``.
    """
    dtype, per = _SAMPLE_FORMATS[sample_format]
    axes = [a.strip() for a in order.split(",")]
    if sorted(axes) != ["fast", "pulse", "rx"]:
        raise ValueError("order must name each of pulse, rx, fast once")
    sizes = {"pulse": n_pulses, "rx": n_rx, "fast": n_fast}
    n_values = n_rx * n_pulses * n_fast * per
    with open(path, "rb") as fh:
        fh.seek(offset_bytes)
        k = 0
        while max_frames is None or k < max_frames:
            buf = np.fromfile(fh, dtype=dtype, count=n_values)
            if buf.size < n_values:
                return
            if per == 2:
                buf = buf[0::2].astype(np.float32) + 1j * buf[1::2].astype(np.float32)
            cube = buf.reshape([sizes[a] for a in axes])
            yield np.transpose(cube, [axes.index("rx"), axes.index("pulse"), axes.index("fast")])
            k += 1


def organize_ti_frame(
    raw_int16: np.ndarray, n_samples: int, n_chirps: int, n_rx: int, n_tx: int = 1, layout: str = "virtual"
) -> np.ndarray:
    """Turn one frame of TI complex ADC words into a data cube.

    Byte layout (xWR16xx / xWR18xx / IWR6843 complex mode, 2 LVDS lanes):
    signed 16-bit words in groups of four ``I0 I1 Q0 Q1`` (two samples per
    group); within a frame, chirps one after another, and within each chirp
    every receiver's ``n_samples`` together. With TDM-MIMO the transmitters take
    turns chirp by chirp. This matches OpenRadar's ``DCA1000.organize`` (verified
    against its source), except that the words are read as *signed* integers:
    TI ADC data is two's complement.

    ``layout='virtual'`` -> ``(n_tx * n_rx, n_chirps, n_samples)`` (``n_chirps`` =
    chirps per transmitter). ``layout='physical'`` -> ``(n_rx, n_tx * n_chirps,
    n_samples)``, the raw form :class:`~radarbench.waveforms.TDMMIMO` expects.
    """
    g = np.asarray(raw_int16).astype(np.int16).reshape(-1, 4).astype(np.float32)
    iq = np.empty(g.shape[0] * 2, dtype=np.complex64)
    iq[0::2] = g[:, 0] + 1j * g[:, 2]
    iq[1::2] = g[:, 1] + 1j * g[:, 3]
    if layout == "physical":
        return iq.reshape(n_chirps * n_tx, n_rx, n_samples).transpose(1, 0, 2)
    cube = iq.reshape(n_chirps, n_tx, n_rx, n_samples)  # chirp loops, TX interleaved
    return cube.transpose(1, 2, 0, 3).reshape(n_tx * n_rx, n_chirps, n_samples)


def read_ti_dca1000(
    path,
    n_samples: int,
    n_chirps: int,
    n_rx: int = 4,
    n_tx: int = 1,
    max_frames: int | None = None,
    layout: str = "virtual",
) -> Iterator[np.ndarray]:
    """Yield frames from a TI mmWave + DCA1000 capture file (``adc_data.bin``).

    ``path`` is one file, or a list of files that continue each other. See
    :func:`organize_ti_frame` for the byte layout and the two output layouts.
    ``n_chirps`` is chirps per transmitter (TI's "loops").

    TI's layout differs between device families and capture settings (e.g.
    xWR14xx uses four LVDS lanes and real-only modes exist), so check the first
    frame against a target at a known range before trusting it.
    """
    per_frame = n_samples * n_chirps * n_tx * n_rx * 2
    k, rest = 0, np.zeros(0, dtype=np.int16)
    for part in path if isinstance(path, (list, tuple)) else [path]:
        with open(part, "rb") as fh:
            while max_frames is None or k < max_frames:
                raw = np.concatenate([rest, np.fromfile(fh, dtype=np.int16, count=per_frame - len(rest))])
                if raw.size < per_frame:
                    rest = raw  # the frame goes on in the next file
                    break
                yield organize_ti_frame(raw, n_samples, n_chirps, n_rx, n_tx, layout)
                k, rest = k + 1, raw[:0]


def write_ti_dca1000(path: str, frames: Sequence[np.ndarray], n_tx: int = 1) -> None:
    """Write frames ``(n_tx*n_rx, n_chirps, n_samples)`` in the layout
    :func:`read_ti_dca1000` reads (useful for round-trip tests)."""
    with open(path, "wb") as fh:
        for cube in frames:
            v, n_chirps, n_samples = cube.shape
            c = cube.reshape(n_tx, v // n_tx, n_chirps, n_samples).transpose(2, 0, 1, 3).ravel()
            g = np.empty((c.size // 2, 4), dtype=np.int16)
            g[:, 0], g[:, 1] = np.round(c[0::2].real), np.round(c[1::2].real)
            g[:, 2], g[:, 3] = np.round(c[0::2].imag), np.round(c[1::2].imag)
            g.tofile(fh)


# --------------------------------------------------------------------------
# labelled micro-Doppler features from real tracks
# --------------------------------------------------------------------------


def features_from_recording(
    dwells: Sequence[np.ndarray],
    wf,
    range_m: float,
    az_deg: float | None = None,
    el_deg: float = 0.0,
    window_len: int = 256,
    hop: int = 32,
) -> np.ndarray:
    """Micro-Doppler features of one target from consecutive raw dwells.

    The slow-time signal at ``range_m`` (beamformed toward ``az_deg``) is
    concatenated across dwells, so the gaps between dwells should be small
    compared with the micro-motion period (ideally continuous chirping).
    """
    x = np.concatenate([extract_slow_time(d, wf, range_m, az_deg, el_deg) for d in dwells])
    return extract_features(spectrogram(x, wf.pri, wf.wavelength, window_len, hop))


@dataclass
class FeatureSet:
    """A labelled feature table: one row per observed target track."""

    X: np.ndarray = field(default_factory=lambda: np.zeros((0, len(FEATURE_NAMES))))
    labels: list = field(default_factory=list)
    notes: list = field(default_factory=list)  # e.g. recording file + time, for traceability

    def add(self, features: np.ndarray, label: str, note: str = "") -> None:
        self.X = np.vstack([self.X, np.asarray(features, float)[None, :]])
        self.labels.append(label)
        self.notes.append(note)

    @property
    def class_names(self) -> tuple:
        return tuple(sorted(set(self.labels)))

    @property
    def y(self) -> np.ndarray:
        names = self.class_names
        return np.array([names.index(l) for l in self.labels], dtype=int)

    def to_csv(self, path: str) -> None:
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(list(FEATURE_NAMES) + ["label", "note"])
            for row, lab, note in zip(self.X, self.labels, self.notes):
                w.writerow([f"{v:.6g}" for v in row] + [lab, note])

    @classmethod
    def from_csv(cls, path: str) -> "FeatureSet":
        fs = cls()
        with open(path, newline="") as fh:
            r = csv.DictReader(fh)
            for row in r:
                fs.add([float(row[n]) for n in FEATURE_NAMES], row["label"], row.get("note", ""))
        return fs


# --------------------------------------------------------------------------
# point clouds from other software
# --------------------------------------------------------------------------


def read_pointcloud_csv(path: str, columns: dict | None = None, delimiter: str = ",") -> PointCloud:
    """Load a point cloud CSV with a header row.

    ``columns`` maps this library's field names to the file's column names,
    e.g. ``{"x": "X [m]", "y": "Y [m]", "z": "Z [m]", "velocity": "Doppler",
    "snr_db": "SNR", "frame": "FrameNumber"}``. Fields not mapped are filled
    from what is available (range/angles from x, y, z when missing).
    """
    columns = columns or {}
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter=delimiter))
    n = len(rows)

    def col(name, default=0.0):
        key = columns.get(name, name)
        if n and key in rows[0]:
            return np.array([float(r[key]) for r in rows])
        return np.full(n, default, dtype=float)

    x, y, z = col("x"), col("y"), col("z")
    rng = col("range", np.nan)
    if np.all(np.isnan(rng)):
        rng = np.sqrt(x**2 + y**2 + z**2)
    return PointCloud(
        x=x,
        y=y,
        z=z,
        range=rng,
        velocity=col("velocity"),
        azimuth_deg=np.degrees(np.arctan2(x, y)),
        elevation_deg=np.degrees(np.arctan2(z, np.hypot(x, y))),
        snr_db=col("snr_db"),
        frame=col("frame").astype(int),
        time=col("time"),
    )
