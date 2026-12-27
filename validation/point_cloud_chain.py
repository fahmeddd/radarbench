"""Raw samples to points: RadarBench's chain beside the mmWave chain TI documents.

Docs: docs/validation.md, section 15. Bar: ``tests/evidence/point_cloud/bar.json`` (written first).

Three chains run on the same raw frames:

* ``radarbench``: :class:`radarbench.RadarPipeline`, default settings;
* ``reference``: `OpenRadar <https://github.com/PreSenseRadar/OpenRadar>`_ (Apache-2.0), a third-party
  re-creation of TI's chain in Python, put together in the order TI's documents give
  (:func:`reference_points`). It is not TI's code, and agreeing with it is not agreeing with TI;
* ``shipped``: OpenRadar with the settings of its own demo program (:func:`shipped_points`).

:mod:`radarbench.ti_style` is RadarBench's own version of the documented chain, for people without OpenRadar;
:func:`same_points` checks it against ``reference``.

OpenRadar is *called*; none of its files are included, only the few modified lines in :data:`PATCHES`. It dates
from 2020 and does not run as it is: :data:`PATCHES` lists the passages changed, and :func:`load_openradar` applies
them in memory to a clone you point it at (``RADARBENCH_OPENRADAR_DIR``), checking each patched file's SHA-256 first.
Two workarounds are outside that list:
:func:`reference_points` corrects its signed Doppler index for an odd number of loops (found on held-out frames),
and :func:`_angles` pads the elevated row that two transmitters do not have.

Conventions undone before comparing (none is an error):

* RadarBench conjugates the range spectrum (:func:`doppler_index`, :func:`stage_differences`);
* OpenRadar's Doppler axis is the raw FFT order; RadarBench's ascends from approaching to receding;
* OpenRadar's x has the sign of the raw phase step from one antenna to the next, RadarBench's azimuth
  follows the antenna positions in the waveform (:func:`x_sign`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import re
import sys
import types
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

from radarbench.pointcloud import PointCloud
from radarbench.ti_style import DB_PER_LOG2, TIStyleSettings, ti_style_points

from . import filters_real as fr
from . import raw_adc_awr1843 as gao

OPENRADAR_COMMIT = "65bcd6287af31685acf8b0c32f4505e0f6faab94"
_SHA256 = {
    "cfar.py": "7acb6173611271ab2da951e02a91fb4b220936afa6588c22cd93f8425c55d615",
    "compensation.py": "8a238014e01c97a0d865496aa2cda751bfcd0bd41b00e690bb2356d41c5be4b2",
    "angle_estimation.py": "9cd3c77f1b2bd4d629b27ed6c0941c73d9d1bcd7c0414b7f537b9d431b6113d4",
}

#: The passages of OpenRadar that are changed: (file, first line, last line, replacement, kind, why). ``kind`` is "runs"
#: (it raises an error as published) or "wrong" (it runs but contradicts theory). The old NumPy names
#: ``np.complex_`` and ``np.complex`` are also replaced by ``complex`` everywhere (removed from NumPy).
PATCHES = (
    (
        "cfar.py",
        14,
        14,
        "from scipy.ndimage import convolve1d\nfrom .utils import MAX_OBJ_OUT",
        "runs",
        "MAX_OBJ_OUT is used but never imported",
    ),
    (
        "cfar.py",
        467,
        467,
        "    obj_out = np.zeros((MAX_OBJ_OUT, 3))",
        "runs",
        "peak_grouping makes a result array with zero rows and then writes row 0",
    ),
    (
        "compensation.py",
        84,
        84,
        "            doppler_compensation_indices = np.mod(doppler_indices, num_doppler_bins)",
        "wrong",
        "the bit mask is a remainder only for power-of-two sizes; the recordings have 255 loops",
    ),
    (
        "compensation.py",
        86,
        86,
        "            doppler_compensation_indices = doppler_compensation_indices // num_tx_antennas",
        "wrong",
        "with 3 transmitters the phase step is 1/3 of the Doppler step, not 1/2",
    ),
    (
        "compensation.py",
        103,
        107,
        "    n_rx = num_antennas // num_tx_antennas\n"
        "    for t in range(1, num_tx_antennas):\n"
        "        input_data[:, t * n_rx:(t + 1) * n_rx] *= (exp_doppler_compensation ** t)[:, :, None]",
        "wrong",
        "a float slice index (raises); the product computes j c conj(v) instead of c v; every object is "
        "overwritten with the last one; transmitters 2 and 3 get the same phase",
    ),
    (
        "angle_estimation.py",
        873,
        873,
        "    elevation_fft = np.fft.fft(elevation_ant_padded, axis=0)",
        "wrong",
        "the padded array is prepared but the 4-point FFT of the unpadded one is used",
    ),
    (
        "angle_estimation.py",
        874,
        874,
        "    elevation_max = np.argmax(np.abs(azimuth_fft), axis=0)",
        "wrong",
        "the phase between the two rows is only the height's at the azimuth peak's own bin",
    ),
)


# --------------------------------------------------------------------------------------------- OpenRadar


def openradar_dir() -> Path | None:
    """The OpenRadar clone named by ``RADARBENCH_OPENRADAR_DIR``, if it is there."""
    d = os.environ.get("RADARBENCH_OPENRADAR_DIR")
    p = Path(d) / "mmwave" / "dsp" if d else None
    return Path(d) if p is not None and (p / "cfar.py").is_file() else None


@lru_cache(maxsize=4)
def load_openradar(root=None, patched: bool = True):
    """OpenRadar's ``mmwave.dsp`` as a namespace, from source, with :data:`PATCHES` applied in memory.

    ``patched=False`` only restores the removed NumPy names. The clone on disk is never changed.
    """
    root = Path(root) if root is not None else openradar_dir()
    if root is None:
        raise FileNotFoundError(
            "set RADARBENCH_OPENRADAR_DIR to a clone of github.com/PreSenseRadar/OpenRadar "
            f"at commit {OPENRADAR_COMMIT}"
        )
    pkg = f"_openradar_{'patched' if patched else 'plain'}"
    parent = types.ModuleType(pkg)
    parent.__path__ = []
    sys.modules[pkg] = parent
    out = types.SimpleNamespace()
    for name in (
        "utils",
        "compensation",
        "cfar",
        "range_processing",
        "doppler_processing",
        "noise_removal",
        "angle_estimation",
    ):
        path = root / "mmwave" / "dsp" / f"{name}.py"
        data = path.read_bytes()
        if path.name in _SHA256 and hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != _SHA256[path.name]:
            raise ValueError(f"{path} is not the version of commit {OPENRADAR_COMMIT}")
        lines = data.decode("utf-8").splitlines()
        if patched:
            for f, first, last, new, _kind, _why in sorted(PATCHES, key=lambda p: -p[1]):
                if f == path.name:
                    lines[first - 1 : last] = new.split("\n")
        src = re.sub(r"\bnp\.complex_?(?![\w])", "complex", "\n".join(lines))
        spec = importlib.util.spec_from_loader(f"{pkg}.{name}", loader=None)
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = pkg
        sys.modules[mod.__name__] = mod
        setattr(parent, name, mod)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exec(compile(src, str(path), "exec"), mod.__dict__)  # noqa: S102 - the clone the user chose
        for k, v in vars(mod).items():
            if not k.startswith("_"):
                setattr(out, k, v)
    return out


# ------------------------------------------------------------------------------------------ conventions


def x_sign(wf) -> int:
    """RadarBench's azimuth sign over OpenRadar's: -1 when antenna positions grow with the channel index
    (RadarBench conjugates the spectrum), +1 when they fall (TI's own numbering, ``devices.ti_mmwave``)."""
    p = np.asarray(wf.positions)[:, 0]
    return -1 if p[1] > p[0] else 1


def _u_from_reference(x, wf):
    """RadarBench's u for OpenRadar's x/R. The last angle bin means u = -1 and u = +1 at once (a phase step of
    half a turn, along the array itself); both chains then say -1."""
    u = x_sign(wf) * np.asarray(x, float)
    return np.where(u >= 1.0, -1.0, u)


def doppler_index(k_signed, n: int):
    """RadarBench's Doppler row of OpenRadar's signed Doppler bin."""
    return np.mod(np.asarray(k_signed) + n - 1 - n // 2, n)


def _cube(raw, wf):
    """``(n_rx, n_chirps, n_samples)`` -> OpenRadar's ``(n_chirps, n_rx, n_samples)``."""
    return np.transpose(np.asarray(raw), (1, 0, 2))


def _n_tx(wf) -> int:
    return int(getattr(wf, "n_tx", 1))


# ----------------------------------------------------------------------------------------------- chains

EMPTY = np.zeros((0, 6))


def _angles(op, antennas, n_tx, n_rx):
    """OpenRadar's x/R, y/R, z/R per object. Its function insists on three transmitters. With two there is no
    elevated row, so it gets zeros there, only its x is kept, and z = 0, y = sqrt(1 - x^2) are set here (the
    phase of its 0 x 0 product would be 0 or pi depending on the sign of zero)."""
    a = antennas
    if n_tx < 3:
        a = np.concatenate([a, np.zeros((len(a), n_rx), complex)], axis=1)
    with np.errstate(all="ignore"):
        x, y, z = op.naive_xyz(a.T, num_tx=3, num_rx=n_rx, fft_size=64)
    if n_tx < 3:
        y, z = np.sqrt(np.maximum(1 - x**2, 0.0)), np.zeros(len(x))
    return x, y, z


def _rows_out(ranges, k, x, y, z, snr, wf):
    """Rows (range m, radial velocity m/s, x m, y m, z m, SNR), dropping impossible directions."""
    ok = np.isfinite(y)
    r = ranges * wf.range_axis(None)[1]
    v = k * wf.wavelength / (2 * wf.n_pulses * wf.pri)
    return np.column_stack([r, v, _u_from_reference(x, wf) * r, y * r, z * r, snr])[ok] if len(r) else EMPTY


def reference_points(raw, wf, op, s: TIStyleSettings | None = None) -> np.ndarray:
    """OpenRadar's functions in TI's documented order. Rows: range, radial velocity, x, y, z, SNR (dB)."""
    s = s or TIStyleSettings()
    n_tx, n_rx, n_d = _n_tx(wf), np.shape(raw)[0], wf.n_pulses
    win = op.Window.HANNING
    with np.errstate(divide="ignore"):
        rc = op.range_processing(_cube(raw, wf), window_type_1d=win)
        det, aoa = op.doppler_processing(
            rc, num_tx_antennas=n_tx, clutter_removal_enabled=s.clutter_removal, window_type_2d=win
        )
    masks, noise = [], None
    for cfg, arr in ((s.doppler_cfar, det.T), (s.range_cfar, det)):
        fn = {"ca": op.ca_, "caso": op.caso_, "cago": op.cago_}[cfg.mode]
        thr, noise = np.apply_along_axis(
            fn,
            0,
            arr,
            guard_len=cfg.guard,
            noise_len=cfg.window,
            mode="wrap" if cfg.wrap else "constant",
            l_bound=cfg.threshold_db / DB_PER_LOG2 * n_tx * n_rx,
        )
        masks.append(arr > thr)
    hits = np.argwhere(masks[0].T & masks[1])  # (range, Doppler)
    if not len(hits):
        return EMPTY
    # peak_grouping stops at 100 objects: give it the hits in slices so none is lost
    kept = []
    for i in range(0, len(hits), op.MAX_OBJ_OUT):
        h = hits[i : i + op.MAX_OBJ_OUT]
        n, obj = op.peak_grouping(
            np.column_stack([h, np.zeros(len(h), int)]), det.ravel(), n_d, det.shape[0] - 1, 0, 1, 1
        )
        kept.append(obj[:n, :2].astype(int))
    obj = np.concatenate(kept)
    if not len(obj):
        return EMPTY
    r, k = obj[:, 0], obj[:, 1]
    # OpenRadar's index-to-sign rule assumes an even size: with 255 loops it calls bin +127 "-128"
    k = np.mod(k + n_d // 2, n_d) - n_d // 2
    ant = aoa[r, :, k % n_d][:, :, None].copy()
    if n_tx > 1:
        ant = op.add_doppler_compensation(ant, n_tx, k.copy(), n_d)
    x, y, z = _angles(op, ant[:, :, 0], n_tx, n_rx)
    snr = (det[r, k % n_d] - noise[r, k % n_d]) / (n_tx * n_rx) * DB_PER_LOG2
    return _rows_out(r.astype(float), k.astype(float), x, y, z, snr, wf)


def shipped_points(raw, wf, op) -> np.ndarray:
    """OpenRadar with the settings of its ``demo/visualizer/main.py``: Blackman and Hamming windows, whole-number
    log map, its own thresholds and pruning, and **no** Doppler compensation. Rows as :func:`reference_points`."""
    n_tx, n_rx, n_d = _n_tx(wf), np.shape(raw)[0], wf.n_pulses
    with np.errstate(divide="ignore"):
        rc = op.range_processing(_cube(raw, wf), window_type_1d=op.Window.BLACKMAN)
        det, aoa = op.doppler_processing(
            rc, num_tx_antennas=n_tx, clutter_removal_enabled=True, window_type_2d=op.Window.HAMMING
        )
    whole = det.astype(np.int64)
    t_d, _ = np.apply_along_axis(op.ca_, 0, whole.T, l_bound=1.5, guard_len=4, noise_len=16)
    t_r, n_r = np.apply_along_axis(op.ca_, 0, whole, l_bound=2.5, guard_len=4, noise_len=16)
    hits = np.argwhere((det > t_d.T) & (det > t_r))
    raw_obj = np.zeros(
        len(hits), dtype=[("rangeIdx", "<i4"), ("dopplerIdx", "<i4"), ("peakVal", "<f4"), ("SNR", "<f4")]
    )
    raw_obj["rangeIdx"], raw_obj["dopplerIdx"] = hits.T
    raw_obj["peakVal"] = whole[hits[:, 0], hits[:, 1]]
    raw_obj["SNR"] = raw_obj["peakVal"] - n_r[hits[:, 0], hits[:, 1]]
    obj = op.prune_to_peaks(raw_obj, det, n_d, reserve_neighbor=True)
    obj = op.peak_grouping_along_doppler(obj, det, n_d)
    dr = wf.range_axis(None)[1]
    obj = op.range_based_pruning(
        obj,
        np.array([[2, 23], [10, 11.5], [35, 16.0]]),
        np.array([[4, 275], [1, 400], [500, 0]]),
        det.shape[0],
        0.5,
        dr,
    )
    if not len(obj):
        return EMPTY
    r, k = obj["rangeIdx"].astype(int), obj["dopplerIdx"].astype(int)
    x, y, z = _angles(op, aoa[r, :, k], n_tx, n_rx)
    ks = np.where(k < n_d / 2, k, k - n_d)
    return _rows_out(r.astype(float), ks.astype(float), x, y, z, obj["SNR"] / (n_tx * n_rx) * DB_PER_LOG2, wf)


def rows_from_detections(dets) -> np.ndarray:
    """RadarBench detections as rows (range, radial velocity, x, y, z, SNR)."""
    c = PointCloud.from_detections(dets)
    return np.column_stack([c.range, c.velocity, c.x, c.y, c.z, c.snr_db]) if len(c) else EMPTY


def make_chains(wf, op=None, settings=None) -> dict:
    """``{name: raw -> rows}``. Without OpenRadar, ``reference`` is :func:`radarbench.ti_style.ti_style_points`."""
    from radarbench.pipeline import RadarPipeline

    pipe = RadarPipeline(wf, settings)
    chains = {"radarbench": lambda raw: rows_from_detections(pipe.process(raw).detections)}
    if op is None:
        chains["reference"] = lambda raw: rows_from_detections(ti_style_points(raw, wf).detections)
    else:
        chains["reference"] = lambda raw: reference_points(raw, wf, op)
        chains["shipped"] = lambda raw: shipped_points(raw, wf, op)
    return chains


# --------------------------------------------------------------------------------- (a) stage by stage


def stage_differences(raw, wf, op, n_objects: int = 20, window: str = "hann") -> dict:
    """Largest difference of every deterministic stage, relative to the reference's largest value (bar, part a).

    The angle stages use the ``n_objects`` strongest range-Doppler cells. ``xyz_m`` is in metres.
    """
    from radarbench.angle import fft_angle
    from radarbench.processing import doppler_process
    from radarbench.ti_style import direction_cosines

    n_tx, n_rx, n_d = _n_tx(wf), np.shape(raw)[0], wf.n_pulses

    def rel(a, b):
        return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))

    out = {}
    adc = _cube(raw, wf)
    virt = wf.to_virtual(np.asarray(raw)) if n_tx > 1 else np.asarray(raw)
    ref_virt = op.separate_tx(adc, n_tx, vx_axis=1, axis=0)  # (loops, virtual, samples)
    out["virtual_order_identical"] = bool(np.array_equal(virt, np.transpose(ref_virt, (1, 0, 2))))
    win = {"hann": op.Window.HANNING, "hamming": op.Window.HAMMING, "blackman": op.Window.BLACKMAN}[window]
    rc_ref = op.range_processing(adc, window_type_1d=win)
    rc = wf.range_compress(virt, window, None)
    out["range_fft"] = rel(np.conj(rc), np.transpose(op.separate_tx(rc_ref, n_tx, vx_axis=1, axis=0), (1, 0, 2)))
    with np.errstate(divide="ignore"):
        det, aoa = op.doppler_processing(rc_ref, num_tx_antennas=n_tx, window_type_2d=win)
    rd = doppler_process(rc, window)
    k = np.arange(n_d)
    k = np.where(k < n_d / 2, k, k - n_d)
    row = doppler_index(k, n_d)
    out["doppler_fft"] = rel(np.conj(rd[:, row, :]), np.transpose(aoa, (1, 2, 0)))
    power = np.sum(np.abs(rd) ** 2, axis=0)
    out["log_map"] = rel(np.sum(np.log2(np.abs(rd[:, row, :])), axis=0), det.T)
    va = wf.velocity_axis(None)
    out["velocity_axis"] = float(
        np.max(np.abs(va[row][k != -n_d / 2] - (k * wf.wavelength / (2 * n_d * wf.pri))[k != -n_d / 2]))
        / np.max(np.abs(va))
    )
    order = np.argsort(power, axis=None)[::-1]
    d, r = np.unravel_index(order, power.shape)
    inv = np.empty(n_d, int)
    inv[row] = k
    good = inv[d] != -n_d / 2 if n_d % 2 == 0 else np.ones(len(d), bool)  # +-Nyquist: same speed, either sign
    d, r = d[good][:n_objects], r[good][:n_objects]
    ks = inv[d]
    comp = wf.compensate_doppler(rd, va) if n_tx > 1 else rd
    ant = aoa[r, :, ks % n_d][:, :, None].copy()
    if n_tx > 1:
        ant = op.add_doppler_compensation(ant, n_tx, ks.copy(), n_d)
    ant = ant[:, :, 0]
    mine = comp[:, d, r].T
    out["tdm_compensation"] = rel(np.conj(mine), ant)
    # the angle FFT gets the reference's own input, so the step before it cannot blur this one
    n_az = min(n_tx, 2) * n_rx
    row = types.SimpleNamespace(
        positions=np.asarray(wf.positions)[:n_az],
        n_rx=n_az,
        wavelength=wf.wavelength,
        element_spacing=abs(np.diff(np.asarray(wf.positions)[:2, 0])[0]),
    )
    ang, mine_f = fft_angle(np.conj(ant[:, :n_az]), row, n_fft=64)
    bins = np.round(np.sin(np.radians(ang)) * 64 * row.element_spacing / wf.wavelength).astype(int)
    f_ref = (np.abs(np.fft.fft(ant[:, :n_az], n=64, axis=1)) ** 2)[:, (x_sign(wf) * bins) % 64]
    out["angle_fft"] = rel(mine_f, f_ref)
    x, y, z = _angles(op, ant, n_tx, n_rx)
    u, w = direction_cosines(mine, wf)
    ok = np.isfinite(y)
    ref_u = _u_from_reference(x, wf)
    peak = bins[np.argmax(mine_f, axis=1)]
    peak = np.where(peak == 32, -32, peak)
    out["angle_bins_identical"] = bool(np.array_equal(peak[ok], np.round(32 * ref_u[ok]).astype(int)))
    out["direction_cosines"] = float(np.max(np.abs(np.r_[(u - ref_u)[ok], (w - z)[ok]])))
    out["xyz_m"] = xyz_difference(ref_u[ok], z[ok], wf.range_axis(None)[r[ok]])
    return out


def xyz_difference(u, w, rng) -> float:
    """Largest difference (m) between RadarBench's x, y, z from (range, azimuth, elevation) and TI's
    x = R u, y = sqrt(R^2 - x^2 - z^2), z = R w, for the same range and direction cosines."""
    from radarbench.detection import Detection

    worst = 0.0
    for uu, ww, rr in zip(np.ravel(u), np.ravel(w), np.ravel(rng)):
        az = math.degrees(math.atan2(uu, math.sqrt(max(1 - uu**2 - ww**2, 0.0))))
        det = Detection(float(rr), 0.0, az, 0.0, 1.0, 0, 0, math.degrees(math.asin(ww)))
        x, z = rr * uu, rr * ww
        y = math.sqrt(max(rr**2 - x**2 - z**2, 0.0))
        worst = max(worst, abs(det.x - x), abs(det.y - y), abs(det.z - z))
    return worst


# ----------------------------------------------------------------------------------- (b) the same points

U_LIMIT = 1.0 / 32


def _u(rows):
    return rows[:, 2] / np.maximum(rows[:, 0], 1e-9)


def partners(a: np.ndarray, b: np.ndarray, wf, tol: float = 1e-6) -> np.ndarray:
    """For each point of ``a``: is there a point of ``b`` within 1 range bin, 1 Doppler bin and 1/32 in u?"""
    if not len(a) or not len(b):
        return np.zeros(len(a), bool)
    dr = wf.range_axis(None)[1]
    dv = wf.wavelength / (2 * wf.n_pulses * wf.pri)
    span = wf.n_pulses * dv
    lim = 1 + tol
    gv = np.abs(a[:, None, 1] - b[None, :, 1])
    gv = np.minimum(gv, np.abs(span - gv))
    return (
        (np.abs(a[:, None, 0] - b[None, :, 0]) <= dr * lim)
        & (gv <= dv * lim)
        & (np.abs(_u(a)[:, None] - _u(b)[None]) <= U_LIMIT * lim)
    ).any(axis=1)


def same_points(a: np.ndarray, b: np.ndarray, atol: float = 1e-5) -> bool:
    """The same points, whatever their order (range, speed, x, y, z and SNR within ``atol``)."""
    if len(a) != len(b):
        return False
    if not len(a):
        return True

    def key(p):
        return p[np.lexsort((np.round(p[:, 1], 4), np.round(p[:, 0], 4)))]

    return bool(np.allclose(key(a), key(b), atol=atol))


# --------------------------------------------------------------------------- (c) recordings, camera truth

GATE_R, GATE_A = 1.0, 8.0
PEOPLE = ("person", "cyclist")


def collect(seq: str, chains: dict, step: int = 1) -> dict:
    """Run every chain on the frames of a recording's single-object segments (every ``step``-th label frame).

    Returns ``{"seq", "frames": [...]}``; each frame has the object, its class, the camera truth (range, azimuth,
    range rate), all labelled objects' (range, azimuth), and each chain's rows.
    """
    path = fr.find_sequence(seq)
    labels = gao.read_labels(path)
    segs = fr.segments(labels)
    cls = {uid: gao.CLASSES.get(c, str(c)) for objs in labels.values() for uid, c, _x, _y in objs}
    off, xs = gao.CONVENTIONS["frame_offset"], gao.CONVENTIONS["x_sign"]
    want: dict = {}
    for s in segs:
        for k in s["frames"][::step]:
            want.setdefault(k, []).append((s["uid"], s["truth"][k]))
    files = {int(f.stem): f for f in Path(path, "radar_raw_frame").glob("*.mat")}
    frames = []
    for k in sorted(want):
        if k + off not in files:
            continue
        raw = gao.read_frame(files[k + off])
        rows = {name: fn(raw) for name, fn in chains.items()}
        everyone = [(math.hypot(px, py), math.degrees(math.atan2(xs * px, py))) for _u_, _c, px, py in labels[k]]
        for uid, t in want[k]:
            frames.append(
                {
                    "seq": seq,
                    "frame": k,
                    "obj": f"{seq}/{uid}",
                    "cls": cls.get(uid, "?"),
                    "range": t[2],
                    "az": t[3],
                    "rate": t[4],
                    "all": everyone,
                    "rows": rows,
                }
            )
    return {"seq": seq, "frames": frames}


def _azimuth(rows):
    return np.degrees(np.arctan2(rows[:, 2], np.hypot(rows[:, 3], 0.0)))


def _gate(rows, r, az):
    return (np.abs(rows[:, 0] - r) < GATE_R) & (np.abs(_azimuth(rows) - az) < GATE_A)


def _hits(frames, name, shifted=False):
    """Per frame: (found, range error, azimuth error, velocity error, points on no labelled object, those of
    them in range bin 0, the rest)."""
    half_bin = 0.5 * gao.waveform().range_axis(None)[1]
    vmax = 0.95 * gao.waveform().max_velocity
    by_label: dict = {}
    for f in frames:
        by_label.setdefault(f["frame"], []).append(f)
    ks = sorted(by_label)
    place = {k: i for i, k in enumerate(ks)}
    shift = min(210, len(ks) // 2)
    out = np.full((len(frames), 7), np.nan)
    for i, f in enumerate(frames):
        rows = f["rows"][name]
        t = by_label[ks[(place[f["frame"]] + shift) % len(ks)]][0] if shifted else f
        g = _gate(rows, t["range"], t["az"]) if len(rows) else np.zeros(0, bool)
        out[i, 0] = g.any()
        if g.any():
            p = rows[g][np.argmax(rows[g][:, 5])]
            out[i, 1], out[i, 2] = p[0] - t["range"], _azimuth(p[None])[0] - t["az"]
            if np.isfinite(t["rate"]) and 0.5 < abs(t["rate"]) < vmax:
                out[i, 3] = p[1] - t["rate"]
        on = np.zeros(len(rows), bool)
        for r, az in f["all"]:
            on |= _gate(rows, r, az) if len(rows) else on
        out[i, 4] = np.sum(~on)
        out[i, 5] = np.sum(~on & (np.abs(rows[:, 0]) < half_bin)) if len(rows) else 0  # "0 m": no object can be there
        out[i, 6] = out[i, 4] - out[i, 5]
    return out


def hit_table(collected: list, names) -> dict:
    """``{"obj", "cls", "seq", name: hits, name + "/chance": hits}`` over all recordings."""
    out: dict = {"obj": [], "cls": [], "seq": []}
    parts: dict = {n + s: [] for n in names for s in ("", "/chance")}
    for c in collected:
        fs = c["frames"]
        if not fs:
            continue
        for key in ("obj", "cls", "seq"):
            out[key] += [f[key] for f in fs]
        for n in names:
            parts[n].append(_hits(fs, n))
            parts[n + "/chance"].append(_hits(fs, n, shifted=True))
    return {**{k: np.array(v) for k, v in out.items()}, **{k: np.concatenate(v) for k, v in parts.items()}}


def _median_abs(v):
    v = np.abs(v[np.isfinite(v)])
    return float(np.median(v)) if len(v) else float("nan")


def _mean(v):
    return float(np.mean(v)) if len(v) else float("nan")


COLUMNS = {
    "found": (0, _mean),
    "range": (1, _median_abs),
    "azimuth": (2, _median_abs),
    "velocity": (3, _median_abs),
    "points_elsewhere": (4, _mean),
    "points_in_bin_0": (5, _mean),
    "points_elsewhere_beyond_bin_0": (6, _mean),
}


def cluster_boot(groups, stat, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % interval of ``stat(rows)`` resampling whole objects; ``groups``: one array of rows per object."""
    if not groups:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    v = [stat(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(n_boot)]
    v = np.array(v, float)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (float("nan"),) * 2


def score(table: dict, names, classes=None, n_boot: int = 2000) -> dict:
    """Every column of :data:`COLUMNS` per chain: value, 95 % interval over objects, chance; and the signed medians."""
    m = np.ones(len(table["obj"]), bool) if classes is None else np.isin(table["cls"], classes)
    obj = table["obj"][m]
    uniq = np.unique(obj)
    out = {"frames": int(m.sum()), "objects": len(uniq)}
    for n in names:
        h, ch = table[n][m], table[n + "/chance"][m]
        res = {}
        for q, (c, stat) in COLUMNS.items():
            res[q] = {"value": stat(h[:, c]), "ci": cluster_boot([h[obj == u, c] for u in uniq], stat, n_boot)}
            if not q.startswith("points"):  # a count, nothing to guess
                res[q]["chance"] = stat(ch[:, c])
        for q in ("range", "azimuth", "velocity"):
            v = h[:, COLUMNS[q][0]]
            res[q]["signed"] = float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
            res[q]["n"] = int(np.isfinite(v).sum())
        out[n] = res
    return out


def difference(table: dict, a: str, b: str, classes=None, n_boot: int = 2000) -> dict:
    """``a`` minus ``b`` per column with a 95 % interval, both chains resampled over the same objects."""
    m = np.ones(len(table["obj"]), bool) if classes is None else np.isin(table["cls"], classes)
    obj = table["obj"][m]
    uniq = np.unique(obj)
    out = {}
    for q, (c, stat) in COLUMNS.items():
        z = np.column_stack([table[a][m][:, c], table[b][m][:, c]])

        def d(v, stat=stat):
            return stat(v[:, 0]) - stat(v[:, 1])

        out[q] = {"value": d(z), "ci": cluster_boot([z[obj == u] for u in uniq], d, n_boot)}
    return out


def partner_share(collected: list, a: str, b: str, n_boot: int = 2000, skip_bin_0: bool = False) -> dict:
    """Share of ``a``'s points with a partner in ``b`` (all points of every frame), a 95 % interval over
    recordings, and chance (partners looked for in the frame half a recording away). ``skip_bin_0`` leaves out
    the points of ``a`` in range bin 0."""
    wf = gao.waveform()
    nearest = 0.5 * wf.range_axis(None)[1] if skip_bin_0 else -np.inf
    groups, chance = [], []
    for c in collected:
        by_frame = list({f["frame"]: f["rows"] for f in c["frames"]}.values())
        n = len(by_frame)
        if not n:
            continue
        by_frame = [{a: r[a][r[a][:, 0] >= nearest], b: r[b]} for r in by_frame]
        groups.append(np.concatenate([partners(r[a], r[b], wf) for r in by_frame]))
        chance.append(
            np.concatenate([partners(r[a], by_frame[(i + n // 2) % n][b], wf) for i, r in enumerate(by_frame)])
        )
    allv = np.concatenate(groups)
    return {
        "points": len(allv),
        "recordings": len(groups),
        "share": _mean(allv),
        "ci": cluster_boot(groups, _mean, n_boot),
        "chance": _mean(np.concatenate(chance)),
    }


# ---------------------------------------------------------------------------------------- simulation


def isolated_scene(wf, rng, n_targets: int = 5, snr_db=(15.0, 35.0)):
    """``(raw, truth rows (range, velocity, u))``: point targets at least 8 range bins apart, with noise.

    ``snr_db`` is per channel after both FFTs (windows included), the number a detector sees.
    """
    from radarbench.processing import get_window, window_loss
    from radarbench.simulate import Target, simulate_frame

    ra, va = wf.range_axis(None), wf.velocity_axis(None)
    n_r = len(ra)
    while True:
        bins = np.sort(rng.uniform(10, n_r - 13, n_targets))
        if np.all(np.diff(bins) >= 8):
            break
    n_s, n_d = wf.raw_shape[2], wf.n_pulses
    gain = 10 * math.log10(n_s * n_d / window_loss(get_window("hann", n_s)) / window_loss(get_window("hann", n_d)))
    targets, truth = [], []
    vmax = float(np.max(np.abs(va)))
    for b in bins:
        v = rng.choice([-1, 1]) * rng.uniform(0.08, 0.9) * vmax
        u = rng.uniform(-0.8, 0.8)
        r = b * (ra[1] - ra[0])
        targets.append(
            Target(float(r), float(v), math.degrees(math.asin(u)), snr_db=float(rng.uniform(*snr_db) - gain))
        )
        t_mid = 0.5 * wf.n_pulses * wf.pri
        truth.append((r + v * t_mid, v, u))
    return simulate_frame(wf, targets, rng=rng), np.array(truth)


def truth_partners(truth, rows, wf) -> np.ndarray:
    """Which true targets have a point within 1 range bin, 1 Doppler bin and 1/32 in u."""
    t = np.column_stack(
        [truth[:, 0], truth[:, 1], truth[:, 0] * truth[:, 2], truth[:, 0], 0 * truth[:, 0], 0 * truth[:, 0]]
    )
    return partners(t, rows, wf)


def golden_waveform(name: str):
    """The two small waveforms of ``tests/evidence/point_cloud/golden.json``: 2 transmitters with an odd number of loops
    (33, as the recordings have 255) and 3 transmitters with an elevated row, antennas numbered right to left."""
    from radarbench.waveforms import FMCW, TDMMIMO

    n_tx, loops, sign = {"2tx_odd": (2, 33, 1), "3tx": (3, 32, -1)}[name]
    base = FMCW(
        fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, sample_rate=2e6, n_samples=64, n_chirps=n_tx * loops, n_rx=4
    )
    h = base.wavelength / 2
    base = FMCW(
        fc=77e9,
        bandwidth=1.2e9,
        chirp_duration=40e-6,
        sample_rate=2e6,
        n_samples=64,
        n_chirps=n_tx * loops,
        n_rx=4,
        rx_positions=tuple((sign * i * h, 0.0) for i in range(4)),
    )
    tx = ((0.0, 0.0), (sign * 4 * h, 0.0), (sign * 2 * h, h))[:n_tx]
    return TDMMIMO(base=base, tx_positions=tx)


def golden_raw(samples) -> np.ndarray:
    """Complex samples from the stored whole numbers (last axis: real, imaginary)."""
    s = np.asarray(samples, dtype=float)
    return s[..., 0] + 1j * s[..., 1]


def reference_stages(raw, wf, op, n_cells: int = 12) -> dict:
    """OpenRadar's intermediate numbers at the ``n_cells`` largest cells of its map: cells (range bin, signed
    Doppler bin), antenna values before and after the Doppler compensation, and the log map."""
    n_tx, n_d = _n_tx(wf), wf.n_pulses
    win = op.Window.HANNING
    det, aoa = op.doppler_processing(
        op.range_processing(_cube(raw, wf), window_type_1d=win), num_tx_antennas=n_tx, window_type_2d=win
    )
    r, k = np.unravel_index(np.argsort(det, axis=None)[::-1][:n_cells], det.shape)
    k = np.mod(k + n_d // 2, n_d) - n_d // 2
    ant = aoa[r, :, k % n_d]
    comp = op.add_doppler_compensation(ant[:, :, None].copy(), n_tx, k.copy(), n_d)[:, :, 0]
    return {"cells": np.column_stack([r, k]), "antennas": ant, "compensated": comp, "log_map": det[r, k % n_d]}


def noise_only(wf, chains: dict, n_frames: int = 200, seed: int = 0) -> dict:
    """Points per frame of each chain on receiver noise alone: every point is false."""
    from radarbench.simulate import simulate_frame

    rng = np.random.default_rng(seed)
    n = {k: 0 for k in chains}
    for _ in range(n_frames):
        raw = simulate_frame(wf, [], rng=rng)
        for k, fn in chains.items():
            n[k] += len(fn(raw))
    return {k: v / n_frames for k, v in n.items()}
