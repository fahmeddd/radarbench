"""Public automotive radar datasets: nuScenes, View-of-Delft, RadarScenes, CARRADA/RADDet maps.

First principles
----------------
Research datasets publish radar data at one of three processing levels:

* **point clouds** (detections already extracted by the sensor): nuScenes
  (binary PCD files), View-of-Delft (flat float32 ``.bin``), RadarScenes
  (one HDF5 table);
* **maps** (range-Doppler, range-angle, range-angle-Doppler arrays): CARRADA,
  RADDet (``.npy`` files);
* raw ADC (not covered here; use the raw readers in :mod:`radarbench.datasets`).

Each dataset uses its own axes and sign conventions. Vehicle datasets use the
ISO 8855 / ROS REP-103 frame: **x forward, y left, z up**, angles positive
anticlockwise (to the left). radarbench uses **x right, y boresight, z up**,
azimuth positive to the right, velocity **+ = receding**. Every reader here
converts::

    x_radarbench = -y_dataset    y_radarbench = x_dataset    z_radarbench = z_dataset
    azimuth_radarbench = -azimuth_dataset

and keeps the dataset's own columns in ``Frame.meta["point_extras"]`` (velocity
vectors converted to radarbench axes, other values untouched). Where a dataset
does not document its Doppler sign, ``doppler_sign=+1|-1`` flips it.

Radar point clouds carry no SNR; ``PointCloud.snr_db`` holds the dataset's RCS
(dBsm) instead (said in ``meta["snr_db_is"]``), which serves the same purpose
for weighting cluster centroids.

Binary PCD (Point Cloud Library) format
---------------------------------------
Spec: https://pointclouds.org/documentation/tutorials/pcd_file_format.html.
An ASCII header (``VERSION``, ``FIELDS``, ``SIZE`` bytes per value, ``TYPE``
I/U/F, ``COUNT`` values per field, ``WIDTH``, ``HEIGHT``, ``VIEWPOINT``,
``POINTS``, ``DATA ascii|binary|binary_compressed``) is followed by the data:
``binary`` = packed little-endian records (no padding), ``binary_compressed``
= ``uint32`` compressed size, ``uint32`` raw size, LZF-compressed data laid
out field by field (all x, then all y, ...). :func:`read_pcd` is generic over
FIELDS/SIZE/TYPE/COUNT and handles all three.

``hardware_verified = False`` for every adapter: tested on files built
byte-for-byte from the documented layouts, not on downloaded dataset files
(no dataset code is executed). First check on real data: a car to the right
of the ego vehicle has x > 0; an oncoming car has velocity < 0.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from ..pointcloud import PointCloud
from . import Adapter, Frame, register_device

ISO_TO_RADARBENCH = "x_radarbench=-y, y_radarbench=x, z=z, azimuth_radarbench=-azimuth"

# --------------------------------------------------------------------------
# PCD (generic)
# --------------------------------------------------------------------------

_PCD_TYPES = {
    ("F", 2): "f2",
    ("F", 4): "f4",
    ("F", 8): "f8",
    ("I", 1): "i1",
    ("I", 2): "i2",
    ("I", 4): "i4",
    ("I", 8): "i8",
    ("U", 1): "u1",
    ("U", 2): "u2",
    ("U", 4): "u4",
    ("U", 8): "u8",
}


def lzf_decompress(data: bytes, out_len: int) -> bytes:
    """Decompress LZF (liblzf format, as used by PCL's binary_compressed)."""
    out = bytearray()
    ip, n = 0, len(data)
    while ip < n:
        ctrl = data[ip]
        ip += 1
        if ctrl < 32:  # literal run of ctrl + 1 bytes
            run = ctrl + 1
            if ip + run > n:
                raise ValueError("LZF literal run past end of input")
            out += data[ip : ip + run]
            ip += run
        else:  # back reference: length (3 bits, +extension byte), offset (13 bits)
            length = ctrl >> 5
            ref = len(out) - ((ctrl & 0x1F) << 8) - 1
            if length == 7:
                length += data[ip]
                ip += 1
            ref -= data[ip]
            ip += 1
            length += 2
            if ref < 0:
                raise ValueError("LZF back reference before start of output")
            for _ in range(length):  # byte by byte: references may overlap the output
                out.append(out[ref])
                ref += 1
    if len(out) != out_len:
        raise ValueError(f"LZF output {len(out)} bytes, header says {out_len}")
    return bytes(out)


def _pcd_dtype(fields, sizes, types, counts) -> np.dtype:
    descr = []
    for i, (name, s, t, c) in enumerate(zip(fields, sizes, types, counts)):
        key = (t.upper(), int(s))
        if key not in _PCD_TYPES:
            raise ValueError(f"PCD field {name}: unsupported TYPE {t} SIZE {s}")
        nm = name if name != "_" else f"_pad{i}"  # PCL writes '_' for padding fields
        base = "<" + _PCD_TYPES[key]
        descr.append((nm, base) if int(c) == 1 else (nm, base, (int(c),)))
    return np.dtype(descr)


def read_pcd(path) -> tuple[np.ndarray, dict]:
    """Read any PCD v0.5-0.7 file -> (structured array, header dict).

    Field names come from ``FIELDS``; ``COUNT > 1`` gives sub-array fields.
    """
    raw = Path(path).read_bytes()
    name = Path(path).name
    header: dict = {}
    pos = 0
    while True:
        end = raw.find(b"\n", pos)
        if end < 0:
            raise ValueError(f"{name}: not a PCD file (no DATA line in the header)")
        line = raw[pos:end].decode("ascii", "replace").strip()
        pos = end + 1
        if not line or line.startswith("#"):
            continue
        key, _, val = line.partition(" ")
        header[key.upper()] = val.split()
        if key.upper() == "DATA":
            break
    for key in ("FIELDS", "SIZE", "TYPE", "WIDTH"):
        if key not in header:
            raise ValueError(f"{name}: PCD header missing {key}")
    fields = header["FIELDS"]
    sizes = [int(s) for s in header["SIZE"]]
    types = header["TYPE"]
    counts = [int(c) for c in header.get("COUNT", ["1"] * len(fields))]
    if not len(fields) == len(sizes) == len(types) == len(counts):
        raise ValueError("PCD header: FIELDS, SIZE, TYPE, COUNT lengths differ")
    width, height = int(header["WIDTH"][0]), int(header.get("HEIGHT", ["1"])[0])
    n = int(header.get("POINTS", [width * height])[0])
    dt = _pcd_dtype(fields, sizes, types, counts)
    mode = header["DATA"][0].lower()
    body = raw[pos:]
    if mode == "binary":
        if len(body) < n * dt.itemsize:
            raise ValueError(f"PCD binary data: {len(body)} bytes for {n} points of {dt.itemsize} bytes")
        arr = np.frombuffer(body[: n * dt.itemsize], dtype=dt).copy()
    elif mode == "binary_compressed":
        csize, usize = np.frombuffer(body[:8], "<u4")
        flat = lzf_decompress(body[8 : 8 + int(csize)], int(usize))
        arr = np.zeros(n, dtype=dt)
        off = 0
        for name in dt.names:  # field-major layout
            sub = dt.fields[name][0]
            nb = sub.itemsize * n
            arr[name] = np.frombuffer(flat[off : off + nb], dtype=sub.base).reshape((n,) + sub.shape)
            off += nb
    elif mode == "ascii":
        rows = [ln.split() for ln in body.decode("ascii").splitlines() if ln.strip()][:n]
        arr = np.zeros(len(rows), dtype=dt)
        vals = np.array(rows, dtype=float) if rows else np.zeros((0, sum(counts)))
        col = 0
        for name, c in zip(dt.names, counts):
            arr[name] = vals[:, col] if c == 1 else vals[:, col : col + c]
            col += c
    else:
        raise ValueError(f"PCD DATA {mode!r} not supported")
    return arr, header


def write_pcd(path, arr: np.ndarray, data: str = "binary", viewpoint=(0, 0, 0, 1, 0, 0, 0)) -> None:
    """Write a structured array as PCD v0.7 (``binary`` or ``ascii``)."""
    names, sizes, types, counts = [], [], [], []
    for name in arr.dtype.names:
        sub = arr.dtype.fields[name][0]
        base = sub.base
        names.append(name)
        sizes.append(str(base.itemsize))
        types.append({"f": "F", "i": "I", "u": "U"}[base.kind])
        counts.append(str(int(np.prod(sub.shape)) if sub.shape else 1))
    n = len(arr)
    head = (
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
        f"FIELDS {' '.join(names)}\nSIZE {' '.join(sizes)}\nTYPE {' '.join(types)}\nCOUNT {' '.join(counts)}\n"
        f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT {' '.join(str(v) for v in viewpoint)}\nPOINTS {n}\nDATA {data}\n"
    )
    packed = np.dtype(
        [
            (nm, "<" + arr.dtype.fields[nm][0].base.str[1:])
            + ((arr.dtype.fields[nm][0].shape,) if arr.dtype.fields[nm][0].shape else ())
            for nm in names
        ]
    )
    out = np.zeros(n, dtype=packed)
    for nm in names:
        out[nm] = arr[nm]
    with open(path, "wb") as fh:
        fh.write(head.encode("ascii"))
        if data == "binary":
            fh.write(out.tobytes())
        elif data == "ascii":
            for rec in out:
                vals = []
                for nm in names:
                    vals += [
                        repr(float(v)) if out.dtype.fields[nm][0].base.kind == "f" else str(int(v))
                        for v in np.atleast_1d(rec[nm])
                    ]
                fh.write((" ".join(vals) + "\n").encode("ascii"))
        else:
            raise ValueError("data must be 'binary' or 'ascii'")


def _cloud_from_xyz(x, y, z, v, snr, t=0.0, frame_number=0) -> PointCloud:
    x, y, z = (np.asarray(a, float) for a in (x, y, z))
    n = len(x)
    return PointCloud(
        x=x,
        y=y,
        z=z,
        range=np.sqrt(x * x + y * y + z * z),
        velocity=np.asarray(v, float),
        azimuth_deg=np.degrees(np.arctan2(x, y)),
        elevation_deg=np.degrees(np.arctan2(z, np.hypot(x, y))),
        snr_db=np.asarray(snr, float),
        frame=np.full(n, frame_number, dtype=int),
        time=np.full(n, float(t)),
    )


# --------------------------------------------------------------------------
# nuScenes radar
# --------------------------------------------------------------------------

NUSCENES_FIELDS = (
    "x",
    "y",
    "z",
    "dyn_prop",
    "id",
    "rcs",
    "vx",
    "vy",
    "vx_comp",
    "vy_comp",
    "is_quality_valid",
    "ambig_state",
    "x_rms",
    "y_rms",
    "invalid_state",
    "pdh0",
    "vx_rms",
    "vy_rms",
)
NUSCENES_SIZE = (4, 4, 4, 1, 2, 4, 4, 4, 4, 4, 1, 1, 1, 1, 1, 1, 1, 1)
NUSCENES_TYPE = ("F", "F", "F", "I", "I", "F", "F", "F", "F", "F", "I", "I", "I", "I", "I", "I", "I", "I")
NUSCENES_CONVENTION = (
    "nuScenes radar sensor frame: x forward, y left, z up (z=0); vx,vy Cartesian velocity "
    "relative to the sensor (vx_comp,vy_comp ego-compensated); " + ISO_TO_RADARBENCH
)


def read_nuscenes_radar(
    path,
    compensated: bool = False,
    apply_default_filters: bool = False,
    doppler_sign: int = 1,
    t: float | None = None,
    frame_number: int = 0,
):
    """Read one nuScenes radar ``.pcd`` -> (PointCloud, extras).

    nuScenes gives each detection a position (x forward, y left) and a
    Cartesian velocity (vx, vy). The radar measures only the part of that
    velocity along the line of sight, so radarbench's radial velocity is the
    projection ``(x vx + y vy) / sqrt(x^2 + y^2)``: positive when the point
    moves away (receding), which follows from the geometry, not from a sign
    convention. ``compensated=True`` uses (vx_comp, vy_comp) (ground-relative,
    the devkit's recommendation); the default (vx, vy) is what the radar itself
    measured. ``apply_default_filters`` keeps what the devkit keeps by default:
    invalid_state == 0, dyn_prop in 0..6, ambig_state == 3.
    """
    arr, header = read_pcd(path)
    if apply_default_filters:
        m = (arr["invalid_state"] == 0) & (arr["dyn_prop"] <= 6) & (arr["ambig_state"] == 3)
        arr = arr[m]
    xd, yd, zd = (arr[k].astype(float) for k in ("x", "y", "z"))
    vxk, vyk = ("vx_comp", "vy_comp") if compensated else ("vx", "vy")
    vxd, vyd = arr[vxk].astype(float), arr[vyk].astype(float)
    r2 = np.hypot(xd, yd)
    with np.errstate(invalid="ignore", divide="ignore"):
        vr = np.where(r2 > 0, (xd * vxd + yd * vyd) / np.where(r2 > 0, r2, 1), 0.0)
    if t is None:
        mt = re.search(r"__(\d{10,})\.pcd$", Path(path).name)  # file names end in __<timestamp_us>.pcd
        t = int(mt.group(1)) * 1e-6 if mt else 0.0
    pc = _cloud_from_xyz(-yd, xd, zd, doppler_sign * vr, arr["rcs"], t, frame_number)
    extras = {k: np.array(arr[k]) for k in arr.dtype.names if k not in ("x", "y", "z")}
    for a, b in (("vx", "vy"), ("vx_comp", "vy_comp"), ("x_rms", "y_rms"), ("vx_rms", "vy_rms")):
        if a in extras and b in extras:  # vectors to radarbench axes: (x, y)_or = (-y, x)_dataset
            if a.endswith("rms"):  # rms values are magnitudes per axis: swap only
                extras[a], extras[b] = extras[b], extras[a]
            else:
                extras[a], extras[b] = -extras[b].astype(float), extras[a].astype(float)
    return pc, extras


@register_device
class NuScenesRadar(Adapter):
    name = "nuscenes_radar"
    description = "nuScenes radar point clouds (binary .pcd, Continental ARS 408 fields)"
    kind = "points"
    file_patterns = ("*__radar_*.pcd",)
    vendor_docs = (
        "https://www.nuscenes.org/nuscenes#data-format",
        "https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/utils/data_classes.py",
        "https://pointclouds.org/documentation/tutorials/pcd_file_format.html",
    )
    hardware_verified = False

    def open(
        self, path, compensated: bool = False, apply_default_filters: bool = False, doppler_sign: int = 1, **params
    ) -> Iterator[Frame]:
        p = Path(path)
        files = sorted(p.glob("*.pcd")) if p.is_dir() else [p]
        for k, f in enumerate(files):
            pc, extras = read_nuscenes_radar(f, compensated, apply_default_filters, doppler_sign, frame_number=k)
            t = float(pc.time[0]) if len(pc) else 0.0
            yield Frame(
                t=t,
                points=pc,
                meta={
                    "frame_number": k,
                    "device_convention": NUSCENES_CONVENTION,
                    "point_extras": extras,
                    "snr_db_is": "rcs_dBsm",
                    "file": f.name,
                },
            )


# --------------------------------------------------------------------------
# View-of-Delft radar
# --------------------------------------------------------------------------

VOD_COLUMNS = ("x", "y", "z", "RCS", "v_r", "v_r_compensated", "time")
VOD_CONVENTION = (
    "View-of-Delft radar frame: x forward, y left, z up (devkit frame figure); float32 Nx7 "
    "[x y z RCS v_r v_r_compensated time]; v_r sign undocumented (assumed + receding); " + ISO_TO_RADARBENCH
)


def read_vod_radar(path, compensated: bool = False, doppler_sign: int = 1, frame_number: int = 0):
    """Read one View-of-Delft radar ``.bin`` -> (PointCloud, extras).

    Layout (VoD docs "Sensors and Data"): N x 7 little-endian float32,
    ``[x, y, z, RCS, v_r, v_r_compensated, time]``; ``time`` is the scan index
    (0 = current, -1 previous...) for accumulated scans. v_r is the relative
    radial velocity, v_r_compensated ego-motion-compensated. The sign is not
    documented: + = receding assumed, ``doppler_sign=-1`` flips it.
    """
    a = np.fromfile(path, dtype="<f4")
    if a.size % 7:
        raise ValueError(f"{Path(path).name}: {a.size} float32 values is not a multiple of 7")
    a = a.reshape(-1, 7).astype(float)
    v = a[:, 5] if compensated else a[:, 4]
    pc = _cloud_from_xyz(-a[:, 1], a[:, 0], a[:, 2], doppler_sign * v, a[:, 3], 0.0, frame_number)
    pc.time = a[:, 6].copy()
    extras = {
        "RCS": a[:, 3],
        "v_r": doppler_sign * a[:, 4],
        "v_r_compensated": doppler_sign * a[:, 5],
        "scan_index": a[:, 6],
    }
    return pc, extras


@register_device
class ViewOfDelftRadar(Adapter):
    name = "vod_radar"
    description = "View-of-Delft 3+1D radar point clouds (radar*/.../*.bin, float32 x7)"
    kind = "points"
    file_patterns = ()
    vendor_docs = (
        "https://tudelft-iv.github.io/view-of-delft-dataset/docs/SENSORS_AND_DATA.html",
        "https://github.com/tudelft-iv/view-of-delft-dataset",
    )
    hardware_verified = False

    def matches(self, path) -> bool:
        p = Path(path)  # VoD layout: radar[_3frames|_5frames]/{training,testing}/velodyne/00000.bin
        return p.suffix.lower() == ".bin" and any(part.lower().startswith("radar") for part in p.parts[:-1])

    def open(
        self, path, compensated: bool = False, doppler_sign: int = 1, frame_period: float = 0.0, **params
    ) -> Iterator[Frame]:
        p = Path(path)
        files = sorted(p.glob("*.bin")) if p.is_dir() else [p]
        for k, f in enumerate(files):
            pc, extras = read_vod_radar(f, compensated, doppler_sign, k)
            yield Frame(
                t=k * frame_period,
                points=pc,
                meta={
                    "frame_number": k,
                    "device_convention": VOD_CONVENTION,
                    "point_extras": extras,
                    "snr_db_is": "rcs_dBsm",
                    "file": f.name,
                },
            )


# --------------------------------------------------------------------------
# RadarScenes
# --------------------------------------------------------------------------

RADARSCENES_CONVENTION = (
    "RadarScenes: range_sc/azimuth_sc in each sensor's frame (azimuth assumed + "
    "anticlockwise, ISO; checked against sensors.json when present); x_cc,y_cc car frame (x forward, y left, origin "
    "rear axle); vr sign undocumented "
    "(assumed + receding); " + ISO_TO_RADARBENCH
)


def check_radarscenes_azimuth(tab, sensors: dict) -> dict:
    """Test the azimuth sign against geometry, using sensors.json mounting poses.

    Each detection's car-frame position must satisfy
    ``x_cc = x_s + r cos(yaw + s * az)``, ``y_cc = y_s + r sin(yaw + s * az)``
    for the right sign ``s``. Returns the RMS residual (m) for s = +1 and -1.
    """
    out = {}
    sid = np.asarray(tab["sensor_id"]).astype(int)
    known = np.array([str(i) in sensors for i in sid])
    if not known.any():
        return out
    sx = np.array([sensors[str(i)]["x"] if str(i) in sensors else 0.0 for i in sid], float)[known]
    sy = np.array([sensors[str(i)]["y"] if str(i) in sensors else 0.0 for i in sid], float)[known]
    yaw = np.array([sensors[str(i)]["yaw"] if str(i) in sensors else 0.0 for i in sid], float)[known]
    r = np.asarray(tab["range_sc"], float)[known]
    az = np.asarray(tab["azimuth_sc"], float)[known]
    xc, yc = np.asarray(tab["x_cc"], float)[known], np.asarray(tab["y_cc"], float)[known]
    for s in (1, -1):
        a = yaw + s * az
        out[s] = float(np.sqrt(np.mean((sx + r * np.cos(a) - xc) ** 2 + (sy + r * np.sin(a) - yc) ** 2)))
    return out


def read_radarscenes(
    path,
    sensor_id: int | None = None,
    compensated: bool = False,
    doppler_sign: int = 1,
    azimuth_sign: int | None = None,
    sensors_json=None,
) -> Iterator[Frame]:
    """Iterate a RadarScenes ``radar_data.h5`` (needs h5py).

    The ``radar_data`` table has one row per detection (timestamp [us],
    sensor_id, range_sc [m], azimuth_sc [rad], rcs [dBsm], vr, vr_compensated
    [m/s], x_cc, y_cc, x_seq, y_seq, uuid, track_id, label_id). A frame is one
    scan of one sensor (rows with equal timestamp and sensor_id). Positions
    come from range_sc / azimuth_sc in the *sensor* frame (so the pipeline
    sees what that radar saw); car-frame x_cc/y_cc are kept in extras,
    converted to radarbench axes.

    ``azimuth_sign``: +1 = azimuth_sc is ISO anticlockwise (+ left, the
    assumption), -1 = clockwise. ``None`` (default) decides from geometry when
    ``sensors.json`` (sensor x, y, yaw in the car frame; looked up next to the
    file or given as ``sensors_json``) is available, else assumes +1; a
    warning is issued if the geometry contradicts an explicit choice.
    """
    import json
    import warnings

    import h5py  # optional dependency, imported lazily

    with h5py.File(path, "r") as h5:
        tab = h5["radar_data"][()]
    sj = Path(sensors_json) if sensors_json else Path(path).with_name("sensors.json")
    resid = check_radarscenes_azimuth(tab, json.loads(sj.read_text())) if sj.is_file() else {}
    geo = (1 if resid[1] <= resid[-1] else -1) if resid else None
    if azimuth_sign is None:
        azimuth_sign = geo or 1
    elif geo is not None and geo != azimuth_sign:
        warnings.warn(
            f"RadarScenes: sensors.json geometry fits azimuth_sign={geo} better "
            f"(rms {resid[geo]:.2f} m vs {resid[azimuth_sign]:.2f} m)",
            stacklevel=2,
        )
    ts = tab["timestamp"].astype(np.int64)
    sid = tab["sensor_id"].astype(int)
    keys = np.stack([ts, sid], axis=1)
    order = np.lexsort((sid, ts))
    keys = keys[order]
    brk = np.flatnonzero(np.any(np.diff(keys, axis=0) != 0, axis=1)) + 1
    groups = np.split(order, brk)
    k = 0
    for g in groups:
        if not len(g):
            continue
        s = int(sid[g[0]])
        if sensor_id is not None and s != sensor_id:
            continue
        rows = tab[g]
        r = rows["range_sc"].astype(float)
        az = -azimuth_sign * rows["azimuth_sc"].astype(float)  # ISO anticlockwise -> radarbench + right
        v = doppler_sign * (rows["vr_compensated"] if compensated else rows["vr"]).astype(float)
        pc = _cloud_from_xyz(r * np.sin(az), r * np.cos(az), np.zeros(len(r)), v, rows["rcs"], ts[g[0]] * 1e-6, k)
        extras = {
            n: np.array(rows[n])
            for n in rows.dtype.names
            if n not in ("range_sc", "azimuth_sc", "x_cc", "y_cc", "x_seq", "y_seq")
        }
        extras["x_cc"], extras["y_cc"] = -rows["y_cc"].astype(float), rows["x_cc"].astype(float)
        extras["x_seq"], extras["y_seq"] = -rows["y_seq"].astype(float), rows["x_seq"].astype(float)
        yield Frame(
            t=ts[g[0]] * 1e-6,
            points=pc,
            meta={
                "frame_number": k,
                "device_convention": RADARSCENES_CONVENTION,
                "sensor_id": s,
                "azimuth_sign": azimuth_sign,
                "azimuth_check_rms_m": resid or None,
                "timestamp_us": int(ts[g[0]]),
                "point_extras": extras,
                "snr_db_is": "rcs_dBsm",
            },
        )
        k += 1


@register_device
class RadarScenes(Adapter):
    name = "radarscenes"
    description = "RadarScenes radar_data.h5 (4 sensors, per-scan detections with labels; needs h5py)"
    kind = "points"
    file_patterns = ("radar_data.h5",)
    vendor_docs = (
        "https://radar-scenes.com/dataset/structure/",
        "https://arxiv.org/abs/2104.02493",
        "https://github.com/oleschum/radar_scenes",
    )
    hardware_verified = False

    def open(
        self,
        path,
        sensor_id: int | None = None,
        compensated: bool = False,
        doppler_sign: int = 1,
        azimuth_sign: int | None = None,
        sensors_json=None,
        **params,
    ) -> Iterator[Frame]:
        return read_radarscenes(path, sensor_id, compensated, doppler_sign, azimuth_sign, sensors_json)


# --------------------------------------------------------------------------
# range-Doppler / range-angle .npy map datasets
# --------------------------------------------------------------------------

# Presets from the dataset papers/READMEs. CARRADA's range-Doppler maps were checked on real recordings
# (validation/readers.py). For the others, axis order, flips and the Doppler sign are NOT proven by those
# documents: check against a known target and use flip_range / doppler_sign. All use a 77 GHz TI radar.
MAP_PRESETS = {
    # CARRADA (Ouaknine et al., ICPR 2020, arXiv:2005.01456): RD 256 range x 64 Doppler,
    # 0.20 m range bins to ~50 m, 0.42 m/s Doppler bins (+/-13.43 m/s); RA 256 x 256 (-90..90 deg).
    "carrada_rd": {
        "dims": ("range", "doppler"),
        "range_res": 0.1953125,
        "n_range": 256,
        "velocity_res": 0.41968030701528203,
        "n_doppler": 64,
        "positive_is": "approaching",  # measured: an object's range falls while its stored speed is positive
    },
    "carrada_ra": {"dims": ("range", "angle"), "range_res": 0.1953125, "n_range": 256, "n_angle": 256},
    # RADDet (Zhang et al., CRV 2021, github.com/ZhangAoCanada/RADDet config.json): complex RAD cube
    # 256 range x 256 angle x 64 Doppler; range 0.1953125 m, velocity 0.41968 m/s. The angle axis built by
    # map_axes is the FFT-beamforming grid (uniform in sin(angle), -90..+90 deg) -- an assumption, unproven.
    "raddet_rad": {
        "dims": ("range", "angle", "doppler"),
        "range_res": 0.1953125,
        "n_range": 256,
        "n_angle": 256,
        "velocity_res": 0.41968030701528203,
        "n_doppler": 64,
    },
}


def map_axes(
    preset: str | dict, shape: Sequence[int] | None = None, flip_range: bool = False, doppler_sign: int = 1
) -> dict:
    """Axes dict for a map layout: ``{"dims": (...), "range": m, "velocity": m/s, "angle_deg": deg}``.

    Velocity bins are centred on zero (FFT-shifted, bin n//2 = 0 m/s), angle
    bins span -90..+90 deg in sin(angle) (FFT beamforming grid).
    """
    p = dict(MAP_PRESETS[preset]) if isinstance(preset, str) else dict(preset)
    dims = tuple(p["dims"])
    shape = tuple(shape) if shape is not None else tuple(p[f"n_{d}"] for d in dims)
    ax = {"dims": dims}
    away = -1 if p.get("positive_is") == "approaching" else 1  # RadarBench: + = moving away
    for d, n in zip(dims, shape):
        if d == "range":
            r = np.arange(n) * p.get("range_res", 1.0)
            ax["range"] = r[::-1].copy() if flip_range else r
        elif d == "doppler":
            ax["velocity"] = away * doppler_sign * (np.arange(n) - n // 2) * p.get("velocity_res", 1.0)
        elif d == "angle":
            ax["angle_deg"] = np.degrees(np.arcsin(np.clip((np.arange(n) - n // 2) / (n / 2), -1, 1)))
    return ax


@register_device
class NpyMaps(Adapter):
    name = "npy_maps"
    description = "Range-Doppler / range-angle(-Doppler) .npy map datasets (CARRADA, RADDet presets)"
    kind = "rd"
    file_patterns = ()
    vendor_docs = (
        "https://arxiv.org/abs/2005.01456",
        "https://github.com/valeoai/carrada_dataset",
        "https://github.com/ZhangAoCanada/RADDet",
        "https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html",
    )
    hardware_verified = False

    _DIR_PRESET = {"range_doppler_numpy": "carrada_rd", "range_angle_numpy": "carrada_ra", "rad": "raddet_rad"}

    def matches(self, path) -> bool:
        p = Path(path)
        return p.suffix.lower() == ".npy" and p.parent.name.lower() in self._DIR_PRESET

    def open(
        self,
        path,
        preset: str | dict | None = None,
        flip_range: bool = False,
        doppler_sign: int = 1,
        frame_period: float = 0.0,
        **params,
    ) -> Iterator[Frame]:
        """One Frame per ``.npy`` file (sorted). ``preset`` defaults from the folder name
        (range_doppler_numpy -> carrada_rd, range_angle_numpy -> carrada_ra, RAD -> raddet_rad)."""
        p = Path(path)
        files = sorted(p.glob("*.npy")) if p.is_dir() else [p]
        folder = (p if p.is_dir() else p.parent).name.lower()
        preset = preset or self._DIR_PRESET.get(folder)
        if preset is None:
            raise ValueError("say preset= ('carrada_rd', 'carrada_ra', 'raddet_rad' or a dict with dims/resolutions)")
        for k, f in enumerate(files):
            m = np.load(f, allow_pickle=False)
            ax = map_axes(preset, m.shape, flip_range, doppler_sign)
            if len(ax["dims"]) != m.ndim:
                raise ValueError(f"{f.name}: array has {m.ndim} dims, preset says {ax['dims']}")
            yield Frame(
                t=k * frame_period,
                rd=m,
                rd_axes=ax,
                meta={
                    "frame_number": k,
                    "file": f.name,
                    "preset": preset if isinstance(preset, str) else "custom",
                    "device_convention": "map dataset: axis order/flip/Doppler sign from preset, unproven",
                },
            )
