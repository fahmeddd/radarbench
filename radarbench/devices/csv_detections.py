"""Generic CSV detection-list reader (range, radial velocity, angles, SNR).

Format overview
---------------
Many on-board radar modules and user processing scripts write one row per
detection in a plain CSV file. With the default column names, a minimal file
looks like::

    frame,t,range_m,velocity_mps,azimuth_deg,elevation_deg,snr_db
    0,0.00,12.50,-3.20,4.5,0.0,18.2
    0,0.00,24.00,1.10,-8.0,0.0,14.7
    1,0.05,12.34,-3.20,4.5,0.0,18.5

Any subset of those columns may be present (as long as ``range_m`` or
``velocity_mps``, or their mapped names in ``columns``, exists). Missing
optional columns default as follows:

* ``frame`` / ``t``: if ``frame`` is absent, consecutive distinct ``t`` values
  form frames (or everything becomes frame ``0``); if ``t`` is absent, frame
  timestamps default to ``frame_index * frame_period`` (or ``float(frame)``).
* ``range_m``: ``nan`` (as for rangeless CW Doppler detections).
* ``velocity_mps``: ``nan``.
* ``azimuth_deg``: ``nan`` (the tracker then runs in range-only mode).
* ``elevation_deg``: ``0.0`` (horizontal plane).
* ``snr_db``: ``nan``, with ``meta["snr_db_is"] = "none (NaN)"`` added on each
  frame in accordance with the devices contract.

Sign & hardware check
---------------------
RadarBench defines **positive radial velocity as moving away (receding)**.
By default (``doppler_sign=+1``) the file is assumed to follow that convention;
pass ``doppler_sign=-1`` when your file records approaching targets as positive.
Azimuth is **positive to the right of boresight**; pass ``azimuth_sign=-1`` when
your file measures it counter-clockwise (positive to the left, as many vehicle
datasets do). ``hardware_verified = False``: check on real hardware exports that
receding objects yield positive velocity and that a target on the right reads a
positive azimuth.

RadarBench's own point clouds (``PointCloud.to_csv``, columns ``range``,
``velocity``, ``azimuth_deg``, ``time``, ...) are recognised and read directly.
Optional ``range_std`` / ``velocity_std`` columns (1-sigma, in the file's units)
are passed on to the tracker so it can weight each detection. Files written from
RadarBench's own pipeline (:func:`write_detections_csv`) carry its error bars,
which by default (since 17 Dec 2026) include a floor for the wander of a real
object's echo (0.35 m, 0.8 m/s; ``PipelineSettings.uncertainty_model="extended"``,
docs/validation.md section 13); detections made with ``uncertainty_model="crb"``
carry the old per-peak values (millimetres and mm/s on a strong echo).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, Iterator

from ..detection import Detection
from ..pointcloud import PointCloud
from . import Adapter, Frame, register_device

DEFAULT_COLUMNS = {
    "frame": "frame",
    "t": "t",
    "range_m": "range_m",
    "velocity_mps": "velocity_mps",
    "azimuth_deg": "azimuth_deg",
    "elevation_deg": "elevation_deg",
    "snr_db": "snr_db",
    "range_std": "range_std",
    "velocity_std": "velocity_std",
}

# Header names used when a default column is absent (RadarBench's own PointCloud.to_csv
# writes "range", "velocity" and "time").
_HEADER_FALLBACKS = {"range_m": ("range",), "velocity_mps": ("velocity",), "t": ("time",)}
_FRAMING_HEADERS = {"azimuth_deg", "frame", "t", "time"}

_COLUMN_ALIASES = {
    "range": "range_m",
    "velocity": "velocity_mps",
    "azimuth": "azimuth_deg",
    "elevation": "elevation_deg",
    "time": "t",
    "snr": "snr_db",
}

RANGE_UNITS = {
    "m": 1.0,
    "ft": 0.3048,
    "cm": 0.01,
    "mm": 0.001,
    "yd": 0.9144,
}

SPEED_UNITS = {
    "mps": 1.0,
    "m/s": 1.0,
    "kmh": 1.0 / 3.6,
    "km/h": 1.0 / 3.6,
    "kmph": 1.0 / 3.6,
    "mph": 0.44704,
    "fps": 0.3048,
    "cmps": 0.01,
}


def _resolve_columns(columns: dict[str, str | None] | None) -> dict[str, str | None]:
    resolved: dict[str, str | None] = dict(DEFAULT_COLUMNS)
    if columns:
        for key, col_name in columns.items():
            canonical = _COLUMN_ALIASES.get(key, key)
            if canonical not in resolved:
                raise ValueError(f"unknown column key {key!r}; expected one of {list(DEFAULT_COLUMNS)}")
            resolved[canonical] = col_name
    return resolved


def _parse_float(row: dict[str, str], col: str | None, default: float) -> float:
    if not col:
        return default
    raw = row.get(col)
    if raw is None:
        return default
    s = raw.strip()
    return float(s) if s else default


def _parse_int(value: str, fallback: int) -> int:
    s = value.strip()
    if not s:
        return fallback
    try:
        return int(s)
    except ValueError:
        return int(float(s))


@register_device
class CSVDetections(Adapter):
    """Generic CSV detection-list reader -> ``kind="points"`` frames.

    Not yet checked against a real radar's export (``hardware_verified = False``).
    The options are described in :meth:`open`.
    """

    name = "csv-detections"
    description = "Generic CSV detection list (range, velocity, angle, SNR per frame)"
    kind = "points"
    file_patterns = ("*.csv",)
    vendor_docs = ("https://www.rfc-editor.org/rfc/rfc4180",)
    hardware_verified = False

    def matches(self, path) -> bool:
        if not super().matches(path):
            return False
        p = Path(path)
        if not p.is_file():
            return False
        try:
            with p.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.reader(fh)
                for row in reader:
                    if not row or not any(cell.strip() for cell in row):
                        continue
                    headers = {cell.strip() for cell in row}
                    if "range_m" in headers or "velocity_mps" in headers:
                        return True
                    # Bare "range"/"velocity" names are common, so only claim them together
                    # with an angle or frame/time column (as in RadarBench's own exports).
                    return bool({"range", "velocity"} & headers) and bool(_FRAMING_HEADERS & headers)
        except (OSError, UnicodeError, csv.Error):
            return False
        return False

    def open(
        self,
        path,
        *,
        columns: dict[str, str | None] | None = None,
        range_unit: str = "m",
        speed_unit: str = "mps",
        doppler_sign: int = 1,
        azimuth_sign: int = 1,
        frame_period: float | None = None,
        **_,
    ) -> Iterator[Frame]:
        """Read the CSV file and yield one frame per ``frame`` (or per distinct ``t``).

        Parameters
        ----------
        columns : dict[str, str | None], optional
            Override default CSV column names (keys: ``frame``, ``t``, ``range_m``,
            ``velocity_mps``, ``azimuth_deg``, ``elevation_deg``, ``snr_db``,
            ``range_std``, ``velocity_std``).
        range_unit : str, default ``"m"``
            Range unit in the CSV (``"m"``, ``"ft"``, ``"cm"``, ``"mm"``, ``"yd"``).
        speed_unit : str, default ``"mps"``
            Speed unit in the CSV (``"mps"``, ``"kmh"``, ``"mph"``, ``"fps"``, ...).
        doppler_sign : {+1, -1}, default ``+1``
            Use ``+1`` when CSV velocity is already ``+ = receding``, or ``-1`` to
            negate CSV velocity (e.g. ``+ = approaching`` sensors).
        azimuth_sign : {+1, -1}, default ``+1``
            Use ``+1`` when CSV azimuth is positive to the right of boresight
            (RadarBench's convention), or ``-1`` when it is positive to the left.
        frame_period : float, optional
            Fallback seconds per frame when no ``t`` column is present.

        Yields
        ------
        Frame
            Detections and a point cloud for each frame.
        """
        ru = range_unit.strip().lower()
        su = speed_unit.strip().lower()
        if ru not in RANGE_UNITS:
            raise ValueError(f"unsupported range_unit {range_unit!r}; supported: {sorted(RANGE_UNITS)}")
        if su not in SPEED_UNITS:
            raise ValueError(f"unsupported speed_unit {speed_unit!r}; supported: {sorted(SPEED_UNITS)}")
        if doppler_sign not in (-1, 1):
            raise ValueError(f"doppler_sign must be +1 or -1, got {doppler_sign!r}")
        if azimuth_sign not in (-1, 1):
            raise ValueError(f"azimuth_sign must be +1 or -1, got {azimuth_sign!r}")

        range_scale = RANGE_UNITS[ru]
        speed_scale = SPEED_UNITS[su] * doppler_sign
        colmap = _resolve_columns(columns)

        with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                return
            fieldnames = [name.strip() for name in reader.fieldnames if name is not None]
            header_set = set(fieldnames)

            active = {k: (v if v in header_set else None) for k, v in colmap.items()}
            explicit = set(columns or {})
            for key, fallbacks in _HEADER_FALLBACKS.items():
                if active[key] is None and key not in explicit:
                    active[key] = next((h for h in fallbacks if h in header_set), None)
            if active["range_m"] is None and active["velocity_mps"] is None:
                raise ValueError(
                    f"CSV must contain at least {colmap['range_m']!r} or {colmap['velocity_mps']!r}; "
                    f"found columns {fieldnames}"
                )

            grouped: dict[object, list[tuple[float | None, Detection]]] = {}
            order: list[object] = []

            for raw_row in reader:
                row = {k.strip(): v for k, v in raw_row.items() if k is not None}
                if not any((v or "").strip() for v in row.values()):
                    continue

                t_val = _parse_float(row, active["t"], float("nan"))
                t_opt = t_val if math.isfinite(t_val) else None

                if active["frame"] is not None and (row.get(active["frame"]) or "").strip():
                    key: object = ("f", _parse_int(row[active["frame"]], 0))
                elif t_opt is not None:
                    key = ("t", t_opt)
                else:
                    key = ("f", 0)

                if key not in grouped:
                    grouped[key] = []
                    order.append(key)

                rng = _parse_float(row, active["range_m"], float("nan"))
                if math.isfinite(rng):
                    rng *= range_scale

                vel = _parse_float(row, active["velocity_mps"], float("nan"))
                if math.isfinite(vel):
                    vel *= speed_scale

                az = _parse_float(row, active["azimuth_deg"], float("nan"))
                if math.isfinite(az):
                    az *= azimuth_sign
                r_std = _parse_float(row, active["range_std"], float("nan"))
                v_std = _parse_float(row, active["velocity_std"], float("nan"))
                el = _parse_float(row, active["elevation_deg"], 0.0)
                snr = _parse_float(row, active["snr_db"], float("nan"))
                power = 10.0 ** (snr / 10.0) if math.isfinite(snr) else float("nan")

                grouped[key].append(
                    (
                        t_opt,
                        Detection(
                            range=rng,
                            velocity=vel,
                            angle_deg=az,
                            snr_db=snr,
                            power=power,
                            range_bin=-1,
                            doppler_bin=-1,
                            elevation_deg=el,
                            range_std=r_std * range_scale if math.isfinite(r_std) else None,
                            velocity_std=v_std * abs(speed_scale) if math.isfinite(v_std) else None,
                        ),
                    )
                )

        convention = (
            f"CSV detections ({range_unit}, {speed_unit}); "
            f"v_radarbench = v_csv * {SPEED_UNITS[su]:g} * ({doppler_sign:+d}); "
            f"azimuth_radarbench = azimuth_csv * ({azimuth_sign:+d})"
        )
        for idx, key in enumerate(order):
            items = grouped[key]
            dets = [d for _, d in items]
            frame_num = key[1] if key[0] == "f" else idx
            t_candidates = [tv for tv, _ in items if tv is not None]
            if t_candidates:
                t = sorted(t_candidates)[len(t_candidates) // 2]  # median: rows of one frame may differ slightly
            elif frame_period is not None:
                t = idx * float(frame_period)
            else:
                t = float(frame_num)

            meta = {
                "frame_number": frame_num,
                "device_convention": convention,
                "doppler_sign": doppler_sign,
                "azimuth_sign": azimuth_sign,
            }
            if active["snr_db"] is None or all(not math.isfinite(d.snr_db) for d in dets):
                meta["snr_db_is"] = "none (NaN)"

            yield Frame(
                t=float(t),
                points=PointCloud.from_detections(dets, t=float(t), frame=frame_num),
                detections=dets,
                meta=meta,
            )


def _format_float(value: float | None, *, empty_if_nonfinite: bool = True) -> str:
    if value is None:
        return ""
    val = float(value)
    if not math.isfinite(val):
        return "" if empty_if_nonfinite else "nan"
    return repr(val)


def _normalize_frame_item(
    idx: int,
    item,
    frame_period: float | None,
) -> tuple[int, float, list[Detection]]:
    if isinstance(item, Frame):
        frame_num = int(item.meta.get("frame_number", idx))
        return frame_num, float(item.t), list(item.detections or ())
    if hasattr(item, "detections"):
        t = idx * float(frame_period) if frame_period is not None else float(idx)
        return idx, t, list(item.detections or ())
    if isinstance(item, tuple) and len(item) == 2:
        t_raw, second = item
        dets = second.detections if hasattr(second, "detections") else second
        return idx, float(t_raw), list(dets or ())
    if isinstance(item, tuple) and len(item) == 3:
        frame_num, t_raw, third = item
        dets = third.detections if hasattr(third, "detections") else third
        return int(frame_num), float(t_raw), list(dets or ())
    raise TypeError(
        "each frame must be a (t, detections) pair, (frame, t, detections) triple, "
        f"Frame, or pipeline FrameResult; got {type(item).__name__}"
    )


def write_detections_csv(
    path,
    frames: Iterable,
    *,
    frame_period: float | None = None,
) -> Path:
    """Write radar detections to a CSV readable by the ``csv-detections`` adapter.

    The ``range_std`` / ``velocity_std`` columns (written when any detection has
    them) are the detections' own error bars. From :class:`~radarbench.RadarPipeline`
    with default settings they include the floors for a real object's wander
    (0.35 m, 0.8 m/s, added in quadrature; docs/validation.md section 13); with
    ``PipelineSettings(uncertainty_model="crb")`` they are the old per-peak values.

    Parameters
    ----------
    path : str or Path
        Destination CSV file path.
    frames : iterable
        Sequence of frames to write. Each entry may be a ``(t, detections)`` pair,
        a ``(t, FrameResult)`` pair, a ``(frame_number, t, detections)`` triple,
        a :class:`~radarbench.devices.Frame`, or a
        :class:`~radarbench.pipeline.FrameResult`.
    frame_period : float, optional
        Seconds per frame when ``frames`` holds bare ``FrameResult`` objects
        without timestamps (defaults to ``float(frame_index)``).

    Returns
    -------
    Path
        Path to the written CSV file.

    Notes
    -----
    The format has one row per detection, so a frame with no detections writes
    no row and is not returned when the file is read back. Its frame number is
    still skipped, so the gap is visible in ``frame_number``.
    """
    normalized = [_normalize_frame_item(idx, item, frame_period) for idx, item in enumerate(frames)]

    all_dets = [det for _, _, dets in normalized for det in dets]
    include_range_std = any(det.range_std is not None for det in all_dets)
    include_velocity_std = any(det.velocity_std is not None for det in all_dets)

    fieldnames = [
        "frame",
        "t",
        "range_m",
        "velocity_mps",
        "azimuth_deg",
        "elevation_deg",
        "snr_db",
    ]
    if include_range_std:
        fieldnames.append("range_std")
    if include_velocity_std:
        fieldnames.append("velocity_std")

    out_path = Path(path)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(fieldnames)
        for frame_num, t, dets in normalized:
            t_str = _format_float(t)
            for det in dets:
                row = [
                    str(frame_num),
                    t_str,
                    _format_float(det.range),
                    _format_float(det.velocity),
                    _format_float(det.angle_deg),
                    _format_float(det.elevation_deg, empty_if_nonfinite=False),
                    _format_float(det.snr_db),
                ]
                if include_range_std:
                    row.append(_format_float(det.range_std))
                if include_velocity_std:
                    row.append(_format_float(det.velocity_std))
                writer.writerow(row)
    return out_path
