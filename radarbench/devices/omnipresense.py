"""OmniPreSense OPS241 / OPS242 / OPS243 radar sensors: serial text output (speed and range).

First principles: what these sensors send
-----------------------------------------
The OPS24x modules are small 24 GHz radars that do all the signal processing
on board and print *results* as text lines over USB/UART:

* **Doppler models** (OPS241-A, OPS242-A, OPS243-A) transmit an unmodulated
  tone (CW). The echo of a moving object comes back shifted by
  ``f_D = 2 v / lambda``; the module FFTs the signal and prints the speed.
  CW carries no timing mark, so these models **cannot measure range** - in
  radarbench their detections have ``range = nan``.
* **FMCW models** (OPS241-B) sweep the frequency and print the *range*
  (distance) of the strongest reflectors; the OPS243-C does both, one kind
  of report per line.

So this adapter is ``kind="speed"``: every report line becomes one
:class:`~radarbench.devices.Frame` whose ``detections`` are
:class:`radarbench.Detection` objects (range and/or velocity, the rest NaN).

Line formats handled (from the OmniPreSense API application note AN-010 and
the OPS243 datasheet; the exact combinations are set by sensor commands):

=====================  ====================================  ==================
setting                example line                          meaning
=====================  ====================================  ==================
default                ``1.23``                              speed, current unit
units on (``OU``)      ``"mps",1.23`` / ``"m",2.1``          unit token, value
time on (``OT``)       ``137.429,3.6``                       s.ms since power-on, value
magnitude on (``OM``)  ``"mps",843,1.23``                    magnitude(s) *before* value(s)
several objects        ``"mps",3.5,2.1``                     one value per object
JSON (``OJ``)          ``{"speed":"0.58","unit":"mps"}``     also "range", "magnitude",
                                                              "time", "direction", lists
=====================  ====================================  ==================

With magnitude on and several objects, this parser assumes all magnitudes come
first, then all values (as in the JSON list form); confirm on hardware.
Configuration replies such as ``{"Units":"m-per-sec"}`` are recognised and
skipped (returned as ``None``).

Units: speed ``mps``/``m-per-sec`` (UM), ``kmph``/``kph``/``km-per-hr`` (UK),
``mph`` (US), ``fps``/``ft-per-sec`` (UF), ``cmps``/``cm-per-sec`` (UC);
range ``m`` (uM), ``cm`` (uC), ``ft`` (uF), ``in`` (uI), ``yd`` (uY).
Everything is converted to m and m/s.

Sign convention: AN-010 does **not** state the sign of plain-number speed
output. It defines direction filters only (``R+`` inbound only, ``R-``
outbound only, ``R|`` both), and the AN-010-A JSON example pairs
``"direction":"inbound"`` with a positive speed. This adapter therefore
*infers* inbound (toward the sensor) = positive and outbound = negative,
consistent with that example and with community parsers. radarbench uses
+ = receding, so ``v_radarbench = -v_sensor * doppler_sign``. Because the sign is
inferred, not documented, ``doppler_sign`` exists to flip it. When a JSON line
carries an explicit ``"direction"``, that field sets the sign.

Magnitude with several objects: AN-010-AF says only that with ``OT`` and
``OM`` on "the data is provided as time, magnitude, speed", and that magnitude
"is reported before speed/range information". Whether several objects come
as ``m1, v1, m2, v2`` or as all magnitudes first is not stated. This parser
assumes magnitudes first (as in the JSON list form). That is unconfirmed.

Hardware status: ``hardware_verified = False`` - written from documentation
only. On real hardware check first: (1) walk away -> negative printed speed,
positive radarbench velocity; (2) the field order with ``OT`` + ``OU`` + ``OM``
all on, and with several objects (``O2``..``O9``); (3) the JSON key set of
your firmware.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Iterable, Iterator

from ..detection import Detection
from . import Adapter, Frame, register_device

OPS_FC = 24.125e9  # nominal carrier, OPS243 datasheet (24.0-24.25 GHz band)
DEVICE_CONVENTION = (
    "OPS24x text: + = inbound (toward the sensor), - = outbound; radarbench v = -v_sensor * doppler_sign"
)

SPEED_UNITS = {  # unit token -> metres per second per unit
    "mps": 1.0,
    "m/s": 1.0,
    "m-per-sec": 1.0,
    "ms": 1.0,
    "kmph": 1 / 3.6,
    "kph": 1 / 3.6,
    "km/h": 1 / 3.6,
    "kmh": 1 / 3.6,
    "km-per-hr": 1 / 3.6,
    "mph": 0.44704,
    "fps": 0.3048,
    "ft/s": 0.3048,
    "ft-per-sec": 0.3048,
    "cmps": 0.01,
    "cm/s": 0.01,
    "cm-per-sec": 0.01,
}
RANGE_UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "ft": 0.3048, "in": 0.0254, "yd": 0.9144}
_DIRECTION = {
    "inbound": 1.0,
    "+": 1.0,
    "toward": 1.0,
    "approaching": 1.0,
    "outbound": -1.0,
    "-": -1.0,
    "away": -1.0,
    "receding": -1.0,
}


def _unit_kind(tok: str):
    t = tok.strip().strip('"').strip().lower()
    if t in SPEED_UNITS:
        return "speed", SPEED_UNITS[t], t
    if t in RANGE_UNITS:
        return "range", RANGE_UNITS[t], t
    return None


def _as_list(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [float(x) for x in v]
    return [float(v)]


def _make_detections(kind, values, mags, doppler_sign, ranges=None):
    dets = []
    for i, val in enumerate(values):
        mag = mags[i] if i < len(mags) else float("nan")
        if kind == "speed":
            rng = ranges[i] if ranges and i < len(ranges) else float("nan")
            vel = -val * doppler_sign
        else:
            rng, vel = val, float("nan")
        dets.append(
            Detection(
                range=rng, velocity=vel, angle_deg=0.0, snr_db=float("nan"), power=mag, range_bin=-1, doppler_bin=-1
            )
        )
    return dets


def parse_ops_line(
    line,
    *,
    speed_unit: str = "mps",
    range_unit: str = "m",
    magnitude: bool = False,
    timestamps: bool = False,
    kind: str = "speed",
    doppler_sign: int = 1,
):
    """Parse one OPS24x output line.

    Returns ``None`` for blank lines and configuration replies, else a dict::

        {"kind": "speed"|"range"|"speed+range", "unit": str, "time": float|None,
         "values_si": [...] (signed as the sensor sent them, m/s or m),
         "magnitudes": [...], "detections": [Detection, ...], "raw": line}

    Keyword arguments describe what the sensor was told to print when the
    line itself does not say: ``speed_unit`` / ``range_unit`` (when ``OU`` is
    off), ``magnitude`` (``OM`` on), ``timestamps`` (``OT`` on), ``kind``
    ("speed" or "range" for unit-less plain numbers).
    """
    if doppler_sign not in (1, -1):
        raise ValueError("doppler_sign must be +1 or -1")
    if isinstance(line, (bytes, bytearray)):
        line = line.decode("ascii", errors="replace")
    s = line.strip()
    if not s:
        return None
    if s.startswith("{"):
        return _parse_json(s, speed_unit, range_unit, doppler_sign)

    toks = [t for t in re.split(r"[,\s]+", s) if t]
    unit_info = None
    nums = []
    for t in toks:
        u = _unit_kind(t) if not re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", t) else None
        if u is not None:
            unit_info = u
            continue
        try:
            nums.append(float(t))
        except ValueError:
            return None  # not a data line (banner, error text, ...)
    if not nums:
        return None
    if unit_info is None:
        if kind == "range":
            unit_info = ("range", RANGE_UNITS[range_unit.lower()], range_unit.lower())
        else:
            unit_info = ("speed", SPEED_UNITS[speed_unit.lower()], speed_unit.lower())
    k, factor, unit = unit_info
    t = None
    if timestamps:
        t, nums = nums[0], nums[1:]
    mags = []
    if magnitude:
        if len(nums) % 2:
            raise ValueError(f"magnitude mode expects magnitude/value pairs: {s!r}")
        h = len(nums) // 2
        mags, nums = nums[:h], nums[h:]
    vals = [v * factor for v in nums]
    return {
        "kind": k,
        "unit": unit,
        "time": t,
        "values_si": vals,
        "magnitudes": mags,
        "detections": _make_detections(k, vals, mags, doppler_sign),
        "raw": s,
    }


def _parse_json(s, speed_unit, range_unit, doppler_sign):
    try:
        d = json.loads(s)
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict):
        return None
    low = {str(k).lower(): v for k, v in d.items()}
    if "speed" not in low and "range" not in low:
        return None  # configuration reply ({"Units": ...}, {"Clock": ...}) or status message
    unit = str(low.get("unit", "")).strip().lower()
    t = low.get("time")
    t = float(t) if t is not None else None
    mags = _as_list(low.get("magnitude"))
    speeds = _as_list(low.get("speed"))
    ranges = _as_list(low.get("range"))
    if speeds:
        f = SPEED_UNITS.get(unit) or SPEED_UNITS.get(str(low.get("speedunit", speed_unit)).lower(), 1.0)
        speeds = [v * f for v in speeds]
        if "direction" in low:  # explicit direction: magnitude from speed, sign from direction
            sg = _DIRECTION.get(str(low["direction"]).strip().lower())
            if sg is not None:
                speeds = [abs(v) * sg for v in speeds]
    if ranges:
        f = (
            RANGE_UNITS.get(unit)
            if unit in RANGE_UNITS
            else RANGE_UNITS.get(str(low.get("rangeunit", range_unit)).lower(), 1.0)
        )
        ranges = [v * f for v in ranges]
    if speeds:
        kind = "speed+range" if ranges else "speed"
        dets = _make_detections("speed", speeds, mags, doppler_sign, ranges)
        vals = speeds
    else:
        kind, vals = "range", ranges
        dets = _make_detections("range", ranges, mags, doppler_sign)
    return {
        "kind": kind,
        "unit": unit,
        "time": t,
        "values_si": vals,
        "magnitudes": mags,
        "detections": dets,
        "raw": s,
        "json": d,
    }


def parse_ops_lines(lines: Iterable, *, clock=None, **kw) -> Iterator[Frame]:
    """Turn OPS24x text lines (a log file, a list, or a live stream) into Frames.

    ``t`` is the sensor's own time when printed (``OT`` / JSON "time"), else
    ``clock()`` if given (live streams), else the report index.
    """
    n = 0
    for line in lines:
        rep = parse_ops_line(line, **kw)
        if rep is None:
            continue
        if rep["time"] is not None:
            t, src = rep["time"], "sensor"
        elif clock is not None:
            t, src = clock(), "host"
        else:
            t, src = float(n), "index"
        meta = {
            "frame_number": n,
            "device_convention": DEVICE_CONVENTION,
            "report_kind": rep["kind"],
            "unit": rep["unit"],
            "values_sensor_si": rep["values_si"],
            "magnitudes": rep["magnitudes"],
            "t_source": src,
            "raw": rep["raw"],
            "snr_db_is": "none (NaN); magnitude, when printed, is in Detection.power",
        }
        yield Frame(t=float(t), detections=rep["detections"], meta=meta)
        n += 1


def stream_serial(
    port: str, baudrate: int = 57600, timeout: float = 1.0, max_lines: int | None = None, **kw
) -> Iterator[Frame]:
    """Read Frames live from a sensor on a serial port (needs ``pyserial``, imported here).

    The OPS243 datasheet gives 57600 baud as default (9600..115200 selectable);
    some models/firmware default to 19200 - pass ``baudrate`` to match yours.
    """
    import serial  # optional dependency (pyserial)

    def lines():
        with serial.Serial(port, baudrate=baudrate, timeout=timeout) as ser:
            count = 0
            while max_lines is None or count < max_lines:
                raw = ser.readline()
                if raw:
                    count += 1
                    yield raw

    yield from parse_ops_lines(lines(), clock=time.monotonic, **kw)


@register_device
class OmniPreSenseOPS(Adapter):
    """OmniPreSense OPS241/242/243 captured serial text log -> speed/range detections.

    Params (describe how the sensor was configured): ``speed_unit`` ("mps"),
    ``range_unit`` ("m"), ``magnitude`` (OM on), ``timestamps`` (OT on),
    ``kind`` ("speed" or "range" for plain unit-less numbers), ``doppler_sign``
    (+1; the sensor's + = inbound is converted to radarbench's + = receding).
    Live sensors: :func:`stream_serial`. Not yet checked on real hardware:
    see the module docstring.
    """

    name = "omnipresense-ops"
    description = "OmniPreSense OPS241/242/243 serial output log (plain or JSON), speed and range"
    kind = "speed"
    file_patterns = ("*.ops", "*.ops.txt", "*.ops.log")
    vendor_docs = (
        "https://omnipresense.com/wp-content/uploads/2026/09/AN-010-AF_API_Interface.pdf",
        "https://acroname.com/sites/default/files/assets/an-010-a_api-interface.pdf",
        "https://www.mouser.com/pdfDocs/OPS-DS-003-01_OPS243-Datasheet.pdf",
    )
    hardware_verified = False

    def open(
        self,
        path,
        speed_unit: str = "mps",
        range_unit: str = "m",
        magnitude: bool = False,
        timestamps: bool = False,
        kind: str = "speed",
        doppler_sign: int = 1,
        **_,
    ):
        with open(Path(path), encoding="ascii", errors="replace") as fh:
            yield from parse_ops_lines(
                fh,
                speed_unit=speed_unit,
                range_unit=range_unit,
                magnitude=magnitude,
                timestamps=timestamps,
                kind=kind,
                doppler_sign=doppler_sign,
            )


def speed_to_doppler_hz(v_mps: float, fc: float = OPS_FC) -> float:
    """Doppler shift (Hz) that a radial speed produces at the OPS carrier: ``2 v fc / c``."""
    return 2 * v_mps * fc / 299_792_458.0 if math.isfinite(v_mps) else float("nan")
