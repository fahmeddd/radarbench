"""RadarSimPy bridge: process RadarSimPy simulations with RadarBench, and save them as recordings.

What RadarSimPy is, and why a bridge
------------------------------------
RadarSimPy (radarsimx.com) is a radar *simulator*. Its strength is the scene:
it can trace rays against 3-D models (a car, a person, a building as a mesh
file), so an echo has many scattering points, shadowing and multiple bounces,
which RadarBench's point-target simulator does not do. RadarBench's strength is
the other half: processing (range-Doppler, CFAR, angle, tracking), scoring
against truth, and comparing processing chains side by side in Studio.
This module connects the two **through data only**.

The licence boundary (important)
--------------------------------
RadarSimPy is GPL-3.0; RadarBench is MIT. RadarBench never imports RadarSimPy,
never contains or copies its code, and does not list it as a dependency. You
install RadarSimPy yourself and run it in *your own* script. This module only
reads what you hand it:

* the NumPy arrays in the dict that RadarSimPy's ``sim_radar`` returns, and
* plain attributes of your ``Radar`` object (``radar.transmitter.waveform_prop``,
  ``radar.receiver.bb_prop``...), read by name ("duck typing": anything with
  those attributes works), or a plain ``dict`` with the same settings.

Everything here was based on RadarSimPy's public documentation (URLs in
:data:`DOCS`), never from its source code.

Conventions found in the documentation, and what this module does
-----------------------------------------------------------------
1. **Data layout** (api/sim.html): ``baseband``, ``noise`` and ``interference``
   are ``[channels, pulses, samples]``; the first axis runs Frame -> Tx -> Rx with
   Rx fastest, so entry ``(k * M + m) * N + n`` is frame k, transmitter m,
   receiver n. RadarBench wants one ``(n_rx, n_pulses, n_fast)`` cube per frame;
   for TDM-MIMO the transmitters' chirps are interleaved along slow time in
   firing order (chirp ``p * M + slot``), see :class:`~radarbench.waveforms.TDMMIMO`.
   ``baseband`` is noise-free; ``noise`` is separate (user_guide/receiver.html),
   which is exactly what injection needs.
2. **Axes** (user_guide/coordinate_systems.html): RadarSimPy uses x forward
   (boresight), y LEFT, z up; azimuth positive toward +y (left). RadarBench uses
   x RIGHT, y boresight, z up; azimuth positive toward +x (right). So
   ``x_rb = -y_rs``, ``y_rb = x_rs``, ``z_rb = z_rs`` and ``azimuth_rb = -azimuth_rs``.
   An antenna element's RadarBench position ``(h, v)`` is ``(-y_rs, z_rs)``.
3. **Mixer and Doppler sign** (user_guide/doppler_convention.html): RadarSimPy
   mixes ``TX x conj(RX)``; a receding target has a *positive* baseband Doppler
   frequency (automotive convention). RadarBench's FMCW raw data is also the mixer
   output ``Tx * conj(Rx)`` (positive beat frequency, + velocity = receding),
   so **FMCW / TDM-MIMO data needs no change**: ``conjugate=False``,
   ``doppler_sign=+1``. RadarBench's CW and pulsed raw data are the echo itself
   (phase ``exp(-j 2 pi fc tau)``), the complex conjugate of ``TX x conj(RX)``, so
   **CW and pulsed data are conjugated**. Checked with
   :func:`radarbench.inject.suggest_convention` on data built from the documented
   signal model (tests/test_radarsimpy_adapter.py); run :func:`check_convention`
   on one of your own runs to confirm it on your RadarSimPy version.

So that every result reads the same everywhere: **velocity + = moving away**;
an approaching target reads negative.

What is supported
-----------------
==========================  =====================================================
RadarSimPy set-up            RadarBench waveform
==========================  =====================================================
linear up-chirp, 1 Tx        :class:`~radarbench.waveforms.FMCW`
linear up-chirp, M Tx with   :class:`~radarbench.waveforms.TDMMIMO`
evenly spaced ``delay``
linear up-chirp, M Tx all    :class:`~radarbench.waveforms.FMCW` on the M x N
at the same time             virtual array (each Tx-Rx pair is its own channel)
constant frequency           :class:`~radarbench.waveforms.CWDoppler` (pulses
                             back to back), or :class:`~radarbench.waveforms.Pulsed`
                             when you give the transmit ``pulse``
==========================  =====================================================

Not mapped (a clear error says so): down-chirps, non-linear sweeps, staggered
PRP, per-pulse frequency offsets, slow-time codes (CDM/DDM ``pulse_phs``),
range gating (``gate_delay``). ``hardware_verified = False``: nothing here has
been run against RadarSimPy itself; see :func:`check_convention`.
"""

from __future__ import annotations

import json
import math
import warnings
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from ..waveforms import FMCW, TDMMIMO, CWDoppler, PhaseCodedPulse, Pulsed, RectPulse
from ..waveforms.base import Waveform
from . import Adapter, Frame, register_device

__all__ = [
    "DOCS",
    "CONVENTIONS",
    "radarsimpy_params",
    "waveform_from_radarsimpy",
    "from_radarsimpy",
    "to_radarsimpy_layout",
    "truth_from_radarsimpy",
    "check_convention",
    "rs_to_rb",
    "rb_to_rs",
    "save_radarsimpy_recording",
    "read_radarsimpy_recording",
    "RadarSimPyRecording",
    "RadarSimPyFile",
]

DOCS = (
    "https://radarsimx.github.io/radarsimpy/api/sim.html",
    "https://radarsimx.github.io/radarsimpy/api/radar.html",
    "https://radarsimx.github.io/radarsimpy/user_guide/coordinate_systems.html",
    "https://radarsimx.github.io/radarsimpy/user_guide/doppler_convention.html",
    "https://radarsimx.github.io/radarsimpy/user_guide/system_model.html",
    "https://radarsimx.github.io/radarsimpy/user_guide/transmitter.html",
    "https://radarsimx.github.io/radarsimpy/user_guide/receiver.html",
)

CONVENTIONS = {
    "layout": "baseband/noise/interference [frame*tx*rx, pulses, samples]; first axis Frame -> Tx -> Rx, Rx fastest "
    "(api/sim.html)",
    "axes": "RadarSimPy x forward (boresight), y left, z up; RadarBench x right, y boresight, z up: "
    "x_rb = -y_rs, y_rb = x_rs, z_rb = z_rs, azimuth_rb = -azimuth_rs (user_guide/coordinate_systems.html)",
    "mixer": "TX x conj(RX); receding target -> positive baseband Doppler (user_guide/doppler_convention.html)",
    "FMCW": {"conjugate": False, "doppler_sign": 1},
    "TDM-MIMO FMCW": {"conjugate": False, "doppler_sign": 1},
    "CW Doppler": {"conjugate": True, "doppler_sign": 1},
    "Pulsed": {"conjugate": True, "doppler_sign": 1},
}
DEVICE_CONVENTION = (
    "RadarSimPy: x boresight, y left, z up; mixer TX*conj(RX), + Doppler = receding. "
    "Converted: x_rb=-y, y_rb=x; CW/pulsed conjugated"
)

PARAMS_FORMAT = "radarbench-radarsimpy-params"
RECORDING_FORMAT = "radarbench-radarsimpy-recording"
FORMAT_VERSION = 1
META_KEY = "radarsimpy_meta"


# ---------------------------------------------------------------------------------------------
# coordinates
# ---------------------------------------------------------------------------------------------
def rs_to_rb(p) -> np.ndarray:
    """RadarSimPy ``[x fwd, y left, z up]`` -> RadarBench ``[x right, y boresight, z up]`` (last axis)."""
    p = np.asarray(p, dtype=float)
    return np.stack([-p[..., 1], p[..., 0], p[..., 2]], axis=-1)


def rb_to_rs(p) -> np.ndarray:
    """RadarBench ``[x right, y boresight, z up]`` -> RadarSimPy ``[x fwd, y left, z up]``."""
    p = np.asarray(p, dtype=float)
    return np.stack([p[..., 1], -p[..., 0], p[..., 2]], axis=-1)


def _rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Body -> world rotation in RadarSimPy's frame: R = Rz(yaw) Ry(-pitch) Rx(roll) (coordinate_systems.html).

    Positive pitch is nose up: the body x axis (boresight) tilts toward +z.
    """
    y, p, r = (math.radians(float(a)) for a in (yaw_deg, pitch_deg, roll_deg))
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    q = -p
    ry = np.array([[math.cos(q), 0, math.sin(q)], [0, 1, 0], [-math.sin(q), 0, math.cos(q)]])
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return rz @ ry @ rx


# ---------------------------------------------------------------------------------------------
# reading the radar's settings (duck typing; RadarSimPy is never imported)
# ---------------------------------------------------------------------------------------------
def _get(obj, name, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _vec3(v, what: str, notes: list) -> list[float]:
    a = np.asarray(v if v is not None else (0.0, 0.0, 0.0), dtype=float)
    if a.size == 3:
        return [float(x) for x in a.ravel()]
    # time-varying (set_motion): keep the first value and say so
    a = a.reshape(3, -1) if a.shape[0] == 3 else a.reshape(-1, 3).T
    notes.append(f"{what} varies with time; the first value is used for truth")
    return [float(x) for x in a[:, 0]]


def _locations(v, default=((0.0, 0.0, 0.0),)) -> list[list[float]]:
    a = np.asarray(v if v is not None else default, dtype=float).reshape(-1, 3)
    return a.tolist()


def _pulse_from_mod(mod_t, amp, phs) -> dict | None:
    """A transmit pulse rebuilt using RadarSimPy's fast-time modulation arrays (mod_t, amp, phs in degrees).

    The documented model (user_guide/transmitter.html) holds each value until the next
    ``mod_t`` point. The transmitter is on where ``amp > 0``; that block must start at
    t = 0. Equal phases -> rectangular pulse; phase steps -> a phase code with chips
    as long as the shortest run of equal phase.
    """
    if mod_t is None or amp is None:
        return None
    t = np.asarray(mod_t, dtype=float)
    a = np.asarray(amp, dtype=float)
    ph = np.zeros_like(t) if phs is None else np.asarray(phs, dtype=float)
    if len(t) < 2 or len(a) != len(t) or len(ph) != len(t):
        raise ValueError("mod_t, amp and phs must have the same length (>= 2)")
    dt = float(t[1] - t[0])
    on = a > 0
    if on.all():
        return None  # always on: no pulse gating (CW / FMCW amplitude shaping is not modelled)
    n_on = int(np.argmin(on)) if on[0] else 0
    if n_on == 0 or on[n_on:].any():
        raise NotImplementedError("the transmit gate (amp > 0) must be one block starting at mod_t = 0")
    seg = ph[:n_on]
    if np.allclose(seg, seg[0]):
        return {"type": "rect", "width": n_on * dt}
    runs, k = [], 0
    while k < n_on:
        j = k
        while j < n_on and np.isclose(seg[j], seg[k]):
            j += 1
        runs.append(j - k)
        k = j
    chip = int(np.gcd.reduce(np.asarray(runs)))
    return {"type": "phase_code", "code_deg": [float(x) for x in seg[::chip]], "chip_width": chip * dt}


def _pulse_to_dict(pulse) -> dict | None:
    if pulse is None or isinstance(pulse, dict):
        return pulse
    if isinstance(pulse, RectPulse):
        return {"type": "rect", "width": float(pulse.width)}
    if isinstance(pulse, PhaseCodedPulse):
        return {
            "type": "phase_code",
            "code_deg": [math.degrees(np.angle(c)) for c in pulse.code],
            "chip_width": float(pulse.chip_width),
        }
    raise NotImplementedError(
        f"pulse {type(pulse).__name__}: RadarSimPy bridge maps rectangular and phase-coded "
        "constant-frequency pulses only"
    )


def _pulse_from_dict(d: dict | None):
    if d is None:
        return None
    if d["type"] == "rect":
        return RectPulse(float(d["width"]))
    if d["type"] == "phase_code":
        return PhaseCodedPulse(tuple(np.exp(1j * np.radians(np.asarray(d["code_deg"], float)))), float(d["chip_width"]))
    raise ValueError(f"unknown pulse type {d['type']!r}")


def _from_kwargs(d: dict, notes: list) -> dict:
    """Settings written the way you call RadarSimPy's constructors:
    ``{"transmitter": {f, t, pulses, prp, channels: [...]}, "receiver": {fs, bb_type, channels: [...]},
    "frame_time": ..., "location": ..., "speed": ..., "rotation": ...}``."""
    tx = d["transmitter"]
    rx = d.get("receiver", {})
    txch = tx.get("channels") or [{"location": (0, 0, 0)}]
    rxch = rx.get("channels") or [{"location": (0, 0, 0)}]
    mod_uniform = True
    pulse = None
    for ch in txch:
        pa, pp = ch.get("pulse_amp"), ch.get("pulse_phs")
        if pp is not None and np.any(np.asarray(pp, float) != 0):
            mod_uniform = False
        if pa is not None and np.ptp(np.asarray(pa, float)) > 0:
            mod_uniform = False
        p = _pulse_from_mod(ch.get("mod_t"), ch.get("amp"), ch.get("phs"))
        if p is not None:
            if pulse is not None and p != pulse:
                raise NotImplementedError("transmit channels use different pulses")
            pulse = p
    return {
        "f": tx["f"],
        "t": tx.get("t"),
        "pulses": tx.get("pulses", 1),
        "prp": tx.get("prp"),
        "f_offset": tx.get("f_offset"),
        "fs": rx["fs"],
        "bb_type": rx.get("bb_type", "complex"),
        "gate_delay": rx.get("gate_delay", 0.0),
        "tx_locations": _locations([c.get("location", (0, 0, 0)) for c in txch]),
        "tx_delays": [float(c.get("delay", 0.0)) for c in txch],
        "rx_locations": _locations([c.get("location", (0, 0, 0)) for c in rxch]),
        "tx_pulse_mod_uniform": mod_uniform,
        "pulse": pulse,
        "frame_times": d.get("frame_time", 0.0),
        "radar_location": d.get("location"),
        "radar_speed": d.get("speed"),
        "radar_rotation_deg": d.get("rotation"),
        "radar_rotation_rate_deg": d.get("rotation_rate"),
        "noise_std": d.get("noise_std"),
        "samples_per_pulse": d.get("samples_per_pulse"),
    }


def _from_object(radar, notes: list) -> dict:
    """Read a RadarSimPy ``Radar`` object (or anything with the same documented attributes)."""
    rp = _get(radar, "radar_prop", {}) or {}
    tx = _get(radar, "transmitter") or rp.get("transmitter")
    rx = _get(radar, "receiver") or rp.get("receiver")
    if tx is None or rx is None:
        raise TypeError(
            "expected a RadarSimPy Radar (with .transmitter and .receiver), a dict of its settings, "
            "or a RadarBench Waveform"
        )
    wp = _get(tx, "waveform_prop", {}) or {}
    tcp = _get(tx, "txchannel_prop", {}) or {}
    bb = _get(rx, "bb_prop", {}) or {}
    rcp = _get(rx, "rxchannel_prop", {}) or {}
    sp = _get(radar, "sample_prop", {}) or {}
    f = wp.get("f", _get(tx, "frequency"))
    t = wp.get("t")
    if t is None and _get(tx, "pulse_length") is not None:
        t = [0.0, float(_get(tx, "pulse_length"))]
    mod_uniform: bool | None = True
    pm = tcp.get("pulse_mod")
    if pm is not None:
        try:
            a = np.asarray(pm, dtype=complex)
            mod_uniform = bool(np.allclose(a, a.ravel()[0]))
        except (TypeError, ValueError):
            mod_uniform = None
            notes.append("txchannel_prop['pulse_mod'] could not be read: slow-time codes not checked")
    rot = rp.get("rotation")
    rot_deg = None if rot is None else np.degrees(np.asarray(rot, dtype=float))  # radar_prop stores radians
    rr = rp.get("rotation_rate")
    rr_deg = None if rr is None else np.degrees(np.asarray(rr, dtype=float))
    out = {
        "f": f,
        "t": t,
        "pulses": wp.get("pulses", _get(tx, "num_pulses", 1)),
        "prp": wp.get("prp"),
        "f_offset": wp.get("f_offset"),
        "fs": bb.get("fs", _get(rx, "sampling_rate")),
        "bb_type": bb.get("bb_type", "complex"),
        "gate_delay": bb.get("gate_delay", _get(rx, "gate_delay", 0.0)),
        "tx_locations": _locations(tcp.get("locations", _get(tx, "channel_locations"))),
        "tx_delays": tcp.get("delay"),
        "rx_locations": _locations(rcp.get("locations", _get(rx, "channel_locations"))),
        "tx_pulse_mod_uniform": mod_uniform,
        "pulse": None,
        "radar_location": rp.get("location"),
        "radar_speed": rp.get("speed"),
        "radar_rotation_deg": rot_deg,
        "radar_rotation_rate_deg": rr_deg,
        "noise_std": sp.get("noise"),
        "samples_per_pulse": sp.get("samples_per_pulse", _get(radar, "samples_per_pulse")),
        "frame_times": None,
    }
    ts = (_get(radar, "time_prop", {}) or {}).get("timestamp")
    out["_timestamp"] = ts
    return out


def _normalise(raw: dict, notes: list) -> dict:
    f = np.atleast_1d(np.asarray(raw["f"], dtype=float))
    t = raw.get("t")
    if t is None:
        raise ValueError("the waveform timing 't' is missing")
    t = np.atleast_1d(np.asarray(t, dtype=float))
    if f.size == 1:  # documented: a single f means [f, f]; a single t means [0, t]
        f = np.array([f[0], f[0]])
    if t.size == 1:
        t = np.array([0.0, t[0]])
    if f.size != t.size:
        raise ValueError(f"f ({f.size} points) and t ({t.size} points) must have the same length")
    pulse_length = float(t[-1] - t[0])
    pulses = int(raw.get("pulses") or 1)
    prp = raw.get("prp")
    prp = np.full(pulses, pulse_length) if prp is None else np.broadcast_to(np.asarray(prp, float), (pulses,))
    fs = float(raw["fs"])
    tx_loc = _locations(raw.get("tx_locations"))
    delays = raw.get("tx_delays")
    delays = [0.0] * len(tx_loc) if delays is None else [float(d) for d in np.atleast_1d(delays)]
    spp = raw.get("samples_per_pulse")
    spp = int(round(pulse_length * fs)) if spp is None else int(spp)
    fo = raw.get("f_offset")
    params = {
        "format": PARAMS_FORMAT,
        "version": FORMAT_VERSION,
        "f": f.tolist(),
        "t": t.tolist(),
        "pulses": pulses,
        "prp": float(prp[0]) if np.allclose(prp, prp[0], rtol=1e-12, atol=0) else prp.tolist(),
        "f_offset": None if fo is None or not np.any(np.asarray(fo, float) != 0) else np.asarray(fo, float).tolist(),
        "fs": fs,
        "bb_type": str(raw.get("bb_type") or "complex"),
        "gate_delay": float(raw.get("gate_delay") or 0.0),
        "tx_locations": tx_loc,
        "tx_delays": delays,
        "rx_locations": _locations(raw.get("rx_locations")),
        "tx_pulse_mod_uniform": raw.get("tx_pulse_mod_uniform", True),
        "samples_per_pulse": spp,
        "radar_location": _vec3(raw.get("radar_location"), "radar location", notes),
        "radar_speed": _vec3(raw.get("radar_speed"), "radar speed", notes),
        "radar_rotation_deg": _vec3(raw.get("radar_rotation_deg"), "radar rotation", notes),
        "radar_rotation_rate_deg": _vec3(raw.get("radar_rotation_rate_deg"), "radar rotation rate", notes),
        "noise_std": None if raw.get("noise_std") is None else float(np.ravel(raw["noise_std"])[0]),
        "pulse": _pulse_to_dict(raw.get("pulse")),
        "frame_times": [float(x) for x in np.atleast_1d(raw["frame_times"])]
        if raw.get("frame_times") is not None
        else [0.0],
        "notes": list(notes) + list(raw.get("notes") or []),
    }
    ts = raw.get("_timestamp")
    if ts is not None:  # frame start = first sample of (frame k, tx 0, rx 0) minus tx 0's delay and the gate
        ts = np.asarray(ts, dtype=float)
        per = len(tx_loc) * len(params["rx_locations"])
        if ts.ndim == 3 and ts.shape[0] % per == 0:
            params["frame_times"] = [
                float(ts[k * per, 0, 0] - delays[0] - params["gate_delay"]) for k in range(ts.shape[0] // per)
            ]
    return params


def radarsimpy_params(radar, *, pulse=None) -> dict:
    """The radar's settings as a plain, JSON-ready dict (RadarBench's own schema, documented in docs/radarsimpy.md).

    ``radar`` may be:

    * a RadarSimPy ``Radar`` object (read by attribute name, never imported);
    * the keyword arguments you gave RadarSimPy's constructors, as
      ``{"transmitter": {...}, "receiver": {...}, "frame_time": ..., ...}``
      (the most reliable form: these are documented constructor arguments);
    * a dict already in this schema (returned as a checked copy).

    ``pulse``: for a *pulsed* radar read from a ``Radar`` object, the transmit pulse
    (``RectPulse(width)`` or ``PhaseCodedPulse``), because the object's fast-time
    modulation store is not documented. From constructor kwargs it is read from
    ``mod_t``/``amp``/``phs`` automatically.
    """
    notes: list[str] = []
    if isinstance(radar, dict) and radar.get("format") == PARAMS_FORMAT:
        if int(radar.get("version", 1)) > FORMAT_VERSION:
            raise ValueError("these RadarSimPy settings were saved by a newer RadarBench: please upgrade")
        raw = dict(radar)
    elif isinstance(radar, dict) and isinstance(radar.get("transmitter"), dict):
        raw = _from_kwargs(radar, notes)
    elif isinstance(radar, dict) and "fs" in radar and "f" in radar:
        raw = dict(radar)
    else:
        raw = _from_object(radar, notes)
    if pulse is not None:
        raw["pulse"] = pulse
    return _normalise(raw, notes)


# ---------------------------------------------------------------------------------------------
# the plan: which RadarBench waveform, and how the channels are ordered
# ---------------------------------------------------------------------------------------------
@dataclass
class _Plan:
    waveform: Waveform
    family: str  # "FMCW", "TDM-MIMO FMCW", "CW Doppler", "Pulsed"
    mode: str  # "single", "simultaneous", "tdm"
    n_tx: int
    n_rx: int  # physical receivers
    slot_order: np.ndarray  # tx index firing in slot 0, 1, ...
    samples_per_pulse: int
    pulses: int
    notes: list = field(default_factory=list)

    @property
    def conjugate(self) -> bool:
        return bool(CONVENTIONS[self.family]["conjugate"])


def _hv(loc) -> np.ndarray:
    """RadarSimPy [x fwd, y left, z up] element locations -> RadarBench (h right, v up)."""
    a = np.asarray(loc, dtype=float).reshape(-1, 3)
    return np.column_stack([-a[:, 1], a[:, 2]])


def _tuple2(a) -> tuple:
    return tuple((float(h), float(v)) for h, v in np.asarray(a).reshape(-1, 2))


def _plan(params: dict) -> _Plan:
    p = params
    notes = list(p.get("notes") or [])
    f = np.asarray(p["f"], float)
    t = np.asarray(p["t"], float)
    pulse_length = float(t[-1] - t[0])
    pulses = int(p["pulses"])
    prp_all = np.broadcast_to(np.asarray(p["prp"], float), (pulses,))
    if not np.allclose(prp_all, prp_all[0], rtol=1e-9, atol=0):
        raise NotImplementedError(
            "staggered PRP (a different prp per pulse): the Doppler FFT needs evenly spaced "
            "pulses. Use one prp value, or process the pulses yourself"
        )
    prp = float(prp_all[0])
    if p.get("f_offset") is not None:
        raise NotImplementedError("per-pulse frequency offsets (f_offset): frequency hopping is not mapped")
    if abs(float(p.get("gate_delay") or 0.0)) > 0:
        raise NotImplementedError(
            "gate_delay != 0 (range gating) is not mapped: the beat frequency is then measured "
            "from the gate, and RadarBench's FMCW assumes it is measured from the radar"
        )
    if p.get("tx_pulse_mod_uniform") is False:
        raise NotImplementedError(
            "slow-time codes on the transmitters (pulse_phs / pulse_amp, e.g. CDM or DDM "
            "MIMO) are not mapped; TDM via per-channel 'delay' is"
        )
    fs = float(p["fs"])
    spp = int(p["samples_per_pulse"])
    cplx = str(p["bb_type"]).lower() == "complex"
    tx_hv = _hv(p["tx_locations"])
    rx_hv = _hv(p["rx_locations"])
    m_tx, n_rx = len(tx_hv), len(rx_hv)
    delays = np.asarray(p["tx_delays"], float)
    if len(delays) != m_tx:
        raise ValueError(f"{len(delays)} transmit delays for {m_tx} transmitters")
    along = np.concatenate([np.asarray(p["tx_locations"])[:, 0], np.asarray(p["rx_locations"])[:, 0]])
    if np.ptp(along) > 0:
        notes.append(
            f"antenna x (boresight) offsets up to {np.ptp(along) * 1e3:.2f} mm are ignored "
            "(they only shift each channel's range by half that)"
        )
    order = np.argsort(delays, kind="stable")
    if m_tx == 1:
        mode = "single"
    elif np.allclose(delays, delays[0], rtol=0, atol=1e-15):
        mode = "simultaneous"
        notes.append(
            "all transmitters fire together: each Tx-Rx pair is treated as its own virtual channel "
            "(RadarSimPy reports every pair separately)"
        )
    else:
        mode = "tdm"
    virt = (tx_hv[:, None, :] + rx_hv[None, :, :]).reshape(-1, 2)  # Tx-major, as RadarSimPy orders channels

    span = float(np.ptp(f))
    bw = float(f[-1] - f[0])
    linear = np.allclose(f, f[0] + (bw / pulse_length) * (t - t[0]), rtol=0, atol=1e-6 * max(span, 1.0))
    if span == 0.0:
        pulse = _pulse_from_dict(p.get("pulse"))
        if mode == "tdm":
            raise NotImplementedError(
                "TDM transmit delays with a constant-frequency (CW / pulsed) radar are not mapped"
            )
        if pulse is not None:
            if not cplx:
                raise NotImplementedError("pulsed radar with bb_type='real': RadarBench's Pulsed model is I/Q only")
            if abs(prp * fs - spp) > 1e-6 or abs(pulse_length - prp) > 1e-9 * prp:
                raise ValueError(
                    "pulsed radar: the receive window t must cover the whole prp (t = prp), as in "
                    "RadarSimPy's pulsed-radar guide, so samples_per_pulse = prp * fs"
                )
            wf = Pulsed(
                fc=float(f[0]),
                pulse=pulse,
                pri=prp,
                n_pulses=pulses,
                sample_rate=fs,
                n_rx=m_tx * n_rx,
                rx_positions=_tuple2(virt),
                blank_during_tx=False,
            )
            family = "Pulsed"
        else:
            if abs(prp * fs - spp) <= 1e-6:  # pulses back to back: one continuous stream
                rate, n = fs, pulses * spp
            elif spp == 1:
                rate, n = 1.0 / prp, pulses
            else:
                raise NotImplementedError(
                    "CW with gaps between pulses (prp * fs != samples per pulse, and more than "
                    "one sample per pulse): the samples are not evenly spaced"
                )
            wf = CWDoppler(
                fc=float(f[0]),
                sample_rate=rate,
                n_samples=n,
                n_rx=m_tx * n_rx,
                rx_positions=_tuple2(virt),
                complex_adc=cplx,
            )
            family = "CW Doppler"
    elif linear:
        if bw < 0:
            raise NotImplementedError(
                "down-chirp (f falls): RadarBench's FMCW model is an up-chirp. Simulate an "
                "up-chirp, or conjugate and reverse the data yourself and check with "
                "inject.suggest_convention"
            )
        if spp / fs > pulse_length * (1 + 1e-9):
            raise ValueError(f"samples_per_pulse / fs = {spp / fs:.6g} s is longer than the chirp {pulse_length:.6g} s")
        if mode == "tdm":
            d = delays[order]
            steps = np.diff(d)
            tc = float(steps[0])
            if not np.allclose(steps, tc, rtol=1e-9, atol=0) or tc <= 0:
                raise NotImplementedError(f"TDM transmit delays {delays.tolist()} are not evenly spaced")
            if abs(prp - m_tx * tc) > 1e-9 * prp:
                raise NotImplementedError(
                    f"TDM: prp ({prp:.6g} s) must be n_tx x the delay step ({m_tx} x {tc:.6g} s) "
                    "so every chirp starts one step after the previous one"
                )
            if tc < pulse_length * (1 - 1e-9):
                raise ValueError("TDM: the delay step is shorter than the chirp: transmitters overlap")
            base = FMCW(
                fc=float(f[0]),
                bandwidth=bw,
                chirp_duration=pulse_length,
                sample_rate=fs,
                n_samples=spp,
                n_chirps=pulses * m_tx,
                idle_time=max(tc - pulse_length, 0.0),
                n_rx=n_rx,
                rx_positions=_tuple2(rx_hv),
                complex_adc=cplx,
            )
            wf = TDMMIMO(base=base, tx_positions=_tuple2(tx_hv[order]))
            family = "TDM-MIMO FMCW"
        else:
            wf = FMCW(
                fc=float(f[0]),
                bandwidth=bw,
                chirp_duration=pulse_length,
                sample_rate=fs,
                n_samples=spp,
                n_chirps=pulses,
                idle_time=prp - pulse_length,
                n_rx=m_tx * n_rx,
                rx_positions=_tuple2(virt),
                complex_adc=cplx,
            )
            family = "FMCW"
    else:
        raise NotImplementedError(
            "the frequency sweep (f, t) is neither constant nor one linear ramp (e.g. a "
            "chirped pulse that sweeps then holds, or a non-linear FM): not mapped"
        )
    return _Plan(wf, family, mode, m_tx, n_rx, order, spp, pulses, notes)


def _plan_from_waveform(wf: Waveform) -> _Plan:
    """The layout implied by a RadarBench waveform (Tx in index order, as RadarSimPy would number them)."""
    if isinstance(wf, TDMMIMO):
        if wf.base.chirps_reversed:
            raise ValueError("pass the waveform without chirps_reversed; use doppler_sign=-1 to flip")
        return _Plan(
            wf,
            "TDM-MIMO FMCW",
            "tdm",
            wf.n_tx,
            wf.base.n_rx,
            np.arange(wf.n_tx),
            wf.base.n_samples,
            wf.base.n_chirps // wf.n_tx,
        )
    if isinstance(wf, FMCW):
        if wf.chirps_reversed:
            raise ValueError("pass the waveform without chirps_reversed; use doppler_sign=-1 to flip")
        return _Plan(wf, "FMCW", "single", 1, wf.n_rx, np.arange(1), wf.n_samples, wf.n_chirps)
    if isinstance(wf, CWDoppler):
        return _Plan(wf, "CW Doppler", "single", 1, wf.n_rx, np.arange(1), 0, 0)
    if isinstance(wf, Pulsed):
        return _Plan(wf, "Pulsed", "single", 1, wf.n_rx, np.arange(1), len(wf.fast_time()), wf.n_pulses)
    raise NotImplementedError(f"{type(wf).__name__}: the RadarSimPy bridge maps FMCW, TDM-MIMO FMCW, CW and pulsed")


def _get_plan(radar_or_waveform, pulse=None) -> _Plan:
    if isinstance(radar_or_waveform, Waveform):
        return _plan_from_waveform(radar_or_waveform)
    if isinstance(radar_or_waveform, _Plan):
        return radar_or_waveform
    return _plan(radarsimpy_params(radar_or_waveform, pulse=pulse))


def _flipped(wf: Waveform) -> Waveform:
    """The waveform describing data whose slow-time rows were reversed (doppler_sign=-1)."""
    if isinstance(wf, TDMMIMO):  # reversing the chirps also reverses the transmitters' firing order
        return TDMMIMO(
            base=replace(wf.base, chirps_reversed=not wf.base.chirps_reversed), tx_positions=_tuple2(wf.tx_pos[::-1])
        )
    if isinstance(wf, FMCW):
        return replace(wf, chirps_reversed=not wf.chirps_reversed)
    return wf


def waveform_from_radarsimpy(radar, *, pulse=None, doppler_sign: int = 1) -> Waveform:
    """The RadarBench waveform equivalent to a RadarSimPy radar (same fc, chirp, timing, fs, samples, ADC, antennas).

    ``radar``: a RadarSimPy ``Radar`` object, its constructor kwargs as a dict, or a
    :func:`radarsimpy_params` dict (see that function). ``pulse`` marks a
    constant-frequency radar as pulsed (see :func:`radarsimpy_params`).
    ``doppler_sign=-1`` returns the waveform that matches data converted with
    ``doppler_sign=-1`` (rows reversed).

    Mapping (first principles): the chirp starts at ``f[0]`` and sweeps ``f[-1] - f[0]``
    in ``t[-1] - t[0]`` seconds; the ADC takes ``samples_per_pulse`` samples at ``fs``
    from the chirp start; chirps repeat every ``prp``, so the idle time is
    ``prp - chirp``. With TDM (transmit ``delay`` = 0, Tc, 2 Tc, ...) the
    transmitters take turns every ``Tc = prp / n_tx``. Antenna positions are
    converted to RadarBench's (right, up) plane: ``h = -y_rs``, ``v = z_rs``.
    """
    _check_sign(doppler_sign)
    wf = _plan(radarsimpy_params(radar, pulse=pulse)).waveform
    return _flipped(wf) if doppler_sign == -1 else wf


def _check_sign(s):
    if s not in (1, -1):
        raise ValueError("doppler_sign must be +1 or -1")


# ---------------------------------------------------------------------------------------------
# data conversion
# ---------------------------------------------------------------------------------------------
def _reorder(bb: np.ndarray, plan: _Plan) -> np.ndarray:
    """RadarSimPy [frame*tx*rx, pulses, samples] -> RadarBench (frames, n_rx, n_pulses, n_fast). No sign changes."""
    bb = np.asarray(bb)
    if bb.ndim != 3:
        raise ValueError(f"expected RadarSimPy's [channels, pulses, samples] array, got shape {bb.shape}")
    per = plan.n_tx * plan.n_rx
    if bb.shape[0] % per:
        raise ValueError(
            f"the first axis ({bb.shape[0]}) is not a whole number of frames of {plan.n_tx} Tx x "
            f"{plan.n_rx} Rx = {per} channels"
        )
    k = bb.shape[0] // per
    _, n_p, n_s = bb.shape
    x = bb.reshape(k, plan.n_tx, plan.n_rx, n_p, n_s)
    if plan.mode == "tdm":
        x = x[:, plan.slot_order]  # tx in firing order
        out = x.transpose(0, 2, 3, 1, 4).reshape(k, plan.n_rx, n_p * plan.n_tx, n_s)  # chirp = pulse * M + slot
    elif plan.family == "CW Doppler":
        out = x.reshape(k, per, n_p * n_s, 1)  # back-to-back pulses form one continuous stream
    else:
        out = x.reshape(k, per, n_p, n_s)
    if out.shape[1:] != tuple(plan.waveform.raw_shape):
        raise ValueError(
            f"RadarSimPy data gives cubes of {out.shape[1:]} but the waveform expects "
            f"{plan.waveform.raw_shape}: is this the same radar?"
        )
    return out


def to_radarsimpy_layout(raw: np.ndarray, radar_or_waveform, *, pulse=None) -> np.ndarray:
    """The inverse of the layout part of :func:`from_radarsimpy`: RadarBench cubes -> RadarSimPy ``[ch, pulses, samples]``.

    ``raw`` is ``(n_rx, n_pulses, n_fast)`` or ``(frames, n_rx, n_pulses, n_fast)``
    in RadarBench's layout. The phase convention is changed too (CW and pulsed are
    conjugated), so the result is what RadarSimPy would have returned. Handy to
    compare the two simulators on equal terms.
    """
    plan = _get_plan(radar_or_waveform, pulse)
    x = np.asarray(raw)
    if x.ndim == 3:
        x = x[None]
    k = x.shape[0]
    m, n = plan.n_tx, plan.n_rx
    if plan.mode == "tdm":
        n_p = x.shape[2] // m
        y = x.reshape(k, n, n_p, m, x.shape[3]).transpose(0, 3, 1, 2, 4)  # (k, slot, rx, p, s)
        z = np.empty_like(y)
        z[:, plan.slot_order] = y
        out = z.reshape(k * m * n, n_p, x.shape[3])
    elif plan.family == "CW Doppler":
        spp = plan.samples_per_pulse or 1
        out = x.reshape(k * x.shape[1], x.shape[2] // spp, spp)
    else:
        out = x.reshape(k * x.shape[1], x.shape[2], x.shape[3])
    return np.conj(out) if plan.conjugate else out.copy()


def from_radarsimpy(
    result,
    radar_or_waveform,
    *,
    frame: int | None = None,
    add_noise: bool = False,
    add_interference: bool = False,
    doppler_sign: int = 1,
    conjugate: bool | None = None,
    pulse=None,
    check_target=None,
):
    """Turn RadarSimPy's ``sim_radar`` output into RadarBench raw cubes: returns ``(raw, waveform)``.

    Parameters
    ----------
    result : the dict returned by RadarSimPy's ``sim_radar`` (``baseband`` required;
        ``noise`` / ``interference`` used when asked), or a bare ``baseband`` array.
    radar_or_waveform : your RadarSimPy ``Radar`` object (or its settings dict, see
        :func:`radarsimpy_params`), or a RadarBench waveform you built to match it.
    frame : None -> all frames, ``raw`` is ``(n_frames, n_rx, n_pulses, n_fast)``;
        an int -> that frame only, ``(n_rx, n_pulses, n_fast)``.
    add_noise, add_interference : add RadarSimPy's separate ``noise`` /
        ``interference`` arrays. RadarSimPy keeps the echo noise-free; leave both off
        when you will *inject* the echo into another recording.
    doppler_sign : +1 (default) applies the documented conventions only; -1 also
        negates every velocity (rows reversed, waveform adjusted), like every
        RadarBench reader's switch.
    conjugate : override the documented phase convention (None = documented:
        False for FMCW / TDM-MIMO, True for CW / pulsed).
    check_target : optional RadarBench :class:`~radarbench.simulate.Target`, the truth
        of ONE dominant target at the centre of the first frame's dwell (e.g. from
        :func:`truth_from_radarsimpy`). Runs :func:`check_convention` and warns if
        the data disagrees with the documented conventions.

    Returns
    -------
    raw : numpy.ndarray in RadarBench layout and conventions (velocity + = away).
    waveform : the matching RadarBench waveform (process ``raw`` with it).
    """
    _check_sign(doppler_sign)
    plan = _get_plan(radar_or_waveform, pulse)
    if isinstance(result, dict):
        bb = np.asarray(result["baseband"])
        if add_noise:
            if result.get("noise") is None:
                raise ValueError("add_noise=True but the result has no 'noise' array")
            bb = bb + np.asarray(result["noise"])
        if add_interference:
            if result.get("interference") is None:
                raise ValueError(
                    "add_interference=True but the result has no 'interference' array "
                    "(sim_radar returns one only when called with interf=...)"
                )
            bb = bb + np.asarray(result["interference"])
    else:
        bb = np.asarray(result)
    if np.iscomplexobj(bb) and not plan.waveform.complex_adc:
        if np.max(np.abs(bb.imag), initial=0.0) > 1e-9 * max(np.max(np.abs(bb.real), initial=0.0), 1e-300):
            raise ValueError("complex data, but the radar has bb_type='real'")
        bb = bb.real
    raw = _reorder(bb, plan)
    conj = plan.conjugate if conjugate is None else bool(conjugate)
    if conj and np.iscomplexobj(raw):
        raw = np.conj(raw)
    if check_target is not None:
        check_convention(raw[0], plan, check_target, warn=True)
    wf = plan.waveform
    if doppler_sign == -1:
        raw = raw[..., ::-1, :]
        wf = _flipped(wf)
    if frame is not None:
        raw = raw[frame]
    return np.ascontiguousarray(raw), wf


def check_convention(raw_or_result, radar_or_waveform, target, *, warn: bool = True, pulse=None) -> dict:
    """Self-check: does one known target land at its true range AND velocity (and angle) after conversion?

    ``raw_or_result`` is a converted cube (from :func:`from_radarsimpy`, frame 0) or
    a ``sim_radar`` result dict (converted here with the documented conventions).
    ``target`` is the truth at the dwell centre (velocity + = away), e.g. from
    :func:`truth_from_radarsimpy`; give it a clearly non-zero velocity and, with
    several receivers, a non-zero angle.

    Runs :func:`radarbench.inject.suggest_convention` on the converted data. If the
    documented conventions are right it returns ``conjugate=False, doppler_sign=+1``
    (nothing more to fix) and ``ok=True``. Otherwise ``ok=False`` and the dict says
    which extra change would fit (pass it as ``conjugate=`` / ``doppler_sign=`` to
    :func:`from_radarsimpy`, and please report it). For TDM-MIMO the check uses the
    first transmitter's chirps only (a plain FMCW cube).
    """
    from ..inject import suggest_convention

    plan = _get_plan(radar_or_waveform, pulse)
    if isinstance(raw_or_result, dict):
        raw, _ = from_radarsimpy(raw_or_result, plan, frame=0)
    else:
        raw = np.asarray(raw_or_result)
        if raw.ndim == 4:
            raw = raw[0]
        if raw.shape != tuple(plan.waveform.raw_shape):
            raise ValueError(
                f"cube {raw.shape} is not a converted frame {plan.waveform.raw_shape}: pass the "
                "sim_radar result dict, or the output of from_radarsimpy"
            )
    wf = plan.waveform
    cube = raw
    if isinstance(wf, TDMMIMO):  # slot 0 only: a plain FMCW radar with one transmitter
        b = wf.base
        cube = raw[:, 0 :: wf.n_tx, :]
        wf = replace(
            b,
            n_chirps=b.n_chirps // wf.n_tx,
            idle_time=wf.pri - b.chirp_duration,
            rx_positions=_tuple2(b.positions + wf.tx_pos[0]),
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sug = suggest_convention(cube, wf, target)
    sug["ok"] = bool(sug["conjugate"] is False and sug["doppler_sign"] == 1 and not sug["ambiguous"])
    sug["family"] = plan.family
    if warn and not sug["ok"]:
        if sug["ambiguous"]:
            warnings.warn(
                "RadarSimPy convention check is ambiguous: use a target with a clearly non-zero velocity, "
                "away from half the maximum range, at a non-zero angle",
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"RadarSimPy data does not match the documented conventions for {plan.family}: it fits "
                f"with an extra conjugate={sug['conjugate']}, doppler_sign={sug['doppler_sign']}. "
                "Pass these to from_radarsimpy and please report your RadarSimPy version",
                stacklevel=2,
            )
    return sug


# ---------------------------------------------------------------------------------------------
# truth
# ---------------------------------------------------------------------------------------------
def truth_from_radarsimpy(
    targets: Sequence[dict], radar, t: float | None = None, *, frame: int = 0, pulse=None
) -> list:
    """RadarSimPy target dicts -> RadarBench :class:`~radarbench.simulate.Target` truth (range, velocity, angles).

    ``targets``: the dicts you gave ``sim_radar`` (point targets: ``location``, ``speed``,
    ``rcs`` in dBsm; mesh targets: their ``location``/``speed`` are used, i.e. the
    model's origin, not its exact scattering centre). Locations must be constant
    3-vectors (not time arrays).

    ``t``: the time of the truth; default the centre of frame ``frame``'s dwell
    (what a range-Doppler estimate measures). Geometry: positions relative to the
    radar (which may move with ``speed``), rotated into the radar's body frame
    (yaw, pitch, roll), then turned into RadarBench axes. Velocity is radial,
    + = moving away from the radar.
    """
    from ..simulate import CartesianTarget

    params = radarsimpy_params(radar, pulse=pulse)
    plan = _plan(params)
    if t is None:
        t = params["frame_times"][frame] + plan.waveform.dwell_time / 2
    if np.any(np.asarray(params["radar_rotation_rate_deg"]) != 0):
        warnings.warn("the radar rotates (rotation_rate != 0): truth uses the attitude at t = 0", stacklevel=2)
    rot = _rotation_matrix(*params["radar_rotation_deg"])
    r_loc = np.asarray(params["radar_location"]) + np.asarray(params["radar_speed"]) * t
    out = []
    for i, tg in enumerate(targets):
        loc = np.asarray(tg["location"], dtype=float)
        if loc.size != 3:
            raise ValueError(f"target {i}: location must be a constant [x, y, z] (time arrays are not supported here)")
        spd = np.asarray(tg.get("speed", (0.0, 0.0, 0.0)), dtype=float)
        rel = rot.T @ (loc + spd * t - r_loc)
        vrel = rot.T @ (spd - np.asarray(params["radar_speed"]))
        p_rb, v_rb = rs_to_rb(rel), rs_to_rb(vrel)
        rcs_db = tg.get("rcs")
        ct = CartesianTarget(
            x=p_rb[0],
            y=p_rb[1],
            z=p_rb[2],
            vx=v_rb[0],
            vy=v_rb[1],
            vz=v_rb[2],
            rcs=1.0 if rcs_db is None else 10 ** (float(rcs_db) / 10),
            label=str(tg.get("label", tg.get("model", f"radarsimpy_{i}"))),
        )
        out.append(ct.at(0.0))
    return out


# ---------------------------------------------------------------------------------------------
# recordings (.rsim.npz)
# ---------------------------------------------------------------------------------------------
def _target_to_json(tg) -> dict:
    return {
        "range": float(tg.range),
        "velocity": float(tg.velocity),
        "angle_deg": float(tg.angle_deg),
        "elevation_deg": float(tg.elevation_deg),
        "rcs": float(tg.rcs),
        "label": str(tg.label),
    }


def save_radarsimpy_recording(
    path, result, radar, *, targets: Sequence[dict] | None = None, truth=None, pulse=None, notes: str = ""
) -> Path:
    """Save a RadarSimPy run as a RadarBench-readable ``.rsim.npz`` (arrays + JSON settings; no pickles).

    ``result``: the ``sim_radar`` dict; ``baseband``, and ``noise``/``interference``
    when present, are stored as they are (RadarSimPy layout). ``radar``: your
    ``Radar`` object or its settings dict. Truth (optional, lets Studio score the
    run): ``targets`` (the RadarSimPy target dicts; truth is computed per frame at
    the dwell centre) or ``truth`` (RadarBench Targets: one list for all frames, or
    one list per frame). The file opens with
    ``radarbench.devices.open_recording(path)`` and in Studio's "Open recording".
    """
    params = radarsimpy_params(radar, pulse=pulse)
    plan = _plan(params)  # fail now, not when someone opens the file
    bb = np.asarray(result["baseband"] if isinstance(result, dict) else result)
    n_frames = _reorder(bb, plan).shape[0]
    if len(params["frame_times"]) != n_frames:
        if len(params["frame_times"]) == 1 and n_frames > 1:
            raise ValueError(
                f"{n_frames} frames but only one frame time is known: pass the radar object (its "
                "timestamps give the frame times) or 'frame_time' in the settings dict"
            )
        raise ValueError(f"{n_frames} frames but {len(params['frame_times'])} frame times")
    per_frame = None
    if targets is not None:
        per_frame = [
            [_target_to_json(x) for x in truth_from_radarsimpy(targets, params, frame=k)] for k in range(n_frames)
        ]
    elif truth is not None:
        tl = list(truth)
        lists = tl if tl and isinstance(tl[0], (list, tuple)) else [tl] * n_frames
        per_frame = [[_target_to_json(x) for x in fr] for fr in lists]
    meta = {
        "format": RECORDING_FORMAT,
        "version": FORMAT_VERSION,
        "params": params,
        "truth": per_frame,
        "notes": notes,
        "conventions": CONVENTIONS,
        "sources": list(DOCS),
    }
    arrays = {"baseband": bb}
    if isinstance(result, dict):
        for k in ("noise", "interference"):
            if result.get(k) is not None:
                arrays[k] = np.asarray(result[k])
    p = Path(path)
    if not p.name.lower().endswith(".npz"):
        p = p.with_name(p.name + ".rsim.npz")
    text = json.dumps(meta)
    np.savez_compressed(p, **arrays, **{META_KEY: np.frombuffer(text.encode("utf-8"), dtype=np.uint8)})
    return p


@dataclass
class RadarSimPyRecording:
    """A RadarSimPy run read from ``.rsim.npz``: the arrays (RadarSimPy layout), settings and truth."""

    params: dict
    baseband: np.ndarray
    noise: np.ndarray | None = None
    interference: np.ndarray | None = None
    truth: list | None = None  # per frame: list of RadarBench Targets (dwell centre)
    notes: str = ""

    @property
    def result(self) -> dict:
        """The arrays as a ``sim_radar``-style dict."""
        return {"baseband": self.baseband, "noise": self.noise, "interference": self.interference}

    @property
    def n_frames(self) -> int:
        return _reorder(self.baseband, _plan(self.params)).shape[0]

    def waveform(self, doppler_sign: int = 1) -> Waveform:
        return waveform_from_radarsimpy(self.params, doppler_sign=doppler_sign)

    def frames(
        self, *, add_noise: bool = True, add_interference: bool = True, doppler_sign: int = 1
    ) -> Iterator[Frame]:
        """Yield RadarBench :class:`~radarbench.devices.Frame` objects (``t`` = frame start)."""
        res = {
            "baseband": self.baseband,
            "noise": self.noise if add_noise else None,
            "interference": self.interference if add_interference else None,
        }
        raw, wf = from_radarsimpy(
            res,
            self.params,
            add_noise=add_noise and self.noise is not None,
            add_interference=add_interference and self.interference is not None,
            doppler_sign=doppler_sign,
        )
        for k in range(raw.shape[0]):
            meta: dict[str, Any] = {
                "frame_number": k,
                "device_convention": DEVICE_CONVENTION,
                "radarsimpy_params": self.params,
                "doppler_sign": doppler_sign,
            }
            if self.truth is not None:  # physical truth: a deliberate doppler_sign=-1 then shows up as -v errors
                meta["truth"] = list(self.truth[k])
            yield Frame(t=float(self.params["frame_times"][k]), raw=raw[k], waveform=wf, meta=meta)


def _read_meta(z) -> dict:
    meta = json.loads(bytes(np.asarray(z[META_KEY], dtype=np.uint8)).decode("utf-8"))
    if meta.get("format") != RECORDING_FORMAT:
        raise ValueError("not a RadarBench RadarSimPy recording")
    if int(meta.get("version", 1)) > FORMAT_VERSION:
        raise ValueError("this .rsim.npz was written by a newer RadarBench: please upgrade")
    return meta


def read_radarsimpy_recording(path) -> RadarSimPyRecording:
    """Read a file written by :func:`save_radarsimpy_recording` (``allow_pickle=False``: opening runs no code)."""
    from ..simulate import Target

    with np.load(path, allow_pickle=False) as z:
        if META_KEY not in z.files:
            raise ValueError(f"{Path(path).name} has no {META_KEY!r} entry: not a RadarSimPy recording")
        meta = _read_meta(z)
        get = lambda k: np.asarray(z[k]) if k in z.files else None
        bb, noise, interf = get("baseband"), get("noise"), get("interference")
    truth = None
    if meta.get("truth") is not None:
        truth = [
            [
                Target(
                    d["range"],
                    d["velocity"],
                    d["angle_deg"],
                    rcs=d["rcs"],
                    label=d["label"],
                    elevation_deg=d["elevation_deg"],
                )
                for d in fr
            ]
            for fr in meta["truth"]
        ]
    return RadarSimPyRecording(meta["params"], bb, noise, interf, truth, meta.get("notes", ""))


@register_device
class RadarSimPyFile(Adapter):
    """RadarSimPy simulation saved with :func:`save_radarsimpy_recording` (``.rsim.npz``).

    Raw frames in RadarBench layout and conventions, with the matching waveform
    and (when saved) truth, so Studio can process and score RadarSimPy runs like any
    recording. Params: ``add_noise`` (True: add RadarSimPy's separate noise array),
    ``add_interference`` (True), ``doppler_sign`` (+1; -1 negates velocities).
    Based on RadarSimPy's documentation only (``vendor_docs``); RadarSimPy is
    never imported. ``hardware_verified = False``: the conventions were checked on
    data built from the documented signal model; confirm on your own run with
    :func:`check_convention`.
    """

    name = "radarsimpy"
    description = "RadarSimPy simulation saved by RadarBench (.rsim.npz)"
    kind = "raw"
    file_patterns = ("*.rsim.npz", "*.npz")
    vendor_docs = DOCS
    hardware_verified = False

    def matches(self, path) -> bool:
        """Claim an .npz only if it holds the RadarSimPy metadata entry (reads the zip directory only)."""
        name = Path(path).name.lower()
        if not name.endswith(".npz") or name.endswith(".orad.npz"):
            return False
        try:
            with zipfile.ZipFile(path) as zf:
                return f"{META_KEY}.npy" in zf.namelist()
        except (OSError, zipfile.BadZipFile):
            return False

    def open(self, path, add_noise: bool = True, add_interference: bool = True, doppler_sign: int = 1, **_):
        _check_sign(doppler_sign)
        rec = read_radarsimpy_recording(path)
        yield from rec.frames(add_noise=add_noise, add_interference=add_interference, doppler_sign=doppler_sign)
