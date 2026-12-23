"""Acconeer A121 pulsed coherent radar: Exploration Tool HDF5 recordings (``.h5``).

First principles: what the A121 measures
----------------------------------------
The A121 is a 60.5 GHz *pulsed coherent* radar (wavelength ~5 mm). It sends
very short wavelets and, instead of digitising the whole echo, samples the
correlation between the echo and its own reference at a list of chosen
**distances** ("points"). The result of one pass over all points is a
**sweep**: one complex number per distance, whose

* amplitude says how much reflects from that distance, and whose
* phase moves by a full turn when the target moves half a wavelength
  (~2.5 mm), so phase tracks tiny motions.

A **frame** is ``sweeps_per_frame`` sweeps taken at the *sweep rate*. That is
exactly a radarbench data cube: sweeps are slow time (the "pulses"), points are
range bins that are *already range-compressed by the sensor*. So this adapter
yields ``kind="raw"`` frames shaped ``(1, sweeps_per_frame, num_points)``
together with a :class:`SparseIQ` waveform whose ``range_compress`` is the
identity. :class:`radarbench.RadarPipeline` then does the Doppler FFT over sweeps
(velocity), CFAR and detection unchanged.

* distance of point i:  ``(start_point + i * step_length) * base_step_length_m``
  (base step ~2.5 mm, exact value in the recording's metadata);
* Doppler: phase step between sweeps ``4 pi v / (lambda * sweep_rate)``, so
  velocity resolution ``lambda * sweep_rate / (2 * sweeps_per_frame)`` and
  max |v| ``lambda * sweep_rate / 4``;
* range resolution is set by the pulse length (the *profile*), roughly the
  envelope FWHM: 40 / 70 / 140 / 190 / 320 mm for profiles 1-5;
* ranges beyond the PRF's maximum unambiguous range fold back.

On-disk format (written from the Acconeer documentation and the BSD-3-Clause
``acconeer-python-exploration`` source, re-implemented here, no code copied)::

    /generation              "a121"
    /server_info             JSON (ticks_per_second, ...)
    /sessions/session_N/     (older files: /session)
        session_config       JSON {"groups": [{"<sensor_id>": SensorConfig}], "update_rate": ...}
        group_Y/entry_Z/
            sensor_id        int
            metadata         JSON {frame_data_length, sweep_data_length, subsweep_data_offset,
                                   subsweep_data_length, tick_period, base_step_length_m,
                                   max_sweep_rate, calibration_temperature, ...}
            result/frame     (n_frames, n_sweeps, sweep_data_length) struct {real:int16, imag:int16}
            result/tick, temperature, data_saturated, frame_delayed, calibration_needed

``SensorConfig`` JSON: ``sweeps_per_frame``, ``sweep_rate`` (null = as fast as
possible -> metadata ``max_sweep_rate``), ``frame_rate``, ``subsweeps`` (list of
``start_point``, ``num_points``, ``step_length``, ``profile`` ("PROFILE_3"),
``hwaas``, ``receiver_gain``, ``prf`` ("PRF_15_6_MHz"), ...). Several subsweeps
are concatenated along the distance axis; pick one with ``subsweep=``.

Velocity sign: Acconeer documents the phase/distance *magnitude* (a turn per
lambda/2) but not its sign. This adapter assumes the canonical radarbench form
``exp(-j 4 pi d / lambda)`` (phase falls as distance grows), giving
``+ = receding``. Pass ``doppler_sign=-1`` (conjugates the IQ data) if real
hardware shows the opposite.

Hardware status: ``hardware_verified = False`` - written from documentation
only. On real hardware check first: (1) walk away from the sensor and confirm
positive velocity (else ``doppler_sign=-1``); (2) a corner reflector at a
measured distance lands at the right range (base step and start point);
(3) the sweep rate actually used when ``sweep_rate`` is null.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

import numpy as np

from ..waveforms.base import C, Waveform, _check_positive
from . import Adapter, Frame, register_device

A121_FC = 60.5e9  # Acconeer: "carrier set to 60.5 GHz for all Acconeer products"
APPROX_BASE_STEP_M = 2.5e-3
# Approximate distance-domain envelope FWHM per profile (Acconeer exptool a121.algo utils).
ENVELOPE_FWHM_M = {1: 0.04, 2: 0.07, 3: 0.14, 4: 0.19, 5: 0.32}
# PRF setting -> (frequency Hz, max measurable distance m, max unambiguous range m)
PRF_TABLE = {
    "PRF_19_5_MHz": (19.5e6, 3.1, 7.7),
    "PRF_15_6_MHz": (15.6e6, 5.1, 9.6),
    "PRF_13_0_MHz": (13.0e6, 7.0, 11.5),
    "PRF_8_7_MHz": (8.7e6, 12.7, 17.3),
    "PRF_6_5_MHz": (6.5e6, 18.5, 23.1),
    "PRF_5_2_MHz": (5.2e6, 24.3, 28.8),
}
INT16_COMPLEX = np.dtype([("real", "<i2"), ("imag", "<i2")])
DEVICE_CONVENTION = (
    "A121 sparse IQ, complex int16 (real, imag) per distance point; phase sign vs distance "
    "undocumented, assumed exp(-j4*pi*d/lambda) -> + = receding; doppler_sign=-1 conjugates"
)


def _profile_number(p) -> int:
    if isinstance(p, str):
        m = re.search(r"(\d+)", p)
        if not m:
            raise ValueError(f"unknown profile {p!r}")
        p = int(m.group(1))
    p = int(p)
    if p not in ENVELOPE_FWHM_M:
        raise ValueError(f"profile must be 1..5, got {p}")
    return p


def _prf_hz(prf) -> float:
    if prf is None:
        return 15.6e6
    if isinstance(prf, str):
        if prf in PRF_TABLE:
            return PRF_TABLE[prf][0]
        m = re.search(r"(\d+)_(\d+)", prf)
        if m:
            return float(f"{m.group(1)}.{m.group(2)}") * 1e6
        raise ValueError(f"unknown PRF {prf!r}")
    return float(prf)


@dataclass(frozen=True)
class SparseIQ(Waveform):
    """A121 sparse-IQ measurement as a radarbench waveform.

    Each "pulse" is one sweep, each fast-time sample is one distance point
    (already range-compressed by the sensor, so :meth:`range_compress` returns
    the data unchanged).

    Parameters
    ----------
    start_point, num_points, step_length : distance grid in base steps
    sweeps_per_frame : sweeps per frame (slow-time length)
    sweep_rate : sweeps per second (sets velocity axis)
    profile : 1..5 (pulse length -> range resolution)
    prf_hz : pulse repetition frequency (sets the unambiguous range c / (2 PRF))
    base_step_length_m : exact base step from the recording metadata (~2.5 mm)
    """

    start_point: int
    num_points: int
    step_length: int
    sweeps_per_frame: int
    sweep_rate: float
    profile: int = 3
    prf_hz: float = 15.6e6
    base_step_length_m: float = APPROX_BASE_STEP_M
    fc: float = A121_FC
    n_rx: int = 1
    rx_spacing: float | None = None
    rx_positions: tuple | None = None
    complex_adc = True
    family = "Pulsed coherent (A121 sparse IQ)"
    default_range_window = None

    def __post_init__(self):
        _check_positive(
            self, "num_points", "step_length", "sweeps_per_frame", "sweep_rate", "prf_hz", "base_step_length_m", "fc"
        )
        object.__setattr__(self, "profile", _profile_number(self.profile))

    # ---- repetition --------------------------------------------------------
    @property
    def n_pulses(self) -> int:
        return self.sweeps_per_frame

    @property
    def pri(self) -> float:
        return 1.0 / self.sweep_rate

    # ---- distance grid -------------------------------------------------------
    def distances(self) -> np.ndarray:
        """Distance of every point, m."""
        return (self.start_point + np.arange(self.num_points) * self.step_length) * self.base_step_length_m

    @property
    def envelope_fwhm(self) -> float:
        return ENVELOPE_FWHM_M[self.profile]

    def fast_time(self) -> np.ndarray:
        """Round-trip delay that each point samples, s."""
        return 2 * self.distances() / C

    def echo(self, tau, t_fast, pulse_index):
        """Correlation output: a Gaussian envelope (profile FWHM) centred on the
        target distance, times the carrier phase ``exp(-j 2 pi fc tau)``."""
        d_pt = t_fast[None, :] * C / 2
        d_tg = tau * C / 2
        env = np.exp(-4 * math.log(2) * ((d_pt - d_tg) / self.envelope_fwhm) ** 2)
        return env * np.exp(-2j * np.pi * self.fc * tau)

    def range_compress(self, raw, window=None, n_fft=None):
        return np.asarray(raw)  # the sensor already sampled per distance

    def range_axis(self, n_fft=None):
        return self.distances()

    # ---- performance ----------------------------------------------------------
    @property
    def range_resolution(self) -> float:
        return self.envelope_fwhm

    @property
    def max_range(self) -> float:
        return C / (2 * self.prf_hz)

    @property
    def noise_bandwidth(self) -> float:
        return C / (2 * self.envelope_fwhm)

    def compression_gain(self, window=None) -> float:
        return 1.0

    def _summary_rows(self):
        return [
            ("Profile", str(self.profile)),
            ("Sweep rate", f"{self.sweep_rate:.0f} Hz"),
            ("Point spacing", f"{self.step_length * self.base_step_length_m * 1e3:.2f} mm"),
            ("PRF", f"{self.prf_hz / 1e6:.1f} MHz"),
        ]


# ---------------------------------------------------------------------------
# config -> waveform helpers (pure Python, usable without h5py)
# ---------------------------------------------------------------------------


def sensor_config_to_waveform(sensor_config: dict, metadata: dict | None = None, subsweep: int = 0) -> SparseIQ:
    """Build a :class:`SparseIQ` waveform from a SensorConfig dict (+ Metadata dict).

    ``sweep_rate`` null means "as fast as possible": the metadata's
    ``max_sweep_rate`` is used (as Acconeer's own tools do).
    """
    metadata = metadata or {}
    subs = sensor_config.get("subsweeps") or [sensor_config]
    ss = subs[subsweep]
    rate = sensor_config.get("sweep_rate")
    if rate is None:
        rate = metadata.get("max_sweep_rate")
    if rate is None:
        raise ValueError("sweep rate unknown: neither sensor_config.sweep_rate nor metadata.max_sweep_rate is set")
    return SparseIQ(
        start_point=int(ss.get("start_point", 80)),
        num_points=int(ss.get("num_points", 160)),
        step_length=int(ss.get("step_length", 1)),
        sweeps_per_frame=int(sensor_config.get("sweeps_per_frame", 1)),
        sweep_rate=float(rate),
        profile=ss.get("profile", 3),
        prf_hz=_prf_hz(ss.get("prf")),
        base_step_length_m=float(metadata.get("base_step_length_m", APPROX_BASE_STEP_M)),
    )


def a121_axes(sensor_config: dict, metadata: dict | None = None, subsweep: int = 0):
    """``(range_m, velocity_mps)``: distance of every point and the ascending
    velocity axis of an FFT over the sweeps of one frame (radarbench sign, + = receding)."""
    wf = sensor_config_to_waveform(sensor_config, metadata, subsweep)
    return wf.distances(), wf.velocity_axis()


def int16_complex_to_complex(arr: np.ndarray) -> np.ndarray:
    """Structured ``{real:int16, imag:int16}`` -> complex128 (exact)."""
    return arr["real"].astype(np.float64) + 1j * arr["imag"].astype(np.float64)


def complex_to_int16_complex(z: np.ndarray) -> np.ndarray:
    """complex -> structured int16 pair (rounded and clipped to the int16 range)."""
    z = np.asarray(z)
    out = np.empty(z.shape, dtype=INT16_COMPLEX)
    out["real"] = np.clip(np.round(z.real), -32768, 32767)
    out["imag"] = np.clip(np.round(z.imag), -32768, 32767)
    return out


def _subsweep_slices(metadata: dict, n_cols: int) -> list[slice]:
    off = metadata.get("subsweep_data_offset")
    ln = metadata.get("subsweep_data_length")
    if off is None or ln is None:
        return [slice(0, n_cols)]
    return [slice(int(o), int(o) + int(n)) for o, n in zip(np.atleast_1d(off), np.atleast_1d(ln))]


# ---------------------------------------------------------------------------
# HDF5 reading / writing
# ---------------------------------------------------------------------------


def _str(v) -> str:
    if isinstance(v, np.ndarray):
        v = v[()] if v.shape == () else bytes(v)
    if isinstance(v, (bytes, np.bytes_)):
        return bytes(v).decode()
    return str(v)


def _json(ds) -> dict:
    return json.loads(_str(ds[()]))


def _sessions(f):
    out, i = [], 0
    while f"sessions/session_{i}" in f:
        out.append(f[f"sessions/session_{i}"])
        i += 1
    if not out and "session" in f:
        out.append(f["session"])
    return out


def _entries(session):
    """``[(group_index, entry_index, sensor_id, h5 group), ...]`` in file order."""
    found = []
    for k in session.keys():
        m = re.fullmatch(r"group_(\d+)", k)
        if not m:
            continue
        for kk in session[k].keys():
            mm = re.fullmatch(r"entry_(\d+)", kk)
            if mm:
                g = session[k][kk]
                found.append((int(m.group(1)), int(mm.group(1)), int(g["sensor_id"][()]), g))
    return sorted(found, key=lambda e: (e[0], e[1]))


def read_a121_entry(path, session: int = 0, group: int = 0, entry: int = 0):
    """Load one entry: ``(frames_complex, sensor_config, metadata, info)``.

    ``frames_complex`` is ``(n_frames, n_sweeps, sweep_data_length)`` complex128
    (all subsweeps concatenated); ``info`` holds ticks, ticks_per_second,
    temperatures, saturation flags.
    """
    import h5py  # optional dependency

    with h5py.File(path, "r") as f:
        gen = _str(f["generation"][()]) if "generation" in f else "a121"
        if gen != "a121":
            raise ValueError(f"not an A121 recording (generation={gen!r})")
        ses = _sessions(f)
        if not ses:
            raise ValueError("no sessions in file")
        s = ses[session]
        sc = _json(s["session_config"])
        ents = [e for e in _entries(s) if e[0] == group]
        if not ents:
            raise ValueError(f"no entries in group {group}")
        gi, ei, sid, g = ents[entry]
        cfg_group = sc["groups"][gi]
        sensor_config = cfg_group.get(str(sid), cfg_group.get(sid))
        if sensor_config is None:
            sensor_config = next(iter(cfg_group.values()))
        metadata = _json(g["metadata"])
        res = g["result"] if "result" in g else g
        frames = int16_complex_to_complex(res["frame"][()])
        info = {"sensor_id": sid, "session_update_rate": sc.get("update_rate")}
        for key in ("tick", "temperature", "data_saturated", "frame_delayed", "calibration_needed"):
            if key in res:
                info[key] = np.asarray(res[key][()])
        tps = None
        if "server_info" in f:
            try:
                tps = _json(f["server_info"]).get("ticks_per_second")
            except (ValueError, TypeError):
                tps = None
        info["ticks_per_second"] = tps
    return frames, sensor_config, metadata, info


def write_a121_record(
    path,
    frames,
    sensor_config: dict,
    metadata: dict,
    ticks=None,
    ticks_per_second: int = 1_000_000,
    sensor_id: int = 1,
    temperature: int = 25,
) -> None:
    """Write an Exploration-Tool-layout A121 ``.h5`` file (single session/group/entry).

    ``frames``: complex ``(n_frames, n_sweeps, n_points)`` (rounded to int16)
    or already structured int16. Used by the tests and to export simulations.
    """
    import h5py  # optional dependency

    frames = np.asarray(frames)
    if frames.dtype != INT16_COMPLEX:
        frames = complex_to_int16_complex(frames)
    n = frames.shape[0]
    ticks = np.arange(n, dtype=np.int64) if ticks is None else np.asarray(ticks, dtype=np.int64)
    sdt = h5py.special_dtype(vlen=str)
    server_info = {
        "rss_version": "a121-v1.0.0",
        "sensor_count": 1,
        "ticks_per_second": int(ticks_per_second),
        "sensor_infos": {str(sensor_id): {"connected": True}},
        "hardware_name": "simulated",
    }
    session_config = {"groups": [{str(sensor_id): sensor_config}], "extended": False, "update_rate": None}
    with h5py.File(path, "w") as f:
        f.create_dataset("generation", data="a121", dtype=sdt)
        f.create_dataset("lib_version", data="0.0.0", dtype=sdt)
        f.create_dataset("server_info", data=json.dumps(server_info), dtype=sdt)
        f.create_dataset("client_info", data=json.dumps({}), dtype=sdt)
        f.create_dataset("timestamp", data="2026-01-01T00:00:00", dtype=sdt)
        f.create_dataset("uuid", data="00000000-0000-4000-8000-000000000000", dtype=sdt)
        s = f.create_group("sessions/session_0")
        f["session"] = h5py.SoftLink("/sessions/session_0")
        s.create_dataset("session_config", data=json.dumps(session_config), dtype=sdt)
        e = s.create_group("group_0/entry_0")
        e.create_dataset("sensor_id", data=int(sensor_id))
        e.create_dataset("metadata", data=json.dumps(metadata), dtype=sdt)
        r = e.create_group("result")
        r.create_dataset("frame", data=frames)
        r.create_dataset("tick", data=ticks)
        r.create_dataset("temperature", data=np.full(n, temperature, dtype=np.int16))
        for key in ("data_saturated", "frame_delayed", "calibration_needed"):
            r.create_dataset(key, data=np.zeros(n, dtype=bool))


def default_metadata(
    sensor_config: dict, max_sweep_rate: float = 10_000.0, base_step_length_m: float = APPROX_BASE_STEP_M
) -> dict:
    """A Metadata dict consistent with ``sensor_config`` (for writing simulated recordings)."""
    subs = sensor_config["subsweeps"]
    lens = [int(s["num_points"]) for s in subs]
    offs = list(np.cumsum([0] + lens[:-1]).astype(int))
    sweep_len = sum(lens)
    return {
        "frame_data_length": sweep_len * int(sensor_config["sweeps_per_frame"]),
        "sweep_data_length": sweep_len,
        "subsweep_data_offset": [int(o) for o in offs],
        "subsweep_data_length": lens,
        "calibration_temperature": 25,
        "tick_period": 0,
        "base_step_length_m": float(base_step_length_m),
        "max_sweep_rate": float(max_sweep_rate),
    }


@register_device
class AcconeerA121(Adapter):
    """Acconeer A121 Exploration Tool recording (.h5) -> raw sparse-IQ frames + :class:`SparseIQ` waveform.

    Params: ``session``, ``group``, ``entry`` (which sensor), ``subsweep``
    (which subsweep's points), ``doppler_sign`` (+1 assumed; -1 conjugates the
    IQ data). Frame ``t`` comes from the server tick (s) when present.
    Not yet checked on real hardware: see the module docstring.
    """

    name = "acconeer-a121"
    description = "Acconeer A121 pulsed coherent radar, Exploration Tool .h5 recording"
    kind = "raw"
    file_patterns = ("*.h5", "*.hdf5")
    vendor_docs = (
        "https://docs.acconeer.com/en/latest/exploration_tool/file_format_ref/a121.html",
        "https://docs.acconeer.com/en/latest/pcr_tech/overview.html",
        "https://github.com/acconeer/acconeer-python-exploration (BSD-3-Clause: a121 recording, "
        "SensorConfig/SubsweepConfig/Metadata, int_16_complex, algo/_utils)",
    )
    hardware_verified = False

    def matches(self, path) -> bool:
        if not super().matches(path):
            return False
        try:  # claim the file only if it really is an A121 recording (h5 is a generic container)
            import h5py
        except ImportError:  # cannot look inside: keep the pattern match so open() explains what to install
            return True
        try:
            with h5py.File(path, "r") as f:
                return "generation" in f and _str(f["generation"][()]) == "a121"
        except Exception:  # noqa: BLE001 - not a readable HDF5 file: not an A121 recording
            return False

    def open(
        self, path, session: int = 0, group: int = 0, entry: int = 0, subsweep: int = 0, doppler_sign: int = 1, **_
    ):
        if doppler_sign not in (1, -1):
            raise ValueError("doppler_sign must be +1 or -1")
        frames, sc, md, info = read_a121_entry(path, session, group, entry)
        wf = sensor_config_to_waveform(sc, md, subsweep)
        sl = _subsweep_slices(md, frames.shape[-1])[subsweep]
        tick, tps = info.get("tick"), info.get("ticks_per_second")
        frame_rate = sc.get("frame_rate")
        for k in range(frames.shape[0]):
            x = frames[k][:, sl]
            if doppler_sign == -1:
                x = np.conj(x)
            if tick is not None and tps:
                t = float(tick[k] - tick[0]) / float(tps)
            elif frame_rate:
                t = k / float(frame_rate)
            else:
                t = k * wf.dwell_time
            meta = {
                "frame_number": k,
                "device_convention": DEVICE_CONVENTION,
                "sensor_id": info["sensor_id"],
                "subsweep": subsweep,
                "sensor_config": sc,
                "metadata": md,
            }
            for key in ("temperature", "data_saturated", "frame_delayed", "calibration_needed"):
                if key in info:
                    meta[key] = info[key][k].item()
            yield Frame(t=t, raw=x[None], waveform=wf, meta=meta)
