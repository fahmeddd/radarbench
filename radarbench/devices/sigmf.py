"""SigMF: the open recording format any software-defined radio can write.

First principles
----------------
A software-defined radio (SDR: ADALM-Pluto, USRP, HackRF, bladeRF, RTL-SDR,
anything driven by GNU Radio) hands you a long stream of *samples*: numbers
measured at a fixed rate (``sample_rate``). Usually each sample is complex,
``I + jQ``, because the radio has shifted the band you care about down to
0 Hz ("baseband"), and I/Q keeps positive and negative frequencies apart.

SigMF (Signal Metadata Format, https://sigmf.org) stores such a stream as two
files with the same base name:

* ``name.sigmf-data`` - nothing but the samples, back to back (no header).
* ``name.sigmf-meta`` - a JSON text file that says how to read them:

  ``global``      ``core:datatype`` (sample type, below), ``core:sample_rate``,
                  ``core:version``, ``core:num_channels``, ``core:extensions`` ...
  ``captures``    list of segments; each has ``core:sample_start`` (a *sample*
                  index, not a byte offset), ``core:frequency`` (centre
                  frequency in Hz), ``core:datetime``, ``core:header_bytes`` ...
  ``annotations`` list of labelled regions: ``core:sample_start``,
                  ``core:sample_count``, ``core:label``, ``core:comment`` ...

A ``.sigmf`` archive is simply a POSIX tar file holding both; it is read too.

Datatype names (spec ABNF ``(real / complex) ((type endianness) / byte)``)::

    c f32 _le   ->  complex, 32-bit float, little-endian  (I then Q)
    r i16 _be   ->  real, 16-bit signed integer, big-endian
    c u8        ->  complex, unsigned byte (no endianness for 8-bit types)

types ``f64 f32 i32 i16 u32 u16 i8 u8`` (``f16`` accepted too). Complex
samples are stored I first, then Q. With several channels the same sample
index of every channel is written in turn: ``ch0[0] ch1[0] ch0[1] ch1[1] ...``.

Integers are scaled to full scale by default (``normalize=True``): signed
``v / 2**(bits-1)``; unsigned (offset binary, e.g. RTL-SDR ``cu8``)
``(v - 2**(bits-1)) / 2**(bits-1)``. Pass ``normalize=False`` for the stored
numbers unchanged.

The radar layer
---------------
A radar recording is a sample stream in which the same waveform repeats every
PRI (pulse repetition interval). To use radarbench's pipeline the stream has to
be cut into a cube ``(n_rx, n_pulses, n_fast)``: one row per pulse/chirp, one
cube per frame (coherent dwell). radarbench defines an **extension namespace
``radarbench``** (declared in ``core:extensions`` as optional, so any SigMF tool
ignores it safely) with these ``global`` fields:

==============================  ==================================================
``radarbench:waveform``         dict describing a radarbench Waveform
                                (:func:`waveform_to_dict`): FMCW, Pulsed (any
                                pulse incl. NLFM), CWDoppler, SteppedFrequency,
                                PMCW. ``core:sample_rate`` is the stream rate:
                                ADC rate, PMCW chip rate, or for stepped
                                frequency the step rate (one gated sample per
                                pulse, each on its own carrier)
``radarbench:pri_samples``      samples from one pulse start to the next (int)
``radarbench:pulse_offset``     sample index of the first pulse start (int, 0)
``radarbench:fast_offset``      samples skipped after each pulse start (int, 0)
``radarbench:n_fast``           samples kept per pulse (default: the waveform's)
``radarbench:frame_pulses``     pulses per frame (default: the waveform's)
``radarbench:frame_stride``     pulses from one frame start to the next (default
                                ``frame_pulses``; larger = gaps between frames)
``radarbench:if_frequency``     Hz; a tone offset removed before cutting (the
                                stream is multiplied by ``exp(-j 2 pi f n / fs)``,
                                n counted from the first sample of the file)
``radarbench:timing``           ``"pri"`` (fixed stride, default), ``"annotations"``
                                (pulse starts = annotations labelled ``pulse`` or
                                ``chirp``), ``"sync"`` (rising edges of a sync
                                channel) or ``"threshold"`` (rising edges of the
                                received envelope)
``radarbench:sync_channel``     channel index holding the sync signal (timing=sync)
``radarbench:threshold``        level for ``sync`` / ``threshold`` timing
``radarbench:convention``       ``"radarbench"`` if the IQ already follows radarbench's
                                sign convention (what :func:`write_frames` writes)
==============================  ==================================================

Every one of these can also be passed as a keyword to the adapter (without
the ``radarbench:`` prefix), which is how you read a recording made by someone
else's SDR radar: e.g. ``open_recording(path, "sigmf", waveform=my_fmcw,
pri_samples=2000)``.

Files written before the project was renamed carry the same fields under the
project's former name as prefix (see CHANGELOG.md). The reader accepts both,
so old recordings decode exactly as before; new files always use
``radarbench:``.

Sign conventions
----------------
radarbench's raw-data convention (see :mod:`radarbench.waveforms`): for pulsed and
CW radars the echo is ``exp(-j 2 pi fc tau)`` (the usual SDR downconversion
``rx * conj(LO)``, so a receding target has negative Doppler frequency); for a
complex FMCW radar the raw beat is ``Tx * conj(Rx)``, i.e. positive beat
frequency for positive range. A radio with a high-side LO, or I and Q
swapped, inverts the spectrum: pass ``conjugate=True``. If only the Doppler
direction is wrong, pass ``doppler_sign=-1``: the slow-time order of each
frame is reversed, which mirrors the Doppler spectrum (v -> -v) and leaves
range and angle untouched.

Status: ``hardware_verified = False``. Tested only with files built
byte-for-byte from the spec and with radarbench simulations. On a real SDR
radar check first: (1) the datatype and scaling your recorder used, (2) the
pulse timing (``pri_samples`` / ``pulse_offset``; a 1-sample error per PRI
smears Doppler), (3) a target walking away shows positive velocity (else
``doppler_sign=-1`` or ``conjugate=True``).

Spec: https://github.com/sigmf/SigMF/blob/sigmf-v1.x/sigmf-spec.md
"""

from __future__ import annotations

import io
import json
import re
import tarfile
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from . import Adapter, Frame, register_device

SIGMF_VERSION = "1.0.0"
# SigMF extension namespace = the package name, so new files carry "radarbench:*" keys. Files
# written before the project was renamed (under its former name, see CHANGELOG.md) carry "<former name>:*" keys
# and must still decode: the reader also looks under the LEGACY names. The old name is glued
# together from two pieces on purpose: the rename script rewrote the old name everywhere, including
# the strings meant to recognise old files, which broke reading them. "open" + "rad" never
# contains the old name as text, so no future search-and-replace can rewrite it.
EXT_NAME = __name__.split(".")[0]
_OLD_EXT_NAME = "open" + "rad"  # the project's name before the rename; see the note above
LEGACY_EXT_NAMES = tuple(
    n for n in (_OLD_EXT_NAME, "radar" + "forge") if n != EXT_NAME
)  # files written before a rename


def _ext(g: dict, key: str, default=None):
    """``g["<ext>:<key>"]`` under the current extension name, else under a legacy one."""
    for name in (EXT_NAME,) + LEGACY_EXT_NAMES:
        if f"{name}:{key}" in g:
            return g[f"{name}:{key}"]
    return default


EXT_VERSION = "1.0.0"
_DT_RE = re.compile(r"^(?P<cplx>[rc])(?P<kind>[fiu])(?P<bits>8|16|32|64)(?P<end>_le|_be)?$")
SPEC_URL = "https://github.com/sigmf/SigMF/blob/sigmf-v1.x/sigmf-spec.md"


# --------------------------------------------------------------------------
# datatypes
# --------------------------------------------------------------------------


def parse_datatype(datatype: str) -> tuple[bool, np.dtype]:
    """``(is_complex, numpy dtype of one component)`` for a SigMF datatype string.

    >>> parse_datatype("ci16_le")
    (True, dtype('<i2'))
    """
    m = _DT_RE.match(datatype.strip())
    if not m:
        raise ValueError(f"not a SigMF datatype: {datatype!r}")
    kind, bits, end = m["kind"], int(m["bits"]), m["end"]
    if kind == "f" and bits not in (16, 32, 64):
        raise ValueError(f"float types are f16/f32/f64, not {datatype!r}")
    if kind in "iu" and bits == 64:
        raise ValueError(f"64-bit integers are not SigMF datatypes: {datatype!r}")
    if bits == 8:
        if end:
            raise ValueError(f"8-bit types take no endianness suffix: {datatype!r}")
        order = "|"
    else:
        if not end:
            raise ValueError(f"{datatype!r} needs an endianness suffix (_le or _be)")
        order = "<" if end == "_le" else ">"
    return m["cplx"] == "c", np.dtype(f"{order}{kind}{bits // 8}")


def sample_size(datatype: str, num_channels: int = 1) -> int:
    """Bytes per sample instant (all channels)."""
    cplx, dt = parse_datatype(datatype)
    return dt.itemsize * (2 if cplx else 1) * num_channels


def decode(buf: bytes | np.ndarray, datatype: str, num_channels: int = 1, normalize: bool = True) -> np.ndarray:
    """Decode raw SigMF sample bytes into ``(num_channels, n)`` (complex128 or float64)."""
    cplx, dt = parse_datatype(datatype)
    a = np.frombuffer(buf, dtype=dt) if isinstance(buf, (bytes, bytearray, memoryview)) else np.asarray(buf).view(dt)
    per = (2 if cplx else 1) * num_channels
    n = len(a) // per
    a = a[: n * per].astype(np.float64)
    if normalize and dt.kind in "iu":
        half = 2.0 ** (dt.itemsize * 8 - 1)
        a = (a - half) / half if dt.kind == "u" else a / half
    a = a.reshape(n, num_channels, 2 if cplx else 1)
    out = a[..., 0] + 1j * a[..., 1] if cplx else a[..., 0]
    return np.ascontiguousarray(out.T)


def encode(samples, datatype: str, normalize: bool = True) -> bytes:
    """Inverse of :func:`decode`: ``samples`` ``(num_channels, n)`` or ``(n,)`` -> bytes.

    With ``normalize=True`` integer types expect values in [-1, 1) (full scale)
    and are rounded and clipped to the type's range.
    """
    cplx, dt = parse_datatype(datatype)
    x = np.asarray(samples)
    if x.ndim == 1:
        x = x[None]
    if not cplx and np.iscomplexobj(x):
        raise ValueError(f"{datatype} is real but the samples are complex")
    comps = np.stack([x.real, x.imag], axis=-1) if cplx else x.real[..., None]  # (ch, n, 1|2)
    comps = np.transpose(comps, (1, 0, 2)).astype(np.float64)  # (n, ch, comp): channel interleave
    if dt.kind in "iu":
        bits = dt.itemsize * 8
        half = 2.0 ** (bits - 1)
        if normalize:
            comps = comps * half + (half if dt.kind == "u" else 0.0)
        lo, hi = (0, 2.0**bits - 1) if dt.kind == "u" else (-half, half - 1)
        comps = np.clip(np.round(comps), lo, hi)
    return comps.astype(dt).tobytes()


# --------------------------------------------------------------------------
# waveform <-> dict (the radarbench:waveform field)
# --------------------------------------------------------------------------


def _jsonable(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, (complex, np.complexfloating)):
        return {"re": float(v.real), "im": float(v.imag)}
    if isinstance(v, tuple):
        return [_jsonable(e) for e in v]
    return v


def _code_from_json(code) -> tuple:
    """A code stored by :func:`_jsonable` (list of {"re", "im"} or plain numbers) -> tuple of complex."""
    return tuple(complex(c["re"], c["im"]) if isinstance(c, dict) else complex(c) for c in code)


def _tuple_rows(v):
    """JSON lists back to the tuples (of tuples) the waveform dataclasses hold."""
    return tuple(tuple(r) if isinstance(r, list) else r for r in v) if isinstance(v, list) else v


# Families described by dumping every init field (no nested objects to translate).
_FLAT_FAMILIES = ("FMCW", "CWDoppler", "SteppedFrequency", "PMCW")


def waveform_to_dict(wf) -> dict:
    """Describe a radarbench waveform as plain JSON-able data.

    FMCW, CWDoppler, SteppedFrequency, PMCW and Pulsed (rect, LFM, phase-coded and
    nonlinear-FM pulses). Complex code values are stored as ``{"re": .., "im": ..}``.
    """
    from ..waveforms import LFMPulse, NLFMPulse, PhaseCodedPulse, Pulsed, RectPulse

    if type(wf).__name__ in _FLAT_FAMILIES:
        d = {"family": type(wf).__name__}
        d.update({f.name: _jsonable(getattr(wf, f.name)) for f in fields(wf) if f.init})
        return d
    if isinstance(wf, Pulsed):
        p = wf.pulse
        if isinstance(p, RectPulse):
            pd = {"type": "rect", "width": p.width}
        elif isinstance(p, LFMPulse):
            pd = {"type": "lfm", "width": p.width, "bandwidth_hz": p.bandwidth_hz}
        elif isinstance(p, PhaseCodedPulse):
            pd = {
                "type": "phase_coded",
                "chip_width": p.chip_width,
                "code": [[complex(c).real, complex(c).imag] for c in p.code],
            }
        elif isinstance(p, NLFMPulse):
            if not isinstance(p.window, (str, tuple)):
                raise ValueError(
                    "an NLFM pulse can be stored in SigMF only with a named window "
                    "(a string or a tuple such as ('taylor', 6, 40)), not an array"
                )
            pd = {
                "type": "nlfm",
                "width": p.width,
                "bandwidth_hz": p.bandwidth_hz,
                "window": _jsonable(p.window),
                "iterations": p.iterations,
            }
        else:
            raise ValueError(f"cannot describe pulse type {type(p).__name__}")
        d = {"family": "Pulsed", "pulse": pd}
        d.update({f.name: _jsonable(getattr(wf, f.name)) for f in fields(wf) if f.name != "pulse"})
        return d
    raise ValueError(
        f"waveform {type(wf).__name__} cannot be stored in SigMF yet ({', '.join(_FLAT_FAMILIES)}, Pulsed)"
    )


def waveform_from_dict(d: dict):
    """Rebuild a waveform from :func:`waveform_to_dict` output."""
    from ..waveforms import (
        FMCW,
        PMCW,
        CWDoppler,
        LFMPulse,
        NLFMPulse,
        PhaseCodedPulse,
        Pulsed,
        RectPulse,
        SteppedFrequency,
    )

    d = dict(d)
    fam = d.pop("family")
    for key in ("rx_positions", "tx_positions"):
        if d.get(key) is not None:
            d[key] = _tuple_rows(d[key])
    if fam == "FMCW":
        return FMCW(**d)
    if fam == "CWDoppler":
        return CWDoppler(**d)
    if fam == "SteppedFrequency":
        return SteppedFrequency(**d)
    if fam == "PMCW":
        d["code"] = _code_from_json(d["code"])
        return PMCW(**d)
    if fam == "Pulsed":
        pd = dict(d.pop("pulse"))
        t = pd.pop("type")
        if t == "rect":
            pulse = RectPulse(**pd)
        elif t == "lfm":
            pulse = LFMPulse(**pd)
        elif t == "phase_coded":
            pulse = PhaseCodedPulse(code=tuple(complex(a, b) for a, b in pd["code"]), chip_width=pd["chip_width"])
        elif t == "nlfm":
            win = pd["window"]
            pulse = NLFMPulse(
                width=pd["width"],
                bandwidth_hz=pd["bandwidth_hz"],
                window=tuple(win) if isinstance(win, list) else win,
                iterations=pd["iterations"],
            )
        else:
            raise ValueError(f"unknown pulse type {t!r}")
        return Pulsed(pulse=pulse, **d)
    raise ValueError(f"unknown waveform family {fam!r}")


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------


class SigMFRecording:
    """A SigMF recording: metadata plus lazy access to the samples.

    ``samples(start, count)`` returns ``(num_channels, count)``; ``meta`` is the
    parsed JSON (``global``, ``captures``, ``annotations``).
    """

    def __init__(self, meta: dict, data: bytes | np.ndarray, normalize: bool = True):
        self.meta = meta
        g = meta.get("global", {})
        if "core:datatype" not in g:
            raise ValueError("SigMF metadata has no global core:datatype")
        self.datatype = g["core:datatype"]
        self.num_channels = int(g.get("core:num_channels", 1))
        self.sample_rate = float(g["core:sample_rate"]) if "core:sample_rate" in g else None
        self.normalize = normalize
        self.is_complex, _ = parse_datatype(self.datatype)
        self._bytes_per = sample_size(self.datatype, self.num_channels)
        data = memoryview(data).cast("B") if not isinstance(data, np.ndarray) else data
        trailing = int(g.get("core:trailing_bytes", 0))
        if trailing:
            data = data[: len(data) - trailing]
        # Remove per-capture header bytes (non-conforming datasets): the samples of
        # capture k start after all headers of captures 0..k.
        caps = sorted(
            meta.get("captures", []) or [{"core:sample_start": 0}], key=lambda c: c.get("core:sample_start", 0)
        )
        if any(c.get("core:header_bytes", 0) for c in caps):
            parts, pos = [], 0
            for k, c in enumerate(caps):
                pos += int(c.get("core:header_bytes", 0))
                if k + 1 < len(caps):
                    n = int(caps[k + 1]["core:sample_start"]) - int(c.get("core:sample_start", 0))
                    end = pos + n * self._bytes_per
                else:
                    end = len(data)
                parts.append(bytes(data[pos:end]))
                pos = end
            data = b"".join(parts)
        self._data = data
        self.n_samples = len(data) // self._bytes_per
        self.captures = caps
        self.annotations = sorted(meta.get("annotations", []), key=lambda a: a.get("core:sample_start", 0))

    @property
    def frequency(self) -> float | None:
        return self.captures[0].get("core:frequency") if self.captures else None

    @property
    def global_(self) -> dict:
        return self.meta.get("global", {})

    def samples(self, start: int = 0, count: int | None = None) -> np.ndarray:
        start = max(0, int(start))
        count = self.n_samples - start if count is None else max(0, min(int(count), self.n_samples - start))
        b = self._data[start * self._bytes_per : (start + count) * self._bytes_per]
        return decode(bytes(b), self.datatype, self.num_channels, self.normalize)


def _paths(path) -> tuple[Path, Path]:
    """``(meta, data)`` paths from either file or the base name."""
    p = Path(path)
    base = p.parent / p.name[: -len(p.suffix)] if p.suffix in (".sigmf-meta", ".sigmf-data") else p
    return base.parent / (base.name + ".sigmf-meta"), base.parent / (base.name + ".sigmf-data")


def read_sigmf(path, normalize: bool = True) -> SigMFRecording:
    """Open ``name.sigmf-meta`` / ``name.sigmf-data`` (either path, or the base name) or a ``.sigmf`` tar archive."""
    p = Path(path)
    if p.suffix == ".sigmf":
        with tarfile.open(p, "r") as tf:
            members = {m.name: m for m in tf.getmembers() if m.isfile()}
            metas = [n for n in members if n.endswith(".sigmf-meta")]
            if not metas:
                raise ValueError(f"{p.name}: no .sigmf-meta in archive")
            mname = sorted(metas)[0]
            meta = json.load(io.TextIOWrapper(tf.extractfile(members[mname]), encoding="utf-8"))
            dname = mname[: -len(".sigmf-meta")] + ".sigmf-data"
            ds = meta.get("global", {}).get("core:dataset")
            if ds:
                dname = str(Path(mname).parent / ds) if str(Path(mname).parent) != "." else ds
            if dname not in members:
                raise ValueError(f"{p.name}: data member {dname} not found")
            data = tf.extractfile(members[dname]).read()
        return SigMFRecording(meta, data, normalize)
    mpath, dpath = _paths(p)
    meta = json.loads(mpath.read_text(encoding="utf-8"))
    ds = meta.get("global", {}).get("core:dataset")  # non-conforming dataset file name
    if ds:
        dpath = mpath.parent / ds
    data = np.memmap(dpath, dtype=np.uint8, mode="r") if dpath.stat().st_size else b""
    return SigMFRecording(meta, data, normalize)


# --------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------


def write_sigmf(
    path,
    samples,
    sample_rate: float,
    datatype: str = "cf32_le",
    frequency: float | None = None,
    datetime: str | None = None,
    annotations: list | None = None,
    extra_global: dict | None = None,
    description: str = "",
    normalize: bool = True,
) -> tuple[Path, Path]:
    """Write ``samples`` (``(n_channels, n)`` or ``(n,)``) as a SigMF recording.

    Returns ``(meta_path, data_path)``. ``extra_global`` keys with an
    ``radarbench:`` prefix automatically declare the radarbench extension.
    """
    x = np.asarray(samples)
    if x.ndim == 1:
        x = x[None]
    mpath, dpath = _paths(path)
    g = {
        "core:datatype": datatype,
        "core:sample_rate": float(sample_rate),
        "core:version": SIGMF_VERSION,
        "core:num_channels": int(x.shape[0]),
        "core:recorder": "radarbench",
    }
    if description:
        g["core:description"] = description
    extra_global = dict(extra_global or {})
    if any(k.startswith(EXT_NAME + ":") for k in extra_global):
        g["core:extensions"] = [{"name": EXT_NAME, "version": EXT_VERSION, "optional": True}]
    g.update({k: _jsonable(v) for k, v in extra_global.items()})
    cap = {"core:sample_start": 0}
    if frequency is not None:
        cap["core:frequency"] = float(frequency)
    if datetime is not None:
        cap["core:datetime"] = datetime
    meta = {"global": g, "captures": [cap], "annotations": list(annotations or [])}
    dpath.write_bytes(encode(x, datatype, normalize))
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return mpath, dpath


def stream_sample_rate(wf) -> float:
    """Samples per second of the continuous stream that holds this waveform's raw rows.

    The ADC rate for FMCW, pulsed and CW radars (``wf.sample_rate``). PMCW samples
    once per chip (``chip_rate``). A stepped-frequency radar keeps one gated sample
    per pulse, so its stream runs at the step rate ``1 / step_interval``; every
    sample is then on its own carrier, which ``radarbench:waveform`` describes
    (``core:frequency`` is the band centre).
    """
    if getattr(wf, "sample_rate", None):
        return float(wf.sample_rate)
    t = np.asarray(wf.fast_time(), dtype=float)
    if len(t) < 2:
        raise ValueError(f"{type(wf).__name__}: cannot tell the sample rate of a one-sample row")
    return float(1.0 / (t[1] - t[0]))


def _row_period(wf) -> float:
    """Time from one raw row (pulse / chirp / code period) to the next, s.

    Usually the PRI. When a waveform's raw rows are finer than its Doppler samples
    (TDM-MIMO chirps, PMCW code periods: n_tx rows per Doppler sample) it is the dwell
    divided by the number of rows.
    """
    return wf.pri * wf.n_pulses / wf.raw_shape[1]


def _stream_layout(wf, pri_samples: int | None = None):
    n_fast = wf.raw_shape[2]
    if pri_samples is None:
        p = _row_period(wf) * stream_sample_rate(wf)
        pri_samples = int(round(p))
        if abs(p - pri_samples) > 1e-6 * max(1.0, p):
            raise ValueError(
                f"PRI x sample_rate = {p:.4f} samples is not an integer; a continuous stream "
                "cannot hold this waveform without timing errors (choose idle_time so it is)"
            )
    if pri_samples < n_fast:
        raise ValueError("pri_samples is shorter than the samples kept per pulse")
    return n_fast, pri_samples


def frames_to_stream(cubes, wf, pri_samples: int | None = None, frame_gap_pulses: int = 0) -> np.ndarray:
    """Lay frames ``(n_rx, n_pulses, n_fast)`` out as one continuous ``(n_rx, n)`` sample stream,
    as an SDR would have recorded them (idle samples between chirps are zero)."""
    n_fast, pri = _stream_layout(wf, pri_samples)
    cubes = [np.asarray(c) for c in cubes]
    n_rx, n_p = cubes[0].shape[0], cubes[0].shape[1]
    stride = n_p + frame_gap_pulses
    dtype = np.complex128 if any(np.iscomplexobj(c) for c in cubes) else np.float64
    out = np.zeros((n_rx, (len(cubes) * stride) * pri), dtype=dtype)
    for k, c in enumerate(cubes):
        for m in range(n_p):
            s = (k * stride + m) * pri
            out[:, s : s + n_fast] = c[:, m, :]
    return out


def write_frames(
    path,
    cubes,
    wf,
    datatype: str | None = None,
    frequency: float | None = None,
    frame_gap_pulses: int = 0,
    pri_samples: int | None = None,
    annotate_pulses: bool = False,
    description: str = "radarbench radar recording",
    normalize: bool | None = None,
):
    """Share radarbench raw frames (recordings or simulations) as SigMF with the radarbench radar extension.

    ``datatype`` defaults to ``cf32_le`` (``rf32_le`` for a real ADC). For
    integer datatypes the stream is scaled so its peak is 0.9 of full scale.
    ``annotate_pulses=True`` also writes one ``chirp``/``pulse`` annotation per
    pulse start.

    ``core:frequency`` (SigMF: the signal's *centre* frequency) defaults to
    ``wf.centre_frequency`` for FMCW, the middle of the sampled sweep, which is
    also the frequency velocity and angle are computed at. ``wf.fc`` (frequency
    at the first ADC sample) is kept exactly inside ``radarbench:waveform``.
    """
    stream = frames_to_stream(cubes, wf, pri_samples, frame_gap_pulses)
    datatype = datatype or ("cf32_le" if np.iscomplexobj(stream) else "rf32_le")
    _, dt = parse_datatype(datatype)
    if dt.kind in "iu":
        peak = max(np.abs(stream.real).max(), np.abs(stream.imag).max(), 1e-30)
        stream = stream * (0.9 / peak)
        normalize = True if normalize is None else normalize
    n_fast, pri = _stream_layout(wf, pri_samples)
    n_p = np.asarray(cubes[0]).shape[1]
    ext = {
        f"{EXT_NAME}:{k}": v
        for k, v in (
            ("waveform", waveform_to_dict(wf)),
            ("pri_samples", pri),
            ("pulse_offset", 0),
            ("fast_offset", 0),
            ("n_fast", n_fast),
            ("frame_pulses", n_p),
            ("frame_stride", n_p + frame_gap_pulses),
            ("timing", "pri"),
            ("convention", "radarbench"),
        )
    }
    ann = []
    if annotate_pulses:
        label = "chirp" if type(wf).__name__ == "FMCW" else "pulse"
        stride = n_p + frame_gap_pulses
        for k in range(len(cubes)):
            for m in range(n_p):
                ann.append(
                    {"core:sample_start": (k * stride + m) * pri, "core:sample_count": n_fast, "core:label": label}
                )
    fc = frequency if frequency is not None else float(getattr(wf, "centre_frequency", wf.fc))
    return write_sigmf(
        path,
        stream,
        stream_sample_rate(wf),
        datatype,
        fc,
        annotations=ann,
        extra_global=ext,
        description=description,
        normalize=True if normalize is None else normalize,
    )


# --------------------------------------------------------------------------
# cutting a stream into radar frames
# --------------------------------------------------------------------------


def rising_edges(x: np.ndarray, threshold: float, min_gap: int = 1) -> np.ndarray:
    """Sample indices where ``x`` crosses above ``threshold`` after at least ``min_gap`` samples below it."""
    hi = np.asarray(x) > threshold
    r = np.flatnonzero(hi[1:] & ~hi[:-1]) + 1
    if hi.size and hi[0]:
        r = np.r_[0, r]
    if min_gap > 1 and len(r):
        ok = [i for i in r if not hi[max(0, i - min_gap) : i].any()]
        r = np.array(ok, dtype=int)
    return r


def pulse_starts(
    rec: SigMFRecording,
    timing: str = "pri",
    pri_samples: int | None = None,
    pulse_offset: int = 0,
    sync_channel: int | None = None,
    threshold: float | None = None,
    channel: int = 0,
    labels=("pulse", "chirp", f"{EXT_NAME}:pulse", f"{_OLD_EXT_NAME}:pulse", "radar" + "forge:pulse"),
) -> np.ndarray:
    """Sample index of every pulse/chirp start in the recording."""
    if timing == "pri":
        if not pri_samples:
            raise ValueError("timing='pri' needs pri_samples (samples from one pulse start to the next)")
        n = (rec.n_samples - pulse_offset) // pri_samples + 1
        st = pulse_offset + np.arange(max(n, 0)) * pri_samples
        return st[st < rec.n_samples]
    if timing == "annotations":
        st = [int(a["core:sample_start"]) for a in rec.annotations if a.get("core:label") in labels]
        if not st:
            raise ValueError(f"no annotations labelled {labels}")
        return np.array(st, dtype=int)
    if timing in ("sync", "threshold"):
        x = rec.samples()
        if timing == "sync":
            if sync_channel is None:
                raise ValueError("timing='sync' needs sync_channel")
            sig = x[sync_channel].real
            thr = 0.5 * (sig.max() + sig.min()) if threshold is None else threshold
        else:
            sig = np.abs(x[channel])
            thr = 0.5 * sig.max() if threshold is None else threshold
        gap = max(2, int(pri_samples) // 10) if pri_samples else 2  # ignore wiggles on an edge
        return rising_edges(sig, thr, gap)
    raise ValueError(f"unknown timing {timing!r}: 'pri', 'annotations', 'sync' or 'threshold'")


_FRAME_OPTIONS = {"doppler_sign", "conjugate", "channels", "timing", "pri_samples", "pulse_offset", "fast_offset", "n_fast"} | {
    *("frame_pulses", "frame_stride", "if_frequency", "sync_channel", "threshold")
}


def _refuse_unknown(params: dict) -> None:
    if unknown := sorted(set(params) - _FRAME_OPTIONS):
        raise TypeError(f"sigmf has no option {', '.join(unknown)}: it has {', '.join(sorted(_FRAME_OPTIONS))}")


def _get(params: dict, g: dict, key: str, default=None):
    if params.get(key) is not None:
        return params[key]
    return _ext(g, key, default)


def iter_frames(
    rec: SigMFRecording, waveform=None, doppler_sign: int = 1, conjugate: bool = False, channels=None, **params
):
    """Yield :class:`~radarbench.devices.Frame` objects cut from a SigMF recording (see module docstring)."""
    _refuse_unknown(params)
    g = rec.global_
    wf = waveform
    if isinstance(wf, dict):
        wf = waveform_from_dict(wf)
    if wf is None and _ext(g, "waveform") is not None:
        wf = waveform_from_dict(_ext(g, "waveform"))
    if wf is None:
        raise ValueError(
            "this SigMF recording carries no radarbench:waveform; pass waveform=<radarbench Waveform> "
            "(and pri_samples=..., the samples from one pulse start to the next)"
        )
    if doppler_sign not in (1, -1):
        raise ValueError("doppler_sign must be +1 or -1")
    wf_rate = stream_sample_rate(wf)
    fs = rec.sample_rate or wf_rate
    if rec.sample_rate and abs(rec.sample_rate - wf_rate) > 1e-6 * wf_rate:
        raise ValueError(f"waveform sample rate {wf_rate} != recording core:sample_rate {rec.sample_rate}")
    n_rx, n_p_wf, n_fast_wf = wf.raw_shape
    timing = _get(params, g, "timing", "pri")
    pri_samples = _get(params, g, "pri_samples")
    if pri_samples is None and timing == "pri":
        p = _row_period(wf) * fs
        if abs(p - round(p)) > 1e-6 * p:
            raise ValueError("PRI x sample_rate is not an integer: pass pri_samples= or use another timing")
        pri_samples = int(round(p))
    pri_samples = None if pri_samples is None else int(pri_samples)
    pulse_offset = int(_get(params, g, "pulse_offset", 0))
    fast_offset = int(_get(params, g, "fast_offset", 0))
    n_fast = int(_get(params, g, "n_fast", n_fast_wf))
    frame_pulses = int(_get(params, g, "frame_pulses", n_p_wf))
    frame_stride = int(_get(params, g, "frame_stride", frame_pulses))
    f_if = float(_get(params, g, "if_frequency", 0.0) or 0.0)
    sync_channel = _get(params, g, "sync_channel")
    if n_fast != n_fast_wf or frame_pulses != n_p_wf:
        raise ValueError(
            f"cut size ({frame_pulses} pulses x {n_fast}) does not match the waveform ({n_p_wf} x {n_fast_wf})"
        )
    if channels is None:
        channels = [c for c in range(rec.num_channels) if c != sync_channel]
    channels = list(channels)
    if len(channels) != n_rx:
        raise ValueError(f"waveform has n_rx={n_rx} but {len(channels)} data channels selected ({channels})")
    if not rec.is_complex and wf.complex_adc:
        raise ValueError("recording is real-valued but the waveform expects complex (I/Q) samples")

    starts = pulse_starts(
        rec, timing, pri_samples, pulse_offset, sync_channel, _get(params, g, "threshold"), channels[0]
    )
    starts = starts[starts + fast_offset + n_fast <= rec.n_samples]
    # doppler_sign=-1 stores the chirps backwards; an FMCW waveform must say so, because its
    # range-Doppler coupling follows the velocity as recorded (see FMCW.chirps_reversed)
    wf_out = wf
    if doppler_sign == -1 and hasattr(wf, "chirps_reversed"):
        wf_out = replace(wf, chirps_reversed=not wf.chirps_reversed)
    convention = _ext(g, "convention", "unknown (assumed radarbench)")
    k = 0
    for first in range(0, len(starts) - frame_pulses + 1, frame_stride):
        st = starts[first : first + frame_pulses] + fast_offset
        lo, hi = int(st[0]), int(st[-1]) + n_fast
        block = rec.samples(lo, hi - lo)[channels]  # (n_rx, hi-lo)
        if conjugate:
            block = np.conj(block)
        if f_if:
            n_abs = np.arange(lo, hi)
            block = block * np.exp(-2j * np.pi * f_if * n_abs / fs)[None]
        idx = (st - lo)[:, None] + np.arange(n_fast)[None, :]
        cube = block[:, idx]
        if not wf.complex_adc:
            cube = cube.real
        if doppler_sign == -1:
            cube = cube[:, ::-1, :]
        yield Frame(
            t=(lo + (hi - lo) / 2) / fs,
            raw=np.ascontiguousarray(cube),
            waveform=wf_out,
            meta={
                "frame_number": k,
                "first_sample": lo,
                "frequency": rec.frequency,
                "device_convention": f"SigMF IQ, convention: {convention}" + ("; conjugated" if conjugate else ""),
                "doppler_sign": doppler_sign,
            },
        )
        k += 1


@register_device
class SigMFRadar(Adapter):
    """Any SDR radar recording in SigMF (.sigmf-meta + .sigmf-data, or .sigmf archive) -> raw frames.

    Uses the ``radarbench:`` fields when present (files written by
    :func:`write_frames`); otherwise pass ``waveform=`` and the timing keywords
    (``pri_samples``, ``pulse_offset``, ``fast_offset``, ``frame_stride``,
    ``timing``, ``sync_channel``, ``threshold``, ``if_frequency``). Also:
    ``channels`` (which recorded channels are receivers), ``conjugate``
    (spectrum inverted by the radio), ``doppler_sign`` (+1/-1), ``normalize``.
    Not verified on hardware (see module docstring).
    """

    name = "sigmf"
    description = "SigMF IQ recording from any SDR radar (Pluto, USRP, HackRF, bladeRF, GNU Radio)"
    kind = "raw"
    file_patterns = ("*.sigmf-meta", "*.sigmf-data", "*.sigmf")
    vendor_docs = (SPEC_URL, "https://sigmf.org")
    hardware_verified = False

    def open(self, path, waveform=None, normalize: bool = True, **params):
        _refuse_unknown(params)
        rec = read_sigmf(path, normalize=normalize)
        return iter_frames(rec, waveform, **params)
