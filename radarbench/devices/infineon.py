"""Infineon XENSIV BGT60 (60 GHz FMCW) recordings: SDK frame arrays and raw FIFO dumps.

First principles: what a BGT60 hands you
----------------------------------------
The BGT60TRxx chips are 60 GHz FMCW radars with up to 3 receivers. Each chirp
sweeps from a lower to an upper frequency; the received echo is mixed with the
transmitted chirp, leaving a *beat tone* whose frequency is proportional to
range (see :mod:`radarbench.waveforms.fmcw`). The chip digitises that tone with a
**real** (not I/Q) 12-bit ADC: values 0..4095, sitting around mid-scale. A
frame is ``num_chirps_per_frame`` chirps, one every ``chirp_repetition_time_s``,
on every enabled receiver.

So a frame is exactly a radarbench raw cube ``(n_rx, n_chirps, n_samples)`` of
real numbers, and the configuration maps to :class:`radarbench.FMCW` with
``complex_adc=False``:

=============================  ==========================================
BGT60 setting                  radarbench FMCW field
=============================  ==========================================
lower / start frequency        ``fc`` (chirp start)
upper - lower frequency        ``bandwidth``
num_samples / sample_rate      ``chirp_duration`` (the sampled ramp)
chirp_repetition_time - ramp   ``idle_time``
num_chirps_per_frame           ``n_chirps``
rx_antennas / rx_mask          ``n_rx``
=============================  ==========================================

Assumption (check on hardware): the configured lower/upper frequencies are the
band swept *while the ADC samples*, so range resolution is ``c / (2 B)`` (this
is how Infineon's configurator and examples state range resolution).

Velocity sign: proven, not assumed. A real beat signal ``cos(2 pi (fc tau + S
tau t))`` is the same whichever way the mixer multiplies, and radarbench's real-ADC
FMCW processing (positive-frequency half, conjugated) yields ``+ = receding``
for an up-chirp. A down-chirp (start > end) flips that; the adapter undoes it by
reversing the chirp order, which reverses the Doppler phase progression.
``doppler_sign=-1`` applies the same reversal if you need to flip it anyway.

ADC offset removal (``remove_dc=True``): the real ADC sits at mid-scale
(~2048 codes), a constant. The adapter subtracts **one mean per receiver over
the whole frame**, never each chirp's own mean: unless the beat tone fits a
whole number of cycles in a chirp, a chirp's mean contains a piece of the
target's beat whose phase rotates with Doppler, so subtracting it per chirp
injects a Doppler-modulated tone at range 0 - a ghost target at 0 m with the
*negated* velocity, which at high SNR can outshine the real one.

Formats supported
-----------------
1. **SDK frame arrays** (``.npy`` / ``.npz``): the Radar SDK Python wrapper's
   ``get_next_frame()`` returns ``(num_rx, num_chirps, num_samples)`` per
   frame; a recording is those frames stacked ``(n_frames, n_rx, n_chirps,
   n_samples)`` (a 3-D array is one frame). Infineon does not publicly
   document an on-disk recording layout (the Radar Fusion GUI and ifxdaq file
   layouts are described only in the tools' own help), so this adapter
   supports this array layout plus a **JSON metadata sidecar**.
2. **Raw FIFO dumps** (``.bin``): samples in the sensor FIFO order, all enabled
   ADC channels interleaved per sample instant, chirps in sequence; either one
   ``uint16`` per 12-bit sample (what the open-source Infineon driver's
   ``xensiv_bgt60trxx_get_fifo_data`` returns) or packed 12-bit words MSB-first
   (two samples in three bytes, as the SPI burst sends them).

Metadata sidecar (``<stem>.json``, else ``config.json`` next to the data, or
``config=`` dict/path): either the **bgt60-configurator JSON** documented in
Infineon's sensor-xensiv-bgt60trxx README::

    {"device_config": {"fmcw_single_shape": {
        "rx_antennas": [1, 2, 3], "tx_antennas": [1], "lower_frequency_Hz": 58.5e9,
        "upper_frequency_Hz": 62.5e9, "num_chirps_per_frame": 32,
        "num_samples_per_chirp": 64, "chirp_repetition_time_s": 3e-4,
        "frame_repetition_time_s": 0.03, "sample_rate_Hz": 2e6, ...}}}

or SDK-style keys (``start_frequency_Hz``, ``end_frequency_Hz``,
``sample_rate_Hz``, ``num_samples``, ``num_chirps``, ``rx_mask``,
``chirp_repetition_time_s``, ``frame_repetition_time_s``; flat or with the
chirp fields under ``"chirp"``). The configurator's generated C header
(``#define ..._CONF_START_FREQ_HZ``) is read by :func:`parse_configurator_header`.

Hardware status: ``hardware_verified = False`` - written from documentation
only. On real hardware check first: (1) a reflector at a known distance lands
at the right range (sampled-bandwidth assumption); (2) the receiver order and
geometry (the BGT60TR13C's three receivers are not a uniform line - pass
``rx_positions`` before trusting angles); (3) FIFO dumps: the interleave order
and the packing; (4) walking away gives positive velocity.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import numpy as np

from ..waveforms import FMCW
from . import Adapter, Frame, register_device

DEVICE_CONVENTION = (
    "BGT60 real 12-bit ADC (0..4095, mid-scale offset), frame (n_rx, n_chirps, n_samples); "
    "real beat signal -> velocity sign follows from physics (+ = receding for up-chirps)"
)


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


def _mask_to_count(mask: int) -> int:
    return bin(int(mask)).count("1")


def normalize_config(cfg: dict) -> dict:
    """Bring any supported metadata dict to one flat form::

    {f_start, f_end, sample_rate, n_samples, n_chirps, n_rx, chirp_repetition_time,
     frame_repetition_time, rx_antennas}
    """
    c = dict(cfg)
    if "device_config" in c:
        dc = c["device_config"]
        if "fmcw_single_shape" not in dc:
            raise ValueError(
                "device_config has no 'fmcw_single_shape' (only that documented shape is supported; "
                f"found keys {sorted(dc)})"
            )
        c = dict(dc["fmcw_single_shape"])
    if "chirp" in c and isinstance(c["chirp"], dict):
        c = {**c, **c.pop("chirp")}

    def pick(*names, default=None):
        for n in names:
            if n in c and c[n] is not None:
                return c[n]
        return default

    f0 = pick("lower_frequency_Hz", "start_frequency_Hz", "start_freq_hz")
    f1 = pick("upper_frequency_Hz", "end_frequency_Hz", "end_freq_hz")
    fs = pick("sample_rate_Hz", "sample_rate", "adc_samplerate_Hz")
    ns = pick("num_samples_per_chirp", "num_samples")
    nc = pick("num_chirps_per_frame", "num_chirps")
    crt = pick("chirp_repetition_time_s")
    if None in (f0, f1, fs, ns, nc):
        raise ValueError(
            "metadata needs start/end (lower/upper) frequency, sample rate, samples per chirp and chirps per frame"
        )
    rx = pick("rx_antennas")
    if rx is not None:
        rx = [int(a) for a in (rx if isinstance(rx, (list, tuple)) else [rx])]
        n_rx = len(rx)
    elif pick("rx_mask") is not None:
        m = int(pick("rx_mask"))
        rx = [i + 1 for i in range(16) if m >> i & 1]
        n_rx = _mask_to_count(m)
    else:
        n_rx = int(pick("num_rx_antennas", "num_rx", default=1))
        rx = list(range(1, n_rx + 1))
    ramp = int(ns) / float(fs)
    return {
        "f_start": float(f0),
        "f_end": float(f1),
        "sample_rate": float(fs),
        "n_samples": int(ns),
        "n_chirps": int(nc),
        "n_rx": int(n_rx),
        "rx_antennas": rx,
        "chirp_repetition_time": float(crt) if crt is not None else ramp,
        "frame_repetition_time": pick("frame_repetition_time_s"),
    }


def parse_configurator_header(text: str, preset: str | None = None) -> dict:
    """Read the ``#define [Pn_]XENSIV_BGT60TRXX_CONF_*`` values of a configurator-generated header."""
    out = {}
    for m in re.finditer(r"#define\s+(\w*?)XENSIV_BGT60TRXX_CONF_(\w+)\s+\(?\s*([-+0-9.eE]+)\s*\)?", text):
        pre, key, val = m.group(1), m.group(2), m.group(3)
        if preset is not None and pre != preset:
            continue
        out.setdefault(key, float(val))
    need = {
        "START_FREQ_HZ": "start_frequency_Hz",
        "END_FREQ_HZ": "end_frequency_Hz",
        "SAMPLE_RATE": "sample_rate_Hz",
        "NUM_SAMPLES_PER_CHIRP": "num_samples",
        "NUM_CHIRPS_PER_FRAME": "num_chirps",
        "NUM_RX_ANTENNAS": "num_rx_antennas",
        "CHIRP_REPETITION_TIME_S": "chirp_repetition_time_s",
        "FRAME_REPETITION_TIME_S": "frame_repetition_time_s",
    }
    cfg = {v: out[k] for k, v in need.items() if k in out}
    for k in ("num_samples", "num_chirps", "num_rx_antennas"):
        if k in cfg:
            cfg[k] = int(cfg[k])
    return cfg


def bgt60_waveform(cfg: dict, rx_spacing: float | None = None, rx_positions: tuple | None = None) -> FMCW:
    """radarbench :class:`FMCW` (real ADC) for a BGT60 configuration (any supported dict form)."""
    n = normalize_config(cfg)
    ramp = n["n_samples"] / n["sample_rate"]
    idle = max(n["chirp_repetition_time"] - ramp, 0.0)
    return FMCW(
        fc=min(n["f_start"], n["f_end"]),
        bandwidth=abs(n["f_end"] - n["f_start"]),
        chirp_duration=ramp,
        sample_rate=n["sample_rate"],
        n_samples=n["n_samples"],
        n_chirps=n["n_chirps"],
        idle_time=idle,
        n_rx=n["n_rx"],
        rx_spacing=rx_spacing,
        rx_positions=rx_positions,
        complex_adc=False,
    )


def _load_config(data_path: Path, config):
    if isinstance(config, dict):
        return config
    if config is not None:
        p = Path(config)
        txt = p.read_text(encoding="utf-8")
        return parse_configurator_header(txt) if p.suffix.lower() == ".h" else json.loads(txt)
    stem = data_path.name
    for suf in (".raw.bin", ".npy", ".npz", ".bin"):
        if stem.lower().endswith(suf):
            stem = stem[: -len(suf)]
            break
    cands = [data_path.with_name(stem + ".json"), data_path.parent / "config.json"]
    for c in cands:
        if c.is_file():
            return json.loads(c.read_text(encoding="utf-8"))
    jsons = sorted(data_path.parent.glob("*.json"))
    if len(jsons) == 1:
        return json.loads(jsons[0].read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"no metadata for {data_path.name}: put {stem}.json or config.json next to it, or pass config="
    )


# ---------------------------------------------------------------------------
# FIFO byte layout
# ---------------------------------------------------------------------------


def unpack12(buf: bytes) -> np.ndarray:
    """Packed 12-bit words, MSB first (3 bytes -> 2 samples) -> uint16 array."""
    b = np.frombuffer(buf, dtype=np.uint8)
    if len(b) % 3:
        raise ValueError("packed 12-bit data must be a multiple of 3 bytes")
    b = b.reshape(-1, 3).astype(np.uint16)
    out = np.empty((len(b), 2), dtype=np.uint16)
    out[:, 0] = (b[:, 0] << 4) | (b[:, 1] >> 4)
    out[:, 1] = ((b[:, 1] & 0x0F) << 8) | b[:, 2]
    return out.ravel()


def pack12(samples) -> bytes:
    """Inverse of :func:`unpack12` (even number of 12-bit samples)."""
    s = np.asarray(samples, dtype=np.uint16)
    if len(s) % 2 or s.max(initial=0) > 0x0FFF:
        raise ValueError("need an even number of samples in 0..4095")
    s = s.reshape(-1, 2)
    out = np.empty((len(s), 3), dtype=np.uint8)
    out[:, 0] = s[:, 0] >> 4
    out[:, 1] = ((s[:, 0] & 0x0F) << 4) | (s[:, 1] >> 8)
    out[:, 2] = s[:, 1] & 0xFF
    return out.tobytes()


def fifo_to_frames(samples: np.ndarray, n_rx: int, n_chirps: int, n_samples: int) -> np.ndarray:
    """FIFO-ordered samples (chirp, sample, rx fastest) -> ``(n_frames, n_rx, n_chirps, n_samples)``."""
    per = n_rx * n_chirps * n_samples
    n_frames = len(samples) // per
    if n_frames == 0:
        raise ValueError(f"fewer samples ({len(samples)}) than one frame ({per})")
    x = np.asarray(samples[: n_frames * per]).reshape(n_frames, n_chirps, n_samples, n_rx)
    return x.transpose(0, 3, 1, 2)


def frames_to_fifo(frames: np.ndarray) -> np.ndarray:
    """Inverse of :func:`fifo_to_frames` (flat, FIFO order)."""
    return np.ascontiguousarray(np.asarray(frames).transpose(0, 2, 3, 1)).ravel()


def quantize12(x: np.ndarray, scale: float, offset: float = 2048.0) -> np.ndarray:
    """Float samples -> 12-bit ADC codes ``clip(round(offset + scale * x), 0, 4095)`` (for simulations)."""
    return np.clip(np.round(offset + scale * np.asarray(x)), 0, 4095).astype(np.uint16)


# ---------------------------------------------------------------------------
# adapters
# ---------------------------------------------------------------------------


def _yield_frames(frames, cfg, wf, doppler_sign, remove_dc, source):
    n = normalize_config(cfg)
    down = n["f_end"] < n["f_start"]
    flip = down ^ (doppler_sign == -1)
    frt = n["frame_repetition_time"] or wf.dwell_time
    if flip and hasattr(wf, "chirps_reversed"):  # chirps stored backwards (see FMCW.chirps_reversed)
        wf = dataclasses.replace(wf, chirps_reversed=not wf.chirps_reversed)
    for k, fr in enumerate(frames):
        x = np.asarray(fr, dtype=np.float64)
        if x.ndim == 2:
            x = x[None]
        if x.shape != wf.raw_shape:
            raise ValueError(f"frame shape {x.shape} does not match metadata {wf.raw_shape}")
        if remove_dc:  # ADC mid-scale offset: ONE constant per receiver (see the module docstring)
            x = x - x.mean(axis=(-2, -1), keepdims=True)
        if flip:
            x = x[:, ::-1, :]
        yield Frame(
            t=k * float(frt),
            raw=x,
            waveform=wf,
            meta={
                "frame_number": k,
                "device_convention": DEVICE_CONVENTION,
                "source": source,
                "rx_antennas": n["rx_antennas"],
                "down_chirp": down,
            },
        )


def _check_sign(doppler_sign):
    if doppler_sign not in (1, -1):
        raise ValueError("doppler_sign must be +1 or -1")


@register_device
class InfineonBGT60(Adapter):
    """Infineon BGT60 frames saved from the Radar SDK as .npy/.npz + JSON metadata sidecar.

    Array layout ``(n_frames, n_rx, n_chirps, n_samples)`` (or one frame
    ``(n_rx, n_chirps, n_samples)``), 12-bit codes or the SDK's normalised floats.
    Params: ``config`` (dict or path; default ``<stem>.json`` / ``config.json``),
    ``key`` (array name inside an .npz), ``remove_dc`` (True), ``doppler_sign``
    (+1; -1 reverses chirp order), ``rx_spacing`` / ``rx_positions``.
    Not yet checked on real hardware: see the module docstring.
    """

    name = "infineon-bgt60"
    description = "Infineon XENSIV BGT60 60 GHz FMCW frames (.npy/.npz, SDK layout) + JSON metadata"
    kind = "raw"
    file_patterns = ("*.npy", "*.npz")
    vendor_docs = (
        "https://github.com/Infineon/sensor-xensiv-bgt60trxx (Apache-2.0: README configurator JSON "
        "'device_config.fmcw_single_shape', FIFO read API)",
        "https://community.infineon.com/t5/Radar-sensor/The-order-of-raw-data-recorded-by-Radar-Fusion-GUI/m-p/350759",
        "https://community.infineon.com/t5/Radar-sensor/About-recording-data-of-Radar-Fusion-GUI/m-p/383284",
        "https://www.infineon.com/cms/en/product/evaluation-boards/kit_csk_bgt60tr13c/",
    )
    hardware_verified = False

    def matches(self, path) -> bool:
        """Claim an .npy/.npz only when a BGT60 metadata sidecar sits next to it
        (arrays are a generic container, other adapters read .npy/.npz too)."""
        if not super().matches(path) or str(path).lower().endswith(".orad.npz"):
            return False
        try:
            normalize_config(_load_config(Path(path), None))
            return True
        except Exception:  # noqa: BLE001 - no/other sidecar: not ours
            return False

    def open(
        self,
        path,
        config=None,
        key: str | None = None,
        remove_dc: bool = True,
        doppler_sign: int = 1,
        rx_spacing: float | None = None,
        rx_positions: tuple | None = None,
        **_,
    ):
        _check_sign(doppler_sign)
        p = Path(path)
        cfg = _load_config(p, config)
        wf = bgt60_waveform(cfg, rx_spacing, rx_positions)
        arr = np.load(p, allow_pickle=False)
        if isinstance(arr, np.lib.npyio.NpzFile):
            with arr:
                names = arr.files
                k = key or next((n for n in ("frames", "data", "radar", "adc") if n in names), names[0])
                arr = arr[k]
        if arr.ndim == 3:
            arr = arr[None]
        if arr.ndim != 4:
            raise ValueError(f"expected (n_frames, n_rx, n_chirps, n_samples), got shape {arr.shape}")
        yield from _yield_frames(arr, cfg, wf, doppler_sign, remove_dc, "sdk-array")


@register_device
class InfineonBGT60Fifo(Adapter):
    """Infineon BGT60 raw FIFO dump (.bin) + JSON metadata sidecar.

    Samples in FIFO order (receivers interleaved per sample, chirps in
    sequence). Params: ``packed`` (False: little-endian uint16 per sample;
    True: 12-bit words MSB-first, 3 bytes per 2 samples), ``config``,
    ``remove_dc``, ``doppler_sign``, ``rx_spacing`` / ``rx_positions``.
    Not yet checked on real hardware: see the module docstring.
    """

    name = "infineon-bgt60-fifo"
    description = "Infineon XENSIV BGT60 raw FIFO dump (.bin, uint16 or packed 12-bit) + JSON metadata"
    kind = "raw"
    file_patterns = ("*.raw.bin", "*.bgt60.bin")
    vendor_docs = InfineonBGT60.vendor_docs
    hardware_verified = False

    def open(
        self,
        path,
        config=None,
        packed: bool = False,
        remove_dc: bool = True,
        doppler_sign: int = 1,
        rx_spacing: float | None = None,
        rx_positions: tuple | None = None,
        **_,
    ):
        _check_sign(doppler_sign)
        p = Path(path)
        cfg = _load_config(p, config)
        n = normalize_config(cfg)
        wf = bgt60_waveform(cfg, rx_spacing, rx_positions)
        buf = p.read_bytes()
        samples = (
            unpack12(buf[: len(buf) - len(buf) % 3])
            if packed
            else np.frombuffer(buf[: len(buf) - len(buf) % 2], dtype="<u2")
        )
        frames = fifo_to_frames(samples, n["n_rx"], n["n_chirps"], n["n_samples"])
        yield from _yield_frames(frames, cfg, wf, doppler_sign, remove_dc, "fifo-packed12" if packed else "fifo-u16")
