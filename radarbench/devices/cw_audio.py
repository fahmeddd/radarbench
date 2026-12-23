"""CW Doppler modules (HB100, CDM324 and similar) recorded through a sound card or ADC.

First principles
----------------
A CW Doppler module transmits one steady tone (10.525 GHz for the HB100,
24.125 GHz for the CDM324) and mixes the echo with the same tone. What comes
out of its "IF" pin is a low audio-frequency signal at the **Doppler
frequency**

    f_D = 2 |v| / lambda          (HB100: 70 Hz per m/s, CDM324: 161 Hz per m/s)

so a sound card (or any ADC) is a perfectly good receiver: a person walking at
1.5 m/s makes a ~105 Hz hum on an HB100. You need an amplifier between module
and sound card (the IF is microvolts to millivolts).

* **One IF output** (HB100, CDM324, coffee-can Doppler mode): one *real*
  channel. A real signal's spectrum is symmetric, so +v and -v look the same:
  you get **speed, not direction**. Record it as a mono WAV (or pick one
  channel of a stereo file with ``channel=``).
* **Two outputs, I and Q** (quadrature modules): the two mixers are 90 deg
  apart, so ``I + jQ`` is a complex signal whose frequency is *signed*:
  approaching and receding targets fall on opposite sides of 0 Hz. Record I
  and Q as the two channels of a stereo WAV.

radarbench convention: complex baseband ``exp(-j 2 pi fc tau)``, so a target
moving **away** (``tau`` growing) gives a **negative** Doppler frequency and is
reported as **positive velocity**. We form ``z = I + jQ`` (channels from
``iq_channels``, default left = I, right = Q). Whether your module's I really
leads Q for an approaching target depends on its internal wiring and is not
standardised, so ``doppler_sign=-1`` flips it (implemented as ``conj(z)``,
which mirrors the spectrum exactly).

Two adapters (both read ``*.wav``):

* ``cw-audio`` (kind ``raw``): frames of ``block`` samples as a
  :class:`~radarbench.waveforms.CWDoppler` cube ``(1, block, 1)`` for
  :class:`~radarbench.pipeline.RadarPipeline`; real for mono, complex for I/Q.
* ``cw-audio-speed`` (kind ``speed``): per block, the strongest Doppler
  peaks as :class:`~radarbench.detection.Detection` objects (``range`` NaN).
  Mono: velocity is the (unsigned) speed and ``meta["signed"] = False``.

Status: ``hardware_verified = False``. Tested with radarbench simulations
written as WAV. On a real module check first: (1) the carrier (the HB100
varies by unit and country: 10.525 GHz is the common EU/US version; measure
yours if speed must be exact); (2) the amplifier's high-pass and the sound
card's low-pass limit the speed range (44.1 kHz audio reaches ~300 m/s on an
HB100); (3) for I/Q, walk away from the module: velocity must be positive,
otherwise ``doppler_sign=-1``; (4) I/Q gain and phase imbalance leaves a
mirror image of each target on the opposite side (typically 20-30 dB down).

Sources: HB100 datasheet https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/6360/HB100.pdf ;
CDM324 (24.125 GHz, single IF output; no manufacturer datasheet is published, so this is a
community note on driving it) https://hackaday.com/2017/03/31/the-right-circuit-turns-doppler-module-into-a-sensor ;
WAV format (RIFF; format tags 1 = PCM, 3 = IEEE float, 0xFFFE = extensible):
https://learn.microsoft.com/en-us/windows/win32/medfound/waveformatex ;
WAV/coffee-can Doppler mode: :mod:`radarbench.coffeecan`.
"""

from __future__ import annotations

import math
import struct
import wave

import numpy as np

from ..coffeecan import DEFAULT_DOPPLER_FC as _COFFEECAN_FC
from ..coffeecan import read_wav as _read_pcm_wav
from ..coffeecan import write_wav
from ..detection import Detection, parabolic_offset
from ..processing import get_window
from ..waveforms import CWDoppler
from ..waveforms.base import C
from . import Adapter, Frame, register_device

#: Carrier frequency of common modules, Hz.
# Carrier frequencies. Coffee-can: the MIT course's ISM-band Doppler setting (Vtune 3.2 V,
# read_data_doppler.m), shared with radarbench.coffeecan so both adapters agree.
MODULES = {"hb100": 10.525e9, "cdm324": 24.125e9, "coffeecan": _COFFEECAN_FC}


def carrier(module: str | None = "hb100", fc: float | None = None) -> float:
    """Carrier for a named module, or ``fc`` if given."""
    if fc is not None:
        return float(fc)
    try:
        return MODULES[str(module).lower()]
    except KeyError:
        raise ValueError(f"unknown module {module!r}: one of {sorted(MODULES)} or pass fc=") from None


def hz_per_mps(fc: float) -> float:
    """Doppler frequency per m/s of radial speed: ``2 fc / c``."""
    return 2 * fc / C


_KSDATAFORMAT_FLOAT = bytes.fromhex("0300000000001000800000aa00389b71")  # subformat GUID, IEEE float
_KSDATAFORMAT_PCM = bytes.fromhex("0100000000001000800000aa00389b71")


def read_wav(path) -> tuple[int, np.ndarray]:
    """Read a WAV file: PCM 8/16/24/32-bit (via :func:`radarbench.coffeecan.read_wav`) **or IEEE
    float 32/64-bit** (format tag 3, or 0xFFFE extensible with the float or PCM sub-format), as
    many sound-card recorders write. Returns ``(sample_rate, (n_samples, n_channels))`` in [-1, 1]."""
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise ValueError(f"{path}: not a RIFF/WAVE file")
        fmt = data = None
        while True:
            ch = f.read(8)
            if len(ch) < 8:
                break
            cid, size = ch[:4], struct.unpack("<I", ch[4:])[0]
            body = f.read(size)
            if size % 2:
                f.read(1)  # chunks are padded to an even length
            if cid == b"fmt ":
                fmt = body
            elif cid == b"data":
                data = body
                if fmt is not None:
                    break
    if fmt is None or data is None or len(fmt) < 16:
        raise ValueError(f"{path}: WAV without a fmt or data chunk")
    tag, nch, fs, _, block_align, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == 0xFFFE and len(fmt) >= 40:
        sub = fmt[24:40]
        tag = 3 if sub == _KSDATAFORMAT_FLOAT else 1 if sub == _KSDATAFORMAT_PCM else tag
        if tag == 1 and bits in (8, 16, 24, 32):
            width = bits // 8
            if width == 1:
                x = (np.frombuffer(data, np.uint8).astype(np.float64) - 128) / 128
            elif width == 3:
                b = np.frombuffer(data[: len(data) // 3 * 3], np.uint8).reshape(-1, 3).astype(np.int32)
                v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
                x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float64) / (1 << 23)
            else:
                x = np.frombuffer(data[: len(data) // width * width], f"<i{width}").astype(np.float64) / 2.0 ** (
                    bits - 1
                )
            return fs, x[: len(x) // nch * nch].reshape(-1, nch)
    if tag == 3:
        if bits not in (32, 64):
            raise ValueError(f"{path}: {bits}-bit float WAV is not supported (32 or 64)")
        x = np.frombuffer(data[: len(data) // (bits // 8) * (bits // 8)], f"<f{bits // 8}").astype(np.float64)
        return fs, x[: len(x) // nch * nch].reshape(-1, nch)
    if tag != 1:
        raise ValueError(f"{path}: WAV format tag {tag:#x} is not supported (PCM or IEEE float only)")
    try:
        return _read_pcm_wav(path)
    except (wave.Error, EOFError) as e:
        raise ValueError(f"{path}: unreadable PCM WAV ({e})") from e


def write_float_wav(path, fs: int, channels) -> None:
    """Write IEEE-float 32-bit WAV (format tag 3), ``channels`` a list of 1-D arrays."""
    x = np.column_stack(channels).astype("<f4")
    nch = x.shape[1]
    pcm = x.tobytes()
    fmt = struct.pack("<HHIIHH", 3, nch, int(fs), int(fs) * 4 * nch, 4 * nch, 32)
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(pcm)) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm)


def to_signal(
    data: np.ndarray,
    iq: bool | None = None,
    iq_channels=(0, 1),
    channel: int = 0,
    doppler_sign: int = 1,
    remove_dc: bool = True,
) -> np.ndarray:
    """``(n, n_channels)`` audio -> 1-D signal: complex ``I + jQ`` (I/Q) or real (one channel).

    ``iq=None`` means I/Q exactly when the file has two channels.
    """
    if doppler_sign not in (1, -1):
        raise ValueError("doppler_sign must be +1 or -1")
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if iq is None:
        iq = data.shape[1] == 2
    if iq:
        if data.shape[1] < 2:
            raise ValueError("I/Q needs two channels")
        z = data[:, iq_channels[0]] + 1j * data[:, iq_channels[1]]
        if doppler_sign == -1:
            z = np.conj(z)
    else:
        z = data[:, channel].copy()
    if remove_dc:
        z = z - z.mean()
    return z


def cw_waveform(fc: float, sample_rate: float, block: int, iq: bool) -> CWDoppler:
    return CWDoppler(fc=fc, sample_rate=sample_rate, n_samples=int(block), n_rx=1, complex_adc=bool(iq))


def speed_detections(
    block_sig: np.ndarray,
    fs: float,
    fc: float,
    min_speed: float = 0.2,
    max_targets: int = 1,
    snr_db_min: float = 12.0,
    window: str = "hann",
) -> list[Detection]:
    """Strongest Doppler peaks of one block as Detections (velocity + = receding).

    Real input: speed only (velocity >= 0). Complex input (radarbench convention):
    negative frequency = receding -> positive velocity. SNR is relative to the
    median of the spectrum (the noise floor).
    """
    x = np.asarray(block_sig)
    n = len(x)
    w = get_window(window, n)
    lam = C / fc
    if np.iscomplexobj(x):
        spec = np.abs(np.fft.fftshift(np.fft.fft(x * w))) ** 2
        f = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs))
        vel = -f * lam / 2
    else:
        spec = np.abs(np.fft.rfft(x * w)) ** 2
        f = np.fft.rfftfreq(n, 1 / fs)
        vel = f * lam / 2
    floor = max(float(np.median(spec)), 1e-30)
    p_db = 10 * np.log10(np.maximum(spec, 1e-30))
    ok = np.abs(vel) >= min_speed
    is_peak = np.zeros(len(spec), bool)
    is_peak[1:-1] = (spec[1:-1] >= spec[:-2]) & (spec[1:-1] > spec[2:])
    cand = np.flatnonzero(is_peak & ok & (spec > floor * 10 ** (snr_db_min / 10)))
    cand = cand[np.argsort(spec[cand])[::-1]][:max_targets]
    dv = vel[1] - vel[0]
    out = []
    for i in cand:
        off = parabolic_offset(p_db[i - 1], p_db[i], p_db[i + 1])
        out.append(
            Detection(
                range=math.nan,
                velocity=float(vel[i] + off * dv),
                angle_deg=0.0,
                snr_db=float(10 * math.log10(spec[i] / floor)),
                power=float(spec[i]),
                range_bin=0,
                doppler_bin=int(i),
            )
        )
    return out


def _load(path, module, fc, iq, iq_channels, channel, doppler_sign, remove_dc):
    fs, data = read_wav(path)
    if len(data) == 0:
        raise ValueError(f"{path}: the WAV file holds no samples")
    z = to_signal(data, iq, iq_channels, channel, doppler_sign, remove_dc)
    conv = (
        "stereo WAV: z = ch%d + j ch%d (I + jQ); receding -> negative f_D" % tuple(iq_channels)
        if np.iscomplexobj(z)
        else f"mono/real WAV channel {channel}: speed only, no direction"
    )
    return fs, z, carrier(module, fc), conv


def _check_block(block, fs, n) -> int:
    block = int(block or round(0.1 * fs))
    if block < 2:
        raise ValueError("block must be at least 2 samples")
    if block > n:
        raise ValueError(
            f"recording ({n} samples, {n / fs:.3f} s) is shorter than one block ({block} samples); "
            "pass a smaller block="
        )
    return block


def write_iq_wav(path, fs: int, z: np.ndarray, iq_channels=(0, 1)) -> None:
    """Write a complex signal as a stereo I/Q WAV (16-bit), ``z`` scaled to [-1, 1]."""
    ch = [None, None]
    ch[iq_channels[0]], ch[iq_channels[1]] = np.real(z), np.imag(z)
    write_wav(path, fs, ch)


@register_device
class CWAudio(Adapter):
    """CW Doppler module (HB100, CDM324, ...) WAV -> raw CWDoppler frames.

    Params: ``module`` ('hb100', 'cdm324', 'coffeecan') or ``fc``; ``block``
    (samples per frame, default 0.1 s); ``iq`` (None = stereo means I/Q);
    ``iq_channels`` (I, Q channel indices); ``channel`` (for one real channel);
    ``doppler_sign`` (+1/-1; I/Q only); ``remove_dc``. Not verified on hardware.
    """

    name = "cw-audio"
    description = "CW Doppler module (HB100, CDM324, I/Q modules) via sound card WAV: raw CW frames"
    kind = "raw"
    file_patterns = ("*.wav",)
    vendor_docs = (
        "https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/6360/HB100.pdf",
        "https://hackaday.com/2017/03/31/the-right-circuit-turns-doppler-module-into-a-sensor",
    )
    hardware_verified = False

    def open(
        self,
        path,
        module: str = "hb100",
        fc: float | None = None,
        block: int | None = None,
        iq: bool | None = None,
        iq_channels=(0, 1),
        channel: int = 0,
        doppler_sign: int = 1,
        remove_dc: bool = True,
        **_,
    ):
        fs, z, fc, conv = _load(path, module, fc, iq, iq_channels, channel, doppler_sign, remove_dc)
        block = _check_block(block, fs, len(z))
        wf = cw_waveform(fc, fs, block, np.iscomplexobj(z))
        for k, i in enumerate(range(0, len(z) - block + 1, block)):
            yield Frame(
                t=(i + block / 2) / fs,
                raw=z[i : i + block].reshape(1, block, 1),
                waveform=wf,
                meta={
                    "frame_number": k,
                    "device_convention": conv,
                    "signed": bool(np.iscomplexobj(z)),
                    "doppler_sign": doppler_sign,
                },
            )


@register_device
class CWAudioSpeed(Adapter):
    """CW Doppler module WAV -> speed readouts (strongest peaks per block).

    Same params as ``cw-audio`` plus ``min_speed`` (m/s, 0.2), ``max_targets`` (1),
    ``snr_db_min`` (12 dB over the spectrum median), ``overlap`` (0..0.9).
    """

    name = "cw-audio-speed"
    description = "CW Doppler module (HB100, CDM324, I/Q modules) via sound card WAV: speed vs time"
    kind = "speed"
    file_patterns = ("*.wav",)
    vendor_docs = CWAudio.vendor_docs
    hardware_verified = False

    def open(
        self,
        path,
        module: str = "hb100",
        fc: float | None = None,
        block: int | None = None,
        iq: bool | None = None,
        iq_channels=(0, 1),
        channel: int = 0,
        doppler_sign: int = 1,
        remove_dc: bool = True,
        min_speed: float = 0.2,
        max_targets: int = 1,
        snr_db_min: float = 12.0,
        overlap: float = 0.0,
        **_,
    ):
        fs, z, fc, conv = _load(path, module, fc, iq, iq_channels, channel, doppler_sign, remove_dc)
        block = _check_block(block, fs, len(z))
        hop = max(1, int(round(block * (1 - overlap))))
        signed = bool(np.iscomplexobj(z))
        for k, i in enumerate(range(0, len(z) - block + 1, hop)):
            seg = z[i : i + block]
            dets = speed_detections(seg - seg.mean(), fs, fc, min_speed, max_targets, snr_db_min)
            yield Frame(
                t=(i + block / 2) / fs,
                detections=dets,
                meta={"frame_number": k, "device_convention": conv, "signed": signed, "doppler_sign": doppler_sign},
            )
