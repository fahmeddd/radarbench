"""The MIT coffee-can radar: presets, a robust WAV reader, and its three modes.

What it is
----------
MIT Lincoln Laboratory's short course "Build a Small Radar System Capable of
Sensing Range, Doppler, and Synthetic Aperture Radar Imaging" (MIT
OpenCourseWare RES.LL-003, IAP 2011) has students build a 2.4 GHz FMCW radar
from connectorized parts, with two coffee cans as antennas. From the course
materials:

* coherent S-band FMCW in the 2.4 GHz ISM band, about 10 mW transmit power,
  about 1 km quoted range for a 10 dBsm target;
* the VCO (a Mini-Circuits ZX95-2536C+) is tuned by a voltage ramp; a 2-3.2 V
  ramp keeps the chirp inside the ISM band. The up-ramp lasts 20 ms and the
  triangle repeats every 40 ms;
* a sync square wave marks the up-ramp;
* there is no data-acquisition board: the laptop's **sound card** records a
  stereo WAV file (normally 44.1 kHz). **Left = sync**, **right = video** (the
  mixer output, amplified and low-pass filtered at 15 kHz by a 4th-order
  filter so the sound card does not alias it).

Three modes, all reproduced here:

1. **Doppler** - the ramp and sync are switched off, so the radar sends one
   steady tone (CW). The video is the Doppler tone ``f_D = 2 v / lambda``;
   FFTs of blocks give speed vs time. One real channel cannot tell
   approaching from receding, so this measures *speed*, not velocity.
2. **Ranging (RTI)** - the ramp is on. Each up-ramp (found from the sync
   channel's edges) is a dechirped range profile: a target at range R makes a
   tone at ``f_b = 2 S R / c`` (S = sweep slope). Subtracting the previous
   profile (2-pulse canceller) removes things that did not move; the stacked
   spectra form a range-time-intensity (RTI) image.
3. **SAR** - the radar is moved along a rail between bursts, with the sync
   blanked while it moves; gaps in the sync mark new positions. The ramps at
   each stop are averaged and backprojected (:mod:`radarbench.sar`).

What varies between builds (and so is a parameter, never a constant)
--------------------------------------------------------------------
* the sweep ``f_start`` / ``f_stop`` (VCO unit and ramp voltage setting) -
  it sets the range scale; measure it (see docs/coffeecan.md);
* the Doppler-mode carrier ``fc`` - it sets the speed scale;
* which channel carries the sync, its polarity, levels, DC offset, clipping,
  sample rate and bit depth (any sound card, any quad op-amp).

:func:`open_wav` handles all of these automatically or stops with a
plain-words error saying what is wrong and how to fix it.
"""

from __future__ import annotations

import math
import struct
import warnings
from dataclasses import dataclass, field

import numpy as np

from .waveforms import FMCW, CWDoppler
from .waveforms.base import C

AUDIO_RATE = 44_100
RAMP_S = 20e-3  # up-ramp duration (course design)
PERIOD_S = 40e-3  # triangle period (course design)

# The course's ISM-band setting: a 2-3.2 V ramp. The course's own processing scripts list
# 2402-2495 MHz for the ramp and 2495 MHz for Doppler mode (Vtune held at 3.2 V).
DEFAULT_F_START = 2.402e9
DEFAULT_F_STOP = 2.495e9
DEFAULT_DOPPLER_FC = 2.495e9

PRESETS = {
    # the course design inside the ISM band
    "ism": dict(
        f_start=2.402e9, f_stop=2.495e9, doppler_fc=2.495e9, ramp_s=RAMP_S, doppler_block_s=0.1, polarity="auto"
    ),
    # the settings MIT's processing scripts use for MIT's own example recordings:
    # VCO swept 2260-2590 MHz (wider than ISM), Doppler with Vtune at +5 V (2590 MHz),
    # 0.25 s Doppler blocks, and "the input appears to be inverted" (sync low during the up-ramp).
    "mit_example": dict(
        f_start=2.260e9, f_stop=2.590e9, doppler_fc=2.590e9, ramp_s=RAMP_S, doppler_block_s=0.25, polarity="inverted"
    ),
}


class CoffeeCanWarning(UserWarning):
    """Something in a recording is unusual but processing can continue (clipping, DC, ...)."""


class WavFormatError(ValueError):
    """The file is not a WAV this reader can decode (the message says why and what to do)."""


# --------------------------------------------------------------------------
# presets
# --------------------------------------------------------------------------


def coffee_can_fmcw(
    f_start: float = DEFAULT_F_START,
    f_stop: float = DEFAULT_F_STOP,
    ramp_s: float = RAMP_S,
    fs: float = AUDIO_RATE,
    n_ramps: int = 1,
    period_s: float | None = None,
) -> FMCW:
    """FMCW description of one (or ``n_ramps``) coffee-can up-ramps.

    The rest of the triangle period (the down-ramp) is treated as idle time.
    The audio input is a single real channel (``complex_adc=False``).
    ``f_start`` / ``f_stop`` are *your* unit's sweep; the slope
    ``S = (f_stop - f_start) / ramp_s`` sets the range scale ``R = f_b c / (2 S)``.
    """
    if f_stop == f_start:
        raise ValueError("f_stop equals f_start: a radar with no sweep cannot measure range")
    period_s = 2 * ramp_s if period_s is None else period_s
    n = int(round(ramp_s * fs))
    return FMCW(
        fc=min(f_start, f_stop),
        bandwidth=abs(f_stop - f_start),
        chirp_duration=ramp_s,
        idle_time=max(period_s - ramp_s, 0.0),
        sample_rate=fs,
        n_samples=n,
        n_chirps=n_ramps,
        n_rx=1,
        complex_adc=False,
    )


def coffee_can_doppler(fc: float = DEFAULT_DOPPLER_FC, fs: float = AUDIO_RATE, block: int | None = None) -> CWDoppler:
    """CW (Doppler-mode) description: ``block`` samples per spectrum (default 0.1 s)."""
    block = int(round(0.1 * fs)) if block is None else int(block)
    return CWDoppler(fc=fc, sample_rate=fs, n_samples=block, n_rx=1, complex_adc=False)


def video_bandwidth_max_range(wf: FMCW, cutoff_hz: float = 15e3) -> float:
    """Largest range the video low-pass filter lets through, m (``f_b = 2 S R / c`` at the cut-off)."""
    return cutoff_hz * C / (2 * wf.slope)


# --------------------------------------------------------------------------
# WAV I/O (standard library only)
# --------------------------------------------------------------------------

_SUB_PCM = bytes.fromhex("0100000000001000800000aa00389b71")
_SUB_FLOAT = bytes.fromhex("0300000000001000800000aa00389b71")
_TAG_NAMES = {2: "Microsoft ADPCM", 6: "A-law", 7: "mu-law", 0x11: "IMA ADPCM", 0x55: "MP3", 0x50: "MPEG"}


@dataclass
class WavInfo:
    """What a WAV file contains: rate, channels, sample format, length."""

    sample_rate: int
    channels: int
    bits: int
    encoding: str  # "pcm" or "float"
    n_frames: int
    truncated: bool = False

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.sample_rate

    @property
    def full_scale(self) -> float:
        """Largest value the format can hold after scaling to [-1, 1] (float WAV may exceed 1)."""
        return 1.0


def _wav_layout(path):
    """Parse the RIFF chunks: returns (WavInfo, data_offset, data_bytes)."""
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
            raise WavFormatError(
                f"{path}: this is not a WAV file (no RIFF/WAVE header). Save the recording as "
                "'WAV (uncompressed PCM)' in your audio program; MP3/AAC/M4A lose the fine detail radar needs."
            )
        f.seek(0, 2)
        file_len = f.tell()
        f.seek(12)
        fmt = None
        data_off = data_len = None
        ds64_data = None
        while True:
            ch = f.read(8)
            if len(ch) < 8:
                break
            cid, size = ch[:4], struct.unpack("<I", ch[4:])[0]
            pos = f.tell()
            if cid == b"ds64":
                body = f.read(min(size, 28))
                if len(body) >= 16:
                    ds64_data = struct.unpack("<Q", body[8:16])[0]
            if cid == b"fmt ":
                fmt = f.read(size)
            elif cid == b"data":
                data_off = pos
                if size == 0xFFFFFFFF and ds64_data is not None:
                    size = ds64_data
                if size == 0 or size == 0xFFFFFFFF or pos + size > file_len:
                    size = file_len - pos  # streaming recorder never filled in the size, or file cut short
                data_len = size
                if fmt is not None:
                    break
            f.seek(pos + size + (size & 1))
    if fmt is None or len(fmt) < 16:
        raise WavFormatError(f"{path}: the WAV has no 'fmt ' chunk, so its sample format is unknown")
    if data_off is None:
        raise WavFormatError(f"{path}: the WAV has no audio ('data' chunk missing)")
    tag, nch, fs, _, block_align, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == 0xFFFE and len(fmt) >= 40:  # WAVE_FORMAT_EXTENSIBLE: the real format is in the GUID
        sub = fmt[24:40]
        tag = 1 if sub == _SUB_PCM else 3 if sub == _SUB_FLOAT else -1
    if tag == 1:
        enc = "pcm"
        if bits not in (8, 16, 24, 32):
            raise WavFormatError(f"{path}: {bits}-bit PCM is not supported (8, 16, 24 or 32-bit)")
    elif tag == 3:
        enc = "float"
        if bits not in (32, 64):
            raise WavFormatError(f"{path}: {bits}-bit float WAV is not supported (32 or 64-bit)")
    else:
        name = _TAG_NAMES.get(tag, f"format code {tag:#x}")
        raise WavFormatError(
            f"{path}: the audio is stored as {name}, a compressed format. Compression throws away the "
            "small tones that carry range and speed. Re-record (or export) as uncompressed PCM WAV."
        )
    if nch < 1:
        raise WavFormatError(f"{path}: the WAV says it has 0 channels")
    width = bits // 8
    frame = width * nch
    n_frames = data_len // frame
    info = WavInfo(int(fs), int(nch), int(bits), enc, int(n_frames), truncated=bool(data_len % frame))
    return info, data_off, n_frames * frame


def wav_info(path) -> WavInfo:
    """Sample rate, channel count, bit depth, encoding and length of a WAV file."""
    return _wav_layout(path)[0]


def read_wav(
    path: str, max_seconds: float | None = None, start_seconds: float = 0.0, dtype=np.float64
) -> tuple[int, np.ndarray]:
    """Read a WAV file. Returns ``(sample_rate, data)`` with data shaped
    ``(n_samples, n_channels)``, scaled so integer full scale is [-1, 1].

    Reads 8-bit (unsigned), 16/24/32-bit PCM and 32/64-bit IEEE float, plain or
    WAVE_FORMAT_EXTENSIBLE headers, and files whose header length is wrong
    (recorder stopped abruptly). ``start_seconds`` / ``max_seconds`` read part of a long file.
    ``dtype=np.float32`` halves the memory for long recordings (a 6-minute stereo file is
    250 MB as float64); float32's 24-bit precision is more than any sound card delivers.
    """
    info, off, nbytes = _wav_layout(path)
    width = info.bits // 8
    frame = width * info.channels
    first = int(round(start_seconds * info.sample_rate))
    count = (
        info.n_frames - first
        if max_seconds is None
        else min(info.n_frames - first, int(round(max_seconds * info.sample_rate)))
    )
    count = max(count, 0)
    with open(path, "rb") as f:
        f.seek(off + first * frame)
        buf = f.read(count * frame)
    buf = buf[: len(buf) // frame * frame]
    dt = np.dtype(dtype)
    if info.encoding == "float":
        x = np.frombuffer(buf, f"<f{width}").astype(dt)
    elif width == 1:
        x = (np.frombuffer(buf, np.uint8).astype(dt) - dt.type(128)) / dt.type(128)
    elif width == 2:
        x = np.frombuffer(buf, "<i2").astype(dt) / dt.type(32768)
    elif width == 3:
        b = np.frombuffer(buf, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(dt) / dt.type(1 << 23)
    else:
        x = (np.frombuffer(buf, "<i4").astype(np.float64) / 2**31).astype(dt)
    del buf
    return info.sample_rate, x.reshape(-1, info.channels)


_FORMATS = {
    "pcm8": (1, 8),
    "pcm16": (1, 16),
    "pcm24": (1, 24),
    "pcm32": (1, 32),
    "float32": (3, 32),
    "float64": (3, 64),
}


def write_wav(path: str, fs: int, channels, sample_format: str = "pcm16", extensible: bool = False) -> None:
    """Write a WAV file. ``channels`` is a list of 1-D arrays in [-1, 1].

    ``sample_format``: ``pcm8``, ``pcm16`` (default), ``pcm24``, ``pcm32``,
    ``float32`` or ``float64``. ``extensible=True`` writes the
    WAVE_FORMAT_EXTENSIBLE header many recorders use for 24-bit and float.
    """
    if sample_format not in _FORMATS:
        raise ValueError(f"sample_format must be one of {sorted(_FORMATS)}")
    tag, bits = _FORMATS[sample_format]
    x = np.column_stack([np.asarray(c, dtype=float) for c in channels])
    nch = x.shape[1]
    if tag == 3:
        pcm = x.astype(f"<f{bits // 8}").tobytes()
    else:
        full = 2 ** (bits - 1)
        q = np.round(np.clip(x, -1, 1 - 1 / full) * full).astype(np.int64)
        if bits == 8:
            pcm = (q + 128).astype(np.uint8).tobytes()
        elif bits == 24:
            u = (q & 0xFFFFFF).astype(np.uint32)
            pcm = np.stack([u & 0xFF, (u >> 8) & 0xFF, (u >> 16) & 0xFF], axis=-1).astype(np.uint8).tobytes()
        else:
            pcm = q.astype(f"<i{bits // 8}").tobytes()
    width = bits // 8
    base = struct.pack("<HHIIHH", 0xFFFE if extensible else tag, nch, int(fs), int(fs) * width * nch, width * nch, bits)
    if extensible:
        fmt = base + struct.pack("<HHI", 22, bits, 0) + (_SUB_FLOAT if tag == 3 else _SUB_PCM)
    else:
        fmt = base
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(pcm) + (len(pcm) & 1)) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt)
        f.write(b"data" + struct.pack("<I", len(pcm)) + pcm + (b"\0" if len(pcm) & 1 else b""))


# --------------------------------------------------------------------------
# which channel is which
# --------------------------------------------------------------------------


def sync_score(x: np.ndarray) -> float:
    """How much a channel looks like a square wave, 0..1.

    First principles: a square wave sits still except at its edges, so nearly
    all of its sample-to-sample change happens in a few big jumps. Audio-like
    signals (beat tones, noise, a car's Doppler) change a little on every
    sample. We measure the fraction of the channel's total variation that is
    carried by its largest 0.5 % of sample-to-sample steps: close to 1 for a
    sync square wave (even when the sound card's AC coupling makes it droop),
    a few percent for video.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 100:
        return 0.0
    d = np.abs(np.diff(x))
    tv = d.sum()
    if tv <= 0:
        return 0.0
    k = max(1, int(0.005 * len(d)))
    return float(np.partition(d, len(d) - k)[-k:].sum() / tv)


@dataclass
class ChannelRoles:
    """Which channel is sync and which is video, how we decided, and the likely mode."""

    sync: int | None
    video: int
    mode: str  # "ranging", "sar" or "doppler"
    scores: tuple = ()
    notes: list = field(default_factory=list)


def _robust_span(x):
    lo, hi = np.percentile(x, [2, 98])
    return lo, hi


def identify_channels(
    data: np.ndarray, fs: float = AUDIO_RATE, sync_channel: int | None = None, video_channel: int | None = None
) -> ChannelRoles:
    """Work out which channel is the sync and which is the video, and the radar mode.

    * mono file: video only -> Doppler mode (no sync means no ramp timing);
    * one channel is a square wave (see :func:`sync_score`) -> that is the sync,
      the other is video; ranging mode, or SAR mode if the sync has long gaps
      (the course blanks it while the radar is moved);
    * neither is a square wave -> Doppler mode (sync switch off); video is the
      louder channel.
    Pass ``sync_channel`` / ``video_channel`` to override.
    """
    data = np.asarray(data)
    if data.ndim == 1:
        data = data[:, None]
    nch = data.shape[1]
    notes = []
    if nch == 1:
        notes.append(
            "Mono file: there is only one channel, so it must be the video. Without the sync "
            "channel there is no ramp timing, so only Doppler (speed) processing is possible."
        )
        return ChannelRoles(None, 0, "doppler", (0.0,), notes)
    if nch > 2:
        notes.append(f"{nch} channels found; only the first two are considered (course wiring is stereo).")
    scores = tuple(sync_score(data[:, c]) for c in range(min(nch, 2)))
    if sync_channel is not None or video_channel is not None:
        s = sync_channel if sync_channel is not None else 1 - video_channel
        v = video_channel if video_channel is not None else 1 - s
        if s == v:
            raise ValueError("sync_channel and video_channel must be different channels")
        mode = _mode_from_sync(data[:, s], fs) if scores[s] > 0.3 else "doppler"
        notes.append(f"Channels set by you: sync = {_side(s)}, video = {_side(v)}.")
        return ChannelRoles(s, v, mode, scores, notes)
    looks = [sc > 0.3 and _has_square_edges(data[:, c], fs) for c, sc in enumerate(scores)]
    if looks[0] and looks[1]:
        if max(scores) < 1.5 * min(scores):
            raise ValueError(
                "Both channels look like square waves, so the sync channel cannot be identified. "
                "Is the video amplifier clipping hard (turn the gain down until the waveform is not flat-topped)? "
                "Or pass sync_channel=0 (left) or 1 (right)."
            )
        s = int(np.argmax(scores))
    elif looks[0] or looks[1]:
        s = 0 if looks[0] else 1
    else:
        rms = [float(np.std(data[:, c])) for c in range(2)]
        v = int(np.argmax(rms))
        s = 1 - v
        if rms[s] > rms[v] / 3:
            notes.append(
                "Neither channel looks like a sync square wave and both carry signal; "
                f"treating the louder one ({_side(v)}) as video in Doppler mode."
            )
        else:
            notes.append(
                f"No sync square wave found ({_side(s)} channel is nearly silent): Doppler mode, "
                f"video on the {_side(v)} channel."
            )
        return ChannelRoles(s, v, "doppler", scores, notes)
    v = 1 - s
    if s != 0:
        notes.append(
            "The sync square wave is on the RIGHT channel (course wiring has it on the left); "
            "channels swapped automatically."
        )
    return ChannelRoles(s, v, _mode_from_sync(data[:, s], fs), scores, notes)


def _side(c):
    return {0: "left", 1: "right"}.get(c, f"channel {c}")


def _has_square_edges(x, fs):
    try:
        e = find_sync_edges(x, fs)
    except ValueError:
        return False
    return len(e.rising) >= 2 and len(e.falling) >= 2


def _mode_from_sync(sync, fs):
    try:
        e = find_sync_edges(sync, fs)
    except ValueError:
        return "doppler"
    if len(e.rising) < 2:
        return "doppler"
    gaps = np.diff(np.sort(e.rising))
    period = np.median(gaps)
    return "sar" if np.sum(gaps > 3 * period) >= 2 else "ranging"


def split_channels(
    data: np.ndarray, sync_channel: int | None = None, video_channel: int | None = None, fs: float = AUDIO_RATE
):
    """``(sync, video)`` from a recording.

    By default the channels are identified automatically (see
    :func:`identify_channels`): the sync is whichever channel is a square
    wave. Course wiring is left = sync, right = video. For a mono file
    ``sync`` is ``None`` (Doppler only).
    """
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    roles = identify_channels(data, fs, sync_channel, video_channel)
    sync = None if roles.sync is None else data[:, roles.sync]
    return sync, data[:, roles.video]


def check_video(video: np.ndarray, full_scale: float = 1.0) -> list[str]:
    """Plain-words warnings about the video channel's levels (DC offset, clipping, too quiet)."""
    notes = []
    x = np.asarray(video, dtype=float)
    if len(x) == 0:
        return ["The video channel is empty."]
    peak = float(np.max(np.abs(x)))
    mean = float(np.mean(x))
    if abs(mean) > 0.02 * full_scale:
        notes.append(
            f"Video has a DC offset of {mean:+.3f} (full scale = 1). It is removed from every ramp/block "
            "before the FFT, so it does not show up as a fake target at zero range/speed."
        )
    if peak >= 0.98 * full_scale:
        near = np.abs(x) >= peak * (1 - 1e-3)
        runs = near[1:] & near[:-1]
        if runs.mean() > 1e-4:
            notes.append(
                f"Video is CLIPPING ({100 * near.mean():.2f} % of samples at full scale). Clipping flattens the "
                "tops of the beat tone, which creates harmonics: ghost targets at 2x and 3x the true range (or "
                "speed). The true peaks are still found, but turn the video gain down until the loudest part "
                "of the recording stays below full scale."
            )
    elif peak < 0.01 * full_scale:
        notes.append(
            f"Video is very quiet (peak {peak:.4f} of full scale): the sound card's own noise may "
            "dominate. Turn up the video gain or the input level."
        )
    return notes


# --------------------------------------------------------------------------
# sync edges, ramp polarity, cutting ramps
# --------------------------------------------------------------------------


@dataclass
class SyncEdges:
    """Edges of the sync square wave, in samples (fractional, sub-sample accurate).

    ``rising[i]``/``falling[i]`` are times where the sync crossed half-way up/down;
    ``high_len``/``low_len`` are how long the sync then stayed high/low (samples),
    ``nan`` if the state ended in a blank or the end of the file.
    """

    rising: np.ndarray
    falling: np.ndarray
    rise_len: np.ndarray
    fall_len: np.ndarray
    level_lo: float
    level_hi: float

    def durations_s(self, fs):
        """Median time the sync stays high and low, seconds."""
        h = self.rise_len[np.isfinite(self.rise_len)]
        lo = self.fall_len[np.isfinite(self.fall_len)]
        return (float(np.median(h)) / fs if len(h) else math.nan, float(np.median(lo)) / fs if len(lo) else math.nan)


def find_sync_edges(sync: np.ndarray, fs: float = AUDIO_RATE, min_dwell_s: float = 2e-3) -> SyncEdges:
    """Find the sync square wave's rising and falling edges, robustly.

    How (first principles):

    * **Levels from the data**, not a fixed 0 V threshold: the high and low
      levels are the 98th and 2nd percentiles, the decision level is half-way
      between them. This copes with a DC offset, either polarity, any input
      level, and with the droop a sound card's AC coupling puts on a square wave.
    * **Hysteresis** (a Schmitt trigger): the sync must pass 25 % of the swing
      beyond half-way to change state, so noise near the threshold cannot
      make extra edges.
    * **Blanking**: a stretch near the middle level longer than ``min_dwell_s``
      is a blanked sync (the course's SAR mode switches it off while the radar
      moves), not an edge.
    * **Glitches** shorter than ``min_dwell_s`` are ignored.
    * **Sub-sample timing**: the edge time is where the waveform crosses the
      half-way level, interpolated between the two samples either side. The
      sound card's anti-alias filter smooths the edge, so this recovers the
      edge time to a small fraction of a sample. That matters for the 2-pulse
      canceller: cutting ramps half a sample late shifts a beat tone's phase
      by ``2 pi f_b / (2 fs)`` and stationary clutter stops cancelling.
    """
    x = np.asarray(sync, dtype=float)
    n = len(x)
    if n < 16:
        raise ValueError("the sync channel is too short to contain any ramps")
    lo, hi = _robust_span(x)
    span = hi - lo
    noise = float(np.median(np.abs(np.diff(x)))) + 1e-12
    if span <= 1e-4 or span < 20 * noise:
        raise ValueError(
            "the sync channel is flat (no square wave): the ramp is off (Doppler mode) or the "
            "sync wire is not connected"
        )
    mid, h = 0.5 * (lo + hi), 0.25 * span
    st = np.zeros(n, dtype=np.int8)
    st[x > mid + h] = 1
    st[x < mid - h] = -1
    min_len = max(2, int(round(min_dwell_s * fs)))

    def rle(s):
        b = np.flatnonzero(np.diff(s)) + 1
        starts = np.concatenate([[0], b])
        lens = np.diff(np.concatenate([starts, [len(s)]]))
        return starts, lens, s[starts]

    starts, lens, vals = rle(st)
    # 1) short middle-level stretches are transitions: give them the previous state
    vals = vals.copy()
    for i in range(len(vals)):
        if vals[i] == 0 and lens[i] < min_len and i > 0:
            vals[i] = vals[i - 1]

    # 2) merge equal neighbours, then drop short glitches of +-1
    def merge(starts, lens, vals):
        keep = np.concatenate([[True], vals[1:] != vals[:-1]])
        s2 = starts[keep]
        l2 = np.diff(np.concatenate([s2, [n]]))
        return s2, l2, vals[keep]

    starts, lens, vals = merge(starts, lens, vals)
    if len(vals) > 2:
        g = (lens < min_len) & (np.arange(len(vals)) > 0) & (np.arange(len(vals)) < len(vals) - 1)
        if g.any():
            vals = vals.copy()
            for i in np.flatnonzero(g):
                vals[i] = vals[i - 1]
            starts, lens, vals = merge(starts, lens, vals)
    rising, falling, rlen, flen = [], [], [], []
    for i in range(1, len(vals)):
        if vals[i] == vals[i - 1] or vals[i] == 0 or vals[i - 1] == 0:
            continue
        if lens[i - 1] < min_len:
            continue
        i0 = starts[i]
        up = vals[i] == 1
        # walk back to the last sample on the other side of half-way
        j = i0 - 1
        while j > max(i0 - 12, 0) and ((x[j] > mid) if up else (x[j] < mid)):
            j -= 1
        x0, x1 = x[j], x[j + 1]
        t = j + ((mid - x0) / (x1 - x0) if x1 != x0 else 0.5)
        t = float(np.clip(t, j, j + 1))
        complete = i + 1 < len(vals)  # state ended by another state, not by the end of the file
        ln = float(lens[i]) if complete and vals[i + 1] != 0 else math.nan
        (rising if up else falling).append(t)
        (rlen if up else flen).append(ln)
    return SyncEdges(np.array(rising), np.array(falling), np.array(rlen), np.array(flen), float(lo), float(hi))


def ramp_starts(sync: np.ndarray, threshold: float = 0.0, min_low: int = 11) -> np.ndarray:
    """Integer indices where the sync rises above ``threshold`` after ``min_low`` low samples.

    This is the simple rule the course's processing uses (a fixed 0 V threshold
    and 11 low samples before the edge); kept for comparison. The robust
    detector used everywhere else is :func:`find_sync_edges`.
    """
    hi = np.asarray(sync) > threshold
    rising = np.flatnonzero(hi[1:] & ~hi[:-1]) + 1
    ok = [i for i in rising if i >= min_low and not hi[i - min_low : i].any()]
    return np.array(ok, dtype=int)


_SINC_HALF = 16


def _frac_taps(mu: float) -> np.ndarray:
    """Windowed-sinc interpolator taps for a delay of ``mu`` (0 <= mu < 1) samples."""
    m = np.arange(-_SINC_HALF + 1, _SINC_HALF + 1) - mu
    w = np.kaiser(2 * _SINC_HALF + 1, 8.0)
    # evaluate the Kaiser window continuously at offset m (centre at 0)
    win = np.interp(m, np.arange(-_SINC_HALF, _SINC_HALF + 1), w)
    h = np.sinc(m) * win
    return h / h.sum()


def cut_ramps(
    video: np.ndarray, starts: np.ndarray, n: int, subsample: bool = True, remove_dc: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Cut ``n`` samples of video from each (fractional) start sample.

    With ``subsample=True`` the video is interpolated (band-limited windowed
    sinc) so every profile starts at exactly the edge time, not the nearest
    sample. Ramps that would run past either end of the recording are dropped
    (a partial first or last ramp). Returns ``(kept_starts, profiles)``.
    """
    v = np.asarray(video, dtype=float)
    out, kept = [], []
    pad = _SINC_HALF + 1 if subsample else 0
    for s in starts:
        if subsample:
            i0 = int(math.floor(s))
            mu = s - i0
            if i0 - pad < 0 or i0 + n + pad > len(v):
                continue
            if mu < 1e-6:
                seg = v[i0 : i0 + n].copy()
            else:
                h = _frac_taps(mu)
                src = v[i0 - _SINC_HALF + 1 : i0 + n + _SINC_HALF]
                seg = np.convolve(src, h[::-1], mode="valid")[:n]
        else:
            i0 = int(round(s))
            if i0 < 0 or i0 + n > len(v):
                continue
            seg = v[i0 : i0 + n].copy()
        if remove_dc:
            seg = seg - seg.mean()
        out.append(seg)
        kept.append(s)
    return np.array(kept, dtype=float), (np.stack(out) if out else np.zeros((0, n)))


def _peak_beats(profiles, fs, n_fft, min_hz=40.0, window="hann"):
    """Strongest beat frequency per profile (Hz, parabolic-interpolated) and its peak-to-median dB."""
    from .processing import get_window

    w = get_window(window, profiles.shape[-1])
    spec = np.abs(np.fft.rfft(profiles * w, n=n_fft, axis=-1)) ** 2 + 1e-30
    db = 10 * np.log10(spec)
    f = np.fft.rfftfreq(n_fft, 1 / fs)
    lo = max(1, int(np.searchsorted(f, min_hz)))
    i = lo + np.argmax(db[:, lo:-1], axis=1)
    r = np.arange(len(i))
    y0, y1, y2 = db[r, i - 1], db[r, i], db[r, i + 1]
    den = y0 - 2 * y1 + y2
    off = np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, -1), 0.0)
    fb = f[i] + np.clip(off, -0.5, 0.5) * (f[1] - f[0])
    snr = y1 - np.median(db[:, lo:], axis=1)
    return fb, snr


@dataclass
class PolarityResult:
    """Outcome of :func:`detect_polarity`."""

    polarity: str  # "normal" (sync high = up-ramp), "inverted", or "unknown"
    agreement: float  # -1..+1: +1 all evidence says normal, -1 all says inverted
    n_pairs: int
    explanation: str


def detect_polarity(
    sync: np.ndarray,
    video: np.ndarray,
    fs: float = AUDIO_RATE,
    ramp_s: float = RAMP_S,
    edges: SyncEdges | None = None,
    min_pairs: int = 20,
) -> PolarityResult:
    """Is the sync high during the up-ramp (course convention) or during the down-ramp?

    Why it is not obvious: one real audio channel cannot tell an up-chirp from
    a down-chirp for a *stationary* target - both give the same beat tone. But
    a **moving** target can: its Doppler shift ``2 v / lambda`` adds to the beat
    on an up-ramp and subtracts on a down-ramp (range-Doppler coupling). So for
    a target moving away (beat frequency rising over time), the up-ramp beat is
    *higher* than the down-ramp beat measured at the same moment.

    The test: cut segments at both rising and falling edges, cancel clutter
    (2-pulse), find the strongest beat in each, and compare the rising-edge
    beat with the average of the falling-edge beats either side of it (which
    removes the target's motion between the two). Its sign is compared with the
    sign of the beat's trend over the next few ramps. ``agreement`` near +1
    means rising edges start up-ramps (normal); near -1 means inverted. With
    no clear mover the answer is "unknown" - and then it does not matter much:
    stationary ranges are identical on both ramps.
    """
    edges = edges or find_sync_edges(sync, fs)
    n = int(round(ramp_s * fs))
    tr, pr = cut_ramps(video, edges.rising, n)
    tf, pf = cut_ramps(video, edges.falling, n)
    if len(tr) < min_pairs + 2 or len(tf) < min_pairs + 2:
        return PolarityResult("unknown", 0.0, 0, "too few ramps to compare up and down")
    n_fft = 8 * n
    fr, sr = _peak_beats(pr[1:] - pr[:-1], fs, n_fft)
    ff, sf = _peak_beats(pf[1:] - pf[:-1], fs, n_fft)
    tr, tf = tr[1:], tf[1:]
    period = float(np.median(np.diff(edges.rising)))
    votes, weights = [], []
    for k in range(len(tr)):
        j = np.searchsorted(tf, tr[k])  # falling edges either side of this rising edge
        if j == 0 or j >= len(tf):
            continue
        if tf[j] - tf[j - 1] > 1.5 * period or min(sr[k], sf[j], sf[j - 1]) < 15:
            continue
        f_down = 0.5 * (ff[j] + ff[j - 1])
        if abs(ff[j] - ff[j - 1]) > 0.1 * f_down + 30 or abs(fr[k] - f_down) > 0.2 * f_down + 50:
            continue  # the strongest peak jumped to another target: no clean comparison
        lo, hi = k - 6, k + 7
        if lo < 0 or hi > len(tr):
            continue
        tt, yy = tr[lo:hi] / fs, fr[lo:hi]
        tol = 0.03 * float(np.median(yy)) + 15.0  # per-ramp scatter of a real peak estimate, Hz
        if np.max(np.abs(np.diff(yy))) > 3 * tol:
            continue  # the strongest peak hops between targets here: not one smooth track
        coef = np.polyfit(tt, yy, 1)
        slope = coef[0]
        if np.std(yy - np.polyval(coef, tt)) > tol:
            continue
        delta = fr[k] - f_down
        if abs(delta) < 2.0 or abs(slope) < 5.0:
            continue
        votes.append(np.sign(delta) * np.sign(slope))
        weights.append(1.0)
    if len(votes) < min_pairs:
        return PolarityResult(
            "unknown",
            0.0,
            len(votes),
            f"only {len(votes)} clean moving-target comparisons (need {min_pairs}); "
            "no clear mover, so up- and down-ramps look the same",
        )
    a = float(np.average(votes, weights=weights))
    if a > 0.4:
        return PolarityResult("normal", a, len(votes), "sync is high during the up-ramp (course convention)")
    if a < -0.4:
        return PolarityResult(
            "inverted",
            a,
            len(votes),
            "sync is LOW during the up-ramp: the sync is inverted (falling edges start up-ramps)",
        )
    return PolarityResult("unknown", a, len(votes), "the evidence is mixed")


def _resolve_polarity(polarity, sync, video, fs, ramp_s, edges):
    if polarity in ("normal", "high"):
        return "normal", None
    if polarity in ("inverted", "low"):
        return "inverted", None
    if polarity != "auto":
        raise ValueError("polarity must be 'auto', 'normal' (sync high on the up-ramp) or 'inverted'")
    res = detect_polarity(sync, video, fs, ramp_s, edges)
    return ("inverted" if res.polarity == "inverted" else "normal"), res


def _check_sync(sync):
    if sync is None:
        raise ValueError(
            "This recording has no sync channel (mono WAV, or the sync was not found). Ranging and SAR need "
            "the sync square wave to know when each ramp starts. This looks like a Doppler recording: use "
            "mode='doppler' / rec.doppler() (in Studio or open_recording: device 'coffeecan-doppler') for "
            "speed, or re-record in stereo with the sync on one channel."
        )


def ranging_profiles(
    sync: np.ndarray,
    video: np.ndarray,
    fs: float = AUDIO_RATE,
    ramp_s: float = RAMP_S,
    threshold: float | None = None,
    ramp: str = "up",
    polarity: str = "auto",
    subsample: bool = True,
    remove_dc: bool = True,
    return_info: bool = False,
):
    """Cut the video channel into ramps. Returns ``(times_s, profiles)``,
    profiles shaped ``(n_ramps, samples_per_ramp)`` (raw beat samples).

    * ramps start at the sync edges found by :func:`find_sync_edges`
      (any level, polarity, DC offset; sub-sample timing);
    * ``ramp='up'`` (default) keeps up-ramps, ``'down'`` the down-ramps of the
      triangle (the same ranges for still targets, opposite range-Doppler coupling);
    * ``polarity='auto'`` decides whether the sync is high or low during the
      up-ramp (see :func:`detect_polarity`); ``'normal'`` / ``'inverted'`` force it;
    * a partial ramp at either end of the file is dropped; each profile's mean
      (DC) is removed.

    ``threshold`` is accepted for backward compatibility and ignored (levels come from the data).
    With ``return_info=True`` a third value is returned: a dict with the polarity
    decision, the measured sync high/low times and notes for the user.
    """
    _check_sync(sync)
    if ramp not in ("up", "down"):
        raise ValueError("ramp must be 'up' or 'down'")
    try:
        edges = find_sync_edges(sync, fs)
    except ValueError as e:
        raise ValueError(
            f"No ramps found: {e}. If this is a Doppler-mode recording, use the Doppler functions instead."
        ) from e
    if len(edges.rising) == 0 or len(edges.falling) == 0:
        raise ValueError(
            "The sync channel has no complete high/low cycles, so no ramp start can be found. "
            "Check the sync wire and that the ramp is switched on."
        )
    pol, res = _resolve_polarity(polarity, sync, video, fs, ramp_s, edges)
    up_on_rising = pol == "normal"
    use_rising = up_on_rising == (ramp == "up")
    starts = edges.rising if use_rising else edges.falling
    lens = edges.rise_len if use_rising else edges.fall_len
    n = int(round(ramp_s * fs))
    notes = []
    known = lens[np.isfinite(lens)]
    if len(known):
        state_s = float(np.median(known)) / fs
        if state_s < 0.9 * ramp_s:
            raise ValueError(
                f"The sync stays in its ramp state for only {1e3 * state_s:.1f} ms, but ramp_s is "
                f"{1e3 * ramp_s:.1f} ms: each cut would run into the next ramp. Pass ramp_s={state_s:.4f} "
                "(and the matching sweep) for your unit."
            )
        if abs(state_s - ramp_s) > 0.1 * ramp_s:
            notes.append(
                f"Sync half-period is {1e3 * state_s:.1f} ms; using the first {1e3 * ramp_s:.1f} ms "
                "of each ramp (ramp_s)."
            )
    # ramps whose state was cut short (blanked, or file ended) are dropped if shorter than the ramp
    ok = ~(np.isfinite(lens) & (lens < 0.9 * n))
    t, prof = cut_ramps(video, starts[ok], n, subsample, remove_dc)
    if res is not None and res.polarity == "unknown":
        notes.append(
            "Ramp polarity could not be measured (no clear moving target); assumed the course "
            "convention, sync high during the up-ramp."
        )
    elif res is not None:
        notes.append(f"Ramp polarity: {res.explanation} ({res.n_pairs} comparisons).")
    if return_info:
        return (
            t / fs,
            prof,
            {"polarity": pol, "polarity_test": res, "notes": notes, "sync_high_low_s": edges.durations_s(fs)},
        )
    return t / fs, prof


def range_time_intensity(
    profiles: np.ndarray, wf: FMCW, mti: bool = True, upsample: int = 4, window="hann"
) -> tuple[np.ndarray, np.ndarray]:
    """Range-time-intensity map ``(ranges_m, dB)``, dB shaped ``(n_ramps', n_range)``.

    ``mti=True`` applies the 2-pulse canceller (each profile minus the previous
    one), so only things that moved between ramps remain; the output then has
    one fewer row. Values are dB relative to the map's peak.

    Blind speeds: a target moving at v changes its echo phase by
    ``4 pi v T / lambda`` between ramps (T = ramp period, 40 ms), so the
    canceller's gain is ``|2 sin(2 pi v T / lambda)|``. It is zero not only at
    v = 0 but at every multiple of ``lambda / (2 T)``, about 1.5 m/s at
    2.45 GHz - close to walking pace. A walker at exactly that speed vanishes;
    slightly faster or slower is fine.

    Range-Doppler coupling: a target's Doppler shift ``2 v / lambda`` adds to
    its beat frequency, so on an up-ramp it appears
    ``(2 v / lambda) / (2 S / c)`` farther away (about +0.5 m per 1 m/s receding
    for the ISM sweep). The range *rate* from the RTI track is unaffected.
    """
    profiles = np.asarray(profiles, dtype=float)
    x = profiles[1:] - profiles[:-1] if mti else profiles
    n_fft = upsample * profiles.shape[-1]
    rc = wf.range_compress(x, window, n_fft)
    p = np.abs(rc) ** 2
    pmax = p.max() if p.size and p.max() > 0 else 1.0
    return wf.range_axis(n_fft), (10 * np.log10(np.maximum(p / pmax, 1e-30))).astype(np.float32)


def track_peak(
    ranges: np.ndarray, rti_db: np.ndarray, min_range: float = 0.0, max_range: float | None = None
) -> np.ndarray:
    """Brightest range in each RTI row, parabolic-interpolated between bins, m."""
    ranges = np.asarray(ranges)
    m = (ranges >= min_range) & (ranges <= (np.inf if max_range is None else max_range))
    idx = np.flatnonzero(m)
    sub = rti_db[:, idx]
    i = np.argmax(sub, axis=1)
    out = ranges[idx][i].astype(float)
    dr = ranges[1] - ranges[0]
    for r, k in enumerate(i):
        if 0 < k < len(idx) - 1:
            y0, y1, y2 = sub[r, k - 1], sub[r, k], sub[r, k + 1]
            den = y0 - 2 * y1 + y2
            if den < 0:
                out[r] += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) * dr
    return out


def follow_target(
    times: np.ndarray,
    ranges: np.ndarray,
    rti_db: np.ndarray,
    t_start: float,
    r_start: float,
    t_stop: float | None = None,
    gate_m: float = 1.5,
    alpha: float = 0.5,
    beta: float = 0.1,
    min_peak_db: float = 10.0,
    max_misses: int = 25,
):
    """Follow one target through an RTI image (when several movers make "brightest pixel" jump).

    A simple alpha-beta tracker (first principles): predict where the target
    will be from its last range and range rate, look for the brightest pixel
    only within ``gate_m`` of the prediction, then nudge the range by
    ``alpha`` x the miss and the rate by ``beta`` x miss / dt. A row whose peak
    is less than ``min_peak_db`` above the row's median is a miss (the
    prediction coasts); after ``max_misses`` misses in a row the track ends.

    Returns ``(times_s, measured_range_m (nan on a miss), smoothed_range_m, range_rate_mps)``.
    """
    times = np.asarray(times, dtype=float)
    ranges = np.asarray(ranges, dtype=float)
    dr = ranges[1] - ranges[0]
    sel = np.flatnonzero((times >= t_start) & (times <= (np.inf if t_stop is None else t_stop)))
    r, rate, t_prev, misses = float(r_start), 0.0, None, 0
    out = []
    for k in sel:
        dt = 0.0 if t_prev is None else times[k] - t_prev
        t_prev = times[k]
        pred = r + rate * dt
        m = np.flatnonzero(np.abs(ranges - pred) <= gate_m)
        meas = math.nan
        if len(m) >= 3:
            row = rti_db[k]
            i = m[np.argmax(row[m])]
            if row[i] - np.median(row) >= min_peak_db:
                meas = float(ranges[i])
                if 0 < i < len(row) - 1:
                    y0, y1, y2 = row[i - 1], row[i], row[i + 1]
                    den = y0 - 2 * y1 + y2
                    if den < 0:
                        meas += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) * dr
        if math.isnan(meas):
            r, misses = pred, misses + 1
            if misses > max_misses:
                break
        else:
            res = meas - pred
            r = pred + alpha * res
            if dt > 0:
                rate += beta * res / dt
            misses = 0
        out.append((times[k], meas, r, rate))
    a = np.array(out).reshape(-1, 4)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def _mean_spectra(profiles, w, n_fft, chunk=32, coherent=False):
    """Mean power spectrum of the profiles and of their 2-pulse differences (chunked: little memory).

    ``coherent=True`` also returns a *block-coherent* spectrum: the complex spectra of each
    block of ``chunk`` consecutive ramps (~1.3 s) are averaged first, then the powers of those
    block means are averaged. A still object has the same echo phase on every ramp of a block
    and survives; a mover's phase turns from ramp to ramp and averages away (by about the
    block length). Short blocks tolerate the slow phase drift of a real VCO over minutes.
    """
    n_bins = n_fft // 2 + 1
    p = np.zeros(n_bins)
    m = np.zeros(n_bins)
    c = np.zeros(n_bins)
    nb = 0
    for i in range(0, len(profiles), chunk):
        blk = profiles[max(i - 1, 0) : i + chunk]
        sp = np.fft.rfft(blk * w, n_fft)
        own = sp[(1 if i > 0 else 0) :]
        p += (np.abs(own) ** 2).sum(0)
        m += (np.abs(sp[1:] - sp[:-1]) ** 2).sum(0)
        if len(own) >= chunk // 2:
            c += np.abs(own.mean(0)) ** 2
            nb += 1
    p, m = p / len(profiles), m / max(len(profiles) - 1, 1)
    if coherent:
        return p, m, (c / nb if nb else p)
    return p, m


def _best_stretch(f, U, D, su, sd, devs):
    best, best_s = -2.0, 1.0
    for sc in devs:
        wgt = su & (np.interp(f * sc, f, sd.astype(float)) > 0.5)
        if wgt.sum() < 6:
            continue
        a = U[wgt] - U[wgt].mean()
        b = np.interp(f[wgt] * sc, f, D)
        b = b - b.mean()
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
        if c > best:
            best, best_s = c, float(sc)
    return best_s, best


def estimate_slope_ratio(
    up_profiles: np.ndarray,
    down_profiles: np.ndarray,
    fs: float = AUDIO_RATE,
    min_hz: float = 100.0,
    max_hz: float | None = None,
    max_dev: float = 0.1,
    min_corr: float = 0.5,
    return_details: bool = False,
):
    """How much steeper the down-ramp is than the up-ramp (``S_down / S_up``), from still clutter.

    First principles: a still object is at the same range on both ramps, so
    its beat tone is ``2 S R / c`` with each ramp's own slope S. If the
    triangle is not perfectly symmetric (a real ramp generator and VCO tuning
    curve rarely are), every still object's down-ramp beat is the up-ramp beat
    times ``S_down / S_up``. We average the complex spectra of all up-ramps,
    and of all down-ramps (*coherent* averaging: still objects keep the same
    phase on every ramp and add up, movers turn phase and average away), and
    find the frequency stretch that best lines up the two clutter patterns
    (highest correlation of the dB spectra).

    Only **still** frequency bins take part. A moving object is *not* at the
    same place on both ramps (range-Doppler coupling moves it in opposite
    directions), so letting it into the fit would bias the ratio by exactly
    the effect we want to measure later. A bin is still when the 2-pulse
    canceller removes at least 97.5 % of its power (for a mover, subtracting the
    previous ramp leaves about as much power as there was), and it must be
    6 dB above the noise floor.

    The uncertainty is estimated by fitting four quarters of the recording
    separately (standard error of their scatter). Returns 1.0 (with a note) when there is too little
    still clutter to tell. With ``return_details=True`` returns a dict:
    ``ratio, sigma, n_still_bins, correlation, note``.
    """
    from .processing import get_window

    def result(ratio, sigma, nb, corr, note):
        if return_details:
            return {
                "ratio": float(ratio),
                "sigma": float(sigma),
                "n_still_bins": int(nb),
                "correlation": float(corr),
                "note": note,
            }
        return float(ratio)

    n = up_profiles.shape[-1]
    if len(up_profiles) < 6 or len(down_profiles) < 6:
        return result(1.0, 0.0, 0, 0.0, "too few ramps to compare the two slopes; assumed symmetric")
    w = get_window("hann", n)
    n_fft = 16 * n
    f = np.fft.rfftfreq(n_fft, 1 / fs)
    band = (f >= min_hz) & (f <= (0.8 * fs / 2 if max_hz is None else max_hz))

    def masks(up, dn):
        pu, mu, cu = _mean_spectra(up, w, n_fft, coherent=True)
        pd, md, cd = _mean_spectra(dn, w, n_fft, coherent=True)
        # line up the COHERENT (still-only) spectra; movers average away in them
        U, D = 10 * np.log10(cu + 1e-30), 10 * np.log10(cd + 1e-30)
        hi = f > 0.6 * fs / 2
        su = (
            band & (U > np.median(U[hi]) + 6) & (mu < 0.05 * pu)
        )  # the difference keeps < 5 %, i.e. < 2.5 % of the power moves
        sd = band & (D > np.median(D[hi]) + 6) & (md < 0.05 * pd)
        return U, D, su, sd

    U, D, su, sd = masks(up_profiles, down_profiles)
    nb = int(su.sum())
    if nb < 6:
        return result(
            1.0,
            0.0,
            nb,
            0.0,
            "not enough still objects (walls, posts) to compare the two slopes; assumed a symmetric triangle",
        )
    coarse = np.arange(1 - max_dev, 1 + max_dev + 1e-12, 1e-3)

    def fit(U_, D_, su_, sd_):
        s0, _ = _best_stretch(f, U_, D_, su_, sd_, coarse)
        return _best_stretch(f, U_, D_, su_, sd_, np.arange(s0 - 1e-3, s0 + 1e-3 + 1e-12, 5e-5))

    ratio, corr = fit(U, D, su, sd)
    if corr < min_corr:
        return result(
            1.0, 0.0, nb, corr, "the still clutter on the two ramps does not line up well; assumed a symmetric triangle"
        )
    # uncertainty: fit four quarters of the recording separately; their scatter / sqrt(4) is the
    # standard error of the whole-recording fit (it captures noise AND a mover leaking in)
    qs = []
    for q in range(4):
        su_ = slice(q * len(up_profiles) // 4, (q + 1) * len(up_profiles) // 4)
        sd_ = slice(q * len(down_profiles) // 4, (q + 1) * len(down_profiles) // 4)
        if su_.stop - su_.start >= 6 and sd_.stop - sd_.start >= 6:
            qs.append(fit(*masks(up_profiles[su_], down_profiles[sd_]))[0])
    sigma = max(float(np.std(qs, ddof=1) / math.sqrt(len(qs))) if len(qs) >= 2 else 0.0, 5e-5)
    return result(ratio, sigma, nb, corr, f"down/up slope ratio {ratio:.4f} +- {sigma:.4f} from {nb} still bins")


def coupling_offset(velocity: float, wf: FMCW, ramp: str = "up") -> float:
    """Apparent range shift of a target moving at ``velocity`` (m/s, + receding), m.

    ``Delta R = (2 v / lambda) * c / (2 S)``: positive on an up-ramp, negative on a down-ramp.
    """
    d = (2 * velocity / wf.wavelength) * C / (2 * wf.slope)
    return d if ramp == "up" else -d


def triangle_range_velocity(
    sync: np.ndarray,
    video: np.ndarray,
    wf: FMCW,
    fs: float = AUDIO_RATE,
    polarity: str = "auto",
    min_range: float = 1.0,
    mti: bool = True,
    min_snr_db: float = 12.0,
):
    """Range *and Doppler velocity* of the strongest mover from each up/down ramp pair.

    The classic triangle-FMCW trick, using the down-ramp the course discards.
    For a target at range R moving at v (+ receding):

        up-ramp beat    f_up = 2 S R / c + 2 v / lambda
        down-ramp beat  f_dn = 2 S R / c - 2 v / lambda

    so ``R = (f_up + f_dn) / 2 * c / (2 S)`` (free of range-Doppler coupling)
    and ``v = lambda (f_up - f_dn) / 4`` (a *signed* Doppler velocity from one
    real channel - the ramp direction supplies the sign). Each up-ramp is paired
    with the mean of the down-ramps either side of it, cancelling the target's
    motion between them.

    Returns ``(times_s, range_m, velocity_mps, snr_db)``; pairs where either peak is
    weaker than ``min_snr_db`` above the median are dropped.
    """
    _check_sync(sync)
    edges = find_sync_edges(sync, fs)
    pol, _ = _resolve_polarity(polarity, sync, video, fs, wf.chirp_duration, edges)
    up_e, dn_e = (edges.rising, edges.falling) if pol == "normal" else (edges.falling, edges.rising)
    n = int(round(wf.chirp_duration * fs))
    tu, pu = cut_ramps(video, up_e, n)
    td, pd = cut_ramps(video, dn_e, n)
    if len(tu) < 3 or len(td) < 3:
        raise ValueError("too few complete up/down ramps for triangle processing")
    if mti:
        pu, pd, tu, td = pu[1:] - pu[:-1], pd[1:] - pd[:-1], tu[1:], td[1:]
    min_hz = 2 * wf.slope * min_range / C
    fu, su = _peak_beats(pu, fs, 8 * n, min_hz)
    fd, sd = _peak_beats(pd, fs, 8 * n, min_hz)
    period = float(np.median(np.diff(up_e)))
    out = []
    for k in range(len(tu)):
        j = np.searchsorted(td, tu[k])
        if j == 0 or j >= len(td) or td[j] - td[j - 1] > 1.5 * period:
            continue
        f_dn = 0.5 * (fd[j] + fd[j - 1])
        snr = min(su[k], sd[j], sd[j - 1])
        if snr < min_snr_db or abs(fd[j] - fd[j - 1]) > 0.1 * f_dn + 30:
            continue
        r = 0.5 * (fu[k] + f_dn) * C / (2 * wf.slope)
        v = wf.wavelength * (fu[k] - f_dn) / 4
        out.append((tu[k] / fs, r, v, snr))
    a = np.array(out).reshape(-1, 4)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def calibrate_sweep(
    profiles: np.ndarray,
    distance_m: float,
    fs: float = AUDIO_RATE,
    ramp_s: float = RAMP_S,
    empty_profiles: np.ndarray | None = None,
    guess_bandwidth: float = DEFAULT_F_STOP - DEFAULT_F_START,
    tolerance: float = 0.5,
) -> dict:
    """Measure your unit's sweep bandwidth from a reflector at a known distance.

    First principles: a still reflector at distance D makes a beat tone
    ``f_b = 2 S D / c`` with ``S = B / ramp_s``. Measure f_b, know D (tape
    measure), and the bandwidth follows: ``B = f_b c ramp_s / (2 D)``.

    ``profiles`` are up-ramp profiles (:func:`ranging_profiles`) recorded with
    a corner reflector at ``distance_m``; ``empty_profiles`` (optional, strongly
    recommended) the same scene without the reflector, whose average spectrum is
    subtracted so walls and the antennas' direct leakage do not get picked. The
    peak is searched within ``tolerance`` (fraction) of where ``guess_bandwidth``
    would put it. Returns a dict with ``bandwidth_hz``, ``beat_hz`` and
    ``peak_above_background_db``.
    """
    from .processing import get_window

    n = profiles.shape[-1]
    w = get_window("hann", n)
    n_fft = 16 * n
    f = np.fft.rfftfreq(n_fft, 1 / fs)
    p = np.mean(np.abs(np.fft.rfft(profiles * w, n_fft)) ** 2, 0)
    bg = None
    if empty_profiles is not None:
        bg = np.mean(np.abs(np.fft.rfft(empty_profiles * w, n_fft)) ** 2, 0)
        p = np.maximum(p - bg, 1e-30)
    f_guess = 2 * (guess_bandwidth / ramp_s) * distance_m / C
    m = np.flatnonzero((f >= f_guess * (1 - tolerance)) & (f <= f_guess * (1 + tolerance)))
    if len(m) < 3:
        raise ValueError("the reflector's expected beat frequency is outside the recorded band; check distance_m")
    db = 10 * np.log10(p + 1e-30)
    i = m[np.argmax(db[m])]
    y0, y1, y2 = db[i - 1], db[i], db[i + 1]
    den = y0 - 2 * y1 + y2
    fb = f[i] + (float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if den < 0 else 0.0) * (f[1] - f[0])
    ref = 10 * np.log10(bg[i] + 1e-30) if bg is not None else float(np.median(db[m]))
    return {
        "bandwidth_hz": float(fb * C * ramp_s / (2 * distance_m)),
        "beat_hz": float(fb),
        "peak_above_background_db": float(y1 - ref),
    }


# --------------------------------------------------------------------------
# mode 1: Doppler
# --------------------------------------------------------------------------


def doppler_time(
    video: np.ndarray, wf: CWDoppler, overlap: float = 0.0, window="hann", upsample: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Speed vs time from a CW recording: ``(times_s, speeds_mps, dB)``.

    Each block of ``wf.n_samples`` has its mean (DC) removed, is windowed and
    FFT'd (zero-padded ``upsample`` times); a real tone at f means speed
    ``f * lambda / 2`` (direction unknown with one real channel).
    """
    from .processing import get_window

    n = wf.n_samples
    video = np.asarray(video, dtype=float)
    if len(video) < n:
        raise ValueError(f"the recording ({len(video)} samples) is shorter than one Doppler block ({n})")
    hop = max(1, int(round(n * (1 - overlap))))
    w = get_window(window, n)
    starts = np.arange(0, len(video) - n + 1, hop)
    blocks = np.stack([(video[s : s + n] - video[s : s + n].mean()) * w for s in starts])
    n_fft = int(upsample) * n
    spec = np.abs(np.fft.rfft(blocks, n=n_fft, axis=1)) ** 2
    f = np.fft.rfftfreq(n_fft, 1 / wf.sample_rate)
    smax = spec.max() if spec.max() > 0 else 1.0
    db = 10 * np.log10(np.maximum(spec / smax, 1e-30))
    return (starts + n / 2) / wf.sample_rate, f * wf.wavelength / 2, db


def peak_speed(speeds: np.ndarray, db_row: np.ndarray, min_speed: float = 0.2, max_speed: float | None = None) -> float:
    """Strongest speed in one Doppler-time row, ignoring near-zero clutter."""
    m = np.flatnonzero((speeds >= min_speed) & (speeds <= (np.inf if max_speed is None else max_speed)))
    i = m[np.argmax(db_row[m])]
    if 0 < i < len(db_row) - 1:  # parabolic interpolation between FFT bins
        y0, y1, y2 = db_row[i - 1], db_row[i], db_row[i + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        return float(speeds[i] + np.clip(off, -0.5, 0.5) * (speeds[1] - speeds[0]))
    return float(speeds[i])


# --------------------------------------------------------------------------
# mode 3: SAR
# --------------------------------------------------------------------------


def sar_positions(
    sync: np.ndarray,
    video: np.ndarray,
    fs: float = AUDIO_RATE,
    ramp_s: float = RAMP_S,
    threshold: float | None = None,
    gap_factor: float = 1.5,
    polarity: str = "auto",
    return_times: bool = False,
    max_stop_s: float | None = None,
    min_ramps: int = 1,
):
    """One averaged up-ramp per rail position: ``(n_positions, samples_per_ramp)``.

    Ramps are grouped by the sync channel: consecutive ramp starts closer than
    ``gap_factor`` x the normal ramp period belong to the same stop; a longer
    gap (the sync was blanked while moving) starts a new position. Averaging
    the ramps at a stop raises SNR by the number of ramps (coherently: the
    radar is still, so every ramp at a stop has the same echo phase).

    ``max_stop_s`` keeps only the ramps that start within that time of a stop's
    first ramp (MIT's SAR processing uses the first 0.25 s); ``min_ramps`` drops
    stops with fewer ramps (a glitch in the sync). Profiles are real, DC-removed
    up-ramp samples; sample 0 is at the sync edge (sub-sample aligned).
    ``polarity``: see :func:`ranging_profiles` - a SAR scene is still, so 'auto'
    cannot measure it and falls back to the course convention; pass
    ``'inverted'`` for recordings like MIT's example.
    With ``return_times=True`` also returns each stop's mean time (s).
    """
    times, prof = ranging_profiles(sync, video, fs, ramp_s, polarity=polarity)
    if len(times) == 0:
        return (prof, times) if return_times else prof
    period = np.median(np.diff(times)) if len(times) > 1 else 2 * ramp_s
    groups, cur = [], [0]
    for i in range(1, len(times)):
        if times[i] - times[i - 1] > gap_factor * period:
            groups.append(cur)
            cur = []
        cur.append(i)
    groups.append(cur)
    if max_stop_s is not None:
        groups = [[i for i in g if times[i] - times[g[0]] <= max_stop_s] for g in groups]
    groups = [g for g in groups if len(g) >= min_ramps]
    if not groups:
        return (np.zeros((0, prof.shape[1])), np.zeros(0)) if return_times else np.zeros((0, prof.shape[1]))
    out = np.stack([prof[g].mean(0) for g in groups])
    if return_times:
        return out, np.array([times[g].mean() for g in groups])
    return out


# --------------------------------------------------------------------------
# one call for a beginner: open a WAV, find out what it is, process it
# --------------------------------------------------------------------------


def _refine_range(profile: np.ndarray, r0: float, dr: float, wf: FMCW, fs: float, n_pts: int = 41) -> float:
    """Sub-bin peak range near ``r0``: evaluate the windowed spectrum of one profile on a fine
    frequency grid spanning +-1 coarse bin (a "zoom" DFT), then interpolate the peak.

    Why: parabolic interpolation on a coarse, 4x zero-padded spectrum has a small bias that
    depends on where the peak falls between bins. The triangle Doppler estimate is a
    *difference* of two ranges ~1 m apart divided by ~1 m per m/s, so a 2 cm bias is a 2 %
    velocity error. Evaluating the spectrum finely removes it.
    """
    from .processing import get_window

    n = len(profile)
    w = get_window("hann", n)
    to_hz = 2 * wf.slope / C
    fgrid = (r0 + np.linspace(-dr, dr, n_pts)) * to_hz
    tt = np.arange(n) / fs
    spec = np.abs(np.exp(-2j * np.pi * np.outer(fgrid, tt)) @ (profile * w)) ** 2
    q = int(np.argmax(spec))
    fq = fgrid[q]
    if 0 < q < n_pts - 1:
        y0, y1, y2 = np.log(spec[q - 1 : q + 2] + 1e-300)
        den = y0 - 2 * y1 + y2
        if den < 0:
            fq += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) * (fgrid[1] - fgrid[0])
    return float(fq / to_hz)


@dataclass
class Recording:
    """A coffee-can recording, opened and identified by :func:`open_wav`."""

    path: str
    fs: int
    sync: np.ndarray | None
    video: np.ndarray
    mode: str
    roles: ChannelRoles
    info: WavInfo | None
    settings: dict
    notes: list = field(default_factory=list)

    def describe(self) -> str:
        """A plain-words summary of what was found."""
        s = self.settings
        lines = [
            f"{self.path}: {len(self.video) / self.fs:.1f} s at {self.fs} Hz"
            + (f", {self.info.bits}-bit {self.info.encoding}, {self.info.channels} channel(s)" if self.info else ""),
            f"mode: {self.mode}; video = {_side(self.roles.video)}"
            + ("" if self.roles.sync is None else f", sync = {_side(self.roles.sync)}"),
            f"sweep {s['f_start'] / 1e6:.0f}-{s['f_stop'] / 1e6:.0f} MHz in {1e3 * s['ramp_s']:.0f} ms; "
            f"Doppler carrier {s['doppler_fc'] / 1e6:.0f} MHz",
        ]
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines)

    # ---- waveforms
    def fmcw(self, n_ramps: int = 1) -> FMCW:
        s = self.settings
        return coffee_can_fmcw(s["f_start"], s["f_stop"], s["ramp_s"], self.fs, n_ramps)

    def cw(self, block_s: float | None = None) -> CWDoppler:
        s = self.settings
        block_s = s["doppler_block_s"] if block_s is None else block_s
        return coffee_can_doppler(s["doppler_fc"], self.fs, int(round(block_s * self.fs)))

    # ---- Doppler
    def doppler(self, block_s: float | None = None, overlap: float = 0.0, upsample: int = 1, force: bool = False):
        """``(times_s, speeds_mps, dB)`` - see :func:`doppler_time`."""
        if self.mode != "doppler" and not force:
            raise ValueError(
                f"This recording is in {self.mode} mode (the sync square wave is running), so its video "
                "holds FMCW beat tones, not Doppler tones; a Doppler spectrum of it would show ranges as "
                "fake speeds. Use .rti() (or force=True if you really want it)."
            )
        return doppler_time(self.video, self.cw(block_s), overlap, upsample=upsample)

    def speed_track(self, min_speed: float = 0.5, max_speed: float | None = None, **kw):
        """Strongest speed per Doppler block: ``(times_s, speeds_mps, peak_dB_above_median)``."""
        t, sp, db = self.doppler(**kw)
        v = np.array([peak_speed(sp, row, min_speed, max_speed) for row in db])
        m = (sp >= min_speed) & (sp <= (np.inf if max_speed is None else max_speed))
        snr = db[:, m].max(1) - np.median(db[:, m], axis=1)
        return t, v, snr

    # ---- ranging
    def ranging(self, ramp: str = "up", return_info: bool = False):
        """``(times_s, profiles)`` - see :func:`ranging_profiles`."""
        _check_sync(self.sync if self.mode != "doppler" else None)
        return ranging_profiles(
            self.sync,
            self.video,
            self.fs,
            self.settings["ramp_s"],
            ramp=ramp,
            polarity=self.settings["polarity"],
            return_info=return_info,
        )

    def rti(self, mti: bool = True, upsample: int = 4, ramp: str = "up"):
        """``(times_s, ranges_m, dB)``; with MTI the times are those of the newer ramp of each pair."""
        t, prof = self.ranging(ramp)
        r, db = range_time_intensity(prof, self.fmcw(), mti, upsample)
        return (t[1:] if mti else t), r, db

    def triangle(self, **kw):
        """Coupling-free range and signed Doppler velocity per ramp pair (:func:`triangle_range_velocity`)."""
        _check_sync(self.sync if self.mode != "doppler" else None)
        return triangle_range_velocity(
            self.sync, self.video, self.fmcw(), self.fs, polarity=self.settings["polarity"], **kw
        )

    def follow(
        self,
        t_start: float,
        r_start: float,
        t_stop: float | None = None,
        gate_m: float = 1.5,
        beta: float = 0.05,
        smooth_s: float = 1.0,
        down_slope_ratio: float | None = None,
    ) -> dict:
        """Follow one mover; measure its range, range rate AND Doppler velocity over time.

        * the up-ramp RTI is followed with :func:`follow_target` from
          ``(t_start, r_start)``: range and range rate (alpha-beta);
        * the down-ramp RTI is read at the same place: the mover appears
          ``2 k v`` closer there than on the up-ramp (``k`` = :func:`coupling_offset`
          per m/s), so ``v_doppler = (R_up - R_down) / (2 k)`` - a *Doppler*
          (exactly ``k (1 + 1/ratio)`` in place of ``2 k`` for an asymmetric triangle) -
          velocity (signed, + receding), independent of the range track;
          ``range = (R_up + R_down) / 2`` has no coupling error;
        * before that, the down-ramp's range scale is corrected for an
          asymmetric triangle (:func:`estimate_slope_ratio`, from still clutter).
        Values are medians over ``smooth_s`` windows. Returns a dict of arrays:
        ``t, range, range_up, range_down, range_rate, v_doppler, v_doppler_err``
        (the error includes the slope-ratio uncertainty), the scalars
        ``down_slope_ratio`` and ``down_slope_ratio_sigma``, and a ``note``.
        """
        wf = self.fmcw()
        tu, prof_u = self.ranging("up")
        td, prof_d = self.ranging("down")
        if down_slope_ratio is None:
            det = estimate_slope_ratio(prof_u, prof_d, self.fs, return_details=True)
            ratio, ratio_sigma, ratio_note = det["ratio"], det["sigma"], det["note"]
        else:
            ratio, ratio_sigma, ratio_note = float(down_slope_ratio), 0.0, "down/up slope ratio given by you"
        r, dbu = range_time_intensity(prof_u, wf)
        _, dbd = range_time_intensity(prof_d, wf)
        tu, td = tu[1:], td[1:]
        diff_u, diff_d = prof_u[1:] - prof_u[:-1], prof_d[1:] - prof_d[:-1]
        t, meas, smooth, rate = follow_target(tu, r, dbu, t_start, r_start, t_stop, gate_m, beta=beta)
        k = coupling_offset(1.0, wf)
        dr = r[1] - r[0]
        r_dn = np.full(len(t), np.nan)
        period = float(np.median(np.diff(tu))) if len(tu) > 1 else 2 * wf.chirp_duration

        def down_range(j, expect):
            sel = np.flatnonzero(np.abs(r / ratio - expect) <= 1.0)  # down-ramp bins rescaled to up-ramp scale
            if len(sel) < 3:
                return math.nan
            row = dbd[j]
            q = sel[np.argmax(row[sel])]
            if row[q] - np.median(row) < 10 or q == 0 or q == len(r) - 1:
                return math.nan
            return _refine_range(diff_d[j], r[q], dr, wf, self.fs) / ratio

        for i, (t0, r0) in enumerate(zip(t, smooth)):
            # the down-ramps just before and just after this up-ramp, interpolated to its time: the
            # mover keeps moving between ramps (4 cm in 20 ms at 2 m/s), which is not coupling
            j = int(np.searchsorted(td, t0))
            if j == 0 or j >= len(td) or td[j] - td[j - 1] > 1.5 * period:
                continue
            expect = r0 - 2 * k * rate[i]  # where the down-ramp should show it, from the range rate
            a_, b_ = down_range(j - 1, expect), down_range(j, expect)
            wgt = (t0 - td[j - 1]) / (td[j] - td[j - 1])
            r_dn[i] = (1 - wgt) * a_ + wgt * b_
        # refine the up-ramp measurements the same way (zoomed spectrum around the RTI peak)
        idx_u = np.searchsorted(tu, t)
        meas = np.array(
            [
                _refine_range(diff_u[min(iu, len(diff_u) - 1)], m_, dr, wf, self.fs) if np.isfinite(m_) else np.nan
                for iu, m_ in zip(idx_u, meas)
            ]
        )
        out = {k_: [] for k_ in ("t", "range", "range_up", "range_down", "range_rate", "v_doppler", "v_doppler_err")}
        if len(t):
            edges = np.arange(t[0], t[-1] + smooth_s, smooth_s)
            for a in edges:
                m = (t >= a) & (t < a + smooth_s) & np.isfinite(meas) & np.isfinite(r_dn)
                if m.sum() < 5:
                    continue
                # up:   R_up = R + k v              (k = coupling per m/s on the up-ramp)
                # down: R_dn = R - (k / ratio) v    (rescaled to up-ramp ranges; a steeper down-ramp
                #                                    has proportionally less coupling)
                kk = k * (1 + 1 / ratio)
                d = meas[m] - r_dn[m]
                vv = d / kk
                out["t"].append(float(np.median(t[m])))
                out["range_up"].append(float(np.median(meas[m])))
                out["range_down"].append(float(np.median(r_dn[m])))
                out["range"].append(float(np.median(meas[m] - k * vv)))
                out["range_rate"].append(float(np.median(rate[m])))
                out["v_doppler"].append(float(np.median(vv)))
                # noise of the window's mean, plus the slope-ratio uncertainty (it scales the down-ramp
                # range by R * sigma / ratio, which shifts v by that over 2k)
                e_noise = float(np.std(vv) / math.sqrt(m.sum()))
                e_ratio = float(np.median(r_dn[m]) * ratio_sigma / kk)
                out["v_doppler_err"].append(math.hypot(e_noise, e_ratio))
        res = {k_: np.array(v) for k_, v in out.items()}
        res["down_slope_ratio"] = ratio
        res["down_slope_ratio_sigma"] = ratio_sigma
        res["note"] = ratio_note
        return res

    def sar_stops(self, return_times: bool = False, max_stop_s: float | None = None):
        """Averaged profile at each rail stop (:func:`sar_positions`)."""
        _check_sync(self.sync if self.mode != "doppler" else None)
        return sar_positions(
            self.sync,
            self.video,
            self.fs,
            self.settings["ramp_s"],
            polarity=self.settings["polarity"],
            return_times=return_times,
            max_stop_s=max_stop_s,
        )


def open_wav(
    path,
    preset: str = "ism",
    mode: str = "auto",
    sync_channel: int | None = None,
    video_channel: int | None = None,
    polarity: str | None = None,
    f_start: float | None = None,
    f_stop: float | None = None,
    ramp_s: float | None = None,
    doppler_fc: float | None = None,
    doppler_block_s: float | None = None,
    max_seconds: float | None = None,
    start_seconds: float = 0.0,
    warn: bool = True,
) -> Recording:
    """Open a coffee-can WAV and work out what it is.

    * reads any PCM/float WAV (:func:`read_wav`), any sample rate;
    * finds the sync and video channels (:func:`identify_channels`) and the mode
      (``doppler``, ``ranging`` or ``sar``) unless you pass ``mode``;
    * ``preset`` gives the radar settings (``"ism"``: the course's ISM-band
      design; ``"mit_example"``: the settings MIT used for its example files);
      any of ``f_start``, ``f_stop``, ``ramp_s``, ``doppler_fc``,
      ``doppler_block_s``, ``polarity`` overrides the preset - use your own
      unit's measured sweep;
    * checks the video level and collects plain-words notes (also issued as
      :class:`CoffeeCanWarning` when ``warn``).
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    settings = dict(PRESETS[preset])
    for k, v in dict(
        f_start=f_start,
        f_stop=f_stop,
        ramp_s=ramp_s,
        doppler_fc=doppler_fc,
        doppler_block_s=doppler_block_s,
        polarity=polarity,
    ).items():
        if v is not None:
            settings[k] = v
    info = wav_info(path)
    fs, data = read_wav(path, max_seconds, start_seconds, dtype=np.float32)
    notes = []
    if info.truncated:
        notes.append("The file ends part-way through a sample (recording cut short); the partial sample was dropped.")
    if len(data) == 0:
        raise ValueError(f"{path}: the WAV holds no audio samples")
    roles = identify_channels(data, fs, sync_channel, video_channel)
    notes += roles.notes
    if mode != "auto":
        if mode not in ("doppler", "ranging", "sar"):
            raise ValueError("mode must be 'auto', 'doppler', 'ranging' or 'sar'")
        if mode != "doppler" and roles.sync is None:
            _check_sync(None)
        if mode != "doppler" and roles.mode == "doppler":
            raise ValueError(
                f"You asked for {mode} mode, but no sync square wave was found in either channel. "
                "Ranging needs the sync to know where each ramp starts. Is the ramp switched on and "
                "the sync wire connected? (Pass sync_channel= if your sync is unusual.) If this is a "
                "Doppler recording, use mode='doppler' (device 'coffeecan-doppler')."
            )
        roles.mode = mode
    sync = None if roles.sync is None else np.ascontiguousarray(data[:, roles.sync])
    video = np.ascontiguousarray(data[:, roles.video])
    del data  # keep one copy of each channel only
    notes += check_video(video)
    if info.encoding == "pcm" and info.bits == 8:
        notes.append(
            "8-bit audio has only 256 levels (about 48 dB of dynamic range): weak targets near "
            "strong ones may be lost in the rounding noise. Record at 16 or 24 bits if you can."
        )
    if roles.mode != "doppler":
        hi_s, lo_s = find_sync_edges(sync, fs).durations_s(fs)
        if np.isfinite(hi_s) and np.isfinite(lo_s):
            notes.append(
                f"Sync high {1e3 * hi_s:.1f} ms, low {1e3 * lo_s:.1f} ms "
                f"(triangle period {1e3 * (hi_s + lo_s):.1f} ms)."
            )
    rec = Recording(str(path), fs, sync, video, roles.mode, roles, info, settings, notes)
    if warn:
        for n in notes:
            if "CLIPPING" in n or "DC offset" in n or "quiet" in n or "8-bit" in n:
                warnings.warn(n, CoffeeCanWarning, stacklevel=2)
    return rec


# --------------------------------------------------------------------------
# synthetic recordings in the coffee-can format (for testing / learning)
# --------------------------------------------------------------------------


def _range_vs_time(tg, t):
    """Range of a target on the sample grid (vectorised for straight-line motion)."""
    from .simulate import CartesianTarget, Target

    if type(tg) is Target:
        return tg.range + tg.velocity * t
    if type(tg) is CartesianTarget:
        x, y, z = tg.x + tg.vx * t, tg.y + tg.vy * t, tg.z + tg.vz * t
        return np.sqrt(x * x + y * y + z * z)
    grid = np.arange(t[0], t[-1] + 5e-4, 5e-4)  # anything with .at(t).range: sample every 0.5 ms
    r = np.array([tg.at(float(tt)).range for tt in grid])
    return np.interp(t, grid, r)


def _snr_of(tg):
    s = getattr(tg, "snr_db", None)
    if s is None:
        raise ValueError("synthetic targets need snr_db (per-sample SNR of the video, dB)")
    return s


def _band_shape(x, fs, lowpass_hz=None, highpass_hz=None):
    """Apply a 4th-order Butterworth low-pass magnitude and/or a 1st-order high-pass (AC coupling)."""
    if lowpass_hz is None and highpass_hz is None:
        return x
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    H = np.ones_like(f, dtype=complex)
    if lowpass_hz is not None:
        H *= 1 / np.sqrt(1 + (f / lowpass_hz) ** 8)
    if highpass_hz is not None:
        jf = 1j * f / highpass_hz
        H *= jf / (1 + jf)
    return np.fft.irfft(X * H, n=len(x))


def synthesize_recording(
    mode: str,
    path: str | None = None,
    duration: float = 5.0,
    targets=None,
    scatterers=None,
    rail_positions=None,
    ramps_per_position: int = 8,
    move_time: float = 0.5,
    f_start: float = DEFAULT_F_START,
    f_stop: float = DEFAULT_F_STOP,
    fs: int = AUDIO_RATE,
    rng=None,
    *,
    ramp_s: float = RAMP_S,
    period_s: float | None = None,
    doppler_fc: float = DEFAULT_DOPPLER_FC,
    first_ramp_s: float | None = None,
    jitter_s: float = 0.0,
    sync_polarity: str = "normal",
    swap_channels: bool = False,
    mono: bool = False,
    dc_offset: float = 0.0,
    clip_gain: float | None = None,
    video_level: float = 0.5,
    sync_level: float = 0.4,
    ac_coupling_hz: float | None = None,
    video_filter_hz: float | None = 15e3,
    sample_format: str = "pcm16",
    extensible: bool = False,
    down_ramp_echoes: bool = True,
):
    """Make a recording as the coffee-can radar would and optionally save it as a WAV.

    The physics is continuous in time, like a real recording: the VCO's
    frequency f(t) follows a triangle (up for ``ramp_s``, down for the rest of
    ``period_s``), each target's round-trip delay ``tau(t) = 2 R(t) / c`` follows
    its motion, and the video is ``sum amp * cos(2 pi (f(t) tau - f'(t) tau^2 / 2))``
    plus unit-power receiver noise, through the course's 15 kHz 4th-order
    low-pass filter. Targets therefore echo on down-ramps too, and a target's
    phase carries on smoothly from ramp to ramp.

    * ``mode='doppler'``: VCO held at ``doppler_fc``; sync silent.
    * ``mode='ranging'``: ``targets`` (:class:`~radarbench.simulate.Target`, ``CartesianTarget`` or
      anything with ``.at(t).range`` and ``snr_db``) move during ``duration``; a ramp every ``period_s``.
    * ``mode='sar'``: ``scatterers`` are ``(x, y, snr_db)``; the radar stops at each of
      ``rail_positions`` for ``ramps_per_position`` ramps, sync blanked (mid-level) while moving.

    Real-world imperfections, to test robustness: ``first_ramp_s`` (time of the first
    ramp start, negative = recording starts mid-ramp; default 10 ms), ``jitter_s``
    (random ramp-start jitter, s rms), ``period_s`` (e.g. 40.013 ms so edges drift
    across the sample grid), ``sync_polarity='inverted'``, ``swap_channels``,
    ``mono``, ``dc_offset`` (added to video), ``clip_gain`` (video gain beyond
    full scale, then clipped), ``ac_coupling_hz`` (sound-card high-pass on both
    channels), ``sample_format`` / ``extensible`` (WAV encoding).

    Returns ``(fs, data)`` with data ``(n_samples, 2)`` (``(n, 1)`` if mono), as read back
    from the WAV when ``path`` is given.
    """
    rng = np.random.default_rng(rng)
    period_s = 2 * ramp_s if period_s is None else period_s
    if mode not in ("doppler", "ranging", "sar"):
        raise ValueError("mode must be 'doppler', 'ranging' or 'sar'")
    first = ramp_s / 2 if first_ramp_s is None else first_ramp_s
    radar_x = None
    if mode == "doppler":
        n_total = int(round(duration * fs))
        t = np.arange(n_total) / fs
        freq = np.full(n_total, float(doppler_fc))
        dfreq = np.zeros(n_total)
        sync = np.zeros(n_total)
        sync_on = None
    else:
        if mode == "ranging":
            n_ramps = int(math.ceil((duration - first) / period_s)) + 1
            k0 = int(math.ceil(-first / period_s)) if first < 0 else 0
            ks = np.arange(-k0 - 1, n_ramps + 1)
            n_total = int(round(duration * fs))
        else:
            if rail_positions is None or scatterers is None:
                raise ValueError("SAR mode needs rail_positions and scatterers")
            move_ramps = max(1, int(math.ceil(move_time / period_s)))
            per = ramps_per_position + move_ramps
            ks = np.arange(-1, per * len(rail_positions) + 2)
            n_total = int(round((first + per * len(rail_positions) * period_s) * fs))
        starts = first + ks * period_s + (rng.normal(0, jitter_s, len(ks)) if jitter_s > 0 else 0.0)
        starts = np.sort(starts)
        t = np.arange(n_total) / fs
        # piecewise-linear VCO frequency: f_start at each start, f_stop ramp_s later
        knots_t = np.ravel(np.column_stack([starts, starts + ramp_s]))
        knots_f = np.ravel(np.column_stack([np.full(len(starts), f_start), np.full(len(starts), f_stop)]))
        freq = np.interp(t, knots_t, knots_f)
        seg = np.searchsorted(knots_t, t, side="right") - 1
        seg = np.clip(seg, 0, len(knots_t) - 2)
        dfreq = np.diff(knots_f)[seg] / np.diff(knots_t)[seg]
        # sync: high during each up-ramp; in SAR mode only at the stops
        ramp_index = np.searchsorted(starts, t, side="right") - 1
        in_up = (ramp_index >= 0) & (t - starts[np.clip(ramp_index, 0, None)] < ramp_s)
        if mode == "sar":
            ki = np.clip(ramp_index, 0, None) - 1  # ks starts at -1
            stop = ki // per
            within = ki % per
            at_stop = (ki >= 0) & (within < ramps_per_position) & (stop < len(rail_positions))
            # radar position: still at each stop, moving linearly during the move ramps
            pos = np.asarray(rail_positions, dtype=float)
            nxt = np.minimum(stop + 1, len(pos) - 1)
            frac = np.clip(
                (ki % per - ramps_per_position + (t - starts[np.clip(ramp_index, 0, None)]) / period_s) / move_ramps,
                0,
                1,
            )
            sidx = np.clip(stop, 0, len(pos) - 1)
            radar_x = np.where(at_stop | (ki < 0), pos[sidx], pos[sidx] + frac * (pos[nxt] - pos[sidx]))
            sync_on = at_stop
        else:
            sync_on = np.ones(n_total, bool)
        # band-limited square wave: smooth edges at the exact (sub-sample) ramp times
        sq = np.full(n_total, -1.0)
        sq[in_up] = 1.0
        from math import erf

        sig = 0.5 / fs  # edge width ~ the sound card's anti-alias filter
        for st in starts:
            for edge, sgn in ((st, 1.0), (st + ramp_s, -1.0)):
                i = int(round(edge * fs))
                for j in range(max(i - 4, 0), min(i + 5, n_total)):
                    sq[j] = sgn * erf((t[j] - edge) / (sig * math.sqrt(2)))
        sync = sync_level * sq
        if mode == "sar":
            sync = np.where(sync_on, sync, 0.0)
        if sync_polarity == "inverted":
            sync = -sync
        elif sync_polarity != "normal":
            raise ValueError("sync_polarity must be 'normal' or 'inverted'")
    # ---- video
    video = rng.standard_normal(n_total)  # receiver noise, unit power per sample
    if mode == "sar":
        tg_list = [(lambda xs=xs, ys=ys: np.hypot(xs - radar_x, ys), s) for xs, ys, s in scatterers]
    else:
        tg_list = [(lambda tg=tg: _range_vs_time(tg, t), _snr_of(tg)) for tg in (targets or [])]
    for rfun, snr_db in tg_list:
        tau = 2 * rfun() / C
        amp = math.sqrt(2 * 10 ** (snr_db / 10))
        ph = 2 * np.pi * (freq * tau - 0.5 * dfreq * tau**2)
        sig_t = amp * np.cos(ph)
        if mode != "doppler" and not down_ramp_echoes:
            ri = np.searchsorted(starts, t, side="right") - 1
            up = (ri >= 0) & (t - starts[np.clip(ri, 0, None)] < ramp_s)
            sig_t = np.where(up, sig_t, 0.0)
        video += sig_t
    video = _band_shape(video, fs, video_filter_hz, None)
    video = video_level * video / np.max(np.abs(video))
    if clip_gain is not None:
        video = video * clip_gain
    video = video + dc_offset
    if ac_coupling_hz is not None:
        sync = _band_shape(sync, fs, None, ac_coupling_hz)
        video = _band_shape(video, fs, None, ac_coupling_hz)
    if mode == "doppler":
        sync = sync + 1e-4 * rng.standard_normal(n_total)  # an idle input still has a little noise
    video = np.clip(video, -1.0, 1.0 - 2**-15)  # the sound card cannot record beyond full scale
    if mono:
        chans = [video]
    else:
        chans = [video, sync] if swap_channels else [sync, video]
    if path is not None:
        write_wav(path, fs, chans, sample_format, extensible)
        return read_wav(path)
    return fs, np.column_stack(chans)
