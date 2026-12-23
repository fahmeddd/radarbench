"""Compatibility with AERIS-10 (PLFM_RADAR), an open-source 10.5 GHz pulsed-LFM radar.

What AERIS-10 is
----------------
An open-source phased-array pulse-Doppler radar by NawfalMotii79
(github.com/NawfalMotii79/PLFM_RADAR; hardware CERN-OHL-P, firmware/FPGA/GUI
MIT). Everything below was read from its source (radar_scene.py,
fpga_model.py, radar_protocol.py, v7/models.py, the FPGA Verilog); no code is
copied.

Waveform (radar_scene.py / plfm_chirp_controller.v):
* 10.5 GHz carrier, 120 MHz IF, 400 MS/s 8-bit ADC, DDC to 100 MS/s I/Q.
* **Long chirp**: 30 us, 20 MHz sweep (30 -> 10 MHz, a down-chirp), PRI 167 us.
* **Short chirp**: 0.5 us (fills in near range, where the long chirp is blind).
* A frame is 32 chirps: two **staggered-PRF** sub-frames of 16 chirps, PRI
  167 us then 175 us.

FPGA processing (what reaches the PC is already processed):
  DDC -> matched filter (1024-pt FFT, overlap-save, 4 segments for the long
  chirp) -> range decimation 1024 -> 64 bins (peak of |I|+|Q| per 16) ->
  optional 2-pulse MTI -> per sub-frame 16-pt Hamming + 16-pt FFT ->
  CA-CFAR -> USB.

USB stream (radar_protocol.py / usb_data_interface.v): one 11-byte packet per
range-Doppler cell, range-major (cell = range_bin * 32 + doppler_bin):

    0xAA | range_q (int16 BE) | range_i | doppler_re | doppler_im | flags | 0x55

``flags`` bit 0 = CFAR detection, bit 7 = first cell of a frame. Status packets
(26 bytes, header 0xBB) are interleaved occasionally.

How the bins map to physics (first principles)
---------------------------------------------
* Range: the matched filter outputs one sample per 10 ns (100 MS/s), i.e. per
  ``c / (2 * 100e6) = 1.5 m``; decimating 16:1 makes each reported bin 24 m.
  The pulse itself resolves ``c / (2 * 20 MHz) = 7.5 m``.
* Doppler: bins 0-15 are the 16-point FFT of the long-PRI sub-frame and bins
  16-31 that of the short-PRI sub-frame, each *unshifted*: bin k (k < 8) is
  Doppler ``+k / (16 * PRI)``, bin k >= 8 is ``(k - 16) / (16 * PRI)``. Each
  sub-frame alone is unambiguous only to ``lambda / (4 * PRI)`` (~43 m/s), but
  because the two PRIs differ, a target folds to *different* bins in the two
  sub-frames, and :func:`radarbench.ambiguity.unwrap` recovers the true speed.
* Sign: AERIS-10 calls approaching targets positive. radarbench calls receding
  positive. Functions here return radarbench's convention. The bin -> Doppler sign
  was verified against AERIS-10's own Python models (scene generator +
  bit-accurate Doppler stage: worst error 0.13 m/s over -150..150 m/s). On the
  real board the DDC (I = adc*cos, Q = adc*sin) and the RF LO side can each
  mirror the spectrum, so the hardware sign is NOT established from the source:
  confirm with a target walking away and pass ``doppler_sign=-1`` if it reads
  negative.
* Range: the FPGA's decimator (mode 01, peak of |I|+|Q| over 16 raw bins)
  reports bin k for a peak anywhere in raw bins 16k..16k+15, so the bin's
  physical centre is (16k + 7.5) * 1.5 m. (The cosim scene generator rounds to
  the nearest 16k instead; the two differ by up to half a bin, 12 m.)
* Blind range: a 30 us long chirp blinds a monostatic receiver for the first
  4.5 km, yet the 64 reported bins span 0-1.5 km from the decimator's start
  offset; near range is what the 0.5 us short chirp is for. ``aeris10_waveform``
  models the blanking (``blank_during_tx``); turn it off to model data recorded
  without it.

Note: the AERIS-10 v7 GUI converts every Doppler bin as ``(bin - 16) * v_res``,
as if the 32 bins were one centred spectrum. With the FPGA layout above that
is off by 16 bins for sub-frame 0 (a stationary target reads about -85 m/s)
and ignores the second PRI. ``gui_velocity`` reproduces it for comparison.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Iterable, Iterator

import numpy as np

from .ambiguity import fold, unwrap
from .detection import Detection
from .waveforms import LFMPulse, Pulsed, RectPulse
from .waveforms.base import C

FC = 10.5e9
FS_DDC = 100e6
CHIRP_BW = 20e6
T_LONG = 30e-6
T_SHORT = 0.5e-6
PRI_LONG = 167e-6
PRI_SHORT = 175e-6
CHIRPS_PER_SUBFRAME = 16
N_RANGE = 64
N_DOPPLER = 32
DECIMATION = 16
RANGE_BIN_M = C / (2 * FS_DDC) * DECIMATION  # 23.98 m

HEADER, FOOTER, STATUS_HEADER = 0xAA, 0x55, 0xBB
DATA_PACKET, STATUS_PACKET = 11, 26


# --------------------------------------------------------------------------
# waveform descriptions for radarbench's simulator and pipeline
# --------------------------------------------------------------------------


def aeris10_waveform(
    chirp: str = "long", subframe: int = 0, n_pulses: int = CHIRPS_PER_SUBFRAME, blank_during_tx: bool = True
) -> Pulsed:
    """radarbench description of one AERIS-10 sub-frame (single beamformed channel).

    ``chirp='long'`` (30 us, 20 MHz down-chirp, 4.5 km blind range) or ``'short'``
    (0.5 us; modelled as a plain pulse since its exact modulation is a LUT).
    ``subframe`` 0 uses PRI 167 us, 1 uses 175 us.
    """
    pri = PRI_LONG if subframe == 0 else PRI_SHORT
    pulse = LFMPulse(T_LONG, -CHIRP_BW) if chirp == "long" else RectPulse(T_SHORT)
    return Pulsed(
        fc=FC, pulse=pulse, pri=pri, n_pulses=n_pulses, sample_rate=FS_DDC, n_rx=1, blank_during_tx=blank_during_tx
    )


def range_axis(start_bin: int = 0, centre: bool = True) -> np.ndarray:
    """Range (m) of the 64 reported bins.

    ``start_bin`` is the decimator's start offset in raw (1.5 m) bins. With
    ``centre=True`` each bin is placed at the middle of the 16 raw bins its peak
    can come from (what the RTL does); ``centre=False`` gives the group start,
    matching the cosim scene generator's rounding.
    """
    off = (DECIMATION - 1) / 2 if centre else 0.0
    return (start_bin + np.arange(N_RANGE) * DECIMATION + off) * C / (2 * FS_DDC)


def subframe_velocity_axis(pri: float, doppler_sign: int = 1) -> np.ndarray:
    """radarbench-convention velocity (m/s, + = receding) of the 16 unshifted bins of one sub-frame.

    ``doppler_sign=-1`` flips it, for hardware whose receiver mirrors the spectrum.
    """
    k = np.arange(CHIRPS_PER_SUBFRAME)
    k_signed = np.where(k < CHIRPS_PER_SUBFRAME // 2, k, k - CHIRPS_PER_SUBFRAME)
    fd = doppler_sign * k_signed / (CHIRPS_PER_SUBFRAME * pri)  # approaching -> positive Doppler
    return -fd * (C / FC) / 2


def velocity_axes(doppler_sign: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(long-PRI axis for bins 0-15, short-PRI axis for bins 16-31)."""
    return subframe_velocity_axis(PRI_LONG, doppler_sign), subframe_velocity_axis(PRI_SHORT, doppler_sign)


def gui_velocity(doppler_bin, pri: float = PRI_LONG):
    """Velocity as the AERIS-10 v7 GUI computes it (AERIS sign: + = approaching), for comparison."""
    v_res = (C / FC) / (2 * CHIRPS_PER_SUBFRAME * pri)
    return (np.asarray(doppler_bin) - N_DOPPLER // 2) * v_res


# --------------------------------------------------------------------------
# USB stream
# --------------------------------------------------------------------------


@dataclass
class Aeris10Frame:
    """One AERIS-10 frame. Arrays are (range, doppler) = (64, 32), as on the wire."""

    doppler: np.ndarray  # complex
    range_profile: np.ndarray  # complex, (64, 32): matched-filter value sent with each cell
    detections: np.ndarray  # bool
    frame_number: int = 0
    complete: bool = True  # False if packets were missing
    status: list = field(default_factory=list)

    @property
    def magnitude(self) -> np.ndarray:
        return np.abs(self.doppler)

    def subframes(self) -> tuple[np.ndarray, np.ndarray]:
        """(long, short) range-Doppler maps, each (64, 16)."""
        return self.doppler[:, :16], self.doppler[:, 16:]

    def to_radarbench_power(
        self, subframe: int = 0, doppler_sign: int = 1
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(power[doppler, range], range_axis, velocity_axis)`` in radarbench's layout
        (ascending velocity), ready for radarbench's CFAR / detection functions."""
        sub = self.subframes()[subframe]
        v = subframe_velocity_axis(PRI_LONG if subframe == 0 else PRI_SHORT, doppler_sign)
        order = np.argsort(v)
        return np.abs(sub[:, order].T) ** 2, range_axis(), v[order]


def build_packet(range_i: int, range_q: int, dop_re: int, dop_im: int, detection: bool, frame_start: bool) -> bytes:
    """One 11-byte data packet exactly as usb_data_interface.v emits it."""
    flags = (1 if detection else 0) | (0x80 if frame_start else 0)
    c = lambda x: int(max(-32768, min(32767, int(x))))  # the FPGA saturates to int16
    return struct.pack(">BhhhhBB", HEADER, c(range_q), c(range_i), c(dop_re), c(dop_im), flags, FOOTER)


def build_stream(frame: Aeris10Frame) -> bytes:
    """Serialise a frame to the USB byte stream (range-major cell order)."""
    out = bytearray()
    d = frame.doppler
    rp = frame.range_profile
    for r in range(N_RANGE):
        for k in range(N_DOPPLER):
            out += build_packet(
                int(rp[r, k].real),
                int(rp[r, k].imag),
                int(d[r, k].real),
                int(d[r, k].imag),
                bool(frame.detections[r, k]),
                r == 0 and k == 0,
            )
    return bytes(out)


def parse_stream(data: bytes | Iterable[bytes]) -> Iterator[Aeris10Frame]:
    """Yield complete frames from AERIS-10 USB bytes (one buffer or an iterable of chunks).

    Re-synchronises on the 0xAA ... 0x55 framing, skips status packets, and
    aligns frames on the frame-start flag (so a capture may begin mid-frame).
    A frame whose cell count is short is still emitted with ``complete=False``.
    """
    chunks = [data] if isinstance(data, (bytes, bytearray)) else data
    buf = bytearray()
    cells: list | None = None
    status: list = []
    frame_no = 0

    def finish(cs):
        nonlocal frame_no
        d = np.zeros((N_RANGE, N_DOPPLER), complex)
        rp = np.zeros((N_RANGE, N_DOPPLER), complex)
        det = np.zeros((N_RANGE, N_DOPPLER), bool)
        for idx, (ri, rq, dr, di, dt) in enumerate(cs[: N_RANGE * N_DOPPLER]):
            r, k = divmod(idx, N_DOPPLER)
            d[r, k], rp[r, k], det[r, k] = dr + 1j * di, ri + 1j * rq, dt
        f = Aeris10Frame(d, rp, det, frame_no, len(cs) == N_RANGE * N_DOPPLER, list(status))
        frame_no += 1
        status.clear()
        return f

    for chunk in chunks:
        buf += chunk
        i = 0
        while i < len(buf):
            b = buf[i]
            if b == HEADER:
                if i + DATA_PACKET > len(buf):
                    break
                if buf[i + DATA_PACKET - 1] != FOOTER:
                    i += 1
                    continue
                _, rq, ri, dr, di, flags, _ = struct.unpack_from(">BhhhhBB", buf, i)
                if flags & 0x80:
                    if cells:
                        yield finish(cells)
                    cells = []
                if cells is not None:
                    cells.append((ri, rq, dr, di, bool(flags & 1)))
                    if len(cells) == N_RANGE * N_DOPPLER:
                        yield finish(cells)
                        cells = None
                i += DATA_PACKET
            elif b == STATUS_HEADER:
                if i + STATUS_PACKET > len(buf):
                    break
                if buf[i + STATUS_PACKET - 1] == FOOTER:
                    status.append(bytes(buf[i : i + STATUS_PACKET]))
                    i += STATUS_PACKET
                else:
                    i += 1
            else:
                i += 1
        del buf[:i]
    if cells:
        yield finish(cells)


def read_capture(path: str, chunk: int = 1 << 20) -> Iterator[Aeris10Frame]:
    """Frames from a raw byte capture of the USB stream."""

    def chunks():
        with open(path, "rb") as fh:
            while True:
                b = fh.read(chunk)
                if not b:
                    return
                yield b

    yield from parse_stream(chunks())


HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"  # first 8 bytes of every HDF5 file (HDF5 spec, superblock)


def looks_like_capture(path: str, probe: int = 1 << 16, need: int = 16) -> bool:
    """True if ``path`` really holds AERIS-10 USB packets, judged from its first bytes.

    Why sniff? Many radars save ``.bin`` files (TI ``adc_data.bin``, View-of-Delft
    point clouds, Infineon FIFO dumps), so the extension says nothing. An AERIS-10
    stream has a strong fingerprint: 11-byte data packets that start with 0xAA and
    end with 0x55 (26-byte 0xBB...0x55 status packets may sit in between), back to
    back. We look for ``need`` such packets in a row. For random or ADC bytes each
    packet passes by chance with odds ~1/65536 (two fixed bytes), so 16 in a row
    is effectively impossible unless the file was written by the FPGA.

    Like :func:`parse_stream`, the search may start anywhere in the probe: a
    capture can begin mid-packet or after junk bytes (e.g. a USB reconnect).
    """
    try:
        with open(path, "rb") as fh:
            buf = fh.read(probe)
    except (OSError, ValueError):
        return False
    heads = np.flatnonzero(np.frombuffer(buf, np.uint8) == HEADER)
    for start in heads:  # every 0xAA is a candidate first packet
        i, run = int(start), 0
        while run < need and i < len(buf):
            if buf[i] == HEADER and i + DATA_PACKET <= len(buf) and buf[i + DATA_PACKET - 1] == FOOTER:
                i += DATA_PACKET
                run += 1
            elif buf[i] == STATUS_HEADER and i + STATUS_PACKET <= len(buf) and buf[i + STATUS_PACKET - 1] == FOOTER:
                i += STATUS_PACKET
            else:
                break
        if run >= need:
            return True
    return False


def looks_like_hdf5(path: str) -> bool:
    """True if ``path`` is an AERIS-10 GUI recording: an HDF5 file with a ``frames`` group
    whose entries hold ``range_doppler_i`` / ``range_doppler_q`` / ``detections`` datasets.

    HDF5 is a generic container (Acconeer, RadarScenes and many others use it), so
    the dataset names are the fingerprint. Without ``h5py`` the file cannot be read
    at all, so it is not claimed (pick ``aeris10`` by name to get the install hint).
    """
    try:
        with open(path, "rb") as fh:
            if fh.read(8) != HDF5_SIGNATURE:
                return False
        import h5py  # optional dependency
    except (OSError, ImportError):
        return False
    try:
        with h5py.File(path, "r") as f:
            grp = f.get("frames")
            if grp is None or not hasattr(grp, "keys"):
                return False
            names = list(grp.keys())
            if not names:
                return False
            g = grp[sorted(names)[0]]
            return all(k in g for k in ("range_doppler_i", "range_doppler_q", "detections"))
    except Exception:  # noqa: BLE001 - corrupt/unreadable file: not ours
        return False


def read_hdf5(path: str) -> Iterator[Aeris10Frame]:
    """Frames from an AERIS-10 GUI recording (HDF5, needs ``h5py``)."""
    import h5py  # optional dependency

    with h5py.File(path, "r") as f:
        for name in sorted(f["frames"]):
            g = f["frames"][name]
            d = np.asarray(g["range_doppler_i"]) + 1j * np.asarray(g["range_doppler_q"])
            yield Aeris10Frame(
                d, np.zeros_like(d), np.asarray(g["detections"]) > 0, int(g.attrs.get("frame_number", 0))
            )


# --------------------------------------------------------------------------
# detections with correct velocity (incl. staggered-PRF unwrapping)
# --------------------------------------------------------------------------


def _peaks16(spectrum16: np.ndarray, pri: float, doppler_sign: int, min_rel_db: float = -6.0):
    """Sub-bin Doppler peaks of one 16-point sub-frame spectrum: list of (velocity, power, bin).

    Local maxima (circular) within ``min_rel_db`` of the strongest, strongest
    first, each refined by a parabola through it and its neighbours (in dB).
    """
    p = np.abs(spectrum16) ** 2
    out = []
    for k in range(16):
        if p[k] < p[(k - 1) % 16] or p[k] < p[(k + 1) % 16] or p[k] < p.max() * 10 ** (min_rel_db / 10):
            continue
        y = 10 * np.log10(np.maximum(p[[(k - 1) % 16, k, (k + 1) % 16]], 1e-30))
        den = y[0] - 2 * y[1] + y[2]
        off = float(np.clip(0.5 * (y[0] - y[2]) / den, -0.5, 0.5)) if den < 0 else 0.0
        ks = k + off
        ks = ks - 16 if ks >= 8 else ks
        out.append((-doppler_sign * ks / (16 * pri) * (C / FC) / 2, float(p[k]), k))
    return sorted(out, key=lambda t: -t[1])


def _flagged_near(peaks, flagged_bins):
    """Peaks whose bin is a CFAR-flagged bin or its neighbour (circular)."""
    near = {(b + d) % 16 for b in flagged_bins for d in (-1, 0, 1)}
    return [pk for pk in peaks if pk[2] in near]


def detections(
    frame: Aeris10Frame,
    max_speed: float = 300.0,
    start_bin: int = 0,
    doppler_sign: int = 1,
    max_mismatch: float | None = None,
    with_quality: bool = False,
):
    """radarbench :class:`Detection` objects from an AERIS-10 frame's CFAR flags.

    For each flagged range bin:

    1. **Primary target**: the strongest Doppler peak of the long-PRI sub-frame
       is paired with the strongest peak of the short-PRI sub-frame, and the two
       folded velocities are unwrapped into one (always reported — the strongest
       peaks are the most reliable, even near the detection limit).
    2. **Further targets at the same range** (e.g. two objects at one range with
       different speeds): only peaks in Doppler bins the FPGA's CFAR flagged
       (or their neighbours), within 6 dB of the strongest, are considered, and
       a pair is kept only if its two PRIs agree to within ``max_mismatch``
       (default a quarter of a velocity bin). This keeps noise peaks, which
       often happen to unwrap consistently, from creating ghosts.

    Range is the bin centre. Angle is the beam direction, unknown here (0).
    With ``with_quality=True`` returns ``[(Detection, rms), ...]`` where rms is
    the two-PRI mismatch in m/s (small = confident).
    """
    lam = C / FC
    spans = [lam / (2 * PRI_LONG), lam / (2 * PRI_SHORT)]
    tol = max_mismatch if max_mismatch is not None else 0.25 * lam / (2 * 16 * PRI_LONG)
    rax = range_axis(start_bin)
    noise = float(np.median(np.abs(frame.doppler) ** 2)) + 1e-30
    out = []

    def emit(r, v, rms, pw):
        det = Detection(float(rax[r]), float(v), 0.0, 10 * math.log10(pw / noise), pw, int(r), -1)
        out.append((det, rms) if with_quality else det)

    for r in sorted(set(np.argwhere(frame.detections)[:, 0].tolist())):
        p1 = _peaks16(frame.doppler[r, :16], PRI_LONG, doppler_sign)
        p2 = _peaks16(frame.doppler[r, 16:], PRI_SHORT, doppler_sign)
        if not p1 or not p2:
            continue
        v, rms = unwrap([p1[0][0], p2[0][0]], spans, limit=max_speed)
        emit(r, v, rms, p1[0][1])
        flags = np.flatnonzero(frame.detections[r])
        c1 = _flagged_near(p1[1:], flags[flags < 16])
        c2 = _flagged_near(p2[1:], flags[flags >= 16] - 16)
        used = set()
        for v1, pw, _ in c1:
            best = None
            for j, (v2, _, _) in enumerate(c2):
                if j not in used:
                    vv, rr = unwrap([v1, v2], spans, limit=max_speed)
                    if best is None or rr < best[1]:
                        best = (vv, rr, j)
            if best is not None and best[1] <= tol:
                used.add(best[2])
                emit(r, best[0], best[1], pw)
    return out


def max_unambiguous_speed(velocity_noise: float = 0.3) -> float:
    """Largest |speed| the staggered pair resolves reliably, given velocity noise (m/s, 1 sigma).

    Exactly, the 167/175 us pair only repeats after thousands of m/s, but two
    candidate speeds whose folded values agree to within the measurement noise
    already become indistinguishable. Scanning for the first speed offset that
    folds to (nearly) zero in *both* sub-frames, with tolerance 3 sigma, gives
    the practical unambiguous interval; the limit is half of it.
    """
    lam = C / FC
    s1, s2 = lam / (2 * PRI_LONG), lam / (2 * PRI_SHORT)
    tol = 3 * velocity_noise * math.sqrt(2)
    dv = np.arange(min(s1, s2) / 2, 20000.0, 0.01)  # offsets smaller than this are not a second candidate
    ok = (np.abs(fold(dv, s1)) < tol) & (np.abs(fold(dv, s2)) < tol)
    return float(dv[np.argmax(ok)] / 2) if ok.any() else float("inf")
