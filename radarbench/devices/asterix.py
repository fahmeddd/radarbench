"""ASTERIX: read and write radar detections (category 048) and tracks (category 062).

What it is
----------
ASTERIX is EUROCONTROL's public format for passing a radar's *results* to displays, trackers and
recorders. It is compact: a record starts with presence bits that say which items follow, and each
number is an integer count of a fixed step (range in steps of 1/256 nautical mile, for example).

* **Category 048** = what one radar saw: range, azimuth, time, and speed if the radar measures it.
* **Category 062** = tracks: position, velocity and a track number.

It holds results, not echoes: there is no raw signal in it, so range-Doppler maps, beamforming and
CFAR cannot be run on an ASTERIX file.

How coarse it is
----------------
The steps were chosen for air traffic. In category 048 one range step is **7.2 m** and one speed step
**1 m/s**: fine at 50 km, coarse for a radar that sees 200 m. Category 062 uses 0.5 m and 0.25 m/s, so
send tracks rather than detections when the ranges are short.

Conventions
-----------
* Speed: the standard *recommends* positive = moving away, which is RadarBench's convention, but
  leaves it to each radar's own documentation: pass ``doppler_sign=-1`` if yours is the other way round.
* Azimuth: ASTERIX counts clockwise from north. RadarBench counts clockwise from where the radar points,
  so ``boresight_deg`` is the radar's pointing direction, in degrees clockwise from north.
* Position in tracks: ASTERIX x = east, y = north, turned by ``boresight_deg`` into x = right, y = ahead.
* Time: seconds since midnight UTC, without a date. A recording that passes midnight keeps counting up.

Checked against two independent open-source decoders (see tests/test_devices_asterix.py). For research and
testing: not certified for operational use.
"""

from __future__ import annotations

import math
import struct
import warnings
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from ..detection import Detection
from ..pointcloud import PointCloud
from . import Adapter, Frame, register_device
from ._asterix_tables import EDITION_48, EDITION_62, ITEMS_48, ITEMS_62, UAP_48, UAP_62

NM = 1852.0  # metres in a nautical mile
FT = 0.3048
DAY = 86400.0
EDITIONS = {48: EDITION_48, 62: EDITION_62}
RANGE_STEP_48 = NM / 256  # m
_STD_48 = (RANGE_STEP_48 / math.sqrt(12), 1 / math.sqrt(12))  # rounding alone: 2.1 m, 0.29 m/s
_ICAO = " ABCDEFGHIJKLMNOPQRSTUVWXYZ                     0123456789      "


class AsterixError(ValueError):
    """The bytes are not valid ASTERIX of a supported edition, or a value does not fit the format."""


# ---------------------------------------------------------------------------
# item layouts (compiled once from the text tables)
# ---------------------------------------------------------------------------
class _Field:
    """One number inside an item: how many bits, and what they mean."""

    __slots__ = ("bits", "kind", "name", "step")

    def __init__(self, text):
        self.name, spec = text.split(":")
        spec, _, step = spec.partition("*")
        self.kind = spec[-1] if spec[-1].isalpha() else ""
        self.bits = int(spec.rstrip("usaioh"))
        a, _, b = step.partition("/")
        self.step = float(a) / float(b or 1) if step else 1

    def decode(self, v):
        k, n = self.kind, self.bits
        if k == "s" and v >> (n - 1):
            v -= 1 << n
        if k in ("u", "s"):
            return v * self.step
        if k == "a":
            return v.to_bytes(n // 8, "big").decode("latin-1").rstrip(" \0")
        if k == "i":
            return "".join(_ICAO[(v >> s) & 63] for s in range(n - 6, -1, -6)).rstrip()
        if k == "o":
            return f"{v:0{n // 3}o}"
        return f"{v:0{n // 4}x}" if k == "h" else v

    def encode(self, x):
        k, n = self.kind, self.bits
        if k == "a":
            v = int.from_bytes(str(x).ljust(n // 8).encode("latin-1"), "big")
        elif k == "i":
            v = 0
            for c in str(x).upper().ljust(n // 6):
                if c not in _ICAO:
                    raise AsterixError(f"{self.name}: {c!r} cannot be written (letters, digits and spaces only)")
                v = v << 6 | (_ICAO.index(c) if c != " " else 32)
        elif k in ("o", "h"):
            v = int(str(x), 8 if k == "o" else 16)
        else:
            if not math.isfinite(x):
                raise AsterixError(f"{self.name}: {x} is not a number ASTERIX can hold")
            v = int(x) if self.step == 1 and isinstance(x, int) else round(x / self.step)  # exact for long codes
        lo, hi = (-(1 << (n - 1)), (1 << (n - 1)) - 1) if k == "s" else (0, (1 << n) - 1)
        if not lo <= v <= hi:
            raise AsterixError(f"{self.name} = {x} does not fit: allowed {lo * self.step:g} to {hi * self.step:g}")
        return v & ((1 << n) - 1)


class _Group:
    """Fixed number of bytes."""

    def __init__(self, words):
        self.parts = [int(w) if w[0] == "-" else _Field(w) for w in words]  # negative number = spare bits
        self.bits = sum(-p if isinstance(p, int) else p.bits for p in self.parts)

    def unpack(self, v, bits):
        out = {}
        for p in self.parts:
            bits -= -p if isinstance(p, int) else p.bits
            if not isinstance(p, int):
                out[p.name] = p.decode((v >> bits) & ((1 << p.bits) - 1))
        return out

    def pack(self, d):
        v = 0
        for p in self.parts:
            v = (
                v << -p
                if isinstance(p, int)
                else v << p.bits | p.encode(d.get(p.name, 0 if p.kind not in ("a", "i") else ""))
            )
        return v

    def read(self, b, i):
        n = self.bits // 8
        return self.unpack(int.from_bytes(_take(b, i, n), "big"), self.bits), i + n

    def write(self, d):
        return self.pack(d).to_bytes(self.bits // 8, "big")


class _Extended:
    """Bytes that each end in a "more follows" bit."""

    def __init__(self, words):
        self.groups, cur = [], []
        for w in words:
            if w == "FX":
                self.groups.append(_Group(cur))
                cur = []
            else:
                cur.append(w)

    def read(self, b, i):
        out = {}
        for k in range(1000):
            byte = _take(b, i, 1)[0]
            i += 1
            if k < len(self.groups):  # later editions may add bytes: step over them
                out.update(self.groups[k].unpack(byte >> 1, 7))
            if not byte & 1:
                return out, i
        raise AsterixError("an extended item never ends")

    def write(self, d):
        used = [any(not isinstance(p, int) and d.get(p.name) for p in g.parts) for g in self.groups]
        last = max((k for k, u in enumerate(used) if u), default=0)
        return bytes(self.groups[k].pack(d) << 1 | (k < last) for k in range(last + 1))


class _Counted:
    """A count byte, then that many entries."""

    def __init__(self, words):
        self.group = _Group(words)

    def read(self, b, i):
        n, out = _take(b, i, 1)[0], []
        i += 1
        for _ in range(n):
            d, i = self.group.read(b, i)
            out.append(d)
        return out, i

    def write(self, items):
        if len(items) > 255:
            raise AsterixError("at most 255 entries fit in one item")
        return bytes([len(items)]) + b"".join(self.group.write(d) for d in items)


class _Chained:
    """Entries that each end in a "more follows" bit."""

    def __init__(self, words):
        self.group = _Group(words)
        self.n = (self.group.bits + 1) // 8

    def read(self, b, i):
        out = []
        while True:
            v = int.from_bytes(_take(b, i, self.n), "big")
            i += self.n
            out.append(self.group.unpack(v >> 1, self.group.bits))
            if not v & 1:
                return out, i

    def write(self, items):
        if not items:
            raise AsterixError("this item needs at least one entry")
        return b"".join(
            (self.group.pack(d) << 1 | (k < len(items) - 1)).to_bytes(self.n, "big") for k, d in enumerate(items)
        )


class _Explicit:
    """A length byte (which counts itself), then private data, kept as bytes."""

    def read(self, b, i):
        n = _take(b, i, 1)[0]
        if n < 1:
            raise AsterixError("a private field has length 0")
        return bytes(_take(b, i, n)[1:]), i + n

    def write(self, data):
        if len(data) > 254:
            raise AsterixError("a private field holds at most 254 bytes")
        return bytes([len(data) + 1]) + bytes(data)


class _Compound:
    """Presence bits, then the sub-items they announce."""

    def __init__(self, table):
        self.names = [None if v is None else k for k, v in table.items()]
        self.items = {k: _compile(v) for k, v in table.items() if v is not None}

    def read(self, b, i):
        out = {}
        present, i = _read_presence(b, i)
        for k in present:
            name = self.names[k] if k < len(self.names) else None
            if name is None:
                raise AsterixError(f"unknown sub-item {k + 1}")
            out[name], i = self.items[name].read(b, i)
        return out, i

    def write(self, d):
        return _write_present(d, self.names, self.items)


def _compile(spec):
    if isinstance(spec, dict):
        return _Compound(spec)
    words = spec.split()
    kinds = {"EXT": _Extended, "REP": _Counted, "REPFX": _Chained}
    if words[0] in kinds:
        return kinds[words[0]](words[1:])
    return _Explicit() if words[0] == "EXPL" else _Group(words)


def _take(b, i, n):
    if i + n > len(b):
        raise AsterixError("the record is cut off")
    return b[i : i + n]


def _read_presence(b, i):
    """Presence bits, 7 per byte, until a byte whose last bit is 0."""
    out, base = [], 0
    while True:
        byte = _take(b, i, 1)[0]
        i += 1
        out += [base + k for k in range(7) if byte & (0x80 >> k)]
        if not byte & 1:
            return out, i
        base += 7


def _write_present(d, names, items):
    unknown = [k for k in d if k not in items]
    if unknown:
        raise AsterixError(f"unknown item(s) {unknown}")
    here = [k for k, n in enumerate(names) if n is not None and n in d]
    if not here:
        raise AsterixError("an empty record cannot be written")
    head = bytearray(here[-1] // 7 + 1)
    for k in here:
        head[k // 7] |= 0x80 >> (k % 7)
    for k in range(len(head) - 1):
        head[k] |= 1
    return bytes(head) + b"".join(items[names[k]].write(d[names[k]]) for k in here)


_CATEGORIES = {48: (UAP_48, {k: _compile(v) for k, v in ITEMS_48.items()}),
               62: (UAP_62, {k: _compile(v) for k, v in ITEMS_62.items()})}  # fmt: skip


# ---------------------------------------------------------------------------
# records <-> bytes
# ---------------------------------------------------------------------------
def decode_block(data: bytes) -> tuple[int, list[dict]]:
    """One data block -> ``(category, records)``.

    Each record is ``{item: {field: value}}`` with item names as in the standard (``"040"`` holds
    ``RHO`` and ``THETA``) and values in the standard's own units. Raises :class:`AsterixError` for a
    category other than 48 and 62, or damaged bytes.
    """
    if len(data) < 3 or struct.unpack(">H", data[1:3])[0] != len(data):
        raise AsterixError("not one whole ASTERIX data block")
    cat = data[0]
    if cat not in _CATEGORIES:
        raise AsterixError(f"category {cat} is not supported (only {sorted(_CATEGORIES)})")
    uap, items = _CATEGORIES[cat]
    out, i = [], 3
    while i < len(data):
        rec = {}
        present, i = _read_presence(data, i)
        for k in present:
            name = uap[k] if k < len(uap) else None
            if name is None:
                raise AsterixError(f"category {cat}: presence bit {k + 1} has no meaning")
            rec[name], i = items[name].read(data, i)
        out.append(rec)
    return cat, out


def encode_block(category: int, records: Iterable[dict]) -> bytes:
    """Records (as :func:`decode_block` returns them) -> one data block. Fields left out are written as 0."""
    if category not in _CATEGORIES:
        raise AsterixError(f"category {category} is not supported (only {sorted(_CATEGORIES)})")
    uap, items = _CATEGORIES[category]
    body = b"".join(_write_present(r, uap, items) for r in records)
    if len(body) + 3 > 0xFFFF:
        raise AsterixError("too many records for one data block")
    return struct.pack(">BH", category, len(body) + 3) + body


def iter_blocks(data: bytes) -> Iterator[bytes]:
    """Split a recording into data blocks. Reads plain ASTERIX (blocks one after another, as sent over the
    network) and pcap captures of ASTERIX over UDP."""
    if data[:4] == b"\x0a\x0d\x0d\x0a":
        raise AsterixError("this is a pcapng capture; save it as plain pcap first (Wireshark: Save as > pcap)")
    parts = _pcap_payloads(data) if _pcap_order(data) else [data]
    for p in parts:
        i = 0
        while i < len(p):
            n = struct.unpack(">H", p[i + 1 : i + 3])[0] if i + 3 <= len(p) else 0
            if n < 3 or i + n > len(p):
                raise AsterixError(f"no whole data block at byte {i}: not ASTERIX, or cut off")
            yield bytes(p[i : i + n])
            i += n


def _pcap_order(data):
    return {b"\xd4\xc3\xb2\xa1": "<", b"\x4d\x3c\xb2\xa1": "<", b"\xa1\xb2\xc3\xd4": ">", b"\xa1\xb2\x3c\x4d": ">"}.get(
        bytes(data[:4])
    )


def _pcap_payloads(data):
    e = _pcap_order(data)
    link = struct.unpack(e + "I", data[20:24])[0] & 0xFFFF
    start = {1: 14, 101: 0, 113: 16}.get(link)  # Ethernet, plain IP, Linux "any"
    if start is None:
        raise AsterixError(f"pcap link type {link} is not supported (Ethernet, raw IP or Linux cooked)")
    i = 24
    while i + 16 <= len(data):
        n = struct.unpack(e + "I", data[i + 8 : i + 12])[0]
        p = data[i + 16 : i + 16 + n]
        i += 16 + n
        k = start
        while link == 1 and p[k - 2 : k] in (b"\x81\x00", b"\x88\xa8"):  # VLAN tags
            k += 4
        ip = p[k:]
        if len(ip) < 28 or ip[0] >> 4 != 4 or ip[9] != 17 or struct.unpack(">H", ip[6:8])[0] & 0x3FFF:
            continue  # not IPv4, not UDP, or a fragment
        u = ip[(ip[0] & 15) * 4 :]
        yield u[8 : struct.unpack(">H", u[4:6])[0]]


# ---------------------------------------------------------------------------
# RadarBench objects -> ASTERIX
# ---------------------------------------------------------------------------
def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _time(t):
    steps = round((t % DAY) * 128)
    return {"value": (steps % (86400 * 128)) / 128}


def detection_record(
    d: Detection, t: float, *, sac=0, sic=0, boresight_deg=0.0, radar_height=None, doppler_sign=1, simulated=False
) -> dict:
    """One detection -> a category 048 record (a primary-radar plot).

    ``t`` is seconds since midnight UTC (whole days are removed). Speed is left out when the radar did not
    measure it. SNR is not written: the standard has only an echo strength in dBm, which is something else.
    Height is written only when ``radar_height`` (m above sea level) is given.
    """
    if not (math.isfinite(d.range) and math.isfinite(d.angle_deg)):
        raise AsterixError("category 048 needs both a range and an azimuth")
    rec = {
        "010": {"SAC": sac, "SIC": sic},
        "140": _time(t),
        "020": {"TYP": 1, "SIM": int(simulated)},
        "040": {"RHO": d.range / NM, "THETA": _azimuth(d.angle_deg + boresight_deg)},
    }
    if radar_height is not None:
        rec["110"] = {"3DH": (radar_height + d.z) / FT}
    if math.isfinite(d.velocity):
        rec["120"] = {"CAL": {"CAL": doppler_sign * d.velocity}}
    return rec


def _azimuth(a):
    steps = round((a % 360.0) * 65536 / 360) % 65536  # 359.999 rounds to north, not to an error
    return steps * 360 / 65536


def _track_fields(tr):
    """(id, x, y, vx, vy, covariance or None, confirmed) of a RadarBench track or track dict."""
    if isinstance(tr, dict):
        return (
            tr["id"],
            tr["x"],
            tr["y"],
            tr.get("vx", math.nan),
            tr.get("vy", math.nan),
            None,
            tr.get("confirmed", True),
        )
    return tr.id, *np.asarray(tr.state, float)[:4], np.asarray(tr.cov, float), getattr(tr, "confirmed", True)


def track_record(tr, t: float, *, number=None, sac=0, sic=0, boresight_deg=0.0, simulated=False) -> dict:
    """One track (:class:`radarbench.Track`, a Stone Soup track, or a dict with ``id, x, y, vx, vy``) -> a category
    062 record. ``number`` (0 to 65535) replaces the track's own id."""
    tid, x, y, vx, vy, cov, confirmed = _track_fields(tr)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise AsterixError("category 062 needs a position (a track without angle has none)")
    c, s = math.cos(math.radians(boresight_deg)), math.sin(math.radians(boresight_deg))
    rec = {
        "010": {"SAC": sac, "SIC": sic},
        "070": _time(t),
        "100": {"X": c * x + s * y, "Y": -s * x + c * y},
        "040": {"value": tid if number is None else number},
        "080": {"MON": 1, "CNF": int(not confirmed), "SIM": int(simulated)},
    }
    if math.isfinite(vx) and math.isfinite(vy):
        rec["185"] = {"VX": c * vx + s * vy, "VY": -s * vx + c * vy}
    if cov is not None and np.all(np.isfinite(cov[:4, :4])):
        turn = np.array([[c, s], [-s, c]])
        p, v = turn @ cov[:2, :2] @ turn.T, turn @ cov[2:4, 2:4] @ turn.T
        rec["500"] = {
            "APC": {k: min(math.sqrt(max(p[j, j], 0)), 32767.5) for j, k in enumerate("XY")},
            "ATV": {k: min(math.sqrt(max(v[j, j], 0)), 63.75) for j, k in enumerate("XY")},
        }
    return rec


def _blocks(category, records, max_bytes):
    """Pack records into data blocks no longer than ``max_bytes`` (so each fits in one network packet)."""
    out, cur, size = [], [], 3
    for r in records:
        n = len(encode_block(category, [r])) - 3
        if cur and size + n > max_bytes:
            out.append(encode_block(category, cur))
            cur, size = [], 3
        cur.append(r)
        size += n
    return out + ([encode_block(category, cur)] if cur else [])


def detections_to_asterix(detections, t: float, *, max_bytes=1400, **options) -> list[bytes]:
    """Detections of one frame -> category 048 data blocks, each ready to send as one UDP packet.
    Options as in :func:`detection_record`. Detections without range or azimuth are left out."""
    ok = [d for d in detections if math.isfinite(d.range) and math.isfinite(d.angle_deg)]
    return _blocks(48, [detection_record(d, t, **options) for d in ok], max_bytes)


def tracks_to_asterix(tracks, t: float, *, max_bytes=1400, include_tentative=False, **options) -> list[bytes]:
    """Tracks at one time -> category 062 data blocks. Options as in :func:`track_record`. Tracks without a
    position are left out, and so are unconfirmed ones unless ``include_tentative``."""
    out = []
    for tr in tracks:
        f = _track_fields(tr)
        if math.isfinite(f[1]) and math.isfinite(f[2]) and (f[6] or include_tentative):
            out.append(track_record(tr, t, **options))
    return _blocks(62, out, max_bytes)


def write_asterix(path, frames, *, include_tentative=False, **options) -> int:
    """Write frames to a file of ASTERIX data blocks; returns the number of records written.

    ``frames``: :class:`~radarbench.devices.Frame` objects (detections and/or tracks) or ``(t, items)`` pairs,
    where the items are detections, tracks, or a :class:`~radarbench.pipeline.FrameResult`. Options: ``sac``,
    ``sic`` (the sender's two identity numbers), ``boresight_deg``, ``simulated``, and for detections
    ``radar_height`` and ``doppler_sign``.
    """
    only48 = {k: options.pop(k) for k in ("radar_height", "doppler_sign") if k in options}
    n = 0
    with Path(path).open("wb") as fh:
        for f in frames:
            if isinstance(f, Frame):
                t, dets, trks = f.t, f.detections or [], f.tracks or []
            else:
                t, items = f
                items = list(getattr(items, "detections", items))
                dets = [x for x in items if isinstance(x, Detection)]
                trks = [x for x in items if not isinstance(x, Detection)]
            for b in detections_to_asterix(dets, t, **options, **only48) + tracks_to_asterix(
                trks, t, include_tentative=include_tentative, **options
            ):
                fh.write(b)
                n += len(decode_block(b)[1])
    return n


# ---------------------------------------------------------------------------
# ASTERIX -> RadarBench frames
# ---------------------------------------------------------------------------
@register_device
class Asterix(Adapter):
    """ASTERIX category 048 (detections) and 062 (tracks) -> frames. See :meth:`open` for the options."""

    name = "asterix"
    description = "ASTERIX category 048 detections and 062 tracks (plain file or pcap capture)"
    kind = "points"
    file_patterns = ("*.ast", "*.asterix", "*.pcap")
    vendor_docs = (
        "https://www.eurocontrol.int/publication/cat048-eurocontrol-specification-surveillance-data-exchange-asterix-part4",
        "https://www.eurocontrol.int/publication/cat062-eurocontrol-specification-surveillance-data-exchange-asterix-part-9-category-062",
    )
    hardware_verified = False
    tested_on = (
        "Real recording of five Spanish air traffic radars: for 114 aircraft the range rate read from the file agrees "
        "with the aircraft's own reported speed (median error 2.1 m/s, sign right in 104 of 105 clear cases). All fields of "
        "130 other real records read as in two independent decoders. The Doppler item (I048/120) has been tested "
        "on made-up messages only: no public recording with it was found."
    )

    def matches(self, path) -> bool:
        if not super().matches(path) or not Path(path).is_file():
            return False
        try:  # a pcap can hold anything: claim it only if its first packet is ASTERIX
            return next(iter_blocks(Path(path).read_bytes()))[0] in _CATEGORIES or not str(path).endswith(".pcap")
        except (AsterixError, StopIteration, struct.error):
            return False

    def open(
        self,
        path,
        *,
        frame_period: float | None = None,
        boresight_deg: float = 0.0,
        radar_height: float | None = None,
        doppler_sign: int = 1,
        **_,
    ) -> Iterator[Frame]:
        """Read a recording and yield its frames in file order.

        Parameters
        ----------
        frame_period : float, optional
            Seconds of data per frame. Set it to the turn time of a rotating radar (4 to 12 s, usually). Default:
            records with the same time stamp make one frame, which suits a radar that does not turn.
        boresight_deg : float
            Which way the radar points, in degrees clockwise from north; angles come out relative to it.
        radar_height : float, optional
            Height of the radar above sea level, m. With it, a reported target height becomes an elevation angle.
        doppler_sign : {+1, -1}
            +1 when the file's speeds are positive for targets moving away (the standard's recommendation).

        Each detection's ``range_std`` and ``velocity_std`` hold the rounding error of the format alone (2.1 m and
        0.29 m/s), so a tracker does not trust the numbers more than they allow. The radar's own error comes on
        top and is not in the file: raise them when you know it.

        Each source and category gets its own frames. ``meta["records"]`` holds everything that was in the
        records, item by item. ``snr_db`` is NaN, or the echo strength in dBm when the radar sends one
        (``meta["snr_db_is"]`` says which). Damaged blocks and other categories are skipped with a warning.
        """
        if doppler_sign not in (-1, 1):
            raise ValueError(f"doppler_sign must be +1 or -1, got {doppler_sign!r}")
        groups: dict[tuple, list] = {}  # (category, source) -> [frame start, records with times]
        clocks: dict[tuple, float] = {}
        skipped: dict[str, int] = {}
        number = 0

        def make(key, recs):
            nonlocal number
            number += 1
            build = _points_frame if key[0] == 48 else _tracks_frame
            return build(recs, key, number - 1, boresight_deg, radar_height, doppler_sign)

        for block in iter_blocks(Path(path).read_bytes()):
            try:
                cat, records = decode_block(block)
            except AsterixError as e:
                why = str(e)
                skipped[why] = skipped.get(why, 0) + 1
                continue
            for rec in records:
                src = rec.get("010", {})
                key = (cat, src.get("SAC"), src.get("SIC"))
                t = rec.get("140" if cat == 48 else "070", {}).get("value")
                last = clocks.get(key)
                if t is None:
                    t = last if last is not None else 0.0
                elif last is not None:  # the clock restarts at midnight
                    t += DAY * round((last - t) / DAY)
                clocks[key] = t
                g = groups.get(key)
                if g and (abs(t - g[0]) >= frame_period if frame_period else t != g[0]):
                    yield make(key, g[1])
                    g = None
                if not g:
                    g = groups[key] = [t, []]
                g[1].append((t, rec))
        for key, g in groups.items():
            yield make(key, g[1])
        for why, n in skipped.items():
            warnings.warn(f"skipped {n} ASTERIX data block(s): {why}", stacklevel=2)


def _meta(recs, key, number, **extra):
    return {
        "frame_number": number,
        "device_convention": "azimuth clockwise from north; speed + = moving away unless the radar's documents differ",
        "category": key[0],
        "sac": key[1],
        "sic": key[2],
        "records": [r for _, r in recs],
        **extra,
    }


def _points_frame(recs, key, number, boresight, height, sign):
    dets, times, dbm = [], [], False
    for t, r in recs:
        if "040" not in r or r.get("020", {}).get("TYP") == 0:  # TYP 0: nothing seen, position only predicted
            continue
        rho = r["040"]["RHO"] * NM
        speed = r.get("120", {}).get("CAL")
        v = sign * speed["CAL"] if speed and not speed["D"] else math.nan  # D = "doubtful"
        el = 0.0
        if height is not None and "110" in r and rho > 0:
            el = math.degrees(math.asin(max(-1.0, min(1.0, (r["110"]["3DH"] * FT - height) / rho))))
        amp = r.get("130", {}).get("PAM", {}).get("PAM")
        dbm |= amp is not None
        dets.append(
            Detection(
                range=rho,
                velocity=float(v),
                angle_deg=_wrap(r["040"]["THETA"] - boresight),
                snr_db=math.nan if amp is None else float(amp),
                power=math.nan,
                range_bin=-1,
                doppler_bin=-1,
                elevation_deg=el,
                range_std=_STD_48[0],
                velocity_std=_STD_48[1] if math.isfinite(v) else None,
            )
        )
        times.append(t)
    cloud = PointCloud.from_detections(dets, recs[0][0], number)
    cloud.time = np.array(times, float)
    what = "echo strength at the radar, dBm" if dbm else "none (NaN)"
    return Frame(t=recs[0][0], points=cloud, detections=dets, meta=_meta(recs, key, number, snr_db_is=what))


def _tracks_frame(recs, key, number, boresight, height, sign):
    c, s = math.cos(math.radians(boresight)), math.sin(math.radians(boresight))
    out = []
    for t, r in recs:
        if "100" not in r:  # some centres send only latitude and longitude: see meta["records"]
            continue
        x, y = r["100"]["X"], r["100"]["Y"]
        v = r.get("185", {"VX": math.nan, "VY": math.nan})
        st = r.get("080", {})
        out.append(
            {
                "id": r.get("040", {}).get("value"),
                "x": c * x - s * y,
                "y": s * x + c * y,
                "z": math.nan,
                "vx": c * v["VX"] - s * v["VY"],
                "vy": s * v["VX"] + c * v["VY"],
                "vz": math.nan,
                "t": t,
                "confirmed": not st.get("CNF", 0),
                "ended": bool(st.get("TSE", 0)),
            }
        )
    return Frame(t=recs[0][0], tracks=out, meta=_meta(recs, key, number))
