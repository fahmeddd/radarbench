"""ASTERIX reader and writer (radarbench.devices.asterix).

The hex messages below were written by hand-picked values and read by two independent open-source decoders
(asterix_decoder 0.7.11 and libasterix 0.40.0), which gave the values asserted here. When libasterix is
installed, random messages are compared with it field by field as well.
"""

from __future__ import annotations

import collections
import math
import os
import random
import struct
from pathlib import Path

import numpy as np
import pytest

import radarbench as rb
from radarbench.detection import Detection
from radarbench.devices import Frame, get_device, open_recording
from radarbench.devices import asterix as A


def det(r, v, az, el=0.0):
    return Detection(r, v, az, 15.0, 1.0, 0, 0, elevation_deg=el)


# one plot: SAC 25, SIC 201, 12:00:00.5, primary radar, 10 NM, 90 degrees, -20 m/s
PLOT = "30 0013 f10104 19c9 546040 20 0a00 4000 80 03ec"
# one track: SAC 25, SIC 100, 12:00:00.5, x = 1000 m, y = -250.5 m, vx = -12.25, vy = 30 m/s, number 77, confirmed
TRACK = "3e 0017 970c 1964 546040 0007d0 fffe0b ffcf 0078 004d 80"


def test_known_messages_read_exactly():
    cat, (r,) = A.decode_block(bytes.fromhex(PLOT))
    assert cat == 48
    assert r["010"] == {"SAC": 25, "SIC": 201}
    assert r["140"]["value"] == 43200.5
    assert (r["040"]["RHO"], r["040"]["THETA"], r["020"]["TYP"]) == (10.0, 90.0, 1)
    assert r["120"]["CAL"] == {"D": 0, "CAL": -20}
    cat, (r,) = A.decode_block(bytes.fromhex(TRACK))
    assert cat == 62
    assert r["100"] == {"X": 1000.0, "Y": -250.5}
    assert r["185"] == {"VX": -12.25, "VY": 30.0}
    assert r["040"]["value"] == 77 and r["080"]["CNF"] == 0 and r["070"]["value"] == 43200.5


def test_known_messages_written_exactly():
    d = det(10 * 1852.0, -20.0, 90.0)
    assert A.detections_to_asterix([d], 43200.5, sac=25, sic=201) == [bytes.fromhex(PLOT)]
    t = {"id": 77, "x": 1000.0, "y": -250.5, "vx": -12.25, "vy": 30.0}
    assert A.tracks_to_asterix([t], 43200.5, sac=25, sic=100) == [bytes.fromhex(TRACK)]


def test_detections_round_trip_range_and_velocity(tmp_path):
    rng = np.random.default_rng(0)
    frames = [
        (
            i * 0.25,
            [
                det(r, v, a)
                for r, v, a in zip(rng.uniform(100, 4e5, 40), rng.uniform(-300, 300, 40), rng.uniform(-180, 180, 40))
            ],
        )
        for i in range(5)
    ]
    p = tmp_path / "a.ast"
    for boresight in (0.0, 137.0):
        assert A.write_asterix(p, frames, boresight_deg=boresight) == 200
        got = list(open_recording(p, boresight_deg=boresight))
        assert [f.t for f in got] == [t for t, _ in frames]
        for (_, want), f in zip(frames, got):
            for w, g in zip(want, f.detections):
                assert abs(w.range - g.range) <= A.RANGE_STEP_48 / 2 + 1e-6
                assert abs(w.velocity - g.velocity) <= 0.5  # + stays moving away
                assert abs((w.angle_deg - g.angle_deg + 180) % 360 - 180) <= 0.003
            assert np.allclose(f.points.range, [g.range for g in f.detections])


def test_doppler_sign_option_and_doubtful_speed(tmp_path):
    p = tmp_path / "a.ast"
    A.write_asterix(p, [(0.0, [det(5000, 12.0, 0)])], doppler_sign=-1)
    assert next(open_recording(p)).detections[0].velocity == -12.0
    assert next(open_recording(p, doppler_sign=-1)).detections[0].velocity == 12.0
    p.write_bytes(A.encode_block(48, [{"010": {}, "040": {"RHO": 1, "THETA": 0}, "120": {"CAL": {"D": 1, "CAL": 9}}}]))
    assert math.isnan(next(open_recording(p)).detections[0].velocity)


def test_elevation_through_height(tmp_path):
    p = tmp_path / "a.ast"
    A.write_asterix(p, [(0.0, [det(8000, 0.0, 10, el=12.0)])], radar_height=150.0)
    assert next(open_recording(p, radar_height=150.0)).detections[0].elevation_deg == pytest.approx(12.0, abs=0.05)
    assert next(open_recording(p)).detections[0].elevation_deg == 0.0


def test_a_moving_target_survives_the_trip_into_the_tracker(tmp_path):
    """20 m/s away, 5 m/s sideways: write as detections, read, track; then write the tracks, read them."""
    dt, frames = 0.5, []
    for k in range(40):
        x, y = 200 + 5 * k * dt, 3000 + 20 * k * dt
        r = math.hypot(x, y)
        frames.append((100 + k * dt, [det(r, (5 * x + 20 * y) / r, math.degrees(math.atan2(x, y)))]))
    p, q = tmp_path / "plots.ast", tmp_path / "tracks.ast"
    A.write_asterix(p, frames)
    tracker, out = rb.Tracker(), []
    for f in open_recording(p):
        out.append(Frame(t=f.t, tracks=list(tracker.update(f.detections, t=f.t))))
    assert A.write_asterix(q, out, boresight_deg=60.0) > 10
    last = list(open_recording(q, boresight_deg=60.0))[-1].tracks
    assert len(last) == 1 and last[0]["confirmed"]
    x, y = 200 + 5 * 39 * dt, 3000 + 20 * 39 * dt
    assert math.hypot(last[0]["x"] - x, last[0]["y"] - y) < 15
    assert last[0]["vy"] == pytest.approx(20, abs=1.5)
    assert last[0]["vx"] == pytest.approx(5, abs=3)


def test_time_wraps_at_midnight_and_frames_group_by_period(tmp_path):
    p = tmp_path / "a.ast"
    A.write_asterix(p, [(86399.0 + 0.5 * k, [det(1000, 0, 0)]) for k in range(6)])
    assert [f.t for f in open_recording(p)] == [86399.0 + 0.5 * k for k in range(6)]
    assert [len(f.detections) for f in open_recording(p, frame_period=1.0)] == [2, 2, 2]


def test_blocks_fit_a_network_packet_and_long_ids_stay_exact():
    blocks = A.detections_to_asterix([det(1000 + k, 1, 0) for k in range(500)], 0.0)
    assert max(map(len, blocks)) <= 1400 and sum(len(A.decode_block(b)[1]) for b in blocks) == 500
    rec = {"250": [{"MBDATA": 0xC078003144000F, "BDS1": 4, "BDS2": 0}]}
    assert A.decode_block(A.encode_block(48, [rec]))[1] == [rec]


def _pcap(payloads, vlan=False):
    out = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    for data in payloads:
        udp = struct.pack(">HHHH", 1, 2, 8 + len(data), 0) + data
        ip = struct.pack(">BBHHHBBH8s", 0x45, 0, 20 + len(udp), 0, 0, 1, 17, 0, b"\1" * 8) + udp
        pkt = b"\2" * 12 + (b"\x81\x00\x00\x05" if vlan else b"") + b"\x08\x00" + ip + b"\0" * 4  # Ethernet padding
        out += struct.pack("<IIII", 0, 0, len(pkt), len(pkt)) + pkt
    return out


@pytest.mark.parametrize("vlan", [False, True])
def test_pcap_capture_and_other_categories(tmp_path, vlan):
    p = tmp_path / "a.pcap"
    other = bytes.fromhex("22 0007 c0 0102 01")  # category 34 is skipped, and said so
    p.write_bytes(_pcap([bytes.fromhex(PLOT), other, bytes.fromhex(TRACK)], vlan))
    assert get_device("asterix").matches(p)
    with pytest.warns(UserWarning, match="category 34"):
        frames = list(open_recording(p))
    assert frames[0].detections[0].range == 18520.0 and frames[1].tracks[0]["id"] == 77
    (tmp_path / "b.pcap").write_bytes(_pcap([b"hello world"]))
    assert not get_device("asterix").matches(tmp_path / "b.pcap")


def test_values_that_do_not_fit_are_refused():
    with pytest.raises(A.AsterixError, match="RHO"):
        A.detections_to_asterix([det(500e3, 0, 0)], 0.0)
    with pytest.raises(A.AsterixError, match="CAL"):
        A.detections_to_asterix([det(1e3, 600, 0)], 0.0)
    with pytest.raises(A.AsterixError):
        A.tracks_to_asterix([{"id": 70000, "x": 0.0, "y": 0.0}], 0.0)


def test_damaged_bytes_never_crash_or_hang():
    rng = random.Random(3)
    good = [bytes.fromhex(PLOT), bytes.fromhex(TRACK)]
    for _ in range(5000):
        b = bytearray(rng.choice(good))
        for _ in range(rng.randint(1, 4)):
            b[rng.randrange(len(b))] = rng.randrange(256)
        try:
            for x in A.iter_blocks(bytes(b)):
                A.decode_block(x)
        except A.AsterixError:
            pass


# ---------------------------------------------------------------------------
# field by field against libasterix (MIT), when it is installed
# ---------------------------------------------------------------------------
def _random_item(o, rng):
    def value(p):
        n = {"a": 8, "i": 6}.get(p.kind)
        return "".join(rng.choice("ABCXYZ0189") for _ in range(p.bits // n)) if n else p.decode(rng.getrandbits(p.bits))

    def group(g):
        return {p.name: value(p) for p in g.parts if not isinstance(p, int)}

    if isinstance(o, A._Group):
        return group(o)
    if isinstance(o, A._Extended):
        return {k: v for g in o.groups[: rng.randint(1, len(o.groups))] for k, v in group(g).items()}
    if isinstance(o, (A._Counted, A._Chained)):
        return [group(o.group) for _ in range(rng.randint(1, 3))]
    if isinstance(o, A._Explicit):
        return rng.randbytes(rng.randint(0, 9))
    return {k: _random_item(v, rng) for k, v in o.items.items() if rng.random() < 0.5} or _random_item(o, rng)


def test_random_messages_agree_with_libasterix():
    gen = pytest.importorskip("asterix.generated")
    base = pytest.importorskip("asterix.base")
    editions = {48: gen.Cat_048_1_32, 62: gen.Cat_062_1_21}
    rng = random.Random(1)
    compared = 0
    for _ in range(300):
        cat = rng.choice((48, 62))
        uap, items = A._CATEGORIES[cat]
        rec = {n: _random_item(items[n], rng) for n in uap if n and rng.random() < 0.3} or {"010": {}}
        block = A.encode_block(cat, [rec])
        assert A.encode_block(cat, A.decode_block(block)[1]) == block
        (raw,) = base.RawDatablock.parse(base.Bits.from_bytes(block))
        (theirs,) = editions[cat].cv_uap.parse(raw.get_raw_records())
        for name, v in rec.items():
            assert theirs.get_item(name).unparse().to_bytes() == items[name].write(v), (cat, name)
            compared += 1
        for name, field, unit in (
            (("040", "RHO", "NM"), ("200", "GSP", "NM/s")) if cat == 48 else (("185", "VX", "m/s"),)
        ):
            if name in rec:
                q = theirs.get_item(name).variation.get_item(field).variation.content.as_quantity(unit)
                assert q == pytest.approx(rec[name][field])
    assert compared > 1000


def test_studio_opens_plots_and_tracks(tmp_path):
    """Studio's engine reads both kinds of file: its tracker follows the plots, and the file's tracks are kept."""
    from radarbench.studio import core

    p, q = tmp_path / "plots.ast", tmp_path / "tracks.ast"
    A.write_asterix(p, [(float(k), [det(3000 + 20 * k, 20.0, 5.0)]) for k in range(15)])
    A.write_asterix(q, [(float(k), [{"id": 4, "x": 0.0, "y": 900.0 - k, "vx": 0.0, "vy": -1.0}]) for k in range(3)])
    seen, spec = [], core.ChainSpec()
    core.run_map_compare(core.make_device_source(p), spec, spec, progress=lambda *a: seen.append(a[2][0]))
    assert [len(f.detections) for f in seen] == [1] * 15
    tracks = [f.extras["tracks"] for f in seen]
    assert len(tracks[-1]) == 1
    seen.clear()
    core.run_map_compare(core.make_device_source(q), spec, spec, progress=lambda *a: seen.append(a[2][0]))
    assert [f.extras["device_tracks"][0]["id"] for f in seen] == [4, 4, 4]


# ---------------------------------------------------------------------------
# a real recording: five Spanish air traffic radars, 6.5 s
# ---------------------------------------------------------------------------
def _own_speed(record):
    """(ground speed m/s, track deg) that the aircraft itself sent (Mode S register 5,0), or None."""
    for m in record.get("250", []):
        if (m["BDS1"], m["BDS2"]) == (5, 0):

            def bits(a, z, v=m["MBDATA"]):
                return v >> (56 - z) & ((1 << (z - a + 1)) - 1)

            if bits(12, 12) and bits(24, 24):
                return bits(25, 34) * 2 * 1852 / 3600, (bits(14, 23) * 90 / 512 - 180 * bits(13, 13)) % 360
    return None


@pytest.mark.realdata
def test_real_recording_agrees_with_what_each_aircraft_says_about_itself(tmp_path):
    """Range rate from two looks (range, height, azimuth read by this module) against the aircraft's own ground
    speed and track, which reached the radar as data and not as a measurement.

    File: bin/datos/068test_rrd3.gps of https://github.com/ifsnop/reader_network, in $RADARBENCH_DATA_DIR/asterix.
    """
    src = Path(os.environ.get("RADARBENCH_DATA_DIR", "/nonexistent")) / "asterix" / "068test_rrd3.gps"
    if not src.exists():
        pytest.skip(f"needs {src.name} under RADARBENCH_DATA_DIR/asterix")
    raw, plain, i = src.read_bytes(), b"", 2200  # this recorder adds a 2200-byte header and 10 bytes per block
    while i + 3 <= len(raw) and i + (n := struct.unpack(">H", raw[i + 1 : i + 3])[0]) <= len(raw):
        plain += raw[i : i + n]
        i += n + 10
    p = tmp_path / "real.ast"
    p.write_bytes(plain)
    seen = collections.defaultdict(list)
    with pytest.warns(UserWarning, match="not supported"):
        for f in open_recording(p):
            recs = [r for r in f.meta["records"] if "040" in r and r["020"]["TYP"]]
            assert len(recs) == len(f.detections)
            for r, d, t in zip(recs, f.detections, f.points.time):
                if "220" in r and "090" in r:
                    seen[f.meta["sic"], r["220"]["value"]].append((t, d, r["090"]["FL"] * 100 * A.FT, _own_speed(r)))
    err, truth = [], []
    for looks in seen.values():
        own = [o for *_, o in looks if o]
        if len(looks) < 2 or not own or looks[-1][0] - looks[0][0] < 2:
            continue
        ground = [math.sqrt(max(d.range**2 - h**2, 0)) for _, d, h, _ in looks]
        rate = (ground[-1] - ground[0]) / (looks[-1][0] - looks[0][0])
        az = math.radians(looks[0][1].angle_deg)
        truth.append(own[0][0] * math.cos(math.radians(own[0][1]) - az))
        err.append(rate - truth[-1])
    err, truth = np.array(err), np.array(truth)
    fast = np.abs(truth) > 20
    assert len(err) >= 100
    assert np.median(np.abs(err)) < 3.0  # m/s; 2.1 when this was written
    assert np.mean(np.sign(err + truth)[fast] == np.sign(truth)[fast]) > 0.97  # moving away reads positive
