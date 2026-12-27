"""Independent acceptance tests for device adapters (owner: compat-reviewer).

Every test vector here is built from the *official* format documentation,
not from the adapters' own encoders, then decoded through the public adapter
API (``radarbench.devices.open_recording`` / ``get_device``). Each section names
the document it was built from. Sections skip while an adapter does not exist.
"""

from __future__ import annotations

import importlib
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import radarbench as orad
from radarbench import devices as D

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def adapter_in(module: str, kind: str | None = None, name_hint: str = ""):
    """The registered adapter(s) defined in ``radarbench.devices.<module>`` (skip if none)."""
    try:
        importlib.import_module(f"radarbench.devices.{module}")
    except ModuleNotFoundError:
        pytest.skip(f"radarbench.devices.{module} not written yet")
    D.list_devices()
    found = [a for a in D._REGISTRY.values() if type(a).__module__ == f"radarbench.devices.{module}"
             and (kind is None or a.kind == kind) and name_hint in a.name]
    if not found:
        pytest.skip(f"no adapter registered in {module} (kind={kind}, hint={name_hint!r})")
    return found[0]


def adapters_in(module: str):
    try:
        importlib.import_module(f"radarbench.devices.{module}")
    except ModuleNotFoundError:
        return []
    D.list_devices()
    return [a for a in D._REGISTRY.values() if type(a).__module__ == f"radarbench.devices.{module}"]


def check_pipeline(wf, raw, r_true, v_true, r_tol=None, v_tol=None):
    """Run RadarPipeline on ``raw`` and check the strongest detection's range AND velocity."""
    res = orad.RadarPipeline(wf).process(raw)
    assert res.detections, "no detection"
    d = max(res.detections, key=lambda d: d.snr_db)
    r_tol = r_tol if r_tol is not None else 1.0 * wf.range_resolution
    v_tol = v_tol if v_tol is not None else 1.0 * wf.velocity_resolution
    if math.isfinite(r_true):
        assert abs(d.range - r_true) <= r_tol, (d.range, r_true)
    assert abs(d.velocity - v_true) <= v_tol, (d.velocity, v_true)
    return d


MODULES = ("ti_mmwave", "acconeer", "infineon", "omnipresense", "sigmf", "adi_phaser", "cw_audio",
           "native", "ros", "datasets_auto")


# ---------------------------------------------------------------------------
# cross-cutting: contract items 5, 6, 7 for every adapter that exists
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module", MODULES)
def test_contract_metadata(module):
    ads = adapters_in(module)
    if not ads:
        pytest.skip(f"{module} not written yet")
    for a in ads:
        assert a.hardware_verified is (a.name == "ti-dca1000"), a.name
        assert a.vendor_docs, f"{a.name}: vendor_docs empty"
        assert a.kind in D.KINDS
        doc = (type(a).__doc__ or "") + (importlib.import_module(type(a).__module__).__doc__ or "")
        assert "hardware" in doc.lower(), f"{a.name}: docstring must say what to check on real hardware"


_TERMS_FILE = Path(__file__).resolve().parents[1] / ".team" / "separation_terms.txt"


def _separation_terms():
    """Terms the project must not mention, kept outside the repo (.team/ is gitignored).

    One term per line, ``#`` starts a comment, matched case-insensitively. The file is
    absent in CI and in public clones, so the test skips there.
    """
    if not _TERMS_FILE.is_file():
        pytest.skip("separation terms file not present (expected outside the private workspace)")
    terms = []
    for line in _TERMS_FILE.read_text(encoding="utf-8").splitlines():
        t = line.split("#", 1)[0].strip().lower()
        if t:
            terms.append(t)
    return terms


@pytest.mark.parametrize("module", MODULES)
def test_contract_no_separated_references(module):
    """Contract item 7: no adapter source mentions any separated term."""
    if not adapters_in(module):
        pytest.skip(f"{module} not written yet")
    terms = _separation_terms()
    low = open(importlib.import_module(f"radarbench.devices.{module}").__file__, encoding="utf-8").read().lower()
    hits = [i for i, t in enumerate(terms) if t in low]
    assert not hits, f"{module}: contains separated term(s) at line index {hits} of the terms file"


@pytest.mark.parametrize("module", MODULES)
def test_open_has_doppler_sign_option(module):
    """Contract v2: adapters whose velocity sign is not provable accept doppler_sign (native exempt)."""
    if module == "native":
        pytest.skip("own format, sign is the radarbench convention by definition")
    ads = adapters_in(module)
    if not ads:
        pytest.skip(f"{module} not written yet")
    import inspect
    for a in ads:
        if a.kind in ("raw", "rd", "points", "tracks", "speed"):
            sig = inspect.signature(type(a).open)
            has = "doppler_sign" in sig.parameters
            src = inspect.getsource(type(a))
            assert has or "doppler_sign" in src, f"{a.name}: no doppler_sign option"


def test_import_without_optional_deps():
    """`import radarbench` and device discovery work when h5py / serial / rosbags are absent."""
    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('h5py','serial','rosbags','rosbag','rclpy','scipy','sounddevice',"
        "'adi','iio','mcap','pandas','acconeer','ifxradarsdk'):\n"
        "            raise ImportError('blocked ' + name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import radarbench, radarbench.devices as D\n"
        "names = [n for n, k, d in D.list_devices()]\n"
        "print('OK', len(names))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.startswith("OK")


# ---------------------------------------------------------------------------
# native (.orad.npz): round trips must be exact, files must never run code
# ---------------------------------------------------------------------------


def _wfs():
    f = orad.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                  n_samples=256, n_chirps=64, n_rx=4)
    return [
        f,
        orad.TDMMIMO(base=f, n_tx=2),
        orad.Pulsed(fc=3e9, pulse=orad.PhaseCodedPulse(code=tuple(orad.barker(13)), chip_width=0.1e-6),
                    pri=40e-6, n_pulses=32, sample_rate=20e6),
        orad.Pulsed(fc=3e9, pulse=orad.LFMPulse(width=2e-6, bandwidth_hz=10e6), pri=40e-6, n_pulses=32,
                    sample_rate=20e6, n_rx=2),
        orad.CWDoppler(24e9, 20e3, 1024, complex_adc=False),
    ]


@pytest.mark.parametrize("i", range(5))
def test_native_waveform_roundtrip_and_pipeline(tmp_path, i):
    nat = pytest.importorskip("radarbench.devices.native")
    wf = _wfs()[i]
    tg = [orad.Target(range=min(30.0, 0.4 * wf.max_range) if wf.measures_range else 10.0, velocity=-3.0,
                      snr_db=15)]
    scene = list(orad.simulate_scene(wf, tg, 2, wf.dwell_time * 1.5, rng=1))
    p = nat.save_simulation(tmp_path / "x.orad.npz", wf, scene)
    frames = list(D.open_recording(p))  # pattern must resolve uniquely
    assert len(frames) == 2
    assert frames[0].waveform == wf
    np.testing.assert_array_equal(frames[1].raw, scene[1][1])
    a = orad.RadarPipeline(wf).process(scene[0][1])
    b = orad.RadarPipeline(frames[0].waveform).process(frames[0].raw)
    assert repr([(d.range, d.velocity) for d in a.detections]) == repr([(d.range, d.velocity) for d in b.detections])
    tr = frames[0].meta["truth"][0]
    assert tr.velocity == scene[0][2][0].velocity and tr.range == scene[0][2][0].range


def test_native_points_tracks_meta_exact(tmp_path):
    nat = pytest.importorskip("radarbench.devices.native")
    pc = orad.PointCloud(x=np.array([1.5, -2.0]), y=np.array([10.0, 0.1]), z=np.array([0.0, 1e-300]),
                         range=np.array([10.1, 2.0]), velocity=np.array([-1.0, np.nan]),
                         azimuth_deg=np.array([8.5, -87.0]), elevation_deg=np.zeros(2),
                         snr_db=np.array([12.0, 3.0]), frame=np.array([7, 7]), time=np.array([0.1, 0.1]))
    tracks = [{"id": 3, "x": 0.1 + 0.2, "y": 5.0, "z": 0.0, "vx": 0.0, "vy": -1.0, "vz": 0.0,
               "cov": np.eye(3)}]
    meta = {"frame_number": 7, "device_convention": "native", "temps": np.array([40, 41], dtype=np.int16)}
    p = nat.write_recording(tmp_path / "p.orad.npz", [D.Frame(t=0.1, points=pc, tracks=tracks, meta=meta)])
    fr = next(iter(D.open_recording(p, device="radarbench")))
    for f in orad.PointCloud.FIELDS:
        np.testing.assert_array_equal(getattr(fr.points, f), getattr(pc, f))
    assert fr.tracks[0]["x"] == 0.1 + 0.2
    np.testing.assert_array_equal(fr.tracks[0]["cov"], np.eye(3))
    assert fr.meta["temps"].dtype == np.int16


def test_native_rejects_hostile_or_broken_files(tmp_path):
    nat = pytest.importorskip("radarbench.devices.native")
    # 1) pickled object array must never be loaded
    bad = tmp_path / "evil.orad.npz"
    np.savez(bad, __radarbench__=np.frombuffer(b'{"format":"radarbench-recording","version":1,"waveforms":[],'
                                            b'"frames":[{"t":0,"raw":{"__ndarray__":"obj"}}]}', np.uint8),
             obj=np.array([object()], dtype=object))
    with pytest.raises(Exception) as ei:
        list(D.open_recording(bad, device="radarbench"))
    assert "pickle" in str(ei.value).lower() or isinstance(ei.value, ValueError)
    # 2) class name outside the allow-list must be refused
    hdr = {"format": "radarbench-recording", "version": 1,
           "waveforms": [{"class": "Popen", "fields": {"args": "true"}}], "frames": []}
    np.savez(tmp_path / "c.orad.npz", __radarbench__=np.frombuffer(json.dumps(hdr).encode(), np.uint8))
    with pytest.raises(ValueError):
        list(D.open_recording(tmp_path / "c.orad.npz", device="radarbench"))
    # 3) newer version: clear message
    hdr = {"format": "radarbench-recording", "version": 99, "waveforms": [], "frames": []}
    np.savez(tmp_path / "v.orad.npz", __radarbench__=np.frombuffer(json.dumps(hdr).encode(), np.uint8))
    with pytest.raises(ValueError, match="version"):
        list(D.open_recording(tmp_path / "v.orad.npz", device="radarbench"))
    # 4) truncated zip / not a zip
    good = nat.write_recording(tmp_path / "g.orad.npz", [D.Frame(t=0, raw=np.ones((1, 2, 3)))])
    data = good.read_bytes()
    (tmp_path / "t.orad.npz").write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError):
        list(D.open_recording(tmp_path / "t.orad.npz", device="radarbench"))


# ---------------------------------------------------------------------------
# TI mmWave: independent encoders built from TI docs
#   UART: "Understanding the out-of-box demo UART data" (mmWave industrial toolbox)
#         + mmWave SDK 3.x doxygen DPIF_PointCloudCartesian / DPIF_PointCloudSideInfo
#         (side info snr/noise are int16 in 0.1 dB steps).
#   Frame header: magic 0x0102 0x0304 0x0506 0x0708 as little-endian uint16
#         (wire bytes 02 01 04 03 06 05 08 07), then 8 x uint32: version,
#         totalPacketLen (incl. header and padding to a multiple of 32), platform,
#         frameNumber, timeCpuCycles, numDetectedObj, numTLVs, subFrameNumber.
#   TLV header: uint32 type, uint32 length (payload only, header NOT included).
#   DCA1000: TI SWRA581 / DCA1000 user guide: xWR16xx/18xx/68xx complex, 2 LVDS
#         lanes, non-interleaved: per chirp, per Rx, int16 words I0 I1 Q0 Q1 I2 I3 Q2 Q3 ...
# ---------------------------------------------------------------------------

TI_MAGIC = struct.pack("<4H", 0x0102, 0x0304, 0x0506, 0x0708)


def ti_tlv(t, payload: bytes) -> bytes:
    return struct.pack("<2I", t, len(payload)) + payload


def ti_packet(frame_number, tlvs, n_obj, platform=0xA6843, version=0x03050004, subframe=0):
    body = b"".join(tlvs)
    total = 40 + len(body)
    total += (-total) % 32
    hdr = TI_MAGIC + struct.pack("<8I", version, total, platform, frame_number, 123456, n_obj, len(tlvs), subframe)
    pkt = hdr + body
    return pkt + b"\x0f" * (total - len(pkt))


def ti_points_packet(frame_number, pts, snr_db, noise_db):
    """pts: (N,4) x,y,z,doppler (TI frame); snr/noise in dB (encoded as int16 0.1 dB)."""
    p1 = b"".join(struct.pack("<4f", *p) for p in pts)
    p7 = b"".join(struct.pack("<2h", int(round(s * 10)), int(round(n * 10))) for s, n in zip(snr_db, noise_db))
    return ti_packet(frame_number, [ti_tlv(1, p1), ti_tlv(7, p7)], len(pts))


TI_CFG_1TX = """% generated from the mmWave SDK 3.x CLI reference
sensorStop
flushCfg
dfeDataOutputMode 1
channelCfg 15 1 0
adcCfg 2 1
adcbufCfg -1 0 1 1 1
lowPower 0 0
profileCfg 0 77 7 6 60 0 0 20 1 256 5000 0 0 30
chirpCfg 0 0 0 0 0 0 0 1
frameCfg 0 0 64 0 100 1 0
guiMonitor -1 1 1 0 0 0 1
sensorStart
"""


def ti_dca_encode(frames_cube) -> bytes:
    """frames: list of complex (n_rx, n_chirps, n_samples) -> DCA1000 2-lane complex bytes."""
    out = []
    for cube in frames_cube:
        n_rx, n_ch, n_s = cube.shape
        for c in range(n_ch):
            for r in range(n_rx):
                s = cube[r, c]
                i = np.round(s.real).astype(np.int16).reshape(-1, 2)
                q = np.round(s.imag).astype(np.int16).reshape(-1, 2)
                out.append(np.concatenate([i, q], axis=1).reshape(-1))
    return np.concatenate(out).astype("<i2").tobytes()


# ---------------------------------------------------------------------------
# ROS 2: CDR bytes hand-packed from the .msg definitions (sensor_msgs/PointCloud2,
# PointField, radar_msgs/RadarReturn (azimuth + anticlockwise per REP-103,
# elevation negative below), RadarScan, RadarTrack) and XCDR1 rules
# (4-byte encapsulation 00 01 = LE / 00 00 = BE; primitives aligned to their size
# from the end of the encapsulation; string = uint32 len incl. NUL), stored in a
# sqlite db3 with the rosbag2_storage_sqlite3 tables, written here (not by the adapter).
# ---------------------------------------------------------------------------


class _Cdr:
    def __init__(self, be=False):
        self.bo = ">" if be else "<"
        self.b = bytearray(b"\x00\x00\x00\x00" if be else b"\x00\x01\x00\x00")

    def p(self, fmt, *v):
        n = struct.calcsize(fmt.lstrip('0123456789')[0])
        self.b += b"\0" * ((-(len(self.b) - 4)) % n)
        self.b += struct.pack(self.bo + fmt, *v)
        return self

    def s(self, txt):
        e = txt.encode() + b"\0"
        self.p("I", len(e))
        self.b += e
        return self

    def raw(self, data):
        self.b += data
        return self


def _ros_header(c, sec, nsec, fid):
    c.p("i", sec).p("I", nsec).s(fid)


def _bag(path, msgs):
    import sqlite3
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL, "
                "serialization_format TEXT NOT NULL, offered_qos_profiles TEXT NOT NULL)")
    con.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER NOT NULL, "
                "timestamp INTEGER NOT NULL, data BLOB NOT NULL)")
    tids = {}
    for topic, typ, ts, data in msgs:
        if topic not in tids:
            tids[topic] = len(tids) + 1
            con.execute("INSERT INTO topics VALUES (?,?,?,?,?)", (tids[topic], topic, typ, "cdr", ""))
        con.execute("INSERT INTO messages(topic_id,timestamp,data) VALUES (?,?,?)", (tids[topic], ts, bytes(data)))
    con.commit()
    con.close()


@pytest.mark.parametrize("be", [False, True])
def test_ros_independent_cdr_vectors(tmp_path, be):
    ad = adapter_in("ros", kind="points")
    bo = ">" if be else "<"
    # PointCloud2: fields x,y,z (f4 @0,4,8), velocity (f4 @16 -> 4 pad bytes), snr (u2 @20); point_step 24
    pts = [(10.0, 2.0, 0.5, -1.25, 300), (5.0, -5.0, 0.0, 2.0, 7)]
    data = b"".join(struct.pack(bo + "3f4xfH2x", *p) for p in pts)
    c = _Cdr(be)
    _ros_header(c, 12, 500_000_000, "radar_link")
    c.p("I", 1).p("I", 2).p("I", 5)
    for name, off, dt in (("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("velocity", 16, 7), ("snr", 20, 4)):
        c.s(name).p("I", off).p("B", dt).p("I", 1)
    c.p("?", be).p("I", 24).p("I", 48).p("I", len(data)).raw(data).p("?", True)
    pc2 = bytes(c.b)
    # RadarScan with one return: 20 m, azimuth +0.1 rad (LEFT), elevation -0.05 (below), doppler 3, amp 11 dB
    c = _Cdr(be)
    _ros_header(c, 13, 0, "radar_link")
    c.p("I", 1).p("5f", 20.0, 0.1, -0.05, 3.0, 11.0)
    scan = bytes(c.b)
    # RadarTracks with one track at ROS (8, 1, 0), velocity (-2, 0.5, 0), size (4.5, 1.8, 1.5)
    c = _Cdr(be)
    _ros_header(c, 14, 0, "radar_link")
    c.p("I", 1).raw(bytes(range(16)))
    for v in ((8.0, 1.0, 0.0), (-2.0, 0.5, 0.0), (0.0, 0.0, 0.0), (4.5, 1.8, 1.5)):
        c.p("3d", *v)
    c.p("H", 2)
    for _ in range(4):
        c.p("6f", *range(6))
    tracks = bytes(c.b)
    _bag(tmp_path / "b.db3", [("/pc", "sensor_msgs/msg/PointCloud2", 1, pc2),
                              ("/scan", "radar_msgs/msg/RadarScan", 2, scan),
                              ("/trk", "radar_msgs/msg/RadarTracks", 3, tracks),
                              ("/other", "std_msgs/msg/String", 4, b"\x00\x01\x00\x00\x02\x00\x00\x00a\x00")])
    frames = list(D.open_recording(tmp_path / "b.db3", device=ad.name))
    assert len(frames) == 3
    p = frames[0].points
    assert frames[0].t == pytest.approx(12.5)
    # REP-103 -> radarbench: x_or = -y_ros, y_or = x_ros
    np.testing.assert_allclose(p.x, [-2.0, 5.0])
    np.testing.assert_allclose(p.y, [10.0, 5.0])
    np.testing.assert_allclose(p.velocity, [-1.25, 2.0])
    np.testing.assert_allclose(p.azimuth_deg, np.degrees(np.arctan2([-2.0, 5.0], [10.0, 5.0])))
    s = frames[1].points
    assert s.azimuth_deg[0] == pytest.approx(-math.degrees(0.1), rel=1e-6)  # left -> negative radarbench azimuth
    assert s.x[0] < 0 and s.z[0] < 0
    assert s.elevation_deg[0] == pytest.approx(math.degrees(-0.05), rel=1e-6)
    assert s.range[0] == pytest.approx(20.0)
    t = frames[2].tracks[0]
    assert (t["x"], t["y"], t["vx"], t["vy"]) == pytest.approx((-1.0, 8.0, -0.5, -2.0))
    flipped = list(D.open_recording(tmp_path / "b.db3", device=ad.name, doppler_sign=-1))
    np.testing.assert_allclose(flipped[0].points.velocity, [1.25, -2.0])


def test_ros_robustness(tmp_path):
    ad = adapter_in("ros", kind="points")
    c = _Cdr()
    _ros_header(c, 1, 0, "r")
    c.p("I", 5)  # claims 5 returns, carries none
    _bag(tmp_path / "t.db3", [("/scan", "radar_msgs/msg/RadarScan", 1, bytes(c.b))])
    with pytest.raises(ValueError):
        list(D.open_recording(tmp_path / "t.db3", device=ad.name))
    (tmp_path / "junk.db3").write_bytes(b"not a database" * 10)
    with pytest.raises(Exception) as ei:
        list(D.open_recording(tmp_path / "junk.db3", device=ad.name))
    assert not isinstance(ei.value, (AttributeError, TypeError, IndexError))


# ---------------------------------------------------------------------------
# SigMF (sigmf.org spec v1.x): complex = I then Q; channels interleaved by sample
# index; core:header_bytes = non-sample bytes before a capture (non-conforming);
# datatype ABNF (r|c)(f32|f64|i32|i16|u32|u16)(_le|_be) | (r|c)(i8|u8).
# A "foreign" recording: no radarbench: fields, waveform and timing passed as kwargs.
# ---------------------------------------------------------------------------


def _fmcw_small(n_rx=2):
    # PRI = 25 us x 4 MS/s = 100 samples exactly, 64 samples kept per chirp
    return orad.FMCW(fc=24e9, bandwidth=200e6, chirp_duration=20e-6, idle_time=5e-6, sample_rate=4e6,
                     n_samples=64, n_chirps=32, n_rx=n_rx)


@pytest.mark.parametrize("be", [False, True])
def test_sigmf_foreign_ci16_two_channels_header_bytes(tmp_path, be):
    ad = adapter_in("sigmf")
    wf = _fmcw_small()
    r_true, v_true = 0.4 * wf.max_range, 0.35 * wf.max_velocity
    tgt = [orad.Target(range=r_true, velocity=v_true, snr_db=25)]
    cube = orad.simulate_frame(wf, tgt, rng=3)  # (2, 32, 64)
    pri, off = 100, 37  # first chirp starts 37 samples into the capture
    n = off + wf.n_chirps * pri + 50
    stream = np.zeros((2, n), complex)
    for m in range(wf.n_chirps):
        stream[:, off + m * pri: off + m * pri + 64] = cube[:, m]
    scale = 1000.0 / np.abs(stream).max()
    fmt = (">" if be else "<") + "h"
    words = []
    for k in range(n):  # sample k: ch0 I, ch0 Q, ch1 I, ch1 Q
        for ch in range(2):
            words += [int(round(stream[ch, k].real * scale)), int(round(stream[ch, k].imag * scale))]
    data = b"HDR!" * 4 + struct.pack(fmt[0] + str(len(words)) + fmt[1], *words)
    meta = {"global": {"core:datatype": "ci16_be" if be else "ci16_le", "core:sample_rate": 4e6,
                       "core:version": "1.0.0", "core:num_channels": 2, "core:dataset": "cap.bin"},
            "captures": [{"core:sample_start": 0, "core:frequency": 24e9, "core:header_bytes": 16}],
            "annotations": []}
    (tmp_path / "cap.sigmf-meta").write_text(json.dumps(meta))
    (tmp_path / "cap.bin").write_bytes(data)
    frames = list(D.open_recording(tmp_path / "cap.sigmf-meta", device=ad.name, waveform=wf, pri_samples=pri,
                                   pulse_offset=off))
    assert len(frames) == 1
    np.testing.assert_allclose(frames[0].raw * 32768 / scale, cube, atol=0.5 / scale * 32768 / 1000 * 2)
    check_pipeline(wf, frames[0].raw, r_true, v_true)
    fl = next(iter(D.open_recording(tmp_path / "cap.sigmf-meta", device=ad.name, waveform=wf, pri_samples=pri,
                                    pulse_offset=off, doppler_sign=-1)))
    check_pipeline(wf, fl.raw, r_true, -v_true)


def test_sigmf_cu8_and_bad_inputs(tmp_path):
    ad = adapter_in("sigmf")
    wf = orad.CWDoppler(10e9, 8000.0, 256)
    v_true = 0.3 * wf.max_velocity
    cube = orad.simulate_frame(wf, [orad.Target(range=10, velocity=v_true, snr_db=20)], rng=0)
    x = cube[0, :, 0]
    x = x / np.abs(x).max() * 100
    b = bytes(np.column_stack([np.round(x.real) + 128, np.round(x.imag) + 128]).astype(np.uint8).reshape(-1))
    meta = {"global": {"core:datatype": "cu8", "core:sample_rate": 8000.0, "core:version": "1.0.0"},
            "captures": [{"core:sample_start": 0}], "annotations": []}
    (tmp_path / "c.sigmf-meta").write_text(json.dumps(meta))
    (tmp_path / "c.sigmf-data").write_bytes(b)
    fr = next(iter(D.open_recording(tmp_path / "c.sigmf-data", device=ad.name, waveform=wf, pri_samples=1)))
    check_pipeline(wf, fr.raw, float("nan"), v_true)
    # no waveform -> clear error; bad datatype -> clear error; truncated data -> no partial frame, no crash
    with pytest.raises(ValueError, match="waveform"):
        list(D.open_recording(tmp_path / "c.sigmf-meta", device=ad.name))
    meta["global"]["core:datatype"] = "ci12_le"
    (tmp_path / "d.sigmf-meta").write_text(json.dumps(meta))
    (tmp_path / "d.sigmf-data").write_bytes(b)
    with pytest.raises(ValueError):
        list(D.open_recording(tmp_path / "d.sigmf-meta", device=ad.name, waveform=wf, pri_samples=1))
    (tmp_path / "c.sigmf-data").write_bytes(b[:301])
    assert list(D.open_recording(tmp_path / "c.sigmf-meta", device=ad.name, waveform=wf, pri_samples=1)) == []


# ---------------------------------------------------------------------------
# Datasets. nuScenes radar .pcd: header as written by nuScenes (devkit
# RadarPointCloud docstring: 18 fields, SIZE 4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1,
# TYPE F F F I I F F F F F I I I I I I I I, DATA binary, 43 bytes/point), sensor
# frame x forward / y left. PCD spec (pointclouds.org): binary_compressed =
# uint32 compressed size, uint32 raw size, LZF(field-major data).
# ---------------------------------------------------------------------------

_NUS_FMT = "<3fbh5f8b"  # x y z dyn_prop id rcs vx vy vx_comp vy_comp + 8 int8 states


def _nus_header(n, data="binary"):
    return ("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
            "FIELDS x y z dyn_prop id rcs vx vy vx_comp vy_comp is_quality_valid ambig_state x_rms y_rms "
            "invalid_state pdh0 vx_rms vy_rms\nSIZE 4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1\n"
            "TYPE F F F I I F F F F F I I I I I I I I\nCOUNT 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1\n"
            f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA {data}\n").encode()


_NUS_PTS = [  # x(fwd) y(left) z dyn id rcs vx vy vxc vyc  qv amb xr yr inv pdh vxr vyr
    (20.0, 0.0, 0.0, 0, 1, 5.0, -4.0, 0.0, 1.0, 0.0, 1, 3, 1, 1, 0, 0, 1, 1),   # ahead, approaching
    (10.0, 10.0, 0.0, 2, 2, -3.0, 0.0, 2.0, 0.0, 0.0, 1, 3, 1, 1, 0, 0, 1, 1),  # front-left, moving left
    (5.0, -5.0, 0.0, 7, 3, 0.0, 1.0, -1.0, 0.0, 0.0, 1, 2, 1, 1, 4, 0, 1, 1),   # filtered by devkit defaults
]


def _check_nus(frames):
    p = frames[0].points
    np.testing.assert_allclose(p.x, [0.0, -10.0, 5.0], atol=1e-6)  # y_left -> -x_radarbench
    np.testing.assert_allclose(p.y, [20.0, 10.0, 5.0])
    # radial = (x vx + y vy)/r in the dataset frame: -4 (approaching), 20/sqrt(200), (5*1+(-5)(-1))/sqrt(50)
    np.testing.assert_allclose(p.velocity, [-4.0, 20 / math.sqrt(200), 10 / math.sqrt(50)], rtol=1e-6)
    assert p.azimuth_deg[1] == pytest.approx(-45.0)


def test_nuscenes_binary_pcd(tmp_path):
    ad = adapter_in("datasets_auto", name_hint="nuscenes")
    f = tmp_path / "n008-2018-08-01-15-16-36-0400__RADAR_FRONT__1533151603555991.pcd"
    f.write_bytes(_nus_header(3) + b"".join(struct.pack(_NUS_FMT, *p) for p in _NUS_PTS))
    assert ad.name in D.guess_device(f)
    frames = list(D.open_recording(f, device=ad.name))
    _check_nus(frames)
    assert frames[0].t == pytest.approx(1533151603.555991)
    filt = list(D.open_recording(f, device=ad.name, apply_default_filters=True))[0].points
    assert len(filt) == 2
    comp = list(D.open_recording(f, device=ad.name, compensated=True))[0].points
    np.testing.assert_allclose(comp.velocity[:2], [1.0, 0.0], atol=1e-9)
    # truncated body -> clear error
    g = tmp_path / "x__RADAR_FRONT__1.pcd"
    g.write_bytes(_nus_header(3) + b"\0" * 50)
    with pytest.raises(ValueError):
        list(D.open_recording(g, device=ad.name))


def _lzf_literals(b: bytes) -> bytes:
    out = bytearray()
    for i in range(0, len(b), 32):
        chunk = b[i:i + 32]
        out.append(len(chunk) - 1)
        out += chunk
    return bytes(out)


def test_pcd_binary_compressed_and_lzf_backref(tmp_path):
    ad = adapter_in("datasets_auto", name_hint="nuscenes")
    mod = importlib.import_module("radarbench.devices.datasets_auto")
    # liblzf back reference: literal "abc", then ctrl 0xE0 (len field 7), ext 0 -> 9 bytes, offset byte 2 -> 3 back
    assert mod.lzf_decompress(b"\x02abc\xe0\x00\x02", 12) == b"abcabcabcabc"
    rows = np.array([struct.unpack(_NUS_FMT, struct.pack(_NUS_FMT, *p)) for p in _NUS_PTS], dtype=object)
    fmts = ["<f4"] * 3 + ["i1", "<i2"] + ["<f4"] * 5 + ["i1"] * 8
    fieldmajor = b"".join(np.array([float(v) if fm.endswith("f4") else int(v) for v in rows[:, i]], dtype=fm).tobytes()
                          for i, fm in enumerate(fmts))
    comp = _lzf_literals(fieldmajor)
    f = tmp_path / "a__RADAR_FRONT__1533151603555991.pcd"
    f.write_bytes(_nus_header(3, "binary_compressed") + struct.pack("<2I", len(comp), len(fieldmajor)) + comp)
    _check_nus(list(D.open_recording(f, device=ad.name)))


def test_vod_bin(tmp_path):
    ad = adapter_in("datasets_auto", name_hint="vod")
    d = tmp_path / "radar" / "training" / "velodyne"
    d.mkdir(parents=True)
    # VoD: N x 7 float32 [x y z RCS v_r v_r_compensated time], x forward, y left
    a = np.array([[10.0, 2.0, 1.0, -5.0, -3.0, 0.5, 0.0], [8.0, -1.0, -0.5, 7.0, 2.0, -1.0, -1.0]], "<f4")
    (d / "00017.bin").write_bytes(a.tobytes())
    assert ad.name in D.guess_device(d / "00017.bin")
    p = next(iter(D.open_recording(d / "00017.bin", device=ad.name)))
    pts = p.points
    np.testing.assert_allclose(pts.x, [-2.0, 1.0])
    np.testing.assert_allclose(pts.y, [10.0, 8.0])
    np.testing.assert_allclose(pts.z, [1.0, -0.5])
    np.testing.assert_allclose(pts.velocity, [-3.0, 2.0])
    (d / "bad.bin").write_bytes(a.tobytes()[:-4])
    with pytest.raises(ValueError):
        list(D.open_recording(d / "bad.bin", device=ad.name))


def test_radarscenes_h5(tmp_path):
    pytest.importorskip("h5py")
    import h5py
    ad = adapter_in("datasets_auto", name_hint="radarscenes")
    dt = np.dtype([("timestamp", "<u8"), ("sensor_id", "u1"), ("range_sc", "<f4"), ("azimuth_sc", "<f4"),
                   ("rcs", "<f4"), ("vr", "<f4"), ("vr_compensated", "<f4"), ("x_cc", "<f4"), ("y_cc", "<f4"),
                   ("x_seq", "<f4"), ("y_seq", "<f4"), ("uuid", "S32"), ("track_id", "S32"), ("label_id", "u1")])
    rows = np.array([(1000, 1, 10.0, 0.5, 1.0, -2.0, 0.0, 9, 5, 0, 0, b"a", b"", 11),
                     (1000, 2, 20.0, -0.2, 2.0, 1.0, 1.5, 0, 0, 0, 0, b"b", b"", 11),
                     (1000, 1, 12.0, 0.0, 3.0, 0.5, 0.5, 0, 0, 0, 0, b"c", b"", 11),
                     (2000, 1, 11.0, 0.5, 1.0, -2.0, 0.0, 0, 0, 0, 0, b"d", b"", 11)], dt)
    with h5py.File(tmp_path / "radar_data.h5", "w") as h:
        h["radar_data"] = rows
    frames = list(D.open_recording(tmp_path / "radar_data.h5", device=ad.name))
    assert [len(f.points) for f in frames] == [2, 1, 1]
    p = frames[0].points
    order = np.argsort(p.range)
    # azimuth +0.5 rad anticlockwise (left) -> radarbench azimuth -28.65 deg, x < 0
    np.testing.assert_allclose(p.azimuth_deg[order], [-math.degrees(0.5), 0.0], rtol=1e-6, atol=1e-9)
    assert p.x[order][0] == pytest.approx(-10 * math.sin(0.5), rel=1e-6)
    np.testing.assert_allclose(p.velocity[order], [-2.0, 0.5])
    assert frames[0].t == pytest.approx(1e-3)


# ---------------------------------------------------------------------------
# Acconeer A121 (docs.acconeer.com file_format_ref/a121 + API reference):
# sessions/session_0/{session_config JSON {"groups":[{"<sensor id>": SensorConfig}],...},
# group_0/entry_0/{sensor_id, metadata JSON, result/frame (frame, sweep, distance)
# struct {real,imag} int16}}; distance = (start_point + i*step_length)*base_step_length_m;
# sweep_rate null -> metadata max_sweep_rate. Subsweeps concatenated along distance at
# subsweep_data_offset. Physics: phase exp(-j 4 pi d / lambda) (the adapter's documented
# assumption; real sign must be confirmed on hardware).
# ---------------------------------------------------------------------------


def test_acconeer_independent_h5_two_subsweeps(tmp_path):
    pytest.importorskip("h5py")
    import h5py
    ad = adapter_in("acconeer")
    lam = orad.C / 60.5e9
    rate, spf, base = 2000.0, 64, 0.0025
    ss = [{"start_point": 40, "num_points": 30, "step_length": 4, "profile": "PROFILE_1", "hwaas": 8,
           "receiver_gain": 16, "prf": "PRF_15_6_MHz", "enable_tx": True, "enable_loopback": False,
           "phase_enhancement": False, "iq_imbalance_compensation": False},
          {"start_point": 200, "num_points": 50, "step_length": 6, "profile": "PROFILE_3", "hwaas": 8,
           "receiver_gain": 16, "prf": "PRF_8_7_MHz", "enable_tx": True, "enable_loopback": False,
           "phase_enhancement": False, "iq_imbalance_compensation": False}]
    sc = {"sweep_rate": None, "frame_rate": 10.0, "continuous_sweep_mode": False, "double_buffering": False,
          "inter_frame_idle_state": "DEEP_SLEEP", "inter_sweep_idle_state": "READY", "sweeps_per_frame": spf,
          "subsweeps": ss}
    md = {"frame_data_length": 80 * spf, "sweep_data_length": 80, "subsweep_data_offset": [0, 30],
          "subsweep_data_length": [30, 50], "calibration_temperature": 30, "tick_period": 0,
          "base_step_length_m": base, "max_sweep_rate": rate, "high_speed_mode": True}
    d0, v = 1.20, 0.6  # target in subsweep 1 (0.5 .. 1.235 m), receding
    t = np.arange(spf) / rate
    dist1 = (200 + np.arange(50) * 6) * base
    d = d0 + v * t
    iq = 2000 * np.exp(-4 * math.log(2) * ((dist1[None] - d[:, None]) / 0.14) ** 2) * \
        np.exp(-4j * np.pi * d[:, None] / lam)
    frame = np.zeros((3, spf, 80), dtype=[("real", "<i2"), ("imag", "<i2")])
    rng = np.random.default_rng(0)
    for k in range(3):
        z = np.zeros((spf, 80), complex)
        z[:, 30:] = iq * np.exp(-4j * np.pi * v * k * 0.1 / lam)
        z += 5 * (rng.standard_normal(z.shape) + 1j * rng.standard_normal(z.shape))
        frame[k]["real"], frame[k]["imag"] = np.round(z.real), np.round(z.imag)
    f = tmp_path / "rec.h5"
    with h5py.File(f, "w") as h:
        h["generation"] = "a121"
        h["server_info"] = json.dumps({"ticks_per_second": 1000000, "rss_version": "a121-v1.5.0"})
        s = h.create_group("sessions/session_0")
        s["session_config"] = json.dumps({"groups": [{"2": sc}], "extended": False, "update_rate": None})
        e = s.create_group("group_0/entry_0")
        e["sensor_id"] = 2
        e["metadata"] = json.dumps(md)
        e["result/frame"] = frame
        e["result/tick"] = np.array([0, 100000, 200000], dtype=np.int64)
        e["result/data_saturated"] = np.zeros(3, bool)
    frames = list(D.open_recording(f, device=ad.name, subsweep=1))
    assert len(frames) == 3 and frames[0].raw.shape == (1, spf, 50)
    assert frames[1].t == pytest.approx(0.1)
    wf = frames[0].waveform
    np.testing.assert_allclose(wf.range_axis(), dist1)
    assert wf.velocity_resolution == pytest.approx(lam * rate / (2 * spf))
    dd = check_pipeline(wf, frames[0].raw, d0 + v * t.mean(), v, r_tol=0.03)
    fl = next(iter(D.open_recording(f, device=ad.name, subsweep=1, doppler_sign=-1)))
    check_pipeline(wf, fl.raw, dd.range, -v, r_tol=0.03)
    s0 = next(iter(D.open_recording(f, device=ad.name, subsweep=0)))
    np.testing.assert_allclose(s0.waveform.range_axis(), (40 + np.arange(30) * 4) * base)


# ---------------------------------------------------------------------------
# ADI CN0566 Phaser: data laid out exactly as ADI's Range_Doppler_Plot.py
# (PhaserRadarLabs, BSD): continuous Pluto buffer; chirp k kept from
# start_offset_samples + k*N_frame for good_ramp_samples = int((ramp - 0.1 ramp) fs);
# saved np.save(f, all_data) and f[:-4]+"_config.npy" = [sample_rate, signal_freq,
# output_freq, num_chirps, chirp_BW, ramp_time_s, frame_length_ms]. Range formula from
# the same code: dist = (freq - signal_freq) c / (2 slope) -> beat sits ABOVE the IF tone.
# Physics below written from scratch (not radarbench's simulator).
# ---------------------------------------------------------------------------


def test_adi_phaser_from_adi_layout(tmp_path):
    ad = adapter_in("adi_phaser")
    fs, f_if, f0, nch, bw, ramp = 4e6, 100e3, 9.9e9, 128, 500e6, 300e-6
    pri_ms = ramp * 1e3 + 0.2
    S = bw / ramp
    n_frame = int(pri_ms / 1e3 * fs)
    begin = 0.1 * ramp
    good = int((ramp - begin) * fs)
    start = int((0 / 1e3 + begin) * fs)
    R, v = 25.0, -2.0  # approaching
    rng = np.random.default_rng(5)
    n = np.arange(start + nch * n_frame)
    t_abs = n / fs
    t_ramp = (n % n_frame) / fs  # ramp k starts at sample k * n_frame
    tau = 2 * (R + v * t_abs) / orad.C
    buf = 10 * np.exp(2j * np.pi * (f_if * t_abs + f0 * tau + S * tau * t_ramp - 0.5 * S * tau ** 2))
    buf += (rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size)) / math.sqrt(2)
    all_data = np.array([[buf[start + k * n_frame: start + k * n_frame + good] for k in range(nch)]])
    f = str(tmp_path / "phaser_run.npy")
    np.save(f, all_data)
    np.save(f[:-4] + "_config.npy", [fs, f_if, f0, nch, bw, ramp, pri_ms])
    assert ad.name in D.guess_device(f) and ad.name not in D.guess_device(f[:-4] + "_config.npy")
    fr = next(iter(D.open_recording(f, device=ad.name)))
    wf = fr.waveform
    t_mid = fr.t
    check_pipeline(wf, fr.raw, R + v * t_mid, v)
    fl = next(iter(D.open_recording(f, device=ad.name, doppler_sign=-1)))
    check_pipeline(wf, fl.raw, R + v * t_mid, -v)
    # missing config -> clear FileNotFoundError naming the file
    np.save(str(tmp_path / "lone.npy"), all_data)
    with pytest.raises(FileNotFoundError, match="_config"):
        list(D.open_recording(tmp_path / "lone.npy", device=ad.name))
    # wrong config (ramp time) -> clear ValueError, not a crash deep in numpy
    np.save(f[:-4] + "_config.npy", [fs, f_if, f0, nch, bw, 2 * ramp, 2 * pri_ms])
    with pytest.raises(ValueError):
        list(D.open_recording(f, device=ad.name))


# ---------------------------------------------------------------------------
# CW audio: RIFF/WAVE PCM written by hand (fmt chunk tag 1, 16-bit, interleaved
# L R). Physics: complex baseband exp(-j 2 pi fc tau): receding -> negative f_D.
# ---------------------------------------------------------------------------


def _wav_bytes(fs, chans, fmt_tag=1, bits=16, dtype="<i2", scale=32767):
    x = np.column_stack(chans)
    raw = (np.round(x * scale).astype(dtype) if fmt_tag == 1 else x.astype(dtype)).tobytes()
    nch = x.shape[1]
    ba = nch * bits // 8
    fmt = struct.pack("<HHIIHH", fmt_tag, nch, fs, fs * ba, ba, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(raw)) + raw
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_cw_audio_iq_and_mono(tmp_path):
    ad = adapter_in("cw_audio", kind="raw")
    sp = adapter_in("cw_audio", kind="speed")
    fs, fc, v = 8000, 24.125e9, -1.5  # approaching walker, CDM324
    lam = orad.C / fc
    t = np.arange(fs) / fs
    rng = np.random.default_rng(2)
    z = 0.4 * np.exp(-2j * np.pi * fc * 2 * (5.0 + v * t) / orad.C) + 0.01 * rng.standard_normal(fs)
    (tmp_path / "iq.wav").write_bytes(_wav_bytes(fs, [z.real, z.imag]))
    (tmp_path / "mono.wav").write_bytes(_wav_bytes(fs, [z.real]))
    fr = next(iter(D.open_recording(tmp_path / "iq.wav", device=ad.name, module="cdm324", block=800)))
    check_pipeline(fr.waveform, fr.raw, float("nan"), v)
    det = next(iter(D.open_recording(tmp_path / "iq.wav", device=sp.name, module="cdm324", block=800)))
    assert det.detections[0].velocity == pytest.approx(v, abs=lam * fs / 800 / 2)
    fl = next(iter(D.open_recording(tmp_path / "iq.wav", device=sp.name, module="cdm324", block=800,
                                    doppler_sign=-1)))
    assert fl.detections[0].velocity == pytest.approx(-v, abs=lam * fs / 800 / 2)
    mo = next(iter(D.open_recording(tmp_path / "mono.wav", device=sp.name, module="cdm324", block=800)))
    assert mo.detections[0].velocity == pytest.approx(abs(v), abs=lam * fs / 800 / 2)


def test_cw_audio_float_wav(tmp_path):
    """32-bit IEEE-float WAV (format tag 3) is what many sound-card recorders write: read it, or fail clearly."""
    sp = adapter_in("cw_audio", kind="speed")
    fs = 8000
    t = np.arange(fs) / fs
    z = 0.5 * np.exp(-2j * np.pi * 200 * t)
    (tmp_path / "f.wav").write_bytes(_wav_bytes(fs, [z.real, z.imag], fmt_tag=3, bits=32, dtype="<f4"))
    try:
        fr = next(iter(D.open_recording(tmp_path / "f.wav", device=sp.name, module="hb100")))
    except ValueError as e:  # acceptable: a clear message
        assert "float" in str(e).lower()
        return
    assert fr.detections[0].velocity == pytest.approx(200 * orad.C / 10.525e9 / 2, rel=0.02)


def test_ti_cfg_to_waveform_hand_numbers():
    ti = pytest.importorskip("radarbench.devices.ti_mmwave")
    c = ti.parse_cfg(TI_CFG_1TX)
    wf = c.waveform()
    # by hand from the profileCfg line: slope 20 MHz/us, 256 samples at 5 Msps, idle 7 us, ramp 60 us
    assert c.n_rx == 4 and c.n_tx == 1 and c.n_loops == 64
    assert wf.sample_rate == 5e6 and wf.n_samples == 256 and wf.n_chirps == 64 and wf.complex_adc
    assert wf.slope == pytest.approx(20e12)
    assert wf.pri == pytest.approx(67e-6)  # idle + rampEnd
    assert wf.fc == pytest.approx(77e9 + 20e12 * 6e-6)  # frequency at first ADC sample
    assert wf.range_resolution == pytest.approx(orad.C / (2 * 20e12 * 256 / 5e6))
    assert wf.max_range == pytest.approx(5e6 * orad.C / (2 * 20e12))
    assert wf.velocity_resolution == pytest.approx(orad.C / wf.centre_frequency / (2 * 64 * 67e-6))


def test_ti_uart_independent_stream_resync(tmp_path):
    ad = adapter_in("ti_mmwave", kind="points")
    pts1 = [(1.0, 5.0, 0.25, -0.75), (-2.0, 10.0, -0.5, 1.5)]
    p1 = ti_points_packet(100, pts1, [15.3, 22.0], [40.1, 39.9])
    p2 = ti_points_packet(101, [(0.5, 3.0, 0.0, 0.0)], [9.9], [41.0])
    p3 = ti_points_packet(102, [(3.0, 4.0, 0.0, -2.0)], [12.0], [40.0])
    # garbage before the first packet; p2 loses 20 bytes in the middle (serial drop); p3 cut at the end
    stream = b"\x07\x08garbage" + p1 + p2[:30] + p2[50:] + p3 + p3[:25]
    f = tmp_path / "capture.tlv"
    f.write_bytes(stream)
    frames = list(D.open_recording(f, device=ad.name))
    nums = [fr.meta["frame_number"] for fr in frames]
    assert nums == [100, 102], nums
    pc = frames[0].points
    np.testing.assert_allclose(pc.x, [1.0, -2.0])
    np.testing.assert_allclose(pc.y, [5.0, 10.0])
    np.testing.assert_allclose(pc.z, [0.25, -0.5])
    np.testing.assert_allclose(pc.velocity, [-0.75, 1.5])
    np.testing.assert_allclose(pc.snr_db, [15.3, 22.0], atol=1e-9)  # int16 in 0.1 dB
    np.testing.assert_allclose(pc.range, np.sqrt(np.sum(np.array(pts1)[:, :3] ** 2, axis=1)), rtol=1e-6)
    fl = list(D.open_recording(f, device=ad.name, doppler_sign=-1))[0].points
    np.testing.assert_allclose(fl.velocity, [0.75, -1.5])
    # magic split across read chunks must still be found
    ti = importlib.import_module("radarbench.devices.ti_mmwave")
    got = list(ti.iter_uart_frames(stream, chunk=7))
    assert [g.frame_number for g in got] == [100, 102]


@pytest.mark.parametrize("n_tx", [1, 2])
def test_ti_dca1000_independent_bytes_pipeline(tmp_path, n_tx):
    ad = adapter_in("ti_mmwave", kind="raw")
    cfg = TI_CFG_1TX
    if n_tx == 2:
        cfg = cfg.replace("channelCfg 15 1 0", "channelCfg 15 5 0").replace(
            "chirpCfg 0 0 0 0 0 0 0 1", "chirpCfg 0 0 0 0 0 0 0 1\nchirpCfg 1 1 0 0 0 0 0 4").replace(
            "frameCfg 0 0 64 0 100 1 0", "frameCfg 0 1 32 0 100 1 0")
    (tmp_path / "c.cfg").write_text(cfg)
    ti = importlib.import_module("radarbench.devices.ti_mmwave")
    wf = ti.parse_cfg(cfg).waveform()
    r_true, v_true = 0.35 * wf.max_range, -0.3 * wf.max_velocity
    tg = [orad.Target(range=r_true, velocity=v_true, angle_deg=0.0, snr_db=20)]
    cube = orad.simulate_frame(wf, tg, rng=4)  # physical layout (n_rx, chirps in firing order, n)
    cube = cube * 100  # int16 headroom
    (tmp_path / "adc_data.bin").write_bytes(ti_dca_encode([cube, cube]))
    frames = list(D.open_recording(tmp_path / "adc_data.bin", device=ad.name, cfg=str(tmp_path / "c.cfg")))
    assert len(frames) == 2
    np.testing.assert_allclose(frames[0].raw, np.round(cube.real) + 1j * np.round(cube.imag))
    check_pipeline(frames[0].waveform, frames[0].raw, r_true, v_true)


def test_ti_dca1000_doppler_sign_flips_only_velocity(tmp_path):
    """Contract v2: doppler_sign multiplies velocity; range (and angle) must not move."""
    ad = adapter_in("ti_mmwave", kind="raw")
    (tmp_path / "c.cfg").write_text(TI_CFG_1TX)
    ti = importlib.import_module("radarbench.devices.ti_mmwave")
    wf = ti.parse_cfg(TI_CFG_1TX).waveform()
    r_true, v_true = 0.35 * wf.max_range, -0.3 * wf.max_velocity
    cube = 100 * orad.simulate_frame(wf, [orad.Target(range=r_true, velocity=v_true, angle_deg=20, snr_db=20)],
                                     rng=4)
    (tmp_path / "adc_data.bin").write_bytes(ti_dca_encode([cube]))
    fr = next(iter(D.open_recording(tmp_path / "adc_data.bin", device=ad.name, cfg=str(tmp_path / "c.cfg"),
                                    doppler_sign=-1)))
    d = check_pipeline(fr.waveform, fr.raw, r_true, -v_true)
    assert d.angle_deg == pytest.approx(20, abs=5)


def test_ti_robustness(tmp_path):
    ad = adapter_in("ti_mmwave", kind="raw")
    (tmp_path / "adc_data.bin").write_bytes(b"\0" * 1000)
    with pytest.raises(ValueError):
        list(D.open_recording(tmp_path / "adc_data.bin", device=ad.name))  # no cfg
    bad = TI_CFG_1TX.replace("profileCfg 0 77 7 6 60 0 0 20 1 256 5000", "profileCfg 0 77 7 6 30 0 0 20 1 256 5000")
    with pytest.raises(ValueError):  # ADC window longer than the ramp
        list(D.open_recording(tmp_path / "adc_data.bin", device=ad.name, cfg=bad))
    (tmp_path / "c.cfg").write_text(TI_CFG_1TX)
    assert list(D.open_recording(tmp_path / "adc_data.bin", device=ad.name, cfg=str(tmp_path / "c.cfg"))) == []
    up = adapter_in("ti_mmwave", kind="points")
    (tmp_path / "j.tlv").write_bytes(TI_MAGIC + b"\xff" * 64)
    assert list(D.open_recording(tmp_path / "j.tlv", device=up.name)) == []


def test_cw_audio_short_file_clear_error(tmp_path):
    sp = adapter_in("cw_audio", kind="speed")
    (tmp_path / "s.wav").write_bytes(_wav_bytes(8000, [np.zeros(100)]))
    with pytest.raises(ValueError, match="block"):
        list(D.open_recording(tmp_path / "s.wav", device=sp.name, block=800))
    (tmp_path / "n.wav").write_bytes(b"RIFX" + b"\0" * 40)
    with pytest.raises(ValueError):
        list(D.open_recording(tmp_path / "n.wav", device=sp.name))


# ---------------------------------------------------------------------------
# Infineon BGT60: configurator JSON "device_config.fmcw_single_shape" (Infineon
# sensor-xensiv-bgt60trxx README); FIFO order = receivers interleaved per sample
# instant, samples, chirps; packed 12-bit = 3 bytes per 2 samples, first sample in
# the upper 12 bits. Real ADC around mid-scale 2048. Physics written from scratch.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("down", [False, True])
def test_infineon_fifo_packed12_independent(tmp_path, down):
    ad = adapter_in("infineon", name_hint="fifo")
    f_lo, f_hi, fs, ns, nc, crt, n_rx = 60.0e9, 60.5e9, 2e6, 128, 64, 300e-6, 3
    f0, f1 = (f_hi, f_lo) if down else (f_lo, f_hi)
    cfg = {"device_config": {"fmcw_single_shape": {
        "rx_antennas": [1, 2, 3], "tx_antennas": [1], "tx_power_level": 31, "if_gain_dB": 33,
        "lower_frequency_Hz": f0, "upper_frequency_Hz": f1, "num_chirps_per_frame": nc,
        "num_samples_per_chirp": ns, "chirp_repetition_time_s": crt, "frame_repetition_time_s": 0.05,
        "sample_rate_Hz": fs}}}
    (tmp_path / "rec.json").write_text(json.dumps(cfg))
    S = (f1 - f0) / (ns / fs)
    R, v = 1.5, 1.2  # receding
    t = np.arange(ns) / fs
    rng = np.random.default_rng(1)
    x = np.zeros((nc, ns, n_rx))
    for c in range(nc):
        tau = 2 * (R + v * (c * crt + t)) / orad.C
        x[c] = (np.cos(2 * np.pi * (f0 * tau + S * tau * t - 0.5 * S * tau ** 2)))[:, None]
    codes = np.clip(np.round(2048 + 300 * x + 3 * rng.standard_normal(x.shape)), 0, 4095).astype(int).ravel()
    s = codes.reshape(-1, 2)
    packed = np.column_stack([s[:, 0] >> 4, ((s[:, 0] & 15) << 4) | (s[:, 1] >> 8), s[:, 1] & 255]).astype(np.uint8)
    (tmp_path / "rec.raw.bin").write_bytes(packed.tobytes())
    fr = next(iter(D.open_recording(tmp_path / "rec.raw.bin", device=ad.name, packed=True)))
    assert fr.raw.shape == (3, nc, ns)
    check_pipeline(fr.waveform, fr.raw, R + v * nc * crt / 2, v)
    fl = next(iter(D.open_recording(tmp_path / "rec.raw.bin", device=ad.name, packed=True, doppler_sign=-1)))
    check_pipeline(fl.waveform, fl.raw, R + v * nc * crt / 2, -v)
    # uint16 FIFO, same samples
    (tmp_path / "u.raw.bin").write_bytes(codes.astype("<u2").tobytes())
    (tmp_path / "u.json").write_text(json.dumps(cfg))
    fu = next(iter(D.open_recording(tmp_path / "u.raw.bin", device=ad.name)))
    np.testing.assert_allclose(fu.raw, fr.raw)


def test_infineon_npy_and_errors(tmp_path):
    ad = adapter_in("infineon", name_hint="bgt60")
    if "fifo" in ad.name:
        ad = [a for a in adapters_in("infineon") if "fifo" not in a.name][0]
    cfg = {"start_frequency_Hz": 60e9, "end_frequency_Hz": 61e9, "sample_rate_Hz": 1e6, "num_samples": 64,
           "num_chirps": 16, "rx_mask": 5, "chirp_repetition_time_s": 1e-4, "frame_repetition_time_s": 0.1}
    np.save(tmp_path / "f.npy", np.full((2, 2, 16, 64), 2048, np.uint16))
    (tmp_path / "f.json").write_text(json.dumps(cfg))
    frames = list(D.open_recording(tmp_path / "f.npy", device=ad.name))
    assert len(frames) == 2 and frames[1].t == pytest.approx(0.1) and frames[0].raw.shape == (2, 16, 64)
    np.save(tmp_path / "f.npy", np.zeros((2, 3, 16, 64)))
    with pytest.raises(ValueError):  # 3 receivers in data, rx_mask says 2
        list(D.open_recording(tmp_path / "f.npy", device=ad.name))
    np.save(tmp_path / "g.npy", np.zeros((2, 2, 16, 64)))
    (tmp_path / "f.json").unlink()
    with pytest.raises(FileNotFoundError):
        list(D.open_recording(tmp_path / "g.npy", device=ad.name))


# ---------------------------------------------------------------------------
# OmniPreSense AN-010-AF: units UM/UK/US/UF/UC (default m/s), OT = s.ms since power-on
# reported first ("time, magnitude, speed"), OM magnitude before value, OJ JSON lines;
# configuration replies like {"Units":"m-per-sec"} are not data.
# ---------------------------------------------------------------------------


def test_omnipresense_text_log(tmp_path):
    ad = adapter_in("omnipresense")
    log = "\n".join([
        "OmniPreSense banner text",
        '{"Units":"m-per-sec"}',
        "1.50",
        "-2.25",
        "",
        '{"speed":0.58, "direction":"inbound", "time":105}',
        '{"speed":"3.0","unit":"mph"}',
    ]) + "\n"
    (tmp_path / "a.ops").write_text(log)
    frames = list(D.open_recording(tmp_path / "a.ops"))
    v = [f.detections[0].velocity for f in frames]
    # sensor + = inbound (toward) -> radarbench negative
    assert v == pytest.approx([-1.5, 2.25, -0.58, -3.0 * 0.44704])
    assert frames[2].t == 105
    assert all(math.isnan(f.detections[0].range) for f in frames)
    (tmp_path / "b.ops").write_text("12.345,800,4.2\n13.000,650,-1.0\n")
    fr = list(D.open_recording(tmp_path / "b.ops", device=ad.name, timestamps=True, magnitude=True,
                               speed_unit="kmph"))
    assert [f.t for f in fr] == [12.345, 13.0]
    assert fr[0].detections[0].velocity == pytest.approx(-4.2 / 3.6)
    assert fr[0].detections[0].power == 800
    fl = list(D.open_recording(tmp_path / "a.ops", device=ad.name, doppler_sign=-1))
    assert fl[0].detections[0].velocity == pytest.approx(1.5)


def test_datasets_fixes_ds1_ds2_ds4(tmp_path):
    ad = adapter_in("datasets_auto", name_hint="nuscenes")
    (tmp_path / "x__RADAR_FRONT__1.pcd").write_bytes(b"garbage\n" * 3)
    with pytest.raises(ValueError, match="PCD"):
        list(D.open_recording(tmp_path / "x__RADAR_FRONT__1.pcd", device=ad.name))
    (tmp_path / "y__RADAR_FRONT__1.pcd").write_bytes(b"VERSION 0.7\nDATA binary\n")
    with pytest.raises(ValueError, match="FIELDS"):
        list(D.open_recording(tmp_path / "y__RADAR_FRONT__1.pcd", device=ad.name))
    ros = adapter_in("ros", kind="points")
    c = _Cdr()
    _ros_header(c, 1, 0, "r")
    c.p("I", 1).p("5f", 20.0, 0.1, 0.0, 3.0, 11.0)
    _bag(tmp_path / "s.db3", [("/scan", "radar_msgs/msg/RadarScan", 1, bytes(c.b))])
    fr = next(iter(D.open_recording(tmp_path / "s.db3", device=ros.name)))
    assert "snr_db_is" in fr.meta
    pytest.importorskip("h5py")
    import h5py
    rs = adapter_in("datasets_auto", name_hint="radarscenes")
    dt = np.dtype([("timestamp", "<u8"), ("sensor_id", "u1"), ("range_sc", "<f4"), ("azimuth_sc", "<f4"),
                   ("rcs", "<f4"), ("vr", "<f4"), ("vr_compensated", "<f4"), ("x_cc", "<f4"), ("y_cc", "<f4"),
                   ("x_seq", "<f4"), ("y_seq", "<f4"), ("uuid", "S32"), ("track_id", "S32"), ("label_id", "u1")])
    with h5py.File(tmp_path / "radar_data.h5", "w") as h:
        h["radar_data"] = np.array([(1000, 1, 10.0, 0.5, 1.0, -2.0, 0.0, 0, 0, 0, 0, b"a", b"", 11)], dt)
    a = next(iter(D.open_recording(tmp_path / "radar_data.h5", device=rs.name, azimuth_sign=1))).points
    b = next(iter(D.open_recording(tmp_path / "radar_data.h5", device=rs.name, azimuth_sign=-1))).points
    assert a.azimuth_deg[0] == pytest.approx(-b.azimuth_deg[0])


def test_ros_mcap_from_spec(tmp_path):
    """MCAP (mcap.dev/spec): magic 89 'MCAP0' 0D 0A; records = opcode u8 + length u64; strings u32-prefixed;
    Header 0x01, Schema 0x03, Channel 0x04 (metadata map = u32 byte length), Message 0x05,
    Chunk 0x06 (start u64, end u64, usize u64, crc u32, compression str, records u64-len),
    Data End 0x0F, Footer 0x02, trailing magic."""
    ros = adapter_in("ros", kind="points")
    if not any(p.endswith(".mcap") for p in ros.file_patterns):
        pytest.skip("MCAP not supported")
    MAGIC = b"\x89MCAP0\r\n"
    s = lambda x: struct.pack("<I", len(x)) + x.encode()  # noqa: E731
    rec = lambda op, body: struct.pack("<BQ", op, len(body)) + body  # noqa: E731
    c = _Cdr()
    _ros_header(c, 7, 250_000_000, "radar")
    c.p("I", 1).p("5f", 12.0, -0.2, 0.0, -1.5, 9.0)  # azimuth -0.2 rad = to the RIGHT in REP-103
    msg = rec(0x05, struct.pack("<HIQQ", 1, 0, 7_250_000_000, 7_250_000_000) + bytes(c.b))
    schema = rec(0x03, struct.pack("<H", 1) + s("radar_msgs/msg/RadarScan") + s("ros2msg") + s(""))
    chan = rec(0x04, struct.pack("<HH", 1, 1) + s("/radar/scan") + s("cdr") + struct.pack("<I", 0))
    inner = schema + chan + msg
    chunk = rec(0x06, struct.pack("<QQQI", 7_250_000_000, 7_250_000_000, len(inner), 0) + s("")
                + struct.pack("<Q", len(inner)) + inner)
    data = (MAGIC + rec(0x01, s("ros2") + s("hand")) + chunk + rec(0x0F, struct.pack("<I", 0))
            + rec(0x02, struct.pack("<QQI", 0, 0, 0)) + MAGIC)
    (tmp_path / "b.mcap").write_bytes(data)
    fr = list(D.open_recording(tmp_path / "b.mcap", device=ros.name))
    assert len(fr) == 1
    p = fr[0].points
    assert fr[0].t == pytest.approx(7.25)
    assert p.azimuth_deg[0] == pytest.approx(math.degrees(0.2), rel=1e-5) and p.x[0] > 0
    assert p.velocity[0] == pytest.approx(-1.5)
    (tmp_path / "t.mcap").write_bytes(data[:60])
    with pytest.raises(ValueError):
        list(D.open_recording(tmp_path / "t.mcap", device=ros.name))


# ---------------------------------------------------------------------------
# X-2 (centre-of-sampled-sweep wavelength), end to end through every FMCW adapter.
#
# First principles: from one chirp to the next a moving target's echo phase changes
# by 2*pi*f*(2*v*T/c) at *every* frequency f of the sweep. The range FFT sums all the
# samples, so the peak's phase follows the *average* sampled frequency (the centre of
# the sampled sweep), not the first-sample frequency. Using the start frequency makes
# speeds read fast by f_centre/f_start (2-3 % for these wide sweeps), and in TDM-MIMO
# makes sin(angle) read large by the same factor (60 deg -> ~62.4 deg).
# Generators below are written from each format's own parameters (cfg / sidecar /
# Phaser config), not from the adapter's Waveform, so a wrong fc in an adapter shows.
# The sub-bin phase-slope check (0.5 %) and the half-bin pipeline check both reject
# a 2-3 % bias; the angle check (1 deg at 60 deg) rejects it too.
# ---------------------------------------------------------------------------


def _phase_slope_velocity(raw, wf, rbin):
    """Sub-bin speed from the chirp-to-chirp phase at one range bin (same-TX chirps only)."""
    ntx = getattr(wf, "n_tx", 1)
    base = getattr(wf, "base", wf)
    spec = base.range_compress(raw.mean(0)[None], window="hann")[0]
    z = spec[::ntx, rbin]
    dphi = np.angle(np.sum(z[1:] * np.conj(z[:-1])))
    return -dphi / (2 * np.pi * base.pri * ntx) * wf.wavelength / 2


def _check_x2(wf, raw, r_true, v_true, az_true=None):
    res = orad.RadarPipeline(wf).process(raw)
    d = max(res.detections, key=lambda d: d.snr_db)
    assert abs(d.range - r_true) <= wf.range_resolution, (d.range, r_true)
    assert abs(d.velocity - v_true) <= 0.5 * wf.velocity_resolution, (d.velocity, v_true)
    assert _phase_slope_velocity(raw, wf, d.range_bin) / v_true == pytest.approx(1.0, abs=5e-3)
    if az_true is not None:
        assert abs(d.angle_deg - az_true) <= 1.0, (d.angle_deg, az_true)


def _ti_wide_cfg(n_tx, loops):
    mask = {1: 1, 2: 5, 3: 7}[n_tx]
    en = {1: [1], 2: [1, 4], 3: [1, 2, 4]}[n_tx]
    chirps = "\n".join(f"chirpCfg {i} {i} 0 0 0 0 0 {en[i]}" for i in range(n_tx))
    # 77 GHz start, 70 MHz/us, ADC starts 6 us in, 256 samples @ 5 Msps -> 3.58 GHz sampled
    return (f"sensorStop\nflushCfg\ndfeDataOutputMode 1\nchannelCfg 15 {mask} 0\nadcCfg 2 1\n"
            f"adcbufCfg -1 0 1 1 1\nlowPower 0 0\nprofileCfg 0 77 7 6 60 0 0 70 1 256 5000 0 0 30\n"
            f"{chirps}\nframeCfg 0 {n_tx - 1} {loops} 0 100 1 0\nsensorStart\n")


@pytest.mark.parametrize("n_tx,loops,az", [(1, 255, 0.0), (2, 128, 35.0), (3, 85, -42.0), (2, 128, 60.0)])
def test_x2_ti_dca1000_wideband_velocity_and_angle(tmp_path, n_tx, loops, az):
    ad = adapter_in("ti_mmwave", kind="raw")
    ti = importlib.import_module("radarbench.devices.ti_mmwave")
    rng = np.random.default_rng(4100 + n_tx)
    f0, S, adc, ramp, idle, fs, N, n_rx = 77e9, 70e12, 6e-6, 60e-6, 7e-6, 5e6, 256, 4
    Tc = idle + ramp
    f_first, f_cen = f0 + S * adc, f0 + S * (adc + N / fs / 2)
    d = orad.C / f_first / 2  # the adapter's default spacing: lambda/2 at the first ADC sample
    T_slow = n_tx * Tc
    v_max = orad.C / f_cen / (4 * T_slow)
    R, v = 4.4, 0.66 * v_max
    rx_x, tx_x = -np.arange(n_rx) * d, -np.arange(n_tx) * n_rx * d  # TI convention (uniform default)
    tf = adc + np.arange(N) / fs  # time of each ADC sample from the ramp start
    s = math.sin(math.radians(az))
    cube = np.zeros((n_rx, n_tx * loops, N), complex)
    for k in range(n_tx * loops):
        tau_t = 2 * (R + v * (k * Tc + tf)) / orad.C
        for r in range(n_rx):
            tau = tau_t - (rx_x[r] + tx_x[k % n_tx]) * s / orad.C
            cube[r, k] = np.exp(2j * np.pi * ((f0 + S * tf) * tau - 0.5 * S * tau ** 2))
    cube = 300 * cube + 3 * (rng.standard_normal(cube.shape) + 1j * rng.standard_normal(cube.shape))
    (tmp_path / "c.cfg").write_text(_ti_wide_cfg(n_tx, loops))
    (tmp_path / "adc_data.bin").write_bytes(ti_dca_encode([cube]))
    fr = next(iter(D.open_recording(tmp_path / "adc_data.bin", device=ad.name, cfg=str(tmp_path / "c.cfg"))))
    assert orad.C / fr.waveform.wavelength == pytest.approx(f_cen, rel=1e-9)
    r_mid = R + v * n_tx * loops * Tc / 2
    _check_x2(fr.waveform, fr.raw, r_mid, v, az if n_tx > 1 else None)
    # TI's own tools quote lambda at startFreq: 2.9 % faster than the truth for this sweep
    assert ti.parse_cfg(_ti_wide_cfg(n_tx, loops)).max_velocity == pytest.approx(v_max, rel=1e-9)


@pytest.mark.parametrize("down", [False, True])
def test_x2_infineon_wideband_up_and_down(tmp_path, down):
    adapter_in("infineon")
    rng = np.random.default_rng(4200 + down)
    f_lo, f_hi, fs, ns, nc, crt, n_rx = 58.5e9, 62.5e9, 2e6, 128, 128, 200e-6, 3
    f0, f1 = (f_hi, f_lo) if down else (f_lo, f_hi)
    cfg = {"device_config": {"fmcw_single_shape": {
        "rx_antennas": [1, 2, 3], "tx_antennas": [1], "tx_power_level": 31, "if_gain_dB": 33,
        "lower_frequency_Hz": f0, "upper_frequency_Hz": f1, "num_chirps_per_frame": nc,
        "num_samples_per_chirp": ns, "chirp_repetition_time_s": crt, "frame_repetition_time_s": 0.1,
        "sample_rate_Hz": fs}}}
    S = (f1 - f0) / (ns / fs)
    v = -0.55 * orad.C / ((f_lo + f_hi) / 2) / (4 * crt)
    R = 1.8
    t = np.arange(ns) / fs
    x = np.zeros((nc, ns, n_rx))
    for c in range(nc):
        tau = 2 * (R + v * (c * crt + t)) / orad.C
        x[c] = np.cos(2 * np.pi * (f0 * tau + S * tau * t - 0.5 * S * tau ** 2))[:, None]
    codes = np.clip(np.round(2048 + 400 * x + 2 * rng.standard_normal(x.shape)), 0, 4095).astype("<u2")
    (tmp_path / "w.json").write_text(json.dumps(cfg))
    (tmp_path / "w.raw.bin").write_bytes(codes.ravel().tobytes())
    names = {a.name for a in adapters_in("infineon")}
    fifo = next(n for n in names if "fifo" in n)
    fr = next(iter(D.open_recording(tmp_path / "w.raw.bin", device=fifo)))
    _check_x2(fr.waveform, fr.raw, R + v * nc * crt / 2, v)


def test_x2_adi_phaser_centre_frequency(tmp_path):
    ad = adapter_in("adi_phaser")
    rng = np.random.default_rng(4300)
    fs, f_if, f0, nch, bw, ramp = 4e6, 100e3, 9.9e9, 256, 500e6, 300e-6
    pri_ms = ramp * 1e3 + 0.2
    S = bw / ramp
    n_frame = int(pri_ms / 1e3 * fs)
    begin = 0.1 * ramp
    good = int((ramp - begin) * fs)
    start = int(begin * fs)
    f_cen = f0 + S * begin + S * good / fs / 2
    v, R = -0.6 * orad.C / f_cen / (4 * pri_ms * 1e-3), 20.0
    n = np.arange(start + nch * n_frame)
    t_abs, t_ramp = n / fs, (n % n_frame) / fs
    tau = 2 * (R + v * t_abs) / orad.C
    buf = 10 * np.exp(2j * np.pi * (f_if * t_abs + f0 * tau + S * tau * t_ramp - 0.5 * S * tau ** 2))
    buf += (rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size)) / math.sqrt(2)
    np.save(tmp_path / "p.npy", np.array([[buf[start + k * n_frame: start + k * n_frame + good] for k in range(nch)]]))
    np.save(tmp_path / "p_config.npy", [fs, f_if, f0, nch, bw, ramp, pri_ms])
    fr = next(iter(D.open_recording(tmp_path / "p.npy", device=ad.name)))
    _check_x2(fr.waveform, fr.raw, R + v * fr.t, v)


# ---------------------------------------------------------------------------
# X-3: aeris10 claims .bin/.h5 by content, never TI / VoD / RadarScenes files.
# ---------------------------------------------------------------------------


def _aeris_stream(seed=6):
    ae = importlib.import_module("radarbench.aeris10")
    rng = np.random.default_rng(seed)
    c = lambda: rng.normal(0, 3000, (64, 32)) + 1j * rng.normal(0, 3000, (64, 32))  # noqa: E731
    return ae.build_stream(ae.Aeris10Frame(c(), c(), rng.random((64, 32)) > 0.9, 3))


def test_x3_aeris10_sniff_no_overlap(tmp_path):
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(4400)
    dca = rng.normal(0, 800, 200_000).astype("<i2").tobytes()  # noisy int16 ADC words
    (tmp_path / "adc_data.bin").write_bytes(dca)
    (tmp_path / "capture.bin").write_bytes(dca)
    v = tmp_path / "radar" / "training" / "velodyne"
    v.mkdir(parents=True)
    (v / "00001.bin").write_bytes(rng.normal(0, 10, (500, 7)).astype("<f4").tobytes())
    with h5py.File(tmp_path / "radar_data.h5", "w") as h:
        h["radar_data"] = np.zeros(3, [("timestamp", "<u8"), ("vr", "<f4")])
    for p in (tmp_path / "adc_data.bin", tmp_path / "capture.bin", v / "00001.bin", tmp_path / "radar_data.h5"):
        assert "aeris10" not in D.guess_device(p), p
    assert D.guess_device(tmp_path / "adc_data.bin") == ["ti-dca1000"]
    assert D.guess_device(v / "00001.bin") == ["vod_radar"]
    assert D.guess_device(tmp_path / "radar_data.h5") == ["radarscenes"]
    (tmp_path / "cap.bin").write_bytes(_aeris_stream())
    assert D.guess_device(tmp_path / "cap.bin") == ["aeris10"]
    with h5py.File(tmp_path / "gui.h5", "w") as h:
        g = h.create_group("frames").create_group("frame_000000")
        for k in ("range_doppler_i", "range_doppler_q", "detections"):
            g[k] = np.zeros((64, 32))
    assert D.guess_device(tmp_path / "gui.h5") == ["aeris10"]


def test_ae1_aeris10_sniff_after_leading_junk(tmp_path):
    """read_capture re-syncs past any junk, so the sniffer should too (e.g. 100 bytes
    left over from a USB reconnect before the first packet)."""
    rng = np.random.default_rng(4500)
    (tmp_path / "cap.bin").write_bytes(bytes(rng.integers(0, 256, 100, dtype=np.uint8)) + _aeris_stream())
    assert D.guess_device(tmp_path / "cap.bin") == ["aeris10"]


def test_v3_snr_db_is_rcs_spelling_consistent(tmp_path):
    ad = adapter_in("datasets_auto", name_hint="vod")
    d = tmp_path / "radar" / "training" / "velodyne"
    d.mkdir(parents=True)
    (d / "00000.bin").write_bytes(np.zeros((1, 7), "<f4").tobytes())
    fr = next(iter(D.open_recording(d / "00000.bin", device=ad.name)))
    assert fr.meta["snr_db_is"] == "rcs_dBsm"
