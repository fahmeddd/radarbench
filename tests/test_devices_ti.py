"""TI mmWave adapters: .cfg parsing, geometry, UART TLV decoding, DCA1000 raw + pipeline.

Byte streams are built here with ``struct`` straight from TI's documented
structs (independently of the decoder), then decoded and compared exactly.
"""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from radarbench.devices import get_device, list_devices, open_recording
from radarbench.devices import ti_mmwave as ti
from radarbench.pipeline import PipelineSettings, RadarPipeline
from radarbench.simulate import Target, simulate_frame
from radarbench.waveforms import FMCW, TDMMIMO, C

# A realistic xWR18xx / IWR6843ISK style configuration (3 TX TDM, TX order 1, 3, 2).
CFG_3TX = """% xwr18xx style profile
sensorStop
flushCfg
dfeDataOutputMode 1
channelCfg 15 7 0
adcCfg 2 1
adcbufCfg -1 0 1 1 1
profileCfg 0 77 7 6 60 0 0 60 1 256 5000 0 0 30
chirpCfg 0 0 0 0 0 0 0 1
chirpCfg 1 1 0 0 0 0 0 4
chirpCfg 2 2 0 0 0 0 0 2
frameCfg 0 2 32 0 100 1 0
lowPower 0 0
guiMonitor -1 1 1 0 0 0 1
cfarCfg -1 0 2 8 4 3 0 15 1
compRangeBiasAndRxChanPhase 0.0 1 0 -1 0 1 0 -1 0 1 0 -1 0 1 0 -1 0 1 0 -1 0 1 0 -1 0
sensorStart
"""

# xWR1642 style: 2 TX azimuth, 4 RX, complex.
CFG_2TX = """dfeDataOutputMode 1
channelCfg 15 3 0
adcCfg 2 1
adcbufCfg -1 0 1 1 1
profileCfg 0 77 100 6 60 0 0 29.982 1 128 4000 0 0 30
chirpCfg 0 0 0 0 0 0 0 1
chirpCfg 1 1 0 0 0 0 0 2
frameCfg 0 1 64 0 50 1 0
"""


# --------------------------------------------------------------------------
# .cfg parsing and TI's formulas
# --------------------------------------------------------------------------

def test_cfg_parse_fields_and_hand_calculations():
    c = ti.parse_cfg(CFG_3TX)
    assert c.rx_channels == [0, 1, 2, 3] and c.n_rx == 4
    assert c.tx_sequence == [0, 2, 1]  # TX1, TX3, TX2
    assert c.n_tx == 3 and c.n_loops == 32 and c.n_samples == 256
    assert c.complex_adc and c.adc_bits == 2 and c.adcbuf_fmt == 0
    p = c.profile
    assert (p.start_freq_ghz, p.idle_us, p.adc_start_us, p.ramp_end_us, p.slope_mhz_us) == (77, 7, 6, 60, 60)
    assert p.sample_rate_ksps == 5000 and p.rx_gain == 30
    # Hand calculations
    slope = 60e6 / 1e-6                      # 60 MHz/us
    fs, n = 5e6, 256
    b = slope * n / fs                       # 3.072 GHz swept while sampling
    assert c.range_resolution == pytest.approx(C / (2 * 3.072e9), rel=1e-12)   # 0.04879 m
    assert c.range_resolution == pytest.approx(0.048795, abs=1e-6)
    assert c.max_range == pytest.approx(fs * C / (2 * slope))                   # 12.49 m
    tc = (7 + 60) * 1e-6
    fc = 77e9 + slope * 6e-6                 # frequency at the first ADC sample
    lam = C / (fc + b / 2)  # velocity follows the centre of the sampled sweep
    assert c.fc == pytest.approx(77.36e9)
    assert c.velocity_resolution == pytest.approx(lam / (2 * 32 * 3 * tc), rel=1e-12)  # 0.2954 m/s
    # TI's tools quote 0.3013 m/s because they use the start frequency; the centre of the
    # 3.07 GHz sampled sweep is the physically correct one (about 2 % lower).
    assert c.velocity_resolution == pytest.approx(0.29539, abs=1e-4)
    assert c.max_velocity == pytest.approx(lam / (4 * 3 * tc))
    assert c.frame_period == pytest.approx(0.1)
    assert c.range_bias == 0.0 and len(c.rx_phase_comp) == 12
    assert c.rx_phase_comp[1] == -1 + 0j
    assert "lowPower" in c.commands and b == pytest.approx(c.sampled_bandwidth)


def test_cfg_waveform_matches_ti_numbers():
    c = ti.parse_cfg(CFG_3TX)
    wf = c.waveform(geometry="xwr1843boost")
    assert isinstance(wf, TDMMIMO) and wf.n_tx == 3 and wf.n_rx == 12
    assert wf.raw_shape == (4, 96, 256)
    assert wf.fc == pytest.approx(c.fc)
    assert wf.range_resolution == pytest.approx(c.range_resolution, rel=1e-12)
    assert wf.velocity_resolution == pytest.approx(c.velocity_resolution, rel=1e-12)
    assert wf.max_velocity == pytest.approx(c.max_velocity, rel=1e-12)
    assert wf.base.pri == pytest.approx(67e-6, rel=1e-12)  # idle + rampEnd
    assert wf.max_range == pytest.approx(c.max_range)
    # Virtual array in half wavelengths, TX order 1, 3, 2
    v = wf.positions / (C / wf.fc / 2)  # spacing is fixed at the design (start) frequency
    exp = [(-r, 0) for r in range(4)] + [(-4 - r, 0) for r in range(4)] + [(-2 - r, 1) for r in range(4)]
    assert np.allclose(v, exp)


def test_cfg_2tx_and_single_tx():
    c = ti.parse_cfg(CFG_2TX)
    wf = c.waveform(geometry="xwr1642boost")
    assert wf.n_tx == 2 and np.allclose(wf.positions[:, 0] / (C / wf.fc / 2), -np.arange(8))
    tc = 160e-6
    lam = C / (77e9 + 29.982e12 * 6e-6 + 0.5 * 29.982e12 * c.n_samples / c.sample_rate)  # centre of sampled sweep
    assert c.velocity_resolution == pytest.approx(lam / (2 * 64 * 2 * tc))
    one = ti.parse_cfg(CFG_2TX.replace("frameCfg 0 1 64", "frameCfg 0 0 64").replace("channelCfg 15 3", "channelCfg 3 1"))
    w1 = one.waveform()
    assert isinstance(w1, FMCW) and w1.n_rx == 2 and w1.raw_shape == (2, 64, 128)
    assert w1.pri == pytest.approx(tc)


def test_cfg_ant_geometry_and_phase_rot():
    # ISK values from TI's 3D people counting configuration details (TX order 1, 2, 3)
    cfg = CFG_3TX.replace("chirpCfg 1 1 0 0 0 0 0 4", "chirpCfg 1 1 0 0 0 0 0 2") \
                 .replace("chirpCfg 2 2 0 0 0 0 0 2", "chirpCfg 2 2 0 0 0 0 0 4")
    cfg += "antGeometry0 0 -1 -2 -3 -2 -3 -4 -5 -4 -5 -6 -7\nantGeometry1 -1 -1 -1 -1 0 0 0 0 -1 -1 -1 -1\n"
    cfg += "antPhaseRot 1 -1 1 -1 1 -1 1 -1 1 -1 1 -1\n"
    c = ti.parse_cfg(cfg)
    wf = c.waveform()
    g0 = np.array([0, -1, -2, -3, -2, -3, -4, -5, -4, -5, -6, -7])
    g1 = np.array([-1, -1, -1, -1, 0, 0, 0, 0, -1, -1, -1, -1])
    v = wf.positions / (C / wf.fc / 2)  # spacing is fixed at the design (start) frequency
    assert np.allclose(v[:, 0], g0) and np.allclose(v[:, 1] - v[0, 1], g1 - g1[0])
    # same as the preset with TX order 1,2,3
    wp = c.waveform(geometry="iwr6843isk")
    assert np.allclose(wp.positions, wf.positions - wf.positions[0])
    cal = c.channel_calibration()
    assert np.array_equal(cal, np.array([1, -1] * 6, dtype=complex))
    mirrored = c.waveform(azimuth_sign=-1)
    assert np.allclose(mirrored.positions[:, 0], -wf.positions[:, 0])


def test_cfg_l_sdk():
    cfg = """sensorStop 0
channelCfg 7 3 0
chirpComnCfg 8 0 0 256 1 55.0 2
chirpTimingCfg 6 32 0 47.95 59.75
frameCfg 2 0 200 64 250 0
sensorStart 0 0 0 0
"""
    with pytest.warns(UserWarning):  # burst period 200 us > 2 * chirp period
        c = ti.parse_cfg(cfg)
        wf = c.waveform()
    assert c.sdk == "mmwave-l-sdk" and c.n_rx == 3 and c.tx_sequence == [0, 1]
    fs = 100e6 / 8
    assert c.sample_rate == fs and c.n_samples == 256 and c.n_loops == 64
    assert c.profile.adc_start_us == pytest.approx(32 / fs * 1e6)
    assert c.fc == pytest.approx(59.75e9 + 47.95e12 * 32 / fs)
    assert c.range_resolution == pytest.approx(C / (2 * 47.95e12 * 256 / fs))
    assert c.velocity_resolution == pytest.approx(c.wavelength / (2 * 64 * 200e-6))
    assert not wf.complex_adc and wf.n_pulses == 64 and wf.pri == pytest.approx(200e-6)
    assert wf.velocity_resolution == pytest.approx(c.velocity_resolution)


def test_cfg_errors():
    bad = CFG_3TX.replace("chirpCfg 0 0 0 0 0 0 0 1", "chirpCfg 0 0 0 0 0 0 0 3")
    with pytest.raises(NotImplementedError):
        ti.parse_cfg(bad).waveform()
    with pytest.raises(ValueError, match="ends after the ramp"):
        ti.parse_cfg(CFG_3TX.replace("60 1 256 5000", "60 1 512 5000")).waveform()


# --------------------------------------------------------------------------
# UART TLV stream — encoders written from TI's documented structs
# --------------------------------------------------------------------------
MAGIC = bytes([0x02, 0x01, 0x04, 0x03, 0x06, 0x05, 0x08, 0x07])


def tlv(t, body):
    return struct.pack("<2I", t, len(body)) + body


def packet(tlvs, frame=7, ndet=0, version=0x03060000, platform=0xA1843, cycles=123456, sub=0,
           pad=True, header_len=40):
    body = b"".join(tlvs)
    total = header_len + len(body)
    if pad:
        total = (total + 31) // 32 * 32
    if header_len == 40:
        hdr = MAGIC + struct.pack("<8I", version, total, platform, frame, cycles, ndet, len(tlvs), sub)
    else:
        hdr = MAGIC + struct.pack("<7I", version, total, platform, frame, cycles, ndet, len(tlvs))
    return (hdr + body).ljust(total, b"\x0f")


PTS = [(1.0, 2.0, 0.5, -1.25), (-3.0, 4.0, 0.0, 2.5), (0.25, 8.0, -1.0, 0.0)]
SIDE = [(153, 45), (201, 60), (88, 12)]  # 0.1 dB units


def sdk3_packet(frame=7):
    pts = b"".join(struct.pack("<4f", *p) for p in PTS)
    side = b"".join(struct.pack("<2h", *s) for s in SIDE)
    rp = struct.pack("<4H", 512, 1024, 0, 2048)
    stats = struct.pack("<6I", 1000, 200, 30000, 15, 42, 7)
    temp = struct.pack("<2I10H", 1, 5555, 40, 41, 42, 43, 50, 51, 52, 45, 46, 47)
    return packet([tlv(1, pts), tlv(7, side), tlv(2, rp), tlv(6, stats), tlv(9, temp)], frame=frame, ndet=3)


def test_uart_sdk3_exact_decode():
    fr = ti.decode_packet(sdk3_packet())
    assert fr.frame_number == 7 and fr.num_detected == 3 and fr.sdk_version == (3, 6, 0, 0)
    assert fr.tlv_types == [1, 7, 2, 6, 9]
    a = np.array(PTS)
    assert np.array_equal(fr.points["x"], a[:, 0]) and np.array_equal(fr.points["doppler"], a[:, 3])
    assert np.allclose(fr.points["snr_db"], [15.3, 20.1, 8.8]) and np.allclose(fr.points["noise_db"], [4.5, 6.0, 1.2])
    assert np.array_equal(fr.extras["range_profile_q9"], [512, 1024, 0, 2048])
    assert fr.extras["range_profile_db"][1] == pytest.approx(2 * 20 * math.log10(2))
    assert fr.extras["stats"]["active_frame_cpu_load_pct"] == 42
    assert fr.extras["temperature"]["tx_c"] == (50, 51, 52) and fr.extras["temperature"]["time_ms"] == 5555
    pc = ti.to_pointcloud(fr, t=1.5)
    assert np.allclose(pc.range, np.linalg.norm(a[:, :3], axis=1))
    assert np.allclose(pc.azimuth_deg, np.degrees(np.arctan2(a[:, 0], a[:, 1])))
    assert np.allclose(pc.elevation_deg, np.degrees(np.arctan2(a[:, 2], np.hypot(a[:, 0], a[:, 1]))))
    assert np.array_equal(pc.velocity, a[:, 3]) and np.all(pc.frame == 7) and np.all(pc.time == 1.5)
    flip = ti.to_pointcloud(fr, doppler_sign=-1, x_sign=-1)
    assert np.array_equal(flip.velocity, -a[:, 3]) and np.array_equal(flip.x, -a[:, 0])


def test_uart_heatmaps_with_cfg():
    c = ti.parse_cfg(CFG_3TX)  # range FFT 256, Doppler FFT 32
    nr, nd = 256, 32
    hm = (np.arange(nr * nd) % 65535).astype("<u2")
    az = np.arange(nr * 8 * 2, dtype="<i2")  # (imag, real) pairs, 8 azimuth virtual antennas
    pkt = packet([tlv(5, hm.tobytes()), tlv(4, az.tobytes())], ndet=0)
    fr = ti.decode_packet(pkt, cfg=c)
    m = fr.extras["range_doppler_heatmap"]
    assert m.shape == (nr, nd) and m[3, 5] == 3 * nd + 5
    z = fr.extras["azimuth_heatmap"]
    assert z.shape == (nr, 8) and z[0, 0] == 1 + 0j and z[0, 1] == 3 + 2j
    f = ti._frame_from_tiframe(fr, c, 0.0, 1, 1)
    assert f.rd.shape == (nd, nr) and f.rd_axes["dims"] == ("doppler", "range")
    assert np.all(np.diff(f.rd_axes["velocity"]) > 0)
    assert f.rd_axes["velocity"][nd // 2] == 0 and f.rd[nd // 2, 3] == m[3, 0]  # zero-Doppler row in the middle
    assert f.rd_axes["range"][1] == pytest.approx(c.sample_rate / nr * C / (2 * c.slope))


def test_uart_legacy_sdk2_qformat_points():
    q = 9
    objs = [(10, -3, 900, 512, 2048, -256), (40, 5, 1200, -1024, 4096, 0)]
    body = struct.pack("<2H", len(objs), q) + b"".join(struct.pack("<HhHhhh", *o) for o in objs)
    c = ti.parse_cfg(CFG_3TX)
    fr = ti.decode_packet(packet([tlv(1, body)], ndet=2, version=0x02010000), cfg=c)
    assert np.allclose(fr.points["x"], [1.0, -2.0]) and np.allclose(fr.points["y"], [4.0, 8.0])
    assert np.allclose(fr.points["z"], [-0.5, 0.0])
    assert np.array_equal(fr.points["range_idx"], [10, 40])
    assert np.allclose(fr.points["doppler"], np.array([-3, 5]) * c.velocity_resolution)
    # one-object legacy packet (16 bytes, same as one float point) must stay legacy for SDK 2.x
    one = struct.pack("<2H", 1, q) + struct.pack("<HhHhhh", *objs[0])
    f1 = ti.decode_packet(packet([tlv(1, one)], ndet=1, version=0x02010000))
    assert f1.points["x"][0] == 1.0 and math.isnan(f1.points["doppler"][0])
    # 36-byte SDK 1.x header
    f2 = ti.decode_packet(packet([tlv(1, body)], ndet=2, version=0x01020000, header_len=36), cfg=c)
    assert f2.subframe == 0 and np.allclose(f2.points["y"], [4.0, 8.0])


def test_uart_lsdk_fixed_point_and_targets():
    units = struct.pack("<4f2H", 0.00390625, 0.0078125, 0.5, 0.25, 2, 1)
    pts = [(256, 1024, -128, -64, 30, 8), (-512, 2048, 0, 128, 40, 4), (0, 512, 256, 0, 10, 2)]
    body = units + b"".join(struct.pack("<4h2B", *p) for p in pts)
    tgt = struct.pack("<I9f16f2f", 3, 1.0, 2.0, 0.5, 0.1, -0.2, 0.0, 0, 0, 0, *([0.0] * 16), 2.5, 0.9)
    idx = bytes([3, 3, 255])
    fr = ti.decode_packet(packet([tlv(301, body), tlv(308, tgt), tlv(309, idx)], ndet=3, version=0x05040000))
    a = np.array(pts, float)
    assert np.allclose(fr.points["x"], a[:, 0] / 256) and np.allclose(fr.points["doppler"], a[:, 3] / 128)
    assert np.allclose(fr.points["snr_db"], a[:, 4] * 0.5) and np.allclose(fr.points["noise_db"], a[:, 5] * 0.25)
    assert fr.extras["num_points_major_minor"] == (2, 1)
    t0 = fr.extras["targets"][0]
    assert t0["id"] == 3 and t0["y"] == 2.0 and t0["vy"] == pytest.approx(-0.2) and t0["confidence"] == pytest.approx(0.9)
    assert list(fr.extras["target_index"]) == [3, 3, 255]


def test_uart_compressed_spherical_points_and_tracker():
    units = struct.pack("<5f", 0.01, 0.01, 0.05, 0.0025, 0.04)
    pts = [(10, -20, -30, 2000, 500), (0, 30, 40, 1200, 250)]
    body = units + b"".join(struct.pack("<bbhHH", *p) for p in pts)
    tgt = struct.pack("<I9f16f2f", 1, 0.5, 3.0, 1.0, 0, 0.4, 0, 0, 0, 0, *([0.0] * 16), 1.0, 0.8)
    hgt = struct.pack("<I2f", 1, 1.7, 0.1)
    fr = ti.decode_packet(packet([tlv(1020, body), tlv(1010, tgt), tlv(1011, bytes([1, 255])),
                                  tlv(1012, hgt), tlv(1021, struct.pack("<I", 1))], ndet=2))
    r = np.array([2000, 1200]) * 0.0025
    az = np.array([-20, 30]) * 0.01
    el = np.array([10, 0]) * 0.01
    assert np.allclose(fr.points["x"], r * np.cos(el) * np.sin(az))
    assert np.allclose(fr.points["y"], r * np.cos(el) * np.cos(az))
    assert np.allclose(fr.points["z"], r * np.sin(el))
    assert np.allclose(fr.points["doppler"], [-1.5, 2.0]) and np.allclose(fr.points["snr_db"], [20.0, 10.0])
    pc = ti.to_pointcloud(fr)
    assert np.allclose(pc.range, r) and np.allclose(pc.azimuth_deg, np.degrees(az))
    assert np.allclose(pc.elevation_deg, np.degrees(el))
    assert fr.extras["targets"][0]["y"] == 3.0 and fr.extras["target_height"][0]["max_z"] == pytest.approx(1.7)
    assert fr.extras["presence"] == 1


def test_uart_stream_resync_partial_and_chunking():
    p1, p2, p3, p4 = (sdk3_packet(frame=k) for k in (1, 2, 3, 4))
    truncated = p2[:50] + p2[90:]  # bytes lost on the serial line inside packet 2
    stream = b"\x07\x00garbage" + MAGIC[:5] + p1 + truncated + p3 + b"\x01\x02junk" + p4 + p1[:30]
    rng = np.random.default_rng(0)
    parser = ti.TLVStreamParser()
    got = []
    i = 0
    while i < len(stream):  # random chunk sizes, including 1 byte
        n = int(rng.integers(1, 40))
        got += parser.feed(stream[i: i + n])
        i += n
    got += parser.flush()
    assert [f.frame_number for f in got] == [1, 3, 4]
    assert parser.bad_packets >= 1 and parser.bytes_skipped > 0
    for f in got:
        assert np.array_equal(f.points["y"], np.array(PTS)[:, 1])


def test_uart_adapter_from_file(tmp_path):
    path = tmp_path / "capture_uart.bin"
    path.write_bytes(b"".join(sdk3_packet(frame=k) for k in (10, 11, 12)))
    assert "ti-uart" in [d[0] for d in list_devices()]
    frames = list(open_recording(path, device="ti-uart", cfg=CFG_3TX))
    assert len(frames) == 3
    f = frames[1]
    assert f.meta["frame_number"] == 11 and "device_convention" in f.meta
    assert f.t == pytest.approx(0.1)  # frame period 100 ms from the cfg
    assert len(f.points) == 3 and np.allclose(f.points.snr_db, [15.3, 20.1, 8.8])
    neg = next(iter(get_device("ti-uart").open(path.read_bytes(), doppler_sign=-1)))
    assert np.array_equal(neg.points.velocity, -np.array(PTS)[:, 3])


# --------------------------------------------------------------------------
# DCA1000 raw
# --------------------------------------------------------------------------

def test_dca1000_byte_layout_by_hand(tmp_path):
    """2 RX, 1 TX, 2 chirps, 2 samples: words are I0 I1 Q0 Q1 per pair, chirp > rx > sample."""
    cfg = CFG_2TX.replace("channelCfg 15 3", "channelCfg 3 1").replace("frameCfg 0 1 64", "frameCfg 0 0 2") \
                 .replace("29.982 1 128 4000", "29.982 1 2 4000")
    words = []
    for ch in range(2):
        for rx in range(2):
            i = [100 * ch + 10 * rx + s for s in range(2)]
            q = [-(100 * ch + 10 * rx + s) - 1 for s in range(2)]
            words += [i[0], i[1], q[0], q[1]]
    p = tmp_path / "adc_data.bin"
    p.write_bytes(struct.pack(f"<{len(words)}h", *words))
    fr = list(open_recording(p, device="ti-dca1000", cfg=cfg))
    assert len(fr) == 1 and fr[0].raw.shape == (2, 2, 2)
    for ch in range(2):
        for rx in range(2):
            for s in range(2):
                v = 100 * ch + 10 * rx + s
                assert fr[0].raw[rx, ch, s] == v - 1j * (v + 1)
    assert fr[0].meta["frame_number"] == 0 and fr[0].waveform.raw_shape == (2, 2, 2)


def _roundtrip(tmp_path, cfg, targets, geometry=None, n_frames=2, seed=1, **kw):
    c = ti.parse_cfg(cfg)
    wf = c.waveform(geometry=geometry)
    words = np.concatenate([ti.encode_dca1000(simulate_frame(wf, targets, rng=seed + k) * 16, c.n_tx)
                            for k in range(n_frames)])
    p = tmp_path / "adc_data.bin"
    words.tofile(p)
    frames = list(open_recording(p, device="ti-dca1000", cfg=cfg, geometry=geometry, **kw))
    assert len(frames) == n_frames
    pipe = RadarPipeline(frames[0].waveform, PipelineSettings(max_detections=8))
    return c, [pipe.process(f.raw) for f in frames]


@pytest.mark.parametrize("tgt", [Target(range=5.0, velocity=1.3, angle_deg=12.0, snr_db=5),
                                 Target(range=8.2, velocity=-2.1, angle_deg=-20.0, snr_db=5)])
def test_dca1000_3tx_pipeline_range_velocity_angle(tmp_path, tgt):
    c, results = _roundtrip(tmp_path, CFG_3TX, [tgt], geometry="xwr1843boost")
    for res in results:
        d = max(res.detections, key=lambda x: x.snr_db)
        assert abs(d.range - tgt.range) < c.range_resolution
        assert abs(d.velocity - tgt.velocity) < c.velocity_resolution / 2  # Doppler vs truth, sign included
        assert abs(d.angle_deg - tgt.angle_deg) < 3.0
        assert abs(d.elevation_deg) < 8.0


def test_dca1000_2tx_and_iq_swap(tmp_path):
    tgt = Target(range=6.0, velocity=0.9, angle_deg=-10.0, snr_db=3)
    c, results = _roundtrip(tmp_path, CFG_2TX, [tgt], geometry="xwr1642boost", n_frames=1)
    d = max(results[0].detections, key=lambda x: x.snr_db)
    assert abs(d.range - 6.0) < c.range_resolution and abs(d.velocity - 0.9) < c.velocity_resolution / 2
    assert abs(d.angle_deg + 10.0) < 3.0
    # conjugate=True on correctly-ordered data mirrors range (beat at -f) and flips Doppler
    _, res2 = _roundtrip(tmp_path, CFG_2TX, [tgt], geometry="xwr1642boost", n_frames=1, conjugate=True)
    d2 = max(res2[0].detections, key=lambda x: x.snr_db)
    assert abs(d2.range - (c.max_range - 6.0)) < 2 * c.range_resolution
    assert abs(d2.velocity + 0.9) < c.velocity_resolution


def test_dca1000_needs_cfg(tmp_path):
    p = tmp_path / "adc_data.bin"
    p.write_bytes(b"\x00" * 64)
    with pytest.raises(ValueError, match="cfg"):
        list(open_recording(p, device="ti-dca1000"))
    real = CFG_3TX.replace("adcCfg 2 1", "adcCfg 2 0")
    with pytest.raises(NotImplementedError):
        list(open_recording(p, device="ti-dca1000", cfg=real))


def test_adapters_registered():
    for name, kind in (("ti-uart", "points"), ("ti-dca1000", "raw")):
        a = get_device(name)
        assert a.kind == kind and a.hardware_verified is (name == "ti-dca1000") and a.vendor_docs


def test_dca1000_doppler_sign_flips_only_velocity(tmp_path):
    tgt = Target(range=7.3, velocity=2.2, angle_deg=18.0, snr_db=5)
    c, base = _roundtrip(tmp_path, CFG_3TX, [tgt], geometry="xwr1843boost", n_frames=1)
    _, flip = _roundtrip(tmp_path, CFG_3TX, [tgt], geometry="xwr1843boost", n_frames=1, doppler_sign=-1)
    d0 = max(base[0].detections, key=lambda x: x.snr_db)
    d1 = max(flip[0].detections, key=lambda x: x.snr_db)
    assert abs(d1.range - d0.range) < 1e-9
    assert abs(d1.velocity + tgt.velocity) < c.velocity_resolution / 2
    assert abs(d1.angle_deg - tgt.angle_deg) < 3.0 and abs(d1.elevation_deg) < 8.0


def test_default_geometry_follows_ti_convention():
    c = ti.parse_cfg(CFG_3TX)
    tx_order_123 = ti.parse_cfg(CFG_3TX.replace("chirpCfg 1 1 0 0 0 0 0 4", "chirpCfg 1 1 0 0 0 0 0 2")
                                .replace("chirpCfg 2 2 0 0 0 0 0 2", "chirpCfg 2 2 0 0 0 0 0 4"))
    w = c.waveform()
    v = w.positions[:, 0] / (C / w.fc / 2)
    assert np.allclose(v, -np.arange(12))  # default: decreasing with RX index and TX slot
    assert np.allclose(c.waveform(geometry="xwr1843boost").positions[:4], w.positions[:4])
    assert np.allclose(tx_order_123.waveform(azimuth_sign=-1).positions[:, 0], -w.positions[:, 0])


def test_uart_point_count_mismatch_uses_tlv_length():
    pts = b"".join(struct.pack("<4f", *p) for p in PTS)
    with pytest.warns(UserWarning, match="numDetectedObj"):
        fr = ti.decode_packet(packet([tlv(1, pts)], ndet=5))
    assert len(fr.points["x"]) == 3
    one = struct.pack("<4f", *PTS[0])  # 16 bytes also fits the legacy test, but SDK 3.x -> floats
    with pytest.warns(UserWarning):
        f1 = ti.decode_packet(packet([tlv(1, one)], ndet=0))
    assert f1.points["doppler"][0] == PTS[0][3]


def test_dca1000_design_freq_reaches_geometry(tmp_path):
    """TI-5: design_freq sets the physical antenna spacing (lambda/2 at that frequency).
    Positions must scale by fc / design_freq; range and velocity must not change."""
    p = tmp_path / "adc_data.bin"
    ti.encode_dca1000(np.zeros((4, 96, 256), complex), 3).tofile(p)
    (a,) = list(open_recording(p, device="ti-dca1000", cfg=CFG_3TX))
    (b,) = list(open_recording(p, device="ti-dca1000", cfg=CFG_3TX, design_freq=60e9))
    assert np.allclose(b.waveform.positions, a.waveform.positions * a.waveform.fc / 60e9)
    assert b.waveform.positions[1, 0] == pytest.approx(-C / 60e9 / 2)  # half a 60 GHz wavelength
    assert b.waveform.velocity_resolution == a.waveform.velocity_resolution
