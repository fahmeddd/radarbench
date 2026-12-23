"""Compact commercial sensors: Acconeer A121, Infineon BGT60, OmniPreSense OPS24x.

Every byte/text vector is built here from the documented format (not with the
adapters' own writers, except where noted as a round trip), decoded through
the public adapter API, and checked exactly. For the raw-data sensors a
target is simulated with radarbench, encoded in the device format, decoded, run
through RadarPipeline, and its range AND velocity are checked against truth.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import types

import numpy as np
import pytest

import radarbench as orad
from radarbench.devices import acconeer as A
from radarbench.devices import get_device, list_devices, open_recording
from radarbench.devices import infineon as I
from radarbench.devices import omnipresense as O
from radarbench.waveforms.base import C


def strongest(res):
    assert res.detections, "no detection"
    return max(res.detections, key=lambda d: d.snr_db)


def test_registered_kinds():
    names = {n: k for n, k, _ in list_devices()}
    assert names["acconeer-a121"] == "raw"
    assert names["infineon-bgt60"] == "raw"
    assert names["infineon-bgt60-fifo"] == "raw"
    assert names["omnipresense-ops"] == "speed"
    for n in ("acconeer-a121", "infineon-bgt60", "infineon-bgt60-fifo", "omnipresense-ops"):
        a = get_device(n)
        assert a.hardware_verified is False and a.vendor_docs


# ===========================================================================
# Acconeer A121
# ===========================================================================

SENSOR_CONFIG = {  # SensorConfig.to_dict() layout, enums by name (EntityJSONEncoder)
    "sweep_rate": 2000.0, "frame_rate": 10.0, "continuous_sweep_mode": False, "double_buffering": False,
    "inter_frame_idle_state": "DEEP_SLEEP", "inter_sweep_idle_state": "READY", "sweeps_per_frame": 64,
    "subsweeps": [{"start_point": 160, "num_points": 80, "step_length": 4, "profile": "PROFILE_1", "hwaas": 8,
                   "receiver_gain": 16, "enable_tx": True, "enable_loopback": False, "phase_enhancement": False,
                   "iq_imbalance_compensation": False, "prf": "PRF_15_6_MHz"}],
}
BASE_STEP = 2.4993e-3


def _metadata(cfg, max_sweep_rate=5000.0):
    lens = [s["num_points"] for s in cfg["subsweeps"]]
    offs = [int(sum(lens[:i])) for i in range(len(lens))]
    return {"frame_data_length": sum(lens) * cfg["sweeps_per_frame"], "sweep_data_length": sum(lens),
            "subsweep_data_offset": offs, "subsweep_data_length": lens, "calibration_temperature": 31,
            "tick_period": 100, "base_step_length_m": BASE_STEP, "max_sweep_rate": max_sweep_rate}


def _write_h5_by_hand(path, frames_struct, cfg, md, ticks, tps=1_000_000, sensor_id=1, old_layout=False):
    """Independent writer following the documented A121 HDF5 layout."""
    h5py = pytest.importorskip("h5py")
    sdt = h5py.special_dtype(vlen=str)
    with h5py.File(path, "w") as f:
        f.create_dataset("generation", data="a121", dtype=sdt)
        f.create_dataset("server_info", data=json.dumps({"rss_version": "a121-v1.5.0", "sensor_count": 1,
                                                         "ticks_per_second": tps, "sensor_infos": {}}), dtype=sdt)
        s = f.create_group("session" if old_layout else "sessions/session_0")
        s.create_dataset("session_config", data=json.dumps(
            {"groups": [{str(sensor_id): cfg}], "extended": False, "update_rate": None}), dtype=sdt)
        e = s.create_group("group_0/entry_0")
        e.create_dataset("sensor_id", data=sensor_id)
        e.create_dataset("metadata", data=json.dumps(md), dtype=sdt)
        r = e.create_group("result")
        r.create_dataset("frame", data=frames_struct)
        r.create_dataset("tick", data=np.asarray(ticks, dtype=np.int64))
        r.create_dataset("temperature", data=np.array([30, 31, 32][: len(ticks)], dtype=np.int16))
        r.create_dataset("data_saturated", data=np.array([False, True, False][: len(ticks)]))
        r.create_dataset("frame_delayed", data=np.zeros(len(ticks), bool))
        r.create_dataset("calibration_needed", data=np.zeros(len(ticks), bool))


def test_a121_int16_complex_bytes_exact():
    vals = [(1, -2), (32767, -32768), (-300, 1234), (0, 7)]
    buf = b"".join(struct.pack("<hh", re, im) for re, im in vals)  # {real:int16, imag:int16} little-endian
    arr = np.frombuffer(buf, dtype=A.INT16_COMPLEX)
    z = A.int16_complex_to_complex(arr)
    assert z.tolist() == [complex(re, im) for re, im in vals]
    assert A.complex_to_int16_complex(z).tobytes() == buf
    assert A.complex_to_int16_complex(np.array([1e6 - 1e6j]))[0].tolist() == (32767, -32768)  # clipped


def test_a121_h5_decode_exact(tmp_path):
    pytest.importorskip("h5py")
    cfg = json.loads(json.dumps(SENSOR_CONFIG))
    cfg["sweeps_per_frame"] = 3
    cfg["subsweeps"][0]["num_points"] = 5
    md = _metadata(cfg)
    rng = np.random.default_rng(0)
    raw = rng.integers(-32768, 32768, size=(2, 3, 5, 2), dtype=np.int16)
    frames = np.empty((2, 3, 5), dtype=A.INT16_COMPLEX)
    frames["real"], frames["imag"] = raw[..., 0], raw[..., 1]
    for old in (False, True):
        p = tmp_path / f"rec{int(old)}.h5"
        _write_h5_by_hand(p, frames, cfg, md, ticks=[1000, 101000], old_layout=old)
        assert get_device("acconeer-a121").matches(p)
        out = list(open_recording(p, device="acconeer-a121"))
        assert len(out) == 2
        for k, fr in enumerate(out):
            assert fr.raw.shape == (1, 3, 5)
            assert np.array_equal(fr.raw[0].real, raw[k, ..., 0]) and np.array_equal(fr.raw[0].imag, raw[k, ..., 1])
            assert fr.meta["frame_number"] == k and "device_convention" in fr.meta
        assert out[0].t == 0.0 and out[1].t == pytest.approx(0.1)  # (101000 - 1000) / 1e6 ticks/s
        assert out[1].meta["data_saturated"] is True and out[1].meta["temperature"] == 31
        wf = out[0].waveform
        assert np.allclose(wf.range_axis(), (160 + 4 * np.arange(5)) * BASE_STEP, rtol=0, atol=1e-15)
        assert wf.pri == 1 / 2000.0 and wf.n_pulses == 3 and wf.profile == 1
        assert wf.max_range == pytest.approx(C / (2 * 15.6e6))
        conj = list(open_recording(p, device="acconeer-a121", doppler_sign=-1))
        assert np.array_equal(conj[0].raw, np.conj(out[0].raw))


def test_a121_rejects_other_h5(tmp_path):
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "other.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("x", data=[1, 2, 3])
    assert not get_device("acconeer-a121").matches(p)


def test_a121_axes_and_sweep_rate_fallback():
    cfg = json.loads(json.dumps(SENSOR_CONFIG))
    r, v = A.a121_axes(cfg, _metadata(cfg))
    assert len(r) == 80 and r[0] == pytest.approx(160 * BASE_STEP)
    lam = C / 60.5e9
    assert np.diff(v)[0] == pytest.approx(lam * 2000 / (2 * 64))
    assert np.all(np.diff(v) > 0)
    cfg["sweep_rate"] = None  # "as fast as possible" -> metadata max_sweep_rate
    wf = A.sensor_config_to_waveform(cfg, _metadata(cfg, max_sweep_rate=4321.0))
    assert wf.sweep_rate == 4321.0
    with pytest.raises(ValueError):
        A.sensor_config_to_waveform(cfg, {})


@pytest.mark.parametrize("v_true", [0.9, -0.6])
def test_a121_simulate_encode_decode_pipeline(tmp_path, v_true):
    pytest.importorskip("h5py")
    md = _metadata(SENSOR_CONFIG)
    wf = A.sensor_config_to_waveform(SENSOR_CONFIG, md)
    tgt = orad.Target(0.83, v_true, snr_db=10)
    frames, truth = [], []
    for _t, raw, tr in orad.simulate_scene(wf, [tgt], 3, 0.1, rng=1):
        frames.append(raw[0] * 30.0)  # 30 counts per unit noise -> int16 quantisation negligible
        truth.append(tr[0])
    p = tmp_path / "sim.h5"
    A.write_a121_record(p, np.array(frames), SENSOR_CONFIG, md, ticks=np.arange(3) * 100_000)
    for k, fr in enumerate(open_recording(p, device="acconeer-a121")):
        d = strongest(orad.RadarPipeline(fr.waveform).process(fr.raw))
        assert abs(d.range - truth[k].range) < 0.25 * wf.range_resolution, (d.range, truth[k].range)
        assert abs(d.velocity - v_true) < 0.5 * wf.velocity_resolution, (d.velocity, v_true)
        assert fr.t == pytest.approx(0.1 * k)
    fr = next(iter(open_recording(p, device="acconeer-a121", doppler_sign=-1)))
    d = strongest(orad.RadarPipeline(fr.waveform).process(fr.raw))
    assert abs(d.velocity + v_true) < 0.5 * wf.velocity_resolution


def test_a121_subsweep_selection(tmp_path):
    pytest.importorskip("h5py")
    cfg = json.loads(json.dumps(SENSOR_CONFIG))
    cfg["sweeps_per_frame"] = 2
    cfg["subsweeps"] = [dict(cfg["subsweeps"][0], num_points=3, start_point=100),
                        dict(cfg["subsweeps"][0], num_points=2, start_point=400, step_length=8)]
    md = _metadata(cfg)
    z = (np.arange(2 * 5) + 1j * np.arange(2 * 5)).reshape(1, 2, 5)
    p = tmp_path / "ss.h5"
    _write_h5_by_hand(p, A.complex_to_int16_complex(z), cfg, md, ticks=[0])
    f1 = next(iter(open_recording(p, device="acconeer-a121", subsweep=1)))
    assert np.array_equal(f1.raw[0], z[0][:, 3:5])
    assert np.allclose(f1.waveform.range_axis(), (400 + 8 * np.arange(2)) * BASE_STEP)


# ===========================================================================
# Infineon BGT60
# ===========================================================================

IFX_CFG = {"device_config": {"fmcw_single_shape": {  # README of Infineon/sensor-xensiv-bgt60trxx
    "rx_antennas": [1, 2, 3], "tx_antennas": [1], "tx_power_level": 31, "if_gain_dB": 33,
    "lower_frequency_Hz": 58.5e9, "upper_frequency_Hz": 62.5e9, "num_chirps_per_frame": 64,
    "num_samples_per_chirp": 64, "chirp_repetition_time_s": 3e-4, "frame_repetition_time_s": 0.05,
    "sample_rate_Hz": 2e6}}}


def test_bgt60_config_forms_agree():
    a = I.bgt60_waveform(IFX_CFG)
    sdk = {"frame_repetition_time_s": 0.05, "chirp_repetition_time_s": 3e-4, "num_chirps": 64,
           "chirp": {"start_frequency_Hz": 58.5e9, "end_frequency_Hz": 62.5e9, "sample_rate_Hz": 2e6,
                     "num_samples": 64, "rx_mask": 7, "tx_mask": 1}}
    b = I.bgt60_waveform(sdk)
    hdr = ("#define P1_XENSIV_BGT60TRXX_CONF_START_FREQ_HZ (58500000000)\n"
           "#define P1_XENSIV_BGT60TRXX_CONF_END_FREQ_HZ (62500000000)\n"
           "#define P1_XENSIV_BGT60TRXX_CONF_NUM_SAMPLES_PER_CHIRP (64)\n"
           "#define P1_XENSIV_BGT60TRXX_CONF_NUM_CHIRPS_PER_FRAME (64)\n"
           "#define P1_XENSIV_BGT60TRXX_CONF_NUM_RX_ANTENNAS (3)\n"
           "#define P1_XENSIV_BGT60TRXX_CONF_SAMPLE_RATE (2000000)\n"
           "#define P1_XENSIV_BGT60TRXX_CONF_CHIRP_REPETITION_TIME_S (0.0003)\n"
           "#define P1_XENSIV_BGT60TRXX_CONF_FRAME_REPETITION_TIME_S (0.05)\n")
    c = I.bgt60_waveform(I.parse_configurator_header(hdr, preset="P1_"))
    for w in (a, b, c):
        assert (w.fc, w.bandwidth, w.sample_rate, w.n_samples, w.n_chirps, w.n_rx) == (58.5e9, 4e9, 2e6, 64, 64, 3)
        assert w.chirp_duration == pytest.approx(32e-6) and w.pri == pytest.approx(3e-4)
        assert w.complex_adc is False
        assert w.range_resolution == pytest.approx(C / (2 * 4e9))
    assert I.normalize_config(IFX_CFG)["rx_antennas"] == [1, 2, 3]
    assert I.normalize_config({**sdk, "chirp": {**sdk["chirp"], "rx_mask": 5}})["rx_antennas"] == [1, 3]
    with pytest.raises(ValueError):
        I.normalize_config({"device_config": {"fmcw_scene": {}}})


def test_bgt60_packed12_bytes_exact():
    # 12-bit words MSB-first: 0xABC, 0x123 -> AB C1 23 ; 0xFFF, 0x000 -> FF F0 00
    buf = bytes([0xAB, 0xC1, 0x23, 0xFF, 0xF0, 0x00])
    assert I.unpack12(buf).tolist() == [0xABC, 0x123, 0xFFF, 0x000]
    assert I.pack12([0xABC, 0x123, 0xFFF, 0x000]) == buf
    with pytest.raises(ValueError):
        I.unpack12(b"\x00\x01")


def test_bgt60_fifo_order_exact(tmp_path):
    n_rx, n_ch, n_s, n_fr = 2, 2, 3, 2
    # FIFO order: for each frame, chirp, sample -> all receivers (receivers fastest)
    code = lambda f, r, c, s: 1000 * f + 100 * r + 10 * c + s  # noqa: E731
    seq = [code(f, r, c, s) for f in range(n_fr) for c in range(n_ch) for s in range(n_s) for r in range(n_rx)]
    cfg = {"start_frequency_Hz": 60e9, "end_frequency_Hz": 61e9, "sample_rate_Hz": 1e6, "num_samples": n_s,
           "num_chirps": n_ch, "rx_mask": 3, "chirp_repetition_time_s": 1e-4, "frame_repetition_time_s": 0.01}
    (tmp_path / "dump.json").write_text(json.dumps(cfg))
    (tmp_path / "dump.raw.bin").write_bytes(struct.pack(f"<{len(seq)}H", *seq))
    out = list(open_recording(tmp_path / "dump.raw.bin", device="infineon-bgt60-fifo", remove_dc=False))
    assert len(out) == n_fr
    for f, fr in enumerate(out):
        expect = np.array([[[code(f, r, c, s) for s in range(n_s)] for c in range(n_ch)] for r in range(n_rx)])
        assert np.array_equal(fr.raw, expect)
        assert fr.t == pytest.approx(0.01 * f) and fr.meta["frame_number"] == f
    # same samples, packed 12-bit
    (tmp_path / "dumpp.json").write_text(json.dumps(cfg))
    (tmp_path / "dumpp.raw.bin").write_bytes(I.pack12(seq))
    outp = list(open_recording(tmp_path / "dumpp.raw.bin", device="infineon-bgt60-fifo", packed=True,
                               remove_dc=False))
    assert all(np.array_equal(a.raw, b.raw) for a, b in zip(out, outp))
    # offset removal: one constant per receiver over the frame (never per chirp)
    dc = next(iter(open_recording(tmp_path / "dump.raw.bin", device="infineon-bgt60-fifo")))
    assert np.allclose(dc.raw, out[0].raw - out[0].raw.mean(axis=(1, 2), keepdims=True))


def test_bgt60_offset_removal_no_ghost(tmp_path):
    """High-SNR target whose beat is not bin-centred: per-chirp mean removal would put a ghost at 0 m
    with negated velocity; the per-receiver constant must not."""
    from radarbench import FMCW
    cfg = {"start_frequency_Hz": 60e9, "end_frequency_Hz": 60.5e9, "sample_rate_Hz": 2e6, "num_samples": 128,
           "num_chirps": 64, "rx_mask": 1, "chirp_repetition_time_s": 3e-4, "frame_repetition_time_s": 0.05}
    wf = I.bgt60_waveform(cfg)
    assert isinstance(wf, FMCW)
    y = orad.simulate_frame(wf, [orad.Target(1.5, 1.2, snr_db=50)], rng=3)
    np.save(tmp_path / "hi.npy", I.quantize12(y, 4.0))
    (tmp_path / "hi.json").write_text(json.dumps(cfg))
    fr = next(iter(open_recording(tmp_path / "hi.npy", device="infineon-bgt60")))
    res = orad.RadarPipeline(fr.waveform).process(fr.raw)
    d = strongest(res)
    assert abs(d.range - 1.5 - 1.2 * wf.dwell_time / 2) < wf.range_resolution
    assert abs(d.velocity - 1.2) < 0.5 * wf.velocity_resolution
    # Compare map POWER, not CFAR snr_db (which saturates near 21 dB here, so a "20 dB below"
    # rule sat ~1 dB above noise and failed on 40 % of seeds). The ghost of per-chirp mean
    # removal lands at ~0 m with the negated velocity (INF-1): about -37 dB here, after the Hann
    # range window. A real-ADC beat also has a faint mirror image there, leaking through the
    # window at -67..-75 dB (150 seeds); anything above -50 dB means offset removal is wrong.
    def ghost_db(r):
        cells = (np.abs(r.velocity_axis + 1.2) < 1.5 * wf.velocity_resolution)[:, None] & (r.range_axis < 0.2)[None]
        return 10 * np.log10(r.power[cells].max() / r.power.max())

    assert ghost_db(res) < -50, ghost_db(res)
    per_chirp = fr.raw - fr.raw.mean(axis=-1, keepdims=True)  # the INF-1 bug, to prove the check bites
    assert ghost_db(orad.RadarPipeline(fr.waveform).process(per_chirp)) > -45


def _simulate_bgt60(v_true, n_frames=3, r0=0.8, az=10.0):
    wf = I.bgt60_waveform(IFX_CFG)
    tgt = orad.Target(r0, v_true, angle_deg=az, snr_db=5)
    codes, truth = [], []
    for _t, raw, tr in orad.simulate_scene(wf, [tgt], n_frames, 0.05, rng=2):
        codes.append(I.quantize12(raw, 40.0))  # 40 codes per unit noise around mid-scale 2048
        truth.append(tr[0])
    return wf, np.array(codes), truth


@pytest.mark.parametrize("v_true", [-1.1, 1.6])
def test_bgt60_simulate_encode_decode_pipeline(tmp_path, v_true):
    wf, codes, truth = _simulate_bgt60(v_true)
    np.save(tmp_path / "rec.npy", codes)
    (tmp_path / "rec.json").write_text(json.dumps(IFX_CFG))
    np.savez(tmp_path / "rec2.npz", frames=codes / 4095.0)  # SDK-normalised floats, config.json fallback
    (tmp_path / "config.json").write_text(json.dumps(IFX_CFG))
    fifo = I.frames_to_fifo(codes)
    (tmp_path / "rec3.raw.bin").write_bytes(fifo.astype("<u2").tobytes())
    (tmp_path / "rec3.json").write_text(json.dumps(IFX_CFG))
    sources = [("rec.npy", "infineon-bgt60", {}), ("rec2.npz", "infineon-bgt60", {}),
               ("rec3.raw.bin", "infineon-bgt60-fifo", {})]
    for name, dev, kw in sources:
        frames = list(open_recording(tmp_path / name, device=dev, **kw))
        assert len(frames) == 3
        for k, fr in enumerate(frames):
            d = strongest(orad.RadarPipeline(fr.waveform).process(fr.raw))
            assert abs(d.range - truth[k].range) < 0.5 * wf.range_resolution, (name, d.range, truth[k].range)
            assert abs(d.velocity - v_true) < 0.5 * wf.velocity_resolution, (name, d.velocity, v_true)
            assert abs(d.angle_deg - 10.0) < 3.0
    fr = next(iter(open_recording(tmp_path / "rec.npy", device="infineon-bgt60", doppler_sign=-1)))
    d = strongest(orad.RadarPipeline(fr.waveform).process(fr.raw))
    assert abs(d.velocity + v_true) < 0.5 * wf.velocity_resolution


def test_bgt60_down_chirp_velocity_sign(tmp_path):
    """Down-chirp (start > end): real beat cos(2 pi (|S| tau t - f_start tau)) -> Doppler reversed; adapter fixes."""
    cfg = json.loads(json.dumps(IFX_CFG))
    sh = cfg["device_config"]["fmcw_single_shape"]
    sh.pop("lower_frequency_Hz"), sh.pop("upper_frequency_Hz")
    sdk = {"start_frequency_Hz": 62.5e9, "end_frequency_Hz": 58.5e9, "sample_rate_Hz": 2e6,
           "num_samples": 64, "num_chirps": 64, "rx_mask": 1, "chirp_repetition_time_s": 3e-4,
           "frame_repetition_time_s": 0.05}
    wf = I.bgt60_waveform(sdk)
    r0, v = 0.6, 1.2
    s = 4e9 / (64 / 2e6)
    t_fast = np.arange(64) / 2e6
    m = np.arange(64)[:, None]
    tau = 2 * (r0 + v * (m * 3e-4 + t_fast[None, :])) / C
    rng = np.random.default_rng(5)
    x = 2 * np.cos(2 * np.pi * (s * tau * t_fast[None, :] - 62.5e9 * tau)) + rng.standard_normal((64, 64)) * 0.5
    np.save(tmp_path / "dn.npy", I.quantize12(x[None, None], 40.0))
    (tmp_path / "dn.json").write_text(json.dumps(sdk))
    fr = next(iter(open_recording(tmp_path / "dn.npy", device="infineon-bgt60")))
    assert fr.meta["down_chirp"] is True
    d = strongest(orad.RadarPipeline(fr.waveform).process(fr.raw))
    assert abs(d.range - (r0 + v * 64 * 3e-4 / 2)) < wf.range_resolution
    assert abs(d.velocity - v) < 0.5 * wf.velocity_resolution


def test_bgt60_shape_mismatch_and_missing_config(tmp_path):
    np.save(tmp_path / "bad.npy", np.zeros((1, 2, 64, 64)))
    (tmp_path / "bad.json").write_text(json.dumps(IFX_CFG))
    with pytest.raises(ValueError):
        list(open_recording(tmp_path / "bad.npy", device="infineon-bgt60"))
    d = tmp_path / "nocfg"
    d.mkdir()
    np.save(d / "x.npy", np.zeros((1, 3, 64, 64)))
    with pytest.raises(FileNotFoundError):
        list(open_recording(d / "x.npy", device="infineon-bgt60"))


# ===========================================================================
# OmniPreSense OPS24x
# ===========================================================================


def _vel(rep):
    return [d.velocity for d in rep["detections"]]


def test_ops_plain_lines_exact():
    p = O.parse_ops_line
    r = p("1.23")
    assert r["kind"] == "speed" and r["values_si"] == [1.23] and _vel(r) == [-1.23]
    assert math.isnan(r["detections"][0].range)  # CW: no range
    assert _vel(p("-0.50")) == [0.5]  # outbound (negative) -> receding (+) in radarbench
    assert p('"mps",2.5')["values_si"] == [2.5]
    r = p('"mph",10')
    assert r["values_si"] == [pytest.approx(4.4704)] and r["unit"] == "mph"
    assert p('"kmph",36')["values_si"] == [pytest.approx(10.0)]
    assert p('"fps",10')["values_si"] == [pytest.approx(3.048)]
    assert p('"cmps",150')["values_si"] == [pytest.approx(1.5)]
    assert p("36", speed_unit="kph")["values_si"] == [pytest.approx(10.0)]
    r = p('"m",2.1')
    assert r["kind"] == "range" and r["detections"][0].range == 2.1 and math.isnan(r["detections"][0].velocity)
    assert p('"ft",10')["detections"][0].range == pytest.approx(3.048)
    assert p('"in",100')["detections"][0].range == pytest.approx(2.54)
    assert p("3.25", kind="range", range_unit="cm")["detections"][0].range == pytest.approx(0.0325)
    r = p("137.429,3.6", timestamps=True)  # AN-010 OT example: 137 s 429 ms, 3.6 m/s
    assert r["time"] == 137.429 and r["values_si"] == [3.6]
    r = p('"mps",843,1.23', magnitude=True)
    assert r["magnitudes"] == [843.0] and r["detections"][0].power == 843.0 and _vel(r) == [-1.23]
    r = p('"mps",3.5,-2.1')
    assert r["values_si"] == [3.5, -2.1] and _vel(r) == [-3.5, 2.1]
    r = p('12.5,"mps",900,700,3.5,2.1', timestamps=True, magnitude=True)
    assert r["time"] == 12.5 and r["magnitudes"] == [900.0, 700.0] and r["values_si"] == [3.5, 2.1]
    assert _vel(p("1.0", doppler_sign=-1)) == [1.0]
    for junk in ("", "   ", "OmniPreSense", "error: unknown command"):
        assert p(junk) is None
    assert p(b'"mps",1.5\r\n')["values_si"] == [1.5]
    with pytest.raises(ValueError):
        p("1.0", doppler_sign=2)


def test_ops_json_lines_exact():
    p = O.parse_ops_line
    r = p('{"speed":"0.06"}')  # AN-010 OJ example
    assert r["values_si"] == [0.06] and _vel(r) == [-0.06]
    r = p('{"speed":0.58, "direction":"inbound", "time":105}')
    assert r["time"] == 105.0 and _vel(r) == [-0.58]
    r = p('{"speed":0.58, "direction":"outbound"}')
    assert _vel(r) == [0.58]
    r = p('{"speed":"36","unit":"kmph","magnitude":"812"}')
    assert r["values_si"] == [pytest.approx(10.0)] and r["detections"][0].power == 812.0
    r = p('{"range":["1.2","3.4"],"unit":"m","magnitude":["9","5"]}')
    assert r["kind"] == "range" and [d.range for d in r["detections"]] == [1.2, 3.4]
    assert [d.power for d in r["detections"]] == [9.0, 5.0]
    r = p('{"speed":"-1.5","range":"4.0","unit":"mps"}')
    assert r["kind"] == "speed+range" and r["detections"][0].range == 4.0 and _vel(r) == [1.5]
    for cfg_reply in ('{"Units":"m-per-sec"}', '{"Clock":"50"}', '{"SpeedUnit":"mps"}', "{not json"):
        assert p(cfg_reply) is None


def test_ops_log_file(tmp_path):
    log = "\n".join(['{"Units":"m-per-sec"}', "10.000,1.5", "10.200,-2.0", "", "10.400,0.0"]) + "\n"
    f = tmp_path / "walk.ops.txt"
    f.write_text(log)
    frames = list(open_recording(f, timestamps=True))  # pattern *.ops.txt -> omnipresense-ops
    assert [fr.t for fr in frames] == [10.0, 10.2, 10.4]
    assert [fr.detections[0].velocity for fr in frames] == [-1.5, 2.0, -0.0]
    assert [fr.meta["frame_number"] for fr in frames] == [0, 1, 2]
    assert all(fr.meta["device_convention"] and fr.meta["t_source"] == "sensor" for fr in frames)
    assert frames[0].raw is None and math.isnan(frames[0].detections[0].range)
    f2 = tmp_path / "plain.ops"
    f2.write_text("1\n2\n")
    fr2 = list(open_recording(f2, speed_unit="mph"))
    assert [fr.t for fr in fr2] == [0.0, 1.0] and fr2[1].detections[0].velocity == pytest.approx(-2 * 0.44704)


def test_ops_live_serial_stream(monkeypatch):
    lines = [b'"mps",1.25\r\n', b"", b'{"speed":"2.0","direction":"outbound"}\r\n', b'"m",3.0\r\n']

    class FakeSerial:
        def __init__(self, port, baudrate, timeout):
            self.args = (port, baudrate, timeout)
            self._it = iter(lines)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def readline(self):
            return next(self._it, b"")

    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=FakeSerial))
    frames = list(O.stream_serial("/dev/ttyACM0", baudrate=19200, max_lines=3))
    assert [fr.detections[0].velocity for fr in frames[:2]] == [-1.25, 2.0]
    assert frames[2].detections[0].range == 3.0 and math.isnan(frames[2].detections[0].velocity)
    assert all(fr.meta["t_source"] == "host" for fr in frames)
    assert frames[0].t <= frames[1].t <= frames[2].t


def test_ops_speed_to_doppler():
    assert O.speed_to_doppler_hz(1.0) == pytest.approx(2 * 24.125e9 / C)
