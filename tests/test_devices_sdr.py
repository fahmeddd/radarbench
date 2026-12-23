"""SDR / hobby radar adapters: SigMF, ADI CN0566 Phaser, CW Doppler modules via sound card."""

import json
import math
import struct
import tarfile

import numpy as np
import pytest

import radarbench as orad
from radarbench.devices import adi_phaser as ph
from radarbench.devices import cw_audio as cwa
from radarbench.devices import get_device, guess_device, list_devices, open_recording
from radarbench.devices import sigmf as sm

C = orad.C


def _write_pair(tmp_path, name, meta, data: bytes):
    (tmp_path / f"{name}.sigmf-meta").write_text(json.dumps(meta))
    (tmp_path / f"{name}.sigmf-data").write_bytes(data)
    return tmp_path / f"{name}.sigmf-meta"


def _meta(dt, nch=1, fs=1e6, extra=None, captures=None, annotations=None):
    g = {"core:datatype": dt, "core:sample_rate": fs, "core:version": "1.0.0", "core:num_channels": nch}
    g.update(extra or {})
    return {"global": g, "captures": captures or [{"core:sample_start": 0, "core:frequency": 2.4e9}],
            "annotations": annotations or []}


def _best(dets, r=None, v=None):
    def cost(d):
        return (0 if r is None else abs(d.range - r)) + (0 if v is None else abs(d.velocity - v))
    return min(dets, key=cost)


# ---------------------------------------------------------------------------
# SigMF datatypes, byte for byte
# ---------------------------------------------------------------------------


def test_parse_datatypes():
    assert sm.parse_datatype("cf32_le") == (True, np.dtype("<f4"))
    assert sm.parse_datatype("rf64_be") == (False, np.dtype(">f8"))
    assert sm.parse_datatype("ci16_be") == (True, np.dtype(">i2"))
    assert sm.parse_datatype("ru32_le") == (False, np.dtype("<u4"))
    assert sm.parse_datatype("ci8") == (True, np.dtype("i1"))
    assert sm.parse_datatype("cu8") == (True, np.dtype("u1"))
    assert sm.sample_size("ci16_le", 2) == 8
    for bad in ("cf32", "ci8_le", "ri64_le", "xf32_le", "cf8", "cf32_me"):
        with pytest.raises(ValueError):
            sm.parse_datatype(bad)


def test_decode_cf32_le_exact(tmp_path):
    vals = [(0.5, -0.25), (1.0, 2.0), (-3.5, 0.125)]
    data = b"".join(struct.pack("<ff", i, q) for i, q in vals)
    rec = sm.read_sigmf(_write_pair(tmp_path, "a", _meta("cf32_le"), data))
    assert rec.n_samples == 3 and rec.frequency == 2.4e9
    np.testing.assert_array_equal(rec.samples()[0], [complex(i, q) for i, q in vals])


def test_decode_ci16_be_and_le_exact(tmp_path):
    vals = [(1, -2), (32767, -32768), (-100, 300)]
    for end, fmt in (("le", "<hh"), ("be", ">hh")):
        data = b"".join(struct.pack(fmt, i, q) for i, q in vals)
        rec = sm.read_sigmf(_write_pair(tmp_path, end, _meta(f"ci16_{end}"), data), normalize=False)
        np.testing.assert_array_equal(rec.samples()[0], [complex(i, q) for i, q in vals])
        rec = sm.read_sigmf(tmp_path / f"{end}.sigmf-data")  # normalised, opened via the data file
        np.testing.assert_array_equal(rec.samples()[0], [complex(i, q) / 32768 for i, q in vals])


def test_decode_8bit_and_real_types_exact(tmp_path):
    # ci8 (signed), cu8 (offset binary, e.g. RTL-SDR), ri32_be, ru16_le, rf64_be
    rec = sm.read_sigmf(_write_pair(tmp_path, "i8", _meta("ci8"), struct.pack("4b", -128, 127, 5, -6)),
                        normalize=False)
    np.testing.assert_array_equal(rec.samples()[0], [-128 + 127j, 5 - 6j])
    rec = sm.read_sigmf(_write_pair(tmp_path, "u8", _meta("cu8"), bytes([0, 255, 128, 64])))
    np.testing.assert_array_equal(rec.samples()[0], [-1 + 127 / 128 * 1j, 0 - 0.5j])
    rec = sm.read_sigmf(_write_pair(tmp_path, "r32", _meta("ri32_be"), struct.pack(">3i", 7, -9, 2**31 - 1)),
                        normalize=False)
    np.testing.assert_array_equal(rec.samples()[0], [7, -9, 2**31 - 1])
    assert not np.iscomplexobj(rec.samples())
    rec = sm.read_sigmf(_write_pair(tmp_path, "u16", _meta("ru16_le"), struct.pack("<3H", 0, 32768, 65535)))
    np.testing.assert_array_equal(rec.samples()[0], [-1.0, 0.0, 32767 / 32768])
    rec = sm.read_sigmf(_write_pair(tmp_path, "f64", _meta("rf64_be"), struct.pack(">2d", math.pi, -1e-9)))
    np.testing.assert_array_equal(rec.samples()[0], [math.pi, -1e-9])


def test_multichannel_interleave_exact(tmp_path):
    # spec: same sample index of every channel in turn: ch0[0] ch1[0] ch0[1] ch1[1]
    data = struct.pack("<8h", 1, 2, 10, 20, 3, 4, 30, 40)
    rec = sm.read_sigmf(_write_pair(tmp_path, "mc", _meta("ci16_le", nch=2), data), normalize=False)
    np.testing.assert_array_equal(rec.samples(), [[1 + 2j, 3 + 4j], [10 + 20j, 30 + 40j]])
    np.testing.assert_array_equal(rec.samples(1, 1), [[3 + 4j], [30 + 40j]])


def test_header_bytes_trailing_bytes_and_archive(tmp_path):
    # non-conforming dataset: 4 header bytes before each capture, 3 trailing bytes
    seg1, seg2 = struct.pack("<2h", 5, 6), struct.pack("<4h", 7, 8, 9, 10)
    data = b"HDR1" + seg1 + b"HDR2" + seg2 + b"END"
    meta = _meta("ci16_le", extra={"core:trailing_bytes": 3, "core:dataset": "raw.bin"},
                 captures=[{"core:sample_start": 0, "core:header_bytes": 4},
                           {"core:sample_start": 1, "core:header_bytes": 4}])
    (tmp_path / "nc.sigmf-meta").write_text(json.dumps(meta))
    (tmp_path / "raw.bin").write_bytes(data)
    rec = sm.read_sigmf(tmp_path / "nc.sigmf-meta", normalize=False)
    np.testing.assert_array_equal(rec.samples()[0], [5 + 6j, 7 + 8j, 9 + 10j])
    # .sigmf archive = tar of meta + data
    _write_pair(tmp_path, "arc", _meta("cf32_le"), struct.pack("<4f", 1, 2, 3, 4))
    with tarfile.open(tmp_path / "rec.sigmf", "w") as tf:
        tf.add(tmp_path / "arc.sigmf-meta", "rec/arc.sigmf-meta")
        tf.add(tmp_path / "arc.sigmf-data", "rec/arc.sigmf-data")
    rec = sm.read_sigmf(tmp_path / "rec.sigmf")
    np.testing.assert_array_equal(rec.samples()[0], [1 + 2j, 3 + 4j])


@pytest.mark.parametrize("dt", ["cf32_le", "cf64_be", "ci32_le", "ci16_be", "ci8", "cu8", "rf32_be", "ri16_le",
                                "ru8"])
def test_writer_roundtrip(tmp_path, dt):
    cplx, d = sm.parse_datatype(dt)
    rng = np.random.default_rng(1)
    x = rng.uniform(-0.9, 0.9, (2, 50)) + (1j * rng.uniform(-0.9, 0.9, (2, 50)) if cplx else 0)
    sm.write_sigmf(tmp_path / "w", x, 1e6, dt, frequency=1e9)
    meta = json.loads((tmp_path / "w.sigmf-meta").read_text())
    assert meta["global"]["core:datatype"] == dt and meta["global"]["core:num_channels"] == 2
    assert (tmp_path / "w.sigmf-data").stat().st_size == 50 * sm.sample_size(dt, 2)
    y = sm.read_sigmf(tmp_path / "w.sigmf-meta").samples()
    tol = 1e-6 if d.kind == "f" else 1.0 / 2 ** (d.itemsize * 8 - 1)
    np.testing.assert_allclose(y, x, atol=tol)


def test_writer_bytes_match_spec(tmp_path):
    sm.write_sigmf(tmp_path / "b", np.array([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]]) / 32768, 1e6, "ci16_be")
    assert (tmp_path / "b.sigmf-data").read_bytes() == struct.pack(">8h", 1, 2, 5, 6, 3, 4, 7, 8)


# ---------------------------------------------------------------------------
# SigMF radar layer: simulate -> SigMF -> adapter -> pipeline, range AND velocity
# ---------------------------------------------------------------------------


def _fmcw(n_rx=1, complex_adc=True):
    return orad.FMCW(fc=10e9, bandwidth=150e6, chirp_duration=128e-6, idle_time=32e-6, sample_rate=1e6,
                     n_samples=128, n_chirps=64, n_rx=n_rx, complex_adc=complex_adc)


def test_waveform_dict_roundtrip():
    for wf in (_fmcw(4), orad.CWDoppler(fc=24e9, sample_rate=2e3, n_samples=256),
               orad.Pulsed(fc=3e9, pulse=orad.LFMPulse(width=2e-6, bandwidth_hz=5e6), pri=50e-6, n_pulses=32,
                           sample_rate=10e6),
               orad.Pulsed(fc=3e9, pulse=orad.PhaseCodedPulse(code=tuple(orad.frank(3)), chip_width=1e-7),
                           pri=20e-6, n_pulses=8, sample_rate=10e6),
               orad.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=50e-6, sample_rate=5e6, n_samples=200,
                         n_chirps=8, n_rx=4, rx_positions=orad.ura(2, 2, 2e-3))):
        d = json.loads(json.dumps(sm.waveform_to_dict(wf)))
        assert sm.waveform_from_dict(d) == wf


@pytest.mark.parametrize("dt", ["cf32_le", "ci16_le"])
def test_fmcw_sigmf_pipeline_range_velocity(tmp_path, dt):
    wf = _fmcw(n_rx=2)
    tgt = orad.Target(range=40.0, velocity=3.0, angle_deg=0.0, snr_db=5)
    scene = list(orad.simulate_scene(wf, [tgt], 3, wf.dwell_time, rng=2))
    sm.write_frames(tmp_path / "fm", [raw for _, raw, _ in scene], wf, datatype=dt)
    assert guess_device(tmp_path / "fm.sigmf-meta") == ["sigmf"]
    frames = list(open_recording(tmp_path / "fm.sigmf-meta"))
    assert len(frames) == 3 and frames[1].meta["frame_number"] == 1
    assert frames[0].waveform == wf and frames[0].raw.shape == wf.raw_shape
    pipe = orad.RadarPipeline(frames[0].waveform)
    for fr, (t, raw, truth) in zip(frames, scene):
        assert fr.t == pytest.approx(t, abs=wf.pri)
        if dt == "cf32_le":
            np.testing.assert_allclose(fr.raw, raw, atol=1e-5 * np.abs(raw).max())
        d = _best(pipe.process(fr.raw).detections, truth[0].range)
        assert abs(d.range - truth[0].range) < wf.range_resolution
        assert abs(d.velocity - truth[0].velocity) < wf.velocity_resolution


def test_pulsed_sigmf_pipeline_with_annotations(tmp_path):
    wf = orad.Pulsed(fc=3e9, pulse=orad.LFMPulse(width=2e-6, bandwidth_hz=5e6), pri=40e-6, n_pulses=32,
                     sample_rate=10e6)
    tgt = orad.Target(range=2500.0, velocity=-20.0, snr_db=0)
    raw = orad.simulate_frame(wf, [tgt], rng=3)
    sm.write_frames(tmp_path / "pu", [raw], wf, annotate_pulses=True)
    meta = json.loads((tmp_path / "pu.sigmf-meta").read_text())
    assert meta["global"]["core:extensions"] == [{"name": "radarbench", "version": "1.0.0", "optional": True}]
    assert len(meta["annotations"]) == 32 and meta["annotations"][1]["core:sample_start"] == 400
    fr = next(open_recording(tmp_path / "pu.sigmf-meta", "sigmf", timing="annotations"))
    # strongest detection within a few range cells: an LFM pulse couples range and Doppler,
    # so a weaker Doppler sidelobe can sit closer in range than the true peak
    dets = orad.RadarPipeline(wf).process(fr.raw).detections
    near = [x for x in dets if abs(x.range - 2500.0) < 4 * wf.range_resolution]
    d = max(near, key=lambda x: x.snr_db)
    truth = tgt.at(wf.dwell_time / 2)
    assert abs(d.range - truth.range) < wf.range_resolution
    assert abs(d.velocity - truth.velocity) < wf.velocity_resolution


def test_foreign_sigmf_with_sync_channel_offsets_and_if(tmp_path):
    """A recording with no radarbench fields: user gives waveform + timing; chirps found from a sync channel."""
    wf = _fmcw()
    tgt = orad.Target(range=25.0, velocity=-2.0, snr_db=10)
    raw = orad.simulate_frame(wf, [tgt], rng=4)[0]  # (64, 128)
    pri, off, f_if = 160, 37, 50e3
    n = off + wf.n_chirps * pri + 50
    data = np.zeros(n, complex)
    sync = np.full(n, -0.5)
    for m in range(wf.n_chirps):
        s = off + m * pri
        data[s:s + 128] = raw[m]
        sync[s:s + 128] = 0.5
    data = data * np.exp(2j * np.pi * f_if * np.arange(n) / wf.sample_rate)  # tone offset, as on the Phaser
    sm.write_sigmf(tmp_path / "foreign", np.vstack([data / 20, sync]), wf.sample_rate, "cf32_le")
    with pytest.raises(ValueError, match="radarbench:waveform"):
        next(open_recording(tmp_path / "foreign.sigmf-meta", "sigmf"))
    for kw in (dict(timing="pri", pri_samples=pri, pulse_offset=off),
               dict(timing="sync", sync_channel=1, pri_samples=pri),
               dict(timing="threshold", threshold=0.005, pri_samples=pri)):
        fr = next(open_recording(tmp_path / "foreign.sigmf-meta", "sigmf", waveform=wf, channels=[0],
                                 if_frequency=f_if, **kw))
        np.testing.assert_allclose(fr.raw[0] * 20, raw, atol=1e-4 * np.abs(raw).max())
        d = _best(orad.RadarPipeline(wf).process(fr.raw).detections, 25.0)
        assert abs(d.range - 25.0) < wf.range_resolution
        assert abs(d.velocity - tgt.velocity) < wf.velocity_resolution


def test_sigmf_doppler_sign_and_conjugate(tmp_path):
    wf = _fmcw()
    tgt = orad.Target(range=30.0, velocity=4.0, snr_db=10)
    raw = orad.simulate_frame(wf, [tgt], rng=5)
    sm.write_frames(tmp_path / "s", [raw], wf)
    pipe = orad.RadarPipeline(wf)
    d = _best(pipe.process(next(open_recording(tmp_path / "s.sigmf-meta", doppler_sign=-1)).raw).detections, 30)
    assert abs(d.range - 30) < wf.range_resolution and abs(d.velocity + 4.0) < wf.velocity_resolution
    # a radio with an inverted spectrum: write conj, read with conjugate=True -> original
    sm.write_frames(tmp_path / "inv", [np.conj(raw)], wf)
    fr = next(open_recording(tmp_path / "inv.sigmf-meta", conjugate=True))
    np.testing.assert_allclose(fr.raw, raw, atol=1e-5 * np.abs(raw).max())
    with pytest.raises(ValueError):
        next(open_recording(tmp_path / "s.sigmf-meta", doppler_sign=2))


def test_sigmf_cw_and_real_adc(tmp_path):
    wf = orad.CWDoppler(fc=24e9, sample_rate=4e3, n_samples=512)
    tgt = orad.Target(range=10, velocity=-5.0, snr_db=0)
    sm.write_frames(tmp_path / "cw", [orad.simulate_frame(wf, [tgt], rng=6)], wf, datatype="ci16_le")
    fr = next(open_recording(tmp_path / "cw.sigmf-meta"))
    d = _best(orad.RadarPipeline(wf).process(fr.raw).detections, v=-5.0)
    assert abs(d.velocity + 5.0) < wf.velocity_resolution
    wf2 = _fmcw(complex_adc=False)
    sm.write_frames(tmp_path / "re", [orad.simulate_frame(wf2, [orad.Target(20, 1.5, snr_db=10)], rng=7)], wf2)
    assert json.loads((tmp_path / "re.sigmf-meta").read_text())["global"]["core:datatype"] == "rf32_le"
    fr = next(open_recording(tmp_path / "re.sigmf-meta"))
    assert not np.iscomplexobj(fr.raw)
    d = _best(orad.RadarPipeline(wf2).process(fr.raw).detections, 20)
    assert abs(d.range - 20) < wf2.range_resolution


# ---------------------------------------------------------------------------
# ADI CN0566 Phaser
# ---------------------------------------------------------------------------


CFG = dict(sample_rate=4e6, signal_freq=100e3, output_freq=9.9e9, num_chirps=64, chirp_bw=500e6,
           ramp_time_s=300e-6, frame_length_ms=0.5)


def test_phaser_waveform_matches_adi_example():
    wf = ph.phaser_fmcw(**CFG)
    slope = 500e6 / 300e-6
    # ADI: good_ramp_samples = int((ramp_time_s - 0.1 * ramp_time_s) * sample_rate) -> 1079 in float64
    assert wf.n_samples == ph.good_ramp_samples(4e6, 300e-6) == int((300 / 1e6 - 0.1 * 300 / 1e6) * 4e6) == 1079
    assert ph.start_offset_samples(4e6, 300e-6) == int((0 + 0.1 * (300 / 1e6)) * 4e6) == 119  # as ADI's float math
    assert wf.slope == pytest.approx(slope) and wf.pri == pytest.approx(0.5e-3)
    assert wf.fc == pytest.approx(9.9e9 + slope * 30e-6)
    # radarbench range axis == ADI's dist = (freq - signal_freq) * c / (2 * slope) at the beat frequency
    f_b = 1000 * wf.sample_rate / wf.n_samples
    assert wf.range_axis()[1000] == pytest.approx(f_b * C / (2 * slope))
    wf2 = ph.phaser_fmcw(**CFG, n_rx=2)
    assert np.allclose(wf2.positions[:, 0], [0.0225, 0.0825]) and ph.element_positions()[7, 0] == pytest.approx(0.105)


def _phaser_if_physics(cfg, tgt, n_frames, rng):
    """Independent model of the Phaser frequency plan (not radarbench's echo()):
    chirping LO phi(t) at vco = output + signal + center; Tx = LO - (center + signal tone);
    Rx mixer = LO(t) * conj(echo); Pluto shifts down by center. Returns ADI-format chirps."""
    fs, f_sig, f0 = cfg["sample_rate"], cfg["signal_freq"], cfg["output_freq"]
    f_center = 2.1e9
    f_vco = f0 + f_sig + f_center
    S = cfg["chirp_bw"] / cfg["ramp_time_s"]
    pri_n = int(cfg["frame_length_ms"] / 1e3 * fs)
    s0 = ph.start_offset_samples(fs, cfg["ramp_time_s"])
    n = ph.good_ramp_samples(fs, cfg["ramp_time_s"])
    nc = cfg["num_chirps"]
    out = np.zeros((n_frames, nc, n), complex)
    for k in range(n_frames):
        m = np.arange(nc)[:, None]
        idx = s0 + m * pri_n + np.arange(n)[None, :]  # sample index in the buffer
        t_buf = idx / fs
        t_abs = k * nc * pri_n / fs + t_buf
        t_r = t_buf - m * pri_n / fs  # time since this ramp started
        tau = 2 * (tgt.range + tgt.velocity * t_abs) / C
        # LO phase difference phi(t) - phi(t - tau) within one ramp (cycles)
        dphi = f_vco * tau + S * (t_r * tau - tau**2 / 2)
        # echo carries -tone(t - tau); Rx = LO(t) conj(echo) adds +tone(t - tau); Pluto removes f_center*t
        cyc = dphi + (f_center + f_sig) * (t_abs - tau) - f_center * t_abs
        out[k] = np.exp(2j * np.pi * cyc)
    noise = (rng.standard_normal(out.shape) + 1j * rng.standard_normal(out.shape)) / math.sqrt(2)
    return out * 10 ** (5 / 20) + noise


def test_phaser_npy_physics_to_pipeline(tmp_path):
    tgt = orad.Target(range=18.0, velocity=2.5, snr_db=5)  # receding
    data = _phaser_if_physics(CFG, tgt, 2, np.random.default_rng(8))
    f, cfgp = ph.save_npy(tmp_path / "saved_radar_data.npy", data, *CFG.values())
    assert np.load(cfgp).tolist() == [4e6, 100e3, 9.9e9, 64, 500e6, 300e-6, 0.5]
    assert "adi-phaser" in guess_device(f) and "adi-phaser" not in guess_device(cfgp)
    frames = list(open_recording(f, "adi-phaser"))
    wf = frames[0].waveform
    pipe = orad.RadarPipeline(wf)
    for fr in frames:
        truth = tgt.at(fr.t)
        d = _best(pipe.process(fr.raw).detections, truth.range)
        assert abs(d.range - truth.range) < wf.range_resolution
        assert abs(d.velocity - truth.velocity) < wf.velocity_resolution  # receding -> positive
    # without tone removal everything reads signal_freq * c / (2 S) = 9 m too far
    fr = next(open_recording(f, "adi-phaser", remove_if=False))
    assert fr.meta["range_offset"] == pytest.approx(100e3 * C / (2 * 500e6 / 300e-6))
    d = _best(pipe.process(fr.raw).detections, 18 + fr.meta["range_offset"])
    assert abs(d.range - fr.meta["range_offset"] - tgt.at(fr.t).range) < wf.range_resolution
    d = _best(pipe.process(next(open_recording(f, "adi-phaser", doppler_sign=-1)).raw).detections, 18)
    assert abs(d.velocity + tgt.velocity) < wf.velocity_resolution


def test_phaser_two_channels_and_sigmf(tmp_path):
    wf = ph.phaser_fmcw(**CFG, n_rx=2)
    tgt = orad.Target(range=30.0, velocity=-4.0, snr_db=5)
    raw = orad.simulate_frame(wf, [tgt], rng=9)
    s0, pri_n = ph.start_offset_samples(4e6, 300e-6), 2000
    chirps = ph.to_phaser_chirps(raw, CFG["signal_freq"], 4e6, s0, pri_n)
    np.save(tmp_path / "two.npy", chirps[None])
    fr = next(open_recording(tmp_path / "two.npy", "adi-phaser", config=list(CFG.values())))
    np.testing.assert_allclose(fr.raw, raw, atol=1e-9)
    assert fr.waveform == wf
    # the same chirps as one raw Pluto buffer in SigMF, read through the sigmf adapter
    buf = np.zeros((2, s0 + CFG["num_chirps"] * pri_n), complex)
    for m in range(CFG["num_chirps"]):
        buf[:, s0 + m * pri_n: s0 + m * pri_n + wf.n_samples] = chirps[:, m]
    sm.write_sigmf(tmp_path / "pluto", buf / np.abs(buf).max(), 4e6, "ci16_le", frequency=2.1e9)
    fr2 = next(open_recording(tmp_path / "pluto.sigmf-meta", "sigmf", **ph.sigmf_params(CFG, n_rx=2)))
    d = _best(orad.RadarPipeline(wf).process(fr2.raw).detections, 30.0)
    truth = tgt.at(wf.dwell_time / 2)
    assert abs(d.range - truth.range) < wf.range_resolution
    assert abs(d.velocity - truth.velocity) < wf.velocity_resolution


# ---------------------------------------------------------------------------
# CW Doppler modules through a sound card
# ---------------------------------------------------------------------------


def _wav_bytes_stereo16(fs, left, right) -> bytes:
    """A canonical 44-byte-header PCM WAV written by hand from the RIFF/WAVE layout."""
    pcm = b"".join(struct.pack("<hh", a, b) for a, b in zip(left, right))
    fmt = struct.pack("<HHIIHH", 1, 2, fs, fs * 4, 4, 16)
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt
            + b"data" + struct.pack("<I", len(pcm)) + pcm)


def test_cw_wav_bytes_to_iq_exact(tmp_path):
    p = tmp_path / "iq.wav"
    p.write_bytes(_wav_bytes_stereo16(8000, [16384, -8192, 0], [-32768, 4096, 100]))
    fs, data = orad.coffeecan.read_wav(p)
    z = cwa.to_signal(data, remove_dc=False)
    assert fs == 8000
    np.testing.assert_array_equal(z, np.array([16384 - 32768j, -8192 + 4096j, 0 + 100j]) / 32768)
    np.testing.assert_array_equal(cwa.to_signal(data, remove_dc=False, doppler_sign=-1), np.conj(z))
    np.testing.assert_array_equal(cwa.to_signal(data, remove_dc=False, iq_channels=(1, 0)),
                                  np.array([-32768 + 16384j, 4096 - 8192j, 100 + 0j]) / 32768)
    np.testing.assert_array_equal(cwa.to_signal(data, iq=False, channel=1, remove_dc=False),
                                  np.array([-32768, 4096, 100]) / 32768)


def _cw_sim(fc, v, iq, fs=44100, dur=1.0, snr=-5, seed=0):
    wf = orad.CWDoppler(fc=fc, sample_rate=fs, n_samples=int(fs * dur), complex_adc=iq)
    x = orad.simulate_frame(wf, [orad.Target(range=5, velocity=v, snr_db=snr)], rng=seed)[0, :, 0]
    return x / (2 * np.abs(x).max())


@pytest.mark.parametrize("module,v", [("hb100", 2.0), ("hb100", -3.0), ("cdm324", 1.2), ("cdm324", -0.7)])
def test_cw_iq_stereo_signed_speed(tmp_path, module, v):
    fc = cwa.MODULES[module]
    p = tmp_path / "iq.wav"
    cwa.write_iq_wav(p, 44100, _cw_sim(fc, v, True))
    assert {"cw-audio", "cw-audio-speed"} <= set(guess_device(p))
    frames = list(open_recording(p, "cw-audio-speed", module=module))
    assert len(frames) == 10 and frames[0].meta["signed"]
    lam = C / fc
    res = lam / (2 * 0.1)
    for fr in frames:
        assert abs(fr.detections[0].velocity - v) < res / 2
        assert math.isnan(fr.detections[0].range)
    flipped = next(open_recording(p, "cw-audio-speed", module=module, doppler_sign=-1))
    assert abs(flipped.detections[0].velocity + v) < res / 2
    # raw frames -> pipeline: signed velocity
    fr = next(open_recording(p, "cw-audio", module=module))
    assert fr.waveform.complex_adc and fr.raw.shape == (1, 4410, 1)
    d = _best(orad.RadarPipeline(fr.waveform).process(fr.raw).detections, v=v)
    assert abs(d.velocity - v) < fr.waveform.velocity_resolution


@pytest.mark.parametrize("module,v", [("hb100", 1.5), ("hb100", -1.5), ("cdm324", -0.8)])
def test_cw_mono_speed_only(tmp_path, module, v):
    fc = cwa.MODULES[module]
    p = tmp_path / "mono.wav"
    orad.coffeecan.write_wav(p, 44100, [_cw_sim(fc, v, False, seed=3)])
    frames = list(open_recording(p, "cw-audio-speed", module=module))
    res = C / fc / (2 * 0.1)
    assert not frames[0].meta["signed"]
    for fr in frames:
        assert abs(fr.detections[0].velocity - abs(v)) < res / 2  # speed, direction unknown
    fr = next(open_recording(p, "cw-audio", module=module))
    assert not fr.waveform.complex_adc
    d = _best(orad.RadarPipeline(fr.waveform).process(fr.raw).detections, v=abs(v))
    assert abs(abs(d.velocity) - abs(v)) < fr.waveform.velocity_resolution


def test_cw_custom_carrier_and_hz_per_mps():
    assert cwa.hz_per_mps(10.525e9) == pytest.approx(70.2, abs=0.1)
    assert cwa.hz_per_mps(24.125e9) == pytest.approx(160.9, abs=0.1)
    assert cwa.carrier("custom", fc=5.8e9) == 5.8e9
    with pytest.raises(ValueError):
        cwa.carrier("nope")


def test_registry_lists_sdr_adapters():
    names = {n: k for n, k, _ in list_devices()}
    assert names["sigmf"] == "raw" and names["adi-phaser"] == "raw"
    assert names["cw-audio"] == "raw" and names["cw-audio-speed"] == "speed"
    for n in ("sigmf", "adi-phaser", "cw-audio", "cw-audio-speed"):
        a = get_device(n)
        assert a.vendor_docs and a.hardware_verified is False


def _float_wav_bytes(fs, frames, extensible=False) -> bytes:
    """IEEE-float 32-bit WAV by hand: format tag 3, or 0xFFFE + KSDATAFORMAT_SUBTYPE_IEEE_FLOAT."""
    nch = len(frames[0])
    pcm = b"".join(struct.pack(f"<{nch}f", *fr) for fr in frames)
    if extensible:
        guid = bytes.fromhex("0300000000001000800000aa00389b71")
        fmt = struct.pack("<HHIIHHHHI", 0xFFFE, nch, fs, fs * 4 * nch, 4 * nch, 32, 22, 32, 3) + guid
    else:
        fmt = struct.pack("<HHIIHH", 3, nch, fs, fs * 4 * nch, 4 * nch, 32)
    fact = b"fact" + struct.pack("<II", 4, len(frames))
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + fact + b"data" + struct.pack("<I", len(pcm)) + pcm
    return b"RIFF" + struct.pack("<I", len(body)) + body


@pytest.mark.parametrize("ext", [False, True])
def test_cw_float_wav_exact(tmp_path, ext):
    p = tmp_path / "f.wav"
    p.write_bytes(_float_wav_bytes(48000, [(0.5, -0.25), (0.125, 1.0)], ext))
    fs, data = cwa.read_wav(p)
    assert fs == 48000
    np.testing.assert_array_equal(data, [[0.5, -0.25], [0.125, 1.0]])


def test_cw_float_wav_signed_speed_and_errors(tmp_path):
    z = _cw_sim(cwa.MODULES["hb100"], -2.0, True)
    p = tmp_path / "float_iq.wav"
    cwa.write_float_wav(p, 44100, [z.real, z.imag])
    fr = next(open_recording(p, "cw-audio-speed"))
    assert abs(fr.detections[0].velocity + 2.0) < C / 10.525e9 / 0.2 / 2
    with pytest.raises(ValueError, match="shorter than one block"):
        next(open_recording(p, "cw-audio", block=10**6))
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFF\x04\x00\x00\x00JUNK")
    with pytest.raises(ValueError):
        next(open_recording(bad, "cw-audio"))


def test_phaser_claims_npy_only_with_config_sidecar(tmp_path):
    np.save(tmp_path / "map.npy", np.zeros((4, 4)))
    assert "adi-phaser" not in guess_device(tmp_path / "map.npy")
    np.save(tmp_path / "map_config.npy", [4e6, 100e3, 9.9e9, 4, 500e6, 300e-6, 0.5])
    assert "adi-phaser" in guess_device(tmp_path / "map.npy")


def test_sigmf_reads_files_written_before_package_rename(tmp_path, monkeypatch):
    """The SigMF extension namespace follows the package name: new files carry radarbench:* keys.
    Files written before the rename carry <old>:* keys (and declare the <old> extension) and must
    still decode identically. The old name is built as "open" + "rad" so a search-and-replace rename
    can never rewrite it (that is how this compatibility was broken once)."""
    old_name = "open" + "rad"
    assert old_name in sm.LEGACY_EXT_NAMES and sm.EXT_NAME == sm.__name__.split(".")[0]
    wf = _fmcw()
    raw = orad.simulate_frame(wf, [orad.Target(range=25.0, velocity=-2.0, snr_db=10)], rng=4)
    # a genuine pre-rename file: same writer, old namespace (that is all the old writer did differently)
    with monkeypatch.context() as m:
        m.setattr(sm, "EXT_NAME", old_name)
        sm.write_frames(tmp_path / "old", [raw], wf)
    g_old = json.loads((tmp_path / "old.sigmf-meta").read_text())["global"]
    assert f"{old_name}:waveform" in g_old and not any(k.startswith(sm.EXT_NAME + ":") for k in g_old)
    assert g_old["core:extensions"][0]["name"] == old_name
    # read and write with the library exactly as shipped (nothing patched)
    (a,) = list(open_recording(tmp_path / "old.sigmf-meta", "sigmf"))
    sm.write_frames(tmp_path / "new", [raw], wf)
    g = json.loads((tmp_path / "new.sigmf-meta").read_text())["global"]
    assert f"{sm.EXT_NAME}:waveform" in g and not any(k.startswith(old_name + ":") for k in g)
    assert g["core:extensions"][0]["name"] == sm.EXT_NAME
    (b,) = list(open_recording(tmp_path / "new.sigmf-meta", "sigmf"))
    assert a.waveform == b.waveform == wf and np.array_equal(a.raw, b.raw)
    # pulse-start annotations labelled with the old namespace are still found
    rec = sm.read_sigmf(tmp_path / "old.sigmf-meta")
    rec.annotations = [{"core:sample_start": 0, "core:label": f"{old_name}:pulse"},
                       {"core:sample_start": 10, "core:label": f"{sm.EXT_NAME}:pulse"}]
    assert list(sm.pulse_starts(rec, "annotations")) == [0, 10]


# ---- newer waveform families through SigMF ----
def _sigmf_new_families():
    from radarbench.waveforms import PMCW, NLFMPulse, SteppedFrequency, codes
    return {
        "nlfm-pulsed": orad.Pulsed(fc=3.05e9, pulse=NLFMPulse(2e-6, 10e6), pri=40e-6, n_pulses=64,
                                   sample_rate=20e6, n_rx=4),
        "stepped": SteppedFrequency(fc=9.4e9, n_steps=64, freq_step=2e6, step_interval=20e-6, n_bursts=64, n_rx=4),
        "pmcw-mimo": PMCW(fc=79e9, code=tuple(codes.mls(7)), chip_rate=500e6, n_periods=128, n_receivers=2,
                          n_tx=2, accumulate=8),
    }


@pytest.mark.parametrize("name", list(_sigmf_new_families()))
def test_sigmf_round_trip_of_newer_waveform_families(tmp_path, name):
    """The waveform description survives JSON (complex codes, window tuples, tx positions), the stream
    rate is right (ADC rate, chip rate for PMCW, step rate for stepped frequency, whose rows are one
    gated sample per pulse), and the reloaded frame gives range AND velocity against truth."""
    wf = _sigmf_new_families()[name]
    expected_rate = {"nlfm-pulsed": 20e6, "stepped": 1 / 20e-6, "pmcw-mimo": 500e6}[name]
    assert sm.stream_sample_rate(wf) == pytest.approx(expected_rate)
    assert sm.waveform_from_dict(json.loads(json.dumps(sm.waveform_to_dict(wf)))) == wf
    tgt = orad.Target(range=0.55 * wf.max_range, velocity=0.41 * wf.max_velocity, angle_deg=12.0, snr_db=0)
    raw = orad.simulate_frame(wf, [tgt], rng=1)
    sm.write_frames(tmp_path / name, [raw, raw], wf)
    meta = json.loads((tmp_path / f"{name}.sigmf-meta").read_text())["global"]
    assert meta["core:sample_rate"] == pytest.approx(expected_rate)
    frames = list(open_recording(tmp_path / f"{name}.sigmf-meta", "sigmf"))
    assert len(frames) == 2
    f = frames[1]
    assert f.waveform == wf and np.allclose(f.raw, raw, atol=1e-6 * np.abs(raw).max())  # cf32 rounding
    settings = orad.PipelineSettings(static_clutter_removal=False) if isinstance(wf, orad.Pulsed) else None
    d = max(orad.RadarPipeline(f.waveform, settings).process(f.raw).detections, key=lambda x: x.snr_db)
    truth = tgt.at(wf.dwell_time / 2)
    assert abs(d.range - truth.range) < 0.3 * wf.range_resolution
    assert abs(d.velocity - truth.velocity) < 0.25 * wf.velocity_resolution  # Doppler vs truth, sign included
