"""Physics checks for the building blocks and the coffee-can radar."""

import numpy as np
import pytest

import radarbench as orad
from radarbench import ambiguity as amb
from radarbench import angle, calibration, sar
from radarbench import coffeecan as cc
from radarbench.processing import get_window, mti_filter, mti_response_db


def fmcw77(n_rx=8, n_chirps=64):
    return orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                     n_samples=256, n_chirps=n_chirps, n_rx=n_rx)


def peak_sidelobe_db(w):
    s = np.abs(np.fft.fft(w, 16384)) ** 2
    db = 10 * np.log10(s / s.max() + 1e-30)
    i = 1
    while db[i + 1] < db[i]:
        i += 1
    return db[i:8192].max()


@pytest.mark.parametrize("win,expected", [(("taylor", 4, 35), -35), (("chebyshev", 60), -60),
                                          ("hann", -31.5), (("chebyshev", 80), -80)])
def test_window_sidelobes(win, expected):
    assert peak_sidelobe_db(get_window(win, 64)) == pytest.approx(expected, abs=0.6)


def test_mti_canceller():
    x = np.ones((1, 16, 4))  # stationary
    assert np.abs(mti_filter(x, 2)).max() == 0 and mti_filter(x, 2).shape == (1, 14, 4)
    wf = fmcw77(1)
    v_half = wf.max_velocity / 2  # Doppler = 1/(4T): gain |2 sin(pi/4)|^2 = 2 (+3 dB) for order 1
    assert mti_response_db(1, v_half, wf) == pytest.approx(3.01, abs=0.01)
    assert mti_response_db(2, 0.0, wf) < -200


def test_music_esprit_resolve_close_sources():
    wf = fmcw77(8)
    rng = np.random.default_rng(0)
    a = angle.cfg_steering(wf, [-4.0, 3.0])  # 7 deg apart, beamwidth ~14 deg
    s = (rng.standard_normal((200, 2)) + 1j * rng.standard_normal((200, 2))) * 3
    x = s @ a + (rng.standard_normal((200, 8)) + 1j * rng.standard_normal((200, 8))) / np.sqrt(2)
    r = angle.covariance(x)
    assert angle.estimate_n_sources(r, 200) == 2
    g = np.arange(-60, 60.01, 0.1)
    music = angle.find_peaks_1d(g, angle.music_spectrum(r, angle.cfg_steering(wf, g), 2), 2)
    assert np.allclose(music, [-4, 3], atol=0.5)
    assert np.allclose(angle.esprit(r, 2, wf), [-4, 3], atol=0.5)


def test_tdm_mimo_virtual_array_and_doppler_compensation():
    base = fmcw77(n_rx=4, n_chirps=192)
    mimo = orad.TDMMIMO(base, n_tx=3)
    assert mimo.n_rx == 12
    assert np.allclose(np.diff(mimo.positions[:, 0]), mimo.wavelength / 2)  # gap-free virtual ULA
    assert mimo.max_velocity == pytest.approx(base.max_velocity / 3)
    tgt = orad.Target(20, 5.0, 23.0, snr_db=0)
    res = orad.RadarPipeline(mimo, orad.PipelineSettings(static_clutter_removal=False)).process(
        orad.simulate_frame(mimo, [tgt], rng=1))
    d = max(res.detections, key=lambda d: d.snr_db)
    assert d.angle_deg == pytest.approx(23.0, abs=0.5)  # wrong by ~3.5 deg without compensation
    assert d.velocity == pytest.approx(5.0, abs=0.1)


def test_staggered_prf_unwrap():
    spans = [2 * 19.47, 2 * 16.2]
    for v in [63.2, -41.0, 7.5]:
        est, rms = amb.unwrap([float(amb.fold(v, s)) for s in spans], spans, limit=150)
        assert est == pytest.approx(v, abs=1e-6) and rms < 1e-6


def test_ambiguity_function_lfm():
    wf = orad.Pulsed(fc=3e9, pulse=orad.LFMPulse(10e-6, 5e6), pri=100e-6, n_pulses=4, sample_rate=20e6)
    d, f, a = amb.ambiguity_function(wf.reference(), 20e6, max_delay=2e-6, dopplers=np.array([0.0]))
    width = np.ptp(d[a[0] > 0.5])
    assert width == pytest.approx(1 / 5e6, rel=0.1)  # delay resolution ~ 1/B


def test_channel_calibration_restores_angle():
    wf = fmcw77(8)
    err = calibration.channel_errors(8, 30, 1.5, rng=1)
    p0 = orad.RadarPipeline(wf, orad.PipelineSettings(static_clutter_removal=False))
    ref = p0.process(orad.simulate_frame(wf, [orad.Target(10, 0, 0, snr_db=10)], rng=3) * err[:, None, None])
    d0 = max(ref.detections, key=lambda d: d.snr_db)
    cal = calibration.estimate_calibration(ref.rd_cube[:, d0.doppler_bin, d0.range_bin], wf, 0)
    raw = orad.simulate_frame(wf, [orad.Target(25, 3, -20, snr_db=0)], rng=4)
    clean = max(p0.process(raw).detections, key=lambda d: d.snr_db).angle_deg
    fixed = orad.RadarPipeline(wf, orad.PipelineSettings(static_clutter_removal=False, channel_calibration=cal))
    got = max(fixed.process(raw * err[:, None, None]).detections, key=lambda d: d.snr_db).angle_deg
    assert got == pytest.approx(clean, abs=0.05)


def test_alpha_beta():
    """Constant-velocity target, 0.3 m noise: velocity recovered without a Doppler measurement."""
    errs = []
    for seed in range(20):
        f = orad.AlphaBetaFilter(0.2)  # Kalata beta ~0.022
        rng = np.random.default_rng(seed)
        for k in range(80):
            x, v = f.update(100 + 5 * 0.1 * k + rng.normal(0, 0.3), 0.1 * k)
        errs.append((x - (100 + 5 * 7.9), v - 5))
    rms = np.sqrt(np.mean(np.square(errs), axis=0))
    assert rms[0] < 0.3 and rms[1] < 0.4


def test_sar_resolves_two_points_at_theoretical_resolution():
    wf = orad.FMCW(fc=24e9, bandwidth=500e6, chirp_duration=1e-3, sample_rate=1e6, n_samples=1000,
                   n_chirps=1)
    pos = np.arange(-0.5, 0.5, wf.wavelength / 4)
    res = sar.cross_range_resolution(wf.wavelength, 20, 1.0)  # ~0.12 m
    raw = sar.simulate_rail_sar(wf, [(0.0, 20.0, 0), (2.5 * res, 20.0, 0)], pos, rng=0)
    xg = np.arange(-1, 1, 0.005)
    img = sar.backproject(raw, wf, pos, xg, np.array([20.0]))
    peaks = angle.find_peaks_1d(xg, np.abs(img[0]) ** 2, 2)
    assert np.allclose(peaks, [0.0, 2.5 * res], atol=0.03)


# ---- MIT coffee-can radar ---------------------------------------------------

def test_coffee_can_wav_round_trip(tmp_path):
    x = np.sin(np.linspace(0, 20, 1000)) * 0.5
    cc.write_wav(tmp_path / "a.wav", 44100, [x, -x])
    fs, d = cc.read_wav(tmp_path / "a.wav")
    assert fs == 44100 and d.shape == (1000, 2) and np.allclose(d[:, 0], x, atol=1e-4)


def test_coffee_can_ranging_mode(tmp_path):
    wf = cc.coffee_can_fmcw()
    cc.synthesize_recording("ranging", tmp_path / "rti.wav", duration=4,
                            targets=[orad.Target(20, 1.0, snr_db=0), orad.Target(60, 0, snr_db=10)], rng=1)
    sync, video = cc.split_channels(cc.read_wav(tmp_path / "rti.wav")[1])
    t, prof = cc.ranging_profiles(sync, video)
    assert len(t) == pytest.approx(4 / 0.04, abs=2)
    r, db = cc.range_time_intensity(prof, wf)
    track = r[np.argmax(db, axis=1)]
    assert np.all(np.abs(track - 60) > 3)  # stationary target removed by the 2-pulse canceller
    coupling = (2 * 1.0 / wf.wavelength) / (2 * wf.slope / orad.C)  # range-Doppler coupling ~0.48 m
    assert np.median(track - (20 + t[1:])) == pytest.approx(coupling, abs=0.3)
    assert np.polyfit(t[1:], track, 1)[0] == pytest.approx(1.0, abs=0.05)  # range rate vs truth


def test_coffee_can_doppler_mode(tmp_path):
    cc.synthesize_recording("doppler", tmp_path / "d.wav", duration=2, targets=[orad.Target(30, -12, snr_db=0)],
                            rng=2)
    _, video = cc.split_channels(cc.read_wav(tmp_path / "d.wav")[1])
    t, sp, db = cc.doppler_time(video, cc.coffee_can_doppler())
    assert np.mean([cc.peak_speed(sp, row) for row in db]) == pytest.approx(12.0, abs=0.2)


def test_coffee_can_sar_mode(tmp_path):
    wf = cc.coffee_can_fmcw()
    pos = np.arange(0, 2.44, 0.0508) - 1.22  # 8 ft rail, 2-inch steps
    sc = [(-3, 25, 5), (4, 40, 5), (5.5, 40, 5)]
    cc.synthesize_recording("sar", tmp_path / "s.wav", scatterers=sc, rail_positions=pos, ramps_per_position=4,
                            rng=3)
    sync, video = cc.split_channels(cc.read_wav(tmp_path / "s.wav")[1])
    prof = cc.sar_positions(sync, video)
    assert len(prof) == len(pos)
    xg = np.arange(-10, 10, 0.05)
    img = sar.backproject(prof, wf, pos, xg, np.array([25.0, 40.0]))
    assert angle.find_peaks_1d(xg, np.abs(img[0]) ** 2, 1)[0] == pytest.approx(-3, abs=0.2)
    assert np.allclose(angle.find_peaks_1d(xg, np.abs(img[1]) ** 2, 2), [4, 5.5], atol=0.2)


def test_flat_api():
    for name in ["range_doppler", "ca_cfar_2d", "music_spectrum", "esprit", "backproject", "mti_filter",
                 "spectrogram", "PointCloud", "TDMMIMO", "unwrap", "estimate_calibration", "range_fft"]:
        assert name in orad.functions()


# ---- live DCA1000 capture (simulated board over real UDP) --------------------

def test_dca1000_live_capture_with_packet_loss():
    import threading
    import time

    from radarbench import datasets, live

    ns, nc, nrx, ntx = 64, 16, 4, 2
    fb = ns * nc * nrx * ntx * 2
    rng = np.random.default_rng(0)
    frames = [rng.integers(-3000, 3000, fb, dtype=np.int16) for _ in range(4)]  # includes negatives
    cap = live.DCA1000Stream(ns, nc, nrx, ntx, host_ip="127.0.0.1", data_port=0, config_port=0)
    got = []
    th = threading.Thread(target=lambda: got.extend(cap.frames(timeout=1.0)))
    th.start()
    time.sleep(0.2)
    live.simulate_dca1000(frames, cap.data_address, drop={20})  # packet 20 lies in frame 0
    th.join()
    cap.close()
    assert [k for k, _, _ in got] == [0, 1, 2, 3]
    assert got[0][2] == 1456 and all(lost == 0 for _, _, lost in got[1:])
    assert cap.lost_packets == 1
    for k, cube, _ in got[1:]:
        assert np.array_equal(cube, datasets.organize_ti_frame(frames[k], ns, nc, nrx, ntx))
    phys = datasets.organize_ti_frame(frames[1], ns, nc, nrx, ntx, layout="physical")
    assert phys.shape == (nrx, nc * ntx, ns)


def test_dca1000_packet_and_command_format():
    from radarbench import live

    seq, off, payload = live.parse_packet(live.make_packet(7, 123456789, b"\x01\x00\xff\xff"))
    assert (seq, off) == (7, 123456789) and np.frombuffer(payload, "<i2").tolist() == [1, -1]
    assert live.make_command("system_connect") == bytes.fromhex("5aa509000000aaee")  # TI documented bytes
