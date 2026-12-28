"""Problems found by trying RadarBench the way different new users would: each one stays fixed."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import radarbench as rb
from radarbench.devices import get_device, list_devices, open_recording

WF = rb.FMCW(
    fc=77e9, bandwidth=2.4e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=1
)


def test_one_track_is_not_two_targets_found():
    track = SimpleNamespace(range=20.0, radial_velocity=3.0, angle_deg=0.0)
    a, b = rb.Target(range=20, velocity=3), rb.Target(range=22, velocity=2)
    for truth in ([a, b], [b, a]):  # the order of the truth must not matter
        got = {m.truth.range: m for m in rb.match_tracks([track], truth)}
        assert got[20].matched and got[20].range_error == 0 and got[20].velocity_error == 0
        assert not got[22].matched


def test_a_track_going_the_other_way_does_not_count():
    track = SimpleNamespace(range=20.0, radial_velocity=3.0, angle_deg=0.0)
    assert not rb.match_tracks([track], [rb.Target(range=20, velocity=-3)])[0].matched


def test_padding_past_the_guard_cells_warns_and_the_advice_works():
    raw = rb.simulate_frame(WF, [rb.Target(range=10, velocity=2, snr_db=20)], rng=0)
    with pytest.warns(UserWarning, match="about 16 guard cells in range"):
        rb.RadarPipeline(WF, rb.PipelineSettings(range_fft_size=2048))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = rb.RadarPipeline(WF, rb.PipelineSettings(range_fft_size=2048, cfar_guard=(2, 16))).process(raw).detections
    best = max(found, key=lambda d: d.snr_db)
    assert abs(best.range - 10.006) < 0.01 and abs(best.velocity - 2) < 0.02


def test_every_reader_refuses_an_option_it_does_not_know():
    for name, _, _ in list_devices():
        with pytest.raises(TypeError, match="not_an_option"):
            next(iter(get_device(name).open("missing.file", not_an_option=1)))


def test_wrong_names_and_paths_are_explained(tmp_path):
    with pytest.raises(ValueError, match="did you mean 'ti-dca1000'"):
        get_device("ti-dca100")
    capture = tmp_path / "adc_data.bin"
    capture.write_bytes(bytes(64))
    with pytest.raises(FileNotFoundError, match="nope.cfg"):
        next(iter(open_recording(capture, device="ti-dca1000", cfg="nope.cfg")))
    with pytest.raises(ValueError, match="no chirp settings"):
        next(iter(open_recording(capture, device="ti-dca1000", cfg=capture)))


def test_matlab_export_says_the_speed_limit_of_the_whole_radar(tmp_path):
    loadmat = pytest.importorskip("scipy.io").loadmat
    from radarbench.devices.matlab import write_matlab

    radar = rb.TDMMIMO(WF, n_tx=2)
    raw = rb.simulate_frame(radar, [rb.Target(range=20, velocity=3, snr_db=0)], rng=0)
    said = loadmat(write_matlab(tmp_path / "x.mat", [raw], waveform=radar), simplify_cells=True)["radar"]
    # two transmitters take turns, so each is heard every second chirp: lambda / (4 * 2 * pri)
    assert said["max_velocity"] == pytest.approx(rb.C / 77e9 / (4 * 2 * 50e-6), rel=0.02)
    assert said["n_tx"] == 2


def test_the_default_trackers_tracks_can_be_drawn():
    pytest.importorskip("matplotlib").use("Agg")
    from radarbench.plotting import plot_tracks

    now = SimpleNamespace(id=1, state=np.array([1.0, 20.0, 0.5, 3.0]))
    line = plot_tracks([now]).get_lines()[0]
    assert np.allclose(line.get_xydata(), [[1, 20], [1.5, 23]])


def test_link_budget_promises_what_the_pipeline_delivers():
    """Eight receivers, a target the budget says is found half of the time: count how often it is."""
    radar = rb.FMCW(
        fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6, n_samples=256,
        n_chirps=128, n_rx=8
    )
    hw = rb.RadarHardware(tx_power_w=0.01, tx_gain_db=10, rx_gain_db=10, noise_figure_db=12)
    r, v = 103 * radar.range_resolution, 20 * radar.velocity_resolution  # on a cell, so nothing is lost between cells
    rcs = 10 ** ((6.5 - rb.link_budget(radar, hw, 1.0, r)["integrated_snr_db"]) / 10)
    said = rb.link_budget(radar, hw, rcs, r)
    pipe, n = rb.RadarPipeline(radar), 40
    found = 0
    for k in range(n):
        dets = pipe.process(rb.simulate_frame(radar, [rb.Target(range=r, velocity=v, rcs=rcs)], hw, rng=k)).detections
        found += any(abs(d.range - r) < 0.4 and abs(d.velocity - v) < 0.6 for d in dets)
    print(said["pd_exact"], found / n)
    # 6.5 dB in each of 8 receivers: nearly always found. A CFAR threshold costs about 1 dB of it.
    assert said["n_looks"] == 8 and said["pd_exact"] > 0.9
    assert found / n > 0.8
    beam = rb.link_budget(radar, hw, rcs, r, coherent_rx=True)
    assert beam["integrated_snr_db"] == pytest.approx(said["integrated_snr_db"] + 10 * np.log10(8))


def test_a_bad_sample_is_an_error_not_an_empty_street():
    raw = rb.simulate_frame(WF, [rb.Target(range=10, velocity=2, snr_db=20)], rng=0)
    raw[0, 5, 7] = np.nan
    with pytest.raises(ValueError, match="1 of 32768 raw samples are NaN"):
        rb.RadarPipeline(WF).process(raw)


def _seen_while_driving():
    """Seven posts seen from a radar that drives at 1 m/s: v_read = -(1 m/s) cos(angle)."""
    from radarbench.detection import Detection

    out = []
    for x, y in [(-3, 8), (3, 9), (-2.5, 14), (2.5, 17), (0.5, 20), (-4, 11), (4, 13)]:
        r = float(np.hypot(x, y))
        out.append(Detection(r, -y / r, float(np.degrees(np.arctan2(x, y))), 30.0, 1e3, 0, 0, angle_std_deg=0.5))
    return out


@pytest.mark.parametrize("std, known", [(0.8, False), (0.02, True)])
def test_an_unknown_own_speed_is_said_out_loud(std, known):
    dets = _seen_while_driving()
    for d in dets:
        d.velocity_std = std  # 0.8 m/s: the pipeline's default, widened for people
    tracker = rb.Tracker(frame="world")
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        for k in range(3):
            tracker.update(dets, 0.05 * k, ego="estimate")
    said = [w for w in said if "own speed" in str(w.message)]
    assert len(said) == (0 if known else 1)  # once, not every frame
    if known:
        assert tracker.last_ego_estimate.velocity[1] == pytest.approx(1.0, abs=0.02)
    else:
        assert "velocity_std_floor=0" in str(said[0].message)


def test_a_negative_distance_is_an_error():
    with pytest.raises(ValueError, match="dog.*negative"):
        rb.simulate_frame(rb.FMCW(77e9, 6e8, 40e-6, 10e6, 64, 16), [rb.Target(range=-5.0, label="dog")])


@pytest.mark.parametrize("samples, planned, says",
                         [(100, 0, "not a whole number"), (32, 1, "ask for 1"), (64, 0, None), (64, 2, None)])
def test_settings_that_do_not_fit_a_ti_file_are_pointed_out(tmp_path, samples, planned, says):
    """The file holds bare numbers, so the wrong settings used to give scrambled frames without a word."""
    raw = tmp_path / "adc_data.bin"
    np.zeros(2 * 64 * 16 * 4 * 2, np.int16).tofile(raw)  # 2 frames: 64 samples, 16 chirps, 4 receivers, I and Q
    cfg = "\n".join(
        [
            "channelCfg 15 1 0",
            "adcCfg 2 1",
            f"profileCfg 0 77 100 6 60 0 0 40 1 {samples} 6000 0 0 30",
            "chirpCfg 0 0 0 0 0 0 0 1",
            f"frameCfg 0 0 16 {planned} 100 1 0",
        ]
    )
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        next(iter(open_recording(raw, cfg=cfg)))
    told = [str(w.message) for w in seen if "may not belong" in str(w.message)]
    assert (says is None and not told) or says in told[0]
