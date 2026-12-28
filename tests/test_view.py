"""``radarbench view``, and the settings it uses for real recordings."""

import sys

import numpy as np
import pytest

import radarbench as rb
from radarbench import view
from radarbench.__main__ import main
from radarbench.devices import Frame
from radarbench.devices.native import write_recording

RADAR = rb.FMCW(77e9, 6e8, 40e-6, 10e6, 256, 64, 10e-6, 4)


@pytest.fixture
def recording(tmp_path):
    """Someone walking away at 1.5 m/s from 12 m, and a car coming closer at 6 m/s from 25 m."""
    scene = [rb.Target(12, 1.5, -10, snr_db=5), rb.Target(25, -6, 20, snr_db=5)]
    frames = [Frame(t=t, raw=raw, waveform=RADAR) for t, raw, _ in rb.simulate_scene(RADAR, scene, 12, 0.1, rng=0)]
    return write_recording(tmp_path / "street.orad.npz", frames, waveform=RADAR)


def test_objects_come_out_with_the_right_distance_and_speed(recording):
    seen = view.read(recording)
    assert (seen.device, len(seen.shots), seen.more) == ("radarbench", 12, False)
    last = {round(r): (r, v) for r, v in (view._range_speed(*o[1:]) for o in seen.shots[-1].tracks)}
    t = seen.shots[-1].t
    assert last[round(12 + 1.5 * t)] == pytest.approx((12 + 1.5 * t, 1.5), abs=0.1)
    assert last[round(25 - 6 * t)] == pytest.approx((25 - 6 * t, -6), abs=0.1)
    text = view.describe(seen)
    assert "+1.5 m/s" in text and "-6.0 m/s" in text and "77.0 GHz" in text
    short = view.read(recording, frames=3)
    assert len(short.shots) == 3 and "there is more" in view.describe(short)


@pytest.mark.parametrize("name", ["a.png", "a.gif"])
def test_command_writes_a_picture_or_a_film(recording, tmp_path, capsys, name):
    pytest.importorskip("matplotlib")
    assert main(["view", str(recording), "--frames", "3", "--save", str(tmp_path / name)]) == 0
    assert (tmp_path / name).stat().st_size > 5000 and "3 frames" in capsys.readouterr().out


def test_picture_has_speed_along_the_bottom_and_distance_up_the_side(recording):
    plt = pytest.importorskip("matplotlib.pyplot")
    seen = view.read(recording, frames=3)
    fig = view.draw(seen, 0)
    ax = fig.axes[0]
    assert ax.get_xlabel().startswith("Speed") and ax.get_ylabel().startswith("Distance")
    v, r = next(line for line in ax.lines if len(line.get_xdata())).get_data()
    assert sorted(zip(np.round(r), np.round(v, 1))) == [(12, 1.5), (25, -6)]
    plt.close(fig)


def test_kinds_without_a_map_or_without_distance(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    cw = rb.CWDoppler(24e9, 8000, 1024)
    raw = rb.simulate_frame(cw, [rb.Target(10, 3.0, snr_db=5)], rng=0)
    one = write_recording(tmp_path / "cw.orad.npz", [Frame(raw=raw, waveform=cw)], waveform=cw)
    points = [Frame(t=k, detections=[rb.Detection(9.0, -1.0, 30.0, 12.0, 1.0, -1, -1)]) for k in range(3)]
    two = write_recording(tmp_path / "points.orad.npz", points)
    speeds = [Frame(t=k, detections=[rb.Detection(float("nan"), -1.0, float("nan"), 12.0, 1.0, -1, -1)]) for k in range(3)]
    three = write_recording(tmp_path / "speed.orad.npz", speeds)
    for path, title in ((one, "Doppler spectrum"), (two, "From above"), (three, "Speed over time")):
        fig = view.draw(view.read(path))
        assert [ax.get_title() for ax in fig.axes] == [title]
        plt.close(fig)


def test_command_says_what_is_wrong(tmp_path, capsys, monkeypatch, recording):
    assert main(["view", str(tmp_path / "nope.bin")]) == 1 and "no such file" in capsys.readouterr().err
    (tmp_path / "x.dat").write_bytes(b"1234")
    assert main(["view", str(tmp_path / "x.dat")]) == 1 and "--device" in capsys.readouterr().err
    assert main(["view", str(recording), "--device", "ti-dca"]) == 1 and "ti-dca1000" in capsys.readouterr().err
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    assert main(["view", str(recording), "--frames", "2"]) == 1
    told = capsys.readouterr()
    assert "street.orad.npz: 2 frames" in told.out and "radarbench[plot]" in told.err
    assert main(["view", str(recording), "--frames", "2", "--text"]) == 0
    assert main(["devices"]) == 0 and "ti-dca1000" in capsys.readouterr().out


def test_settings_for_recordings_drop_what_the_receiver_adds_and_keep_the_object():
    """A real receiver: a constant offset, and slow noise from the transmitter's leakage in the nearest metre."""
    rng, found, junk = np.random.default_rng(1), {}, {}
    n_rx, n_chirps, n = RADAR.raw_shape
    near = np.exp(2j * np.pi * np.array([0.2, 1.1])[:, None] * np.arange(n) / n)
    for name, settings in (("plain", None), ("recording", rb.PipelineSettings.for_recordings(RADAR))):
        pipe, rng = rb.RadarPipeline(RADAR, settings), np.random.default_rng(1)
        found[name], junk[name] = 0, 0
        for k in range(10):
            raw = rb.simulate_frame(RADAR, [rb.Target(12, 1.5, -10, snr_db=5)], rng=k)
            flutter = rng.normal(size=(n_rx, n_chirps, 2)) + 1j * rng.normal(size=(n_rx, n_chirps, 2))
            raw = raw + 1.5 * flutter @ near + 3 * rng.normal(size=(n_rx, n_chirps, 1))
            d = pipe.process(raw).detections
            hits = [q for q in d if abs(q.range - 12) < 0.3 and abs(q.velocity - 1.5) < 0.2]
            found[name] += bool(hits)
            junk[name] += len(d) - len(hits)
    assert found == {"plain": 10, "recording": 10}
    assert junk["plain"] > 100 and junk["recording"] <= 2


def test_settings_for_recordings_fit_every_radar():
    s = rb.PipelineSettings.for_recordings(RADAR, min_range=0, pfa=1e-4)
    assert (s.min_range, s.pfa, s.chirp_offset, s.cfar_equalise) == (0, 1e-4, "mean", True)
    others = [
        rb.CWDoppler(24e9, 8000, 1024),
        rb.Pulsed(10e9, rb.LFMPulse(1e-6, 10e6), 50e-6, 32, 20e6),
        rb.FMCW(24e9, 2e8, 1e-3, 44100, 40, 16),
        rb.TDMMIMO(rb.FMCW(77e9, 6e8, 40e-6, 10e6, 256, 64, 10e-6, 4), n_tx=2),
    ]
    for wf in others:
        s = rb.PipelineSettings.for_recordings(wf)
        rb.RadarPipeline(wf, s).process(rb.simulate_frame(wf, [], rng=0))
        assert s.min_range is None or s.min_range >= wf.min_range


def test_max_range_leaves_out_what_is_farther():
    raw = rb.simulate_frame(RADAR, [rb.Target(12, 1.5, snr_db=5), rb.Target(25, -6, snr_db=5)], rng=0)
    d = rb.RadarPipeline(RADAR, rb.PipelineSettings(max_range=20)).process(raw).detections
    assert [round(q.range) for q in d] == [12]


def test_wall_echo_is_marked_and_a_second_person_is_not():
    """A walker, his copy off a wall, someone equally strong behind him, and a parked object that is weak."""
    walls = view._WallEchoes()

    def point(r, v, power):
        return rb.Detection(r, v, 0.0, 20.0, power, -1, -1)

    for k in range(10):
        t = 0.1 * k
        there = {
            1: (4 - 1.2 * t, -1.2, 1e9),
            2: (7 - 0.9 * t, -0.9, 1e9 * (4 / 7) ** 4 * 10**-1.5),  # farther, slower, 15 dB too weak
            3: (9 - 1.2 * t, -1.2, 1e9 * (4 / 9) ** 4),  # as strong as a person is there
            4: (11.0, 0.0, 1e4),
            5: (13 + 1.0 * t, 1.0, 1e4),  # weak, but walking the other way
        }
        tracks = [(n, 0.0, r, 0.0, v) for n, (r, v, _) in there.items()]
        echoes = walls.judge(tracks, [point(*x) for x in there.values()], t)
    assert echoes == {2}


def test_likely_echoes_are_counted_apart_in_words(recording):
    seen = view.read(recording)
    assert "likely echoes" not in view.describe(seen)
    for s in seen.shots:
        s.echoes = {s.tracks[0][0]} if s.tracks else set()
    assert "1 more is likely an echo" in view.describe(seen)
