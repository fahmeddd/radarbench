"""MATLAB files: what is written reads back, foreign layouts are put in order, and real TI data stays the same."""

import math
import os
from pathlib import Path

import numpy as np
import pytest

import radarbench as rb
from radarbench.devices import Frame, guess_device, open_recording
from radarbench.devices.matlab import load_mat, to_cube, write_matlab

pytest.importorskip("scipy")
from scipy.io import savemat  # noqa: E402

C = 299_792_458.0


def fmcw(**k):
    a = dict(fc=77e9, bandwidth=600e6, chirp_duration=40e-6, sample_rate=8e6, n_samples=256, n_chirps=64, n_rx=4)
    return rb.FMCW(**{**a, **k})


SCENE = [rb.Target(20, 3.0, 15.0, snr_db=5), rb.Target(35, -6.0, -20.0, snr_db=8)]


def _found(wf, raw, scene=SCENE, half=None):
    """Range, velocity and angle of every target against the truth at mid-frame."""
    dets = rb.RadarPipeline(wf).process(raw).detections
    for tg in scene:
        r = tg.range + tg.velocity * wf.dwell_time / 2
        d = min(dets, key=lambda d: abs(d.range - r) / wf.range_resolution + abs(d.velocity - tg.velocity))
        assert abs(d.range - r) < 0.2 * wf.range_resolution
        assert abs(d.velocity - tg.velocity) < 0.1
        assert abs(d.angle_deg - tg.angle_deg) < 1.5
    return dets


@pytest.mark.parametrize("kind", ["fmcw", "real", "tdm", "pulsed", "cw"])
def test_round_trip(tmp_path, kind):
    wf = {
        "fmcw": fmcw(),
        "real": fmcw(complex_adc=False),
        "tdm": rb.TDMMIMO(base=fmcw(), tx_positions=((0.0, 0.0), (4 * C / 77e9 / 2, 0.0))),
        "pulsed": rb.Pulsed(fc=9.4e9, pulse=rb.LFMPulse(2e-6, 5e6), pri=125e-6, n_pulses=16, sample_rate=10e6),
        "cw": rb.CWDoppler(fc=24e9, sample_rate=4e3, n_samples=512),
    }[kind]
    frames = [Frame(t=0.5 * k, raw=rb.simulate_frame(wf, SCENE[:1], rng=k), waveform=wf) for k in range(2)]
    path = write_matlab(tmp_path / "run1", frames)
    assert guess_device(path) == ["matlab"]
    back = list(open_recording(path))
    assert [f.t for f in back] == [0.0, 0.5]
    for a, b in zip(frames, back):
        assert type(b.waveform) is type(wf) and b.waveform.raw_shape == wf.raw_shape
        np.testing.assert_allclose(b.raw, a.raw, atol=1e-5 * abs(a.raw).max())


def test_what_matlab_sees(tmp_path):
    wf = fmcw()
    raw = rb.simulate_frame(wf, SCENE, rng=0)
    dets = rb.RadarPipeline(wf).process(raw).detections
    m = load_mat(write_matlab(tmp_path / "a.mat", [Frame(raw=raw, waveform=wf, detections=dets)]))
    assert m["data"].shape == (256, 4, 64, 1)  # samples x receivers x pulses x frames
    assert m["radar"]["fc"].item() == 77e9 and m["radar"]["slope"].item() == pytest.approx(wf.slope)
    np.testing.assert_allclose(np.ravel(m["detections"]["range"]), [d.range for d in dets])
    np.testing.assert_allclose(np.ravel(m["detections"]["velocity"]), [d.velocity for d in dets])
    back = next(iter(open_recording(tmp_path / "a.mat")))
    assert [(d.range, d.velocity, d.angle_deg) for d in back.detections] == [(d.range, d.velocity, d.angle_deg) for d in dets]


def test_data_made_the_way_matlab_does(tmp_path):
    """Echoes written out by hand, mixed as MATLAB's dechirp does, xref .* conj(x): range, speed and side come out right."""
    wf = fmcw()
    t = np.arange(256) / 8e6
    sweep = lambda q: np.exp(2j * np.pi * (wf.fc * q + 0.5 * wf.slope * q**2))  # noqa: E731
    cube = np.zeros((256, 4, 64), complex)
    for r, v, az in ((20.0, 3.0, 15.0), (35.0, -6.0, -20.0)):
        for n in range(64):
            for m in range(4):  # element m stands m half wavelengths to the right, nearer to an object on the right
                away = 2 * (r + v * (n * wf.pri + t)) - m * wf.wavelength / 2 * math.sin(math.radians(az))
                cube[:, m, n] += sweep(t) * np.conj(sweep(t - away / C))
    cube += 0.3 * (np.random.default_rng(0).normal(size=(2, *cube.shape)) * [[[[1]]], [[[1j]]]]).sum(0)
    savemat(tmp_path / "x.mat", {"rx": cube, "note": "hand made"})
    _found(wf, next(iter(open_recording(tmp_path / "x.mat", waveform=wf))).raw)
    # an array numbered from right to left, and data mixed the other way round
    savemat(tmp_path / "y.mat", {"run": {"adc": np.conj(cube[:, ::-1])}})
    f = next(iter(open_recording(tmp_path / "y.mat", waveform=wf, variable="run.adc", conjugate=True, mirror=True)))
    _found(wf, f.raw)


def test_version_7_3(tmp_path):
    h5py = pytest.importorskip("h5py")
    wf = fmcw()
    raw = rb.simulate_frame(wf, SCENE, rng=0).astype(np.complex128)
    with h5py.File(tmp_path / "big.mat", "w", userblock_size=512) as f:  # as MATLAB stores it: axes backwards, real and imag
        pairs = np.empty(raw.transpose(1, 0, 2).shape, dtype=[("real", "f8"), ("imag", "f8")])
        pairs["real"], pairs["imag"] = raw.transpose(1, 0, 2).real, raw.transpose(1, 0, 2).imag
        f["cube"] = pairs
    with open(tmp_path / "big.mat", "r+b") as f:
        f.write(b"MATLAB 7.3 MAT-file, Platform: GLNXA64".ljust(124) + b"\x00\x02IM")
    np.testing.assert_array_equal(next(iter(open_recording(tmp_path / "big.mat", waveform=wf))).raw, raw)


def test_axes_in_any_order():
    x = np.arange(2 * 3 * 4 * 5 * 2).reshape(2, 3, 4, 5, 2)  # frame, pulse, tx, fast, rx
    y = to_cube(x, ("frame", "pulse", "tx", "fast", "rx"))
    assert y.shape == (2, 2, 12, 5)
    assert y[1, 0, 2 * 4 + 3, 4] == x[1, 2, 3, 4, 0]  # third round, fourth transmitter
    with pytest.raises(ValueError, match="once"):
        to_cube(x, ("fast", "fast", "pulse"))


def test_clear_errors(tmp_path):
    wf = fmcw()
    savemat(tmp_path / "a.mat", {"p": np.zeros((4, 5, 6)), "q": np.zeros((7, 8, 9))})
    with pytest.raises(ValueError, match="how the radar was set"):
        next(iter(open_recording(tmp_path / "a.mat")))
    with pytest.raises(ValueError, match="which variable"):
        next(iter(open_recording(tmp_path / "a.mat", waveform=wf)))
    with pytest.raises(KeyError, match="no variable"):
        next(iter(open_recording(tmp_path / "a.mat", waveform=wf, variable="z")))
    with pytest.raises(ValueError, match="check dims"):
        next(iter(open_recording(tmp_path / "a.mat", waveform=wf, variable="p")))
    with pytest.raises(ValueError, match="waveform"):
        write_matlab(tmp_path / "b.mat", np.zeros((4, 64, 256)))


def test_doppler_sign_keeps_a_movers_range(tmp_path):
    wf, true = fmcw(), rb.Target(20.0, 12.0, 0.0, snr_db=10)
    raw = rb.simulate_frame(wf, [rb.Target(20.0 + 24.0 * wf.dwell_time / 2, -12.0, snr_db=10)], rng=0)  # same middle, other sign
    savemat(tmp_path / "z.mat", {"x": raw.transpose(2, 0, 1)})
    f = next(iter(open_recording(tmp_path / "z.mat", waveform=wf, doppler_sign=-1)))
    d = max(rb.RadarPipeline(f.waveform).process(f.raw).detections, key=lambda d: d.snr_db)
    assert d.velocity == pytest.approx(12, abs=0.05)
    assert d.range == pytest.approx(true.range + 12 * wf.dwell_time / 2, abs=0.02)


def test_mirror_refuses_several_transmitters(tmp_path):
    wf = rb.TDMMIMO(base=fmcw(), tx_positions=((0.0, 0.0), (0.0078, 0.0)))
    savemat(tmp_path / "z.mat", {"x": np.zeros((256, 4, 64))})
    with pytest.raises(ValueError, match="one transmitter"):
        next(iter(open_recording(tmp_path / "z.mat", waveform=wf, mirror=True)))


@pytest.mark.realdata
def test_real_recording_of_a_ti_board():
    """Raw frames of a TI AWR1843 that its owners published as .mat files (Gao et al.): the reader gives the same samples as
    the loader behind docs/validation.md section 5, whose range and velocity were checked there against labels."""
    from radarbench.validation.raw_adc_awr1843 import read_frame, waveform

    root = os.environ.get("RADARBENCH_DATA_DIR")
    files = sorted(Path(root or "/none").glob("gao_*/Automotive/*/radar_raw_frame/*.mat"))[::200][:10]
    if not files:
        pytest.skip("set RADARBENCH_DATA_DIR to a folder with the Gao et al. raw frames")
    for f in files:
        got = next(iter(open_recording(f, waveform=waveform(), dims=("fast", "pulse", "rx", "tx"))))
        np.testing.assert_array_equal(got.raw, read_frame(f))
