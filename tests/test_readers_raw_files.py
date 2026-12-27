"""Raw-file readers against the marks of ``tests/evidence/readers/bar.json``: files built from the documents alone."""

import itertools
import math

import numpy as np
import pytest

import radarbench as rb
from radarbench import aeris10 as ae
from radarbench.devices import open_recording

ORDERS = [",".join(p) for p in itertools.permutations(("pulse", "rx", "fast"))]


def write_flat(path, cube, sample_format, order):
    """The bytes a recorder would leave: axes slowest first, I before Q, little-endian."""
    x = cube.transpose([("rx", "pulse", "fast").index(a) for a in order.split(",")]).ravel()
    if sample_format in ("complex64", "complex128"):
        x.astype("<c8" if sample_format == "complex64" else "<c16").tofile(path)
        return
    kind = "<i2" if sample_format.startswith("int16") else "<f4"
    x = x * 300 if kind == "<i2" else x
    if sample_format.endswith("iq"):
        x = np.stack([x.real, x.imag], axis=-1).ravel()
    (np.round(x) if kind == "<i2" else x).astype(kind).tofile(path)


def test_flat_binary_in_every_layout(tmp_path):
    rng = np.random.default_rng(100)
    formats = ["complex64", "complex128", "int16_iq", "float32_iq", "int16_real", "float32_real"]
    every = list(itertools.product(formats, ORDERS))
    for k in range(100):
        sample_format, order = every[k % len(every)]
        fc = float(rng.choice([10e9, 24e9, 60e9, 77e9]))
        real = sample_format.endswith("real")
        wf = rb.FMCW(fc, 5e8, 32e-6, 8e6, int(rng.choice([128, 200])), int(rng.choice([32, 48])), 8e-6, 4, complex_adc=not real)
        cell = wf.velocity_resolution
        r, az = rng.uniform(4, 0.8 * wf.max_range), rng.uniform(-50, 50)
        v = rng.uniform(cell, 0.8 * wf.max_velocity) * rng.choice([-1, 1])
        frames = [rb.simulate_frame(wf, [rb.Target(r, v, az, snr_db=5)], rng=int(rng.integers(1e9))) for _ in range(2)]
        path = tmp_path / "recording.dat"
        write_flat(path, np.concatenate([f[None] for f in frames])[0], sample_format, order)
        (fr,) = open_recording(path, device="raw-binary", waveform=wf, sample_format=sample_format, order=order)
        d = max(rb.RadarPipeline(wf).process(fr.raw).detections, key=lambda q: q.snr_db)
        what = (k, sample_format, order, r, v, az, d)
        assert abs(d.range - (r + v * wf.dwell_time / 2)) < wf.range_resolution / 2, what
        assert abs(d.velocity - v) < cell / 2 and np.sign(d.velocity) == np.sign(v), what
        assert abs(d.angle_deg - az) < 2, what


def aeris_bytes(r, v, rng):
    """One frame as the radar's published logic sends it: + Doppler = approaching, two pulse rates, unshifted FFTs."""
    cell = round(2 * r / ae.C * ae.FS_DDC * 64 / 1024)
    t = np.r_[np.arange(16) * ae.PRI_LONG, 16 * ae.PRI_LONG + np.arange(16) * ae.PRI_SHORT]
    x = 2 * (rng.normal(size=(32, 64)) + 1j * rng.normal(size=(32, 64)))
    x[:, cell] += 1000 * np.exp(-4j * math.pi * v * ae.FC / ae.C * t)
    w = np.hamming(16)[:, None]
    maps = np.round(np.concatenate([np.fft.fft(x[:16] * w, axis=0), np.fft.fft(x[16:] * w, axis=0)]).T / 8)
    flags = np.zeros((64, 32), bool)
    for half in (0, 16):
        flags[cell, half + np.argmax(abs(maps[cell, half : half + 16]))] = True
    return ae.build_stream(ae.Aeris10Frame(maps, np.zeros_like(maps), flags))


def test_aeris10_captures(tmp_path):
    rng = np.random.default_rng(30)
    wave = ae.C / ae.FC
    cell = wave / (2 * 16 * ae.PRI_LONG)
    for k in range(30):
        r, v = rng.uniform(100, 1400), rng.uniform(cell, 80) * rng.choice([-1, 1])
        path = tmp_path / "capture.bin"
        path.write_bytes(aeris_bytes(r, v, rng))
        (fr,) = open_recording(path, device="aeris10")
        (d,) = fr.detections
        assert abs(d.range - r) <= ae.RANGE_BIN_M, (k, r, v, d)
        assert abs(d.velocity - v) <= cell and np.sign(d.velocity) == np.sign(v), (k, r, v, d)
        # the map itself, not only the radar's own detections
        i, j = np.unravel_index(np.argmax(fr.rd), fr.rd.shape)
        folded = (v + wave / (4 * ae.PRI_LONG)) % (wave / (2 * ae.PRI_LONG)) - wave / (4 * ae.PRI_LONG)
        off = abs(fr.rd_axes["velocity"][i] - folded)
        assert min(off, wave / (2 * ae.PRI_LONG) - off) <= cell, (k, v, folded)
        assert abs(fr.rd_axes["range"][j] - r) <= ae.RANGE_BIN_M


def write_mat(path, name, x, version):
    """A .mat file as MATLAB lays it out: version 5, or 7.3 (HDF5, axes reversed, complex as real/imag pairs)."""
    if version == 5:
        pytest.importorskip("scipy.io").savemat(path, {name: x})
        return
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w", userblock_size=512) as f:
        y = x.T
        if np.iscomplexobj(y):
            pair = np.empty(y.shape, dtype=[("real", y.real.dtype), ("imag", y.real.dtype)])
            pair["real"], pair["imag"] = y.real, y.imag
            y = pair
        d = f.create_dataset(name, data=y)
        d.attrs["MATLAB_class"] = np.bytes_("double" if x.real.dtype == np.float64 else "single")
    with open(path, "r+b") as f:
        f.write(b"MATLAB 7.3 MAT-file".ljust(124) + b"\x00\x02IM")


def test_matlab_files_in_every_layout(tmp_path):
    rng = np.random.default_rng(73)
    for k in range(100):
        two, frames, real = k % 3 == 0, k % 2 == 0, k % 5 == 0
        n_tx, fc = 2 if two else 1, float(rng.choice([10e9, 24e9, 77e9]))
        base = rb.FMCW(fc, 5e8, 32e-6, 8e6, 128, 32 * n_tx, 8e-6, 4, complex_adc=not real)
        half = base.wavelength / 2
        wf = rb.TDMMIMO(base=base, tx_positions=((0.0, 0.0), (4 * half, 0.0))) if two else base
        cell = wf.velocity_resolution
        r, az = rng.uniform(4, 0.8 * wf.max_range), rng.uniform(-50, 50)
        v = rng.uniform(cell, 0.8 * wf.max_velocity) * rng.choice([-1, 1])
        raw = [rb.simulate_frame(wf, [rb.Target(r, v, az, snr_db=5)], rng=int(rng.integers(1e9))) for _ in range(1 + frames)]
        x = np.stack(raw)  # frame, rx, pulse (transmitters in turn), fast
        x = x.reshape(len(x), 4, -1, n_tx, x.shape[-1])
        names = ["frame", "rx", "pulse", "tx", "fast"]
        for gone, there in (("tx", two), ("frame", frames)):
            if not there:
                x, names = x.squeeze(names.index(gone)), [n for n in names if n != gone]
        order = rng.permutation(len(names))
        x = x.transpose(order).astype(rng.choice(["f4", "f8"]) if real else rng.choice(["c8", "c16"]))
        path = tmp_path / f"r{k}.mat"
        write_mat(path, "adc", x, 5 if k % 4 else 7.3)
        got = list(open_recording(path, device="matlab", waveform=wf, dims=tuple(names[i] for i in order)))
        assert len(got) == len(raw)
        for fr in got:
            d = max(rb.RadarPipeline(wf).process(fr.raw).detections, key=lambda q: q.snr_db)
            what = (k, [names[i] for i in order], r, v, az, d)
            assert abs(d.range - (r + v * base.dwell_time / 2)) < base.range_resolution / 2, what
            assert abs(d.velocity - v) < cell / 2 and np.sign(d.velocity) == np.sign(v), what
            assert abs(d.angle_deg - az) < 2, what
