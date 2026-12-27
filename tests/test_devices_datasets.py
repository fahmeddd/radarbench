"""Interchange formats and public datasets: radarbench native, ROS messages/bags, nuScenes, VoD,
RadarScenes, CARRADA/RADDet maps.

Every file here is built byte-for-byte from the published layout (struct.pack /
hand-written headers), decoded with radarbench, and checked value by value. No
dataset or ROS code is executed.
"""

import json
import math
import sqlite3
import struct
import zipfile

import numpy as np
import pytest

import radarbench as orad
from radarbench.detection import Detection
from radarbench.devices import Frame, get_device, guess_device, open_recording
from radarbench.devices import datasets_auto as DA
from radarbench.devices import native as N
from radarbench.devices import ros as R
from radarbench.pointcloud import PointCloud
from radarbench.simulate import CartesianTarget, Target
from radarbench.waveforms import (
    FMCW,
    TDMMIMO,
    CWDoppler,
    LFMPulse,
    PhaseCodedPulse,
    Pulsed,
    RectPulse,
    barker,
    frank,
    p4,
    ura,
)

C = orad.waveforms.C

ALL_WAVEFORMS = [
    FMCW(77e9, 1e9, 40e-6, 10e6, 256, 64, 10e-6, 4),
    FMCW(24e9, 250e6, 1e-3, 128e3, 128, 16, n_rx=1, complex_adc=False),
    FMCW(77e9, 1e9, 40e-6, 10e6, 64, 32, n_rx=4, rx_positions=ura(2, 2, 1.9e-3, 2.1e-3)),
    CWDoppler(24.125e9, 10e3, 512, 2, rx_spacing=0.006),
    CWDoppler(10.525e9, 8e3, 1024, complex_adc=False),
    Pulsed(3e9, RectPulse(1e-6), 1e-4, 32, 2e6, n_rx=4, rx_positions=ura(2, 2, 0.05)),
    Pulsed(3e9, LFMPulse(10e-6, -5e6), 1e-4, 32, 10e6, blank_during_tx=False),
    Pulsed(3e9, PhaseCodedPulse(tuple(barker(13)), 1e-7), 1e-4, 16, 10e6),
    Pulsed(3e9, PhaseCodedPulse(tuple(frank(4)), 1e-7), 1e-4, 16, 10e6),
    Pulsed(9.4e9, PhaseCodedPulse(tuple(p4(7)), 2e-7), 2e-4, 8, 5e6, n_rx=2),
    TDMMIMO(FMCW(77e9, 1e9, 40e-6, 10e6, 64, 63, n_rx=4), 3),
    TDMMIMO(FMCW(77e9, 1e9, 40e-6, 10e6, 64, 64, n_rx=4), tx_positions=((0.0, 0.0), (0.0078, 0.0019))),
]


# ---------------------------------------------------------------- native format

@pytest.mark.parametrize("wf", ALL_WAVEFORMS, ids=lambda w: type(w).__name__)
def test_native_waveform_round_trip_exact(wf, tmp_path):
    d = json.loads(json.dumps(N.waveform_to_dict(wf)))  # through real JSON text
    w2 = N.waveform_from_dict(d)
    assert type(w2) is type(wf) and w2 == wf
    for prop in ("pri", "n_pulses", "wavelength", "max_velocity", "range_resolution", "max_range", "raw_shape"):
        assert getattr(w2, prop) == getattr(wf, prop) or (np.isnan(getattr(wf, prop)) and np.isnan(getattr(w2, prop)))
    assert np.array_equal(w2.positions, wf.positions)
    p = tmp_path / "w.orad.npz"
    N.write_recording(p, [Frame(t=0.0)], waveform=wf)
    with N.read_recording(p) as rec:
        assert rec.waveform == wf and rec.frame(0).waveform == wf


def test_native_all_kinds_exact(tmp_path):
    rng = np.random.default_rng(1)
    raw = (rng.standard_normal((2, 8, 16)) + 1j * rng.standard_normal((2, 8, 16))).astype(np.complex64)
    rd = rng.random((8, 16)).astype(np.float32)
    pc = PointCloud(x=np.array([1.5, -2.0]), y=np.array([10.0, 20.25]), z=np.zeros(2), range=np.array([10.1, 20.3]),
                    velocity=np.array([0.1 + 0.2, -3.0]), azimuth_deg=np.array([8.5, -5.6]),
                    elevation_deg=np.zeros(2), snr_db=np.array([12.0, np.nan]), frame=np.array([3, 3]),
                    time=np.array([0.5, 0.5]))
    dets = [Detection(10.0, -1.25, 3.0, 20.0, 100.0, 5, 7, 1.5), Detection(math.pi, 1e-300, -0.0, 3.0, 2.0, 1, 2)]
    tracks = [{"id": 7, "x": 1.0, "y": 2.0, "z": 0.0, "vx": 0.5, "vy": -1.0, "vz": 0.0, "P": np.eye(4),
               "label": "car", "hist": (1, 2.5, None),
               "user": {"class": "Popen", "fields": {}}, "dunder": {"__ndarray__": "x"}}]
    frames = [
        Frame(t=0.0, raw=raw, meta={"temp_c": 41.5, "adc": np.arange(5, dtype=np.int16), "blob": b"\x00\xff"}),
        Frame(t=0.05, rd=rd, rd_axes={"dims": ("doppler", "range"), "range": np.linspace(0, 10, 16),
                                       "velocity": np.linspace(-4, 4, 8)}),
        Frame(t=0.1, points=pc, detections=dets),
        Frame(t=0.15, tracks=tracks),
    ]
    wf = ALL_WAVEFORMS[0]
    p = N.write_recording(tmp_path / "mix.orad.npz", frames, waveform=wf, attrs={"device": "sim", "gain_db": 30})
    with N.read_recording(p) as rec:
        assert len(rec) == 4 and rec.attrs == {"device": "sim", "gain_db": 30}
        assert rec.kinds() == {"raw", "rd", "points", "tracks"}
        f0, f1, f2, f3 = list(rec)
    assert f0.raw.dtype == np.complex64 and np.array_equal(f0.raw, raw)
    assert f0.meta["temp_c"] == 41.5 and f0.meta["adc"].dtype == np.int16 and f0.meta["blob"] == b"\x00\xff"
    assert [f.meta["frame_number"] for f in (f0, f1, f2, f3)] == [0, 1, 2, 3]
    assert f1.rd.dtype == np.float32 and np.array_equal(f1.rd, rd) and f1.rd_axes["dims"] == ("doppler", "range")
    assert np.array_equal(f1.rd_axes["velocity"], np.linspace(-4, 4, 8))
    for name in PointCloud.FIELDS:
        assert np.array_equal(getattr(f2.points, name), getattr(pc, name), equal_nan=True)
    assert f2.points.velocity[0] == 0.1 + 0.2  # bit-exact float
    assert f2.detections == dets and f2.t == 0.1
    t = f3.tracks[0]
    assert t["id"] == 7 and np.array_equal(t["P"], np.eye(4)) and t["hist"] == (1, 2.5, None) and t["label"] == "car"
    assert t["user"] == {"class": "Popen", "fields": {}} and t["dunder"] == {"__ndarray__": "x"}
    assert all(f.waveform == wf for f in (f0, f1, f2, f3))


def test_native_adapter_registered_and_safe(tmp_path):
    p = N.write_recording(tmp_path / "a.orad.npz", [Frame(t=1.0, rd=np.ones((2, 2)))])
    assert guess_device(p) == ["radarbench"]
    (f,) = list(open_recording(p))
    assert f.t == 1.0 and np.array_equal(f.rd, np.ones((2, 2)))
    # future version -> clear refusal
    with zipfile.ZipFile(p) as z:
        hdr = json.loads(bytes(np.load(z.open(N.META_KEY + ".npy"))).decode())
    hdr["version"] = N.FORMAT_VERSION + 1
    q = tmp_path / "future.orad.npz"
    np.savez(q, **{N.META_KEY: np.frombuffer(json.dumps(hdr).encode(), np.uint8)})
    with pytest.raises(ValueError, match="version"):
        N.read_recording(q)
    # a header naming an arbitrary class is refused (never instantiated)
    hdr["version"] = 1
    hdr["waveforms"] = [{"class": "Popen", "fields": {"args": "x"}}]
    np.savez(q, **{N.META_KEY: np.frombuffer(json.dumps(hdr).encode(), np.uint8)})
    with pytest.raises(ValueError, match="not a radarbench"):
        N.read_recording(q)
    # object arrays are rejected on write (no pickles)
    with pytest.raises(TypeError):
        N.write_recording(tmp_path / "o.orad.npz", [Frame(meta={"o": np.array([{}, 1], dtype=object)})])
    # plain npz without metadata
    np.savez(tmp_path / "plain.npz", a=np.ones(3))
    with pytest.raises(ValueError, match="not a radarbench"):
        N.read_recording(tmp_path / "plain.npz")


@pytest.mark.parametrize("wf", [
    FMCW(77e9, 1e9, 40e-6, 10e6, 128, 64, 10e-6, 4),
    TDMMIMO(FMCW(77e9, 1e9, 40e-6, 10e6, 128, 128, 10e-6, n_rx=4), 2),
    Pulsed(3e9, LFMPulse(5e-6, 10e6), 1e-4, 32, 20e6, n_rx=2),
], ids=["FMCW", "TDMMIMO", "PulsedLFM"])
def test_native_simulation_reload_identical_detections(wf, tmp_path):
    if isinstance(wf, Pulsed):
        targets = [Target(range=4000.0, velocity=-12.0, angle_deg=10.0, snr_db=0.0)]
    else:
        targets = [Target(range=12.0, velocity=3.0, angle_deg=-15.0, snr_db=0.0),
                   CartesianTarget(x=2.0, y=25.0, vx=0.0, vy=-6.0, snr_db=0.0)]
    scene = list(orad.simulate_scene(wf, targets, 2, wf.dwell_time * 1.5, rng=3))
    p = N.save_simulation(tmp_path / "sim.orad.npz", wf, scene)
    frames = list(get_device("radarbench").open(p))
    assert len(frames) == 2
    pa, pb = orad.RadarPipeline(wf), orad.RadarPipeline(frames[0].waveform)
    for (t, raw, truth), fr in zip(scene, frames):
        assert fr.waveform == wf and fr.t == t and np.array_equal(fr.raw, raw)
        assert [vars(a) for a in fr.meta["truth"]] == [vars(b) for b in truth]
        da, db = pa.process(raw).detections, pb.process(fr.raw).detections
        assert da == db and len(db) >= len(truth)
        for tg in fr.meta["truth"]:  # range AND velocity (Doppler vs truth)
            best = min(db, key=lambda d: abs(d.range - tg.range) / wf.range_resolution
                       + abs(d.velocity - tg.velocity) / wf.velocity_resolution)
            assert abs(best.range - tg.range) < wf.range_resolution
            assert abs(best.velocity - tg.velocity) < wf.velocity_resolution


# ---------------------------------------------------------------- PCD / nuScenes

NUS_HEADER = (b"# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
              b"FIELDS x y z dyn_prop id rcs vx vy vx_comp vy_comp is_quality_valid ambig_state x_rms y_rms "
              b"invalid_state pdh0 vx_rms vy_rms\n"
              b"SIZE 4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1\nTYPE F F F I I F F F F F I I I I I I I I\n"
              b"COUNT 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1\nWIDTH 3\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
              b"POINTS 3\nDATA binary\n")
NUS_ROWS = [  # x fwd, y left
    (20.0, 0.0, 0.0, 0, 1, 5.5, -4.0, 0.0, -1.0, 0.0, 1, 3, 3, 4, 0, 1, 2, 3),   # dead ahead, approaching
    (30.0, -40.0, 0.0, 6, 2, -3.0, 3.0, -4.0, 3.0, -4.0, 1, 3, 1, 1, 0, 1, 2, 3),  # right, receding radially
    (10.0, 10.0, 0.0, 7, 300, 0.5, 0.0, 0.0, 0.0, 0.0, 0, 1, 0, 0, 1, 0, 0, 0),    # left, static, filtered
]


def _nus_bytes():
    return NUS_HEADER + b"".join(struct.pack("<fffbhfffffbbbbbbbb", *r) for r in NUS_ROWS)


def test_nuscenes_binary_pcd_exact(tmp_path):
    p = tmp_path / "n008-2018-08-01-15-16-36-0400__RADAR_FRONT__1533151603555991.pcd"
    p.write_bytes(_nus_bytes())
    arr, hdr = DA.read_pcd(p)
    assert arr.dtype.itemsize == 43 and arr.dtype.names == DA.NUSCENES_FIELDS
    assert arr["id"].dtype == np.int16 and arr["dyn_prop"].dtype == np.int8
    assert arr["id"].tolist() == [1, 2, 300] and arr["rcs"].tolist() == [5.5, -3.0, 0.5]
    assert guess_device(p) == ["nuscenes_radar"]
    (fr,) = list(open_recording(p))
    pc = fr.points
    assert fr.t == pytest.approx(1533151603.555991) and fr.meta["frame_number"] == 0
    assert pc.x.tolist() == [0.0, 40.0, -10.0] and pc.y.tolist() == [20.0, 30.0, 10.0]  # x right
    assert pc.azimuth_deg[1] > 0 and pc.azimuth_deg[2] < 0
    assert pc.velocity[0] == -4.0  # approaching -> negative
    assert pc.velocity[1] == pytest.approx((30 * 3 + -40 * -4) / 50)  # +5 m/s receding
    assert pc.snr_db.tolist() == [5.5, -3.0, 0.5] and fr.meta["snr_db_is"] == "rcs_dBsm"
    ex = fr.meta["point_extras"]
    assert ex["vx"].tolist() == [-0.0, 4.0, -0.0] and ex["vy"].tolist() == [-4.0, 3.0, 0.0]  # radarbench axes
    pcf, _ = DA.read_nuscenes_radar(p, apply_default_filters=True)
    assert len(pcf) == 2
    pcc, _ = DA.read_nuscenes_radar(p, compensated=True, doppler_sign=-1)
    assert pcc.velocity[0] == 1.0


def test_pcd_ascii_and_binary_compressed(tmp_path):
    arr = np.zeros(3, dtype=[("x", "<f4"), ("rgb", "<u4"), ("n", "<i2", (2,)), ("d", "<f8")])
    arr["x"] = [1.5, -2.0, 3.25]
    arr["rgb"] = [1, 2, 4000000000]
    arr["n"] = [[1, -1], [2, -2], [3, -3]]
    arr["d"] = [0.1, 1e300, -5.0]
    for mode in ("binary", "ascii"):
        DA.write_pcd(tmp_path / f"{mode}.pcd", arr, data=mode)
        back, hdr = DA.read_pcd(tmp_path / f"{mode}.pcd")
        assert hdr["COUNT"] == ["1", "1", "2", "1"]
        for n in arr.dtype.names:
            assert np.array_equal(back[n], arr[n])
    # binary_compressed: field-major layout, LZF with only literal runs (valid LZF)
    flat = b"".join(arr[n].tobytes() for n in arr.dtype.names)
    lzf = b"".join(bytes([len(flat[i:i + 32]) - 1]) + flat[i:i + 32] for i in range(0, len(flat), 32))
    head = (b"VERSION 0.7\nFIELDS x rgb n d\nSIZE 4 4 2 8\nTYPE F U I F\nCOUNT 1 1 2 1\nWIDTH 3\nHEIGHT 1\n"
            b"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS 3\nDATA binary_compressed\n")
    (tmp_path / "c.pcd").write_bytes(head + struct.pack("<II", len(lzf), len(flat)) + lzf)
    back, _ = DA.read_pcd(tmp_path / "c.pcd")
    for n in arr.dtype.names:
        assert np.array_equal(back[n], arr[n])


def test_pcd_not_a_pcd(tmp_path):
    (tmp_path / "a.pcd").write_bytes(b"\x00\x01garbage without newline")
    with pytest.raises(ValueError, match="not a PCD"):
        DA.read_pcd(tmp_path / "a.pcd")
    (tmp_path / "b.pcd").write_bytes(b"VERSION 0.7\nSIZE 4\nTYPE F\nWIDTH 1\nDATA ascii\n1\n")
    with pytest.raises(ValueError, match="missing FIELDS"):
        DA.read_pcd(tmp_path / "b.pcd")
    (tmp_path / "c.pcd").write_bytes(_nus_bytes()[:-10])
    with pytest.raises(ValueError):
        DA.read_pcd(tmp_path / "c.pcd")


def test_lzf_back_reference():
    # literal "ab" (ctrl 1), then back-reference len 6 (ctrl (6-2)<<5 | off_hi 0), off_lo 1 -> "ab" repeated
    assert DA.lzf_decompress(bytes([1]) + b"ab" + bytes([4 << 5, 1]), 8) == b"abababab"
    # long reference: len code 7 + extension 3 -> 7+3+2 = 12 copies of "x"
    assert DA.lzf_decompress(bytes([0]) + b"x" + bytes([7 << 5, 3, 0]), 13) == b"x" * 13


# ---------------------------------------------------------------- View-of-Delft

def test_vod_bin_exact(tmp_path):
    d = tmp_path / "radar" / "training" / "velodyne"
    d.mkdir(parents=True)
    rows = [(10.0, 2.0, 0.5, -3.5, -2.25, 0.25, 0.0), (5.0, -5.0, -1.0, 7.0, 1.5, 0.0, -2.0)]
    (d / "00000.bin").write_bytes(b"".join(struct.pack("<7f", *r) for r in rows))
    assert "vod_radar" in guess_device(d / "00000.bin")
    assert not get_device("vod_radar").matches(tmp_path / "adc_data.bin")  # only inside radar*/ folders
    (fr,) = list(open_recording(d / "00000.bin", device="vod_radar"))
    pc = fr.points
    assert pc.x.tolist() == [-2.0, 5.0] and pc.y.tolist() == [10.0, 5.0] and pc.z.tolist() == [0.5, -1.0]
    assert pc.velocity.tolist() == [-2.25, 1.5] and pc.snr_db.tolist() == [-3.5, 7.0]
    assert pc.time.tolist() == [0.0, -2.0] and pc.elevation_deg[1] < 0
    assert pc.range[1] == pytest.approx(math.sqrt(51))
    pcc, ex = DA.read_vod_radar(d / "00000.bin", compensated=True, doppler_sign=-1)
    assert pcc.velocity.tolist() == [-0.25, -0.0] and ex["v_r"].tolist() == [2.25, -1.5]
    (d / "bad.bin").write_bytes(b"\0" * 12)
    with pytest.raises(ValueError, match="multiple of 7"):
        DA.read_vod_radar(d / "bad.bin")


# ---------------------------------------------------------------- RadarScenes

def test_radarscenes_h5(tmp_path):
    h5py = pytest.importorskip("h5py")
    dt = np.dtype([("timestamp", "<u8"), ("sensor_id", "u1"), ("range_sc", "<f4"), ("azimuth_sc", "<f4"),
                   ("rcs", "<f4"), ("vr", "<f4"), ("vr_compensated", "<f4"), ("x_cc", "<f8"), ("y_cc", "<f8"),
                   ("x_seq", "<f8"), ("y_seq", "<f8"), ("uuid", "S32"), ("track_id", "S32"), ("label_id", "u1")])
    tab = np.zeros(4, dt)
    tab["timestamp"] = [1000000, 1000000, 1000000, 1070000]
    tab["sensor_id"] = [1, 1, 2, 1]
    tab["range_sc"] = [10.0, 20.0, 5.0, 8.0]
    tab["azimuth_sc"] = [0.5, -0.25, 0.0, 0.0]  # + anticlockwise = left
    tab["vr"] = [-1.5, 2.0, 0.0, 0.5]
    tab["vr_compensated"] = [0.0, 0.0, 0.0, 0.0]
    tab["rcs"] = [1.0, 2.0, 3.0, 4.0]
    tab["x_cc"], tab["y_cc"] = [12.0, 22.0, 7.0, 9.0], [3.0, -4.0, 1.0, 0.0]
    tab["uuid"] = [b"a", b"b", b"c", b"d"]
    tab["track_id"] = [b"t1", b"", b"", b"t1"]
    tab["label_id"] = [0, 11, 11, 0]
    p = tmp_path / "radar_data.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("radar_data", data=tab)
    assert "radarscenes" in guess_device(p)
    frames = list(open_recording(p, device="radarscenes"))
    assert [(f.meta["sensor_id"], f.meta["timestamp_us"], len(f.points)) for f in frames] == \
        [(1, 1000000, 2), (2, 1000000, 1), (1, 1070000, 1)]
    pc = frames[0].points
    assert pc.azimuth_deg[0] == pytest.approx(-math.degrees(0.5))  # left -> negative azimuth (radarbench + right)
    assert pc.x[0] == pytest.approx(-10 * math.sin(0.5)) and pc.y[0] == pytest.approx(10 * math.cos(0.5))
    assert pc.velocity.tolist() == [-1.5, 2.0] and frames[0].t == 1.0
    ex = frames[0].meta["point_extras"]
    assert ex["x_cc"].tolist() == [-3.0, 4.0] and ex["y_cc"].tolist() == [12.0, 22.0]
    assert ex["track_id"].tolist() == [b"t1", b""] and ex["label_id"].tolist() == [0, 11]
    only2 = list(get_device("radarscenes").open(p, sensor_id=2, doppler_sign=-1))
    assert len(only2) == 1 and only2[0].points.y.tolist() == [5.0]
    assert frames[0].meta["azimuth_sign"] == 1 and frames[0].meta["azimuth_check_rms_m"] is None


@pytest.mark.parametrize("true_sign", [1, -1])
def test_radarscenes_azimuth_sign_from_sensors_json(tmp_path, true_sign):
    """Car-frame positions generated from mounting poses decide the azimuth sign (DS-1)."""
    h5py = pytest.importorskip("h5py")
    sensors = {"1": {"id": 1, "x": 3.5, "y": -0.8, "yaw": -1.2}, "2": {"id": 2, "x": 3.6, "y": 0.8, "yaw": 0.3}}
    dt = np.dtype([("timestamp", "<u8"), ("sensor_id", "u1"), ("range_sc", "<f4"), ("azimuth_sc", "<f4"),
                   ("rcs", "<f4"), ("vr", "<f4"), ("vr_compensated", "<f4"), ("x_cc", "<f8"), ("y_cc", "<f8"),
                   ("x_seq", "<f8"), ("y_seq", "<f8"), ("uuid", "S8"), ("track_id", "S8"), ("label_id", "u1")])
    tab = np.zeros(6, dt)
    tab["timestamp"] = 5
    tab["sensor_id"] = [1, 1, 1, 2, 2, 2]
    tab["range_sc"] = [5, 10, 20, 7, 15, 30]
    tab["azimuth_sc"] = [0.4, -0.3, 0.1, -0.5, 0.2, 0.6]
    for i, row in enumerate(tab):
        sp = sensors[str(row["sensor_id"])]
        a = sp["yaw"] + true_sign * float(row["azimuth_sc"])
        tab["x_cc"][i] = sp["x"] + float(row["range_sc"]) * math.cos(a)
        tab["y_cc"][i] = sp["y"] + float(row["range_sc"]) * math.sin(a)
    p = tmp_path / "radar_data.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("radar_data", data=tab)
    (tmp_path / "sensors.json").write_text(json.dumps(sensors))
    fr = next(get_device("radarscenes").open(p))
    assert fr.meta["azimuth_sign"] == true_sign
    assert fr.points.azimuth_deg[0] == pytest.approx(-true_sign * math.degrees(0.4))
    with pytest.warns(UserWarning, match="azimuth_sign"):
        next(get_device("radarscenes").open(p, azimuth_sign=-true_sign))


# ---------------------------------------------------------------- ROS PointCloud2

def _pc2_manual(big_endian):
    """PointCloud2 data built with struct: fields x(f32@0) y(f32@4) z(f32@8) intensity(u16@12)
    velocity(f64@16) ring(i8@24), point_step 32 (7 pad bytes), 2 rows x 2 points, row padding 8."""
    bo = ">" if big_endian else "<"
    pts = [(10.0, 1.0, 0.5, 300, -2.5, -3), (20.0, -2.0, 0.0, 65535, 4.0, 7),
           (5.0, 0.0, -1.0, 0, 0.25, 0), (8.0, 8.0, 2.0, 1, -0.5, -128)]
    data = b""
    for row in range(2):
        for p in pts[2 * row:2 * row + 2]:
            data += struct.pack(bo + "fffH2xdb7x", *p)
        data += b"\xee" * 8
    fields = [R.PointField("x", 0, R.FLOAT32), R.PointField("y", 4, R.FLOAT32), R.PointField("z", 8, R.FLOAT32),
              R.PointField("intensity", 12, R.UINT16), R.PointField("velocity", 16, R.FLOAT64),
              R.PointField("ring", 24, R.INT8)]
    return R.PointCloud2(R.Header(100, 250000000, "radar_front"), 2, 2, fields, big_endian, 32, 72, data, True), pts


@pytest.mark.parametrize("big_endian", [False, True])
def test_pointcloud2_decode_exact(big_endian):
    msg, pts = _pc2_manual(big_endian)
    a = msg.to_array()
    assert len(a) == 4 and a["intensity"].tolist() == [300, 65535, 0, 1] and a["ring"].tolist() == [-3, 7, 0, -128]
    assert a["velocity"].tolist() == [-2.5, 4.0, 0.25, -0.5]
    pc, extras = R.pointcloud2_to_pointcloud(msg)  # REP-103 -> radarbench
    assert pc.x.tolist() == [-1.0, 2.0, 0.0, -8.0] and pc.y.tolist() == [10.0, 20.0, 5.0, 8.0]
    assert pc.velocity.tolist() == [-2.5, 4.0, 0.25, -0.5] and pc.snr_db.tolist() == [300, 65535, 0, 1]
    assert extras["ring"].tolist() == [-3, 7, 0, -128] and pc.time[0] == 100.25
    pcs, _ = R.pointcloud2_to_pointcloud(msg, doppler_sign=-1, frame="radarbench")
    assert pcs.velocity[0] == 2.5 and pcs.x[0] == 10.0
    # CDR round trip of the whole message in both byte orders
    for cdr_be in (False, True):
        assert R.deserialize_pointcloud2(R.serialize_pointcloud2(msg, cdr_be)) == msg


def test_pointcloud2_cdr_bytes_match_spec():
    f = [R.PointField("x", 0, R.FLOAT32, 1)]
    msg = R.PointCloud2(R.Header(1, 2, "ab"), 1, 1, f, False, 4, 4, struct.pack("<f", 1.5), True)
    exp = (b"\x00\x01\x00\x00" + struct.pack("<iI", 1, 2) + struct.pack("<I", 3) + b"ab\x00" + b"\x00"  # pad to 4
           + struct.pack("<II", 1, 1)  # height, width
           + struct.pack("<I", 1) + struct.pack("<I", 2) + b"x\x00" + b"\x00\x00" + struct.pack("<I", 0)
           + b"\x07" + b"\x00\x00\x00" + struct.pack("<I", 1)  # datatype u8, pad, count
           + b"\x00" + b"\x00\x00\x00" + struct.pack("<II", 4, 4)  # is_bigendian, pad, point_step, row_step
           + struct.pack("<I", 4) + struct.pack("<f", 1.5) + b"\x01")  # data seq, is_dense
    assert R.serialize_pointcloud2(msg) == exp
    assert R.deserialize_pointcloud2(exp) == msg


def test_pointcloud_to_pointcloud2_round_trip():
    pc = PointCloud(x=np.array([1.0, -2.0]), y=np.array([10.0, 5.0]), z=np.array([0.0, 1.0]),
                    range=np.array([10.05, 5.48]), velocity=np.array([-1.5, 2.0]), azimuth_deg=np.zeros(2),
                    elevation_deg=np.zeros(2), snr_db=np.array([20.0, 13.0]), frame=np.zeros(2, int), time=np.zeros(2))
    msg = R.pointcloud_to_pointcloud2(pc, R.Header(3, 0, "r"), extras={"rcs": np.array([1.5, -2.0])},
                                      is_bigendian=True)
    a = msg.to_array()
    assert a["x"].tolist() == [10.0, 5.0] and a["y"].tolist() == [-1.0, 2.0]  # written in REP-103 axes
    back, ex = R.pointcloud2_to_pointcloud(R.deserialize_pointcloud2(R.serialize_pointcloud2(msg)), snr_field="snr")
    assert back.x.tolist() == [1.0, -2.0] and back.velocity.tolist() == [-1.5, 2.0] and ex["rcs"].tolist() == [1.5, -2.0]
    # is_dense=False drops NaN points
    arr = np.zeros(2, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    arr["x"] = [1.0, np.nan]
    m2 = R.array_to_pointcloud2(arr, is_dense=False)
    assert len(R.pointcloud2_to_pointcloud(m2)[0]) == 1


# ---------------------------------------------------------------- radar_msgs

def test_radarscan_cdr_exact_and_conversion():
    scan = R.RadarScan(R.Header(7, 5, "r"), [R.RadarReturn(10.0, 0.5, 0.0, -2.0, 30.0),
                                             R.RadarReturn(20.0, -0.25, 0.125, 1.0, 12.5)])
    exp = (b"\x00\x01\x00\x00" + struct.pack("<iiI", 7, 5, 2) + b"r\x00" + b"\x00\x00" + struct.pack("<I", 2)
           + struct.pack("<5f", 10.0, 0.5, 0.0, -2.0, 30.0) + struct.pack("<5f", 20.0, -0.25, 0.125, 1.0, 12.5))
    assert R.serialize_radarscan(scan) == exp
    s2 = R.deserialize_radarscan(exp)
    assert s2 == scan
    be = R.serialize_radarscan(scan, big_endian=True)
    assert be[:2] == b"\x00\x00" and R.deserialize_radarscan(be) == scan
    pc = R.radarscan_to_pointcloud(s2)
    assert pc.azimuth_deg[0] == pytest.approx(-math.degrees(0.5))  # ROS + left -> radarbench - (left)
    assert pc.x[0] < 0 and pc.velocity.tolist() == [-2.0, 1.0] and pc.snr_db.tolist() == [30.0, 12.5]
    assert pc.z[1] == pytest.approx(20 * math.sin(0.125))
    back = R.pointcloud_to_radarscan(pc, s2.header)
    for a, b in zip(back.returns, scan.returns):
        assert a.range == pytest.approx(b.range) and a.azimuth == pytest.approx(b.azimuth)
        assert a.elevation == pytest.approx(b.elevation)
    assert R.radarscan_to_pointcloud(s2, doppler_sign=-1).velocity.tolist() == [2.0, -1.0]


def test_radartracks_cdr_layout():
    tr = R.RadarTrack(bytes(range(16)), (10.0, 2.0, 0.0), (-1.0, 0.5, 0.0), (0.0, 0.0, 0.0), (4.5, 1.8, 1.5),
                      R.DYNAMIC, (1, 0, 0, 1, 0, 1), (0.5,) * 6, (0.0,) * 6, (0.25,) * 6)
    msg = R.RadarTracks(R.Header(1, 0, "ab"), [tr])
    b = R.serialize_radartracks(msg)
    body = b[4:]
    # header 0..15 (sec, nsec, len=3, "ab\0", pad 1), count @16, uuid @20..36, pad to 40, 12 doubles, u16 @136, pad,
    # 24 floats @140..236
    assert len(body) == 236 and struct.unpack_from("<I", body, 16)[0] == 1 and body[20:36] == bytes(range(16))
    assert struct.unpack_from("<3d", body, 40) == (10.0, 2.0, 0.0) and struct.unpack_from("<H", body, 136)[0] == 2
    assert struct.unpack_from("<6f", body, 140) == (1, 0, 0, 1, 0, 1)
    assert R.deserialize_radartracks(b) == msg
    tracks = R.radartracks_to_tracks(msg)
    t = tracks[0]
    assert (t["x"], t["y"], t["vx"], t["vy"]) == (-2.0, 10.0, -0.5, -1.0) and t["size"] == (1.8, 4.5, 1.5)
    assert t["id"] == bytes(range(16)).hex() and t["classification"] == R.DYNAMIC
    back = R.tracks_to_radartracks(tracks, msg.header)
    assert back.tracks[0].position == tr.position and back.tracks[0].velocity == tr.velocity
    assert back.tracks[0].uuid == tr.uuid and back.tracks[0].size == tr.size
    assert R.tracks_to_radartracks([{"id": 5, "x": 1.0, "y": 2.0}]).tracks[0].uuid == (5).to_bytes(16, "big")


def test_rosbag2_sqlite_adapter(tmp_path):
    msg, _ = _pc2_manual(False)
    scan = R.RadarScan(R.Header(101, 0, "r"), [R.RadarReturn(10.0, 0.0, 0.0, -2.0, 30.0)])
    tracks = R.RadarTracks(R.Header(102, 0, "r"), [R.RadarTrack(position=(5.0, 1.0, 0.0), velocity=(1.0, 0.0, 0.0))])
    p = R.write_rosbag2(tmp_path / "bag_0.db3", [
        ("/radar/points", "sensor_msgs/msg/PointCloud2", 100_250_000_000, msg),
        ("/radar/tracks", "radar_msgs/msg/RadarTracks", 102_000_000_000, tracks),
        ("/radar/scan", "radar_msgs/msg/RadarScan", 101_000_000_000, scan),
        ("/other", "std_msgs/msg/String", 101_500_000_000, b"\x00\x01\x00\x00\x03\x00\x00\x00hi\x00"),
    ])
    # schema is what rosbag2_storage_sqlite3 creates
    con = sqlite3.connect(p)
    cols = [r[1] for r in con.execute("PRAGMA table_info(messages)")]
    con.close()
    assert cols == ["id", "topic_id", "timestamp", "data"]
    assert R.list_rosbag2_topics(tmp_path) == [("/other", "std_msgs/msg/String", 1),
                                               ("/radar/points", "sensor_msgs/msg/PointCloud2", 1),
                                               ("/radar/scan", "radar_msgs/msg/RadarScan", 1),
                                               ("/radar/tracks", "radar_msgs/msg/RadarTracks", 1)]
    assert guess_device(p) == ["rosbag2"]
    frames = list(open_recording(p))
    assert [f.meta["topic"] for f in frames] == ["/radar/points", "/radar/scan", "/radar/tracks"]
    assert frames[0].points.x.tolist() == [-1.0, 2.0, 0.0, -8.0] and frames[0].t == 100.25
    assert frames[1].points.velocity.tolist() == [-2.0] and frames[1].points.y[0] == pytest.approx(10.0)
    assert frames[2].tracks[0]["x"] == -1.0 and frames[2].tracks[0]["y"] == 5.0 and frames[2].tracks[0]["vy"] == 1.0
    assert [f.meta["frame_number"] for f in frames] == [0, 1, 2]
    assert frames[0].meta["snr_db_is"] == "intensity" and frames[1].meta["snr_db_is"] == "amplitude_dB"
    only = list(get_device("rosbag2").open(tmp_path, topics=["/radar/scan"], doppler_sign=-1))
    assert len(only) == 1 and only[0].points.velocity[0] == 2.0
    raw = list(R.read_rosbag2(p, topics=["/other"]))
    assert raw[0][3] == b"\x00\x01\x00\x00\x03\x00\x00\x00hi\x00"


# ---------------------------------------------------------------- map datasets

def test_carrada_rd_map_simulated_target(tmp_path):
    """Simulate a 77 GHz FMCW radar with CARRADA's RD grid, store RD maps as CARRADA-style .npy
    (range x Doppler), read back, find the peak: range and velocity vs truth."""
    pre = DA.MAP_PRESETS["carrada_rd"]
    n_s = 256
    fs = 5e6
    bw_sampled = C / (2 * pre["range_res"])
    chirp = n_s / fs
    lam = C / (77e9 + bw_sampled / 2)  # velocity uses the centre of the sampled sweep
    pri = lam / (2 * 64 * pre["velocity_res"])
    wf = FMCW(77e9, bw_sampled, chirp, fs, n_s, 64, idle_time=pri - chirp)
    assert wf.range_resolution == pytest.approx(pre["range_res"]) and wf.velocity_resolution == pytest.approx(pre["velocity_res"])
    d = tmp_path / "2019-09-16-12-52-12" / "range_doppler_numpy"
    d.mkdir(parents=True)
    truth = [(12.0, -3.4), (30.5, 5.0)]
    for k, (r, v) in enumerate(truth):
        raw = orad.simulate_frame(wf, [Target(range=r, velocity=v, snr_db=10.0)], rng=k)
        rd = orad.processing.doppler_process(wf.range_compress(raw, "hann"), "hann")  # (rx, doppler, range)
        power = orad.noncoherent_power(rd)  # (doppler, range), velocity ascending
        # radarbench's ascending axis has 0 m/s at bin n/2 - 1; the preset (FFT-shift layout) at n/2: roll by one
        # CARRADA stores approaching as positive (measured on its recordings, validation/readers.py): turn the axis round
        stored = np.roll(np.roll(power, 1, axis=0)[::-1], 1, axis=0)
        np.save(d / f"{k:06d}.npy", stored.T.astype(np.float32))  # (range, doppler)
    assert guess_device(d / "000000.npy") == ["npy_maps"]
    frames = list(get_device("npy_maps").open(d))
    assert len(frames) == 2
    for fr, (r, v) in zip(frames, truth):
        assert fr.rd.shape == (256, 64) and fr.rd_axes["dims"] == ("range", "doppler")
        expected = -np.concatenate([[-32 * pre["velocity_res"]], wf.velocity_axis()[:-1]])  # rolled axis, approaching = +
        assert np.allclose(fr.rd_axes["velocity"], expected)
        ir, iv = np.unravel_index(np.argmax(fr.rd), fr.rd.shape)
        assert abs(fr.rd_axes["range"][ir] - r) <= pre["range_res"]  # range vs truth
        assert abs(fr.rd_axes["velocity"][iv] - v) <= pre["velocity_res"]  # Doppler vs truth
    flipped = next(get_device("npy_maps").open(d / "000000.npy", flip_range=True, doppler_sign=-1))
    assert flipped.rd_axes["range"][0] == 255 * pre["range_res"] and flipped.rd_axes["velocity"][0] < 0


def test_raddet_preset_axes(tmp_path):
    d = tmp_path / "RAD"
    d.mkdir()
    np.save(d / "000001.npy", np.zeros((256, 256, 64), np.complex64))
    fr = next(open_recording(d / "000001.npy"))
    ax = fr.rd_axes
    assert ax["dims"] == ("range", "angle", "doppler") and len(ax["angle_deg"]) == 256
    assert ax["angle_deg"][128] == 0.0 and ax["velocity"][32] == 0.0 and fr.rd.dtype == np.complex64
    with pytest.raises(ValueError, match="dims"):
        next(get_device("npy_maps").open(d / "000001.npy", preset="carrada_rd"))


def test_mcap_hand_built_and_round_trip(tmp_path):
    """ROS 2 MCAP built byte-for-byte from https://mcap.dev/spec (records: opcode u8, length u64)."""
    def s_(x):
        return struct.pack("<I", len(x)) + x

    def rec(op, c):
        return struct.pack("<BQ", op, len(c)) + c

    scan = R.RadarScan(R.Header(9, 0, "r"), [R.RadarReturn(15.0, -0.25, 0.0, 3.0, 25.0)])  # float32-exact
    cdr = R.serialize_radarscan(scan)
    inner = (rec(0x03, struct.pack("<H", 1) + s_(b"radar_msgs/msg/RadarScan") + s_(b"ros2msg") + s_(b""))
             + rec(0x04, struct.pack("<HH", 7, 1) + s_(b"/scan") + s_(b"cdr") + struct.pack("<I", 0))
             + rec(0x05, struct.pack("<HIQQ", 7, 0, 9_000_000_000, 9_000_000_000) + cdr))
    chunk = rec(0x06, struct.pack("<QQQI", 9_000_000_000, 9_000_000_000, len(inner), 0) + s_(b"")
                + struct.pack("<Q", len(inner)) + inner)
    magic = b"\x89MCAP0\r\n"
    data = magic + rec(0x01, s_(b"ros2") + s_(b"test")) + chunk + rec(0x0F, b"\0" * 4) + rec(0x02, b"\0" * 20) + magic
    p = tmp_path / "bag_0.mcap"
    p.write_bytes(data)
    assert guess_device(p) == ["rosbag2"]
    (fr,) = list(open_recording(p))
    assert fr.meta["topic"] == "/scan" and fr.meta["bag_timestamp_ns"] == 9_000_000_000
    assert fr.points.velocity.tolist() == [3.0] and fr.points.azimuth_deg[0] == math.degrees(0.25)
    # writer -> reader round trip, chunked and unchunked, through a bag directory
    msg, _ = _pc2_manual(True)
    for chunked in (True, False):
        d = tmp_path / f"bag{int(chunked)}"
        d.mkdir()
        R.write_mcap(
            d / "bag_0.mcap",
            [("/pts", "sensor_msgs/msg/PointCloud2", 5, msg), ("/scan", "radar_msgs/msg/RadarScan", 6, scan)],
            chunked=chunked,
        )
        out = list(R.read_bag(d))
        assert [o[0] for o in out] == ["/pts", "/scan"] and out[0][3] == msg and out[1][3] == scan
    with pytest.raises(ValueError, match="MCAP"):
        list(R.read_mcap(_trunc(tmp_path, data)))


def _trunc(tmp_path, data):
    q = tmp_path / "trunc.mcap"
    q.write_bytes(data[:40])
    return q


def test_native_reads_files_written_before_package_rename(tmp_path, monkeypatch):
    """Files written before the project was renamed carry the OLD markers ("__<old>__" entry and
    "<old>-recording" format name). They must still open, unchanged; new files use the new markers.
    The old name is built as "open" + "rad" so a search-and-replace rename can never rewrite it
    (that is exactly how this compatibility was broken once: the rename rewrote these strings too)."""
    old_name = "open" + "rad"
    pkg = N.__name__.split(".")[0]
    assert N.META_KEY == f"__{pkg}__" and N.FORMAT_NAME == f"{pkg}-recording"  # follow the package name
    assert f"__{old_name}__" in N.LEGACY_META_KEYS and f"{old_name}-recording" in N.LEGACY_FORMAT_NAMES
    wf = orad.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, sample_rate=5e6, n_samples=128, n_chirps=8)
    raw = (np.arange(np.prod(wf.raw_shape)).reshape(wf.raw_shape) * (1 - 0.5j)).astype(complex)
    # a genuine pre-rename file: same writer, old markers (that is all the old writer did differently)
    with monkeypatch.context() as m:
        m.setattr(N, "META_KEY", f"__{old_name}__")
        m.setattr(N, "FORMAT_NAME", f"{old_name}-recording")
        old = N.write_recording(tmp_path / "old.orad.npz", [Frame(t=2.0, raw=raw)], waveform=wf)
    with zipfile.ZipFile(old) as z:
        names = z.namelist()
        assert f"__{old_name}__.npy" in names and N.META_KEY + ".npy" not in names
        assert json.loads(bytes(np.load(z.open(f"__{old_name}__.npy"))).decode())["format"] == \
            f"{old_name}-recording"
    # read with the library exactly as shipped (nothing patched)
    (f,) = list(open_recording(old, device="radarbench"))
    assert f.t == 2.0 and f.waveform == wf and np.array_equal(f.raw, raw)
    new = N.write_recording(tmp_path / "new.orad.npz", [Frame(t=3.0, raw=raw)], waveform=wf)
    with zipfile.ZipFile(new) as z:
        assert f"__{pkg}__.npy" in z.namelist() and f"__{old_name}__.npy" not in z.namelist()
        hdr = json.loads(bytes(np.load(z.open(f"__{pkg}__.npy"))).decode())
    assert hdr["format"] == f"{pkg}-recording"
    (g,) = list(open_recording(new, device="radarbench"))
    assert g.t == 3.0 and g.waveform == f.waveform and np.array_equal(g.raw, f.raw)  # decode identically
    # an unrelated format name is still refused, under either marker
    hdr["format"] = "something-else"
    for key in (f"__{pkg}__", f"__{old_name}__"):
        q = tmp_path / "other.orad.npz"
        np.savez(q, **{key: np.frombuffer(json.dumps(hdr).encode(), np.uint8)})
        with pytest.raises(ValueError, match="unknown format"):
            N.read_recording(q)

def test_native_keeps_cfar_snr_db_and_reads_files_without_it(tmp_path):
    """snr_db (over the column noise floor) and cfar_snr_db (over the CFAR's local estimate) are
    different numbers for a strong target; both must survive a save/load. Older files have no
    cfar_snr_db column and still open, with the Detection default (None)."""

    from radarbench.detection import Detection

    d = Detection(range=12.0, velocity=-1.5, angle_deg=3.0, snr_db=48.0, power=1e5, range_bin=40,
                  doppler_bin=7, elevation_deg=0.0, cfar_snr_db=20.9)
    p = N.write_recording(tmp_path / "d.orad.npz", [Frame(t=0.0, detections=[d])])
    (f,) = list(open_recording(p))
    assert f.detections[0].snr_db == 48.0 and f.detections[0].cfar_snr_db == 20.9
    old_fields = tuple(x for x in N._DET_FIELDS if x != "cfar_snr_db")
    import unittest.mock as um
    with um.patch.object(N, "_DET_FIELDS", old_fields):
        q = N.write_recording(tmp_path / "old.orad.npz", [Frame(t=0.0, detections=[d])])
    (g,) = list(open_recording(q))
    assert g.detections[0].snr_db == 48.0 and g.detections[0].cfar_snr_db is None
    # a Detection made without cfar_snr_db (None) round-trips to None, so saved == loaded
    e = Detection(range=1.0, velocity=0.0, angle_deg=0.0, snr_db=10.0, power=1.0, range_bin=1, doppler_bin=0)
    (h,) = list(open_recording(N.write_recording(tmp_path / "e.orad.npz", [Frame(t=0.0, detections=[e])])))
    assert h.detections[0] == e


# ---- newer waveform families: save, reload, process, check against truth ----
def _new_family_waveforms():
    from radarbench.waveforms import PMCW, NLFMPulse, SteppedFrequency, codes
    return {
        "nlfm-pulsed": Pulsed(fc=3.05e9, pulse=NLFMPulse(2e-6, 10e6), pri=40e-6, n_pulses=64, sample_rate=20e6,
                              n_rx=4),
        "stepped": SteppedFrequency(fc=9.4e9, n_steps=64, freq_step=2e6, step_interval=20e-6, n_bursts=64, n_rx=4),
        "pmcw-mimo": PMCW(fc=79e9, code=tuple(codes.mls(7)), chip_rate=500e6, n_periods=128, n_receivers=2,
                          n_tx=2, accumulate=8),
    }


@pytest.mark.parametrize("name", list(_new_family_waveforms()))
def test_native_round_trip_of_newer_waveform_families(tmp_path, name):
    """NLFM pulses, stepped-frequency trains and PMCW (with Hadamard MIMO) are stored exactly:
    the reloaded waveform equals the original, the samples are bit-identical, and the pipeline
    on the reloaded frame finds the target at the predicted range AND velocity (truth at mid-dwell)."""
    wf = _new_family_waveforms()[name]
    tgt = Target(range=0.55 * wf.max_range, velocity=0.41 * wf.max_velocity, angle_deg=12.0, snr_db=0)
    raw = orad.simulate_frame(wf, [tgt], rng=1)
    p = N.write_recording(tmp_path / f"{name}.orad.npz", [Frame(t=0.0, raw=raw)], waveform=wf)
    (f,) = list(open_recording(p, device="radarbench"))
    assert f.waveform == wf and type(f.waveform) is type(wf) and np.array_equal(f.raw, raw)
    settings = orad.PipelineSettings(static_clutter_removal=False) if isinstance(wf, Pulsed) else None
    d = max(orad.RadarPipeline(f.waveform, settings).process(f.raw).detections, key=lambda x: x.snr_db)
    truth = tgt.at(wf.dwell_time / 2)
    assert abs(d.range - truth.range) < 0.3 * wf.range_resolution
    assert abs(d.velocity - truth.velocity) < 0.25 * wf.velocity_resolution  # Doppler vs truth, sign included
    assert abs(d.angle_deg - truth.angle_deg) < 2.0


def test_native_stores_a_mismatched_filter_in_attrs(tmp_path):
    """A receive filter is a processing choice, not part of the waveform, but it can travel with the
    recording (attrs) and must come back exactly, giving the same range profile."""
    from radarbench.waveforms import MismatchedFilter
    wf = Pulsed(fc=3e9, pulse=PhaseCodedPulse(tuple(barker(13)), 0.1e-6), pri=20e-6, n_pulses=16, sample_rate=10e6)
    mf = MismatchedFilter.least_squares(wf.reference(), 39)
    p = N.write_recording(tmp_path / "mf.orad.npz", [Frame(t=0.0, raw=np.zeros(wf.raw_shape, complex))],
                          waveform=wf, attrs={"range_filter": mf})
    with N.read_recording(p) as rec:
        back = rec.attrs["range_filter"]
    assert back == mf and np.array_equal(back.array, mf.array)
    raw = orad.simulate_frame(wf, [Target(range=900.0, snr_db=10)], rng=2)
    assert np.array_equal(wf.range_compress(raw, back), wf.range_compress(raw, mf))
