"""Contract v3 (docs/devices_contract.md rule 3): map axis names and ``meta["snr_db_is"]``.

Why these rules exist, from first principles:

* A map is a grid of numbers. Without labelled axes you cannot tell a
  range-Doppler map from a range-angle map, or which way velocity runs. So
  every rd map names its axes in ``rd_axes["dims"]`` from "range", "doppler"
  and "angle", and gives each axis's physical values (m, m/s, degrees).
* ``snr_db`` should be a signal-to-noise ratio in dB (how far above the noise
  a detection stands). Some formats put RCS, amplitude or nothing there.
  Treating RCS (dBsm) as SNR would make an SNR filter remove the wrong points,
  so such frames say what the field really is in ``meta["snr_db_is"]``.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from radarbench.devices import omnipresense as O
from radarbench.devices import open_recording
from radarbench.devices import ros as R
from radarbench.devices import ti_mmwave as ti

_AXIS_KEY = {"range": "range", "doppler": "velocity", "angle": "angle_deg"}


def check_axes(fr):
    """Every dim is a v3 name, and its values array matches the map's size along that axis."""
    dims = tuple(fr.rd_axes["dims"])
    assert set(dims) <= set(_AXIS_KEY), dims
    assert len(dims) == np.ndim(fr.rd)
    for i, d in enumerate(dims):
        assert len(fr.rd_axes[_AXIS_KEY[d]]) == np.shape(fr.rd)[i], (d, fr.rd_axes.keys())
    assert "angle" not in fr.rd_axes  # the v3 key is angle_deg


# ---------------------------------------------------------------- map axes

def test_aeris10_axes_v3(tmp_path):
    from test_aeris10 import aeris_frame

    from radarbench import aeris10 as ae

    p = tmp_path / "cap.bin"
    p.write_bytes(ae.build_stream(aeris_frame([(800, 20.0)])))
    (fr,) = list(open_recording(p))
    check_axes(fr)
    assert np.all(np.diff(fr.rd_axes["velocity"]) > 0)  # ascending velocity, + = receding


def test_npy_maps_angle_axis_v3(tmp_path):
    for folder, shape in (("range_doppler_numpy", (256, 64)), ("range_angle_numpy", (256, 256)),
                          ("RAD", (256, 256, 64))):
        d = tmp_path / folder
        d.mkdir()
        np.save(d / "000000.npy", np.zeros(shape, np.float32))
        (fr,) = list(open_recording(d / "000000.npy"))
        check_axes(fr)
        if "angle" in fr.rd_axes["dims"]:
            a = fr.rd_axes["angle_deg"]
            assert a[0] == pytest.approx(-90.0) and a[len(a) // 2] == 0.0 and np.all(np.diff(a) > 0)


def test_ti_uart_heatmap_axes_v3():
    from test_devices_ti import CFG_3TX, packet, tlv

    c = ti.parse_cfg(CFG_3TX)
    hm = np.arange(256 * 32, dtype="<u2").reshape(256, 32)
    fr = ti._frame_from_tiframe(ti.decode_packet(packet([tlv(5, hm.tobytes())]), cfg=c), c, 0.0, 1, 1)
    check_axes(fr)


# ---------------------------------------------------------------- snr_db_is

def _ti_frame(tlvs, ndet, version=0x03060000):
    from test_devices_ti import packet

    return ti._frame_from_tiframe(ti.decode_packet(packet(tlvs, ndet=ndet, version=version)), None, 0.0, 1, 1)


def test_ti_snr_db_is():
    from test_devices_ti import PTS, sdk3_packet, tlv

    with_side = ti._frame_from_tiframe(ti.decode_packet(sdk3_packet()), None, 0.0, 1, 1)
    assert "snr_db_is" not in with_side.meta  # TLV 7 gives SNR in 0.1 dB: a true SNR
    no_side = _ti_frame([tlv(1, b"".join(struct.pack("<4f", *p) for p in PTS))], 3)
    assert no_side.meta["snr_db_is"] == "none (NaN)" and np.all(np.isnan(no_side.points.snr_db))
    # compressed spherical points (TLV 1020): SNR is a linear ratio, not dB
    body = struct.pack("<5f", 0.01, 0.01, 0.1, 0.05, 0.04) + struct.pack("<bbhHH", 0, 10, 5, 200, 500)
    comp = _ti_frame([tlv(1020, body)], 1)
    assert comp.meta["snr_db_is"] == "snr_linear_ratio" and comp.points.snr_db[0] == pytest.approx(20.0)


def test_omnipresense_snr_db_is():
    (fr,) = list(O.parse_ops_lines(['"mps",1.5']))
    assert "none" in fr.meta["snr_db_is"] and np.isnan(fr.detections[0].snr_db)


def test_ros_pointcloud2_snr_db_is(tmp_path):
    from radarbench.pointcloud import PointCloud

    pc = PointCloud(x=np.array([1.0]), y=np.array([5.0]), z=np.array([0.0]), range=np.array([np.hypot(1, 5)]),
                    velocity=np.array([0.5]), azimuth_deg=np.array([11.3]), elevation_deg=np.array([0.0]),
                    snr_db=np.array([12.0]), frame=np.array([0]), time=np.array([0.0]))
    snr_msg = R.pointcloud_to_pointcloud2(pc, R.Header(1, 0, "r"))  # field "snr" in dB (radarbench's writer)
    arr = np.zeros(1, [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("velocity", "<f4"), ("rcs", "<f4")])
    rcs_msg = R.array_to_pointcloud2(arr, R.Header(2, 0, "r"))
    bag = R.write_rosbag2(tmp_path / "b.db3", [("/a", "sensor_msgs/msg/PointCloud2", 1, snr_msg),
                                                ("/b", "sensor_msgs/msg/PointCloud2", 2, rcs_msg)])
    a, b = list(open_recording(bag))
    assert "snr_db_is" not in a.meta and a.points.snr_db[0] == pytest.approx(12.0)
    assert b.meta["snr_db_is"] == "rcs"
