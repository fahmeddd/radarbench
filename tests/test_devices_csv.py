"""Tests for generic CSV detection-list reader (CSVDetections)."""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest

import radarbench as orad
from radarbench.devices import get_device, guess_device, open_recording
from radarbench.devices.csv_detections import CSVDetections, write_detections_csv


def test_csv_detections_two_targets_three_frames_exact(tmp_path):
    csv_path = tmp_path / "detections.csv"
    rows = [
        {
            "frame": 0,
            "t": 0.00,
            "range_m": 15.0,
            "velocity_mps": -2.5,
            "azimuth_deg": 5.0,
            "elevation_deg": 1.0,
            "snr_db": 20.0,
        },
        {
            "frame": 0,
            "t": 0.00,
            "range_m": 30.0,
            "velocity_mps": 4.2,
            "azimuth_deg": -12.0,
            "elevation_deg": 0.0,
            "snr_db": 15.5,
        },
        {
            "frame": 1,
            "t": 0.10,
            "range_m": 14.75,
            "velocity_mps": -2.5,
            "azimuth_deg": 5.0,
            "elevation_deg": 1.0,
            "snr_db": 20.4,
        },
        {
            "frame": 1,
            "t": 0.10,
            "range_m": 30.42,
            "velocity_mps": 4.2,
            "azimuth_deg": -12.0,
            "elevation_deg": 0.0,
            "snr_db": 15.1,
        },
        {
            "frame": 2,
            "t": 0.20,
            "range_m": 14.50,
            "velocity_mps": -2.5,
            "azimuth_deg": 5.0,
            "elevation_deg": 1.0,
            "snr_db": 20.8,
        },
        {
            "frame": 2,
            "t": 0.20,
            "range_m": 30.84,
            "velocity_mps": 4.2,
            "azimuth_deg": -12.0,
            "elevation_deg": 0.0,
            "snr_db": 14.9,
        },
    ]
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    assert CSVDetections.hardware_verified is False
    assert "format" in (CSVDetections.__doc__ or "").lower() or "csv" in (CSVDetections.__doc__ or "").lower()
    assert get_device("csv-detections").kind == "points"
    assert guess_device(csv_path) == ["csv-detections"]

    frames = list(open_recording(csv_path))
    assert len(frames) == 3

    for fi, fr in enumerate(frames):
        expected = rows[2 * fi: 2 * fi + 2]
        assert fr.t == pytest.approx(expected[0]["t"])
        assert fr.meta["frame_number"] == fi
        assert "snr_db_is" not in fr.meta
        assert len(fr.detections) == 2
        assert len(fr.points) == 2
        for det, exp in zip(fr.detections, expected):
            assert det.range == pytest.approx(exp["range_m"])
            assert det.velocity == pytest.approx(exp["velocity_mps"])
            assert det.angle_deg == pytest.approx(exp["azimuth_deg"])
            assert det.elevation_deg == pytest.approx(exp["elevation_deg"])
            assert det.snr_db == pytest.approx(exp["snr_db"])


def test_csv_detections_units_sign_and_custom_columns(tmp_path):
    csv_path = tmp_path / "custom.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["idx", "time_s", "dist_ft", "spd_kmh", "az"])
        # Approaching target reported as +36 km/h -> -10.0 m/s with doppler_sign=-1.
        w.writerow([0, 0.0, 100.0, 36.0, -7.5])

    # Custom column names do not carry default range_m/velocity_mps, so specify device="csv-detections".
    assert guess_device(csv_path) == []

    (fr,) = list(
        open_recording(
            csv_path,
            device="csv-detections",
            columns={"frame": "idx", "t": "time_s", "range_m": "dist_ft", "velocity_mps": "spd_kmh", "azimuth_deg": "az"},
            range_unit="ft",
            speed_unit="kmh",
            doppler_sign=-1,
        )
    )
    assert fr.meta["snr_db_is"] == "none (NaN)"
    det = fr.detections[0]
    assert det.range == pytest.approx(100.0 * 0.3048)
    assert det.velocity == pytest.approx(-10.0)
    assert det.angle_deg == pytest.approx(-7.5)
    assert math.isnan(det.snr_db)


def test_csv_detections_tracker_follows_range_and_velocity(tmp_path):
    csv_path = tmp_path / "steady_target.csv"
    r0, v_true, az_true = 25.0, 3.4, 8.0
    dt = 0.05
    n_frames = 12

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t", "range_m", "velocity_mps", "azimuth_deg", "snr_db"])
        for k in range(n_frames):
            t = k * dt
            w.writerow([k, f"{t:.4f}", f"{r0 + v_true * t:.6f}", f"{v_true:.6f}", f"{az_true:.3f}", "22.0"])

    tracker = orad.Tracker()
    confirmed = []
    for fr in open_recording(csv_path):
        confirmed = tracker.update(fr.detections, t=fr.t)

    assert len(confirmed) == 1
    trk = confirmed[0]
    t_end = (n_frames - 1) * dt
    assert abs(trk.range - (r0 + v_true * t_end)) < 0.2
    assert abs(trk.radial_velocity - v_true) < 0.1
    assert np.isfinite(trk.angle_deg)


def test_csv_detections_azimuth_sign_flips_left_positive_files(tmp_path):
    """Many vehicle datasets measure azimuth counter-clockwise (positive = left)."""
    csv_path = tmp_path / "ccw.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t", "range_m", "velocity_mps", "azimuth_deg"])
        w.writerow([0, 0.0, 20.0, 1.5, 12.0])               # a target 12 deg to the LEFT in this file
    (fr,) = list(open_recording(csv_path, azimuth_sign=-1))
    assert fr.detections[0].angle_deg == pytest.approx(-12.0)
    assert fr.detections[0].x < 0                            # RadarBench: x points right, so left is negative
    with pytest.raises(ValueError, match="azimuth_sign"):
        list(open_recording(csv_path, azimuth_sign=2))


def test_csv_detections_reads_radarbench_point_cloud_csv_round_trip(tmp_path):
    """PointCloud.to_csv writes range/velocity/time headers; the reader must recognise them."""
    dets = [orad.Detection(range=12.0, velocity=-2.0, angle_deg=5.0, snr_db=20.0, power=100.0,
                           range_bin=0, doppler_bin=0, elevation_deg=0.0),
            orad.Detection(range=30.0, velocity=4.0, angle_deg=-10.0, snr_db=15.0, power=31.6,
                           range_bin=0, doppler_bin=0, elevation_deg=2.0)]
    path = tmp_path / "cloud.csv"
    orad.PointCloud.from_detections(dets, t=0.5, frame=3).to_csv(str(path))
    assert guess_device(path) == ["csv-detections"]
    (fr,) = list(open_recording(path))
    assert fr.t == pytest.approx(0.5)
    for got, want in zip(fr.detections, dets):
        assert got.range == pytest.approx(want.range, rel=1e-5)
        assert got.velocity == pytest.approx(want.velocity, rel=1e-5)
        assert got.angle_deg == pytest.approx(want.angle_deg, rel=1e-5)


def test_csv_detections_does_not_claim_unrelated_range_tables(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("range,price\n1,2\n")
    assert guess_device(path) == []


def test_csv_detections_frame_time_is_median_and_stds_reach_detections(tmp_path):
    csv_path = tmp_path / "std.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t", "range_m", "velocity_mps", "range_std", "velocity_std"])
        w.writerow([0, 0.000, 10.0, 1.0, 0.05, 0.02])
        w.writerow([0, 0.004, 20.0, 2.0, 0.10, 0.04])
        w.writerow([0, 0.002, 30.0, 3.0, "", ""])
    (fr,) = list(open_recording(csv_path, speed_unit="kmh"))
    assert fr.t == pytest.approx(0.002)
    assert fr.detections[0].range_std == pytest.approx(0.05)
    assert fr.detections[1].velocity_std == pytest.approx(0.04 / 3.6)
    assert fr.detections[2].range_std is None and fr.detections[2].velocity_std is None


def test_write_detections_csv_round_trip_simulated_pipeline(tmp_path):
    wf = orad.FMCW(
        fc=77e9,
        bandwidth=1e9,
        chirp_duration=40e-6,
        sample_rate=10e6,
        n_samples=64,
        n_chirps=32,
        n_rx=4,
    )
    targets = [
        orad.Target(range=12.0, velocity=-3.0, angle_deg=10.0, snr_db=22.0),
        orad.Target(range=25.0, velocity=4.5, angle_deg=-15.0, snr_db=20.0),
    ]
    pipeline = orad.RadarPipeline(wf)
    scene = list(orad.simulate_scene(wf, targets, 3, 0.05, rng=7))
    expected_frames = [(t, pipeline.process(raw)) for t, raw, _ in scene]
    assert all(len(res.detections) >= 2 for _, res in expected_frames)

    csv_path = tmp_path / "pipeline_out.csv"
    written = write_detections_csv(csv_path, expected_frames)
    assert written == csv_path
    assert guess_device(csv_path) == ["csv-detections"]

    loaded = list(open_recording(csv_path, device="csv-detections"))
    assert len(loaded) == 3

    for idx, ((want_t, want_res), got_frame) in enumerate(zip(expected_frames, loaded)):
        assert got_frame.meta["frame_number"] == idx
        assert got_frame.t == pytest.approx(want_t, abs=1e-9, rel=1e-9)
        assert len(got_frame.detections) == len(want_res.detections)
        for want, got in zip(want_res.detections, got_frame.detections):
            assert got.range == pytest.approx(want.range, abs=1e-9, rel=1e-9)
            assert got.velocity == pytest.approx(want.velocity, abs=1e-9, rel=1e-9)
            assert got.angle_deg == pytest.approx(want.angle_deg, abs=1e-9, rel=1e-9)
            assert got.elevation_deg == pytest.approx(want.elevation_deg, abs=1e-9, rel=1e-9)
            assert got.snr_db == pytest.approx(want.snr_db, abs=1e-9, rel=1e-9)
            if want.range_std is None:
                assert got.range_std is None
            else:
                assert got.range_std == pytest.approx(want.range_std, abs=1e-9, rel=1e-9)
            if want.velocity_std is None:
                assert got.velocity_std is None
            else:
                assert got.velocity_std == pytest.approx(want.velocity_std, abs=1e-9, rel=1e-9)


def test_write_detections_csv_cw_preserves_nan_range(tmp_path):
    wf = orad.CWDoppler(fc=24.125e9, sample_rate=20e3, n_samples=1024, n_rx=2)
    raw = orad.simulate_frame(wf, [orad.Target(range=15.0, velocity=3.2, snr_db=25.0)], rng=4)
    res = orad.RadarPipeline(wf).process(raw)
    assert len(res.detections) >= 1
    assert all(math.isnan(d.range) for d in res.detections)

    csv_path = tmp_path / "cw_detections.csv"
    write_detections_csv(csv_path, [(0.25, res.detections)])

    (got_frame,) = list(open_recording(csv_path, device="csv-detections"))
    assert got_frame.t == pytest.approx(0.25, abs=1e-9)
    assert got_frame.meta["frame_number"] == 0
    assert len(got_frame.detections) == len(res.detections)
    for want, got in zip(res.detections, got_frame.detections):
        assert math.isnan(got.range)
        assert got.velocity == pytest.approx(want.velocity, abs=1e-9, rel=1e-9)


def test_write_detections_csv_accepts_frames_and_omits_absent_stds(tmp_path):
    det = orad.Detection(
        range=18.25,
        velocity=-1.75,
        angle_deg=float("nan"),
        snr_db=19.5,
        power=89.1,
        range_bin=0,
        doppler_bin=0,
    )
    csv_path = tmp_path / "no_stds.csv"
    write_detections_csv(csv_path, [(5, 0.5, [det])])

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh))
    assert "range_std" not in header
    assert "velocity_std" not in header

    (fr,) = list(open_recording(csv_path, device="csv-detections"))
    assert fr.meta["frame_number"] == 5
    assert fr.t == pytest.approx(0.5, abs=1e-9)
    assert fr.detections[0].range == pytest.approx(18.25, abs=1e-9)
    assert fr.detections[0].velocity == pytest.approx(-1.75, abs=1e-9)
    assert math.isnan(fr.detections[0].angle_deg)
    assert fr.detections[0].range_std is None
    assert fr.detections[0].velocity_std is None
