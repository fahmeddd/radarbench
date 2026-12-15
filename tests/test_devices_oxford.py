"""Oxford Radar RobotCar polar scan reader: byte-exact PNG round trip.

The test builds a small scan byte-for-byte in the documented layout (int64
microsecond timestamp, uint16 sweep counter, uint8 valid flag, then 8-bit
power per range bin), puts a bright return at a known range and azimuth,
and checks the reader puts the peak back at that range (within one bin) and
azimuth (within one encoder step). Velocity must come out unavailable/NaN,
never 0: this radar measures no Doppler.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from radarbench.devices import get_device, guess_device, open_recording  # noqa: E402
from radarbench.devices.oxford_radar import OxfordRadar  # noqa: E402

ENCODER_SIZE = 5600
RANGE_RESOLUTION_M = 0.0438
N_ROWS = 400            # published azimuths per sweep
STEP = ENCODER_SIZE // N_ROWS   # 14 encoder counts = 0.9 degrees per row
N_BINS = 512
START_US = 1_548_123_456_000_000


def _write_scan(path, *, peak_row, peak_bin, invalid_row=None, start_counter=0):
    """Write a scan in the documented layout; returns (timestamps, counters)."""
    data = np.zeros((N_ROWS, 11 + N_BINS), dtype=np.uint8)
    timestamps = START_US + np.arange(N_ROWS) * 625  # 0.25 s sweep / 400 rows
    counters = (start_counter + np.arange(N_ROWS) * STEP) % ENCODER_SIZE
    data[:, :8] = timestamps.astype("<i8").view(np.uint8).reshape(N_ROWS, 8)
    data[:, 8:10] = counters.astype("<u2").view(np.uint8).reshape(N_ROWS, 2)
    data[:, 10] = 255
    if invalid_row is not None:
        data[invalid_row, 10] = 0
        data[invalid_row, 11:] = 200  # interpolated power: must be masked
    data[peak_row, 11 + peak_bin] = 255
    Image.fromarray(data, mode="L").save(path)
    return timestamps, counters


def test_peak_lands_at_true_range_and_azimuth(tmp_path):
    # Target 100 rows in (90 degrees, to the right) and 200 bins out.
    peak_row, peak_bin = 100, 200
    path = tmp_path / "1548123456000000.png"
    timestamps, counters = _write_scan(path, peak_row=peak_row, peak_bin=peak_bin,
                                       invalid_row=7)

    (frame,) = open_recording(path, device="oxford-radar")

    assert frame.rd.shape == (N_ROWS, N_BINS)
    assert frame.rd_axes["dims"] == ("angle", "range")
    row, col = np.unravel_index(np.nanargmax(frame.rd), frame.rd.shape)
    assert (row, col) == (peak_row, peak_bin)
    # bin i spans [i, i+1) widths, so an echo in it sits at the bin centre (the SDK subtracts res/2)
    true_range = (peak_bin + 0.5) * RANGE_RESOLUTION_M
    assert frame.rd_axes["range"][col] == pytest.approx(true_range, abs=1e-9)
    true_azimuth = counters[peak_row] / ENCODER_SIZE * 360.0
    encoder_step_deg = 360.0 / ENCODER_SIZE
    assert abs(frame.rd_axes["angle_deg"][row] - true_azimuth) < encoder_step_deg
    assert frame.rd[row, col] == 1.0

    # Timestamps decode exactly; frame time is the first row, in seconds.
    assert np.array_equal(frame.meta["timestamps_us"], timestamps)
    assert frame.t == START_US / 1e6
    assert np.array_equal(frame.meta["sweep_counter"], counters)

    # The invalid (interpolated) row is masked, not presented as data.
    assert not frame.meta["valid"][7]
    assert np.isnan(frame.rd[7]).all()
    assert frame.meta["valid"].sum() == N_ROWS - 1


def test_velocity_is_unavailable_never_zero(tmp_path):
    path = tmp_path / "scan.png"
    _write_scan(path, peak_row=0, peak_bin=10)
    (frame,) = open_recording(path, device="oxford-radar")
    assert frame.meta["velocity_available"] is False
    assert math.isnan(frame.meta["velocity_mps"])
    assert "velocity" not in frame.rd_axes
    assert OxfordRadar.hardware_verified is False
    assert get_device("oxford-radar").kind == "rd"


def test_azimuth_wraps_and_sign_flips(tmp_path):
    # Start near the end of the encoder range so rows wrap past 360 degrees.
    path = tmp_path / "scan.png"
    _write_scan(path, peak_row=0, peak_bin=10, start_counter=ENCODER_SIZE - STEP)
    (frame,) = open_recording(path, device="oxford-radar")
    assert frame.rd_axes["angle_deg"][0] == pytest.approx(-360.0 / N_ROWS)
    assert frame.rd_axes["angle_deg"][1] == pytest.approx(0.0)
    (flipped,) = open_recording(path, device="oxford-radar", azimuth_sign=-1)
    assert flipped.rd_axes["angle_deg"][0] == pytest.approx(360.0 / N_ROWS)


def test_matches_only_claims_oxford_shaped_pngs(tmp_path):
    # A generic greyscale PNG is not claimed...
    plain = tmp_path / "photo.png"
    Image.fromarray(np.zeros((10, 20), dtype=np.uint8), mode="L").save(plain)
    assert "oxford-radar" not in guess_device(plain)
    # ...but the same scan inside the dataset's radar/ folder is.
    radar_dir = tmp_path / "radar"
    radar_dir.mkdir()
    scan = radar_dir / "1548123456000000.png"
    _write_scan(scan, peak_row=0, peak_bin=10)
    assert guess_device(scan) == ["oxford-radar"]
    # Missing files and folders must never raise.
    assert guess_device(tmp_path / "missing.png") == []
    assert guess_device(radar_dir) == []


def test_rejects_non_greyscale_and_bad_options(tmp_path):
    colour = tmp_path / "colour.png"
    Image.fromarray(np.zeros((4, 20, 3), dtype=np.uint8), mode="RGB").save(colour)
    with pytest.raises(ValueError, match="greyscale"):
        list(open_recording(colour, device="oxford-radar"))
    scan = tmp_path / "scan.png"
    _write_scan(scan, peak_row=0, peak_bin=10)
    with pytest.raises(ValueError, match="azimuth_sign"):
        list(open_recording(scan, device="oxford-radar", azimuth_sign=0))
    with pytest.raises(ValueError, match="range_resolution_m"):
        list(open_recording(scan, device="oxford-radar", range_resolution_m=0))


def test_only_flag_255_counts_as_valid(tmp_path):
    """The SDK keeps a row only when its flag byte is 255; any other value was interpolated."""
    path = tmp_path / "scan.png"
    _write_scan(path, peak_row=0, peak_bin=10)
    with Image.open(path) as im:
        data = np.array(im)
    data[3, 10] = 1
    Image.fromarray(data, mode="L").save(path)
    (frame,) = open_recording(path, device="oxford-radar")
    assert not frame.meta["valid"][3] and np.isnan(frame.rd[3]).all()
    assert frame.meta["valid"].sum() == N_ROWS - 1
