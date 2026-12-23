"""Tests for report() column units, numeric formatting, CW n/a handling, and legend."""

from __future__ import annotations

import math

import pytest

from radarbench.metrics import MatchResult, report
from radarbench.simulate import Target


def test_report_header_units_numeric_rows_and_legend():
    tgt = Target(range=20.0, velocity=3.0, snr_db=20.0, label="walker")
    frames = [
        [MatchResult(tgt, True, range_error=0.10, velocity_error=-0.04, angle_error_deg=0.50)],
        [MatchResult(tgt, True, range_error=-0.02, velocity_error=0.02, angle_error_deg=-0.30)],
    ]
    out = report(frames)
    lines = out.splitlines()
    assert len(lines) == 5

    header = lines[0]
    assert "range bias (m)" in header
    assert "range rms (m)" in header
    assert "vel bias (m/s)" in header
    assert "vel rms (m/s)" in header
    assert "ang rms (deg)" in header

    parts = lines[1].split()
    assert parts[0] == "walker"
    nums = [float(x) for x in parts[1:]]
    expected_r_rms = math.sqrt((0.10**2 + 0.02**2) / 2)
    expected_v_rms = math.sqrt((0.04**2 + 0.02**2) / 2)
    expected_a_rms = math.sqrt((0.50**2 + 0.30**2) / 2)
    assert nums == pytest.approx(
        [1.00, 0.04, round(expected_r_rms, 2), -0.01, round(expected_v_rms, 2), round(expected_a_rms, 2)]
    )

    assert lines[2].startswith("Pd")
    assert lines[3].startswith("bias")
    assert lines[4].startswith("rms")

    out_no_explain = report(frames, explain=False)
    assert len(out_no_explain.splitlines()) == 2


def test_report_cw_na_range_and_numeric_velocity():
    tgt = Target(range=10.0, velocity=4.0, snr_db=20.0, label="runner")
    frames = [
        [MatchResult(tgt, True, range_error=float("nan"), velocity_error=0.06, angle_error_deg=0.0)],
        [MatchResult(tgt, True, range_error=float("nan"), velocity_error=-0.02, angle_error_deg=0.0)],
    ]
    out = report(frames, explain=False)
    lines = out.splitlines()
    assert len(lines) == 2

    parts = lines[1].split()
    assert parts[0] == "runner"
    assert float(parts[1]) == pytest.approx(1.00)
    assert parts[2] == "n/a"
    assert parts[3] == "n/a"
    v_rms = math.sqrt((0.06**2 + 0.02**2) / 2)
    assert float(parts[4]) == pytest.approx(0.02)
    assert float(parts[5]) == pytest.approx(round(v_rms, 2))
    assert float(parts[6]) == pytest.approx(0.0)
