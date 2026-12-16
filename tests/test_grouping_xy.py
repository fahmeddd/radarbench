"""Grouping on the ground (``cluster_detections(space="xy")``) and the parity check, in simulation."""
import math

import pytest

import radarbench as rb
from radarbench.detection import Detection
from radarbench.validation.tracking_scores import parity_check


def det(r, ang, v=5.0, power=1.0, rs=None, astd=None):
    return Detection(range=float(r), velocity=float(v), angle_deg=float(ang), snr_db=20.0, power=power,
                     range_bin=0, doppler_bin=0, range_std=rs, angle_std_deg=astd)


def at_xy(x, y, v=5.0, **kw):
    return det(math.hypot(x, y), math.degrees(math.atan2(x, y)), v, **kw)


def test_default_grouping_unchanged():
    d = [det(10, 0), det(10.5, 1), det(30, 0)]
    assert rb.cluster_detections(d) == rb.cluster_detections(d, space="polar")


def test_xy_keeps_a_close_car_whole_that_polar_splits():
    # a 4.5 m car crossing 6 m in front: echoes spread 4.5 m sideways, i.e. about 40 deg of angle
    car = [at_xy(x, 6.0) for x in (-2.0, -0.5, 1.0, 2.5)]
    assert len(rb.cluster_detections(car)) > 1
    assert len(rb.cluster_detections(car, space="xy", method="chain", xy_gap=2.0)) == 1


def test_xy_keeps_two_far_cars_apart_that_polar_joins():
    # two cars 6 m apart side by side at 80 m: 4.3 deg apart, inside a 10 deg angle gap
    a, b = at_xy(-3.0, 80.0), at_xy(3.0, 80.0)
    assert len(rb.cluster_detections([a, b])) == 1
    assert len(rb.cluster_detections([a, b], space="xy", xy_gap=3.0)) == 2


def test_xy_respects_doppler_and_noise():
    a, b = at_xy(0.0, 20.0, 5.0), at_xy(1.0, 20.0, 9.0)   # 1 m apart, 4 m/s apart
    assert len(rb.cluster_detections([a, b], space="xy", xy_gap=3.0)) == 2
    c, d = at_xy(-2.0, 50.0, astd=2.0, rs=0.1), at_xy(2.0, 50.0, astd=2.0, rs=0.1)  # 4 m apart across
    assert len(rb.cluster_detections([c, d], space="xy", xy_gap=3.0)) == 2
    # cross-range error 50 m x 2 deg = 1.75 m each: 2 sigma of both widens the gap to about 7.6 m
    assert len(rb.cluster_detections([c, d], space="xy", xy_gap=3.0, noise_sigmas=2.0)) == 1


def test_xy_spread_includes_angle_spread():
    g = rb.cluster_detections([at_xy(-1.0, 10.0, astd=0.5), at_xy(1.0, 10.0, astd=0.5)], space="xy")
    assert len(g) == 1 and g[0].angle_std_deg > 5.0


def test_parity_check_rules():
    ours = {"car": {"coverage": (0.80, 0.7, 0.9), "tracks_per_object": (1.05, 1, 1.1), "velocity_error_ci": (0.06, 0, 0.1)},
            "false_per_scan": (0.33, 0.2, 0.4), "gospa": (1.0, 0.9, 1.1)}
    ss = {"car": {"coverage": (0.81, 0.7, 0.9), "tracks_per_object": (1.20, 1, 1.3), "velocity_error_ci": (0.00, 0, 0.1)},
          "false_per_scan": (0.30, 0.2, 0.4), "gospa": (1.0, 0.9, 1.1)}
    rows = {(r["metric"], r["cls"]): r["passed"] for r in parity_check(ours, ss)}
    assert rows == {("coverage", "car"): True, ("tracks_per_object", "car"): True, ("velocity_bias", "car"): False,
                    ("false_tracks", ""): True, ("gospa", ""): True}
    ours["false_per_scan"] = (0.34, 0, 1)
    assert not next(r for r in parity_check(ours, ss) if r["metric"] == "false_tracks")["passed"]
    assert parity_check({"coverage": 0.9, "tracks_per_object": 1.0, "gospa": 2.0},
                        {"coverage": 0.95, "tracks_per_object": 1.0, "gospa": 1.9})[0]["passed"] is False


@pytest.mark.parametrize("method", ["seeded", "chain"])
def test_xy_falls_back_without_angles(method):
    d = [det(10, float("nan")), det(10.5, float("nan"))]
    # repr: NaN angles never compare equal
    assert repr(rb.cluster_detections(d, space="xy", method=method, angle_gap_deg=None)) == \
        repr(rb.cluster_detections(d, method=method, angle_gap_deg=None))
