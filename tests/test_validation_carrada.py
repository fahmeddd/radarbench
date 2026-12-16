"""CFAR false alarms and tracker false tracks on real radar maps (CARRADA).

Needs the dataset under $RADARBENCH_DATA_DIR/carrada/Carrada/<sequence>/ (see docs/validation.md);
skipped otherwise.
"""
import pytest

from radarbench.validation import carrada as V

SEQS = {p.name: p for p in V.sequences()}
needs = pytest.mark.skipif(len(SEQS) < 2, reason="CARRADA not under RADARBENCH_DATA_DIR/carrada")
NO_CARS = [p for p in SEQS.values() if 3 not in {c for v in V.read_boxes(p).values() for *_, c in v}]


@needs
def test_noise_averaging_is_measured_consistently():
    """Every sequence's maps average about two dozen looks, not the radar's 8 channels."""
    ks = [V.estimate_n_integrated(p) for p in SEQS.values()]
    assert all(20 <= k <= 28 for k in ks), ks
    assert max(ks) - min(ks) <= 3


@needs
@pytest.mark.skipif(not NO_CARS, reason="no pedestrian/cyclist-only sequence present")
@pytest.mark.parametrize("method", ["ca", "os", "log"])
def test_cfar_false_alarm_rate_on_real_noise(method):
    """Where only noise can be (faster than any pedestrian or cyclist), each CFAR, told the measured
    averaging, false-alarms close to its design rate of 1e-2, and finds nearly every object."""
    r = V.false_alarm_rate(NO_CARS[:2], method, 1e-2, fast_only=True)
    assert 0.7 < r["ratio"] < 1.3, r
    assert r["objects_found"] > 0.97


@needs
def test_grouping_halves_tracks_per_object_and_false_tracks():
    seq = SEQS.get("2020-02-28-12-16-05") or next(iter(SEQS.values()))
    raw = V.track_sequence(seq)
    grouped = V.track_sequence(seq, cluster={})
    assert grouped["on_object"] < 0.7 * raw["on_object"]
    assert grouped["off_object"] <= raw["off_object"]
    assert grouped["object_tracked"] > raw["object_tracked"] - 0.03
