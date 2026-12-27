"""Readers on real files against ``tests/evidence/readers/bar.json`` (needs RADARBENCH_DATA_DIR)."""

import os
from pathlib import Path

import numpy as np
import pytest

from validation import carrada, readers

pytestmark = pytest.mark.realdata


def test_carrada_maps_have_range_and_speed_the_right_way_round():
    recordings = carrada.sequences()
    if not recordings:
        pytest.skip("CARRADA is not here")
    pairs, off = [], []
    for seq in recordings:
        p, o = readers.carrada(seq)
        pairs += p
        off.append(o)
    s, off = readers.summary(pairs, 1), np.concatenate(off)
    assert s["median_error"] <= 0.5 and s["direction_right"] >= 0.95, s
    # the radar's own points, published in metres and m/s, know the true size and direction of both axes
    assert np.mean(abs(off[:, 0]) <= 0.196) > 0.95 and np.mean(abs(off[:, 1]) <= 0.42) > 0.95


def test_radarscenes_speeds_and_movers():
    """The recordings on disk (1, 10 and 100 were used for tuning; the exam's five are named in bar2.json)."""
    root = os.environ.get("RADARBENCH_DATA_DIR")
    files = sorted(Path(root, "radarscenes", "RadarScenes", "data").glob("sequence_*/radar_data.h5")) if root else []
    if not files:
        pytest.skip("RadarScenes is not here")
    movers = []
    for f in files:
        a, m = readers.radarscenes_again(f)
        assert a["median"] <= 0.01 and a["p99"] <= 0.1 and a["sign_right"] >= 0.999, (f, a)
        movers += m
    s = readers.compare(movers, 1)
    assert s["median_error"] <= 0.4 and s["direction_right"] >= 0.99, s
