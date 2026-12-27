"""Readers on real files against ``tests/evidence/readers/bar.json`` (needs RADARBENCH_DATA_DIR)."""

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
