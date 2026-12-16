"""CFAR false alarms and tracker false tracks on real radar maps (CARRADA).

Needs the dataset under $RADARBENCH_DATA_DIR/carrada/Carrada/<sequence>/ (see docs/validation.md);
skipped otherwise.
"""
import pytest

from radarbench.validation import carrada as V

SEQS = {p.name: p for p in V.sequences()}
needs = pytest.mark.skipif(len(SEQS) < 2, reason="CARRADA not under RADARBENCH_DATA_DIR/carrada")
NO_CARS = [p for p in SEQS.values() if 3 not in {c for v in V.read_boxes(p).values() for *_, c in v}]


@pytest.mark.realdata
@needs
def test_noise_averaging_is_measured_consistently():
    """Every sequence's maps average about two dozen looks, not the radar's 8 channels."""
    ks = [V.estimate_n_integrated(p) for p in SEQS.values()]
    assert all(20 <= k <= 28 for k in ks), ks
    assert max(ks) - min(ks) <= 3


@pytest.mark.realdata
@needs
@pytest.mark.skipif(not NO_CARS, reason="no pedestrian/cyclist-only sequence present")
@pytest.mark.parametrize("method", ["ca", "os", "log"])
def test_cfar_false_alarm_rate_on_real_noise(method):
    """Where only noise can be (faster than any pedestrian or cyclist), each CFAR, told the measured
    averaging, false-alarms close to its design rate of 1e-2, and finds nearly every object."""
    r = V.false_alarm_rate(NO_CARS[:2], method, 1e-2, fast_only=True)
    assert 0.7 < r["ratio"] < 1.3, r
    assert r["objects_found"] > 0.97


@pytest.mark.realdata
@needs
def test_grouping_halves_tracks_per_object():
    seq = SEQS.get("2020-02-28-12-16-05") or next(iter(SEQS.values()))
    raw = V.track_sequence(seq)
    grouped = V.track_sequence(seq, cluster={})
    assert grouped["on_object"] < 0.7 * raw["on_object"]
    assert grouped["object_tracked"] > raw["object_tracked"] - 0.03
    # with the default uncertainty="spread" (range-Doppler only) tracks on nothing no longer fall with
    # the default tracker (0.44 -> 0.46 here; 0.33 with the old "member"): bounded, see validation.md section 7
    assert grouped["off_object"] <= 1.15 * raw["off_object"]


@pytest.mark.realdata
@needs
def test_held_out_noise_averaging_leaves_scored_sequences_out():
    """n_integrated for scored sequences is measured only on the other sequences."""
    scored = NO_CARS[:2] or list(SEQS.values())[:1]
    k = V.held_out_n_integrated(scored, SEQS.values())
    assert 20 <= k <= 28
    with pytest.raises(ValueError):
        V.held_out_n_integrated(SEQS.values(), SEQS.values())
    assert 25 <= V.held_out_n_integrated(scored, SEQS.values(), equalise=True) <= 31


@pytest.mark.realdata
@needs
@pytest.mark.skipif(not NO_CARS, reason="no pedestrian/cyclist-only sequence present")
def test_equalised_cfar_is_conservative_on_carrada():
    """With held-out K and equalisation, CA-CFAR on the archived maps runs *below* its design rate
    at 1e-3 (about 0.5x: the maps' tail is lighter than the Gamma model, see docs/validation.md);
    without equalisation it runs over 2x hot, from stripes along range."""
    eq = V.false_alarm_rate(NO_CARS[:2], "ca", 1e-3, n_integrated="held_out", fast_only=True, equalise=True)
    plain = V.false_alarm_rate(NO_CARS[:2], "ca", 1e-3, n_integrated="held_out", fast_only=True)
    assert 0.3 < eq["ratio"] < 1.0, eq
    assert plain["ratio"] > 1.8, plain
    assert eq["objects_found"] > eq["objects_found_chance"] + 0.8
