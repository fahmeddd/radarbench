"""Separating two objects closer than a beamwidth: simulation checks of the fixes, and the real-data proof.

The real-data test needs the Gao et al. raw ADC sequences 2019_05_09_mlms003, 2019_05_29_pbms007 and
2019_04_09_pms1000 under $RADARBENCH_DATA_DIR/gao_rawadc/Automotive/ (see docs/validation.md); it is
skipped otherwise. Everything else always runs.
"""
import os

import numpy as np
import pytest

from radarbench import angle as A
from radarbench.validation import raw_adc_awr1843 as gao
from radarbench.validation import two_target_angle as T

WF = gao.waveform()  # the 8-element virtual array (beamwidth ~14 deg)
TRUTH = (20.0, 25.0)  # 5 deg apart: about a third of a beamwidth


def _two_sources(seed, snr_db=20.0, n=27, channel_error=None):
    """``n`` snapshots of two independent sources at TRUTH, plus white noise."""
    r = np.random.default_rng(seed)
    a = A.cfg_steering(WF, np.array(TRUTH))
    s = (r.normal(size=(n, 2)) + 1j * r.normal(size=(n, 2))) / np.sqrt(2)
    noise = (r.normal(size=(n, 8)) + 1j * r.normal(size=(n, 8))) / np.sqrt(2) * 10 ** (-snr_db / 20)
    x = s @ a + noise
    return x * channel_error if channel_error is not None else x


def _ok(est, tol=1.5):
    return T.resolved(est, *TRUTH, tol)[0]


def test_forward_backward_flag_works():
    """Regression: ``forward_backward=True`` used to crash (the argument hid the function of the same name)."""
    est = A.estimate_angles(_two_sources(1, snr_db=30), WF, 2, "root_music", forward_backward=True)
    assert _ok(est)


def test_split_start_ml_resolves_what_iaa_merges():
    """IAA merges two sources 5 deg apart into one middle peak plus a spurious far peak; ML refinement
    started only from that answer stays wrong. Starting it also from a split of each peak and keeping
    the best fit (estimate_angles(..., refine=True)) recovers both, in every trial."""
    iaa = old = new = 0
    for seed in range(20):
        x = _two_sources(seed)
        pk = A.estimate_angles(x, WF, 2, "iaa")
        iaa += _ok(pk)
        old += _ok(A.ml_refine(x, WF, pk))
        new += _ok(A.estimate_angles(x, WF, 2, "iaa", refine=True))
    assert iaa <= 2 and old <= 2
    assert new == 20


def test_split_start_keeps_a_genuinely_distant_second_source():
    """The split starts must not pull apart a pair that really is far apart: ML keeps the better fit."""
    r = np.random.default_rng(3)
    th = np.array([-30.0, 25.0])
    s = (r.normal(size=(27, 2)) + 1j * r.normal(size=(27, 2))) / np.sqrt(2)
    x = s @ A.cfg_steering(WF, th) + 0.05 * (r.normal(size=(27, 8)) + 1j * r.normal(size=(27, 8)))
    est = A.estimate_angles(x, WF, 2, "iaa", refine=True)
    assert np.allclose(est, th, atol=0.5)


def test_ml_residual_prefers_the_true_angles():
    x = _two_sources(5, snr_db=25)
    assert A.ml_residual(x, WF, TRUTH) < A.ml_residual(x, WF, [22.5, 60.0])


def test_channel_phase_fit_removes_the_zigzag_but_not_the_pointing():
    """Alternate channels off by +/-10 deg (as measured on the AWR1843) plus a pointing ramp: the fit
    from single objects at known angles returns the zigzag only, and with it applied two sources
    5 deg apart are resolved again."""
    zig = np.exp(1j * np.radians(10.0 * (-1) ** np.arange(8)))
    ramp = np.exp(1j * np.radians(6.0 * np.arange(8)))
    err = zig * ramp
    r = np.random.default_rng(0)
    az = r.uniform(-20, 20, 200)
    singles = A.cfg_steering(WF, az) * (r.normal(size=(200, 1)) + 1j * r.normal(size=(200, 1))) * err
    cal = T.fit_channel_phase(singles, az, WF)
    resid = np.degrees(np.unwrap(np.angle(cal * zig / (cal[0] * zig[0]))))
    n = np.arange(8)
    # what is left is a straight ramp (a pointing offset, left for the truth map), no zigzag
    assert np.max(np.abs(resid - np.polyval(np.polyfit(n, resid, 1), n))) < 0.5
    assert abs(np.polyfit(n, resid, 1)[0]) < 2.0  # and far from the 6 deg/element ramp it was given
    bad = good = 0
    for seed in range(10):
        x = _two_sources(seed, snr_db=25, channel_error=zig)
        bad += _ok(A.estimate_angles(x, WF, 2, "unitary_esprit", smoothing=True))
        good += _ok(A.estimate_angles(x * cal, WF, 2, "unitary_esprit", smoothing=True))
    assert good == 10 and bad <= 3


def test_bartlett_cannot_resolve_the_pair():
    """The baseline that should fail: a beam scan sees one peak for two sources a third of a beamwidth apart."""
    hits = sum(_ok(A.estimate_angles(_two_sources(s, snr_db=30), WF, 2, "beamscan")) for s in range(10))
    assert hits == 0


def test_resolved_scoring_rules():
    assert T.resolved([20.4, 24.2], 20.0, 25.0, 1.0)[0]
    assert not T.resolved([22.4, 22.6], 20.0, 25.0, 3.0)[0]  # both in the middle: not separated
    assert not T.resolved([20.0], 20.0, 25.0, 3.0)[0]
    lo, hi = T.wilson(50, 100)
    assert lo < 0.5 < hi and hi - lo == pytest.approx(0.19, abs=0.01)


def test_close_pairs_selection():
    """Two walkers side by side 5 deg apart count; a third far away in angle does not."""
    labels = {}
    for k in range(30):
        y = 10.0 - 0.04 * k  # both approach at 1.2 m/s
        labels[k] = [(1, 0, -y * np.tan(np.radians(20.0)), y), (2, 0, -y * np.tan(np.radians(25.0)), y),
                     (3, 0, -y * np.tan(np.radians(-30.0)), y)]
    pairs = T.close_pairs(labels)
    assert pairs and all(p["uids"] == (1, 2) for p in pairs)
    assert all(abs(p["v"][0] + 1.2 / np.cos(np.radians(20.0))) < 0.05 for p in pairs)  # range rate, not y rate
    assert pairs[0]["az"][0] == pytest.approx(20.0, abs=0.01)


# --------------------------------------------------------------------------------------------
# Real recorded data
# --------------------------------------------------------------------------------------------
SEQS = {p.name: p for p in gao.sequences()}
NEEDED = ("2019_05_09_mlms003", "2019_05_29_pbms007", T.CALIBRATION_SEQUENCE)


@pytest.mark.realdata
@pytest.mark.skipif(not all(s in SEQS for s in NEEDED), reason="Gao multi-object sequences not under RADARBENCH_DATA_DIR")
def test_real_two_people_closer_than_a_beamwidth():
    """Camera-labelled pairs (2-14 deg apart, same range and speed) in two recordings: ML-refined IAA
    and unitary ESPRIT return both angles within 3 deg far more often than chance; Bartlett almost never."""
    cal = T.calibration_from_sequence(SEQS[T.CALIBRATION_SEQUENCE])
    cols = [T.collect(SEQS[s], cal, single_step=4) for s in NEEDED[:2]]
    methods = [m for m in T.METHODS if m[0] in ("bartlett", "unitary_esprit", "iaa", "iaa+ml")]
    s = T.score(cols, methods)
    assert s["n"] >= 200 and s["separation_median"] < 7.0
    assert s["bartlett"]["resolved"] < 0.05
    for m in ("iaa+ml", "unitary_esprit"):
        assert s[m]["ci"][0] > 0.45, (m, s[m])
        assert s[m]["resolved"] > 4 * max(s[m]["chance_offset"], s[m]["chance_other_frame"]), (m, s[m])
    assert s["iaa+ml"]["resolved"] > s["iaa"]["resolved"] + 0.3  # the split-start fix, on real data
    if os.environ.get("RADARBENCH_VERBOSE"):
        print(s)
