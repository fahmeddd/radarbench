"""The ported angle methods (doatools.py, Acoular, pyroomacoustics) against their libraries.

* ``test_ports_match_golden``: every port against the libraries' stored outputs
  (``tests/angle_ports_golden.json``, written by ``benchmarks/angle_ports_golden.py``); runs without
  the libraries. Tolerances from ``tests/beamforming_bar.json``.
* ``test_ports_match_libraries_live``: the same on fresh random scenarios, calling the libraries;
  skipped unless doatools.py, Acoular and pyroomacoustics are importable.
* ``test_doatools_esprit_row_weight_fix``: the one deliberate difference from doatools (a bug in its
  row-weighted ESPRIT), shown and checked.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from radarbench import angle
from radarbench import angle_doatools as dt
from radarbench.validation import angle_ports as ap

BAR = json.loads((Path(__file__).parent / "beamforming_bar.json").read_text())
GOLDEN = ap.load_golden()
LIBS = ap.reference_available()
ALL_LIBS = all(LIBS.values())


def test_tolerances_are_the_bar():
    tol = BAR["1_port_correctness"]["tolerances"]
    assert "1e-9" in tol["spectra"] and ap.TOL["spectrum_rel"] == 1e-9
    assert "1e-6 deg" in tol["angles_deg"] and ap.TOL["angle_deg"] == 1e-6
    assert "1e-9" in tol["crb"] and ap.TOL["crb_rel"] == 1e-9
    assert "1e-6 relative" in tol["clean_sc_acoular"] and ap.TOL["cleansc_rel"] == 1e-6


@pytest.mark.parametrize("i", range(len(ap.GOLDEN_SCENARIOS)))
def test_ports_match_golden(i):
    entry = GOLDEN["scenarios"][i]
    assert tuple(entry["scenario"]) == ap.GOLDEN_SCENARIOS[i]
    sc = ap.scenario_from_tuple(ap.GOLDEN_SCENARIOS[i])
    assert hashlib.sha256(np.ascontiguousarray(sc["X"]).tobytes()).hexdigest() == entry["fingerprint"], \
        "the scenario's random draw changed (NumPy random stream?)"
    with np.errstate(all="ignore"):
        res = ap.compare(ap.port_outputs(sc), entry["reference"])
    bad = {k: v for k, v in res.items() if not v[2]}
    assert not bad, bad
    assert len(res) >= 30  # every family was compared


def test_golden_covers_every_ported_family():
    keys = set().union(*(e["reference"].keys() for e in GOLDEN["scenarios"]))
    for k in ("dt_bartlett_spec", "dt_mvdr_spec", "dt_music_spec", "dt_minnorm_spec", "dt_root_music",
              "dt_esprit_ls_none", "dt_esprit_tls_none", "dt_cml", "dt_aml", "dt_wsf", "dt_mdl", "dt_aic",
              "crb_sto", "crb_det", "crb_stouc", "cleansc_idx", "srp_spec", "pra_music_spec", "dt_ss_2_1"):
        assert k in keys, k


@pytest.mark.skipif(not ALL_LIBS, reason=f"reference libraries not importable: {LIBS}")
@pytest.mark.parametrize("seed,m,k,T,snr,coh", [(101, 8, 2, 27, 12.0, False), (202, 6, 1, 5, 3.0, False),
                                                (303, 9, 3, 50, 25.0, True)])
def test_ports_match_libraries_live(seed, m, k, T, snr, coh):
    import warnings

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        out = ap.lockstep(seed, m, k, T, snr, coh)
    assert out["checked"] >= 30 and not out["mismatches"], out["mismatches"]


def _two_source_cov(seed=0, m=8, th=(-3.0, 5.0), snr_db=23.0, T=200):
    rng = np.random.default_rng(seed)
    x = np.arange(m) * 0.5
    a = np.exp(2j * np.pi * np.outer(x, np.sin(np.radians(th))))
    s = (rng.standard_normal((len(th), T)) + 1j * rng.standard_normal((len(th), T))) * np.sqrt(10 ** (snr_db / 10) / 2)
    y = a @ s + (rng.standard_normal((m, T)) + 1j * rng.standard_normal((m, T))) / np.sqrt(2)
    return y @ y.conj().T / T


def test_doatools_esprit_row_weight_fix():
    """doatools weights two overlapping *views* of the signal subspace in place, so the shared rows are
    weighted twice. The port weights copies: it must equal the textbook weighted ESPRIT and land on the
    truth, and (when doatools is importable) differ from doatools' default call only because of that."""
    R = _two_source_cov()
    ok, est = dt.esprit_1d(R, 2, 1.0, 0.5)  # row_weights="default", displacement=1
    _, E = np.linalg.eigh(R)
    es = E[:, -2:]
    w = dt.esprit_default_row_weights(7)[:, None]
    e1, e2 = es[:-1] * w, es[1:] * w
    phi = np.linalg.solve(e1.conj().T @ e1, e1.conj().T @ e2)
    textbook = np.sort(np.arcsin(np.angle(np.linalg.eigvals(phi)) / np.pi))
    assert np.allclose(est, textbook, atol=1e-12)
    assert np.allclose(np.degrees(est), [-3.0, 5.0], atol=0.2)
    if LIBS["doatools"]:
        ap._restore_numpy_aliases()
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import doatools.estimation as est_mod
        ref = est_mod.Esprit1D(1.0).estimate(R, 2, 0.5)[1].locations
        assert np.max(np.abs(np.degrees(ref) - [-3.0, 5.0])) > 1.0  # doatools' default is off by degrees
        ref_none = est_mod.Esprit1D(1.0).estimate(R, 2, 0.5, row_weights="none")[1].locations
        assert np.array_equal(ref_none, dt.esprit_1d(R, 2, 1.0, 0.5, row_weights="none")[1])


def test_radarbench_crb_equals_doatools_crb():
    """RadarBench's own CRB (an independent derivation) against the ported doatools CRB, both models."""
    rng = np.random.default_rng(7)
    wf = angle._SimpleULA(8, 0.5, 1.0)
    worst = 0.0
    for _ in range(20):
        k = int(rng.integers(1, 4))
        th = np.sort(rng.uniform(-60, 60, k))
        if k > 1 and np.min(np.diff(th)) < 2:
            continue
        snr = float(rng.uniform(-5, 30))
        T = int(rng.integers(1, 200))
        ours_sto = angle.crb_angle_deg(wf.positions, 1.0, th, snr, T, "stochastic")
        ref_sto = np.degrees(np.sqrt(np.diag(dt.crb_sto_farfield_1d(dt.ula_locations(8, 0.5), np.radians(th), 1.0,
                                                                     10 ** (snr / 10), 1.0, T))))
        P = np.diag(np.full(k, 10 ** (snr / 10)))
        ours_det = angle.crb_angle_deg(wf.positions, 1.0, th, snr, T, "deterministic")
        ref_det = np.degrees(np.sqrt(np.diag(dt.crb_det_farfield_1d(dt.ula_locations(8, 0.5), np.radians(th), 1.0,
                                                                     P, 1.0, T))))
        worst = max(worst, np.max(np.abs(ours_sto / ref_sto - 1)), np.max(np.abs(ours_det / ref_det - 1)))
    assert worst <= 1e-9, worst


@pytest.mark.parametrize("method", angle.PORTED_METHODS)
def test_ported_methods_through_estimate_angles(method):
    """Every ported method is reachable through ``estimate_angles(method=...)`` and finds well-separated
    sources (25 deg apart, more than a beamwidth) and a single source."""
    wf = angle._SimpleULA(8, 0.5, 1.0)
    wf.unambiguous_angle_deg, wf.angle_resolution_deg = 90.0, float(np.degrees(2 / 8))
    rng = np.random.default_rng(3)
    th = np.array([-12.0, 13.0])
    a = angle.cfg_steering(wf, th)
    s = (rng.standard_normal((100, 2)) + 1j * rng.standard_normal((100, 2))) * 10
    x = s @ a + (rng.standard_normal((100, 8)) + 1j * rng.standard_normal((100, 8))) / np.sqrt(2)
    est = angle.estimate_angles(x, wf, 2, method)
    assert len(est) == 2 and np.max(np.abs(est - th)) < 1.0, est
    x1 = s[:, :1] @ a[1:] + (rng.standard_normal((100, 8)) + 1j * rng.standard_normal((100, 8))) / np.sqrt(2)
    one = angle.estimate_angles(x1, wf, 1, method)
    assert len(one) == 1 and abs(one[0] - th[1]) < 1.0, one


def test_ported_methods_need_a_ula():
    class Irregular:
        positions = np.column_stack([[0.0, 0.5, 1.7, 2.1], np.zeros(4)])
        wavelength, unambiguous_angle_deg, angle_resolution_deg = 1.0, 90.0, 30.0

    x = np.ones((5, 4), complex)
    with pytest.raises(ValueError, match="uniform linear array"):
        angle.estimate_angles(x, Irregular(), 1, "wsf")
