"""CFAR false-alarm rates at strict settings on real receiver noise from two radars.

Needs the TI AWR1843 raw ADC data (Gao et al.) under $RADARBENCH_DATA_DIR/gao_rawadc/Automotive/ and
the KTH/SAAB file under $RADARBENCH_DATA_DIR/kth_saab/ (see docs/validation.md); skipped otherwise.
These run on a subset of frames to stay quick; the full numbers are in docs/validation.md.
"""
import numpy as np
import pytest

from radarbench.validation import cfar_noise as N
from radarbench.validation import data_paths
from radarbench.validation import raw_adc_awr1843 as G

GAO = [p for p in N.gao_sequences() if p.name in N.GAO_SEQUENCES[:3]]
needs_gao = pytest.mark.skipif(len(GAO) < 3, reason="AWR1843 raw ADC data not under RADARBENCH_DATA_DIR")
KTH = data_paths()["kth_saab"]
needs_kth = pytest.mark.skipif(KTH is None, reason="KTH/SAAB data not under RADARBENCH_DATA_DIR")


def _ratio(result, method, pfa):
    return next(r for r in result[method] if r["pfa"] == pfa)


def test_rate_ci_is_exact():
    lo, hi = N.rate_ci(0, 1000)
    assert lo == 0.0 and np.isclose(hi, 0.003682, rtol=1e-3)     # the "rule of three" case
    lo, hi = N.rate_ci(10, 10_000_000)
    assert lo < 1e-6 < hi and np.isclose(lo, 4.80e-7, rtol=0.01) and np.isclose(hi, 1.839e-6, rtol=0.01)


@pytest.fixture(scope="module")
def gao_eq():
    return N.gao_false_alarms(GAO, pfas=(1e-2, 1e-3, 1e-4), step=10)


@pytest.mark.realdata
@needs_gao
@pytest.mark.parametrize("method", ["ca", "os", "log"])
def test_awr1843_equalised_cfar_at_design_rate(gao_eq, method):
    """K = 8 from theory (8 virtual channels); scored cells faster than anything in the scene.
    Each equalised CFAR is within 0.5x-2x of its design rate down to 1e-4, CI included."""
    for pfa in (1e-2, 1e-3, 1e-4):
        r = _ratio(gao_eq, method, pfa)
        assert r["cells"] > 2_000_000
        assert 0.5 < r["ratio_ci95"][0] and r["ratio_ci95"][1] < 2.0, (method, r)


@pytest.mark.realdata
@needs_gao
def test_awr1843_plain_ca_cfar_runs_hot_on_the_uneven_floor():
    """The weakness equalisation fixes: without it CA-CFAR is several times hot at 1e-4."""
    r = N.gao_false_alarms(GAO, methods=("ca",), pfas=(1e-4,), step=10, equalise=False)
    assert _ratio(r, "ca", 1e-4)["ratio_ci95"][0] > 3.0, r


@pytest.mark.realdata
@needs_gao
def test_awr1843_noise_is_eight_looks():
    """The theory value K = 8 agrees with the noise's own roughness (a check, not how K is set)."""
    import radarbench as rb
    from radarbench.cfar import estimate_n_integrated
    pipe = rb.RadarPipeline(G.waveform())
    va = np.abs(pipe.velocity_axis)
    files = sorted((GAO[0] / "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))[::100]
    maps = np.stack([pipe.process(G.read_frame(f)).power for f in files])
    ex = np.repeat((va < 4.5)[:, None], maps.shape[-1], axis=1)
    assert estimate_n_integrated(maps, exclude=ex, equalise=True) == 8


@pytest.mark.realdata
@needs_kth
def test_saab_doppler_cfar_near_design_rate():
    """A second, unrelated radar (one channel, K = 1): Doppler-only CA- and log-CFAR within
    0.5x-2x of design down to 1e-4 on walking-people recordings, cells faster than 9 m/s."""
    from radarbench.validation import kth_saab as KS
    recs = [r for r in KS.load(KTH) if r["label"] == "human_walk"]
    res = N.kth_false_alarms(recs, pfas=(1e-2, 1e-3, 1e-4))
    for m in ("ca", "log"):
        for pfa in (1e-2, 1e-3, 1e-4):
            r = _ratio(res, m, pfa)
            assert 0.5 < r["ratio_ci95"][0] and r["ratio_ci95"][1] < 2.0, (m, r)


@pytest.mark.realdata
@needs_gao
@pytest.mark.parametrize("method", ["ca", "os", "log"])
def test_counting_matches_the_detectors_own_mask(method):
    """gao_false_alarms runs one CFAR pass per frame and applies each pfa's threshold itself; that
    must give exactly the cells the detector flags when run at that pfa."""
    import radarbench as rb
    from radarbench import cfar as C
    from radarbench.pipeline import os_train_efficiency
    pipe = rb.RadarPipeline(G.waveform(), rb.PipelineSettings(max_detections=1))
    f = sorted((GAO[0] / "radar_raw_frame").glob("*.mat"), key=lambda p: int(p.stem))[50]
    power = pipe.process(G.read_frame(f)).power
    ex = np.repeat(pipe._notch[:, None], power.shape[1], axis=1)
    eff = (os_train_efficiency(pipe.wf, rb.PipelineSettings(cfar_method="os"), pipe.range_window, (2, 2), (4, 8))
           if method == "os" else pipe._train_efficiency((2, 2), (4, 8)))
    fn = {"ca": C.ca_cfar_2d, "os": C.os_cfar_2d, "log": C.log_cfar_2d}[method]
    base = fn(power, (2, 2), (4, 8), pfa=1e-2, n_integrated=8, exclude=ex, cell_efficiency=eff, equalise=True)
    s2 = C.gain_log_variance(power, ex)
    for pfa in (1e-2, 1e-4):
        al = N._alphas(method, 248, eff, 8, [pfa])
        mine = power / base.noise > al[pfa] * N._gain_factor(al, method, pfa, s2, 248, eff, 8)
        res = fn(power, (2, 2), (4, 8), pfa=pfa, n_integrated=8, exclude=ex, cell_efficiency=eff, equalise=True)
        assert np.array_equal(mine[~ex], res.mask[~ex])


SLOW = pytest.mark.skipif(not __import__("os").environ.get("RADARBENCH_SLOW"),
                          reason="full-data re-run (several minutes); set RADARBENCH_SLOW=1")
PMS2000 = [p for p in N.gao_sequences() if p.name == "2019_04_09_pms2000"]


@SLOW
@pytest.mark.realdata
@needs_gao
def test_awr1843_headline_at_1e6_reproduces():
    """Re-runs the published 1e-6 headline on every frame (docs/validation.md section 8): the three
    method recordings (26,330,304 noise-only cells) and, separately, pms2000 (untouched for the CFAR
    rates, 8,458,128 cells). The counts are deterministic, so they must match the page exactly."""
    want = {"three": (26_330_304, {"ca": 53, "os": 48, "log": 51}),
            "pms2000": (8_458_128, {"ca": 14, "os": 18, "log": 12})}
    runs = {"three": GAO}
    if PMS2000:
        runs["pms2000"] = PMS2000
    for name, seqs in runs.items():
        r = N.gao_false_alarms(seqs, pfas=(1e-6,))
        cells, hits = want[name]
        for m, k in hits.items():
            row = _ratio(r, m, 1e-6)
            assert row["cells"] == cells and row["false_alarms"] == k, (name, m, row)
