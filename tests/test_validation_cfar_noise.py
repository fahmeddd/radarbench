"""CFAR false-alarm rates at strict settings on real receiver noise from several radars.

Needs the TI AWR1843 raw ADC data (Gao et al.) under $RADARBENCH_DATA_DIR/gao_rawadc/Automotive/ (the
final-exam recordings also under .../gao_exam/Automotive/), the KTH/SAAB file under
$RADARBENCH_DATA_DIR/kth_saab/ and the Glasgow takes under $RADARBENCH_DATA_DIR/glasgow848/x/ (see
docs/validation.md); each test is skipped without its data. These run on a subset of frames to stay
quick; the full numbers are in docs/validation.md (re-run with RADARBENCH_SLOW=1).
"""
import os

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


def test_block_bootstrap_matches_poisson_when_units_are_alike():
    """Equal units with Poisson counts: the bootstrap interval is close to the exact one."""
    rng = np.random.default_rng(0)
    hits = rng.poisson(0.5, size=400)          # ~200 alarms in 4e8 cells at 5e-7: 200 expected, ratio ~1
    cells = np.full(400, 1_000_000)
    lo, hi = N.block_bootstrap_ratio_ci(hits, cells, 5e-7)
    clo, chi = (x / 5e-7 for x in N.rate_ci(int(hits.sum()), int(cells.sum())))
    assert abs(lo - clo) < 0.05 and abs(hi - chi) < 0.05, (lo, hi, clo, chi)
    rows = N.summarise({5e-7: int(hits.sum())}, int(cells.sum()), {5e-7: hits}, cells)
    assert rows[0]["units"] == 400 and rows[0]["ratio_upper"] >= chi


def test_block_bootstrap_widens_when_alarms_bunch():
    """The same total, but all in a few units: the cell-level exact interval is too narrow."""
    hits = np.zeros(400, int)
    hits[:10] = 20
    cells = np.full(400, 1_000_000)
    lo, hi = N.block_bootstrap_ratio_ci(hits, cells, 5e-7)
    clo, chi = (x / 5e-7 for x in N.rate_ci(200, 400_000_000))
    assert hi - lo > 2 * (chi - clo)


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
def test_awr1843_measured_looks_at_design_rate(method):
    """With each column's looks measured from the channels (cfar.effective_looks), each equalised
    CFAR is within 0.5x-2x of design down to 1e-4, CI included, and a few per cent of columns
    (the strong reflectors' ones) get fewer looks."""
    r = N.gao_false_alarms(GAO, methods=(method,), pfas=(1e-2, 1e-3, 1e-4), step=10, looks="measured")
    assert 0.005 < r["columns_adjusted"] < 0.25, r["columns_adjusted"]
    for pfa in (1e-2, 1e-3, 1e-4):
        row = _ratio(r, method, pfa)
        assert 0.5 < row["ratio_ci95"][0] and row["ratio_upper"] < 2.0, (method, row)


@pytest.mark.realdata
@needs_gao
def test_measured_looks_cost_no_real_detections():
    """The detection side: the labelled person, cyclist and car are flagged as often with measured
    looks as without (at most 1 % of object-frames fewer), at the default 1e-6."""
    a = N.gao_object_detections(GAO, step=10)
    b = N.gao_object_detections(GAO, step=10, looks="measured")
    assert a["objects"] == b["objects"] > 200
    assert a["share"] > 0.9 and b["detected"] >= a["detected"] - 0.01 * a["objects"], (a, b)


@pytest.mark.realdata
@needs_gao
@pytest.mark.parametrize("method", ["ca", "os", "log"])
@pytest.mark.parametrize("looks", ["channels", "measured"])
def test_counting_matches_the_detectors_own_mask(method, looks):
    """gao_false_alarms runs one CFAR pass per frame and applies each pfa's threshold itself; that
    must give exactly the cells the detector flags when run at that pfa (with and without measured
    looks)."""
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
    lk = None
    if looks == "measured":
        lk = C.effective_looks(pipe.process(G.read_frame(f)).rd_cube, ex, 8, rho_doppler=N._gao_setup()[-1])
        lk[0, 25] = min(lk[0, 25], 6.5)   # make sure at least one column is adjusted in this frame
    for pfa in (1e-2, 1e-4):
        al = N._alphas(method, 248, eff, 8, [pfa])
        thr = al[pfa] * N._gain_factor(al, method, pfa, s2, 248, eff, 8)
        if lk is not None:
            thr = thr * C._looks_factor(method, 248, eff, pfa, 8, lk)
        mine = power / base.noise > thr
        res = fn(power, (2, 2), (4, 8), pfa=pfa, n_integrated=8, exclude=ex, cell_efficiency=eff, equalise=True,
                 looks=lk)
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


GLA_ROOT = os.path.join(os.environ.get("RADARBENCH_DATA_DIR", ""), "glasgow848", "x")
needs_gla = pytest.mark.skipif(not os.path.isdir(GLA_ROOT), reason="Glasgow data not under RADARBENCH_DATA_DIR")


def _gla_take(name, subset):
    from radarbench.validation import glasgow as GL
    return next(f for f in GL.list_files(GLA_ROOT) if f["path"].name == name and f["subset_index"] == subset)


@pytest.mark.realdata
@needs_gla
def test_glasgow_fast_cells_hold_doppler_lines_not_noise():
    """Why the Glasgow 5.8 GHz radar cannot be the second radar: in about half its takes the
    fast-speed cells hold narrow Doppler lines several dB above the floor, which CFAR rightly
    flags (here > 50x the design rate at 1e-4), while a take without lines is near design."""
    bad, clean = _gla_take("5P31A05R2.dat", 3), _gla_take("2P72A02R2.dat", 4)
    assert N.glasgow_doppler_line_db(bad["path"]) > 3.0
    assert N.glasgow_doppler_line_db(clean["path"]) < 1.0
    r_bad = N.glasgow_false_alarms([bad], methods=("ca",), pfas=(1e-2, 1e-4))
    r_clean = N.glasgow_false_alarms([clean], methods=("ca",), pfas=(1e-2, 1e-4))
    assert _ratio(r_bad, "ca", 1e-4)["ratio"] > 50
    assert _ratio(r_clean, "ca", 1e-2)["ratio_ci95"][1] < 1.5


EXAM = N.gao_exam_sequences()


@SLOW
@pytest.mark.realdata
@needs_gao
def test_awr1843_measured_looks_headline_reproduces():
    """The tuning-recording counts with measured looks (docs/validation.md section 8), every frame."""
    r = N.gao_false_alarms(GAO, pfas=(1e-4, 1e-6), looks="measured")
    want = {"ca": (2722, 42), "os": (2749, 39), "log": (2761, 41)}
    for m, (k4, k6) in want.items():
        a, b = _ratio(r, m, 1e-4), _ratio(r, m, 1e-6)
        assert a["cells"] == 26_330_304 and (a["false_alarms"], b["false_alarms"]) == (k4, k6), (m, a, b)


@SLOW
@pytest.mark.realdata
@pytest.mark.skipif(len(EXAM) < 5, reason="final-exam recordings not under RADARBENCH_DATA_DIR")
def test_awr1843_final_exam_reproduces():
    """The final exam as scored once (it fails the 2x bar; the page says why)."""
    r = N.gao_false_alarms(EXAM, pfas=(1e-4, 1e-6), looks="measured")
    want = {"ca": (4851, 784), "os": (6145, 1865), "log": (6307, 2086)}
    for m, (k4, k6) in want.items():
        a, b = _ratio(r, m, 1e-4), _ratio(r, m, 1e-6)
        assert a["cells"] == 34_968_752 and (a["false_alarms"], b["false_alarms"]) == (k4, k6), (m, a, b)


def test_reach_guard_geometry():
    """Rule v2: a slow person only removes the +-2.5 m gap; a car at 5 m/s removes every speed from
    its nearest possible echo range outwards (u = 3 s + 0.5 is beyond the unambiguous speed), and
    nothing closer than that."""
    va = np.linspace(-8.0, 8.0, 255)
    ra = np.arange(128) * 0.2233
    reg = N.GAO_REGION_V2
    slow = N.reach_excluded([(10.0, 0.5, 0.5)], va, ra, reg)        # u = 2.0 m/s
    fast_rows = np.abs(va) >= 4.5
    assert not slow[fast_rows][:, np.abs(ra - 10.0) >= 2.5].any()
    assert slow[:, np.abs(ra - 10.0) < 2.5].all()
    car = N.reach_excluded([(18.0, 5.0, 2.5)], va, ra, reg)
    assert car[:, ra >= 13.0].all() and not car[:, ra < 13.0 - 1e-9].any()
    walker = N.reach_excluded([(10.0, 1.5, 0.5)], va, ra, reg)      # u = 5.0 m/s: only |v| <= 5 beyond 7 m
    beyond = ra >= 7.0 + 1e-9
    assert walker[np.abs(va) <= 5.0][:, beyond].all() and not walker[np.abs(va) > 5.0][:, beyond & (np.abs(ra - 10) >= 2.5)].any()
    nan = N.reach_excluded([(10.0, float("nan"), 0.5)], va, ra, reg)  # unknown speed: every speed
    assert nan[:, ra >= 7.0 + 1e-9].all()


def test_label_speeds_from_positions():
    labels = {f: [(0, 2, 10.0 + 0.1 * f, 0.0)] for f in range(40)}   # 0.1 m per frame = 3 m/s
    sp = N.label_speeds(labels)
    assert np.isclose(sp[20][0], 3.0)


def test_persistent_movers_need_consistent_motion():
    """A flag that moves by v dt between neighbouring frames is a real object; flags that do not
    line up (independent noise alarms) are not."""
    cur = {"fid": ("s", 10), "flags": np.array([[3.0, 6.0], [12.0, -5.0]])}
    nxt = {"fid": ("s", 11), "flags": np.array([[3.2, 6.1], [20.0, 5.0]])}      # 3.0 + 6 / 30 = 3.2
    far = {"fid": ("s", 13), "flags": np.array([[3.2, 6.1]])}                    # not a neighbour
    got = N._persistent_movers(cur, None, nxt)
    assert [g[:2] for g in got] == [(3.0, 6.0)]
    assert N._persistent_movers(cur, None, far) == []
    assert N._persistent_movers(cur, {"fid": ("t", 9), "flags": cur["flags"]}, None) == []


TUNING2 = N.gao_tuning2_sequences()
EXAM2 = N.gao_exam2_sequences()


@SLOW
@pytest.mark.realdata
@pytest.mark.skipif(len(TUNING2) < 8, reason="round-2 tuning recordings not under RADARBENCH_DATA_DIR")
def test_round2_tuning_reproduces():
    """Round 2 tuning (8 recordings, rule v2 with the fixed-detector radar checks, balanced channels):
    the counts on the page, the cells the radar's checks removed, and the labels-only bound."""
    r = N.gao_false_alarms(TUNING2, pfas=(1e-4, 1e-6), looks="balanced", region=N.GAO_REGION_V2)
    want = {"ca": (3626, 54), "os": (3715, 53), "log": (3635, 54)}
    for m, (k4, k6) in want.items():
        a, b = _ratio(r, m, 1e-4), _ratio(r, m, 1e-6)
        assert a["cells"] == 34_654_198 and (a["false_alarms"], b["false_alarms"]) == (k4, k6), (m, a, b)
    assert r["radar_removed"]["cells"] == 6_742_410 and r["radar_removed"]["hits"]["ca"][1e-6] == 40
    lo = _ratio(r["labels_only"], "ca", 1e-6)
    assert lo["cells"] == 41_396_608 and lo["false_alarms"] == 94


@SLOW
@pytest.mark.realdata
@pytest.mark.skipif(len(EXAM2) < 12, reason="second-exam recordings not under RADARBENCH_DATA_DIR")
def test_second_exam_reproduces():
    """The second final exam, re-analysed for reporting with the fixed-detector radar checks (the
    first scoring, with flags from the balanced map, gave 33,065,490 cells and CA 3,890 / 70 alarms
    at 1e-4 / 1e-6; code of commit cf1aebd). Passes 2x at 1e-3, 1e-4 and 1e-5 (the bar since 16 Dec 2026), fails
    at 1e-6; from the labels alone it fails at 1e-5."""
    r = N.gao_false_alarms(EXAM2, pfas=(1e-3, 1e-4, 1e-5, 1e-6), looks="balanced", region=N.GAO_REGION_V2)
    want = {"ca": (34037, 3803, 398, 68), "os": (34525, 3847, 412, 69), "log": (34227, 3809, 400, 68)}
    for m, ks in want.items():
        rows = [_ratio(r, m, p) for p in (1e-3, 1e-4, 1e-5, 1e-6)]
        assert rows[0]["cells"] == 32_309_460 and tuple(x["false_alarms"] for x in rows) == ks, (m, rows)
        # the stable bar as changed on 16 Dec 2026: 1e-3, 1e-4 and 1e-5 within 2x, upper limit included
        assert all(x["ratio_upper"] < 2.0 for x in rows[:3]) and rows[3]["ratio_upper"] > 2.0
    assert r["radar_removed"]["cells"] == 8_476_684 and r["radar_removed"]["hits"]["ca"][1e-6] == 832
    lo = [_ratio(r["labels_only"], "ca", p) for p in (1e-4, 1e-5, 1e-6)]
    assert lo[0]["cells"] == 40_786_144 and tuple(x["false_alarms"] for x in lo) == (5782, 1398, 900)
    assert lo[1]["ratio"] > 3.0   # labels alone fail at 1e-5: the pass leans on the radar's own mover checks
    assert tuple(_ratio(r["labels_only"], m, 1e-5)["false_alarms"] for m in ("os", "log")) == (2042, 1984)


# ----------------------------------------------------------------------------- round 3 (December 2026)

EXAM3 = N.gao_exam3_sequences()


@pytest.mark.realdata
@pytest.mark.skipif(len(TUNING2) < 8, reason="round-2 tuning recordings not under RADARBENCH_DATA_DIR")
def test_a_persistent_hot_cell_sits_at_a_fixed_range_and_speed():
    """Round-3 diagnosis: in pbss000 the cells at 3.79 m (range bin 17) and about -5 m/s hold a steady extra
    level the CFAR ring cannot see (about 1.26x over the recording; ordinary cells 1.00 +- 0.04 with every
    10th frame). It is the main cause of the 1e-6 alarms left after neighbour balancing."""
    seq = next(p for p in TUNING2 if p.name.endswith("pbss000"))
    m = N.long_term_level(seq, balance_neighbours=N.GAO_BALANCE_NEIGHBOURS, step=10)
    assert m[46:51, 17].mean() > 1.15
    va = N._gao_setup()[0].velocity_axis
    assert np.median(m[np.abs(va) >= 4.5][:, 7:117]) == pytest.approx(1.0, abs=0.01)


@pytest.mark.realdata
@pytest.mark.skipif(len(GAO) < 3, reason="AWR1843 raw ADC data not under RADARBENCH_DATA_DIR")
def test_balance_neighbours_cost_no_real_detections():
    """Balancing the columns next to the flagged ones finds the labelled people, cyclist and car as often as
    balancing the flagged columns alone (subset of frames; full count in docs/validation.md)."""
    a = N.gao_object_detections(GAO, looks="balanced", max_frames=50, step=5)
    b = N.gao_object_detections(GAO, looks="balanced", max_frames=50, step=5,
                                balance_neighbours=N.GAO_BALANCE_NEIGHBOURS)
    assert a["objects"] == b["objects"] > 120 and b["detected"] >= a["detected"]


@SLOW
@pytest.mark.realdata
@pytest.mark.skipif(len(TUNING2) < 8, reason="round-2 tuning recordings not under RADARBENCH_DATA_DIR")
def test_round3_tuning_reproduces():
    """Round 3 tuning (same 8 recordings and cells as round 2, channels balanced in the flagged columns and two
    columns either side): CA 1.41x, OS and log 1.33x at 1e-6."""
    r = N.gao_false_alarms(TUNING2, pfas=(1e-4, 1e-6), looks="balanced", region=N.GAO_REGION_V2,
                           balance_neighbours=N.GAO_BALANCE_NEIGHBOURS)
    want = {"ca": (3631, 49), "os": (3743, 46), "log": (3639, 46)}
    for m, (k4, k6) in want.items():
        a, b = _ratio(r, m, 1e-4), _ratio(r, m, 1e-6)
        assert a["cells"] == 34_654_198 and (a["false_alarms"], b["false_alarms"]) == (k4, k6), (m, a, b)
    lo = _ratio(r["labels_only"], "ca", 1e-6)
    assert lo["cells"] == 41_396_608 and lo["false_alarms"] == 90


@pytest.mark.realdata
@pytest.mark.skipif(len(EXAM3) < 2, reason="third-exam recordings not under RADARBENCH_DATA_DIR")
def test_third_exam_reproduces():
    """The third final exam (2 recordings, 225 labelled frames), scored once with the frozen round-3 method:
    1.06-1.11x at 1e-4 (passes 2x, upper limits included) and one alarm at 1e-6 where 0.6 are expected (too few
    cells to decide 1e-6, as written down before scoring)."""
    r = N.gao_false_alarms(EXAM3, pfas=(1e-4, 1e-6), looks="balanced", region=N.GAO_REGION_V2,
                           balance_neighbours=N.GAO_BALANCE_NEIGHBOURS)
    want = {"ca": (64, 1), "os": (61, 1), "log": (61, 1)}
    for m, (k4, k6) in want.items():
        a, b = _ratio(r, m, 1e-4), _ratio(r, m, 1e-6)
        assert a["cells"] == 575_420 and (a["false_alarms"], b["false_alarms"]) == (k4, k6), (m, a, b)
        assert a["ratio_upper"] < 2.0
        assert b["ratio_upper"] > 2.0   # undecided at 1e-6: the interval is far too wide
    assert r["radar_removed"]["cells"] == 120_964
    assert _ratio(r["labels_only"], "ca", 1e-4)["cells"] == 696_384
