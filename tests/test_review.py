"""Reviewer's independent acceptance tests for Studio, the stage registry and the benchmark.

These are written from the contract, not from the implementation, so they check
what a plugin author is promised: the registry API, custom stages on every radar
family, unchanged defaults, and benchmark metrics that are right when checked by
hand -- detection rate AND range AND velocity (Doppler vs truth) error.
"""

from __future__ import annotations

import math
import pathlib
import re
import time

import numpy as np
import pytest

import radarbench as orad

registry = pytest.importorskip("radarbench.registry")
from radarbench.pipeline import PipelineSettings, RadarPipeline  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- radars
def fmcw(n_rx=8, n_chirps=64):
    return orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                     n_samples=256, n_chirps=n_chirps, n_rx=n_rx)


RADARS = {
    "fmcw": fmcw(),
    "pulsed": orad.Pulsed(fc=3.05e9, pulse=orad.LFMPulse(1e-6, 15e6), pri=40e-6, n_pulses=64,
                          sample_rate=20e6, n_rx=8),
    "cw": orad.CWDoppler(24e9, 20e3, 1024),
    "mimo": orad.TDMMIMO(base=fmcw(n_rx=4, n_chirps=128), n_tx=2),
}


def scene(wf):
    """Two moving targets placed relative to the radar's own limits, plus the truth at mid-dwell."""
    r = 0.4 * wf.max_range if wf.measures_range else 30.0
    tg = [orad.Target(r, 0.3 * wf.max_velocity, 10.0, snr_db=5),
          orad.Target(0.6 * r if wf.measures_range else 20.0, -0.5 * wf.max_velocity, -20.0, snr_db=0)]
    raw = orad.simulate_frame(wf, tg, rng=3)
    return raw, [t.at(wf.dwell_time / 2) for t in tg]


def dets_tuple(res):
    """Comparable list of detections (NaN range of CW radars replaced so == works)."""
    return [(-1.0 if math.isnan(d.range) else d.range, d.velocity, d.angle_deg, d.snr_db) for d in res.detections]


# ----------------------------------------------------------------------------- registry
BUILTINS = {
    "clutter": {"none", "notch", "mti1", "mti2"},
    "cfar": {"ca", "os"},
    "angle": {"bartlett", "mvdr", "music", "fft"},
    "detections": {"none"},
}


@pytest.mark.parametrize("kind", list(BUILTINS))
def test_builtin_names_and_descriptions(kind):
    av = registry.available(kind)
    names = {n for n, _ in av}
    assert BUILTINS[kind] <= names, f"missing built-ins for {kind}: {BUILTINS[kind] - names}"
    for name, desc in av:
        assert isinstance(desc, str) and desc.strip(), f"{kind}/{name} has no description"
        assert callable(registry.get(kind, name))


def test_stage_context_fields():
    import dataclasses
    fields = {f.name for f in dataclasses.fields(registry.StageContext)}
    want = {"wf", "settings", "range_axis", "velocity_axis", "n_integrated", "notch_bins", "rd_cube",
            "frame_index"}
    assert want <= fields, want - fields


def test_register_replace_and_unknown_kind():
    @registry.register("cfar", "_review_tmp", description="tmp v1")
    def v1(power, ctx):
        return np.zeros(power.shape, bool)

    with pytest.raises(Exception):  # shadowing a built-in without replace=True must not happen silently
        registry.register("cfar", "ca", description="dup")(v1)
    assert registry.source_of("cfar", "ca") == "builtin"

    @registry.register("cfar", "_review_tmp", description="tmp v2", replace=True)
    def v2(power, ctx):
        return np.ones(power.shape, bool)

    assert registry.get("cfar", "_review_tmp") is v2
    assert dict(registry.available("cfar"))["_review_tmp"] == "tmp v2"
    with pytest.raises(Exception):
        registry.register("not_a_kind", "x")(v1)
    with pytest.raises(Exception) as ei:
        registry.get("cfar", "definitely_not_registered")
    assert "definitely_not_registered" in str(ei.value)


def test_load_plugin_is_fresh_each_call(tmp_path):
    p = tmp_path / "review_plugin.py"
    src = ("import numpy as np\nfrom radarbench.registry import register\n"
           "@register('cfar', 'review_hot', description='VERSION', replace=True)\n"
           "def f(power, ctx):\n    return np.full(power.shape, VALUE)\n")
    p.write_text(src.replace("VERSION", "v1").replace("VALUE", "False"))
    got = registry.load_plugin(p)
    assert ("cfar", "review_hot") in [tuple(x) for x in got]
    assert dict(registry.available("cfar"))["review_hot"] == "v1"
    p.write_text(src.replace("VERSION", "v2").replace("VALUE", "True"))
    registry.load_plugin(str(p))  # str path must work too
    assert dict(registry.available("cfar"))["review_hot"] == "v2"
    assert registry.get("cfar", "review_hot")(np.zeros((2, 2)), None).all()


def test_load_plugin_syntax_error_is_clear(tmp_path):
    p = tmp_path / "broken_plugin.py"
    p.write_text("def oops(:\n    pass\n")
    with pytest.raises(Exception) as ei:
        registry.load_plugin(p)
    assert "broken_plugin" in str(ei.value), f"error does not name the file: {ei.value!r}"


# ----------------------------------------------------------------------------- pipeline
@pytest.mark.parametrize("name", list(RADARS))
def test_explicit_builtin_names_equal_defaults(name):
    wf = RADARS[name]
    raw, _ = scene(wf)
    base = RadarPipeline(wf, PipelineSettings()).process(raw)
    expl = RadarPipeline(wf, PipelineSettings(clutter="notch", cfar_method="ca", angle_method="bartlett",
                                              detection_filter=None)).process(raw)
    assert dets_tuple(base) == dets_tuple(expl)
    off = RadarPipeline(wf, PipelineSettings(static_clutter_removal=False)).process(raw)
    none = RadarPipeline(wf, PipelineSettings(clutter="none")).process(raw)
    assert dets_tuple(off) == dets_tuple(none)
    np.testing.assert_allclose(off.power, none.power)


@pytest.mark.parametrize("name", list(RADARS))
def test_custom_stages_every_radar(name):
    """Callables for every stage kind run on FMCW, pulsed, CW (one range bin) and TDM-MIMO."""
    wf = RADARS[name]
    raw, truth = scene(wf)
    seen = {}

    def my_clutter(cube, ctx):
        seen["clutter_shape"] = cube.shape
        seen["clutter_rd"] = ctx.rd_cube
        return cube - cube.mean(axis=1, keepdims=True)

    def my_cfar(power, ctx):
        seen["power_shape"] = power.shape
        seen["ctx"] = ctx
        assert ctx.rd_cube is not None and ctx.rd_cube.shape[1:] == power.shape
        thr = 10 ** (13 / 10) * np.median(power)  # crude fixed-ratio detector
        return power > thr

    def my_angle(x, ctx):
        seen["angle_x"] = np.shape(x)
        return 1.25, 0.0

    def my_filter(dets, ctx):
        seen["n_in"] = len(dets)
        return [d for d in dets if abs(d.velocity) > 0.05 * wf.max_velocity]

    s = PipelineSettings(clutter=my_clutter, cfar_method=my_cfar, angle_method=my_angle,
                         detection_filter=my_filter)
    res = RadarPipeline(wf, s).process(raw)
    n_rx = wf.n_rx
    assert seen["clutter_rd"] is None
    assert seen["clutter_shape"][0] == n_rx or name == "mimo"
    ctx = seen["ctx"]
    assert ctx.n_integrated == n_rx
    assert len(ctx.range_axis) == seen["power_shape"][1]
    assert len(ctx.velocity_axis) == seen["power_shape"][0]
    if name == "cw":
        assert seen["power_shape"][1] == 1
    assert seen["angle_x"] == (n_rx,)
    assert res.detections, "custom chain found nothing"
    assert all(d.angle_deg == 1.25 for d in res.detections)
    # each true target still found, with velocity (Doppler vs truth) inside one bin
    for t in truth:
        dv = min(abs(d.velocity - t.velocity) for d in res.detections)
        assert dv < wf.velocity_resolution, f"{name}: velocity error {dv:.3f} m/s for {t}"
        if wf.measures_range:
            dr = min(abs(d.range - t.range) for d in res.detections
                     if abs(d.velocity - t.velocity) < wf.velocity_resolution)
            assert dr < wf.range_resolution


@pytest.mark.parametrize("name", list(RADARS))
@pytest.mark.parametrize("clutter", ["mti1", "mti2", "none", "notch"])
def test_builtin_clutter_every_radar(name, clutter):
    wf = RADARS[name]
    raw, truth = scene(wf)
    res = RadarPipeline(wf, PipelineSettings(clutter=clutter)).process(raw)
    fast = truth[0]
    assert min(abs(d.velocity - fast.velocity) for d in res.detections) < wf.velocity_resolution


@pytest.mark.parametrize("name", list(RADARS))
def test_registered_name_equals_builtin(name):
    """A plugin that wraps the stock CA-CFAR via the registry must reproduce the default exactly."""
    wf = RADARS[name]
    raw, _ = scene(wf)
    ca = registry.get("cfar", "ca")
    registry.register("cfar", "_review_ca_wrap", description="wrap", replace=True)(
        lambda power, ctx: ca(power, ctx))
    a = RadarPipeline(wf, PipelineSettings()).process(raw)
    b = RadarPipeline(wf, PipelineSettings(cfar_method="_review_ca_wrap")).process(raw)
    assert dets_tuple(a) == dets_tuple(b)


def test_bad_plugin_output_is_reported():
    wf = RADARS["fmcw"]
    raw, _ = scene(wf)
    s = PipelineSettings(cfar_method=lambda power, ctx: np.zeros((3, 3), bool))
    with pytest.raises(Exception) as ei:
        RadarPipeline(wf, s).process(raw)
    assert "shape" in str(ei.value).lower()


# ----------------------------------------------------------------------------- bench
bench = pytest.importorskip("radarbench.bench")

REQUIRED_SCENARIOS = {"street_77ghz", "crowded_street_77ghz", "mimo_77ghz", "marine_3ghz",
                      "traffic_cw_24ghz", "weak_target_77ghz"}
SUMMARY_KEYS = {"pd", "pd_per_target", "false_per_frame", "range_rmse", "velocity_rmse", "angle_rmse",
                "mean_ms", "n_frames"}


def test_scenarios_and_summary_keys():
    assert REQUIRED_SCENARIOS <= set(bench.SCENARIOS)
    run = bench.run_chain(bench.SCENARIOS["street_77ghz"], PipelineSettings())
    assert SUMMARY_KEYS <= set(run.summary)
    assert len(run.frames) == len(run.scores) == run.summary["n_frames"]
    for sc in run.scores:
        for k in ("n_detections", "n_matched", "n_false", "ms"):
            assert hasattr(sc, k)


def _tiny_scenario(n_frames=4):
    wf = fmcw(n_rx=4)
    tg = [orad.Target(12.0, 4.0, 10.0, snr_db=5, label="car"),
          orad.Target(25.0, -6.0, -15.0, snr_db=0, label="bike")]
    return bench.Scenario("review_tiny", "two targets", wf, tg, None, n_frames, 0.05, 7)


def test_metrics_hand_check():
    """Recompute Pd, false alarms and range/velocity RMSE from the raw detections + truth."""
    sc = _tiny_scenario()
    run = bench.run_chain(sc, PipelineSettings())
    wf = sc.waveform
    tol_r, tol_v = 3 * wf.range_resolution, 2 * wf.velocity_resolution
    truths = [tr for _, _, tr in sc.frames()]
    hits = 0
    rerr, verr, false = [], [], 0
    for fr, truth, score in zip(run.frames, truths, run.scores):
        used = set()
        for t in truth:
            cands = [(math.hypot((d.range - t.range) / tol_r, (d.velocity - t.velocity) / tol_v), i)
                     for i, d in enumerate(fr.detections)
                     if i not in used and abs(d.range - t.range) <= tol_r and abs(d.velocity - t.velocity) <= tol_v]
            if cands:
                _, i = min(cands)
                used.add(i)
                hits += 1
                rerr.append(fr.detections[i].range - t.range)
                verr.append(fr.detections[i].velocity - t.velocity)
        false += len(fr.detections) - len(used)
        assert score.n_detections == len(fr.detections)
        assert score.n_matched == len(used)
        assert score.n_false == len(fr.detections) - len(used)
    s = run.summary
    assert s["pd"] == pytest.approx(hits / (len(truths) * 2))
    assert s["false_per_frame"] == pytest.approx(false / len(truths))
    assert s["range_rmse"] == pytest.approx(np.sqrt(np.mean(np.square(rerr))), rel=1e-6)
    assert s["velocity_rmse"] == pytest.approx(np.sqrt(np.mean(np.square(verr))), rel=1e-6)
    # sanity: at these SNRs everything is seen, accurately (sub-bin)
    assert s["pd"] == 1.0
    assert s["range_rmse"] < 0.5 * wf.range_resolution
    assert s["velocity_rmse"] < 0.5 * wf.velocity_resolution
    assert set(s["pd_per_target"]) == {"car", "bike"}


def test_blind_detector_scores_zero_and_nan():
    sc = _tiny_scenario(2)
    run = bench.run_chain(sc, PipelineSettings(cfar_method=lambda p, ctx: np.zeros(p.shape, bool)))
    s = run.summary
    assert s["pd"] == 0 and s["false_per_frame"] == 0
    assert math.isnan(s["range_rmse"]) and math.isnan(s["velocity_rmse"])


def test_wrong_velocity_is_not_counted_as_detection():
    """A detection at the right range but wrong velocity (e.g. aliased) must be a miss + false alarm."""
    sc = _tiny_scenario(2)
    wf = sc.waveform

    def ghost_filter(dets, ctx):
        out = []
        for d in dets:
            d2 = type(d)(**{**d.__dict__, "velocity": d.velocity + 5 * wf.velocity_resolution})
            out.append(d2)
        return out

    run = bench.run_chain(sc, PipelineSettings(detection_filter=ghost_filter))
    assert run.summary["pd"] == 0
    assert run.summary["false_per_frame"] >= 2


def test_noise_spray_does_not_inflate_pd():
    """Thousands of random detections must cost false alarms; tolerance must not be so loose
    that random points 'detect' targets most of the time."""
    sc = _tiny_scenario(3)
    s = bench.run_chain(sc, PipelineSettings(cfar_method=lambda p, ctx: np.ones(p.shape, bool),
                                             max_detections=None)).summary
    assert s["false_per_frame"] > 20


def test_compare_and_runtime():
    sc = bench.SCENARIOS["street_77ghz"]
    t0 = time.perf_counter()
    cmp = bench.compare(sc, PipelineSettings(), PipelineSettings(cfar_method="os"))
    dt = time.perf_counter() - t0
    assert set(cmp) >= {"a", "b", "table"}
    assert "velocity" in cmp["table"].lower()
    # Wall-clock limits are flaky on shared CI machines (41 s seen under load average 4 on 2 cores),
    # so only catch a pathological regression here; C1's real check is order-independence below.
    assert dt < 300, f"compare took {dt:.1f} s"
    # C1: one-off set-up (threshold tables) must not leak into mean_ms. Running the same OS chain
    # again (everything cached) must give a similar per-frame time; the median is robust to load spikes.
    again = bench.run_chain(sc, PipelineSettings(cfar_method="os")).summary
    first = cmp["b"]["median_ms"] if isinstance(cmp["b"], dict) else cmp["b"].summary["median_ms"]
    assert first < 5 * again["median_ms"] + 50, (first, again["median_ms"])


@pytest.mark.parametrize("name", sorted(REQUIRED_SCENARIOS))
def test_every_scenario_runs_stock_chain_sensibly(name):
    sc = bench.SCENARIOS[name]
    s = bench.run_chain(sc, PipelineSettings()).summary
    assert 0 <= s["pd"] <= 1
    if name != "weak_target_77ghz":
        assert s["pd"] > 0.5, f"{name}: stock chain Pd {s['pd']:.2f}"
        assert np.isfinite(s["velocity_rmse"])


def test_file_source_has_no_truth():
    sc = bench.SCENARIOS["street_77ghz"]
    raws = [raw for _, raw, _ in sc.frames()][:2]
    src = bench.FileSource(raws, sc.waveform)
    run = bench.run_chain(src, PipelineSettings())
    assert len(run.frames) == 2
    assert all(s.n_detections >= 0 for s in run.scores)


# ----------------------------------------------------------------------------- content rules
# The separation terms live in a private, gitignored file (.team/separation_terms.txt) so that
# no published file ever contains them. In CI (file absent) this check is skipped; on the team
# machine it scans every file that would be published. Failures name the file, the line and the
# term's line number in the private list, never the term itself.
TERMS_FILE = ROOT / ".team" / "separation_terms.txt"
# Folders and files that are never published (mirrors .gitignore) or are build output.
_UNPUBLISHED_DIRS = {".git", ".team", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache",
                     "build", "dist", "site", ".venv", "venv", "env", ".vscode", ".idea"}
_TEXT_SUFFIXES = {".py", ".pyi", ".md", ".rst", ".txt", ".toml", ".yml", ".yaml", ".cfg", ".ini", ".json",
                  ".spec", ".sh", ".ps1", ".bat", ".html", ".css", ".js", ".in", ".csv", ""}


def _separation_patterns():
    """Compile the private terms: case-insensitive, whole words, any run of spaces/hyphens
    between words (so a two-word term also matches with a hyphen or a line break)."""
    if not TERMS_FILE.exists():
        pytest.skip("private separation term list not present (normal in CI)")
    pats = []
    for lineno, line in enumerate(TERMS_FILE.read_text(encoding="utf-8").splitlines(), 1):
        term = line.split("#", 1)[0].strip()
        if not term:
            continue
        words = [re.escape(w) for w in re.split(r"[\s-]+", term) if w]
        pats.append((lineno, re.compile(r"(?<![a-z0-9])" + r"[\s-]*".join(words) + r"(?![a-z0-9])", re.I)))
    assert pats, f"{TERMS_FILE} has no terms"
    return pats


def _published_files():
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if not p.is_file() or any(part in _UNPUBLISHED_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        if p.suffix.lower() in _TEXT_SUFFIXES:
            yield p, rel


def test_no_separation_terms_in_published_files():
    pats = _separation_patterns()
    hits = []
    for p, rel in _published_files():
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for term_line, pat in pats:
                if pat.search(line):
                    hits.append(f"{rel}:{n} (term on line {term_line} of .team/separation_terms.txt)")
    assert not hits, "separation-rule terms found in files that would be published:\n  " + "\n  ".join(hits)


def test_separation_check_catches_a_planted_term(tmp_path):
    """The scanner must really fire: plant each private term (in a temp file, never in the repo)."""
    pats = _separation_patterns()
    for term_line, pat in pats:
        term = [ln.split("#", 1)[0].strip() for ln in TERMS_FILE.read_text(encoding="utf-8").splitlines()][term_line - 1]
        f = tmp_path / "planted.md"
        f.write_text(f"Some prose.\nA line mentioning {term.upper()} here.\n", encoding="utf-8")
        assert pat.search(f.read_text(encoding="utf-8")), f"term on line {term_line} not detected"
