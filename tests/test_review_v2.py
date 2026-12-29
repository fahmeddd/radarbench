"""Reviewer acceptance tests, round 2: independent re-checks of the core fixes (C1-C6), CW
false alarms, tutorials vs their printed output, and the release plumbing.

Every check is built from a first-principles prediction with seeds the engineers' own tests
do not use, and wherever a radar result is checked, velocity (Doppler vs truth) is checked
next to range.
"""

from __future__ import annotations

import ast
import itertools
import math
import os
import re
import subprocess
import sys

try:
    import tomllib  # stdlib from Python 3.11
except ModuleNotFoundError:  # Python 3.10
    tomllib = None
import warnings
from pathlib import Path

import numpy as np
import pytest

from radarbench import bench, cfar
from radarbench.detection import Detection
from radarbench.pipeline import PipelineSettings, RadarPipeline
from radarbench.simulate import Target, simulate_frame

ROOT = Path(__file__).resolve().parents[1]


def _noise_only_pfa(wf, settings, n_frames, seed, hardware=None):
    """Fraction of cells declared 'target' when the scene is empty (pure receiver noise)."""
    p = RadarPipeline(wf, settings)
    rng = np.random.default_rng(seed)
    hits = cells = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n_frames):
            fr = p.process(simulate_frame(wf, [], hardware, t0=0.0, rng=rng))
            hits += int(fr.mask.sum())
            cells += fr.mask.size
    return hits, cells


def _sigma(hits, cells, pfa):
    """How many standard deviations the hit count is from the design (binomial ~ Poisson)."""
    return (hits - pfa * cells) / math.sqrt(pfa * cells)


# ---------------------------------------------------------------- C1: threshold factors + timing
@pytest.mark.parametrize("n,k", [(16, 12), (24, 18), (5, 4)])
def test_c1_os_alpha_k1_matches_rohling_closed_form(n, k):
    # Exponential noise (K=1): Pfa = prod_{i<k} (N-i)/(N-i+alpha)  (Rohling 1983).
    for pfa in (1e-3, 1e-6):
        a = cfar.alpha_os(n, k, pfa, 1)
        assert np.prod([(n - i) / (n - i + a) for i in range(k)]) == pytest.approx(pfa, rel=1e-6)


@pytest.mark.parametrize("n,k,K", [(16, 12, 4), (10, 7, 2)])
def test_c1_os_alpha_quadrature_matches_fresh_monte_carlo(n, k, K):
    # Brute force: K-look Gamma noise, k-th smallest of n training cells, count exceedances.
    pfa = 1e-2
    a = cfar.alpha_os(n, k, pfa, K)
    rng = np.random.default_rng(90210)
    m = 200_000
    s = np.partition(rng.gamma(K, 1.0, (m, n)), k - 1, axis=1)[:, k - 1]
    measured = np.mean(rng.gamma(K, 1.0, m) > a * s)
    assert abs(measured - pfa) < 4 * math.sqrt(pfa / m)


@pytest.mark.parametrize("mode", ["go", "so"])
def test_c1_go_so_alpha_matches_fresh_monte_carlo(mode):
    pfa, n_side, K = 1e-2, 4, 2
    a = cfar.alpha_go_so(n_side, pfa, mode, K)
    rng = np.random.default_rng(4321)
    m = 200_000
    lead, lag = rng.gamma(K * n_side, 1.0, m) / n_side, rng.gamma(K * n_side, 1.0, m) / n_side
    s = np.maximum(lead, lag) if mode == "go" else np.minimum(lead, lag)
    measured = np.mean(rng.gamma(K, 1.0, m) > a * s)
    assert abs(measured - pfa) < 4 * math.sqrt(pfa / m)


def test_c1_mean_ms_does_not_depend_on_run_order():
    sc = bench.SCENARIOS["marine_3ghz"].with_(n_frames=3)
    first = bench.run_chain(sc, PipelineSettings(cfar_method="os")).summary["median_ms"]
    again = bench.run_chain(sc, PipelineSettings(cfar_method="os")).summary["median_ms"]
    assert first < 5 * again + 50, (first, again)


# ---------------------------------------------------------------- C2: wide MTI notch
@pytest.mark.parametrize("method", ["ca", "os"])
def test_c2_mti2_noise_only_pfa_not_above_design_and_no_nan(method):
    sc = bench.SCENARIOS["street_77ghz"]
    s = PipelineSettings(clutter="mti2", cfar_method=method, pfa=1e-3, max_detections=None)
    p = RadarPipeline(sc.waveform, s)
    raw = simulate_frame(sc.waveform, [], sc.hardware, t0=0.0, rng=np.random.default_rng(606))
    fr = p.process(raw)
    assert not np.isnan(fr.threshold).any()
    hits, cells = _noise_only_pfa(sc.waveform, s, 4, 607, sc.hardware)
    assert _sigma(hits, cells, 1e-3) < 4


@pytest.mark.parametrize("n_bins", [2, 5])
def test_c2_slow_target_inside_mti2_notch_still_detected(n_bins):
    # MTI2 gain |2 sin(pi f_d T)|^4: at 2 Doppler bins it is about -40 dB, deep in the notch.
    sc = bench.SCENARIOS["street_77ghz"]
    wf = sc.waveform
    v = -n_bins * wf.velocity_resolution  # approaching (negative = closing)
    scene = bench.Scenario("slow", "slow", wf, [Target(range=27.0, velocity=v, angle_deg=-8,
                                                       snr_db=45, label="slow")], n_frames=3, seed=515)
    r = bench.run_chain(scene, PipelineSettings(clutter="mti2")).summary
    assert r["pd"] == 1.0
    assert r["velocity_rmse"] < 0.1 * wf.velocity_resolution
    assert abs(r["velocity_bias"]) < 0.1 * wf.velocity_resolution   # sign right: approaching stays negative
    assert r["range_rmse"] < 0.5 * wf.range_resolution


# ---------------------------------------------------------------- C3: filter output validation
def test_c3_filter_forgetting_return_gets_a_beginner_message():
    sc = bench.SCENARIOS["street_77ghz"].with_(n_frames=1)

    def forgot(dets, ctx):
        [d for d in dets if d.snr_db > 10]

    with pytest.raises(ValueError, match="return"):
        bench.run_chain(sc, PipelineSettings(detection_filter=forgot))


# ---------------------------------------------------------------- C4: optimal matching
def _D(r, v):
    return Detection(r, v, 0.0, 20.0, 1.0, 0, 0)


def _T(r, v, label):
    return Target(range=r, velocity=v, angle_deg=0.0, label=label)


def test_c4_matching_keeps_both_targets_where_closest_pair_first_would_lose_one():
    # d0 is closest to A but also the only detection B can use; d1 fits only A.
    m = bench.match_detections([_T(10.0, 0.0, "A"), _T(9.15, 0.0, "B")], [_D(10.1, 0.0), _D(10.5, 0.0)], 1.0, 1.0)
    assert m == {0: 1, 1: 0}
    # same along velocity
    m = bench.match_detections([_T(10, 5.0, "A"), _T(10, 4.15, "B")], [_D(10, 5.1), _D(10, 5.5)], 1.0, 1.0)
    assert m == {0: 1, 1: 0}


def test_c4_matching_cardinality_equals_brute_force():
    rng = np.random.default_rng(31415)
    for _ in range(150):
        nt, nd = int(rng.integers(1, 5)), int(rng.integers(1, 6))
        T = [_T(float(rng.uniform(0, 4)), float(rng.uniform(0, 4)), str(k)) for k in range(nt)]
        D = [_D(float(rng.uniform(0, 4)), float(rng.uniform(0, 4))) for _ in range(nd)]
        m = bench.match_detections(T, D, 1.0, 1.0)

        def ok(j, i):
            return abs(D[i].range - T[j].range) <= 1 and abs(D[i].velocity - T[j].velocity) <= 1

        pad = list(range(nd)) + [None] * nt
        best = max(sum(1 for j, i in enumerate(p) if i is not None and ok(j, i))
                   for p in set(itertools.permutations(pad, nt)))
        assert len(m) == best
        assert all(ok(j, i) for j, i in m.items()) and len(set(m.values())) == len(m)


def test_c4_numpy_fallback_equals_scipy():
    lsa = pytest.importorskip("scipy.optimize").linear_sum_assignment
    rng = np.random.default_rng(2718)
    for _ in range(150):
        n, m = rng.integers(1, 8, 2)
        c = rng.random((n, m)) * 10
        c[rng.random((n, m)) < 0.3] = 50.0
        a = bench._hungarian(c)
        r, cc = lsa(c)
        assert len(a) == min(n, m)
        assert sum(c[i, j] for i, j in a) == pytest.approx(c[r, cc].sum())


# ---------------------------------------------------------------- C5: tiny-window alpha
def test_c5_so_one_cell_per_side_matches_closed_form():
    # s = min of two Exp(1) cells ~ Exp(2): Pfa = E[exp(-alpha s)] = 2 / (2 + alpha).
    pfa = 1e-6
    assert cfar.alpha_go_so(1, pfa, "so", 1) == pytest.approx(2 / pfa - 2, rel=1e-3)


# ---------------------------------------------------------------- C6 / CW false alarms
def test_cw_scenario_velocity_vs_truth_independent_seeds():
    sc = bench.SCENARIOS["traffic_cw_24ghz"]
    vbin = sc.waveform.velocity_resolution
    for seed in (101, 202):
        r = bench.run_chain(sc.with_(seed=seed, n_frames=4), PipelineSettings()).summary
        assert r["pd"] == 1.0 and r["false_per_frame"] == 0
        assert r["velocity_rmse"] < 0.1 * vbin and abs(r["velocity_bias"]) < 0.05 * vbin
        assert math.isnan(r["range_rmse"])  # CW measures no range: must say n/a, not invent one


def test_cw_noise_only_pfa_with_rect_window_is_at_design():
    sc = bench.SCENARIOS["traffic_cw_24ghz"]
    s = PipelineSettings(pfa=1e-3, doppler_window="rect", max_detections=None)
    hits, cells = _noise_only_pfa(sc.waveform, s, 30, 1717, sc.hardware)
    assert abs(_sigma(hits, cells, 1e-3)) < 4


def test_c6_cw_noise_only_pfa_with_hann_window_is_at_design():
    sc = bench.SCENARIOS["traffic_cw_24ghz"]
    s = PipelineSettings(pfa=1e-3, doppler_window="hann", max_detections=None)
    hits, cells = _noise_only_pfa(sc.waveform, s, 30, 1717, sc.hardware)
    assert abs(_sigma(hits, cells, 1e-3)) < 4


def test_c6_effective_cell_count_matches_hand_derivation():
    # Hann bins: amplitude correlation 2/3 at lag 1, 1/6 at lag 2 -> power correlation 4/9, 1/36.
    # CW ring = two runs of n contiguous Doppler cells (far apart): sum rho = 2n + 4[(n-1) 4/9 + (n-2)/36].
    sc = bench.SCENARIOS["traffic_cw_24ghz"]
    p = RadarPipeline(sc.waveform, PipelineSettings(cfar_method="ca"))
    p.process(simulate_frame(sc.waveform, [], sc.hardware, rng=np.random.default_rng(3)))
    n = p._eff_cache["key"][1][0]  # Doppler training cells per side actually used
    s = 2 * n + 4 * ((n - 1) * 4 / 9 + (n - 2) / 36)
    assert p._eff_cache["eff"] == pytest.approx((2 * n) ** 2 / s / (2 * n), rel=0.03)


@pytest.mark.parametrize("method", ["ca", "os"])
def test_c7_cfar_on_integer_quantised_noise_holds_pfa(method):
    # An FPGA outputs floor(power) in LSB. With noise ~2 LSB the floor bias and the pile-up at 0
    # make the noise estimate too low; a fix must keep Pfa near design.
    rng = np.random.default_rng(1357)
    q = np.floor(rng.exponential(2.0, (256, 512)))
    f = cfar.ca_cfar_2d if method == "ca" else cfar.os_cfar_2d
    r = f(q, pfa=1e-4)
    assert abs(_sigma(int(r.mask.sum()), r.mask.size, 1e-4)) < 4


def test_c8_reported_snr_tracks_true_snr_one_to_one():
    # Matched-filter gain is a constant, so every +10 dB at the input must be +10 dB in snr_db
    # (until the target's own sidelobes rise above the noise, far above any realistic echo).
    wf = bench.SCENARIOS["street_77ghz"].waveform
    rep = []
    for snr in (10, 20, 30, 40):
        sc = bench.Scenario("s", "s", wf, [Target(range=23.0, velocity=-2.7, angle_deg=-5, snr_db=snr, label="t")],
                            n_frames=1, seed=8080)
        e = list(bench.run_chain(sc, PipelineSettings()).scores[0].errors.values())[0]
        assert e.matched and abs(e.velocity_error) < 0.05 * wf.velocity_resolution
        rep.append(e.snr_db)
    slopes = np.diff(rep) / 10.0
    assert np.all(np.abs(slopes - 1.0) < 0.1), rep


# ---------------------------------------------------------------- tutorials print what they show
TUTORIALS = sorted((ROOT / "docs" / "tutorials").glob("*.md"))
_TIMING = re.compile(r"time / frame|mean_ms|\bms\b")


def _no_minus_zero(line):
    # A gain of exactly 0 dB comes out as +-1e-15, and which sign depends on the processor: "-0.00" is "0.00".
    return re.sub(r"-(0\.0+)(?!\d)", r" \1", line).rstrip()


@pytest.mark.parametrize("path", TUTORIALS, ids=lambda p: p.stem)
def test_tutorial_output_matches_the_text_shown_to_the_reader(path, tmp_path):
    text = path.read_text(encoding="utf-8")
    code = "import matplotlib\nmatplotlib.use('Agg')\n" + "\n\n".join(re.findall(r"```python\n(.*?)```", text, re.S))
    script = tmp_path / "tut.py"
    script.write_text(code, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg", "QT_QPA_PLATFORM": "offscreen"}
    r = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True,
                       timeout=600, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    shown = [_no_minus_zero(ln) for blk in re.findall(r"```text\n(.*?)```", text, re.S) for ln in blk.splitlines()]
    printed = set(_no_minus_zero(ln) for ln in r.stdout.splitlines())
    missing = [ln for ln in shown if ln.strip() and not _TIMING.search(ln) and ln not in printed]
    assert not missing, (f"{path.name}: lines shown to the reader but not printed:\n" + "\n".join(missing[:10])
                         + f"\n\nThis machine printed (NumPy {np.__version__}):\n" + r.stdout[-6000:])


def test_only_the_sign_of_zero_is_ignored_when_comparing_tutorial_output():
    assert _no_minus_zero("gain  -0.00 dB") == _no_minus_zero("gain   0.00 dB")
    for a, b in (("-0.01", " 0.01"), ("-88.25", "-88.24"), ("-0.005", " 0.005"), ("-10.00", " 10.00")):
        assert _no_minus_zero(a) != _no_minus_zero(b)


# ---------------------------------------------------------------- release plumbing
def test_ci_workflows_parse_and_every_job_has_a_runner_and_pinned_actions():
    yaml = pytest.importorskip("yaml")
    for wf in (ROOT / ".github" / "workflows").glob("*.yml"):
        d = yaml.safe_load(wf.read_text(encoding="utf-8"))
        assert d.get("jobs"), wf.name
        assert True in d or "on" in d, f"{wf.name}: no trigger"   # YAML 1.1 reads `on:` as True
        for name, job in d["jobs"].items():
            if "uses" in job:   # a call to a reusable workflow in this repository (it has its own runners)
                assert job["uses"].startswith("./.github/workflows/"), f"{wf.name}:{name}: {job['uses']}"
                assert (ROOT / job["uses"]).is_file(), f"{wf.name}:{name}: {job['uses']} does not exist"
                continue
            assert "runs-on" in job, f"{wf.name}:{name}"
            needs = job.get("needs", [])
            for n in [needs] if isinstance(needs, str) else needs:
                assert n in d["jobs"], f"{wf.name}:{name} needs unknown job {n}"
            for step in job.get("steps", []):
                if "uses" in step:
                    ref = step["uses"]
                    if ref.startswith("docker://"):   # container image: pinned by an exact tag or digest
                        assert re.search(r":\d+\.\d+\.\d+$|@sha256:", ref), f"{wf.name}:{name}: unpinned image {ref}"
                    else:
                        assert "@" in ref, f"{wf.name}:{name}: unpinned action {ref}"


def test_studio_cli_flags_used_by_ci_exist():
    if tomllib is None:
        pytest.skip("tomllib needs Python 3.11+")
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for target in cfg["project"]["scripts"].values():
        mod_name, func = target.split(":")
        mod_path = ROOT / Path(*mod_name.split(".")).with_suffix(".py")
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        assert any(isinstance(n, ast.FunctionDef) and n.name == func for n in tree.body), target
    mod_path = ROOT / "radarbench" / "studio" / "__main__.py"
    ci = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / ".github" / "workflows").glob("*.yml"))
    used = set(re.findall(r"-studio\s.*?((?:--[a-z-]+.*?)+)$", ci, re.M))
    flags = set(f for chunk in used for f in re.findall(r"--[a-z][a-z-]+", chunk))
    src = "\n".join(p.read_text(encoding="utf-8") for p in mod_path.parent.glob("*.py"))
    for f in flags:
        assert f'"{f}"' in src or f"'{f}'" in src, f"CI uses {f} but the Studio CLI does not define it"


# ---------------------------------------------------------------- coffee-can (independent WAVs)
# The reviewer's own generator: beat phase = 2*pi*f_tx(t)*tau(t), f_tx a 20/20 ms triangle,
# tau = 2 (R0 + v t)/c. That one line contains both the FMCW range beat and the Doppler shift.
def _cc_ranging_wav(path, targets, fs=44100, dur=6.0, f0=2.402e9, f1=2.495e9, T=0.02, sync_left=True, seed=0):
    import wave
    t = np.arange(int(dur * fs)) / fs
    ph = np.mod(t, 2 * T)
    up = ph < T
    ftx = np.where(up, f0 + (f1 - f0) * ph / T, f1 - (f1 - f0) * (ph - T) / T)
    v = sum(a * np.cos(2 * np.pi * ftx * 2 * (r0 + vel * t) / 299_792_458.0) for r0, vel, a in targets)
    v = 0.3 * v / np.max(np.abs(v)) + 0.01 * np.random.default_rng(seed).standard_normal(len(t))
    s = np.where(up, 0.5, -0.5)
    x = np.column_stack([s, v] if sync_left else [v, s])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(fs)
        w.writeframes(np.round(x * 32767).astype("<i2").tobytes())


@pytest.mark.parametrize("sync_left", [True, False])
def test_cc_ranging_range_and_range_rate_vs_truth(tmp_path, sync_left):
    cc = pytest.importorskip("radarbench.coffeecan")
    p = tmp_path / "walk.wav"
    _cc_ranging_wav(p, [(15.0, 2.0, 1.0), (9.0, 0, 0.5), (30.0, 0, 0.5), (41.0, 0, 0.4)], sync_left=sync_left, seed=31)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = cc.open_wav(p).follow(1.0, 17.0, 5.0)
    t, r = np.asarray(res["t"]), np.asarray(res["range"])
    res_m = 299_792_458.0 / (2 * 93e6)                       # c / 2B = 1.61 m
    assert abs(np.median(r - (15.0 + 2.0 * t))) < 0.15 * res_m
    assert abs(np.nanmedian(res["range_rate"]) - 2.0) < 0.05
    assert abs(np.nanmedian(res["v_doppler"]) - 2.0) < 0.05   # triangle Doppler, many still scatterers


def test_cc1_triangle_doppler_with_a_single_wall(tmp_path):
    cc = pytest.importorskip("radarbench.coffeecan")
    p = tmp_path / "walk1.wav"
    _cc_ranging_wav(p, [(15.0, 2.0, 1.0), (30.0, 0, 0.5)], seed=32)   # perfectly symmetric triangle
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = cc.open_wav(p).follow(1.0, 17.0, 5.0)
    v, err = np.nanmedian(res["v_doppler"]), np.nanmedian(res["v_doppler_err"])
    assert abs(v - 2.0) < max(0.05, 3 * err)


def test_cc_doppler_speed_vs_truth(tmp_path):
    cc = pytest.importorskip("radarbench.coffeecan")
    import wave
    fs, vel, fc = 48000, 23.4, 2.495e9
    t = np.arange(3 * fs) / fs
    x = 0.3 * np.cos(2 * np.pi * (2 * vel * fc / 299_792_458.0) * t)   # f_d = 2 v / lambda
    with wave.open(str(tmp_path / "car.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs)
        w.writeframes(np.round(x * 32767).astype("<i2").tobytes())
    _, v, _ = cc.open_wav(tmp_path / "car.wav").speed_track(min_speed=0.5)
    assert abs(np.nanmedian(v) - vel) < 0.05
