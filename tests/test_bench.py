"""Tests for the stage registry, pluggable pipeline and benchmark engine.

Each test checks a physical expectation, not just that code runs: a sloppy
detector must produce more false alarms, removing the clutter filter must let a
parked car through, velocity errors must be a small fraction of a Doppler bin.
"""

import math
import textwrap

import numpy as np
import pytest

import radarbench as orad
from radarbench import registry
from radarbench.bench import (SCENARIOS, ChainRun, FileSource, Scenario, compare, parse_chain_spec, run_chain,
                           tolerances)


@pytest.fixture
def clean_registry():
    """Remove anything a test registers, so tests stay independent."""
    before = {k: set(n for n, _ in registry.available(k)) for k in registry.KINDS}
    yield
    for k in registry.KINDS:
        for n, _ in registry.available(k):
            if n not in before[k]:
                registry.unregister(k, n)


@pytest.fixture
def fast_alpha_os(monkeypatch):
    """OS-CFAR's threshold factor for summed channels comes from a numerical
    integral (milliseconds, but many (n, k) pairs add up). Tests that only check
    bookkeeping (shapes, NaN, equivalence) swap in the exact single-channel
    formula, which is instant."""
    from radarbench import cfar
    exact = cfar.alpha_os.__wrapped__
    monkeypatch.setattr(cfar, "alpha_os", lambda n, k, pfa, n_integrated=1, **kw: exact(n, k, pfa, 1))


def write(path, text):
    path.write_text(textwrap.dedent(text))
    return path


# ---------------------------------------------------------------- registry


def test_builtins_registered_with_descriptions():
    names = {k: [n for n, _ in registry.available(k)] for k in registry.KINDS}
    assert names["clutter"][:4] == ["none", "notch", "mti1", "mti2"]
    assert {"ca", "os"} <= set(names["cfar"])
    assert {"bartlett", "mvdr", "music", "fft"} <= set(names["angle"])
    assert "none" in names["detections"]
    assert all(desc for k in registry.KINDS for _, desc in registry.available(k))


def test_unknown_stage_error_is_helpful():
    with pytest.raises(KeyError):
        registry.get("cfar", "nope")
    with pytest.raises(ValueError, match="Registered cfar stages"):
        orad.RadarPipeline(SCENARIOS["street_77ghz"].waveform, orad.PipelineSettings(cfar_method="nope"))
    with pytest.raises(ValueError, match="unknown stage kind"):
        registry.available("beamformer")


def test_name_clash_needs_replace(clean_registry):
    registry.register("cfar", "clash_test", lambda p, c: p > 1)
    with pytest.raises(ValueError, match="replace=True"):
        registry.register("cfar", "ca", lambda p, c: p > 1)  # would silently hijack a built-in
    registry.register("cfar", "ca", lambda p, c: p > 1, replace=True)
    registry.unregister("cfar", "ca")  # built-in comes back
    assert registry.source_of("cfar", "ca") == "builtin"


def test_plugin_hot_reload_replaces_registration(tmp_path, clean_registry):
    f = tmp_path / "myplug.py"
    write(f, """
        from radarbench.registry import register
        @register("cfar", "reload_test", description="version 1")
        def c(power, ctx):
            return power > 1e30          # detects nothing
        @register("detections", "old_filter")
        def d(dets, ctx):
            return dets
    """)
    assert registry.load_plugin(f) == [("cfar", "reload_test"), ("detections", "old_filter")]
    pw = np.ones((4, 4))
    assert not registry.get("cfar", "reload_test")(pw, None).any()
    write(f, """
        from radarbench.registry import register
        @register("cfar", "reload_test", description="version 2")
        def c(power, ctx):
            return power > 0             # detects everything
    """)
    assert registry.load_plugin(f) == [("cfar", "reload_test")]
    assert registry.get("cfar", "reload_test")(pw, None).all()
    assert dict(registry.available("cfar"))["reload_test"] == "version 2"
    assert "old_filter" not in dict(registry.available("detections"))  # dropped by the new version


def test_broken_plugin_raises_and_keeps_last_good_version(tmp_path, clean_registry):
    f = write(tmp_path / "p.py", """
        from radarbench.registry import register
        register("cfar", "keep_me", lambda p, c: p > 0)
    """)
    registry.load_plugin(f)
    write(f, "from radarbench.registry import register\nregister('cfar', 'keep_me', lambda p, c: p)\n1/0\n")
    with pytest.raises(registry.PluginError, match="ZeroDivisionError"):
        registry.load_plugin(f)
    assert registry.get("cfar", "keep_me")(np.ones(2), None).dtype == bool  # old version still there
    with pytest.raises(registry.PluginError, match="not found"):
        registry.load_plugin(tmp_path / "missing.py")


# ---------------------------------------------------------------- pipeline


def test_callable_stages_reproduce_builtins_exactly():
    sc = SCENARIOS["street_77ghz"]
    _, raw, _ = next(sc.frames())
    ref = orad.RadarPipeline(sc.waveform).process(raw)
    s = orad.PipelineSettings(clutter=registry.get("clutter", "notch"), cfar_method=registry.get("cfar", "ca"),
                              angle_method=registry.get("angle", "bartlett"), detection_filter="none")
    res = orad.RadarPipeline(sc.waveform, s).process(raw)
    assert repr(res.detections) == repr(ref.detections)
    assert np.array_equal(res.threshold, ref.threshold)


def test_static_clutter_flag_still_maps_to_none():
    assert orad.PipelineSettings(static_clutter_removal=False).clutter_stage == "none"
    assert orad.PipelineSettings(static_clutter_removal=False, clutter="mti1").clutter_stage == "mti1"


def test_mask_only_cfar_and_scalar_angle_on_cw():
    """CW: one range bin; a plugin CFAR returning a bare mask and an angle stage returning az only."""
    sc = SCENARIOS["traffic_cw_24ghz"]
    seen = {}

    def cfar(power, ctx):
        seen["shape"], seen["train"] = power.shape, ctx.train
        return registry.get("cfar", "ca")(power, ctx).mask

    s = orad.PipelineSettings(cfar_method=cfar, angle_method=lambda x, ctx: 0.0)
    run = run_chain(sc, s, max_frames=2)
    assert seen["shape"][1] == 1 and seen["train"][1] == 0
    assert np.isnan(run.frames[0].threshold).all()
    assert run.summary["pd"] == 1.0 and math.isnan(run.summary["range_rmse"])
    # Doppler alone still pins speed to a small fraction of the 0.06 m/s bin
    assert run.summary["velocity_rmse"] < 0.25 * run.summary["velocity_bin"]


def test_mimo_with_custom_stages():
    sc = SCENARIOS["mimo_77ghz"]
    calls = {"clutter": 0}

    def my_clutter(cube, ctx):
        calls["clutter"] += 1
        calls["n_rx"] = cube.shape[0]
        return registry.get("clutter", "mti1")(cube, ctx)

    run = run_chain(sc, orad.PipelineSettings(clutter=my_clutter, angle_method="music"), max_frames=3)
    assert calls["n_rx"] == 12  # the clutter stage sees the virtual channels (3 TX x 4 RX)
    assert run.summary["pd"] == 1.0
    assert run.summary["angle_rmse"] < 1.0  # degrees, with the 12-element virtual array


def test_mti_shortens_pulses_but_keeps_velocity_axis():
    """A 3-pulse canceller drops 2 pulses; Doppler bins must still line up with truth.

    MTI is a linear filter along slow time: at a given Doppler it scales a target
    and the noise by the same gain, so a strong slow target survives even deep in
    the notch (the pedestrian's radial speed is only ~0.9 m/s).
    """
    sc = SCENARIOS["street_77ghz"]
    run = run_chain(sc, "clutter=mti2", max_frames=3)
    assert run.frames[0].power.shape[0] == sc.waveform.n_pulses
    assert run.summary["pd"] == 1.0
    assert run.summary["velocity_rmse"] < 0.25 * run.summary["velocity_bin"]


@pytest.mark.parametrize("name", ["street_77ghz", "traffic_cw_24ghz", "mimo_77ghz"])
def test_no_nan_threshold_for_any_builtin_clutter(name, fast_alpha_os):
    """A wide MTI notch must not leave cells with zero training cells (undefined threshold)."""
    cfars = ["ca", "os"]
    for cl in ("none", "notch", "mti1", "mti2"):
        for cf in cfars:
            run = run_chain(SCENARIOS[name], f"clutter={cl},cfar={cf}", max_frames=1, warmup=False)
            assert np.isfinite(run.frames[0].threshold).all(), (cl, cf)


def test_slow_strong_target_survives_mti2():
    sc = SCENARIOS["slow_walkers_77ghz"].with_(
        targets=[orad.Target(12, 0.6, 5, rcs=1.0, label="slow walker"),
                 orad.Target(20, 0.0, 0, rcs=100, label="wall")], n_frames=3)
    s = run_chain(sc, "clutter=mti2").summary
    assert s["pd"] == 1.0 and s["velocity_rmse"] < 0.25 * s["velocity_bin"]


def test_bad_clutter_stage_shape_is_explained():
    sc = SCENARIOS["street_77ghz"]
    _, raw, _ = next(sc.frames())
    pipe = orad.RadarPipeline(sc.waveform, orad.PipelineSettings(clutter=lambda cube, ctx: cube[:, :, :10]))
    with pytest.raises(ValueError, match="n_fast"):
        pipe.process(raw)


def test_filter_forgetting_return_is_explained():
    sc = SCENARIOS["street_77ghz"]
    _, raw, _ = next(sc.frames())

    def forgot(dets, ctx):
        dets = dets[:1]  # ... but no return statement

    with pytest.raises(ValueError, match="forget `return`"):
        orad.RadarPipeline(sc.waveform, orad.PipelineSettings(detection_filter=forgot)).process(raw)


def test_detection_filter_runs_last():
    sc = SCENARIOS["street_77ghz"]
    strongest = lambda dets, ctx: sorted(dets, key=lambda d: -d.snr_db)[:1]
    run = run_chain(sc, orad.PipelineSettings(detection_filter=strongest), max_frames=2)
    assert all(s.n_detections == 1 for s in run.scores)


# ---------------------------------------------------------------- bench


def test_easy_scenario_velocity_and_range_accuracy():
    run = run_chain(SCENARIOS["street_77ghz"])
    s = run.summary
    assert isinstance(run, ChainRun) and s["n_frames"] == SCENARIOS["street_77ghz"].n_frames
    assert s["pd"] == 1.0 and s["false_per_frame"] == 0.0
    # sub-bin interpolation: errors far below one bin (0.30 m/s, 0.125 m)
    assert s["velocity_rmse"] < 0.2 * s["velocity_bin"]
    assert s["range_rmse"] < 0.2 * s["range_bin"]
    assert s["angle_rmse"] < 1.0
    for key in ("pd", "pd_per_target", "false_per_frame", "range_rmse", "velocity_rmse", "angle_rmse",
                "mean_ms", "n_frames"):
        assert key in s


def test_sloppy_cfar_plugin_scores_more_false_alarms(tmp_path, clean_registry):
    """A fixed 'x times the mean' threshold ignores noise statistics: false alarms galore."""
    f = write(tmp_path / "sloppy.py", """
        from radarbench.registry import register
        import numpy as np
        @register("cfar", "sloppy", description="threshold = 2 x median power")
        def sloppy(power, ctx):
            return power > 2 * np.median(power)
    """)
    registry.load_plugin(f)
    c = compare(SCENARIOS["street_77ghz"], "cfar=ca", "cfar=sloppy", max_frames=4)
    assert c["b"]["false_per_frame"] > 10 * max(c["a"]["false_per_frame"], 0.1)
    assert c["a"]["pd"] == 1.0 and c["b"]["pd"] == 1.0  # loud targets are found either way
    assert "velocity RMSE" in c["table"] and "false alarms" in c["table"]
    ra, rb = c["runs"]
    assert ra.times == rb.times  # both chains saw the same dwells


def test_compare_same_chain_gives_same_numbers():
    c = compare(SCENARIOS["weak_target_77ghz"], None, orad.PipelineSettings(), max_frames=6)
    for k in ("pd", "false_per_frame", "range_rmse", "velocity_rmse", "angle_rmse"):
        assert c["a"][k] == c["b"][k] or (math.isnan(c["a"][k]) and math.isnan(c["b"][k]))


def test_no_clutter_filter_lets_parked_car_through():
    sc = SCENARIOS["street_77ghz"].with_(score_labels=["parked car", "car"], n_frames=4)
    c = compare(sc, "clutter=notch", "clutter=none")
    assert c["a"]["pd_per_target"]["parked car"] == 0.0  # the zero-velocity notch deletes it
    assert c["b"]["pd_per_target"]["parked car"] == 1.0
    assert c["a"]["pd_per_target"]["car"] == c["b"]["pd_per_target"]["car"] == 1.0
    # unscored by default: a detection on the parked car is a real object, not a false alarm
    plain = run_chain(SCENARIOS["street_77ghz"], "clutter=none", max_frames=4)
    assert plain.summary["unscored_hits_per_frame"] >= 1.0 and plain.summary["false_per_frame"] == 0.0


def test_weak_target_is_near_detection_limit():
    s = run_chain(SCENARIOS["weak_target_77ghz"]).summary
    assert 0.3 <= s["pd"] <= 0.9
    lower_pfa = run_chain(SCENARIOS["weak_target_77ghz"], "pfa=1e-3").summary
    assert lower_pfa["pd"] > s["pd"]  # a lower threshold finds more of the faint targets


def test_file_source_and_one_shot_generator():
    sc = SCENARIOS["street_77ghz"]
    raws = [raw for _, raw, _ in sc.frames(3)]
    sim = run_chain(sc, max_frames=3)
    fs = FileSource(raws, sc.waveform, name="rec")
    run = run_chain(fs)
    assert run.truth == [None] * 3 and run.summary["has_truth"] is False
    assert [s.n_detections for s in run.scores] == [s.n_detections for s in sim.scores]
    gen = FileSource((r for r in raws), sc.waveform)
    assert compare(gen, None, "cfar=ca")["a"]["n_frames"] == 3  # one pass for both chains
    with pytest.raises(RuntimeError, match="one-shot"):
        run_chain(gen)


def test_file_source_factory_replays():
    sc = SCENARIOS["street_77ghz"]
    raws = [raw for _, raw, _ in sc.frames(2)]
    fs = FileSource(lambda: (r for r in raws), sc.waveform)
    assert run_chain(fs).summary["n_frames"] == run_chain(fs).summary["n_frames"] == 2


def test_warmup_keeps_one_off_setup_out_of_timing():
    """A stage that does 0.3 s of set-up on its first call (like OS-CFAR's cached
    threshold table) must not make the chain look slow, nor depend on run order."""
    state = {"first": True}

    def cached_cfar(power, ctx):
        if state["first"]:
            import time
            time.sleep(0.3)
            state["first"] = False
        return registry.get("cfar", "ca")(power, ctx)

    sc = SCENARIOS["street_77ghz"]
    first = run_chain(sc, orad.PipelineSettings(cfar_method=cached_cfar), max_frames=3).summary["mean_ms"]
    second = run_chain(sc, orad.PipelineSettings(cfar_method=cached_cfar), max_frames=3).summary["mean_ms"]
    # If the 0.3 s set-up leaked into the timing it would add 300 ms / 3 frames = 100 ms to the mean.
    # Allow half of that for ordinary run-to-run noise on shared CI machines (a 2x ratio was too tight).
    assert first - second < 50 and first < 200


def test_matching_is_optimal_assignment():
    """C4: one-to-one matching maximises the number of explained targets, then
    minimises total distance (Hungarian), instead of greedy truth order."""
    from types import SimpleNamespace
    from radarbench.bench import score_frame
    det = lambda v: orad.Detection(10.0, v, 0.0, 20.0, 1.0, 0, 0)
    truth = [orad.Target(10.0, 1.0, label="A"), orad.Target(10.0, 1.4, label="B")]
    sc = score_frame(SimpleNamespace(detections=[det(1.35), det(1.9)]), truth, truth, 1.0, 0.6)
    # Greedy in truth order: A takes 1.35, B takes 1.9 (fine). Nearest-first: B takes 1.35
    # (0.05 away), and A is left with nothing (1.9 is 0.9 > 0.6 away) -> one target lost
    # although a valid detection exists for each. Optimal assignment explains both.
    assert sc.errors["A"].matched and sc.errors["A"].velocity_error == pytest.approx(0.35)
    assert sc.errors["B"].matched and sc.errors["B"].velocity_error == pytest.approx(0.5)
    assert sc.n_false == 0
    # With only one detection, the closer target (B) gets it.
    sc1 = score_frame(SimpleNamespace(detections=[det(1.35)]), truth, truth, 1.0, 0.6)
    assert sc1.errors["B"].matched and not sc1.errors["A"].matched


def test_pure_python_assignment_matches_scipy():
    from radarbench.bench import _hungarian
    sp = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(7)
    for _ in range(200):
        n, m = rng.integers(1, 8, 2)
        c = rng.random((n, m))
        r, cc = sp.linear_sum_assignment(c)
        pairs = _hungarian(c)
        assert len(pairs) == min(n, m)
        assert sum(c[a, b] for a, b in pairs) == pytest.approx(c[r, cc].sum(), abs=1e-12)


def test_progress_and_stop():
    calls = []
    run = run_chain(SCENARIOS["street_77ghz"], progress=lambda *a: calls.append(a),
                    stop=lambda: len(calls) >= 2)
    assert run.stopped and run.summary["n_frames"] == 2 and len(run.frames) == 2
    i, n, fr, score, truth = calls[0]
    assert (i, n) == (0, 12) and fr.rd_cube is not None and len(truth) == 3
    assert run.frames[0].rd_cube is None  # "light" storage drops the complex cube


def test_tolerances_scale_with_waveform():
    r77, v77 = tolerances(SCENARIOS["street_77ghz"].waveform)
    rm, vm = tolerances(SCENARIOS["marine_3ghz"].waveform)
    # FMCW: 256 samples at 10 MHz use 25.6 us of the 40 us, 1.2 GHz chirp -> 768 MHz -> 0.195 m bins
    assert r77 == pytest.approx(3 * 0.1952, rel=0.01) and rm == pytest.approx(3 * 29.98, rel=0.01)
    assert vm / v77 == pytest.approx(3.84 / 0.304, rel=0.02)
    rc, _ = tolerances(SCENARIOS["traffic_cw_24ghz"].waveform)
    assert math.isnan(rc)


def test_parse_chain_spec():
    s = parse_chain_spec("cfar=os, angle=mvdr, pfa=1e-5, cfar_guard=1x3, clutter=none, max_detections=none")
    assert (s.cfar_method, s.angle_method, s.pfa, s.cfar_guard, s.clutter, s.max_detections) == \
        ("os", "mvdr", 1e-5, (1, 3), "none", None)
    with pytest.raises(ValueError, match="unknown setting"):
        parse_chain_spec("cfra=os")


def test_scenario_validation_and_presets():
    sc = SCENARIOS["street_77ghz"]
    with pytest.raises(ValueError, match="unique"):
        sc.with_(targets=[orad.Target(10, 1, label="a"), orad.Target(12, 1, label="a")])
    assert SCENARIOS["street_77ghz"] is not SCENARIOS["street_77ghz"]  # fresh copies
    for name in ("street_77ghz", "crowded_street_77ghz", "mimo_77ghz", "marine_3ghz", "traffic_cw_24ghz",
                 "weak_target_77ghz"):
        s = SCENARIOS[name]
        assert isinstance(s, Scenario) and s.description and s.n_frames >= 1


@pytest.mark.parametrize("name", [n for n in SCENARIOS if n != "weak_target_77ghz"])
def test_every_scenario_detects_its_movers(name):
    run = run_chain(SCENARIOS[name], max_frames=2)
    assert run.summary["pd"] >= 0.8
    assert run.summary["velocity_rmse"] < 0.25 * run.summary["velocity_bin"]


def test_fast_cw_os_cfar_matches_reference(fast_alpha_os):
    """The vectorised single-range-bin OS-CFAR must equal the general 2-D one."""
    from radarbench.cfar import os_cfar_2d
    sc = SCENARIOS["traffic_cw_24ghz"]
    _, raw, _ = next(sc.frames())
    pipe = orad.RadarPipeline(sc.waveform, orad.PipelineSettings(cfar_method="os"))
    fr = pipe.process(raw)
    ex = np.repeat(pipe._notch[:, None], 1, axis=1)
    for e in (ex, None):
        fast = registry._os_doppler_only(fr.power, 2, 8, 1e-6, 0.75, sc.waveform.n_rx, e)
        with np.errstate(invalid="ignore"):
            ref = os_cfar_2d(fr.power, (2, 0), (8, 0), 1e-6, 0.75, sc.waveform.n_rx, exclude=e)
        ok = np.isfinite(ref.threshold)
        assert np.array_equal(fast.mask, ref.mask)
        assert np.allclose(fast.threshold[ok], ref.threshold[ok])


def test_run_chain_tracks_and_scores_a_cartesian_car():
    """One car at ~30 m (77 GHz), 20 frames, IMM tracker. Pd = 1, so the track is
    confirmed after confirm_hits detections: time to confirm = (confirm_hits - 1) x
    frame period. The scenario's CartesianTarget is handed to the scorer, so the 2-D
    velocity error is measured too (not only the radial, Doppler part)."""
    radar = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                      sample_rate=10e6, n_samples=128, n_chirps=64, n_rx=8)
    car = orad.CartesianTarget(x=-10, y=30, vx=6, vy=-1, rcs=10, label="car")
    hw = orad.RadarHardware(tx_power_w=0.016, tx_gain_db=10, rx_gain_db=10, noise_figure_db=14, system_loss_db=3)
    sc = Scenario("one_car", "one car", radar, [car], hw, n_frames=20, frame_period=0.1, seed=3)
    kw = dict(tracker="radarbench", sigma_a=2.0, range_std=0.15, angle_std_deg=1.0, velocity_std=0.1, motion="imm",
              confirm_hits=3, scorer={"max_distance": 2.0})   # pinned: RadarBench's IMM tracker
    run = run_chain(sc, track=kw)
    assert run.summary["pd"] == 1.0
    t = run.summary["tracking"]
    assert "per_track" not in t and "per_track" in run.track_summary
    assert t["id_switches"] == 0 and t["n_false_tracks"] == 0
    assert t["time_to_confirm"]["car"] == pytest.approx((3 - 1) * 0.1)
    assert t["radial_velocity_rmse"] < radar.velocity_resolution  # velocity vs truth, Doppler part
    assert math.isfinite(t["velocity_rmse_2d"]) and t["velocity_rmse_2d"] < 1.5  # full 2-D velocity
    assert len(run.tracks) == 20
    table = compare(sc, None, "cfar=os", track=kw)["table"]
    assert "ID switches" in table and "track 2-D velocity RMSE" in table


def test_tracking_off_by_default_and_polar_scenarios_track():
    run = run_chain(SCENARIOS["street_77ghz"], max_frames=4)
    assert "tracking" not in run.summary and run.track_summary is None
    run = run_chain(SCENARIOS["street_77ghz"], max_frames=6, track=True)
    assert "ospa" in run.summary["tracking"]
    with pytest.raises(TypeError):
        run_chain(SCENARIOS["street_77ghz"], max_frames=1, track="yes")


def test_metrics_reexports_track_scoring():
    from radarbench import metrics, tracking
    assert metrics.TrackScorer is tracking.TrackScorer and metrics.ospa is tracking.ospa
    assert metrics.gospa is tracking.gospa and metrics.score_tracks is tracking.score_tracks
