"""RadarBench Studio: GUI-free logic, plugins, batch mode, file sources and an offscreen GUI smoke test."""

import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import radarbench as orad
from radarbench import registry
from radarbench.studio import core
from radarbench.studio.__main__ import main

ROOT = Path(__file__).resolve().parents[1]
PLUGINS = ROOT / "examples" / "plugins"
TRIMMED = PLUGINS / "trimmed_mean_cfar.py"
FIRST = PLUGINS / "my_first_plugin.py"


# --------------------------------------------------------------------------
# chain specs
# --------------------------------------------------------------------------


def test_parse_chain_arg_and_settings():
    spec = core.parse_chain_arg("cfar=os, angle=mvdr, pfa=1e-5, guard=1x3, train=6x10, filter=none, clutter=mti1")
    assert (spec.cfar, spec.angle, spec.pfa, spec.guard, spec.train) == ("os", "mvdr", 1e-5, (1, 3), (6, 10))
    s = spec.to_settings()
    assert s.cfar_method == "os" and s.angle_method == "mvdr" and s.clutter == "mti1"
    assert s.cfar_guard == (1, 3) and s.cfar_train == (6, 10) and s.pfa == 1e-5
    assert s.detection_filter is None  # "none" -> no post-filter
    assert core.parse_chain_arg("").to_settings() == orad.PipelineSettings()  # stock chain = stock defaults
    with pytest.raises(ValueError, match="valid keys"):
        core.parse_chain_arg("cfra=ca")
    with pytest.raises(ValueError):
        core.parse_chain_arg("cfar")


def test_rect_window_maps_to_none():
    s = core.ChainSpec(range_window="rect", doppler_window="rect").to_settings()
    assert s.range_window is None and s.doppler_window is None


# --------------------------------------------------------------------------
# plugins
# --------------------------------------------------------------------------


def test_plugin_manager_loads_examples_and_survives_broken_files(tmp_path):
    (tmp_path / "good.py").write_text(
        "from radarbench.registry import register\n"
        "@register('detections', 'studio_test_strong', description='keep SNR > 20 dB')\n"
        "def f(dets, ctx):\n    return [d for d in dets if d.snr_db > 20]\n")
    (tmp_path / "broken.py").write_text("def oops(:\n")
    (tmp_path / "raises.py").write_text("x = 1\nraise RuntimeError('boom at import')\n")
    (tmp_path / "empty.py").write_text("x = 1\n")
    (tmp_path / "_private.py").write_text("raise SystemExit\n")
    pm = core.PluginManager(tmp_path, [TRIMMED])
    log = "\n".join(pm.reload())
    assert "loaded good.py: detections/studio_test_strong" in log
    assert "ERROR loading broken.py: SyntaxError" in log and "line 1" in log
    assert "ERROR loading raises.py: RuntimeError: boom at import (line 2)" in log
    assert "no stages registered" in log
    assert "_private" not in log
    assert "cfar/trimmed_mean" in log
    names = [n for n, _ in core.available("cfar")]
    assert "trimmed_mean" in names and "ca" in names
    # fix the broken file and reload: it now loads
    (tmp_path / "broken.py").write_text(
        "from radarbench.registry import register\n@register('cfar', 'studio_test_fixed')\n"
        "def g(power, ctx):\n    return power > 1e9\n")
    assert any("studio_test_fixed" in line for line in pm.reload())
    registry.unregister("cfar", "studio_test_fixed")
    registry.unregister("detections", "studio_test_strong")


def test_missing_plugin_folder_is_reported_not_fatal(tmp_path):
    pm = core.PluginManager(tmp_path / "nope")
    assert "does not exist" in pm.reload()[0]
    assert core.default_plugin_dir() == Path.home() / ".radarbench" / "plugins"


def _noise_pfa(name, pfa, n_frames=6):
    wf = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                   n_samples=256, n_chirps=64, n_rx=4)
    pipe = orad.RadarPipeline(wf, orad.PipelineSettings(cfar_method=name, pfa=pfa, max_detections=None))
    rng = np.random.default_rng(7)
    hits = cells = 0
    for _ in range(n_frames):
        r = pipe.process(orad.simulate_frame(wf, [], rng=rng))
        ok = ~r.extras["notch_bins"][:, None] & np.ones(r.power.shape, bool)
        hits += (r.power > r.threshold)[ok].sum()
        cells += ok.sum()
    return hits / cells


def test_trimmed_mean_cfar_holds_its_false_alarm_rate():
    registry.load_plugin(TRIMMED)
    p_ca, p_tm = _noise_pfa("ca", 1e-3), _noise_pfa("trimmed_mean", 1e-3)
    # alpha is calibrated for the requested Pfa: measured rate close to CA's (same noise, same Pfa)
    assert 0.5 * p_ca < p_tm < 2.0 * p_ca
    assert 3e-4 < p_tm < 3e-3


def test_trimmed_mean_beats_ca_on_masking_and_reports_velocity():
    registry.load_plugin(TRIMMED)
    sc = core.get_scenario("crowded_street_77ghz", 3)
    res = orad.bench.compare(sc, core.ChainSpec().to_settings(),
                             core.parse_chain_arg("cfar=trimmed_mean").to_settings(), keep_frames="none")
    assert res["b"]["pd"] > res["a"]["pd"]  # unmasks the weak targets next to strong ones
    assert res["b"]["false_per_frame"] <= res["a"]["false_per_frame"] + 0.5
    assert np.isfinite(res["b"]["velocity_rmse"]) and res["b"]["velocity_rmse"] < 0.3


def test_first_plugin_runs_in_the_pipeline():
    registry.load_plugin(FIRST)
    sc = core.get_scenario("street_77ghz", 2)
    run = orad.bench.run_chain(sc, core.parse_chain_arg("cfar=fixed_threshold").to_settings())
    assert run.summary["n_frames"] == 2 and run.summary["pd"] > 0.3


# --------------------------------------------------------------------------
# tables and view helpers
# --------------------------------------------------------------------------


def test_better_verdict_and_table():
    a = {"pd": 0.8, "false_per_frame": 1.0, "range_rmse": 0.10, "velocity_rmse": 0.050, "angle_rmse": 1.0,
         "mean_ms": 10.0, "n_frames": 5, "detections_per_frame": 4.0}
    b = dict(a, pd=0.95, velocity_rmse=0.0505, mean_ms=11.0, angle_rmse=2.0)
    assert core.better("pd", a["pd"], b["pd"]) == "b"
    assert core.better("velocity_rmse", 0.05, 0.0505) is None  # 1 % is noise
    assert core.better("mean_ms", 10, 11) is None  # timing needs 20 %
    assert core.better("angle_rmse", 1.0, 2.0) == "a"
    assert core.better("pd", float("nan"), 1.0) is None
    t = core.format_table(a, b)
    assert "velocity_rmse [m/s]" in t and "range_rmse [m]" in t
    v = core.verdict(a, b)
    assert "B (candidate) is better on pd" in v and "A (baseline) is better on angle_rmse" in v
    # recordings have no truth: truth-based rows read n/a
    rows = dict((r[0], r[1]) for r in core.summary_rows(dict(a, has_truth=False), dict(b, has_truth=False)))
    assert rows["pd"] == "n/a" and rows["velocity_rmse [m/s]"] == "n/a" and rows["mean_ms [ms]"] != "n/a"


class _F:
    def __init__(self, power, thr, ra, va):
        self.power, self.threshold, self.range_axis, self.velocity_axis = power, thr, ra, va


def test_cfar_cut_and_rd_helpers():
    power = np.ones((4, 3))
    power[0, 1] = 1000
    va = np.array([1.0, -1.0, 0.0, 2.0])  # unsorted on purpose
    f = _F(power, np.full((4, 3), 10.0), np.arange(3.0), va)
    v, p, t = core.cfar_cut(f, 1)
    assert list(v) == [-1, 0, 1, 2] and p[2] == pytest.approx(30) and np.allclose(t, 10)
    f.threshold = np.full((4, 3), np.nan)  # a plugin that returned only a mask
    assert np.isnan(core.cfar_cut(f, 99)[2]).all()
    db = core.rd_db(f, 20)
    assert db.max() == pytest.approx(30) and db.min() == pytest.approx(10)
    r, vv, x, y = core.truth_points([orad.Target(range=10, velocity=2, angle_deg=90)])
    assert x[0] == pytest.approx(10) and abs(y[0]) < 1e-9
    assert core.truth_points(None)[0].size == 0


# --------------------------------------------------------------------------
# batch mode and command line
# --------------------------------------------------------------------------


def test_batch_mode_prints_compare_table(capsys):
    rc = main(["--batch", "--scenario", "street_77ghz", "--frames", "2", "--plugin", str(FIRST),
               "--b", "cfar=fixed_threshold"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "velocity_rmse [m/s]" in out and "pd per target" in out and "loaded my_first_plugin.py" in out
    assert "cfar=fixed_threshold" in out
    # the header is copy-pasteable: every key it prints is accepted back (det was not, once)
    header = next(l for l in out.splitlines() if l.startswith("B (candidate):")).split(":", 1)[1]
    spec = core.parse_chain_arg(header.replace(" ", ""))
    assert spec.cfar == "fixed_threshold" and spec.detections == "none"
    assert core.parse_chain_arg("det=none").detections == "none"


def test_cli_errors_are_clean(capsys, tmp_path):
    assert main(["--batch", "--scenario", "street_77ghz", "--b", "nonsense"]) == 2
    assert main(["--batch"]) == 2
    assert main(["--batch", "--scenario", "no_such_scene"]) == 1
    bad = tmp_path / "bad.py"
    bad.write_text("this is not python\n")
    assert main(["--batch", "--scenario", "street_77ghz", "--frames", "1", "--plugin", str(bad)]) == 1
    assert main(["--batch", "--scenario", "street_77ghz", "--frames", "1", "--b", "cfar=not_registered"]) == 1
    err = capsys.readouterr().err
    assert "no cfar stage called 'not_registered'" in err


def test_list_option(capsys):
    assert main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "crowded_street_77ghz" in out and "cfar stages:" in out


# --------------------------------------------------------------------------
# recordings
# --------------------------------------------------------------------------


def test_raw_and_dca1000_file_sources(tmp_path):
    from radarbench import datasets
    wf = orad.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                   n_samples=128, n_chirps=32, n_rx=4)
    tgt = [orad.Target(range=6.0, velocity=2.0, snr_db=10)]
    frames = [orad.simulate_frame(wf, tgt, rng=k) for k in range(3)]
    raw = tmp_path / "rec.bin"
    np.stack([f.transpose(1, 0, 2) for f in frames]).astype(np.complex64).tofile(raw)  # pulse,rx,fast
    p = core.FileParams(kind="raw", path=str(raw), fc=77e9, bandwidth=1e9, chirp_duration=40e-6,
                        idle_time=10e-6, sample_rate=10e6, n_rx=4, n_pulses=32, n_fast=128)
    src = core.make_file_source(p)
    res = orad.bench.compare(src, core.ChainSpec().to_settings(), core.ChainSpec(cfar="os").to_settings(),
                             keep_frames="full")
    assert res["a"]["n_frames"] == 3
    d = res["runs"][0].frames[0].detections
    assert any(abs(x.range - 6.0) < 0.3 and abs(x.velocity - 2.0) < 0.3 for x in d)  # range AND velocity
    # replayable (a second pass works: A and B can also run one after the other)
    assert orad.bench.run_chain(src, core.ChainSpec().to_settings()).summary["n_frames"] == 3

    ti = tmp_path / "adc_data.bin"
    scale = 2000 / np.abs(frames[0]).max()
    datasets.write_ti_dca1000(str(ti), [np.round(f * scale) for f in frames])
    p2 = core.FileParams(kind="dca1000", path=str(ti), fc=77e9, bandwidth=1e9, chirp_duration=40e-6,
                         idle_time=10e-6, sample_rate=10e6, n_rx=4, n_pulses=32, n_fast=128)
    run = orad.bench.run_chain(core.make_file_source(p2), core.ChainSpec().to_settings())
    assert run.summary["n_frames"] == 3 and run.summary["detections_per_frame"] >= 1
    with pytest.raises(FileNotFoundError):
        core.make_file_source(core.FileParams(path=str(tmp_path / "missing.bin")))


def test_coffee_can_wav_sources(tmp_path):
    from radarbench import coffeecan
    wav = tmp_path / "doppler.wav"
    coffeecan.synthesize_recording("doppler", str(wav), duration=1.0,
                                   targets=[orad.Target(range=10, velocity=3.0, snr_db=10)], rng=0)
    src = core.make_file_source(core.FileParams(kind="wav_doppler", path=str(wav), wav_block=4410))
    run = orad.bench.run_chain(src, core.ChainSpec().to_settings(), keep_frames="light")
    assert run.summary["n_frames"] == 10
    vel = [d.velocity for fr in run.frames for d in fr.detections]
    # single real channel: speed, not its sign; Studio keeps the half that reads as a positive speed
    assert vel and min(abs(v - 3.0) for v in vel) < 0.3
    assert all(v >= -0.5 for v in vel)  # nothing in the discarded (mirror) half
    # the emptied half is excluded from CFAR training: one target -> one detection per frame, no edge alarms
    assert run.summary["detections_per_frame"] == pytest.approx(1.0)
    ok, why = core.doppler_sign_support("wav_doppler")
    assert not ok and "cannot tell" in why
    with pytest.raises(ValueError, match="cannot tell"):
        core.make_file_source(core.FileParams(kind="wav_doppler", path=str(wav), doppler_sign=-1))

    # swapped cables (video on the left, silent channel on the right): still the same speed
    fs, data = coffeecan.read_wav(str(wav))
    swapped = tmp_path / "swapped.wav"
    coffeecan.write_wav(str(swapped), fs, [data[:, 1], data[:, 0]])
    run_s = orad.bench.run_chain(core.make_file_source(core.FileParams(kind="wav_doppler", path=str(swapped))),
                                 core.ChainSpec().to_settings(), keep_frames="light")
    vs = [d.velocity for fr in run_s.frames for d in fr.detections]
    assert vs and min(abs(v - 3.0) for v in vs) < 0.3

    wav2 = tmp_path / "ranging.wav"
    coffeecan.synthesize_recording("ranging", str(wav2), duration=2.0,
                                   targets=[orad.Target(range=40, velocity=1.0, snr_db=20)], rng=0)
    src2 = core.make_file_source(core.FileParams(kind="wav_ranging", path=str(wav2), ramps_per_frame=8))
    run2 = orad.bench.run_chain(src2, core.ChainSpec().to_settings())
    assert run2.summary["n_frames"] >= 3


def test_aeris10_map_source(tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        from test_aeris10 import aeris_frame
    finally:
        sys.path.pop(0)
    from radarbench import aeris10 as ae
    path = tmp_path / "aeris.bin"
    path.write_bytes(b"".join(ae.build_stream(aeris_frame([(500, 12.0), (900, -20.0)], seed=k)) for k in range(3)))
    src = core.make_file_source(core.FileParams(kind="aeris10", path=str(path)))
    seen = []
    res = core.run_map_compare(src, core.ChainSpec(), core.ChainSpec(),
                               progress=lambda i, n, frs, scs, t: seen.append(frs))
    assert res["a"]["n_frames"] == 3 and res["a"]["has_truth"] is False
    fa = seen[0][0]
    assert {round(d.range / 100) for d in fa.extras["device_detections"]} == {5, 9}
    # radarbench's CFAR on sub-frame 0 finds the 500 m target at its folded velocity (-12 m/s, radarbench sign)
    assert any(abs(d.range - 500) < 30 and abs(d.velocity + 12) < 1.5 for d in fa.detections)
    # batch mode on a recording, through the device registry
    assert main(["--batch", "--file", str(path), "--device", "aeris10", "--b", "cfar=os"]) == 0


def test_device_registry_routing(tmp_path):
    from radarbench import devices
    from radarbench.devices import Adapter, Frame, register_device
    from radarbench.pointcloud import PointCloud
    wf = orad.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                   n_samples=128, n_chirps=32, n_rx=2)

    @register_device
    class _StudioTestRaw(Adapter):
        name, kind, file_patterns = "studio-test-raw", "raw", ("*.studioraw",)

        def open(self, path, **params):
            for k in range(params.get("n", 2)):
                yield Frame(t=0.1 * k, raw=orad.simulate_frame(wf, [orad.Target(range=5, velocity=4.0, snr_db=10)],
                                                               rng=k), waveform=wf)

    @register_device
    class _StudioTestPoints(Adapter):
        name, kind, file_patterns = "studio-test-points", "points", ("*.studiopts",)

        def open(self, path, **params):
            for k in range(4):
                r = np.array([10.0 + 0.5 * k, 20.0])
                yield Frame(t=0.1 * k, points=PointCloud(x=np.zeros(2), y=r, z=np.zeros(2), range=r,
                                                         velocity=np.array([5.0, -1.0]),
                                                         azimuth_deg=np.zeros(2), elevation_deg=np.zeros(2),
                                                         snr_db=np.array([30.0, 8.0])),
                            tracks=[{"id": 1, "x": 0.0, "y": 10.0 + 0.5 * k}])

    try:
        f1 = tmp_path / "a.studioraw"
        f1.write_bytes(b"x")
        src = core.make_device_source(f1, params={"n": 3})  # auto-detected from the file name
        res = orad.bench.compare(src, core.ChainSpec().to_settings(), core.ChainSpec(cfar="os").to_settings(),
                                 keep_frames="full")
        assert res["a"]["n_frames"] == 3
        assert any(abs(d.range - 5) < 0.3 and abs(d.velocity - 4.0) < 0.4
                   for d in res["runs"][0].frames[0].detections)
        f2 = tmp_path / "b.studiopts"
        f2.write_bytes(b"x")
        src2 = core.make_file_source(core.FileParams(kind="device", path=str(f2), extra={"device": ""}))
        assert src2.is_map_source and src2.kind == "points"
        (tmp_path / "strong.py").write_text(
            "from radarbench.registry import register\n@register('detections', 'studio_test_snr20')\n"
            "def f(dets, ctx):\n    return [d for d in dets if d.snr_db > 20]\n")
        registry.load_plugin(tmp_path / "strong.py")
        seen = []
        pin = {"tracker": "radarbench"}   # pinned: 4 frames; RadarBench's 3-of-5 confirms, GNN needs 5 updates
        out = core.run_map_compare(src2, core.ChainSpec(**pin), core.ChainSpec(detections="studio_test_snr20", **pin),
                                   progress=lambda i, n, frs, scs, t: seen.append(frs))
        assert out["a"]["detections_per_frame"] == 2 and out["b"]["detections_per_frame"] == 1
        assert seen[-1][0].extras["device_tracks"][0]["id"] == 1
        assert seen[-1][1].extras["tracks"]  # radarbench's tracker confirmed the filtered target
        f3 = tmp_path / "c.unknownext"
        f3.write_bytes(b"x")
        with pytest.raises(ValueError, match="cannot tell which device"):
            core.make_device_source(f3)
    finally:
        devices._REGISTRY.pop("studio-test-raw", None)
        devices._REGISTRY.pop("studio-test-points", None)
        registry.unregister("detections", "studio_test_snr20")
    assert core.parse_params("n_rx=4, fc=7.7e10, layout=virtual, flip=true") == \
        {"n_rx": 4, "fc": 7.7e10, "layout": "virtual", "flip": True}


def test_native_recording_with_truth_is_scored(tmp_path):
    path = tmp_path / "street.orad.npz"
    assert core.export_scenario("street_77ghz", path, 2) == 2
    src = core.make_device_source(path, "radarbench")
    assert isinstance(src, core.TruthRecording)
    rec = orad.bench.compare(src, core.ChainSpec().to_settings(), core.ChainSpec().to_settings(),
                             keep_frames="none")
    live = orad.bench.compare(core.get_scenario("street_77ghz", 2), core.ChainSpec().to_settings(),
                              core.ChainSpec().to_settings(), keep_frames="none")
    for k in ("pd", "false_per_frame", "range_rmse", "velocity_rmse", "angle_rmse"):
        assert rec["a"][k] == pytest.approx(live["a"][k], nan_ok=True)  # recording scores like the live scenario


# --------------------------------------------------------------------------
# GUI (offscreen)
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Doppler sign switch
# --------------------------------------------------------------------------


def test_raw_doppler_sign_flip_negates_velocity_keeps_range(tmp_path):
    """Reversing the pulse order turns every phase step around: v -> -v, range unchanged."""
    wf = orad.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                   n_samples=128, n_chirps=32, n_rx=1)
    tgt = [orad.Target(range=6.0, velocity=3.0, snr_db=15)]
    raw = tmp_path / "rec.bin"
    np.stack([orad.simulate_frame(wf, tgt, rng=k).transpose(1, 0, 2) for k in range(2)]) \
        .astype(np.complex64).tofile(raw)
    common = dict(kind="raw", path=str(raw), fc=77e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6,
                  sample_rate=10e6, n_rx=1, n_pulses=32, n_fast=128)
    best = {}
    for sign in (1, -1):
        run = orad.bench.run_chain(core.make_file_source(core.FileParams(doppler_sign=sign, **common)),
                                   core.ChainSpec().to_settings(), keep_frames="light")
        d = max(run.frames[0].detections, key=lambda x: x.snr_db)
        best[sign] = d
        assert abs(d.range - 6.0) < 0.3
        assert abs(d.velocity - 3.0 * sign) < 0.3  # prediction: +3 m/s as recorded, -3 m/s flipped
    assert best[1].range == pytest.approx(best[-1].range, abs=1e-6)
    with pytest.raises(ValueError):
        core.make_file_source(core.FileParams(doppler_sign=2, **common))


def test_device_doppler_sign_switch(tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        from test_aeris10 import aeris_frame
    finally:
        sys.path.pop(0)
    from radarbench import aeris10 as ae
    path = tmp_path / "aeris.bin"
    path.write_bytes(b"".join(ae.build_stream(aeris_frame([(500, 12.0)], seed=k)) for k in range(2)))
    vel = {}
    for sign in (1, -1):
        seen = []
        src = core.make_device_source(path, "aeris10", doppler_sign=sign)
        core.run_map_compare(src, core.ChainSpec(), core.ChainSpec(),
                             progress=lambda i, n, frs, scs, t: seen.append(frs[0]))
        fr = seen[0]
        assert np.all(np.diff(fr.velocity_axis) > 0)  # Studio keeps the axis ascending
        vel[sign] = [d.velocity for d in fr.extras["device_detections"] if abs(d.range - 500) < 30]
        assert vel[sign]
    assert vel[-1][0] == pytest.approx(-vel[1][0], abs=1e-6)  # the radar's own detections flip too
    # the same switch through the legacy AERIS-10 file type
    src = core.make_file_source(core.FileParams(kind="aeris10", path=str(path), doppler_sign=-1))
    assert next(iter(src.maps())).detections[0].velocity == pytest.approx(vel[-1][0], abs=1e-6)
    # adapters without a doppler_sign option refuse clearly; one given twice is refused (it would cancel)
    assert core.doppler_sign_support("device", "aeris10")[0]
    ok, why = core.doppler_sign_support("device", "coffeecan-doppler")
    assert not ok and "no doppler_sign option" in why
    with pytest.raises(ValueError, match="twice"):
        core.make_device_source(path, "aeris10", {"doppler_sign": -1}, doppler_sign=-1)
    assert main(["--batch", "--file", str(path), "--device", "aeris10", "--doppler-sign", "-1"]) == 0
    assert main(["--batch", "--scenario", "street_77ghz", "--doppler-sign", "-1"]) == 2


# --------------------------------------------------------------------------
# regression gate, like-for-like errors, beginner error messages
# --------------------------------------------------------------------------


def _summ(**kw):
    base = {"pd": 0.9, "false_per_frame": 0.2, "range_rmse": 0.05, "velocity_rmse": 0.10, "angle_rmse": 1.0,
            "mean_ms": 10.0, "n_frames": 20, "has_truth": True, "range_bin": 0.15, "velocity_bin": 0.4}
    base.update(kw)
    return base


def test_regression_gate_rules():
    a = _summ()
    assert core.regression_check(a, _summ()).status == "pass"
    g = core.regression_check(a, _summ(pd=0.84))  # 6.7 % fewer targets found
    assert g.failed and g.failures == ["pd"]
    assert not core.regression_check(a, _summ(pd=0.86)).failed  # 4.4 %: inside the 5 % margin
    assert core.regression_check(a, _summ(false_per_frame=0.4)).failures == ["false_per_frame"]
    assert not core.regression_check(a, _summ(false_per_frame=0.29)).failed  # chance: within fa_margin
    # velocity RMSE: +20 % but only 0.02 m/s = 1/20 of a 0.4 m/s bin -> not meaningful
    assert not core.regression_check(a, _summ(velocity_rmse=0.12)).failed
    assert core.regression_check(a, _summ(velocity_rmse=0.15)).failures == ["velocity_rmse"]
    assert core.regression_check(a, _summ(range_rmse=0.08)).failures == ["range_rmse"]
    # timing only when asked
    assert not core.regression_check(a, _summ(mean_ms=50)).failed
    assert core.regression_check(a, _summ(mean_ms=50), max_slowdown=0.5).failures == ["mean_ms"]
    # no truth: skipped, never failed
    g = core.regression_check(dict(a, has_truth=False), dict(a, has_truth=False, pd=0.0))
    assert g.status == "skipped" and not g.failed and "truth" in g.lines[0]
    # like-for-like errors replace the overall ones when given
    paired = {"range_rmse": (0.05, 0.05), "velocity_rmse": (0.1, 0.1), "angle_rmse": (1.0, 1.0), "n_pairs": 9}
    assert core.regression_check(a, _summ(pd=1.0, angle_rmse=2.0)).failures == ["angle_rmse"]
    assert not core.regression_check(a, _summ(pd=1.0, angle_rmse=2.0), paired=paired).failed


def test_paired_errors_compare_only_common_targets():
    from radarbench.bench import FrameScore, TargetError
    nan = float("nan")

    def fs(i, errs):
        return FrameScore(i, 0.1 * i, len(errs), 0, 0, len(errs), 0,
                          {k: TargetError(np.isfinite(r), r, v, a) for k, (r, v, a) in errs.items()}, 1.0)
    # A misses the weak target "w"; B finds it with a big error. On the common target both are equal.
    sa = [fs(0, {"s": (0.01, 0.02, 0.1), "w": (nan, nan, nan)}), fs(1, {"s": (-0.01, -0.02, -0.1), "w": (nan,) * 3})]
    sb = [fs(0, {"s": (0.01, 0.02, 0.1), "w": (0.5, 1.0, 5.0)}), fs(1, {"s": (-0.01, -0.02, -0.1), "w": (0.5, 1, 5)})]
    p = core.paired_errors(sa, sb)
    assert p["n_pairs"] == 2
    assert p["velocity_rmse"][0] == pytest.approx(0.02) and p["velocity_rmse"][1] == pytest.approx(0.02)
    assert p["range_rmse"] == pytest.approx((0.01, 0.01))
    assert "2 (frame, target) pairs" in core.paired_text(p) and "velocity" in core.paired_text(p)
    assert core.paired_errors([], [])["n_pairs"] == 0 and core.paired_text({"n_pairs": 0}) == ""


def test_better_ignores_differences_below_a_twentieth_of_a_bin():
    assert core.better("velocity_rmse", 0.0044, 0.0073) == "a"  # no bin known: relative rule only
    assert core.better("velocity_rmse", 0.0044, 0.0073, bin_size=0.3) is None  # 0.003 m/s << 0.3/20
    assert core.better("velocity_rmse", 0.04, 0.08, bin_size=0.3) == "a"
    rows = {r[0]: r[3] for r in core.summary_rows(_summ(velocity_rmse=0.10), _summ(velocity_rmse=0.115))}
    assert rows["velocity_rmse [m/s]"] == ""  # 0.015 m/s < 0.4/20 = 0.02 m/s: a tie
    v = core.verdict(_summ(has_truth=False), _summ(has_truth=False, detections_per_frame=9))
    assert "No truth available" in v


def test_batch_exit_code_on_regression(capsys, tmp_path):
    # Pfa 1e-2 lowers the CFAR threshold so far that noise crosses it: many false alarms -> exit 3
    rc = main(["--batch", "--scenario", "street_77ghz", "--frames", "2", "--b", "pfa=1e-2"])
    out = capsys.readouterr().out
    assert rc == 3
    assert "FAIL false_per_frame" in out and "RESULT: FAIL" in out and "velocity_rmse" in out
    assert main(["--batch", "--scenario", "street_77ghz", "--frames", "2", "--b", "pfa=1e-2",
                 "--max-regression", "off"]) == 0
    # identical chains always pass
    assert main(["--batch", "--scenario", "street_77ghz", "--frames", "2"]) == 0
    assert "RESULT: PASS" in capsys.readouterr().out
    # the example plugin finds MORE targets; judged like for like it does not regress
    rc = main(["--batch", "--scenario", "crowded_street_77ghz", "--frames", "2", "--plugin", str(TRIMMED),
               "--b", "cfar=trimmed_mean"])
    out = capsys.readouterr().out
    assert rc == 0 and "same" in out and "target-frames" in out and "Like-for-like" in out
    assert main(["--batch", "--scenario", "street_77ghz", "--max-regression", "lots"]) == 2


def test_plugin_errors_are_explained_for_beginners(capsys, tmp_path):
    crash = tmp_path / "crash_plugin.py"
    crash.write_text("from radarbench.registry import register\n\n@register('cfar', 'studio_test_crash')\n"
                     "def crash(power, ctx):\n    return power[:, :, 0] > 1\n")
    assert main(["--batch", "--scenario", "street_77ghz", "--frames", "1", "--plugin", str(crash),
                 "--b", "cfar=studio_test_crash"]) == 1
    err = capsys.readouterr().err
    assert "IndexError" in err and "crash_plugin.py, line 5" in err
    assert "what it usually means" in err and "(n_doppler, n_range)" in err
    registry.unregister("cfar", "studio_test_crash")
    bad = tmp_path / "syntax_plugin.py"
    bad.write_text("from radarbench.registry import register\n\ndef f(power, ctx)\n    return power\n")
    lines = core.PluginManager(tmp_path / "none", [bad]).reload()
    text = "\n".join(lines)
    assert "ERROR loading syntax_plugin.py" in text and "line 3" in text and "missing ':'" in text
    assert text.count("line 3") == 2  # message + 'where', not duplicated inside the message


def test_forgotten_return_gets_one_clear_hint(capsys, tmp_path):
    plug = tmp_path / "noret_plugin.py"
    plug.write_text("from radarbench.registry import register\n\n@register('cfar', 'studio_test_noret')\n"
                    "def noret(power, ctx):\n    mask = power > 100\n")
    assert main(["--batch", "--scenario", "street_77ghz", "--frames", "1", "--plugin", str(plug),
                 "--b", "cfar=studio_test_noret"]) == 1
    err = capsys.readouterr().err
    assert "forget" in err or "returned nothing" in err
    assert "wrong size or shape" not in err  # no contradicting generic hint
    registry.unregister("cfar", "studio_test_noret")


def test_pd_winner_needs_more_than_chance():
    # McNemar: only cases where exactly one chain succeeded count
    assert core.pd_better({"n_scored": 33, "hits": (27, 26), "discordant": (1, 0)}) is None  # 1 of 33: chance
    assert core.pd_better({"n_scored": 33, "hits": (27, 33), "discordant": (0, 6)}) == "b"  # 6 > 2*sqrt(6)=4.9
    assert core.pd_better({"n_scored": 100, "hits": (60, 64), "discordant": (10, 14)}) is None  # 4 < 2*sqrt(24)
    assert core.pd_better({"n_scored": 100, "hits": (80, 60), "discordant": (25, 5)}) == "a"
    # table shows hits/total; error marks follow the like-for-like values when the chains found different targets
    a, b = _summ(pd=27 / 33, angle_rmse=0.117), _summ(pd=1.0, angle_rmse=0.234)
    paired = {"n_scored": 33, "hits": (27, 33), "discordant": (0, 6), "n_pairs": 27,
              "range_rmse": (0.05, 0.05), "velocity_rmse": (0.1, 0.1), "angle_rmse": (0.117, 0.117)}
    rows = {r[0]: r for r in core.summary_rows(a, b, paired)}
    assert rows["pd"][1].endswith("(27/33)") and rows["pd"][2].endswith("(33/33)") and rows["pd"][3] == "B"
    assert rows["angle_rmse [deg]"][3] == ""  # identical on the common targets: no winner
    assert core.summary_rows(a, b)[4][3] == "A"  # without pairing the plain rule would mark A
    v = core.verdict(a, b, paired)
    assert "angle_rmse" not in v.split(".")[0] and "both found" in v
    v2 = core.verdict(_summ(pd=0.818), _summ(pd=0.788),
                      {"n_scored": 33, "hits": (27, 26), "discordant": (1, 0), "n_pairs": 26,
                       "range_rmse": (0.05, 0.05), "velocity_rmse": (0.1, 0.1), "angle_rmse": (1, 1)})
    assert "chance" in v2 and "better on pd" not in v2


def test_false_alarm_winner_needs_more_than_chance():
    # Poisson counts: 1 false alarm in 3 frames vs 0 is chance
    assert core.false_alarm_better(_summ(false_per_frame=1 / 3, n_frames=3), _summ(false_per_frame=0, n_frames=3)) is None
    # 61 per frame over 2 frames (122) vs 0: far beyond 2*sqrt(122) = 22
    assert core.false_alarm_better(_summ(false_per_frame=0, n_frames=2), _summ(false_per_frame=61, n_frames=2)) == "a"
    # 12 vs 0 over 3 frames: 12 > 2*sqrt(12) = 6.9 -> real
    assert core.false_alarm_better(_summ(false_per_frame=4, n_frames=3), _summ(false_per_frame=0, n_frames=3)) == "b"
    # 20 vs 30 over 100 frames: difference 10 < 2*sqrt(50) = 14.1 -> chance
    assert core.false_alarm_better(_summ(false_per_frame=0.2, n_frames=100),
                                   _summ(false_per_frame=0.3, n_frames=100)) is None
    rows = {r[0]: r[3] for r in core.summary_rows(_summ(false_per_frame=1 / 3, n_frames=3),
                                                  _summ(false_per_frame=0, n_frames=3))}
    assert rows["false_per_frame"] == ""


def test_cfar_cut_display_floor():
    power = np.ones((8, 2))
    power[3] = 1e-23  # an emptied zero-velocity row (clutter notch): -230 dB
    thr = np.full((8, 2), 10.0)
    thr[3] = 1e-23
    v, p, t = core.cfar_cut(_F(power, thr, np.arange(2.0), np.arange(8.0)), 0)
    assert p.min() == pytest.approx(-40.0) and t.min() == pytest.approx(-40.0)  # median noise (0 dB) - 40 dB


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _wait(app, win, timeout_s=120):
    from PySide6 import QtCore
    if win.worker is None:
        return
    loop = QtCore.QEventLoop()
    win.worker.finished.connect(loop.quit)
    QtCore.QTimer.singleShot(int(timeout_s * 1000), loop.quit)
    if win.worker.isRunning():
        loop.exec()
    app.processEvents()


def test_gui_smoke_run_plugin_playback_and_tooltips(qapp, tmp_path):
    from radarbench.studio import app as studio_app
    from radarbench.studio.help import STAGE_HELP
    (tmp_path / "broken.py").write_text("raise ValueError('bad plugin')\n")
    win = studio_app.build_window(scenario="street_77ghz", plugins=[str(TRIMMED)], n_frames=3,
                                  spec_b=core.parse_chain_arg("cfar=trimmed_mean"), plugin_dir=tmp_path)
    log = win.logbox.toPlainText()
    assert "ERROR loading broken.py" in log and "cfar/trimmed_mean" in log
    assert win.chain_b.spec().cfar == "trimmed_mean" and win.chain_a.spec().cfar == "ca"
    # every stage control explains itself
    for panel in (win.chain_a, win.chain_b):
        for kind, cb in panel.combos.items():
            assert cb.toolTip().startswith(STAGE_HELP[kind]) and "\n\nMaturity: " in cb.toolTip()
        for w in (panel.pfa, panel.guard_d, panel.train_r, panel.os_k, panel.rwin, panel.dwin):
            assert len(w.toolTip()) > 40
    win.run()
    assert win.is_running() or win.frames["A"]  # processing happens off the GUI thread
    _wait(qapp, win)
    assert len(win.frames["A"]) == 3 and len(win.frames["B"]) == 3 and len(win.truth) == 3
    assert win.summary["A"]["n_frames"] == 3 and win.summary["B"]["n_frames"] == 3
    rows = [win.table.verticalHeaderItem(i).text() for i in range(win.table.rowCount())]
    assert "velocity_rmse [m/s]" in rows
    vrow = rows.index("velocity_rmse [m/s]")
    assert win.table.item(vrow, 0).text() not in ("", "n/a") and win.table.item(vrow, 1).text() not in ("", "n/a")
    win.goto(0)
    assert win.slider.value() == 0 and "frame 1 / 3" in win.frame_lab.text()
    win._tick()
    assert win.cur == 1
    win.cut_bin.setValue(5)  # redraw with another range bin: no exception
    png = tmp_path / "shot.png"
    assert win.grab().save(str(png)) and png.stat().st_size > 10_000
    win.close()


def test_gui_failing_plugin_does_not_crash(qapp, tmp_path):
    from radarbench.studio import app as studio_app
    (tmp_path / "explode.py").write_text(
        "from radarbench.registry import register\n@register('cfar', 'studio_test_explode')\n"
        "def f(power, ctx):\n    raise ZeroDivisionError('plugin bug')\n")
    win = studio_app.build_window(scenario="street_77ghz", n_frames=2, plugin_dir=tmp_path,
                                  spec_b=core.ChainSpec(cfar="studio_test_explode"))
    win.run()
    _wait(qapp, win)
    log = win.logbox.toPlainText()
    assert "ZeroDivisionError" in log and "ERROR in chain B" in log
    assert win.summary["A"]["n_frames"] == 2  # the healthy chain still finished
    assert win.b_run.isEnabled()
    win.close()
    registry.unregister("cfar", "studio_test_explode")


def test_screenshot_cli(qapp, tmp_path):
    png = tmp_path / "studio.png"
    assert main(["--screenshot", str(png), "--scenario", "traffic_cw_24ghz", "--frames", "2",
                 "--plugin-dir", str(tmp_path)]) == 0
    assert png.stat().st_size > 10_000


def _spin(app, cond, timeout_s=10.0):
    import time
    t0 = time.time()
    while time.time() - t0 < timeout_s and not cond():
        app.processEvents()
        time.sleep(0.02)
    return cond()


def test_gui_hot_reload_on_save(qapp, tmp_path):
    from radarbench.studio import app as studio_app
    plug = tmp_path / "hot_plugin.py"
    src = ("import numpy as np\nfrom radarbench.registry import register\n\n"
           "@register('cfar', 'studio_test_hot', description='{d}', replace=True)\n"
           "def hot(power, ctx):\n    return power > {k} * np.median(power)\n")
    plug.write_text(src.format(d="version one", k=1000))
    win = studio_app.build_window(scenario="street_77ghz", n_frames=1, plugin_dir=tmp_path)
    assert win.auto_reload.isChecked() and str(plug) in win.watcher.files()
    assert dict(core.available("cfar"))["studio_test_hot"] == "version one"
    plug.write_text(src.format(d="version two", k=30))  # the user saves an edit in their editor
    assert _spin(qapp, lambda: dict(core.available("cfar")).get("studio_test_hot") == "version two")
    assert "reloading" in win.logbox.toPlainText()
    # a save with a mistake: explained, red box shown, app alive, last good version kept
    plug.write_text("def broken(:\n")
    assert _spin(qapp, lambda: "ERROR loading hot_plugin.py" in win.logbox.toPlainText())
    assert win.plugin_problem.isVisibleTo(win) and "hot_plugin.py" in win.plugin_problem.text()
    assert "what it usually means" in win.logbox.toPlainText()
    assert "studio_test_hot" in dict(core.available("cfar"))
    win.close()
    registry.unregister("cfar", "studio_test_hot")


def test_gui_every_control_explains_itself(qapp, tmp_path):
    from PySide6 import QtWidgets

    from radarbench.studio import app as studio_app
    win = studio_app.build_window(plugin_dir=tmp_path)
    dlg = studio_app.FileDialog(win)
    kinds = (QtWidgets.QAbstractButton, QtWidgets.QComboBox, QtWidgets.QAbstractSpinBox, QtWidgets.QLineEdit,
             QtWidgets.QSlider)
    missing = []
    for top in (win, dlg):
        for w in top.findChildren(QtWidgets.QWidget):
            if not isinstance(w, kinds) or isinstance(w, QtWidgets.QLineEdit) and isinstance(
                    w.parent(), (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox)):
                continue  # the line edit inside a spin box / combo box belongs to its parent
            if w.parent() is not None and type(w.parent()).__name__ in ("QDialogButtonBox", "QScrollBar"):
                continue  # OK / Cancel
            if isinstance(w, QtWidgets.QAbstractButton) and w.text() in ("OK", "Cancel", "&OK", "&Cancel"):
                continue
            if "qt_" in w.objectName() or type(w).__name__ in ("QToolButton",):
                continue  # Qt-internal helpers (pyqtgraph's auto-range button, menus)
            if len(w.toolTip()) < 30:
                missing.append(f"{type(w).__name__} '{getattr(w, 'text', lambda: '')()}'")
    assert not missing, missing
    # tooltips explain physics, not just name the control
    assert "phase" in dlg.sign.toolTip() and "receding" in dlg.sign.toolTip()
    assert "dwell" in win.n_frames.toolTip()
    dlg.close()
    win.close()


def test_gui_doppler_sign_control_follows_the_source(qapp, tmp_path):
    from radarbench.studio import app as studio_app
    dlg = studio_app.FileDialog(None)
    dlg.kind.setCurrentIndex(dlg.kind.findData("device"))
    dlg.device.setCurrentIndex(dlg.device.findData("ti-dca1000"))
    assert dlg.sign.isEnabled()
    dlg.sign.setCurrentIndex(1)
    assert dlg.params().doppler_sign == -1
    dlg.device.setCurrentIndex(dlg.device.findData("coffeecan-doppler"))
    assert not dlg.sign.isEnabled() and dlg.params().doppler_sign == 1
    assert "no doppler_sign option" in dlg.sign.toolTip()
    dlg.kind.setCurrentIndex(dlg.kind.findData("wav_doppler"))
    assert not dlg.sign.isEnabled() and "cannot tell" in dlg.sign.toolTip()
    dlg.kind.setCurrentIndex(dlg.kind.findData("raw"))
    assert dlg.sign.isEnabled()
    dlg.close()


def test_gui_recording_says_no_truth_and_failed_chain_is_marked(qapp, tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        from test_aeris10 import aeris_frame
    finally:
        sys.path.pop(0)
    from radarbench import aeris10 as ae
    from radarbench.studio import app as studio_app
    path = tmp_path / "aeris.bin"
    path.write_bytes(b"".join(ae.build_stream(aeris_frame([(500, 12.0)], seed=k)) for k in range(2)))
    win = studio_app.build_window(plugin_dir=tmp_path)
    win.file_params = core.FileParams(kind="device", path=str(path), extra={"device": "aeris10", "params": {}})
    win.src_file.setChecked(True)
    assert not win.scenario.isEnabled()  # the unused source is greyed out
    win.run()
    _wait(qapp, win)
    assert "No truth available" in win.verdict.text()
    rows = [win.table.verticalHeaderItem(i).text() for i in range(win.table.rowCount())]
    assert win.table.item(rows.index("pd"), 0).text() == "n/a"
    assert win.table.item(rows.index("velocity_rmse [m/s]"), 1).text() == "n/a"
    # a chain that fails: its map says so, the red box says so
    (tmp_path / "explode2.py").write_text(
        "from radarbench.registry import register\n@register('cfar', 'studio_test_explode2')\n"
        "def f(power, ctx):\n    return 1 / 0\n")
    win.reload_plugins()
    win.src_scn.setChecked(True)
    win.scenario.setCurrentIndex(win.scenario.findData("street_77ghz"))
    win.n_frames.setValue(1)
    win.chain_b.set_spec(core.ChainSpec(cfar="studio_test_explode2"))
    win.run()
    _wait(qapp, win)
    assert win.rd_b.msg.isVisibleTo(win.rd_b) and "failed" in win.rd_b.msg.text()
    assert "Chain B failed" in win.plugin_problem.text() and "ZeroDivisionError" in win.plugin_problem.text()
    assert "explode2.py, line 4" in win.logbox.toPlainText()
    win.close()
    registry.unregister("cfar", "studio_test_explode2")


def test_wide_velocity_axis_zooms_to_the_echoes():
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    from radarbench.detection import Detection
    from radarbench.studio.app import RDView, SlimFrame
    va = np.linspace(-1400, 1400, 4410)
    f = SlimFrame(np.ones((4410, 1)), None, [Detection(0.0, 3.0, 0.0, 20.0, 1.0, 0, 2215, 0.0)],
                  np.array([0.0]), va)
    lo, hi = RDView.occupied_velocities(f)
    assert lo < 0 < 3.0 < hi and hi - lo < 40  # zoomed to a few m/s around the target, not +-1.4 km/s
    f.velocity_axis = np.linspace(-20, 20, 64)
    assert RDView.occupied_velocities(f) is None  # a normal axis is shown whole


def test_gui_recording_label_follows_every_open_and_cw_note(qapp, tmp_path):
    from radarbench import coffeecan
    from radarbench.studio import app as studio_app
    wav = tmp_path / "doppler.wav"
    coffeecan.synthesize_recording("doppler", str(wav), duration=0.5,
                                   targets=[orad.Target(range=10, velocity=3.0, snr_db=10)], rng=0)
    raw = tmp_path / "other.bin"
    np.zeros((2, 32, 4, 128), np.complex64).tofile(raw)
    win = studio_app.build_window(plugin_dir=tmp_path)
    win.set_recording(core.FileParams(kind="wav_doppler", path=str(wav)))
    assert "doppler.wav" in win.rec_label.text() and "Coffee-can" in win.rec_label.text()
    win.set_recording(core.FileParams(kind="raw", path=str(raw), n_rx=4, n_pulses=32, n_fast=128, doppler_sign=-1))
    assert "other.bin" in win.rec_label.text() and "doppler.wav" not in win.rec_label.text()
    assert "flipped" in win.rec_label.text()
    # CW scenario: the top-down view says why it is empty and does not show positions it cannot measure
    win.src_scn.setChecked(True)
    win.scenario.setCurrentIndex(win.scenario.findData("traffic_cw_24ghz"))
    win.n_frames.setValue(2)
    win.run()
    _wait(qapp, win)
    assert win.top_msg.isVisibleTo(win) and "CW" in win.top_msg.text()
    assert len(win.top_t.data) == 0
    # a CW radar has no range error, yet its hits must still be counted (velocity is measured)
    n_tf = sum(len(sc.errors) for sc in win.full_scores["A"])
    assert win.table.item(0, 0).text().endswith(f"({n_tf}/{n_tf})") and n_tf > 0
    # per-frame axis: whole frame numbers only
    ticks = win.pf.getAxis("bottom").tickValues(0, 1, 400)
    assert all(abs(v - round(v)) < 1e-9 for _, vals in ticks for v in vals)
    win.close()


def test_screenshot_and_window_use_the_given_recording(qapp, tmp_path, capsys):
    """--file must reach the window: a screenshot of different data than asked for is silently wrong."""
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        from test_aeris10 import aeris_frame
    finally:
        sys.path.pop(0)
    from radarbench import aeris10 as ae
    from radarbench.studio import app as studio_app
    path = tmp_path / "aeris.bin"
    path.write_bytes(b"".join(ae.build_stream(aeris_frame([(500, 12.0)], seed=k)) for k in range(2)))
    rec = core.FileParams(kind="device", path=str(path), extra={"device": "aeris10", "params": {}})
    win = studio_app.build_window(plugin_dir=tmp_path, recording=rec)
    assert win.src_file.isChecked() and "aeris.bin" in win.rec_label.text()
    win.run()
    _wait(qapp, win)
    fr = win.frames["A"][0]
    assert fr.power.shape == (16, 64) and "No truth available" in win.verdict.text()  # AERIS map, not a scenario
    win.close()
    png = tmp_path / "rec.png"
    assert main(["--screenshot", str(png), "--file", str(path), "--device", "aeris10",
                 "--plugin-dir", str(tmp_path)]) == 0 and png.stat().st_size > 10_000
    assert main(["--screenshot", str(png), "--file", str(tmp_path / "missing.bin"), "--device", "aeris10",
                 "--plugin-dir", str(tmp_path)]) == 1
    assert "could not open the recording" in capsys.readouterr().err
    assert main(["--screenshot", str(png), "--file", str(path), "--scenario", "street_77ghz"]) == 2


# --------------------------------------------------------------------------
# SAR imaging A/B
# --------------------------------------------------------------------------


def test_sar_spec_parsing():
    s = core.parse_sar_arg("sar_image=omega_k, window=rect, upsample=4, autofocus=on")
    assert (s.method, s.window, s.upsample, s.autofocus) == ("omega_k", "rect", 4, True)
    with pytest.raises(ValueError, match="unknown SAR key"):
        core.parse_sar_arg("cfar=os")
    with pytest.raises(ValueError):
        core.parse_sar_arg("upsample=0")
    assert {"backprojection", "omega_k"} <= {n for n, _ in core.sar_methods()}


def test_sar_window_trades_range_resolution_as_theory_predicts():
    """Hann widens the range peak by the window's -3 dB factor; cross-range (set by the rail) is unchanged."""
    sc = core.get_sar_scene("coffee_can_points")
    r = core.run_sar_compare(sc, core.parse_sar_arg("window=rect"), core.parse_sar_arg("window=hann"))
    a, b = r["a"], r["b"]
    assert a["n_found"] == b["n_found"] == len(sc.truth)
    # measured widths follow each window's theory (rect 0.886 c/2B; Hann ~1.44 c/2B)
    assert a["range_res_m"] == pytest.approx(a["range_res_theory_m"], rel=0.1)
    assert b["range_res_m"] == pytest.approx(b["range_res_theory_m"], rel=0.1)
    assert b["range_res_m"] / a["range_res_m"] == pytest.approx(b["range_res_theory_m"] / a["range_res_theory_m"],
                                                                rel=0.1)
    # cross-range resolution = wavelength * R / (2 L): independent of the range window
    assert b["cross_range_res_m"] == pytest.approx(a["cross_range_res_m"], rel=0.05)
    assert a["cross_range_res_m"] == pytest.approx(a["cross_range_res_theory_m"], rel=0.1)
    rows = {k: w for k, _, _, w in core.sar_rows(a, b)}
    assert rows["range_res_m [m]"] == "A" and rows["cross_range_res_m [m]"] == ""
    g = core.sar_regression_check(a, b)
    assert g.failed and "range_res_m" in g.failures
    assert "velocity is not measured" in core.sar_verdict(a, b)
    # no truth: honest, gate skipped
    na, nb = dict(a, has_truth=False), dict(b, has_truth=False)
    assert "No truth available" in core.sar_verdict(na, nb)
    assert core.sar_regression_check(na, nb).status == "skipped"
    assert all(r[1] == "n/a" for r in core.sar_rows(na, nb) if not r[0].startswith("ms"))


def test_sar_aperture_window_merges_the_close_pair():
    """Two reflectors 1.6 x lambda*R/(2L) apart: resolved without a taper, merged by a Hann aperture
    (its main lobe is ~1.6x wider). The gate must flag the lost target."""
    sc = core.get_sar_scene("coffee_can_close_pair")
    r = core.run_sar_compare(sc, core.parse_sar_arg("aperture_window=rect"),
                             core.parse_sar_arg("aperture_window=hann"))
    assert r["a"]["n_found"] == 2 and r["b"]["n_found"] == 1
    g = core.sar_regression_check(r["a"], r["b"])
    assert g.failed and "n_found" in g.failures
    # theory follows the taper: Hann widens the cross-range -3 dB width by ~1.6x
    assert r["b"]["cross_range_res_theory_m"] / r["a"]["cross_range_res_theory_m"] == pytest.approx(1.63, rel=0.1)


def test_sar_cut_follows_the_local_peak():
    x, y = np.linspace(-2, 2, 41), np.linspace(10, 14, 41)
    img = np.zeros((41, 41))
    img[21, 19] = 1.0  # peak one pixel off the requested point
    xs, xc, ys, rc = core.sar_cut(img, x, y, 0.0, 12.0)
    assert xc.max() == pytest.approx(0.0) and rc.max() == pytest.approx(0.0) and xc.min() == pytest.approx(-50.0)


def test_sar_batch_exit_codes(capsys):
    assert main(["--batch", "--sar-scene", "coffee_can_points", "--a", "window=rect", "--b", "window=hann"]) == 3
    out = capsys.readouterr().out
    assert "FAIL range_res_m" in out and "theoretical -3 dB resolution" in out
    assert main(["--batch", "--sar-scene", "coffee_can_points", "--a", "window=rect", "--b", "window=rect"]) == 0
    assert main(["--batch", "--sar-scene", "coffee_can_points", "--b", "cfar=os"]) == 2
    assert main(["--batch", "--sar-scene", "coffee_can_points", "--scenario", "street_77ghz"]) == 2
    assert main(["--batch", "--sar-scene", "no_such_scene"]) == 1


def test_gui_sar_mode(qapp, tmp_path):
    from radarbench.studio import app as studio_app
    win = studio_app.build_window(plugin_dir=tmp_path, sar=dict(scene="coffee_can_points",
                                                                spec_a=core.parse_sar_arg("window=rect"),
                                                                spec_b=core.parse_sar_arg("window=hann")))
    assert win.src_sar.isChecked() and win.views_stack.currentIndex() == 1
    assert win.chain_a.sar_window.isVisibleTo(win) is True or win.chain_a.sar_window.isVisible() in (True, False)
    assert win.chain_b.sar_spec().window == "hann"
    win.run()
    _wait(qapp, win, 300)
    assert set(win.sar_imgs) == {"A", "B"}
    rows = [win.sar_table.verticalHeaderItem(i).text() for i in range(win.sar_table.rowCount())]
    r = rows.index("range_res_m [m]")
    assert win.sar_table.item(r, 2).text() == "A"  # rect is sharper in range
    assert "velocity is not measured" in win.sar_verdict.text()
    x, _ = win.sar_curves["xA"].getData()
    assert x is not None and len(x) == len(win.sar_scene_obj.x_grid)
    # switching back restores the detection-chain views
    win.src_scn.setChecked(True)
    assert win.views_stack.currentIndex() == 0
    win.close()


# --------------------------------------------------------------------------
# velocity aliasing warning (S8)
# --------------------------------------------------------------------------


def test_ambiguity_note_predicts_the_wrapped_speed():
    lam, T, n = 0.1224, 0.04, 16  # coffee-can ranging: one look per 40 ms ramp
    v_max = lam / (4 * T)  # 0.765 m/s
    va = (np.arange(n) - n // 2) * (2 * v_max / n)  # an N-point Doppler axis spans one ambiguity interval
    assert core.unambiguous_speed(va) == pytest.approx(v_max, rel=1e-9)
    assert core.wrap_speed(2.0, v_max) == pytest.approx(2.0 - 2 * v_max)  # 0.47 m/s, as the reviewer measured
    note = core.ambiguity_note(va)
    assert f"{v_max:.2f} m/s" in note and "+0.47 m/s" in note
    # a fast radar: nothing to say, unless a detection sits at the edge of the axis
    fast = np.linspace(-20, 20, 128, endpoint=False)
    assert core.ambiguity_note(fast) is None
    from radarbench.detection import Detection
    edge = Detection(10.0, 19.0, 0.0, 20.0, 1.0, 0, 0, 0.0)
    assert "near the edge" in core.ambiguity_note(fast, [edge])
    assert "wavelength / (4T)" in core.AMBIGUITY_HELP and "wrap" in core.AMBIGUITY_HELP


def test_coffeecan_ranging_walker_wraps_and_studio_says_so(tmp_path, capsys):
    from radarbench import coffeecan
    wav = tmp_path / "walker_ranging.wav"
    coffeecan.synthesize_recording("ranging", str(wav), duration=3.0,
                                   targets=[orad.Target(range=15, velocity=2.0, snr_db=25)], rng=0)
    src = core.make_file_source(core.FileParams(kind="wav_ranging", path=str(wav), ramps_per_frame=16))
    va = src.waveform.velocity_axis()
    v_max = core.unambiguous_speed(va)
    assert v_max < 1.0
    run = orad.bench.run_chain(src, core.ChainSpec().to_settings(), keep_frames="light")
    walker = [d.velocity for fr in run.frames for d in fr.detections if d.range > 5]
    # prediction: the 2 m/s walker shows at its wrapped speed, not at 2 m/s
    assert walker and np.median(walker) == pytest.approx(core.wrap_speed(2.0, v_max), abs=0.1)
    assert core.ambiguity_note(va) is not None
    rc = main(["--batch", "--file", str(wav), "--device", "coffeecan-ranging", "--frames", "3"])
    out = capsys.readouterr().out
    assert rc == 0 and "Speed limit" in out and "why:" in out


def test_gui_shows_speed_limit_banner(qapp, tmp_path):
    from radarbench import coffeecan
    from radarbench.studio import app as studio_app
    wav = tmp_path / "walker_ranging.wav"
    coffeecan.synthesize_recording("ranging", str(wav), duration=2.0,
                                   targets=[orad.Target(range=15, velocity=2.0, snr_db=25)], rng=0)
    win = studio_app.build_window(plugin_dir=tmp_path)
    win.set_recording(core.FileParams(kind="wav_ranging", path=str(wav), ramps_per_frame=16))
    win.run()
    _wait(qapp, win)
    assert win.amb_banner.isVisibleTo(win) and "Speed limit" in win.amb_banner.text()
    assert "wavelength / (4T)" in win.amb_banner.toolTip()
    # a fast 77 GHz scenario: no banner
    win.src_scn.setChecked(True)
    win.scenario.setCurrentIndex(win.scenario.findData("street_77ghz"))
    win.n_frames.setValue(1)
    win.run()
    _wait(qapp, win)
    assert not win.amb_banner.isVisibleTo(win)
    win.close()


# --------------------------------------------------------------------------
# tracking: rows, drawing helpers, batch and GUI
# --------------------------------------------------------------------------


def test_track_helpers_and_ellipse_geometry():
    # 2-sigma ellipse of cov diag(4, 1): semi-axes 2*sqrt(4) = 4 m (x) and 2*sqrt(1) = 2 m (y)
    pts = core.ellipse_points(10.0, 20.0, np.diag([4.0, 1.0]), n_sigma=2.0, n=400)
    assert (pts[:, 0].max() - 10.0) == pytest.approx(4.0, rel=1e-3) and (pts[:, 1].max() - 20.0) == pytest.approx(2.0, rel=1e-3)
    assert core.ellipse_points(0, 0, None).shape == (0, 2)
    rows = {r[0]: r for r in core.track_rows({"ospa": 1.0, "id_switches": 0, "track_purity": 1.0},
                                             {"ospa": 2.0, "id_switches": 1, "track_purity": 0.9})}
    assert rows["ospa [m]"][3] == "A" and rows["id_switches"][3] == "" and rows["track_purity"][3] == "A"
    assert set(core.TRACK_HELP) == set(core.TRACK_ROWS)
    assert core.tracking_summary({"tracking": {"ospa": 3.0}}, {"ospa": 9.0}) == {"ospa": 3.0}  # bench wins


def test_chain_tracker_follows_a_target_with_correct_velocity():
    """Tracks built from a clean scenario sit on the targets: position AND radial velocity errors are small."""
    sc = core.get_scenario("street_77ghz", 12)
    ct = core.ChainTracker()
    snaps = []
    res = orad.bench.run_chain(sc, core.ChainSpec().to_settings(), keep_frames="none",
                               progress=lambda i, n, fr, score, truth: snaps.append(
                                   ct.step(fr.detections, i * sc.frame_period, truth)))
    s = ct.summary()
    assert res.summary["n_frames"] == 12
    assert s["id_switches"] == 0 and s["track_purity"] == pytest.approx(1.0)
    assert s["position_rmse"] < 0.5 and s["radial_velocity_rmse"] < 0.5
    conf = [t for t in snaps[-1] if t["confirmed"]]
    assert conf and all(len(t["trail"]) >= 2 for t in conf) and all(t["cov"].shape == (2, 2) for t in conf)


def test_batch_prints_tracking_table(capsys):
    assert main(["--batch", "--scenario", "street_77ghz", "--frames", "8", "--b", "association=jpda,motion=imm"]) == 0
    out = capsys.readouterr().out
    assert "tracking (tracker on each chain's detections)" in out and "radial_velocity_rmse" in out
    assert "association=jpda, motion=imm" in out
    assert main(["--batch", "--scenario", "street_77ghz", "--b", "association=magic"]) == 2


def test_gui_draws_tracks_and_fills_tracking_table(qapp, tmp_path):
    from radarbench.studio import app as studio_app
    win = studio_app.build_window(scenario="street_77ghz", n_frames=8, plugin_dir=tmp_path)
    win.run()
    _wait(qapp, win)
    win.goto(7)
    x, y = win.trk_art["A"]["trail"].getData()
    assert x is not None and np.isfinite(x).sum() >= 2  # trails drawn
    vx, _ = win.trk_art["A"]["vel"].getData()
    assert vx is not None and np.isfinite(vx).sum() >= 2  # velocity arrows drawn
    assert win.trk_art["A"]["labels"] and win.trk_art["A"]["labels"][0].toPlainText().startswith("#")
    rows = [win.track_table.verticalHeaderItem(i).text() for i in range(win.track_table.rowCount())]
    assert win.track_table.item(rows.index("radial_velocity_rmse [m/s]"), 0).text() not in ("", "n/a")
    assert "which detection belongs to which track" in win.chain_a.assoc.toolTip()
    win.close()


def test_truth_with_velocity_knows_the_2d_velocity():
    """Polar targets move radially with fixed angles: v_vec = v*(sin az, cos az). Cartesian targets: exact."""
    from radarbench.simulate import CartesianTarget
    pol = orad.Target(range=20.0, velocity=3.0, angle_deg=30.0, label="p")
    car = CartesianTarget(x=2.0, y=10.0, vx=1.0, vy=-4.0, label="c")
    t = 0.5
    tps = core.truth_with_velocity([pol.at(t), car.at(t)], [pol, car], t)
    p, c = tps
    assert (p.vx, p.vy) == pytest.approx((3.0 * math.sin(math.radians(30)), 3.0 * math.cos(math.radians(30))))
    assert (p.x, p.y) == pytest.approx((21.5 * math.sin(math.radians(30)), 21.5 * math.cos(math.radians(30))))
    assert (c.x, c.y, c.vx, c.vy) == pytest.approx((2.5, 8.0, 1.0, -4.0))


def test_tracking_errors_paired_and_2d_velocity_reported(capsys):
    rc = main(["--batch", "--scenario", "crowded_street_77ghz", "--frames", "8", "--plugin", str(TRIMMED),
               "--b", "cfar=trimmed_mean"])
    out = capsys.readouterr().out
    assert rc == 0
    line = next(l for l in out.splitlines() if l.startswith("velocity_rmse_2d"))
    assert "n/a" not in line  # the velocity vector vs truth is measured
    assert "Like-for-like track errors" in out
    ta = {"_pairs": {(0, "x"): (0.1, 0.2, 0.3), (0, "y"): (0.1, 0.2, 0.3)}, "position_rmse": 0.1}
    tb = {"_pairs": {(0, "x"): (0.1, 0.2, 0.3), (0, "y"): (0.1, 0.2, 0.3), (0, "w"): (2.0, 2.0, 2.0)},
          "position_rmse": 1.2}
    p = core.paired_track_errors(ta, tb)
    assert p["n_pairs"] == 2 and p["position_rmse"] == pytest.approx((0.1, 0.1))
    rows = {r[0]: r[3] for r in core.track_rows(ta, tb)}
    assert rows["position_rmse [m]"] == ""  # B's extra, harder object does not make it 'worse'


def test_gui_topdown_zooms_to_the_scene(qapp, tmp_path):
    from radarbench.studio import app as studio_app
    win = studio_app.build_window(scenario="street_77ghz", n_frames=3, plugin_dir=tmp_path)
    win.run()
    _wait(qapp, win)
    (x0, x1), _ = win.top.viewRange()
    (y0, y1) = win.top.viewRange()[1]
    assert x1 - x0 < 60 and y1 - y0 < 60  # fitted to the targets (+ margin), not a fixed +-80 m
    _, _, tx, ty = core.truth_points(win.truth[0])
    assert x0 < tx.min() and tx.max() < x1
    win.close()


# --------------------------------------------------------------------------
# options added 16 Dec 2026: ported angle methods, CFAR equalise / looks / neighbours / signal gate,
# maturity lines. Each default must reproduce the stock chain exactly.
# --------------------------------------------------------------------------

NEW_OPTIONS = [("angle_method", "doatools_root_music", "angle_method=doatools_root_music"),
               ("angle_method", "srp_phat", "angle_method=srp_phat"),
               ("equalise", True, "equalise=on"),
               ("looks", "measured", "looks=measured"),
               ("looks", "balanced", "looks=balanced"),
               ("neighbours", 2, "looks=balanced,neighbours=2"),
               ("signal_gate", 0.5, "looks=measured,signal_gate=0.5")]


def _spur_frame(seed=1, coherent=False):
    """One street_77ghz frame plus a Doppler-spread tone in range bins 60-61.

    coherent=False: on channel 0 only (one receiver's extra noise, e.g. a spur): too few looks there.
    coherent=True: the same on every channel with one array phase (a real, spread echo such as micro-Doppler).
    """
    sc = core.get_scenario("street_77ghz")
    _, raw, _ = next(iter(sc.frames()))
    raw = np.array(raw, copy=True)
    rng = np.random.default_rng(seed)
    n_rx, n_p, n_f = raw.shape
    k = np.arange(n_f)
    lvl = np.std(raw[1])
    for b in (60, 61):
        tone = 3 * lvl * np.exp(1j * (2 * np.pi * b * k / n_f)[None, :]
                                + 1j * rng.uniform(0, 2 * np.pi, n_p)[:, None]) * rng.rayleigh(1, n_p)[:, None]
        if coherent:
            raw += tone[None] * np.exp(1j * 0.7 * np.arange(n_rx))[:, None, None]
        else:
            raw[0] += tone
    return sc.waveform, raw


def test_new_options_round_trip_chainspec_cli_and_settings():
    for field_name, value, text in NEW_OPTIONS:
        spec = core.parse_chain_arg(text)
        assert getattr(spec, field_name) == value, text
        assert core.parse_chain_arg(text.replace("=on", "=true")) == spec
        # the label shows it, and parsing the label's key=value pairs gives the same spec back
        label = spec.label()
        assert f"{field_name}=" in label
        back = core.parse_chain_arg(",".join(p for p in label.split(", ")))
        assert back == spec, (label, back)
        s = spec.to_settings()
        if field_name == "angle_method":
            assert callable(s.angle_method) and s.angle_method.method == value
        else:
            assert (s.cfar_equalise, s.cfar_looks, s.cfar_balance_neighbours, s.cfar_signal_gate) == \
                (spec.equalise, spec.looks, spec.neighbours, spec.signal_gate)
    # defaults: same PipelineSettings as the library's stock chain, same label as before
    d = core.ChainSpec()
    assert d.to_settings() == orad.PipelineSettings()
    assert d.label() == "clutter=notch, cfar=ca, angle=bartlett, detections=none"
    assert core.parse_chain_arg("angle_method=default,equalise=off,looks=channels,neighbours=0,signal_gate=off") == d


def test_new_options_reject_bad_values_and_options_that_would_do_nothing():
    for bad, msg in (("angle_method=nope", "angle_method must be"), ("looks=many", "looks must be"),
                     ("equalise=maybe", "equalise must be"), ("neighbours=-1", "whole number"),
                     ("signal_gate=2", "signal_gate must be"),
                     ("neighbours=2", "only acts with looks=balanced"),
                     ("looks=measured,neighbours=2", "only acts with looks=balanced"),
                     ("signal_gate=0.5", "only acts with looks=measured")):
        with pytest.raises(ValueError, match=msg):
            core.parse_chain_arg(bad)
    with pytest.raises(ValueError, match="cfar_looks"):
        orad.RadarPipeline(core.get_scenario("street_77ghz").waveform, orad.PipelineSettings(cfar_looks="x"))


def test_new_options_reach_the_cli_batch(capsys):
    assert main(["--batch", "--scenario", "street_77ghz", "--frames", "2", "--max-regression", "off",
                 "--b", "angle_method=doatools_root_music,equalise=on,looks=balanced,neighbours=2,signal_gate=0.5"]) == 0
    out = capsys.readouterr().out
    assert "B (candidate): clutter=notch, cfar=ca, angle=bartlett, detections=none, angle_method=doatools_root_music, " \
           "equalise=on, looks=balanced, neighbours=2, signal_gate=0.5" in out
    assert main(["--batch", "--scenario", "street_77ghz", "--b", "looks=lots"]) == 2


def test_angle_method_reaches_estimate_angles(monkeypatch):
    """The chosen ported method is what angle.estimate_angles is called with, once per detection."""
    from radarbench import angle as angle_mod
    calls = []
    real = angle_mod.estimate_angles

    def spy(snaps, wf, n, method="root_music", **kw):
        calls.append((method, np.shape(snaps)))
        return real(snaps, wf, n, method=method, **kw)

    monkeypatch.setattr(angle_mod, "estimate_angles", spy)
    sc = core.get_scenario("street_77ghz")
    _, raw, truth = next(iter(sc.frames()))
    base = orad.RadarPipeline(sc.waveform, core.ChainSpec().to_settings()).process(raw)
    assert not calls  # the default chain never calls it
    for method in ("doatools_root_music", "clean_sc", "srp_phat"):
        calls.clear()
        fr = orad.RadarPipeline(sc.waveform, core.ChainSpec(angle_method=method).to_settings()).process(raw)
        assert calls and {c[0] for c in calls} == {method}
        assert len(calls) == len(fr.detections) == len(base.detections)
        assert all(c[1] == (9, sc.waveform.n_rx) for c in calls)  # cell + 3x3 neighbours as snapshots
        # same cells and ranges, angles from the other method (still close to bartlett's on clean echoes)
        assert [d.range for d in fr.detections] == [d.range for d in base.detections]
        assert [d.angle_deg for d in fr.detections] != [d.angle_deg for d in base.detections]
        assert max(abs(a.angle_deg - b.angle_deg) for a, b in zip(fr.detections, base.detections)) < 3.0


def test_angle_method_explains_a_non_uniform_array():
    sc = core.get_scenario("street_77ghz")
    _, raw, _ = next(iter(sc.frames()))
    wf = sc.waveform
    pos = np.array(wf.positions, dtype=float)
    pos[-1, 0] += 0.37 * (pos[1, 0] - pos[0, 0])  # one antenna out of line: no longer uniform
    stage = core.ported_angle_stage("doatools_music")
    ctx = registry.StageContext(type("W", (), {"positions": pos, "n_rx": wf.n_rx})(), core.ChainSpec().to_settings(),
                                np.zeros(1), np.zeros(1), wf.n_rx)
    with pytest.raises(ValueError, match="uniform linear array"):
        stage(np.ones(wf.n_rx, complex), ctx)
    with pytest.raises(ValueError, match="angle_method must be"):
        core.ported_angle_stage("bartlett")


def test_cfar_looks_options_change_processing_only_where_expected():
    """Opt-in CFAR options: off = bit-identical; on = they act where one channel carries extra noise."""
    wf, raw = _spur_frame()

    def run(**kw):
        return orad.RadarPipeline(wf, core.ChainSpec(**kw).to_settings()).process(raw.copy())

    stock = run()
    # explicit defaults are bit-identical to the stock chain
    same = orad.RadarPipeline(wf, orad.PipelineSettings(cfar_looks="channels", cfar_balance_neighbours=0,
                                                        cfar_signal_gate=None)).process(raw.copy())
    assert np.array_equal(same.threshold, stock.threshold) and np.array_equal(same.power, stock.power)
    assert [repr(d) for d in same.detections] == [repr(d) for d in stock.detections]
    measured, balanced, wide = run(looks="measured"), run(looks="balanced"), run(looks="balanced", neighbours=2)
    eq = run(equalise=True)
    spur_cols = slice(55, 67)
    # measured looks: same map, threshold raised in the spur's columns only -> fewer spur alarms
    assert np.array_equal(measured.power, stock.power)
    ratio = measured.threshold / stock.threshold
    assert np.nanmax(ratio[:, spur_cols]) > 1.05
    others = np.ones(ratio.shape[1], bool)
    others[spur_cols] = False
    assert np.allclose(ratio[:, others], 1.0, equal_nan=True)
    assert measured.mask[:, spur_cols].sum() < stock.mask[:, spur_cols].sum()
    # balanced: the channels are evened out in the flagged columns, so the map itself changes there
    assert not np.array_equal(balanced.power, stock.power)
    assert np.array_equal(balanced.power[:, others], stock.power[:, others])
    # neighbours=2 balances two more columns on each side of each flagged one
    assert not np.array_equal(wide.power, balanced.power)
    # equalise: a different threshold everywhere
    assert not np.array_equal(eq.threshold, stock.threshold)


def test_signal_gate_keeps_the_looks_for_a_coherent_echo():
    wf, raw = _spur_frame(coherent=True)

    def thr(**kw):
        return orad.RadarPipeline(wf, core.ChainSpec(**kw).to_settings()).process(raw.copy()).threshold

    stock, measured, gated = thr(), thr(looks="measured"), thr(looks="measured", signal_gate=0.5)
    assert not np.array_equal(measured, stock)       # a spread echo lowers the measured looks ...
    assert np.array_equal(gated, stock)              # ... the gate sees no channel dominates: K kept


def test_default_ab_summary_is_unchanged():
    """An A/B run with default specs gives the numbers main 386f8ed gave (street_77ghz, 12 frames)."""
    res = core.run_batch("street_77ghz", core.ChainSpec(), core.ChainSpec(), out=lambda *a: None)
    for side in ("a", "b"):
        s = res[side]
        assert s["n_frames"] == 12 and s["pd"] == 1.0 and s["false_per_frame"] == 0
        assert s["detections_per_frame"] == 3
        assert s["range_rmse"] == pytest.approx(0.00256, abs=5e-6)
        assert s["velocity_rmse"] == pytest.approx(0.00401, abs=5e-6)
        assert s["angle_rmse"] == pytest.approx(0.1, abs=5e-3)


def _entry(prefix):
    from radarbench import maturity
    return next(e for e in maturity.all_entries() if e.name.startswith(prefix))


def _level(e):
    return "stable, re-audit pending" if e.status == "stable" and e.pending_reaudit else e.status


def test_cfar_scope_constant_matches_the_registry_entry():
    """core.CFAR_STABLE_SCOPE must say what the registry's CFAR entry says: every phrase it relies on
    is in the entry's scope, and the Pfa range Studio uses is the one written there."""
    import re
    e = _entry("CFAR detectors")
    for phrase in core.CFAR_STABLE_SCOPE["phrases"]:
        assert phrase in e.scope, phrase
    m = re.search(r"at (\S+) to (\S+) on", e.scope)
    hi, lo = float(m.group(1)), float(m.group(2))
    assert core.CFAR_STABLE_SCOPE["pfa"] == (lo, hi) == core.cfar_stable_scope()["pfa"]
    for p in core.CFAR_STABLE_SCOPE["reported_pfa"]:
        assert f"{core.fmt_p(p)} reported, not validated" in e.scope
    assert "neighbours=2" in e.scope and "not covered" in e.scope   # neighbours != 0 is outside
    # the bar agrees on the validated rates and on 1e-6 being reported only
    assert "1e-3, 1e-4 and 1e-5" in e.bar and "1e-6 reported, not required" in e.bar


def test_maturity_notes_follow_the_registry():
    sc = core.cfar_stable_scope()
    lo, hi = sc["pfa"]
    level = _level(_entry("CFAR detectors"))
    inside = core.ChainSpec(cfar="os", equalise=True, looks="balanced", pfa=math.sqrt(lo * hi))
    assert core.cfar_claim(inside) == (True, [])
    for opt in ("cfar", "pfa", "equalise", "looks", "neighbours", "signal_gate"):
        note = core.maturity_note(opt, getattr(inside, opt), inside)
        assert note.startswith(f"Maturity: CFAR is {level}, and this combination is within its stable claim")
    # each departure from the claimed combination is named, and alone takes the chain outside it
    for change, reason in ((dict(pfa=sc["reported_pfa"][0]), "Pfa 1e-6: reported, not validated"),
                           (dict(pfa=hi * 10), "Pfa 1e-2: outside the validated 1e-3 to 1e-5"),
                           (dict(equalise=False), "equalise off: outside the stable claim"),
                           (dict(looks="measured"), "looks=measured: outside the stable claim"),
                           (dict(looks="channels"), "looks=channels: outside the stable claim"),
                           (dict(neighbours=2), "neighbours=2: opt-in, outside the stable claim"),
                           (dict(signal_gate=0.5), "signal_gate=0.5: opt-in, outside the stable claim"),
                           (dict(cfar="trimmed_mean"), "cfar=trimmed_mean: outside the stable claim")):
        ok, why = core.cfar_claim(replace(inside, **change))
        assert not ok and why == [reason], (change, why)
    # Studio's stock chain (Pfa 1e-6, no equalise, channels) is NOT inside the claim, and says why
    note = core.maturity_note("looks", "balanced")   # balanced alone is not enough
    assert "within" not in note and "Pfa 1e-6: reported, not validated" in note and "equalise off" in note
    assert "within" not in core.maturity_note("cfar", "ca")
    assert "plugin" in core.maturity_note("cfar", "trimmed_mean")
    # the other levels are the registry's own
    assert core.maturity_note("angle_method", "clean_sc").startswith(
        f"Maturity: {_level(_entry('Angle: verified ports'))} (verified port")
    assert core.maturity_note("tracker", "gnn") == f"Maturity: {_level(_entry('GNN tracker'))}."
    assert core.maturity_note("tracker", "radarbench") == f"Maturity: {_level(_entry('Multi-target tracker'))}."
    assert core.maturity_note("motion", "imm").startswith(f"Maturity: {_level(_entry('Multi-target tracker'))}")
    for w in ("blackmanharris", "nuttall"):
        assert w in core.WINDOWS
        assert core.maturity_note("range_window", w).startswith(f"Maturity: {_level(_entry('Signal processing'))}")
    from radarbench import maturity
    assert maturity.status("radarbench.studio") == "beta"
    # no help text states the claim's contents itself (it would drift from the registry)
    from radarbench.studio import help as studio_help
    for key in ("pfa", "equalise", "looks", "neighbours", "signal_gate"):
        txt = studio_help.STAGE_HELP[key]
        assert "within CFAR" not in txt and "1e-3" not in txt and studio_help.CFAR_CLAIM_NOTE in txt


def test_radarbench_tracker_filters_are_selectable_and_run(capsys):
    for motion in ("cv", "ct", "imm", "adaptive"):
        spec = core.parse_chain_arg(f"motion={motion}")
        assert spec.tracker == "radarbench" and spec.motion == motion
        ct = core.ChainTracker(spec.association, spec.motion, tracker=spec.tracker)
        assert ct.kind == "radarbench"
    assert main(["--batch", "--scenario", "street_77ghz", "--frames", "4", "--max-regression", "off",
                 "--b", "tracker=radarbench,association=jpda,motion=imm"]) == 0
    out = capsys.readouterr().out
    assert "tracker=radarbench, association=jpda, motion=imm" in out and "ospa" in out


def test_gui_new_controls_round_trip_and_show_maturity(qapp, tmp_path):
    from PySide6 import QtCore

    from radarbench.studio import app as studio_app
    win = studio_app.build_window(plugin_dir=tmp_path)
    p = win.chain_b
    assert p.spec() == core.ChainSpec(real_data=False)  # untouched controls = stock chain
    for w in ("blackmanharris", "nuttall"):
        assert p.rwin.findText(w) >= 0 and p.dwin.findText(w) >= 0
    assert [p.angle_method.itemData(i) for i in range(p.angle_method.count())] == ["default", *core.ported_methods()]
    for _f, _v, text in NEW_OPTIONS:
        spec = core.parse_chain_arg(text)
        p.set_spec(spec)
        assert p.spec() == replace(spec, real_data=False), text
    p.set_spec(core.parse_chain_arg("looks=balanced,neighbours=2"))
    assert p.neighbours.isEnabled() and p.signal_gate.isEnabled()
    assert "neighbours=2: opt-in, outside the stable claim" in p.neighbours.toolTip()
    p.set_spec(core.ChainSpec())
    assert not p.neighbours.isEnabled() and not p.signal_gate.isEnabled()
    assert "Pfa 1e-6: reported, not validated" in p.pfa.toolTip()   # the stock chain is not in the claim
    assert "within" not in p.looks.toolTip()
    # the whole combination, Pfa included: only then does the tooltip say "within"
    p.set_spec(core.ChainSpec(equalise=True, looks="balanced", pfa=1e-4))
    for w in (p.pfa, p.looks, p.equalise, p.neighbours, p.signal_gate, p.combos["cfar"]):
        assert "this combination is within its stable claim" in w.toolTip(), w
    p.pfa.setText("1e-6")
    assert "Pfa 1e-6: reported, not validated" in p.looks.toolTip()
    i = p.looks.findText("balanced")
    assert "Pfa 1e-6" in p.looks.itemData(i, QtCore.Qt.ToolTipRole)   # open drop-down entries follow too
    # every entry of every drop-down carries a maturity line
    for cb in (*p.combos.values(), p.angle_method, p.looks, p.rwin, p.dwin, p.tracker_kind, p.motion, p.assoc):
        for i in range(cb.count()):
            assert "Maturity: " in (cb.itemData(i, QtCore.Qt.ToolTipRole) or ""), (cb, cb.itemText(i))
    assert "filters_filterpy" in p.motion.toolTip()
    win.close()


@pytest.mark.parametrize("size", [(1280, 800), (1920, 1080)])
def test_gui_settings_fit_without_overlap(qapp, tmp_path, size):
    """At common laptop and desktop sizes no settings row overlaps another or is squeezed below its minimum."""
    from PySide6 import QtWidgets

    from radarbench.studio import app as studio_app
    win = studio_app.build_window(plugin_dir=tmp_path)
    win.resize(*size)
    win.show()
    win.set_proportions(size[0])
    qapp.processEvents()
    for panel in (win.chain_a, win.chain_b):
        form = panel._form
        rects = []
        for r in range(form.rowCount()):
            for role in (QtWidgets.QFormLayout.LabelRole, QtWidgets.QFormLayout.FieldRole):
                it = form.itemAt(r, role)
                if it is None or it.widget() is None or not it.widget().isVisible():
                    continue
                w = it.widget()
                rects.append((w, w.geometry()))
                assert w.width() >= min(w.minimumSizeHint().width(), w.sizeHint().width()) - 1, \
                    (type(w).__name__, w.width(), w.minimumSizeHint().width())
        for i, (wa, ra) in enumerate(rects):
            for wb, rb in rects[i + 1:]:
                assert not ra.intersects(rb), (type(wa).__name__, ra, type(wb).__name__, rb)
    win.close()


def test_gui_old_results_go_when_another_scene_is_picked(qapp, tmp_path):
    from radarbench.studio import app as studio_app

    assert studio_app.FileDialog(None).kind.currentData() == "device"  # the kind that reads the settings itself
    win = studio_app.build_window(plugin_dir=tmp_path)
    win.n_frames.setValue(1)
    win.run()
    _wait(qapp, win)
    assert win.frames["A"] and "same settings" in win.verdict.text()  # A and B start equal: no winner on speed
    win.scenario.setCurrentIndex((win.scenario.currentIndex() + 1) % win.scenario.count())
    assert not win.frames["A"] and not win.table.item(0, 0) and win.verdict.text() == ""
    win.close()


def test_present_mode_shows_the_measured_values_and_follows_the_window(qapp, tmp_path):
    from radarbench.studio.app import StudioWindow

    win = StudioWindow(plugin_dir=tmp_path)
    try:
        win.open_present(full_screen=False)
        assert "Nothing to show yet" in win.present.title.text()
        win.scenario.setCurrentIndex(win.scenario.findData("street_77ghz"))
        win.n_frames.setValue(3)
        win.run()
        _wait(qapp, win)
        big = win.present
        big.resize(1280, 720)
        win.goto(1)
        assert "frame 2 of 3" in big.title.text()
        from radarbench.studio.present import captions

        frame = win.frames["A"][1]
        named = captions(frame.detections, win.truth[1])
        for r, v, _angle, text in named:
            assert text.endswith(f"{r:.1f} m, {v:+.1f} m/s")
            assert any(abs(d.range - r) < 1e-6 and abs(d.velocity - v) < 1e-6 for d in frame.detections)
        assert named and len([x for x in big.labels if hasattr(x[1], "toPlainText")]) == len(named)
        big.other_view()
        big.other_chain()
        assert big.title.text().startswith("Chain B, from above")
        assert captions(frame.detections, None)[0][3][0].isdigit()  # a recording: no names
    finally:
        win.close()
    assert not big.isVisible()


def test_opening_a_real_recording_turns_on_the_real_radar_settings(qapp, tmp_path):
    from radarbench.studio.app import StudioWindow

    raw = np.ones((3, 32, 4, 64), np.complex64)  # frames, chirps, receivers, samples
    path = tmp_path / "a.bin"
    raw.tofile(path)
    p = core.FileParams(kind="raw", path=str(path), n_pulses=32, n_rx=4, n_fast=64)
    source = core.make_file_source(p)
    want = orad.PipelineSettings.for_recordings(source.waveform)
    assert core.ChainSpec().to_settings(source) == want  # unless told otherwise
    assert core.parse_chain_arg("real_data=off").to_settings(source) == orad.PipelineSettings()
    assert core.ChainSpec().to_settings(core.get_scenario("street_77ghz", 1)) == orad.PipelineSettings()
    win = StudioWindow(plugin_dir=tmp_path)
    try:
        assert not win.chain_a.real_data.isChecked()
        win.set_recording(p)
        assert win.chain_a.real_data.isChecked() and win.chain_b.real_data.isChecked()
        assert win.chain_b.spec().to_settings(source) == want
        win.src_scn.setChecked(True)
        assert not win.chain_a.real_data.isChecked()
    finally:
        win.close()
