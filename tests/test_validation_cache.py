"""The opt-in detection cache of the real-data checks (radarbench.validation._cache).

The cache may only ever save time: a run with it must give *bit-identical* results to a run without
it, and any change to the inputs, the settings or the code must make it recompute. These tests check
that on small synthetic recordings written in the two datasets' file formats (no real data needed).
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

import radarbench as rb
from radarbench.detection import Detection
from radarbench.validation import _cache as K
from radarbench.validation import carrada as CA
from radarbench.validation import raw_adc_awr1843 as G

scipy_io = pytest.importorskip("scipy.io")


# ------------------------------------------------------------------------------------- helpers

def same(a, b, where="out"):
    """Exact equality: arrays by their bytes, floats by value and type (NaN equals NaN)."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), where
        for k in a:
            same(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), where
    elif isinstance(a, float):
        assert type(a) is type(b), where
        assert (math.isnan(a) and math.isnan(b)) or (a == b and math.copysign(1, a) == math.copysign(1, b)), \
            (where, a, b)
    else:
        assert type(a) is type(b) and a == b, (where, a, b)


def entries(root):
    return sorted(p for p in root.rglob("*.npz"))


@pytest.fixture
def count_pipeline(monkeypatch):
    """Counts RadarPipeline.process calls (patched on the class, which is not part of the key)."""
    calls = {"n": 0}
    orig = rb.RadarPipeline.process

    def process(self, *a, **kw):
        calls["n"] += 1
        return orig(self, *a, **kw)

    monkeypatch.setattr(rb.RadarPipeline, "process", process)
    return calls


@pytest.fixture
def gao_seq(tmp_path):
    """Six raw ADC frames in the AWR1843 dataset's .mat layout: two moving point targets plus noise."""
    d = tmp_path / "seq" / "radar_raw_frame"
    d.mkdir(parents=True)
    rng = np.random.default_rng(1)
    n = np.arange(128)[None, None, :]
    chirp = np.arange(510)[None, :, None]
    for k in range(6):
        cube = (rng.standard_normal((4, 510, 128)) + 1j * rng.standard_normal((4, 510, 128))) * 0.5
        for rbin, fd, az in ((30 + 0.4 * k, 0.04, 12.0), (61 - 0.3 * k, -0.07, -25.0)):
            v = np.arange(8).reshape(2, 4)            # virtual element = tx * 4 + rx
            for tx in range(2):
                ph = np.exp(1j * np.pi * v[tx][:, None, None] * np.sin(np.radians(az)))
                tone = np.exp(2j * np.pi * (rbin * n / 128 + fd * chirp))
                cube[:, tx::2, :] += 8 * ph * tone[:, tx::2, :]
        adc = cube.reshape(4, 255, 2, 128).transpose(3, 1, 0, 2)   # (samples, loops, rx, tx)
        scipy_io.savemat(d / f"{k:06d}.mat", {"adcData": adc})
    return d.parent


@pytest.fixture
def carrada_seq(tmp_path):
    """Twelve CARRADA-style range-Doppler maps (stored range x Doppler) with one labelled mover."""
    seq = tmp_path / "2020-01-01-00-00-00"
    (seq / "range_doppler_raw").mkdir(parents=True)
    (seq / "annotations" / "box").mkdir(parents=True)
    rng = np.random.default_rng(2)
    boxes = {}
    for k in range(12):
        p = rng.gamma(20, 1 / 20, (64, 256)) * 1e3     # Doppler x range, linear power, 20 looks averaged
        d, ri = 40, 200 - 2 * k                         # range index reversed: 200 - 2k = closing in
        p[d - 1:d + 2, ri - 1:ri + 2] += 3e5
        p[20, 60] += 1e5                                # an unlabelled echo: a "false" track
        np.save(seq / "range_doppler_raw" / f"{k:06d}.npy", p.T)
        boxes[str(k)] = {"boxes": [[ri - 2, d - 2, ri + 2, d + 2]], "labels": [1]}
    (seq / "annotations/box/range_doppler_light.json").write_text(json.dumps(boxes))
    return seq


def chain(seq):
    r = G.run_chain(seq, cluster={"uncertainty": "spread"}, tracker=G.ROBUST_TRACKER)
    return {"detections": r.detections, "tracks": r.tracks}


def carrada(seq):
    # pfa 1e-6: few noise detections, so the tracker (not under test here) stays quick
    return {"quality": CA.track_quality(seq, n_integrated=20, pfa=1e-6),
            "sequence": CA.track_sequence(seq, cluster={}, n_integrated=20, pfa=1e-6)}


# --------------------------------------------------------------------------------------- tests

def test_off_by_default(monkeypatch, gao_seq, tmp_path, count_pipeline):
    monkeypatch.delenv(K.ENV_VAR, raising=False)
    assert K.cache_dir() is None
    chain(gao_seq)
    chain(gao_seq)
    assert count_pipeline["n"] == 12                   # every frame computed on both runs
    assert entries(tmp_path) == []                     # and nothing written anywhere


def test_run_chain_cold_and_warm_identical(monkeypatch, gao_seq, tmp_path, count_pipeline):
    monkeypatch.delenv(K.ENV_VAR, raising=False)
    ref = chain(gao_seq)
    assert sum(len(v) for v in ref["tracks"].values()) > 0 and sum(len(v) for v in ref["detections"].values()) > 0
    monkeypatch.setenv(K.ENV_VAR, str(tmp_path / "cache"))
    cold = chain(gao_seq)
    assert count_pipeline["n"] == 12 and len(entries(tmp_path / "cache")) == 1
    warm = chain(gao_seq)
    assert count_pipeline["n"] == 12                   # warm run: no pipeline call at all
    same(ref, cold)
    same(ref, warm)
    # Another use of the same detections (no grouping, no tracker) reuses the entry, still exactly.
    hit = G.run_chain(gao_seq, track=False).detections
    assert count_pipeline["n"] == 12
    monkeypatch.delenv(K.ENV_VAR)
    same(G.run_chain(gao_seq, track=False).detections, hit)


def test_carrada_tracking_cold_and_warm_identical(monkeypatch, carrada_seq, tmp_path):
    monkeypatch.delenv(K.ENV_VAR, raising=False)
    ref = carrada(carrada_seq)
    assert ref["quality"]["pedestrian"]["boxes"] == 12 and ref["quality"]["pedestrian"]["tracked_all"] > 0.5
    monkeypatch.setenv(K.ENV_VAR, str(tmp_path / "cache"))
    cold = carrada(carrada_seq)
    assert len(entries(tmp_path / "cache")) == 1      # both harnesses share one entry
    from radarbench import cfar
    calls = {"n": 0}
    orig = cfar.ca_cfar_2d

    def counted(*a, **kw):
        calls["n"] += 1
        return orig(*a, **kw)

    monkeypatch.setattr(cfar, "ca_cfar_2d", counted)
    warm = carrada(carrada_seq)
    assert calls["n"] == 0                             # warm run: no CFAR at all
    same(ref, cold)
    same(ref, warm)


def test_setting_change_misses(monkeypatch, gao_seq, tmp_path, count_pipeline):
    monkeypatch.setenv(K.ENV_VAR, str(tmp_path / "cache"))
    G.run_chain(gao_seq, track=False)
    G.run_chain(gao_seq, track=False, settings=rb.PipelineSettings(pfa=1e-5))
    assert count_pipeline["n"] == 12 and len(entries(tmp_path / "cache")) == 2
    G.run_chain(gao_seq, track=False, settings=rb.PipelineSettings(pfa=1e-5))   # now a hit
    G.run_chain(gao_seq, track=False, max_frames=4)                             # other frames: a miss
    assert count_pipeline["n"] == 16


def test_code_change_misses(monkeypatch, gao_seq, carrada_seq, tmp_path, count_pipeline):
    monkeypatch.setenv(K.ENV_VAR, str(tmp_path / "cache"))
    G.run_chain(gao_seq, track=False)
    G.run_chain(gao_seq, track=False)
    assert count_pipeline["n"] == 6
    # Any change to the package source (e.g. the CFAR or angle modules) changes the key.
    monkeypatch.setattr(K, "package_digest", lambda: "edited")
    G.run_chain(gao_seq, track=False)
    assert count_pipeline["n"] == 12
    # So does a module constant that a harness's detection function uses (followed through globals).
    frames = list(range(12))
    key = lambda: K.entry_key("t", [(k, carrada_seq / "range_doppler_raw" / f"{k:06d}.npy") for k in frames],  # noqa: E731
                              {"pfa": 1e-3}, (CA._map_detections, CA.detections, CA.read_map, CA.axes))
    k0 = key()
    monkeypatch.setitem(CA.CONVENTIONS, "zero_doppler_bin", 31)    # used by axes()
    k1 = key()
    monkeypatch.setattr(CA, "ZERO_ROWS", slice(30, 35))            # used by detections()
    k2 = key()
    assert len({k0, k1, k2}) == 3


def test_input_change_misses(monkeypatch, gao_seq, tmp_path, count_pipeline):
    monkeypatch.setenv(K.ENV_VAR, str(tmp_path / "cache"))
    G.run_chain(gao_seq, track=False)
    f = gao_seq / "radar_raw_frame" / "000003.mat"
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))    # "edited" a frame file
    G.run_chain(gao_seq, track=False)
    assert count_pipeline["n"] == 12


def test_detection_round_trip_is_exact():
    dets = [Detection(1.5, -0.0, float("nan"), 12.25, 1e-30, 7, -3, 0.0, None, np.float64(0.1), None,
                      np.float32(0.7)),
            Detection(np.nextafter(2.0, 3.0), 1e308, -90.0, -5.0, 3.0, np.int64(2**52), 0, 1.0, 4.5, 0.01, 0.02, 0.3)]
    back = K.decode(*K.encode(dets))
    for a, b in zip(dets, back):
        for name in a.__dataclass_fields__:
            x, y = getattr(a, name), getattr(b, name)
            assert type(x) is type(y), name
            assert x is None or np.asarray(x).tobytes() == np.asarray(y).tobytes(), name


def test_unhashable_settings_bypass_the_cache(monkeypatch, tmp_path):
    monkeypatch.setenv(K.ENV_VAR, str(tmp_path / "cache"))
    calls = []
    out = list(K.frame_detections("t", [(0, __file__)], lambda k: calls.append(k) or [], params={"x": object()}))
    assert out == [(0, [])] and calls == [0] and entries(tmp_path) == []
    with pytest.raises(K.Uncacheable):
        K.encode([Detection(1.0, 0.0, 0.0, 0.0, 1.0, 2**60 + 1, 0)])   # an int a float64 cannot hold


def test_partial_run_saves_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv(K.ENV_VAR, str(tmp_path / "cache"))
    gen = K.frame_detections("t", [(0, __file__), (1, __file__)], lambda k: [])
    next(gen)
    gen.close()
    assert entries(tmp_path) == []


def test_unrelated_plugins_do_not_switch_the_cache_off(monkeypatch, gao_seq, tmp_path, count_pipeline):
    """A stage registered elsewhere (here one that cannot be hashed) only matters if this run can use it:
    under its own name it is ignored; under a name the settings select, the run skips the cache."""
    from radarbench import registry

    class Opaque:                                       # a callable with no source code to hash
        def __call__(self, power, ctx):
            return power > np.inf

    monkeypatch.setenv(K.ENV_VAR, str(tmp_path / "cache"))
    registry.register("cfar", "_cache_test_opaque", Opaque())
    try:
        G.run_chain(gao_seq, track=False)
        G.run_chain(gao_seq, track=False)
        assert count_pipeline["n"] == 6 and len(entries(tmp_path / "cache")) == 1
        G.run_chain(gao_seq, track=False, settings=rb.PipelineSettings(cfar_method="_cache_test_opaque"))
        assert count_pipeline["n"] == 12 and len(entries(tmp_path / "cache")) == 1
    finally:
        registry.unregister("cfar", "_cache_test_opaque")


def test_ready_tracker_object_cold_and_warm_identical(monkeypatch, gao_seq, carrada_seq, tmp_path, count_pipeline):
    """The key covers the detection stages only, so a ready tracker object (here Stone Soup's) gets the
    same detections from the cache as without it, and therefore the same tracks."""
    pytest.importorskip("stonesoup")
    from radarbench.tracking_stonesoup import StoneSoupTracker

    def ss_chain():
        r = G.run_chain(gao_seq, cluster={"uncertainty": "spread"}, tracker=StoneSoupTracker(
            sigma_a=2.0, range_std=0.1, angle_std_deg=1.0, velocity_std=0.1, min_points=3))
        return {"detections": r.detections, "tracks": r.tracks}

    def ss_carrada():
        return CA.track_quality(carrada_seq, n_integrated=20, pfa=1e-6, tracker=StoneSoupTracker(
            sigma_a=2.0, range_std=0.1, velocity_std=0.2, use_angle=False, min_points=3))

    monkeypatch.delenv(K.ENV_VAR, raising=False)
    ref, ref_c = ss_chain(), ss_carrada()
    assert sum(len(v) for v in ref["tracks"].values()) > 0
    monkeypatch.setenv(K.ENV_VAR, str(tmp_path / "cache"))
    cold, cold_c = ss_chain(), ss_carrada()
    n_cold = count_pipeline["n"]
    warm, warm_c = ss_chain(), ss_carrada()
    assert count_pipeline["n"] == n_cold               # warm run: no pipeline call at all
    same(ref, cold)
    same(ref, warm)
    same(ref_c, cold_c)
    same(ref_c, warm_c)


def _module(tmp_path, monkeypatch, name, body):
    import importlib
    import sys
    d = tmp_path / "mods"
    d.mkdir(exist_ok=True)
    (d / f"{name}.py").write_text(body)
    monkeypatch.syspath_prepend(str(d))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)   # so a reload reads the edited source
    importlib.invalidate_caches()
    return importlib.import_module(name)


def test_module_edited_on_disk_after_import_is_hashed_as_loaded(monkeypatch, tmp_path):
    """The key describes the code that runs (in memory), not the file on disk. Editing a module after
    import must neither save the old code's result under the new source's key nor read it back once the
    new code is loaded."""
    import importlib
    monkeypatch.setenv(K.ENV_VAR, str(tmp_path / "cache"))
    mod = _module(tmp_path, monkeypatch, "_rb_cache_probe_mod", "def det(k):\n    return 1.0\n")
    frame = tmp_path / "frame0.bin"
    frame.write_bytes(b"x")
    calls = []

    def run():
        def compute(k):
            calls.append(k)
            return [Detection(mod.det(k), 0.0, 0.0, 0.0, 0.0, 0, 0)]
        return [d.range for _, ds in K.frame_detections("probe", [(0, frame)], compute, code=(mod.det,)) for d in ds]

    assert run() == [1.0] and len(calls) == 1
    (Path(mod.__file__)).write_text("def det(k):\n    return 22.0\n")   # edited, not reloaded
    assert run() == [1.0] and len(calls) == 1      # still the old code in memory: its own entry, right
    mod = importlib.reload(mod)                    # what a fresh process would load
    assert run() == [22.0] and len(calls) == 2     # a miss: the old result is never read back
    assert run() == [22.0] and len(calls) == 2
    assert len(entries(tmp_path / "cache")) == 2


def test_package_file_newer_than_import_turns_the_cache_off(monkeypatch, gao_seq, tmp_path, count_pipeline):
    """A RadarBench file changed after ``import radarbench`` may differ from the code in memory, so the
    disk-based package hash cannot be trusted: no entry is read or written."""
    monkeypatch.setenv(K.ENV_VAR, str(tmp_path / "cache"))
    G.run_chain(gao_seq, track=False)
    assert len(entries(tmp_path / "cache")) == 1
    monkeypatch.setattr(rb._import_time, "IMPORT_TIME_NS", 0)  # as if every package file was edited after import
    with pytest.raises(K.Uncacheable):
        K.package_digest()
    G.run_chain(gao_seq, track=False)
    assert count_pipeline["n"] == 12                # computed again, not read
    assert len(entries(tmp_path / "cache")) == 1    # and nothing new written


def test_unknown_global_types_are_uncacheable(monkeypatch, tmp_path):
    mod = _module(tmp_path, monkeypatch, "_rb_cache_probe_glob",
                  "import functools\nclass Thing:\n    pass\nSCALE = functools.partial(Thing)\nOBJ = Thing()\n"
                  "def a(k):\n    return SCALE\ndef b(k):\n    return OBJ\n")
    for fn in (mod.a, mod.b):
        with pytest.raises(K.Uncacheable):
            K.entry_key("t", [], code=(fn,))


def test_failed_save_leaves_no_temporary_file(monkeypatch, tmp_path):
    def boom(*a, **kw):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(K.np, "savez", boom)
    with pytest.raises(RuntimeError):
        K._save(tmp_path / "c" / "x.npz", [0], [K.encode([])], len(K._fields()[1]))
    assert list((tmp_path / "c").iterdir()) == []


def test_code_hash_does_not_depend_on_reference_counts_or_hash_seed():
    """On Python 3.10/3.11 ``marshal.dumps`` of a code object changes with reference counts, which once made
    a warm run miss the cache. The hash must be the same however many references the constants have."""
    from radarbench.validation import _cache as C

    def f(x):
        return [x, "abc", (1, 2), x in {"p", "q", "r"}, lambda y: y + 1.5]

    before = C._code(f)
    extra_refs = [f.__code__.co_consts for _ in range(10)] + list(f.__code__.co_consts) * 3
    assert C._code(f) == before and extra_refs
