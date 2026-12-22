"""RadarBench on real recordings (radarbench.validation).

The geometry/parsing checks always run. The real-data checks need the public
datasets (not bundled; see docs/validation.md) under RADARBENCH_DATA_DIR:

    $RADARBENCH_DATA_DIR/radarscenes/RadarScenes/data/{sensors.json, sequence_*/}
    $RADARBENCH_DATA_DIR/kth_saab/data_SAAB_SIRS_77GHz_FMCW.mat
    $RADARBENCH_DATA_DIR/glasgow848/x/<the 7 sub-dataset folders>

and are skipped when a dataset is missing. Thresholds sit well inside what
the full runs in docs/validation.md measured, so they catch regressions, not noise.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from radarbench.validation import data_paths, error_stats, per_class_scores
from radarbench.validation import glasgow as G
from radarbench.validation import kth_saab as K
from radarbench.validation import radarscenes as RS

PATHS = data_paths()
DATA_DIR = os.environ.get("RADARBENCH_DATA_DIR")
GLASGOW_DIR = Path(DATA_DIR) / "glasgow848" / "x" if DATA_DIR else None
HAVE_GLASGOW = bool(GLASGOW_DIR and GLASGOW_DIR.is_dir() and any(GLASGOW_DIR.glob("1 *")))

needs_radarscenes = pytest.mark.skipif(not PATHS["radarscenes_sequences"],
                                       reason="RadarScenes not found under RADARBENCH_DATA_DIR")
needs_kth = pytest.mark.skipif(PATHS["kth_saab"] is None, reason="KTH/SAAB .mat not found under RADARBENCH_DATA_DIR")
needs_glasgow = pytest.mark.skipif(not HAVE_GLASGOW, reason="Glasgow 848 data not found under RADARBENCH_DATA_DIR")


# ----------------------------------------------------------------------------- always run


def test_sensor_velocity_truth_geometry():
    # forward-looking radar on a car driving straight at 10 m/s: all motion along boresight
    v = RS.sensor_velocity_truth(10.0, 0.0, {"x": 3.66, "y": 0.0, "yaw": 0.0})[0]
    assert np.allclose(v, [0.0, 10.0])
    # right-looking radar (yaw -90 deg): the car moves towards the radar's left = -x in RadarBench
    v = RS.sensor_velocity_truth(10.0, 0.0, {"x": 3.66, "y": -0.87, "yaw": -math.pi / 2})[0]
    assert np.allclose(v, [-10.0, 0.0], atol=1e-12)
    # pure turn (omega = 1 rad/s) of a forward radar 2 m ahead of the axle: it moves left at 2 m/s
    v = RS.sensor_velocity_truth(0.0, 1.0, {"x": 2.0, "y": 0.0, "yaw": 0.0})[0]
    assert np.allclose(v, [-2.0, 0.0])


def test_vehicle_mounts_convention():
    # RadarScenes car frame (x forward, y left) -> RadarBench vehicle frame (x right, y forward)
    m = RS.vehicle_mounts({1: {"x": 3.663, "y": -0.873, "yaw": -1.484}})[1]
    assert (m.x, m.y, m.yaw) == (0.873, 3.663, -1.484)


def test_name_parsing_and_label_maps():
    assert G.parse_name("5P14A05R03.dat") == {"activity": 4, "person": 14, "repeat": 3}
    assert G.parse_name("1P53A1R01.dat") == {"activity": 0, "person": 53, "repeat": 1}
    assert G.parse_name("3P03A02R1.dat") is None          # leading digit disagrees with A02
    assert G.parse_name("4P64A04R3 - Copy.dat") is None   # duplicate file
    assert [K.label_to_class(s) for s in ("human_walk", "heron", "D4", "CR", "seagull and black-headed gull")] == \
        [0, 1, 2, 3, 1]
    assert RS.MAIN_MAP[7] == RS.MAIN_CLASSES.index("pedestrian")


def test_data_paths_missing(tmp_path):
    p = data_paths(tmp_path)
    assert p["radarscenes"] is None and p["kth_saab"] is None and p["radarscenes_sequences"] == []


def test_metrics_helpers():
    s = error_stats([1.0, -1.0, np.nan, 3.0])
    assert s["n"] == 3 and math.isclose(s["bias"], 1.0) and math.isclose(s["rms"], math.sqrt(11 / 3))
    cm = np.array([[8, 2], [1, 9]])
    sc = per_class_scores(cm, ("a", "b"))
    assert math.isclose(sc["a"]["recall"], 0.8) and math.isclose(sc["b"]["precision"], 9 / 11)
    assert math.isclose(sc["_balanced_accuracy"], 0.85)


# ----------------------------------------------------------------------------- RadarScenes


@pytest.fixture(scope="module")
def rs_first():
    seq = RS.load_sequence(PATHS["radarscenes_sequences"][0])
    return seq, RS.load_sensors(PATHS["radarscenes"])


@pytest.mark.realdata
@needs_radarscenes
def test_radarscenes_frames_match_dataset_compensation(rs_first):
    """The dataset's own ego compensation implies an ego velocity per scan; it must match
    our odometry -> sensor transform (this checks frames, signs and mounting)."""
    seq, sensors = rs_first
    res = RS.ego_velocity_validation(seq, sensors, max_scenes=600)
    assert res["dataset_implied_vs_odometry"]["p50_abs"] < 0.02
    assert res["dataset_implied_vs_odometry"]["p95_abs"] < 0.05


@pytest.mark.realdata
@needs_radarscenes
def test_radarscenes_ego_velocity_vs_odometry(rs_first):
    seq, sensors = rs_first
    res = RS.ego_velocity_validation(seq, sensors, max_scenes=1500, odometry_lag_s=-0.12)
    e = res["speed_error_ok"]
    n_ok = res["quality_counts"].get("ok", 0)
    assert n_ok > 0.8 * res["n_scenes"] - res["quality_counts"].get("skipped", 0)
    assert abs(e["bias"]) < 0.05 and e["p50_abs"] < 0.08 and e["p95_abs"] < 0.4
    assert res["speed_outlier_fraction_ok"] < 0.01
    # stationary/moving decisions agree with the dataset's own compensated Doppler
    assert res["stationary_vs_dataset_compensation"]["accuracy"] > 0.95
    assert res["stationary_vs_labels"]["accuracy"] > 0.85


@pytest.mark.realdata
@needs_radarscenes
def test_radarscenes_tracked_and_multi_sensor(rs_first):
    seq, sensors = rs_first
    r = RS.ego_motion_modes(seq, sensors, odometry_lag_s=-0.12, max_scenes=1200)
    ms = r["multi_sensor"]
    assert ms["n_valid"] > 0.8 * r["n_groups"]
    assert ms["speed_error"]["p50_abs"] < 0.05 and ms["outlier_fraction"] < 0.02
    assert r["tracked_accepted"]["speed_error"]["p50_abs"] < 0.05
    assert r["tracked_accepted"]["outlier_fraction"] < 0.02


@pytest.mark.realdata
@needs_radarscenes
def test_radarscenes_cluster_classification_beats_chance():
    X, y, g = [], [], []
    for i, p in enumerate(PATHS["radarscenes_sequences"]):
        c = RS.cluster_dataset(RS.load_sequence(p), window_s=0.5)
        X.append(c["X"])
        y.append(c["y"])
        g.append(c["track"] + 100_000 * i)
    X, y, g = map(np.concatenate, (X, y, g))
    present = [k for k in range(len(RS.MAIN_CLASSES)) if len(np.unique(g[y == k])) >= 3]
    if len(present) < 2:
        pytest.skip("need at least two classes with three objects each")
    keep = np.isin(y, present)
    remap = {k: i for i, k in enumerate(present)}
    yy = np.array([remap[v] for v in y[keep]])
    names = tuple(RS.MAIN_CLASSES[k] for k in present)
    r = K.cross_validate(X[keep], yy, g[keep], class_names=names)
    assert r["scores"]["_balanced_accuracy"] > 1.5 / len(present)


# ----------------------------------------------------------------------------- KTH/SAAB


@pytest.fixture(scope="module")
def kth_table():
    recs = K.load(PATHS["kth_saab"])
    tab = K.recording_table(recs, max_segments=40)
    del recs
    return tab


@pytest.mark.realdata
@needs_kth
def test_kth_doppler_sign_and_velocity(kth_table):
    sign = K.doppler_sign(kth_table["v_body"], kth_table["v_truth"])
    assert sign == -1.0  # the recordings use the opposite phase convention to RadarBench
    m = np.isfinite(kth_table["v_truth"]) & (np.abs(kth_table["v_truth"]) > 1)
    agree = np.mean(np.sign(sign * kth_table["v_body"][m]) == np.sign(kth_table["v_truth"][m]))
    assert agree > 0.95
    rep = K.velocity_report(kth_table, sign)
    cr = rep["corner reflector (static) vs 0 m/s"]
    assert abs(cr["bias"]) < 0.02 and cr["p95_abs"] < 0.1
    assert rep["person"]["p50_abs"] < 0.4


@pytest.mark.realdata
@needs_kth
def test_kth_classification_recording_disjoint(kth_table):
    r = K.cross_validate(kth_table["X"], kth_table["y"], kth_table["group"])
    assert r["scores"]["_balanced_accuracy"] > 0.65
    assert r["scores"]["person"]["recall"] > 0.6 and r["scores"]["bird"]["recall"] > 0.5


# ----------------------------------------------------------------------------- Glasgow


@pytest.mark.realdata
@needs_glasgow
def test_glasgow_header_and_format():
    files = G.list_files(GLASGOW_DIR)
    assert len(files) > 1500
    hdr, ch = G.read_dat(files[0]["path"])
    assert hdr["fc"] == 5.8e9 and math.isclose(hdr["chirp_s"], 1e-3) and hdr["n_samples"] == 128
    assert hdr["bandwidth"] == 4e8 and ch.shape[1] == 128 and ch.shape[0] >= 4000


@pytest.mark.realdata
@needs_glasgow
def test_glasgow_activity_classification_person_disjoint():
    files = [f for f in G.list_files(GLASGOW_DIR) if f["subset_index"] == 1 and f["repeat"] == 1]
    tab = G.feature_table(files)
    r = G.person_disjoint_cv(tab["X"], tab["y"], tab["person"])
    assert r["scores"]["_balanced_accuracy"] > 0.4  # chance = 1/6
    assert r["scores"]["walking"]["recall"] > 0.8


def test_glasgow_sign_positive_is_moving_away():
    """Beat samples written out from the physics, ``exp(+j 2 pi (fc tau + S tau t))`` with ``tau = 2R/c``: a person at
    6 m walking away at 1 m/s must read +1 m/s, and one walking closer -1 m/s."""
    fc, bandwidth, n, pri, c = 5.8e9, 4e8, 128, 1e-3, 299792458.0
    slope, t = bandwidth / pri, np.arange(n) * pri / n
    for v in (1.0, -1.0):
        tau = 2 * (6.0 + v * np.arange(2000)[:, None] * pri) / c
        chirps = np.exp(2j * np.pi * (fc * tau + slope * tau * t))
        spec = G.take_spectrogram({"chirp_s": pri, "fc": fc}, chirps, seconds=2.0)
        assert np.median(G.body_velocity_track(spec)) == pytest.approx(v, abs=0.2)


@pytest.mark.realdata
@needs_glasgow
def test_glasgow_doppler_sign_agrees_with_range_change():
    """Walking takes: over 1 s in which the person's distance clearly changes, Doppler has the sign of that change.
    The distance is the power-weighted range bin, which no Doppler enters."""
    files = [f for f in G.list_files(GLASGOW_DIR) if f["activity"] == 0 and f["repeat"] == 1][:40]
    agree = []
    for f in files:
        hdr, ch = G.read_dat(f["path"])
        rp = np.fft.fft((ch - ch.mean()) * np.hanning(ch.shape[1]), axis=1)[:, 4:40]
        rp = rp - rp.mean(axis=0)
        n = int(round(1.0 / hdr["chirp_s"]))
        lam = G.C / hdr["fc"]
        for s in range(0, len(ch) - n + 1, n):
            p = (np.abs(rp[s:s + n]) ** 2).reshape(10, n // 10, -1).mean(axis=1)
            bins = (p * np.arange(p.shape[1])).sum(axis=1) / p.sum(axis=1)
            rate = np.polyfit(np.arange(10) / 10, bins, 1)[0] * 0.375
            if abs(rate) < 0.4:
                continue
            spec = G.spectrogram(G.slow_time_signal(ch)[s:s + n], hdr["chirp_s"], lam, window_len=128, hop=32)
            agree.append(np.sign(np.median(G.body_velocity_track(spec))) == np.sign(rate))
    assert len(agree) > 60
    assert np.mean(agree) > 0.75, np.mean(agree)  # a flipped sign gives under 0.25
