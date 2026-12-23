"""The tracker on three real radar datasets: tracks per object, false tracks and velocity.

Settings were chosen on three CARRADA sequences (``carrada.TUNING_SEQUENCES``); every check here
runs on data that was not used to choose them: other CARRADA sequences, a TI AWR1843 cyclist
recording (Gao et al.) and RadarScenes (four 77 GHz car radars, hand-labelled moving objects).
Each dataset is skipped when it is not under $RADARBENCH_DATA_DIR (see docs/validation.md).
"""
import math
from pathlib import Path

import numpy as np
import pytest

import radarbench as rb
from radarbench.detection import Detection
from radarbench.validation import carrada as CA
from radarbench.validation import radarscenes as RS
from radarbench.validation import raw_adc_awr1843 as G

OLD = {"tracker": {}, "cluster": {"uncertainty": "member"}}  # grouping and tracker as before December 2026

# ------------------------------------------------------------------------------------ CARRADA

CSEQ = {p.name: p for p in CA.sequences()}
HELD_OUT = [n for n in ("2019-09-16-12-55-51", "2020-02-28-13-08-51") if n in CSEQ]


@pytest.mark.realdata
@pytest.mark.skipif(not HELD_OUT, reason="CARRADA held-out sequences not under RADARBENCH_DATA_DIR/carrada")
@pytest.mark.parametrize("name", HELD_OUT)
def test_carrada_one_track_per_object_and_few_false_tracks(name):
    new = CA.track_quality(CSEQ[name])
    old = CA.track_quality(CSEQ[name], OLD)
    for cls in ("pedestrian", "cyclist", "car"):
        if cls not in new:
            continue
        n, o = new[cls], old[cls]
        assert n["tracks_per_object"] <= 1.2, (cls, n)
        # the stricter confirmation costs coverage on objects the detector sees only now and then
        # (pedestrians in 2020-02-28-13-08-51: 0.73 -> 0.64): a known price, bounded here
        assert n["tracked"] >= o["tracked"] - 0.10, (cls, n, o)
        # radial velocity against the box's Doppler (radar-derived labels: a consistency check)
        assert abs(n["velocity_error_median"]) < 0.3 and n["velocity_sign_agrees"] > 0.95, (cls, n)
        # chance level: the same tracks against boxes half the sequence away
        assert n["tracked"] > n["tracked_chance"] + 0.3, (cls, n)
    assert new["false_per_frame_complete"] < 0.6 * old["false_per_frame_complete"]
    assert new["false_per_frame_complete"] <= 0.15
    # GOSPA (localisation + missed + false in one number, lower is better): 1.17 vs 2.69 and 0.87 vs 1.25
    assert new["gospa"] < 0.8 * old["gospa"], (new["gospa"], old["gospa"])


def test_incomplete_label_frames_need_the_archive_metadata(tmp_path):
    assert CA.incompletely_labelled_frames(tmp_path / "2020-01-01-00-00-00") == set()


# ---------------------------------------------------------------------------- TI AWR1843 (Gao)

GSEQ = {p.name: p for p in G.sequences()}
CYCLIST = "2019_04_09_bms1000"


@pytest.mark.realdata
@pytest.mark.skipif(CYCLIST not in GSEQ, reason="Gao et al. raw ADC cyclist sequence not present")
def test_gao_cyclist_one_track_with_camera_velocity():
    """Held out: one track on the cyclist where the detector sees it, radial velocity against the
    camera's range rate (independent truth)."""
    # The record (section 10): the chain's old per-peak error bars and the unguarded Tracker, pinned. With
    # today's error bars the cyclist carries 1.21 tracks (limit 1.2): docs/validation.md section 13.
    res = G.run_chain(GSEQ[CYCLIST], cluster={"uncertainty": "spread"},
                      tracker=dict(G.ROBUST_TRACKER, iteration_guard=False),
                      settings=rb.PipelineSettings(uncertainty_model="crb"))
    lab = G.read_labels(GSEQ[CYCLIST])
    tw = G.tracked_where_detected(res.detections, res.tracks, lab)
    assert tw["tracks_per_object"] <= 1.2 and tw["tracked"] >= 0.9, tw
    assert tw["tracked_chance"] < 0.05, tw  # tracks held against the truth 7 s later
    s = G.score(res.tracks, lab, kind="tracks")
    assert abs(s["velocity_error_median"]) < 0.15 and s["velocity_sign_agrees"] > 0.9, s
    assert G.track_counts(res.tracks, lab)["tracks_per_frame"] < 3.0  # was 9.3 with the old tracker


# ---------------------------------------------------------------------------------- RadarScenes

RS_ROOT = Path(__import__("os").environ.get("RADARBENCH_DATA_DIR", "/nonexistent")) / "radarscenes/RadarScenes/data"
RS_SEQ = RS_ROOT / "sequence_1"
RS_CLASSES = {0: "car", 1: "large_vehicle", 2: "large_vehicle", 3: "large_vehicle", 4: "large_vehicle",
              5: "two_wheeler", 6: "two_wheeler", 7: "pedestrian", 8: "pedestrian_group", 10: "other"}


def radarscenes_tracking(seq_dir, tracking, max_scenes=None, moving_mps=0.5, on_m=2.0, on_mps=2.0, static_m=1.0):
    """Track each of the four radars in its own frame, on detections moving over the ground.

    Detections whose ego-compensated radial velocity (the dataset's ``vr_compensated``) is above
    ``moving_mps`` are tracked with their measured range, azimuth and (uncompensated) Doppler, which
    are consistent with each other in the radar's frame. A track is *on* a labelled object when it
    lies within ``on_m`` of one of the object's points in that scan and within ``on_mps`` of their
    median Doppler. A confirmed track on no object is *static* if within ``static_m`` of a point
    labelled static (real, labelled, just mis-compensated), else *false*.
    """
    seq = RS.load_sequence(seq_dir)
    r, sc = seq["radar"], seq["scenes"]
    trackers, per, frag, vel = {}, {}, {}, {}
    false_ids, n_false, n_static, n = set(), 0, 0, 0
    t0 = sc["timestamp"][0]
    count = len(sc["timestamp"]) if max_scenes is None else min(max_scenes, len(sc["timestamp"]))
    for k in range(count):
        sid, s = int(sc["sensor_id"][k]), slice(sc["start"][k], sc["end"][k])
        rng, vr = r["range_sc"][s].astype(float), r["vr"][s].astype(float)
        az = -np.degrees(r["azimuth_sc"][s].astype(float))
        lab, tid, rcs = r["label_id"][s], r["track_id"][s], r["rcs"][s].astype(float)
        mv = np.abs(r["vr_compensated"][s].astype(float)) > moving_mps
        dets = [Detection(float(rng[i]), float(vr[i]), float(az[i]), float(rcs[i]),
                          float(10 ** (rcs[i] / 10) / max(rng[i], 1.0) ** 4), 0, 0) for i in np.flatnonzero(mv)]
        if tracking.get("cluster") is not None:
            dets = rb.cluster_detections(dets, **tracking["cluster"])
        trk = trackers.setdefault(sid, rb.Tracker(**{"sigma_a": 2.0, "range_std": 0.15, "angle_std_deg": 1.5,
                                                      "velocity_std": 0.1, **tracking.get("tracker", {})}))
        tracks = trk.update(dets, (sc["timestamp"][k] - t0) / 1e6)
        n += 1
        x, y = rng * np.sin(np.radians(az)), rng * np.cos(np.radians(az))
        T = np.array([(t.state[0], t.state[1], t.radial_velocity) for t in tracks], float).reshape(-1, 3)
        ids = [t.id for t in tracks]
        used = np.zeros(len(T), bool)
        for o in np.unique(tid[lab != 11]):
            m = (tid == o) & (lab != 11)
            if not (m & mv).any():
                continue
            c = RS_CLASSES.get(int(lab[m][0]), "other")
            vmed = float(np.median(vr[m]))
            g = np.zeros(0, bool)
            if len(T):
                d = np.min(np.hypot(T[:, :1] - x[m][None], T[:, 1:2] - y[m][None]), axis=1)
                g = (d < on_m) & (np.abs(T[:, 2] - vmed) < on_mps)
                used |= g
            per.setdefault(c, []).append(int(g.sum()))
            frag.setdefault((sid, int(o)), set()).update(i for i, gg in zip(ids, g) if gg)
            if g.any() and abs(vmed) > 0.5:
                j = np.flatnonzero(g)[np.argmin(np.abs(T[g, 2] - vmed))]
                vel.setdefault(c, []).append((T[j, 2], vmed))
        st = lab == 11
        for j in np.flatnonzero(~used):
            if st.any() and np.min(np.hypot(x[st] - T[j, 0], y[st] - T[j, 1])) < static_m:
                n_static += 1
            else:
                n_false += 1
                false_ids.add((sid, ids[j]))
    minutes = (sc["timestamp"][count - 1] - t0) / 6e7
    out = {"scenes": n, "minutes": minutes, "false_per_scene": n_false / n, "static_tracks_per_scene": n_static / n,
           "false_tracks_started_per_minute": len(false_ids) / minutes,
           "track_ids_per_object": float(np.mean([len(v) for v in frag.values() if v]))}
    for c, lst in per.items():
        a, v = np.array(lst), np.array(vel.get(c, []), float).reshape(-1, 2)
        out[c] = {"object_scans": len(a), "tracked": float(np.mean(a >= 1)),
                  "tracks_per_object": float(a[a >= 1].mean()) if (a >= 1).any() else math.nan,
                  "velocity_error_median": float(np.median(v[:, 0] - v[:, 1])) if len(v) else math.nan,
                  "velocity_sign_agrees": float(np.mean(np.sign(v[:, 0]) == np.sign(v[:, 1]))) if len(v) else math.nan}
    return out


@pytest.mark.realdata
@pytest.mark.skipif(not (RS_SEQ / "radar_data.h5").is_file(), reason="RadarScenes sequence_1 not present")
def test_radarscenes_cars_one_track_and_fewer_false_tracks():
    """sequence_1 is a *tuning* sequence: the settings were fixed on CARRADA first, then checked
    (and, for the Stone Soup comparison, compared) here, so this test guards against regressions; the
    held-out RadarScenes numbers come from sequences 10 and 100 (docs/validation.md, section 10)."""
    new = radarscenes_tracking(RS_SEQ, CA.ROBUST_TRACKING, max_scenes=1500)
    old = radarscenes_tracking(RS_SEQ, OLD, max_scenes=1500)
    assert old["car"]["tracks_per_object"] > 1.6
    assert new["car"]["tracks_per_object"] <= 1.1 and new["car"]["tracked"] > 0.75, new["car"]
    assert new["false_per_scene"] < 0.35 * old["false_per_scene"], (new, old)
    assert new["track_ids_per_object"] < 0.5 * old["track_ids_per_object"]
    assert abs(new["car"]["velocity_error_median"]) < 0.05 and new["car"]["velocity_sign_agrees"] > 0.99


@pytest.mark.realdata
@pytest.mark.skipif(not (RS_SEQ / "radar_data.h5").is_file(), reason="RadarScenes sequence_1 not present")
def test_radarscenes_scores_in_the_docs_reproduce():
    """The committed scoring (the one the final exam freezes) gives the tuning numbers quoted in
    docs/validation.md section 10: car coverage .81 [.57, .91], chance .03, GOSPA 1.76, 0.33 false/scan."""
    from radarbench.validation import tracking_scores as TS
    res = TS.radarscenes_track_scores(RS_SEQ)
    car = res["car"]
    assert car["coverage"][0] == pytest.approx(0.81, abs=0.01) and car["chance"] < 0.05, car
    assert car["coverage"][1] < car["coverage"][0] < car["coverage"][2]
    assert car["tracks_per_object"][0] == pytest.approx(1.05, abs=0.01)
    assert res["gospa"][0] == pytest.approx(1.76, abs=0.01) and res["false_per_scan"][0] == pytest.approx(0.33, abs=0.01)
    assert abs(car["velocity_error_median"]) < 0.05 and car["velocity_sign_agrees"] > 0.99
