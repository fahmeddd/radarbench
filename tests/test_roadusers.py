"""Road users (radarbench.roadusers): the steps on made-up points with known answers, and the evidence on RadarScenes
(docs/validation.md, section 20; bar in ``tests/evidence/roadusers/bar.json``)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from radarbench import roadusers as ru  # noqa: E402
from radarbench.validation import radarscenes_auto as rs  # noqa: E402

HERE = Path(__file__).parent


def scene(seed=0, seconds=4.0):
    """A car (8 points, 10 m/s away along y) and a walker (2 points, 1.4 m/s across the view at 45 deg), 5 scans a
    window, and wind-blown clutter."""
    r = np.random.default_rng(seed)
    out = {k: [] for k in ru.COLUMNS}
    lab = []
    for t in np.arange(0.01, seconds, 0.04):
        for x0, y0, vx, vy, n, spread, rcs, c in ((0, 20, 0, 10, 8, 1.0, 10, 0), (15, 15, -1.4, 0, 2, 0.2, -8, 3)):
            x, y = x0 + vx * t + r.normal(0, spread / 2, n), y0 + vy * t + r.normal(0, spread / 2, n)
            b = np.arctan2(y, x)
            for k, v in zip(
                ru.COLUMNS,
                (
                    np.full(n, t),
                    np.ones(n),
                    np.hypot(x, y),
                    b,
                    r.normal(rcs, 1, n),
                    vx * np.cos(b) + vy * np.sin(b),
                    x,
                    y,
                ),
            ):
                out[k].append(v)
            lab += [c] * n
        x, y = r.uniform(-40, 40), r.uniform(5, 60)
        for k, v in zip(ru.COLUMNS, (t, 1, np.hypot(x, y), np.arctan2(y, x), -15.0, r.choice([0.1, 0.4]), x, y)):
            out[k].append(np.atleast_1d(v))
        lab.append(ru.BACKGROUND)
    return {k: np.concatenate(v).astype(float) for k, v in out.items()}, np.array(lab)


def test_groups_need_both_nearness_and_alike_speed():
    p = np.array([[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0], [0, 0.5, 5.0], [9, 9, 0]])
    assert ru._components(p, 1.5).tolist() == [0, 0, 0, 1, 2]


def test_a_car_and_a_walker_are_followed_as_two_tracks():
    p, lab = scene()
    q = ru.prepare(p)
    n = ru.count_labels(q.clusters, lab)
    for c in (0, 3):
        own = n[:, c] > 0
        assert np.all(n[own][:, c] >= 0.9 * n[own].sum(axis=1))
        ids, k = np.unique(q.track[own], return_counts=True)
        assert k.max() / own.sum() > 0.9, "one object, one track"
    speed = q.x[:, 25 + 26]  # from positions
    last = np.flatnonzero(n[:, 0] > 0)[-1]
    assert speed[last] == pytest.approx(10, abs=1.5)
    assert np.all(q.clusters.of_point[np.abs(p["speed"]) < 0.3] == -1)


def test_nothing_from_the_future_is_used():
    """Cut the recording short: everything about the windows before the cut stays exactly the same."""
    p, _ = scene(1)
    cut = p["time"] < 2.0
    short, full = ru.prepare({k: v[cut] for k, v in p.items()}), ru.prepare(p)
    n = np.searchsorted(short.clusters.window, short.clusters.window.max())  # the last window may be incomplete
    assert n > 10
    np.testing.assert_array_equal(short.x[:n], full.x[:n])
    np.testing.assert_array_equal(short.track[:n], full.track[:n])
    lp = np.random.default_rng(0).normal(size=(len(full.x), 6))
    np.testing.assert_array_equal(ru.smooth(lp[:n], full.track[:n]), ru.smooth(lp, full.track)[:n])


def test_bad_values_and_an_untrained_model_are_handled():
    p, _ = scene(3)
    p["x"][5] = np.nan
    assert ru.moving_clusters(p).of_point[5] == -1
    with pytest.raises(RuntimeError, match="not trained"):
        ru.RoadUserClassifier().predict(p)
    p["time"][0] = np.nan
    with pytest.raises(ValueError, match="time"):
        ru.moving_clusters(p)


def test_macro_f1_counts_every_moving_class_the_same():
    m = np.zeros((6, 6))
    m[0, 0], m[1, 1], m[2, 2], m[3, 3], m[4, 3], m[5, 5] = 1000, 10, 10, 10, 10, 1e6
    f, mean = ru.macro_f1(m)
    assert f.tolist() == pytest.approx([1, 1, 1, 2 / 3, 0, 1])
    assert mean == pytest.approx((3 + 2 / 3) / 5)


def test_learns_and_saves(tmp_path):
    pytest.importorskip("lightgbm")
    train = [scene(s) for s in range(2, 6)]
    m = ru.RoadUserClassifier(rounds=30, params={"min_data_in_leaf": 5, "num_leaves": 7, "learning_rate": 0.2})
    m.fit([a for a, _ in train], [b for _, b in train])
    p, lab = scene(9)
    got = m.predict(p)
    assert np.mean(got[lab == 0] == 0) > 0.95 and np.mean(got[lab == 3] == 3) > 0.9
    assert np.all(got[np.abs(p["speed"]) < 0.3] == ru.BACKGROUND)
    m.save(tmp_path / "m.txt")
    np.testing.assert_array_equal(ru.RoadUserClassifier.load(tmp_path / "m.txt").predict(p), got)


def test_the_verdict_follows_from_the_stored_scores():
    """No data needed: the stored exam scores against the committed bar."""
    d = json.loads((HERE / "evidence/roadusers/results.json").read_text())
    got = rs.judge(d["exam"])
    assert len(got) == d["rules"] == 23 and not d["failed"]
    assert all(v[1] for v in got), [v for v in got if not v[1]]


def _recordings():
    root = Path(os.environ.get("RADARBENCH_DATA_DIR", "/nonexistent"))
    base = root / "radarscenes" / "RadarScenes" / "data"
    if not (base / "sequences.json").is_file():
        pytest.skip("needs radarscenes/RadarScenes/data under RADARBENCH_DATA_DIR")
    seqs = json.loads((base / "sequences.json").read_text())["sequences"]
    sensors = {int(v["id"]): v["yaw"] for v in json.loads((base / "sensors.json").read_text()).values()}

    def path(s):
        small = root / "radarscenes_moving" / f"{s}.npz"
        return small if small.is_file() else base / s / "radar_data.h5"

    train = [s for s, v in seqs.items() if v["category"] == "train"]
    exam = [s for s, v in seqs.items() if v["category"] != "train"]
    if len(train) != 130 or not all(path(s).is_file() for s in train + exam):
        pytest.skip(
            "needs all 158 RadarScenes recordings (radar_data.h5, or reduced .npz files in radarscenes_moving/)"
        )
    return train, exam, sensors, path


@pytest.mark.realdata
@pytest.mark.skipif(
    os.environ.get("RADARBENCH_RUN_LONG") != "1", reason="set RADARBENCH_RUN_LONG=1 (about an hour, 6 GB of memory)"
)
def test_train_on_130_and_score_the_28():
    """Trains the classifier from nothing on the 130 training recordings and scores the 28 others: the stored
    numbers, within 0.02 (the trees differ a little from one LightGBM version to the next)."""
    pytest.importorskip("lightgbm")
    train, exam, sensors, path = _recordings()
    prepared, labels = [], []
    for s in sorted(train, key=lambda v: int(v[9:])):
        d = rs.load(path(s))
        prepared.append(ru.prepare(rs.points(d, sensors)))
        labels.append(rs.labels(d))
    m = ru.RoadUserClassifier().fit([None] * len(train), labels, prepared)
    del prepared
    scored = {}
    for s in exam:
        d = rs.load(path(s))
        scored[s] = rs.score_recording(d, m.predict(rs.points(d, sensors)), sensors)
    got, want = (
        rs.summary(scored, n_boot=200),
        json.loads((HERE / "evidence/roadusers/results.json").read_text())["exam"],
    )
    assert got["objects"] == want["objects"] and got["points"] == want["points"]
    assert got["macro_f1"]["value"] == pytest.approx(want["macro_f1"]["value"], abs=0.02)
    assert got["f1"]["value"] == pytest.approx(want["f1"]["value"], abs=0.04)
    assert got["object_accuracy"]["value"] == pytest.approx(want["object_accuracy"]["value"], abs=0.03)
    assert got["speed"]["median_abs_mps"]["value"] == pytest.approx(want["speed"]["median_abs_mps"]["value"], abs=1e-3)
