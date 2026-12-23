"""Moving radars and the radar's own speed on real recordings (docs/validation.md, section 22; bars
``tests/evidence/moving_radar/bar*.json`` and ``tests/evidence/moving_radar/egomotion_bar.json``)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from radarbench.validation import moving_radar as mr

RESULTS = json.loads((Path(__file__).parent / "evidence/moving_radar/results.json").read_text())


def test_the_verdicts_follow_from_the_stored_scores():
    """No data needed. First bar: platform missed one rule on held-out. Everything later passed."""
    first, second, exam = (RESULTS[k]["scores"] for k in ("held_out_1", "held_out_2", "exam"))
    assert [v[0] for v in mr.judge(first["platform"], "platform") if not v[1]] == ["car: |speed error| median, high"]
    for scores, bar, n in (
        (first["ego"], "ego", 20),
        (second["platform"], "platform2", 12),
        (exam["platform"], "platform2", 26),
        (exam["ego"], "ego", 20),
    ):
        got = mr.judge(scores, bar)
        assert len(got) == n and all(v[1] for v in got), [v for v in got if not v[1]]


def test_the_second_bar_changes_only_the_cars_speed_limit():
    one, two = mr.bar("platform")["rules"], mr.bar("platform2")["rules"]
    assert one["rig"] == two["rig"]
    assert {k: v for k, v in one["car"].items() if k not in ("error_high", "error_each")} == {
        k: v for k, v in two["car"].items() if not k.startswith("relative")
    }
    assert mr.bar("platform")["split"]["exam"] == mr.bar("platform2")["split"]["exam"]


def _made_up_drive(seconds=40.0):
    """A car that weaves at 8 m/s, its odometry rounded like the real one and 0.12 s late, and posts seen by two
    radars."""
    rng = np.random.default_rng(0)
    t = np.arange(0, seconds, 0.01)
    yaw = 0.4 * np.sin(0.35 * t)
    vx = np.full_like(t, 8.0)
    x, y = np.cumsum(vx * np.cos(yaw)) * 0.01, np.cumsum(vx * np.sin(yaw)) * 0.01
    sensors = {1: {"x": 3.7, "y": -0.9, "yaw": -1.48}, 2: {"x": 3.9, "y": 0.7, "yaw": 0.44}}
    rows, scenes = [], []
    for n, i in enumerate(range(150, len(t) - 150, 7)):
        sid = 1 + n % 2
        m, k, now = sensors[sid], 30, i - 12  # the radar's clock runs 0.12 s ahead of the log
        c, s = np.cos(yaw[now]), np.sin(yaw[now])
        w = 8.0 * 0 + (yaw[now + 1] - yaw[now - 1]) / 0.02
        az, r = rng.uniform(-1, 1, k), rng.uniform(5, 60, k)
        v = np.array([vx[now] - w * m["y"], w * m["x"]])  # car axes, arm included
        u = np.column_stack([np.cos(az + m["yaw"]), np.sin(az + m["yaw"])])
        i2 = i  # the dataset places points with the log at the radar's time stamp
        c, s = np.cos(yaw[i2]), np.sin(yaw[i2])
        px, py = m["x"] + r * u[:, 0], m["y"] + r * u[:, 1]
        scenes.append((round(t[i] * 1e6), sid, len(rows) * k, (len(rows) + 1) * k))
        rows.append(
            (
                np.full(k, round(t[i] * 1e6)),
                np.full(k, sid),
                r,
                az,
                -u @ v + rng.normal(0, 0.02, k),
                rng.normal(0, 0.02, k),
                x[i2] + c * px - s * py,
                y[i2] + s * px + c * py,
                np.full(k, 11),
            )
        )
    a = [np.concatenate(q) for q in zip(*rows)]
    sc = np.array(scenes)
    return {
        "name": "made up",
        "radar": dict(zip(mr.COLS, [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]])),
        "odometry": {
            "timestamp": np.round(t * 1e6).astype(np.int64),
            "x_seq": np.round(x, 2),
            "y_seq": np.round(y, 2),
            "yaw_seq": yaw,
            "vx": vx,
            "yaw_rate": np.gradient(yaw, t),
        },
        "scenes": {"timestamp": sc[:, 0], "sensor_id": sc[:, 1], "start": sc[:, 2], "end": sc[:, 3]},
    }, sensors


def test_the_scoring_on_a_made_up_drive():
    """Known truth: predictions within the noise put in, the arm found to matter, positions right, own speed found."""
    seq, sensors = _made_up_drive()
    s = mr.score_car(seq, sensors, every=1)
    assert np.median(np.abs(s["error"])) < 0.03 < 0.2 < np.median(np.abs(s["chance"]))
    assert np.median(np.abs(s["no_arm"][s["turning"]])) > 3 * np.median(np.abs(s["error"][s["turning"]]))
    assert np.median(s["place"]) < 0.02
    e = mr.score_ego(seq, sensors, every=2)
    assert e["ok"].mean() > 0.95 and np.median(np.abs(e["error"][e["ok"]])) < 0.03


def _paths(role, which):
    root = Path(os.environ.get("RADARBENCH_DATA_DIR", "/nonexistent"))
    split = mr.bar(which)["split"][role]
    base = root / "radarscenes" / "RadarScenes" / "data"
    cars = [
        next((p for p in (root / "radarscenes_motion" / f"{s}.npz", base / s) if p.exists()), None)
        for s in split["car"]
    ]
    rigs = [root / "coloradar" / f"{s}.zip" for s in split["rig"]]
    if None in cars or not all(p.is_file() for p in rigs) or not (base / "sensors.json").is_file():
        pytest.skip("needs the RadarScenes and ColoRadar recordings of this step under RADARBENCH_DATA_DIR")
    return cars, rigs, base


@pytest.mark.realdata
@pytest.mark.skipif(os.environ.get("RADARBENCH_RUN_LONG") != "1", reason="set RADARBENCH_RUN_LONG=1 (about 6 minutes)")
@pytest.mark.parametrize(
    "step, role, which",
    [("held_out_1", "held_out", "platform"), ("held_out_2", "held_out", "platform2"), ("exam", "exam", "platform2")],
)
def test_every_stored_number(step, role, which):
    from radarbench.validation import point_cloud_coloradar as cr
    from radarbench.validation import radarscenes as rs

    cars, rigs, base = _paths(role, which)
    sensors = rs.load_sensors(base)
    c, e = {}, {}
    for p in cars:
        seq = mr.load(p)
        c[p.stem], e[p.stem] = mr.score_car(seq, sensors), mr.score_ego(seq, sensors)
    g = {p.stem: mr.score_rig(cr.Recording(p)) for p in rigs}
    want = RESULTS[step]["scores"]

    def same(a, b, where):
        if isinstance(b, dict):
            for k in b:
                same(a[k], b[k], f"{where}/{k}")
        elif isinstance(b, list):
            for x, y in zip(a, b):
                same(x, y, where)
        elif isinstance(b, (int, float)):
            assert a == pytest.approx(b, abs=max(2e-3, 0.01 * abs(b))), where

    same(mr.platform_summary(c, g), want["platform"], "platform")
    if g:
        same(mr.ego_summary(e, g), want["ego"], "ego")
