"""Drone or not (radarbench.dronebird): the steps on made-up echoes with known answers, and the evidence on the St Andrews
pictures (docs/validation.md, section 23; bar in ``tests/evidence/dronebird/bar.json``)."""

from __future__ import annotations

import os

import numpy as np
import pytest

from radarbench import dronebird as db
from radarbench.validation import st_andrews as sa
from radarbench.validation.evidence import load

PRI, WAVELENGTH = 200e-6, 0.0125


def echo(speed=2.0, blades=0.0, noise=0.05, seed=0, wavelength=WAVELENGTH, rate=120.0):
    """A body at ``speed`` m/s and, if ``blades``, short bursts of all speeds, ``rate`` times a second: blades that stand
    square to the radar for an instant."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(0.25 / PRI) + 1) * PRI
    x = np.exp(4j * np.pi * speed * t / wavelength)
    if blades:
        x = x + blades * (np.abs((t * rate + 0.5) % 1 - 0.5) < 0.6 * PRI * rate)
    return x + noise * (rng.standard_normal(len(t)) + 1j * rng.standard_normal(len(t)))


def picture(**kw):
    return db.doppler_picture(echo(**kw), PRI, floor_db=-45)


def measured(**kw):
    f, speed, strength = db.look_features(picture(**kw), PRI, WAVELENGTH)
    return dict(zip(db.FEATURES, f)), speed, strength


@pytest.mark.parametrize("speed", [-6.0, -1.0, 0.5, 3.0, 9.0])
def test_body_speed_is_read_from_the_picture(speed):
    assert measured(speed=speed)[1] == pytest.approx(speed, abs=0.15)


def test_blades_show_as_regular_flashes_on_both_sides():
    plain, _, _ = measured()
    drone, _, _ = measured(blades=2.0)
    assert drone["flash_strength"] > plain["flash_strength"] + 6
    assert drone["flash_peaks"] > plain["flash_peaks"] + 3


def test_features_do_not_depend_on_overall_loudness():
    """Everything 6 dB louder, noise included: only what is measured above the noise counts."""
    a, b = (db.doppler_picture(k * echo(blades=2.0), PRI, floor_db=-45) for k in (1.0, 2.0))
    fa, fb = (db.look_features(p, PRI, WAVELENGTH)[0] for p in (a, b))
    assert a.min() >= 0 and b.max() <= 50
    i = [db.FEATURES.index(n) for n in ("band2_weaker", "band4_stronger", "rows_above_noise")]
    np.testing.assert_allclose(fa[i], fb[i], atol=1.5)


def test_weaken_lowers_the_echo_and_keeps_the_noise():
    p = np.full((512, 512), 10.0)
    p[250] = 40.0
    q = db.weaken(p, 20.0, np.full((512, 512), 10.0))
    assert q[250, 0] == pytest.approx(10 * np.log10(10**2 + 10**1), abs=1e-6)
    assert q[0, 0] == pytest.approx(10 * np.log10(10**-1 + 10**1), abs=1e-6)


def test_fading_lowers_the_blades_and_keeps_the_body():
    noise = np.full((512, 512), 5.0)
    p = np.full((512, 512), 5.0)
    p[300], p[360] = 40.0, 25.0  # body, blades
    q = db.fade_blades(p, 10.0, noise)
    assert q[300, 0] == pytest.approx(40.0) and q[360, 0] == pytest.approx(15.4, abs=0.1)
    assert q[0, 0] == pytest.approx(5.0)  # the noise does not give the fading away
    np.testing.assert_allclose(db.fade_blades(p, 0.0, noise), p)


def test_whole_flying_sessions_stay_in_one_fold():
    s = load(f"{sa.EVIDENCE}/split.json")
    recs = s["24GHz"]["practice"] + s["24GHz"]["exam"] + s["94GHz"]["practice"]
    moving = set(s["moving"]["24GHz"]) | set(s["moving"]["94GHz"])
    session, fold = sa.flights(recs), sa.flight_folds(recs, moving)
    assert len(set(session.values())) == 20 and set(fold.values()) == set(range(5))
    for number in set(session.values()):
        assert len({fold[r] for r in session if session[r] == number}) == 1
    assert len({fold[r] for r in s["moving"]["24GHz"]}) == 1  # one six-minute session


def test_cross_validation_never_trains_on_the_scored_fold(monkeypatch):
    seen = []

    class Fake:
        def __init__(self, seeds):
            pass

        def fit(self, x, y, w):
            seen.append(set(x[:, 0]))
            return self

        def score(self, x):
            assert not seen[-1] & set(x[:, 0])
            return x[:, 0]

    monkeypatch.setattr(sa.db, "DroneClassifier", Fake)
    t = dict(
        features=np.arange(6.0)[:, None],
        recording=np.array(list("aabbcc")),
        radar=np.full(6, "24GHz"),
        is_drone=np.array([1, 1, 0, 0, 1, 1], bool),
    )
    (out,) = sa.cross_validate([t], [1.0], dict(a=0, b=1, c=2))
    np.testing.assert_array_equal(out, np.arange(6.0))


def test_slip_columns_are_redrawn():
    """A line across all speeds every 64 sweeps disappears; the rest stays."""
    rows = np.full((64, 512), 5.0)
    per_column = (1250 - 255) / 512
    sweep = np.arange(512) * per_column
    slip = np.abs((sweep - 20 + 32) % 64 - 32) <= 4
    rows[:, slip] = 30.0
    np.testing.assert_allclose(db._mend_slips(rows, per_column, 64), 5.0)


def test_long_sweep_times_need_a_radar_without_slips():
    """Above about 0.4 ms every flash rate falls next to a multiple of the slip rate: say so, do not return constants."""
    p = db.doppler_picture(np.exp(1j * np.arange(600)), 0.5e-3, floor_db=-45)
    with pytest.raises(ValueError, match="block=None"):
        db.look_features(p, 0.5e-3, WAVELENGTH)
    assert np.isfinite(db.look_features(p, 0.5e-3, WAVELENGTH, block=None)[0]).all()


def test_missing_pictures_are_named(monkeypatch, tmp_path):
    monkeypatch.setenv("RADARBENCH_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="24GHz"):
        sa.table("24GHz", ["2024-03-01_00-00-00"], workers=1)


def test_track_average_uses_only_the_past_and_one_track():
    s = np.arange(20.0)
    track = np.r_[np.zeros(15), np.ones(5)]
    out = db.track_scores(s, track, looks=4)
    assert out[0] == 0 and out[14] == np.mean([11, 12, 13, 14]) and out[15] == 15
    np.testing.assert_array_equal(db.track_scores(s[:9], track[:9], 4), out[:9])


def test_fair_weights():
    drone = np.array([1, 1, 1, 1, 1, 0, 0], bool)
    rec = np.array(list("aaaabcc"))
    w = db.fair_weights(drone, rec)
    assert w[drone].sum() == pytest.approx(0.5) and w.sum() == pytest.approx(1)
    assert w[:4].sum() == pytest.approx(2 * w[4])  # four looks count like two, not like four


def test_wrong_inputs_are_refused():
    with pytest.raises(ValueError, match="sweeps"):
        db.doppler_picture(np.ones(100, complex), PRI, -40)
    with pytest.raises(ValueError, match="512"):
        db.look_features(np.zeros((10, 10)), PRI, WAVELENGTH)
    with pytest.raises(ValueError, match="at least 256"):
        db.doppler_picture(np.ones(300, complex), 1.2e-3, -40)
    with pytest.raises(ValueError, match="32"):
        db.look_features(np.zeros((512, 512)), PRI, WAVELENGTH, block=16)
    with pytest.raises(RuntimeError, match="fit"):
        db.DroneClassifier().score(np.zeros((1, 32)))


def test_classifier_learns_blades_and_survives_saving(tmp_path):
    pytest.importorskip("lightgbm")
    cases = [(s, b) for b in (0, 2.0) for s in np.linspace(-4, 4, 60)]
    kw = [dict(speed=s, blades=b, seed=i, noise=0.1) for i, (s, b) in enumerate(cases)]
    x = np.array([db.look_features(picture(**k), PRI, WAVELENGTH)[0] for k in kw])
    y = np.array([k["blades"] > 0 for k in kw])
    train = np.arange(len(y)) % 3 > 0
    clf = db.DroneClassifier(seeds=2).fit(np.repeat(x[train], 4, 0), np.repeat(y[train], 4))
    s = clf.score(x[~train])
    assert ((s > 0) == y[~train]).mean() > 0.95
    clf.save(tmp_path)
    np.testing.assert_allclose(db.DroneClassifier.load(tmp_path).score(x[~train]), s, atol=1e-9)
    with pytest.raises(FileNotFoundError):
        db.DroneClassifier.load(tmp_path / "nothing")


# ---------------------------------------------------------------------------------------- the stored evidence


def test_split_keeps_practice_and_exam_apart():
    s = load(f"{sa.EVIDENCE}/split.json")
    practice, exam = set(s["24GHz"]["practice"]), set(s["24GHz"]["exam"])
    assert not practice & exam and len(practice) == 70 and len(exam) == 64
    assert len(exam & set(s["moving"]["24GHz"])) == 6


def test_stored_result_against_the_bar():
    r = load(f"{sa.EVIDENCE}/results.json")
    v = sa.verdict(r["exam"], r["exam_weaker"], r["never_trained_on"])
    assert len(v.rules) == r["rules"] == 19 and v.missed == r["missed"] == []


def test_the_dependence_on_shared_flights_stays_on_record():
    r = load(f"{sa.EVIDENCE}/results.json")["dependence"]
    alone = r["also without the flying session shared with the exam"]
    assert r["exam_recordings_filmed_together_with_94GHz_training"] == 44
    assert alone["exam_weaker"]["called_drone"]["moving drone"] == pytest.approx(0.416, abs=0.001)


def test_fading_helps_on_flights_not_trained_on():
    r = load(f"{sa.EVIDENCE}/fading.json")
    before, after = (r[k]["24GHz weakened"]["called_drone"]["moving drone"] for k in ("without fading", "with fading"))
    gain = r["gain_moving_24GHz"]["weakened"]
    assert after > before and gain["interval"][0] > 0
    assert gain["mean"] == pytest.approx(after - before, abs=0.001)


def test_a_single_miss_fails_the_bar():
    r = load(f"{sa.EVIDENCE}/results.json")
    r["exam"]["called_drone"]["bird"] = 0.051
    assert [m[0] for m in sa.verdict(r["exam"], r["exam_weaker"], r["never_trained_on"]).missed] == [
        "bird called drone"
    ]


@pytest.mark.realdata
@pytest.mark.skipif(not (sa.folder() / "24GHz").is_dir(), reason="St Andrews pictures not present")
@pytest.mark.skipif(not os.environ.get("RADARBENCH_RUN_LONG"), reason="set RADARBENCH_RUN_LONG=1 (about 2 minutes)")
def test_final_exam_again():
    """The stored model on the exam pictures, as recorded and weakened."""
    pytest.importorskip("lightgbm")
    s, r = load(f"{sa.EVIDENCE}/split.json"), load(f"{sa.EVIDENCE}/results.json")
    model = db.DroneClassifier.load(f"{sa.EVIDENCE}/model")
    noise = sa.noise_pictures("24GHz", s["24GHz"]["practice"])
    for name, weak in (("exam", None), ("exam_weaker", noise)):
        got = sa.exam(model, sa.table("24GHz", s["24GHz"]["exam"], weak), set(s["moving"]["24GHz"]))
        assert got["pictures"] == r[name]["pictures"]
        assert got["balanced"] == pytest.approx(r[name]["balanced"], abs=0.002)
        assert got["called_drone"] == pytest.approx(r[name]["called_drone"], abs=0.005)
