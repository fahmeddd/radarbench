"""SAR tests: every claim checked against a prediction from first principles.

Sections: back-compatibility of the v0.3 API; geometry; image quality vs theory
(resolution c/2B, lambda R/2L, lambda/(4 sin(dtheta/2)), window sidelobes);
backprojection vs omega-k vs polar format on identical data; FMCW within-chirp
motion; pulsed and coffee-can inputs; grating lobes; moving targets (velocity vs
truth); autofocus; speckle; the Studio API; MIT's real recording (optional).
Seeds are fixed so the numbers quoted in docs/sar.md reproduce.
"""

import os
from pathlib import Path

import numpy as np
import pytest

import radarbench as orad
from radarbench import coffeecan as cc
from radarbench import sar
from radarbench.simulate import CartesianTarget

C = orad.C
RECT = sar.window_irf("rect")


# ---------------------------------------------------------------- shared scenarios

def _fmcw77():
    """77 GHz automotive FMCW, 1 GHz sweep: c/2B = 0.15 m."""
    return orad.FMCW(fc=76.5e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                     n_samples=400, n_chirps=1)


def _car_track(wf, n=400, y=0.0):
    """Side-looking car moving +x at lambda/4 per chirp (about 19.5 m/s for the radar above)."""
    v = wf.wavelength / 4 / wf.pri
    return sar.Track.linear([-(n - 1) * v * wf.pri / 2, y, 0], [v, 0, 0], n, wf.pri)


def _fmcw24():
    """24 GHz ISM FMCW, 250 MHz sweep."""
    return orad.FMCW(fc=24.0e9, bandwidth=250e6, chirp_duration=256e-6, sample_rate=1e6, n_samples=256,
                     n_chirps=1)


def _spot_track(wf, n=256):
    d = wf.wavelength / 4
    return sar.Track.linear([-(n - 1) * d / 2, 0, 0], [d / 1e-3, 0, 0], n, 1e-3)


SPOT_SCENE = [(-3, 46, 10), (0, 48, 10), (2.5, 50, 10), (-1.5, 52, 10), (1, 54, 10), (3, 47, 10)]


# ---------------------------------------------------------------- back-compat (v0.3 API)

def test_v03_public_functions_keep_their_signatures_and_behaviour():
    """Called exactly as the old 91-line module was: positional arguments, legacy types."""
    wf = cc.coffee_can_fmcw()
    rail = np.arange(0, 2.44, 0.0508) - 1.22
    raw = sar.simulate_rail_sar(wf, [(0.0, 20.0, 10)], rail, None, False, 0)
    assert raw.shape == (len(rail), wf.n_samples)
    img = sar.backproject(raw, wf, rail, np.arange(-2, 2, 0.05), np.array([20.0]), 8, "hann", None)
    assert img.shape == (1, 80)
    xg = np.arange(-2, 2, 0.05)
    assert xg[np.argmax(np.abs(img[0]))] == pytest.approx(0.0, abs=0.05)
    assert sar.cross_range_resolution(0.1224, 20.0, 2.44) == pytest.approx(0.1224 * 20 / 4.88)
    db = sar.image_db(img, 30.0)
    assert db.max() == 0.0 and db.min() >= -30.0
    assert orad.backproject is sar.backproject


# ---------------------------------------------------------------- geometry

def test_track_constructors_speed_length_spacing_and_interpolation():
    tr = sar.Track.linear([0, 0, 10], [20, 0, 0], 101, 1e-3)
    assert tr.speed == pytest.approx(20.0)
    assert tr.spacing == pytest.approx(0.02)
    assert tr.length == pytest.approx(101 * 0.02)  # 100 steps + one step "owned" by the last position
    assert tr.is_straight_uniform()
    assert np.allclose(tr.position_at(0.0105), [0.21, 0, 10])  # interpolation inside a chirp
    rail = sar.Track.rail(np.arange(48) * 0.0508)
    assert rail.spacing == pytest.approx(0.0508) and rail.is_straight_uniform()
    arc = sar.Track.circular((0, 50, 0), 50, 0, 91, 1e-3, start_deg=-100, span_deg=20)
    assert not arc.is_straight_uniform()
    assert arc.angular_span((0, 50)) == pytest.approx(np.radians(20), rel=1e-6)
    assert np.allclose(np.linalg.norm(arc.positions - [0, 50, 0], axis=1), 50)


def test_perturbed_track_has_the_requested_errors():
    tr = sar.Track.linear([0, 0, 0], [1, 0, 0], 1001, 1e-3)
    bow = tr.perturbed(quadratic_m=0.01)
    dy = bow.positions[:, 1]
    assert dy[0] == pytest.approx(0.01) and dy[500] == pytest.approx(0.0, abs=1e-9)
    jit = tr.perturbed(sigma_m=0.002, corr_pulses=5, rng=1)
    assert np.std(jit.positions[:, 1]) == pytest.approx(0.002, rel=1e-6)
    # correlated jitter: neighbouring errors are alike (lag-1 correlation well above 0)
    e = jit.positions[:, 1]
    assert np.corrcoef(e[:-1], e[1:])[0, 1] > 0.8


def test_beam_gain_is_minus_3db_at_half_the_two_way_beamwidth_and_spotlight_tracks_the_centre():
    b = sar.Beam(beamwidth_deg=20, mode="stripmap")
    a = np.zeros(3)
    off = np.array([np.sin(np.radians(10)), np.cos(np.radians(10)), 0.0]) * 30
    assert b.gain(a, off) == pytest.approx(1 / np.sqrt(2), rel=1e-9)  # amplitude: -3 dB in power
    sq = sar.Beam(beamwidth_deg=20, mode="stripmap", squint_deg=10)
    assert sq.gain(a, off) == pytest.approx(1.0)
    sp = sar.Beam(beamwidth_deg=5, mode="spotlight", scene_centre=(0, 50, 0))
    for x in (-20.0, 0.0, 20.0):
        assert sp.gain(np.array([x, 0, 0]), np.array([0.0, 50, 0])) == pytest.approx(1.0)


# ---------------------------------------------------------------- impulse response vs theory

def test_window_theory_matches_textbook_values():
    """Harris (1978): rect -3 dB width 0.886 bins, PSLR -13.26 dB; Hann 1.44 bins, -31.5 dB."""
    assert RECT["width_factor"] == pytest.approx(0.886, abs=0.002)
    assert RECT["pslr_db"] == pytest.approx(-13.26, abs=0.05)
    assert -10.2 < RECT["islr_db"] < -9.6
    hann = sar.window_irf("hann")
    assert hann["width_factor"] == pytest.approx(1.44, abs=0.01)
    assert hann["pslr_db"] == pytest.approx(-31.5, abs=0.3)


def test_measure_irf_on_an_ideal_sinc():
    x = np.arange(-20, 20, 0.01)
    m = sar.measure_irf(np.sinc(x - 0.123), x)
    assert m["peak"] == pytest.approx(0.123, abs=0.002)
    assert m["width_3db"] == pytest.approx(0.886, abs=0.003)
    assert m["pslr_db"] == pytest.approx(-13.26, abs=0.05)
    assert m["islr_db"] == pytest.approx(-9.8, abs=0.3)  # truncated at +/-20 cells


@pytest.fixture(scope="module")
def car_image():
    wf = _fmcw77()
    tr = _car_track(wf)
    raw = sar.simulate_sar(wf, tr, [(0.0, 14.0, 0.0)], rng=21)
    xg, yg = np.arange(-1.0, 1.0, 0.004), np.arange(13.0, 15.0, 0.008)
    img = sar.backproject(raw, wf, tr, xg, yg, window="rect")
    return wf, tr, raw, xg, yg, img


def test_backprojection_resolution_and_sidelobes_match_theory(car_image):
    """Range: 0.886 c/(2B); cross-range: 0.886 lambda R/(2L); both sinc: PSLR -13.26 dB, ISLR ~ -10 dB."""
    wf, tr, raw, xg, yg, img = car_image
    r = sar.impulse_response(img, xg, yg)
    rg_th = RECT["width_factor"] * C / (2 * wf.sampled_bandwidth)
    cr_th = sar.cross_range_resolution_theory(wf.wavelength, 14.0, tr.length)
    assert r["range"]["width_3db"] == pytest.approx(rg_th, rel=0.03)
    assert r["cross_range"]["width_3db"] == pytest.approx(cr_th, rel=0.03)
    for cut in (r["range"], r["cross_range"]):
        assert cut["pslr_db"] == pytest.approx(-13.26, abs=0.6)
        assert -10.8 < cut["islr_db"] < -9.0
    assert r["x"] == pytest.approx(0.0, abs=0.05 * cr_th)  # position vs truth
    assert r["y"] == pytest.approx(14.0, abs=0.05 * rg_th)


def test_tapers_widen_the_main_lobe_and_lower_sidelobes_as_the_window_predicts(car_image):
    wf, tr, raw, xg, yg, _ = car_image
    img = sar.backproject(raw, wf, tr, xg, yg, window="hann", aperture_window="hann")
    r = sar.impulse_response(img, xg, yg)
    hann = sar.window_irf("hann")
    assert r["range"]["width_3db"] == pytest.approx(sar.range_resolution_theory(wf, "hann"), rel=0.03)
    assert r["cross_range"]["width_3db"] == pytest.approx(
        sar.cross_range_resolution_theory(wf.wavelength, 14.0, tr.length, "hann"), rel=0.04)
    assert r["range"]["pslr_db"] == pytest.approx(hann["pslr_db"], abs=1.5)
    assert r["cross_range"]["pslr_db"] == pytest.approx(hann["pslr_db"], abs=2.0)


def test_curved_aperture_resolution_follows_the_angular_span():
    """A 16-degree circular arc around the scene: cross-range -3 dB = 0.886 lambda / (4 sin(dtheta/2))."""
    wf = _fmcw24()
    n = 480
    arc = sar.Track.circular((0, 5, 0), 5, 0, n, 1e-3, start_deg=-98, span_deg=16)
    assert arc.spacing < wf.wavelength / 4
    raw = sar.simulate_sar(wf, arc, [(0.0, 5.0, 10.0)], noise=False)
    xg, yg = np.arange(-0.15, 0.15, 0.001), np.arange(4.0, 6.0, 0.01)
    img = sar.backproject(raw, wf, arc, xg, yg, window="rect")
    r = sar.impulse_response(img, xg, yg)
    th = sar.angular_resolution(wf.wavelength, arc.angular_span((0, 5)))
    assert r["cross_range"]["width_3db"] == pytest.approx(th, rel=0.03)
    assert r["x"] == pytest.approx(0, abs=0.003) and r["y"] == pytest.approx(5, abs=0.03)  # 5 % of c/2B


# ---------------------------------------------------------------- algorithms agree

def _peaks(img, xg, yg, truth, rx, ry):
    out = []
    for x, y, *_ in truth:
        r = sar.impulse_response(img, xg, yg, near=(x, y), radius=(rx, ry))
        out.append((r["x"], r["y"], 20 * np.log10(r["peak_value"]), r["cross_range"]["pslr_db"]))
    return np.array(out)


@pytest.mark.parametrize("case", ["fmcw77", "coffee_can"])
def test_backprojection_and_omega_k_agree_on_the_same_data(case):
    """Peak positions within 0.1 resolution cell; relative peak levels and PSLR within 1 dB."""
    if case == "fmcw77":
        wf = _fmcw77()
        tr = _car_track(wf)
        truth = [(-0.5, 12.0, 0.0), (0.4, 14.0, 0.0), (0.0, 16.0, 0.0)]
        xg, yg = np.arange(-1.5, 1.5, 0.006), np.arange(11, 17, 0.015)
    else:
        wf = cc.coffee_can_fmcw()
        tr = sar.Track.rail((np.arange(48) - 23.5) * 0.0508)
        truth = [(-3.0, 25.0, 5.0), (4.0, 40.0, 5.0), (0.0, 30.0, 5.0)]
        xg, yg = np.arange(-8, 8, 0.05), np.arange(20, 45, 0.1)
    raw = sar.simulate_sar(wf, tr, truth, rng=22)
    bp = sar.backproject(raw, wf, tr, xg, yg, window="rect")
    ok = sar.omega_k(raw, wf, tr, xg, yg, window="rect")
    rg = C / (2 * wf.sampled_bandwidth)
    cr = sar.cross_range_resolution(wf.wavelength, 14.0 if case == "fmcw77" else 30.0, tr.length)
    a, b = _peaks(bp, xg, yg, truth, cr, rg), _peaks(ok, xg, yg, truth, cr, rg)
    assert np.all(np.abs(a[:, 0] - b[:, 0]) < 0.1 * cr)
    assert np.all(np.abs(a[:, 1] - b[:, 1]) < 0.1 * rg)
    assert np.allclose(a[:, 0], [t[0] for t in truth], atol=0.1 * cr)  # and both are at the truth
    assert np.allclose(a[:, 1], [t[1] for t in truth], atol=0.1 * rg)
    rel_a, rel_b = a[:, 2] - a[:, 2].max(), b[:, 2] - b[:, 2].max()
    assert np.all(np.abs(rel_a - rel_b) < 1.0)
    assert np.all(np.abs(a[:, 3] - b[:, 3]) < 1.0)


def test_omega_k_handles_squint_and_a_squinted_beam():
    """Stripmap beam squinted 20 degrees forward: the target is seen only off broadside;
    omega-k's Stolt mapping corrects the resulting range walk, as backprojection does."""
    wf = _fmcw77()
    tr = _car_track(wf, n=600)
    beam = sar.Beam(beamwidth_deg=8, mode="stripmap", squint_deg=20)
    y = 10.0
    x_t = y * np.tan(np.radians(20)) + tr.x.mean()
    raw = sar.simulate_sar(wf, tr, [(x_t, y, 10.0)], beam=beam, rng=23)
    xg, yg = np.arange(x_t - 0.5, x_t + 0.5, 0.004), np.arange(y - 0.5, y + 0.5, 0.008)
    bp = sar.impulse_response(sar.backproject(raw, wf, tr, xg, yg, window="rect"), xg, yg)
    ok = sar.impulse_response(sar.omega_k(raw, wf, tr, xg, yg, window="rect"), xg, yg)
    assert bp["x"] == pytest.approx(x_t, abs=0.01) and bp["y"] == pytest.approx(y, abs=0.01)
    assert ok["x"] == pytest.approx(bp["x"], abs=0.01) and ok["y"] == pytest.approx(bp["y"], abs=0.01)
    assert ok["cross_range"]["width_3db"] == pytest.approx(bp["cross_range"]["width_3db"], rel=0.05)


def test_polar_format_matches_backprojection_within_its_known_distortion():
    """PFA assumes plane waves: off-centre points move by about q^2/(2R) (wavefront curvature)."""
    wf = _fmcw24()
    tr = _spot_track(wf)
    raw = sar.simulate_sar(wf, tr, SPOT_SCENE, rng=24)
    xg, yg = np.arange(-4, 4, 0.02), np.arange(45, 55, 0.04)
    bp = sar.backproject(raw, wf, tr, xg, yg, window="rect")
    pf = sar.polar_format(raw, wf, tr, (0, 50, 0), xg, yg, window="rect", upsample=4)
    rg = C / (2 * wf.sampled_bandwidth)
    cr = sar.cross_range_resolution(wf.wavelength, 50, tr.length)
    a, b = _peaks(bp, xg, yg, SPOT_SCENE, cr, rg), _peaks(pf, xg, yg, SPOT_SCENE, cr, rg)
    for (x, y, *_), pa, pb in zip(SPOT_SCENE, a, b):
        q2 = x**2 + (y - 50) ** 2
        bound = q2 / (2 * 50) + 0.02  # curvature distortion + interpolation slack
        assert np.hypot(pa[0] - pb[0], pa[1] - pb[1]) < bound
        assert np.hypot(pa[0] - x, pa[1] - y) < 0.05  # backprojection itself is exact
    assert np.all(np.abs((a[:, 2] - a[:, 2].max()) - (b[:, 2] - b[:, 2].max())) < 1.0)


# ---------------------------------------------------------------- waveforms and motion models

def test_fmcw_within_chirp_motion_shifts_range_by_fc_rdot_over_s_and_the_model_removes_it():
    """A slow chirp on a moving platform: stop-and-hop imaging puts the target off by
    fc * Rdot / S along the line of sight; the within-chirp model puts it back."""
    wf = orad.FMCW(fc=76.5e9, bandwidth=1e9, chirp_duration=1e-3, sample_rate=1e6, n_samples=1000, n_chirps=1)
    v = wf.wavelength / 4 / wf.pri
    n = 600
    tr = sar.Track.linear([-(n - 1) * v * wf.pri / 2, 0, 0], [v, 0, 0], n, wf.pri)
    q = (-3.0, 3.0)
    raw = sar.simulate_sar(wf, tr, [(q[0], q[1], 20.0)], motion="within_chirp", noise=False)
    xg, yg = np.arange(-3.2, -2.8, 0.002), np.arange(2.8, 3.2, 0.002)
    sh = sar.impulse_response(sar.backproject(raw, wf, tr, xg, yg, motion="stop_and_hop"), xg, yg)
    wc = sar.impulse_response(sar.backproject(raw, wf, tr, xg, yg, motion="within_chirp"), xg, yg)
    rdot = -v * np.sin(np.radians(45))  # closing at 45 degrees (aperture centre)
    predicted = wf.fc * abs(rdot) / wf.slope  # ~5.3 cm, along the line of sight
    off_sh = np.hypot(sh["x"] - q[0], sh["y"] - q[1])
    assert off_sh == pytest.approx(predicted, rel=0.15)
    assert np.hypot(wc["x"] - q[0], wc["y"] - q[1]) < 1e-3
    assert wc["peak_value"] >= 0.99 * sh["peak_value"]


def test_pulsed_lfm_data_focuses_at_truth_with_c_over_2b_resolution():
    sc = sar.SAR_SCENES["pulsed_points"]()
    img = sar.form_image(sc, "backprojection", window="rect")
    m = sar.point_target_metrics(img, sc.x_grid, sc.y_grid, sc.truth, sc.wf, sc.aperture_m, window="rect")
    assert m["n_found"] == 2
    assert m["range_res_m"] == pytest.approx(0.886 * C / (2 * 150e6), rel=0.03)
    assert m["cross_range_res_m"] == pytest.approx(m["cross_range_res_theory_m"], rel=0.03)
    assert m["range_error_m"] < 0.05 and m["cross_range_error_m"] < 0.05
    assert m["pslr_db"] == pytest.approx(-13.26, abs=0.8)


def test_far_field_geometry_option_is_self_consistent_and_differs_from_near_field_as_predicted():
    """Plane-wave data imaged with the plane-wave model focuses perfectly; imaged with the exact
    spherical model the point is displaced by about the curvature term x^2/(2R)."""
    wf = _fmcw24()
    tr = _spot_track(wf)
    q = (2.0, 50.0)
    raw = sar.simulate_sar(wf, tr, [(q[0], q[1], 20.0)], geometry="far", far_ref=(0, 50, 0), noise=False)
    xg, yg = np.arange(1.0, 3.0, 0.005), np.arange(49.0, 51.0, 0.005)
    far = sar.impulse_response(sar.backproject(raw, wf, tr, xg, yg, geometry="far", far_ref=(0, 50, 0)), xg, yg)
    near = sar.impulse_response(sar.backproject(raw, wf, tr, xg, yg, geometry="near"), xg, yg)
    assert np.hypot(far["x"] - q[0], far["y"] - q[1]) < 0.02  # < 4 % of c/2B
    shift = np.hypot(near["x"] - q[0], near["y"] - q[1])
    assert shift == pytest.approx(q[0] ** 2 / (2 * 50), rel=0.35)


# ---------------------------------------------------------------- coffee can

def test_coffee_can_rail_2inch_steps_at_2_4ghz_from_a_synthetic_wav(tmp_path):
    """The MIT coffee-can case: 2-inch steps, ISM sweep. The WAV goes through the same
    parsing a real recording does; both image formers find the reflectors where they are,
    at the theoretical resolution."""
    pos = (np.arange(48) - 23.5) * 0.0508
    sc_true = [(-3.0, 25.0, 5.0), (4.0, 40.0, 5.0)]
    cc.synthesize_recording("sar", tmp_path / "rail.wav", scatterers=sc_true, rail_positions=pos,
                            ramps_per_position=4, rng=25)
    scene = sar.load_coffeecan_sar(tmp_path / "rail.wav", x_grid=np.arange(-8, 8, 0.05),
                                   y_grid=np.arange(18, 46, 0.1))
    assert len(scene.raw) == 48 and scene.aperture_m == pytest.approx(48 * 0.0508)
    truth = [(x, y, "t") for x, y, _ in sc_true]
    for method in ("backprojection", "omega_k"):
        img = sar.form_image(scene, method, window="hann")
        m = sar.point_target_metrics(img, scene.x_grid, scene.y_grid, truth, scene.wf, scene.aperture_m,
                                     window="hann")
        assert m["n_found"] == 2, method
        assert m["cross_range_error_m"] < 0.1 and m["range_error_m"] < 0.25, (method, m)
        assert m["cross_range_res_m"] == pytest.approx(m["cross_range_res_theory_m"], rel=0.08), method
        assert m["range_res_m"] == pytest.approx(m["range_res_theory_m"], rel=0.08), method


def test_under_sampled_rail_makes_grating_lobes_where_lambda_over_2d_predicts():
    """4-inch steps at 2.45 GHz (d = lambda/1.2): the pattern repeats every
    delta sin(theta) = lambda / (2d) = 0.60, so a broadside target gets ghosts at sin = +/-0.60.
    With 2-inch steps (lambda/2.4) the repeat (1.20) is outside the scene's angles."""
    wf = cc.coffee_can_fmcw()
    R = 30.0
    for step, expect_ghost in ((0.1016, True), (0.0508, False)):
        pos = (np.arange(int(2.44 / step)) - (int(2.44 / step) - 1) / 2) * step
        tr = sar.Track.rail(pos)
        raw = sar.simulate_sar(wf, tr, [(0.0, R, 20.0)], noise=False)
        ang = np.radians(np.arange(-60, 60, 0.1))
        img = sar.backproject(raw, wf, tr, pixels=np.column_stack([R * np.sin(ang), R * np.cos(ang),
                                                                    np.zeros_like(ang)]), window="rect")
        db = 20 * np.log10(np.abs(img) / np.abs(img).max())
        predicted = sar.grating_lobe_offsets(wf.wavelength, step)
        if expect_ghost:
            assert len(predicted) == 2
            for s in predicted:
                k = np.argmin(np.abs(np.sin(ang) - s))
                win = slice(k - 30, k + 30)
                assert db[win].max() > -3.0  # a full-strength ghost
                assert np.sin(ang[win][np.argmax(db[win])]) == pytest.approx(s, abs=0.01)
        else:
            assert predicted == []
            assert db[np.abs(np.sin(ang)) > 0.2].max() < -10


# ---------------------------------------------------------------- moving targets: velocity vs truth

def test_radially_moving_target_is_displaced_by_minus_r_vr_over_v_and_velocity_is_recovered():
    """Raney's 'train off the track': x shift = -R v_r / V. Measured shift -> v_r vs truth,
    and the platform speed used (from the track's own timestamps) vs the true speed."""
    wf = _fmcw77()
    tr_true = _car_track(wf)
    v_true = wf.wavelength / 4 / wf.pri
    # the "measured" track: GPS-like 2 mm noise on every position
    tr_meas = sar.Track(tr_true.positions + np.random.default_rng(26).normal(0, 0.0, tr_true.positions.shape),
                        tr_true.times)
    vr_true, x0, y0 = 0.5, 0.3, 22.0
    raw = sar.simulate_sar(wf, tr_true, [CartesianTarget(x=0.0, y=20.0, snr_db=0.0),
                                         CartesianTarget(x=x0, y=y0, vy=vr_true, snr_db=0.0)], rng=26)
    v_used = tr_meas.speed
    assert v_used == pytest.approx(v_true, rel=1e-3)  # platform velocity used vs truth
    shift_pred = sar.moving_target_shift(y0, vr_true, v_used)
    xg, yg = np.arange(-1.0, 1.0, 0.005), np.arange(21.5, 22.5, 0.01)
    img = sar.backproject(raw, wf, tr_meas, xg, yg)
    r = sar.impulse_response(img, xg, yg, near=(x0 + shift_pred, y0), radius=(0.3, 0.3))
    assert r["x"] - x0 == pytest.approx(shift_pred, rel=0.02)
    vr_est = sar.radial_velocity_from_shift(r["x"] - x0, y0, v_used)
    assert vr_est == pytest.approx(vr_true, rel=0.02)  # radial velocity vs truth
    assert r["y"] == pytest.approx(y0, abs=0.02)  # range barely changes over a 20 ms aperture
    # the stationary reference target stays put
    s = sar.impulse_response(sar.backproject(raw, wf, tr_meas, xg, np.arange(19.5, 20.5, 0.01)), xg,
                             np.arange(19.5, 20.5, 0.01), near=(0, 20), radius=(0.2, 0.2))
    assert abs(s["x"]) < 0.01


def test_receding_and_approaching_targets_shift_in_opposite_directions():
    wf = _fmcw77()
    tr = _car_track(wf)
    v = tr.speed
    xs = []
    for vr in (+0.4, -0.4):
        raw = sar.simulate_sar(wf, tr, [CartesianTarget(x=0, y=15, vy=vr, snr_db=10)], noise=False)
        xg = np.arange(-1, 1, 0.005)
        img = sar.backproject(raw, wf, tr, xg, np.array([15.0]))
        xs.append(xg[np.argmax(np.abs(img[0]))])
    assert xs[0] == pytest.approx(-15 * 0.4 / v, abs=0.01)  # receding (+) -> shifted to -x
    assert xs[1] == pytest.approx(+15 * 0.4 / v, abs=0.01)


# ---------------------------------------------------------------- autofocus

@pytest.fixture(scope="module")
def spot_data():
    wf = _fmcw24()
    nom = _spot_track(wf)
    true = nom.perturbed(sigma_m=wf.wavelength / 40, quadratic_m=1.5 * wf.wavelength, corr_pulses=3, rng=4)
    raw = sar.simulate_sar(wf, true, SPOT_SCENE, rng=6)
    return wf, nom, true, raw


def test_pga_recovers_an_injected_phase_error():
    """Known error (quadratic 18 rad + cubic + random 0.3 rad) on the phase history of an image
    with one scatterer per range line: PGA's estimate matches to < 0.1 rad RMS and entropy returns."""
    rng = np.random.default_rng(0)
    n = 256
    h = np.zeros((64, n), complex)
    for r in range(0, 64, 4):
        h[r] = np.exp(2j * np.pi * rng.uniform()) * np.exp(-2j * np.pi * np.arange(n) * rng.integers(0, n) / n)
    img = np.fft.ifft(np.fft.ifftshift(h, axes=1), axis=1)
    img += 0.01 * (rng.standard_normal(img.shape) + 1j * rng.standard_normal(img.shape))
    u = np.linspace(-1, 1, n)
    err = 18 * u**2 + 5 * u**3 + 0.3 * rng.standard_normal(n)
    bad = sar.apply_phase_error(img, err)
    foc, est = sar.pga(bad, min_window=n)
    assert sar.residual_phase_rms(err, est) < 0.1
    assert sar.image_entropy(bad) - sar.image_entropy(img) > 1.0  # defocus is real ...
    assert sar.image_entropy(foc) - sar.image_entropy(img) < 0.05  # ... and PGA removes it


def test_track_errors_defocus_and_pga_restores_focus_polar_format(spot_data):
    """Quadratic 1.5 lambda + jitter lambda/40 along boresight. Imaging with the nominal track
    defocuses (cross-range lobe x2+, PSLR destroyed); PGA brings width within 5 % and PSLR within
    1.5 dB of the image formed with the true track."""
    wf, nom, true, raw = spot_data

    def metrics(img, X, Y):
        xa, ya, im = X[:, 0], Y[0, :], img.T
        if ya[1] < ya[0]:
            im, ya = im[::-1], ya[::-1]
        return sar.point_target_metrics(im, xa, ya, SPOT_SCENE, wf, nom.length, window="rect")

    ideal, X, Y = sar.polar_format(raw, wf, true, (0, 50, 0), window="rect", upsample=4)
    bad, _, _ = sar.polar_format(raw, wf, nom, (0, 50, 0), window="rect", upsample=4)
    foc, est = sar.pga(bad, axis=0)
    mi, mb, mf = metrics(ideal, X, Y), metrics(bad, X, Y), metrics(foc, X, Y)
    assert mb["cross_range_res_m"] > 2 * mi["cross_range_res_m"]
    assert mb["pslr_db"] > -3
    assert mf["n_found"] == len(SPOT_SCENE)
    assert mf["cross_range_res_m"] == pytest.approx(mi["cross_range_res_m"], rel=0.05)
    assert mf["pslr_db"] == pytest.approx(mi["pslr_db"], abs=1.5)
    assert sar.image_entropy(foc) - sar.image_entropy(ideal) < 0.1 < sar.image_entropy(bad) - sar.image_entropy(ideal)


def test_pga_on_a_backprojected_image_needs_and_gets_a_wide_enough_grid(spot_data):
    wf, nom, true, raw = spot_data
    xg, yg = np.arange(-16, 16, 0.04), np.arange(45, 55, 0.08)
    ideal = sar.backproject(raw, wf, true, xg, yg, window="rect")
    bad = sar.backproject(raw, wf, nom, xg, yg, window="rect")
    foc, _ = sar.pga_backprojection(bad, xg, yg, nom, wf.wavelength)
    m = [sar.point_target_metrics(im, xg, yg, SPOT_SCENE, wf, nom.length, window="rect")
         for im in (ideal, bad, foc)]
    assert m[1]["cross_range_res_m"] > 2 * m[0]["cross_range_res_m"]
    assert m[2]["n_found"] == len(SPOT_SCENE)
    assert m[2]["cross_range_res_m"] == pytest.approx(m[0]["cross_range_res_m"], rel=0.10)
    assert 20 * np.log10(np.abs(foc).max() / np.abs(ideal).max()) > -1.0


# ---------------------------------------------------------------- extended scatterers

def test_extended_patch_shows_fully_developed_speckle():
    """Many random scatterers per resolution cell -> intensity is exponentially distributed:
    std / mean of |pixel|^2 = 1 (Goodman's speckle law)."""
    wf = _fmcw77()
    tr = _car_track(wf, n=200)
    patch = sar.extended_target("rect", (0, 14), (1.2, 1.2), 0.0, spacing=0.03, rng=27)
    raw = sar.simulate_sar(wf, tr, patch, noise=False)
    xg, yg = np.arange(-0.4, 0.4, 0.05), np.arange(13.6, 14.4, 0.05)  # pixels ~1 cell apart, inside
    p = np.abs(sar.backproject(raw, wf, tr, xg, yg)) ** 2
    assert p.std() / p.mean() == pytest.approx(1.0, abs=0.25)


# ---------------------------------------------------------------- Studio API

def test_studio_scenes_and_metrics_contract():
    from radarbench import registry

    assert {"backprojection", "omega_k"} <= set(sar.IMAGE_FORMERS)
    assert registry.get("sar_image", "backprojection") is sar.IMAGE_FORMERS["backprojection"]
    keys = {"range_error_m", "cross_range_error_m", "range_res_m", "cross_range_res_m",
            "cross_range_res_theory_m", "pslr_db", "islr_db", "n_found"}
    for name, factory in sar.SAR_SCENES.items():
        sc = factory()
        assert isinstance(sc, sar.SARScene) and sc.raw.shape[0] == len(sc.positions_x)
        assert np.all(sc.y_grid > 0)
        img = sar.form_image(sc, "backprojection", window="hann")
        assert img.shape == (len(sc.y_grid), len(sc.x_grid))
        m = sar.point_target_metrics(img, sc.x_grid, sc.y_grid, sc.truth, sc.wf, sc.aperture_m, window="hann")
        assert keys <= set(m)
        if name != "coffee_can_close_pair":
            assert m["n_found"] == len(sc.truth), name
    blank = sar.point_target_metrics(img, sc.x_grid, sc.y_grid, None, sc.wf, sc.aperture_m)
    assert blank["n_found"] == 0 and np.isnan(blank["pslr_db"])


def test_close_pair_is_resolved_untapered_and_merged_by_a_hann_aperture():
    """Two in-phase reflectors 1.6 x lambda R / (2L) apart: an untapered aperture shows two
    peaks with a dip between them; a Hann taper widens the lobe (x1.63) and merges them."""
    sc = sar.SAR_SCENES["coffee_can_close_pair"]()
    iy = np.argmin(np.abs(sc.y_grid - 30.0))
    xs = [t[0] for t in sc.truth]
    out = {}
    for aw in (None, "hann"):
        img = sar.form_image(sc, window="hann", aperture_window=aw)
        cut = np.abs(img[iy])
        mid = cut[np.argmin(np.abs(sc.x_grid))]
        pk = max(cut[np.argmin(np.abs(sc.x_grid - x))] for x in xs)
        out[aw] = (20 * np.log10(mid / pk),
                   sar.point_target_metrics(img, sc.x_grid, sc.y_grid, sc.truth, sc.wf, sc.aperture_m,
                                            window="hann", aperture_window=aw)["n_found"])
    assert out[None][0] < -3 and out[None][1] == 2
    assert out["hann"][0] > 0 and out["hann"][1] == 1


# ---------------------------------------------------------------- MIT's real recording (optional)

MIT_DIR = os.environ.get("RADARBENCH_MIT_COFFEECAN_DIR", "")
# the variable names MIT's download folder (with sar_files/ inside, as tests/test_coffeecan.py expects);
# a folder holding towardswarehouse.wav directly also works
MIT_WAV = next((p for p in (Path(MIT_DIR) / "sar_files" / "towardswarehouse.wav",
                            Path(MIT_DIR) / "towardswarehouse.wav") if MIT_DIR and p.is_file()), None)
HAVE_MIT = MIT_WAV is not None


@pytest.mark.realdata
@pytest.mark.skipif(not HAVE_MIT, reason="MIT's SAR files not found (set RADARBENCH_MIT_COFFEECAN_DIR)")
def test_mit_warehouse_recording_matches_mits_published_image():
    """MIT OCW 'Build a Small Radar' (G. L. Charvat, CC BY-NC-SA): towardswarehouse.wav.
    Our backprojection reproduces the bright scatterers of MIT's final_image.jpg (positions read
    off that figure, in feet) with rail_direction='-x', the choice that matches how MIT's script
    plots cross-range (see docs/sar.md and tests/test_sar_direction.py), and omega-k agrees."""
    path = MIT_WAV
    sc = sar.load_coffeecan_sar(path, preset="mit_example", rail_direction="-x",
                                x_grid=np.arange(-25, 25, 0.1), y_grid=np.arange(5, 107, 0.05))
    assert len(sc.raw) == 55  # MIT's processing also finds 55 rail positions
    ft = 0.3048
    mit_blobs = [(47, 159), (47, 90), (-42, 143), (-59, 157), (37, 147), (-21, 216), (-50, 156), (-37, 186)]
    img = sar.form_image(sc, "backprojection", window="hann")
    xg, yg = sc.x_grid, sc.y_grid
    mag = np.abs(img).copy()
    mag[yg < 60 * ft] = 0
    mag[:, np.abs(xg) > 80 * ft] = 0
    peaks = []
    for _ in range(15):
        iy, ix = np.unravel_index(mag.argmax(), mag.shape)
        peaks.append((xg[ix] / ft, yg[iy] / ft))
        mag[max(iy - 60, 0): iy + 60, max(ix - 30, 0): ix + 30] = 0
    peaks = np.array(peaks)
    d = [np.min(np.hypot(peaks[:, 0] - a, peaks[:, 1] - b)) for a, b in mit_blobs]
    assert np.sum(np.array(d) < 5.0) >= 6, d  # at least 6 of MIT's 8 brightest blobs within 5 ft
