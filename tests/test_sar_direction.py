"""SAR left/right: which way is +x, and what the direction of travel changes.

First principles: a scatterer at cross-range x0 is closest to the radar when the
radar is at x0, so an image former that is told the true antenna positions must
put it at +x0. These tests build the raw data by hand from the physics (a real
FMCW beat tone, written out here rather than taken from the library's echo
model), so a sign error shared by the simulator and the image formers cannot
hide. They then check the coffee-can loader's ``rail_direction`` option, and
that a moving target's displacement -R v_r / V flips sign with the direction of
travel (velocity vs truth reported, as everywhere in RadarBench).

MIT's real recording is used only when the environment variable
``RADARBENCH_MIT_COFFEECAN_DIR`` points at an existing folder holding MIT's SAR
files; otherwise that test is skipped.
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
STEP = 0.0508  # 2-inch rail steps, as in the MIT course
N_STOPS = 48
CENTRED = (np.arange(N_STOPS) - (N_STOPS - 1) / 2) * STEP  # left end first = cart moving +x
TARGETS = [(+3.0, 25.0), (-2.0, 31.0)]  # one right of centre, one left


def _hand_written_beat(wf, path_in_time_order, targets=TARGETS, noise=0.01, seed=0):
    """Real dechirped beat, straight from the physics of an up-chirp f(t) = f0 + S t:
    mixing it with its echo delayed by tau = 2R/c leaves cos(2 pi (f0 tau + S tau t - S tau^2 / 2))."""
    t = np.arange(wf.n_samples) / wf.sample_rate
    out = np.zeros((len(path_in_time_order), len(t)))
    for x0, y0 in targets:
        for i, xa in enumerate(path_in_time_order):
            tau = 2 * np.hypot(x0 - xa, y0) / C
            out[i] += np.cos(2 * np.pi * (wf.fc * tau + wf.slope * tau * t - 0.5 * wf.slope * tau**2))
    return out + noise * np.random.default_rng(seed).standard_normal(out.shape)


def _peak(img, xg, yg):
    iy, ix = np.unravel_index(np.argmax(np.abs(img)), img.shape)
    return xg[ix], yg[iy]


def _image_both(raw, wf, positions, x0, y0):
    """Peak position near (x0, y0) from backprojection and from omega-k (Hann across the band)."""
    xg, yg = np.arange(x0 - 2.0, x0 + 2.0, 0.01), np.arange(y0 - 3.0, y0 + 3.0, 0.02)
    tr = sar.Track.rail(np.asarray(positions, float).copy())
    return (_peak(sar.backproject(raw, wf, tr, xg, yg, window="hann"), xg, yg),
            _peak(sar.omega_k(raw, wf, tr, xg, yg, window="hann"), xg, yg))


@pytest.mark.parametrize("travel", ["+x", "-x"])
def test_target_right_of_the_rail_images_at_plus_x_for_either_travel_direction(travel):
    """Told the true stop positions, both image formers put each target on its own side,
    within 5 % of a cross-range cell, and agree with each other to well under one cell."""
    wf = cc.coffee_can_fmcw()
    path = CENTRED if travel == "+x" else CENTRED[::-1]
    raw = _hand_written_beat(wf, path)
    for x0, y0 in TARGETS:
        cell_x = wf.wavelength * y0 / (2 * N_STOPS * STEP)  # lambda R / 2L
        cell_y = C / (2 * wf.bandwidth)
        bp, wk = _image_both(raw, wf, path, x0, y0)
        assert np.sign(bp[0]) == np.sign(x0) and np.sign(wk[0]) == np.sign(x0)
        assert abs(bp[0] - x0) < 0.05 * cell_x and abs(wk[0] - x0) < 0.05 * cell_x, (bp, wk, cell_x)
        assert abs(bp[1] - y0) < 0.1 * cell_y and abs(wk[1] - y0) < 0.1 * cell_y, (bp, wk, cell_y)
        assert abs(bp[0] - wk[0]) < 0.1 * cell_x and abs(bp[1] - wk[1]) < 0.1 * cell_y


def test_wrong_rail_direction_mirrors_the_image_exactly():
    """Cart really moved -x but the stops are assumed to go +x: every target lands at -x0
    (same range, still sharp). This is the whole MIT 'mirror' effect in one line."""
    wf = cc.coffee_can_fmcw()
    raw = _hand_written_beat(wf, CENTRED[::-1])
    for x0, y0 in TARGETS:
        bp, wk = _image_both(raw, wf, CENTRED, -x0, y0)
        cell_x = wf.wavelength * y0 / (2 * N_STOPS * STEP)
        assert abs(bp[0] + x0) < 0.05 * cell_x and abs(wk[0] + x0) < 0.05 * cell_x


def test_coffee_can_loader_rail_direction_option(tmp_path):
    """A synthetic WAV recorded with the cart moving right to left (-x). rail_direction='-x'
    (or the older reverse=True) puts the reflectors where they are; the default '+x' mirrors them."""
    sc_true = [(-3.0, 25.0, 5.0), (4.0, 40.0, 5.0)]
    cc.synthesize_recording("sar", tmp_path / "rtl.wav", scatterers=sc_true, rail_positions=CENTRED[::-1],
                            ramps_per_position=4, rng=31)
    grid = dict(x_grid=np.arange(-8, 8, 0.05), y_grid=np.arange(18, 46, 0.1))
    truth = [(x, y, "t") for x, y, _ in sc_true]
    mirrored = [(-x, y, "t") for x, y, _ in sc_true]
    right = sar.load_coffeecan_sar(tmp_path / "rtl.wav", rail_direction="-x", **grid)
    assert right.meta["rail_direction"] == "-x" and right.get_track().velocity_x < 0
    alias = sar.load_coffeecan_sar(tmp_path / "rtl.wav", rail_direction="right_to_left", **grid)
    old = sar.load_coffeecan_sar(tmp_path / "rtl.wav", reverse=True, **grid)
    assert np.array_equal(right.positions_x, alias.positions_x) and np.array_equal(right.positions_x, old.positions_x)
    wrong = sar.load_coffeecan_sar(tmp_path / "rtl.wav", **grid)
    assert wrong.meta["rail_direction"] == "+x" and wrong.get_track().velocity_x > 0
    for method in ("backprojection", "omega_k"):
        m = sar.point_target_metrics(sar.form_image(right, method), right.x_grid, right.y_grid, truth, right.wf,
                                     right.aperture_m, window="hann")
        assert m["n_found"] == 2 and m["cross_range_error_m"] < 0.1 and m["range_error_m"] < 0.25, (method, m)
        mw = sar.point_target_metrics(sar.form_image(wrong, method), wrong.x_grid, wrong.y_grid, mirrored,
                                      wrong.wf, wrong.aperture_m, window="hann")
        assert mw["n_found"] == 2 and mw["cross_range_error_m"] < 0.1, (method, mw)
    with pytest.raises(ValueError):
        sar.load_coffeecan_sar(tmp_path / "rtl.wav", rail_direction="up")
    with pytest.raises(ValueError):
        sar.load_coffeecan_sar(tmp_path / "rtl.wav", rail_direction="+x", reverse=True)


@pytest.mark.parametrize("travel", [+1, -1])
def test_moving_target_shift_follows_the_signed_platform_velocity(travel):
    """x shift = -R v_r / V with V signed along +x: travelling -x flips the shift. Checked with
    backprojection and omega-k; the radial velocity recovered from the shift is compared to truth,
    and the platform velocity used (from the track's timestamps) to the true one."""
    wf = orad.FMCW(fc=76.5e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                   n_samples=400, n_chirps=1)
    n = 400
    v = wf.wavelength / 4 / wf.pri
    tr = sar.Track.linear([-travel * (n - 1) * v * wf.pri / 2, 0, 0], [travel * v, 0, 0], n, wf.pri)
    assert tr.velocity_x == pytest.approx(travel * v, rel=1e-9)  # platform velocity vs truth
    x0, y0, vr_true = 0.3, 22.0, 0.5
    raw = sar.simulate_sar(wf, tr, [CartesianTarget(x=x0, y=y0, vy=vr_true, snr_db=0.0)], rng=5)
    pred = sar.moving_target_shift(y0, vr_true, tr.velocity_x)
    assert np.sign(pred) == -travel
    xg, yg = np.arange(x0 + pred - 0.25, x0 + pred + 0.25, 0.002), np.arange(21.7, 22.3, 0.005)
    xs = []
    for f in (sar.backproject, sar.omega_k):
        r = sar.impulse_response(f(raw, wf, tr, xg, yg), xg, yg)
        shift = r["x"] - x0
        assert shift == pytest.approx(pred, rel=0.01), f.__name__
        vr_est = sar.radial_velocity_from_shift(shift, y0, tr.velocity_x)
        assert vr_est == pytest.approx(vr_true, abs=0.005), f.__name__  # radial velocity vs truth
        assert r["y"] == pytest.approx(y0, abs=0.03)
        xs.append(r["x"])
    cell_x = wf.wavelength * y0 / (2 * tr.length)
    assert abs(xs[0] - xs[1]) < 0.1 * cell_x  # backprojection and omega-k agree


# ---------------------------------------------------------------- MIT's real recording (optional)

MIT_DIR = os.environ.get("RADARBENCH_MIT_COFFEECAN_DIR", "")
# the variable names MIT's download folder (with sar_files/ inside, as tests/test_coffeecan.py expects);
# a folder holding towardswarehouse.wav directly also works
MIT_WAV = next((p for p in (Path(MIT_DIR) / "sar_files" / "towardswarehouse.wav",
                            Path(MIT_DIR) / "towardswarehouse.wav") if MIT_DIR and p.is_file()), None)
HAVE_MIT = MIT_WAV is not None


@pytest.mark.realdata
@pytest.mark.skipif(not HAVE_MIT, reason="MIT's SAR files not found (set RADARBENCH_MIT_COFFEECAN_DIR)")
def test_mit_figure_is_our_image_with_rail_direction_minus_x():
    """MIT's final_image.jpg blobs (ft, read off the figure) match rail_direction='-x' and match
    the default '+x' only after mirroring x: the two choices are exact mirror images."""
    ft = 0.3048
    grid = dict(x_grid=np.arange(-25, 25.001, 0.1), y_grid=np.arange(18, 70, 0.1))
    path = MIT_WAV
    plus = sar.load_coffeecan_sar(path, preset="mit_example", **grid)
    minus = sar.load_coffeecan_sar(path, preset="mit_example", rail_direction="-x", **grid)
    assert np.allclose(minus.positions_x, -plus.positions_x)
    a = np.abs(sar.form_image(plus, "backprojection"))
    b = np.abs(sar.form_image(minus, "backprojection"))
    assert np.allclose(b, a[:, ::-1], rtol=1e-6, atol=1e-9 * a.max())  # exact mirror (symmetric x grid)
    mit_blobs = [(47, 159), (47, 90), (-42, 143), (-59, 157), (37, 147), (-50, 156)]

    def matches(img, sign):
        mag = img.copy()
        mag[:, np.abs(minus.x_grid) > 80 * ft] = 0
        peaks = []
        for _ in range(15):
            iy, ix = np.unravel_index(mag.argmax(), mag.shape)
            peaks.append((minus.x_grid[ix] / ft, minus.y_grid[iy] / ft))
            mag[max(iy - 60, 0): iy + 60, max(ix - 30, 0): ix + 30] = 0
        p = np.array(peaks)
        return sum(np.min(np.hypot(p[:, 0] - sign * x, p[:, 1] - y)) < 5.0 for x, y in mit_blobs)

    assert matches(b, +1) >= 5  # '-x' reproduces MIT's figure as plotted
    assert matches(a, -1) >= 5 and matches(a, +1) <= 2  # '+x' is its mirror
