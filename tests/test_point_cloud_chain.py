"""Raw samples to points beside OpenRadar's re-creation of TI's chain (docs/validation.md, section 15; bar in
``tests/evidence/point_cloud/bar.json``).

* Golden tests: OpenRadar's stored outputs on two scenes stored sample by sample; OpenRadar is not needed.
* Theory: both chains against the exact truth of simulated targets, and TI's two-row height formula.
* Live tests (skipped without ``RADARBENCH_OPENRADAR_DIR``): fresh scenes, and OpenRadar's defects shown one by one.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import numpy as np
import pytest

import radarbench as rb
from radarbench import ti_style
from radarbench.angle import array_steering, estimate_angle, estimate_az_el, fft_angle
from radarbench.processing import doppler_process
from radarbench.simulate import Target, simulate_frame
from radarbench.validation import point_cloud_chain as pc

HERE = Path(__file__).parent
BAR = json.loads((HERE / "evidence/point_cloud/bar.json").read_text())
GOLDEN = json.loads((HERE / "evidence/point_cloud/golden.json").read_text())
SCENES = {s["name"]: s for s in GOLDEN["scenes"]}
live = pytest.mark.skipif(pc.openradar_dir() is None, reason="needs a clone of OpenRadar (RADARBENCH_OPENRADAR_DIR)")


def _load(name):
    s = SCENES[name]
    samples = np.frombuffer(base64.b64decode(s["samples"]), dtype="<i2").reshape(s["shape"])
    cplx = {k: np.array(s[k]) @ np.array([1, 1j]) for k in ("antennas", "compensated")}
    return pc.golden_waveform(name), pc.golden_raw(samples), s, cplx


def _rel(a, b):
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


def _check_golden(name, raw=None):
    """Every stage of RadarBench against the stored OpenRadar numbers, with the bar's tolerances."""
    tol = BAR["a_deterministic_stages"]["tolerances"]
    wf, stored, s, ref = _load(name)
    raw = stored if raw is None else raw
    cells = np.array(s["cells_range_doppler"])
    r, row = cells[:, 0], pc.doppler_index(cells[:, 1], wf.n_pulses)
    rd = doppler_process(wf.range_compress(wf.to_virtual(raw), "hann", None), "hann")
    assert _rel(np.conj(rd[:, row, r].T), ref["antennas"]) <= tol["doppler_fft"]
    comp = wf.compensate_doppler(rd, wf.velocity_axis(None))
    assert _rel(np.conj(comp[:, row, r].T), ref["compensated"]) <= tol["tdm_phase_compensation"]
    assert np.allclose(np.sum(np.log2(np.abs(rd[:, row, r])), axis=0), s["log_map_at_cells"], rtol=1e-9)
    ref_points = np.array(s["points"])
    mine = pc.rows_from_detections(ti_style.ti_style_points(raw, wf).detections)
    assert len(mine) == 4 and pc.same_points(mine, ref_points)
    full = pc.rows_from_detections(rb.RadarPipeline(wf).process(raw).detections)
    assert pc.same_points(full, np.array(s["default_chain"]), atol=1e-4)  # the default chain has not moved
    assert pc.partners(full, ref_points, wf).all() and pc.partners(ref_points, full, wf).all()


@pytest.mark.parametrize("name", sorted(SCENES))
def test_golden(name):
    assert SCENES[name]["margin"] > 1e-4  # no decision in the scene is a near tie
    _check_golden(name)


@pytest.mark.parametrize("name", sorted(SCENES))
def test_golden_passes_with_ulp_perturbed_inputs(name):
    """Another platform's last digits (relative noise of one ulp on every sample, three draws) change nothing."""
    _wf, raw, _s, _ref = _load(name)
    rng = np.random.default_rng(0)
    eps = np.finfo(float).eps
    for _ in range(3):
        _check_golden(name, raw * (1 + eps * (rng.choice([-1, 1], raw.shape) + 1j * rng.choice([-1, 1], raw.shape))))


# ------------------------------------------------------------------------------------------------ theory

def test_both_chains_against_exact_truth():
    """Single targets: RadarBench within a tenth of a bin in range, speed and azimuth; the TI-style chain, which
    rounds to bins, within one. With an elevated row both also find the height."""
    rng = np.random.default_rng(5)
    for name in ("2tx_odd", "3tx"):
        wf = pc.golden_waveform(name)
        chains = pc.make_chains(wf)
        dr, dv = wf.range_axis(None)[1], wf.wavelength / (2 * wf.n_pulses * wf.pri)
        for _ in range(12):
            w = rng.uniform(-0.35, 0.35) if wf.n_tx == 3 else 0.0
            u, v = rng.uniform(-0.6, 0.6), rng.choice([-1, 1]) * rng.uniform(0.25, 0.85) * wf.max_velocity
            r = rng.uniform(0.2, 0.75) * wf.max_range
            el, az = math.asin(w), math.atan2(u, math.sqrt(1 - u * u - w * w))
            raw = simulate_frame(wf, [Target(r, v, math.degrees(az), snr_db=15.0, elevation_deg=math.degrees(el))], rng=rng)
            mid = r + v * 0.5 * wf.n_pulses * wf.pri
            for chain, limit in (("radarbench", 0.1), ("reference", 1.0)):
                p = max(chains[chain](raw), key=lambda q: q[5])
                assert abs(p[0] - mid) < limit * dr and abs(p[1] - v) < limit * dv
                assert abs(p[2] / p[0] - u) < limit / 32 + (0.002 if chain == "radarbench" else 0)
                assert abs(p[4] / p[0] - w) < 0.05
                assert np.linalg.norm(p[2:5]) == pytest.approx(p[0], rel=1e-9)  # x, y, z are at the measured range


def test_two_row_height_formula_is_exact_between_bins():
    """Both rows share the same middle, so reading them at the same (wrong by up to half) bin costs nothing."""
    wf = pc.golden_waveform("3tx")
    for u, w in ((0.011, 0.2), (-0.37, -0.3), (0.5, 0.0)):
        el, az = math.asin(w), math.atan2(u, math.sqrt(1 - u * u - w * w))
        x = array_steering(wf.positions, wf.wavelength, math.degrees(az), math.degrees(el))
        got_u, got_w = ti_style.direction_cosines(x, wf)
        assert abs(got_u[0] - u) <= 1 / 64 + 1e-12 and got_w[0] == pytest.approx(w, abs=1e-12)


def test_xyz_conversion_is_the_same_formula():
    rng = np.random.default_rng(1)
    u, w = rng.uniform(-0.7, 0.7, 200), rng.uniform(-0.7, 0.7, 200)
    assert pc.xyz_difference(u, w, rng.uniform(1, 200, 200)) <= \
        BAR["a_deterministic_stages"]["tolerances"]["xyz_from_range_and_direction_cosines_m"]


def test_tdm_correction_is_needed_and_has_the_right_sign():
    """A target straight ahead moving at v: without the correction the second transmitter's antennas are turned by
    4 pi v Tc / lambda, which reads as a wrong angle; with it the angle is right."""
    wf = pc.golden_waveform("2tx_odd")
    v = 0.6 * wf.max_velocity
    raw = simulate_frame(wf, [Target(5.0, v, 0.0, snr_db=20.0)], rng=np.random.default_rng(0))
    res = rb.RadarPipeline(wf).process(raw)
    d = res.detections[0]
    x = res.rd_cube[:, d.doppler_bin, d.range_bin]
    turn = 4 * np.pi * wf.velocity_axis(None)[d.doppler_bin] * wf.base.pri / wf.wavelength
    assert abs(d.angle_deg) < 0.2
    uncorrected = x * np.exp(-1j * turn * np.repeat([0, 1], 4))
    assert abs(estimate_angle(uncorrected, wf)[0]) > 2.0


# ----------------------------------------------------------------------------------- a bug fixed on the way

def test_fft_angle_does_not_mirror_arrays_numbered_right_to_left():
    """TI numbers its antennas right to left; fft_angle used to assume left to right and gave -20 deg for +20."""
    base = rb.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=50e-6, sample_rate=4e6, n_samples=128, n_chirps=32, n_rx=8)
    h = base.wavelength / 2
    for order in (range(8), range(0, -8, -1), (4, 5, 6, 7, 0, 1, 2, 3)):
        wf = rb.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=50e-6, sample_rate=4e6, n_samples=128, n_chirps=32, n_rx=8,
                     rx_positions=tuple((i * h, 0.0) for i in order))
        x = array_steering(wf.positions, wf.wavelength, 20.0)[0]
        assert estimate_angle(x, wf, "fft")[0] == pytest.approx(20.0, abs=0.1)
    # left-to-right arrays: the numbers from before the fix
    x = np.random.default_rng(0).standard_normal(8) + 1j
    spec = np.fft.fftshift(np.fft.fft(x * np.ones(8), n=64, axis=-1), axes=-1)
    ang, p = fft_angle(x, base)
    assert np.allclose(p, (np.abs(spec) ** 2)[-len(p):], rtol=1e-12, atol=1e-12 * p.max()) and len(ang) == len(p)


def test_fft_angle_refuses_arrays_an_fft_cannot_handle():
    """A gap in the line used to give 12.8 deg for a target at 20 deg, silently. Bartlett handles these layouts."""
    kw = dict(fc=77e9, bandwidth=1e9, chirp_duration=50e-6, sample_rate=4e6, n_samples=128, n_chirps=32, n_rx=8)
    h = rb.FMCW(**kw).wavelength / 2
    gap = [(i * h, 0.0) for i in (0, 1, 2, 3, 8, 9, 10, 11)]
    grid = [(i * h, j * h) for j in range(2) for i in range(4)]
    for layout in (gap, grid):
        wf = rb.FMCW(**kw, rx_positions=tuple(layout))
        x = array_steering(wf.positions, wf.wavelength, 20.0)[0]
        with pytest.raises(ValueError, match="evenly spaced"):
            fft_angle(x, wf)
        with pytest.raises(ValueError, match="evenly spaced"):
            estimate_angle(x, wf, "fft")
        assert estimate_angle(x, wf, "bartlett")[0] == pytest.approx(20.0, abs=0.1)
        assert estimate_az_el(x, wf, "fft")[0] == pytest.approx(20.0, abs=0.1)  # what the pipeline calls: unaffected


# ------------------------------------------------------------------------------------- the opt-in chain

def test_log_cfar_by_hand():
    s = np.zeros((1, 40))
    s[0, 20] = 10.0
    s[0, 24:32] = 4.0  # one side is loud: the smaller-of rule ignores it
    s[0, 0] = 10.0
    for mode, noise in (("ca", 2.0), ("caso", 0.0), ("cago", 4.0)):
        cfg = ti_style.LogCFAR(mode, window=8, guard=3, wrap=False, threshold_db=7 * ti_style.DB_PER_LOG2)
        mask, n = ti_style.log_cfar_1d(s, cfg, 1, axis=1)
        assert n[0, 20] == pytest.approx(noise) and mask[0, 20] == (10 > 7 + noise)
        assert mask[0, 0]  # at the edge only the inner side is used
    with pytest.raises(ValueError):
        ti_style.log_cfar_1d(np.zeros((1, 20)), ti_style.LogCFAR(), 1, axis=1)
    with pytest.raises(ValueError):
        ti_style.log_cfar_1d(s, ti_style.LogCFAR(mode="median"), 1, axis=1)


def test_dc_range_signature_removal_adds_nothing_to_clutter_removal():
    """TI's calibDcRangeSig subtracts one fixed value per antenna and range bin from every chirp; subtracting the
    frame's mean chirp removes any such value, so it cannot be what clears range bin 0."""
    from radarbench.processing import remove_static_clutter

    rng = np.random.default_rng(2)
    rc = rng.standard_normal((8, 33, 64)) + 1j * rng.standard_normal((8, 33, 64))
    signature = 1e3 * (rng.standard_normal((8, 1, 64)) + 1j)
    assert np.allclose(remove_static_clutter(rc + signature), remove_static_clutter(rc), atol=1e-10)


def test_ti_style_input_checks():
    wf = pc.golden_waveform("2tx_odd")
    with pytest.raises(ValueError, match="raw shape"):
        ti_style.ti_style_points(np.zeros((4, 10, 64)), wf)
    square = rb.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=50e-6, sample_rate=4e6, n_samples=64, n_chirps=32, n_rx=3,
                     rx_positions=((0, 0), (0.002, 0), (0, 0.002)))
    with pytest.raises(ValueError, match="row"):
        ti_style.direction_cosines(np.ones((1, 3), complex), square)
    assert ti_style.ti_style_points(np.zeros(wf.raw_shape, complex), wf).detections == []


def test_simulated_scenes_pass_the_bar():
    """Part b in simulation, on 20 scenes (the full 200 are in docs/validation.md)."""
    from radarbench.validation import raw_adc_awr1843 as gao

    wf = gao.waveform()
    chains = pc.make_chains(wf)
    rng = np.random.default_rng(3)
    found, share = {k: [] for k in chains}, []
    for _ in range(20):
        raw, truth = pc.isolated_scene(wf, rng)
        rows = {k: fn(raw) for k, fn in chains.items()}
        for k in chains:
            found[k].append(pc.truth_partners(truth, rows[k], wf))
        share += [pc.partners(rows["radarbench"], rows["reference"], wf),
                  pc.partners(rows["reference"], rows["radarbench"], wf)]
    assert all(np.concatenate(v).mean() >= 0.95 for v in found.values())
    assert np.concatenate(share).mean() >= 0.95


def test_partner_limits():
    wf = pc.golden_waveform("2tx_odd")
    dr, dv = wf.range_axis(None)[1], wf.wavelength / (2 * wf.n_pulses * wf.pri)

    def row(r, v, u):
        return np.array([[r, v, r * u, r * math.sqrt(1 - u * u), 0.0, 1.0]])
    a = row(50 * dr, 3 * dv, 0.1)
    assert pc.partners(a, row(51 * dr, 2 * dv, 0.1 + 1 / 32), wf).all()
    assert not pc.partners(a, row(52 * dr, 3 * dv, 0.1), wf).any()
    assert not pc.partners(a, row(50 * dr, 5 * dv, 0.1), wf).any()
    assert not pc.partners(a, row(50 * dr, 3 * dv, 0.14), wf).any()
    edge = 16 * dv  # the fastest bin and the slowest are neighbours: Doppler wraps round
    assert pc.partners(row(50 * dr, edge, 0.1), row(50 * dr, -edge, 0.1), wf).all()
    assert not len(pc.partners(pc.EMPTY, a, wf)) and not pc.partners(a, pc.EMPTY, wf).any()


def test_results_file_uses_the_bar_and_its_split():
    from radarbench.validation import filters_real as fr

    res = json.loads((HERE / "evidence/point_cloud/results.json").read_text())
    assert res["partners_bar_met"] is False  # stated as found: the chains do not give the same points on real data
    assert res["recordings"] == {"held_out": list(fr.HELD_OUT), "final_exam": list(fr.FINAL_EXAM)}
    for part in ("held_out", "final_exam"):
        s = res[part]["score"]["all"]["radarbench"]
        assert s["range"]["ci"][1] <= 0.5 and s["azimuth"]["ci"][1] <= 3.0 and s["velocity"]["ci"][1] <= 0.5
        for q in ("points_in_bin_0", "points_elsewhere_beyond_bin_0"):  # "0 m" points are counted on their own
            assert res[part]["score"]["all"]["radarbench"][q]["value"] > res[part]["score"]["all"]["reference"][q]["value"]
        shares = res[part]["partners"]
        assert min(shares["radarbench->reference"]["share"], shares["reference->radarbench"]["share"]) < 0.90


# ----------------------------------------------------------------------------------------- live OpenRadar

@live
@pytest.mark.parametrize("name", ("2tx_odd", "3tx", "recordings"))
def test_live_every_stage_meets_the_bar(name):
    from radarbench.validation import raw_adc_awr1843 as gao

    wf = gao.waveform() if name == "recordings" else pc.golden_waveform(name)
    op, tol = pc.load_openradar(), BAR["a_deterministic_stages"]["tolerances"]
    rng = np.random.default_rng(77)
    for _ in range(5):
        raw = simulate_frame(wf, [Target(float(rng.uniform(0.15, 0.85) * wf.max_range), float(rng.uniform(-0.9, 0.9)
                                  * wf.max_velocity), float(rng.uniform(-50, 50)), snr_db=float(rng.uniform(-10, 5)),
                                  elevation_deg=float(rng.uniform(-20, 20)) if wf.n_tx == 3 else 0.0) for _ in range(5)],
                             rng=rng)
        d = pc.stage_differences(raw, wf, op)
        assert d["virtual_order_identical"] and d["angle_bins_identical"]
        assert d["range_fft"] <= tol["range_fft"] and d["doppler_fft"] <= tol["doppler_fft"]
        assert d["tdm_compensation"] <= tol["tdm_phase_compensation"] and d["angle_fft"] <= tol["angle_fft"]
        assert d["xyz_m"] <= tol["xyz_from_range_and_direction_cosines_m"]
        mine = pc.rows_from_detections(ti_style.ti_style_points(raw, wf).detections)
        assert pc.same_points(mine, pc.reference_points(raw, wf, op))


@live
@pytest.mark.parametrize("mode,wrap", [("ca", True), ("caso", False), ("cago", False), ("caso", True)])
def test_live_log_cfar(mode, wrap):
    op = pc.load_openradar()
    x = np.random.default_rng(4).standard_normal(60)
    ref, noise = {"ca": op.ca_, "caso": op.caso_, "cago": op.cago_}[mode](
        x, guard_len=3, noise_len=5, mode="wrap" if wrap else "constant", l_bound=1.0)
    cfg = ti_style.LogCFAR(mode, 5, 3, wrap, ti_style.DB_PER_LOG2)
    mask, mine = ti_style.log_cfar_1d(x, cfg, 1)
    assert np.allclose(mine, noise, atol=1e-12) and np.array_equal(mask, x > ref)


@live
def test_live_openradar_defects():
    """Each defect of OpenRadar as published, against theory, and that the listed patch cures it."""
    plain, fixed = pc.load_openradar(patched=False), pc.load_openradar()

    def plane_wave(u, w):  # TI's layout: 8 antennas in a row, 4 more half a wavelength higher over the middle
        h, e = np.r_[np.arange(8), np.arange(4) + 2], np.r_[np.zeros(8), np.ones(4)]
        return np.exp(1j * np.pi * (h * u - e * w))[:, None]

    # height: a target at z = 0 is reported far below; correct with the patch
    assert plain.naive_xyz(plane_wave(0.25, 0.0))[2][0] == pytest.approx(-0.375, abs=1e-6)
    assert fixed.naive_xyz(plane_wave(0.25, 0.0))[2][0] == pytest.approx(0.0, abs=1e-6)
    assert fixed.naive_xyz(plane_wave(0.25, 0.2))[2][0] == pytest.approx(0.2, abs=1e-6)
    # its other 3-D function: the point is not at the measured range (10 m)
    _, _, _, xyz = plain.beamforming_naive_mixed_xyz(plane_wave(0.0, 0.5).T, np.array([100]), 0.1, method="Bartlett")
    assert np.linalg.norm(xyz[:, 0]) == pytest.approx(11.547, abs=1e-3)
    # TDM correction and grouping: errors as published
    phase = np.exp(2j * np.pi * 10 * np.repeat([0, 1], 4) / 256)[None, :, None]
    with pytest.raises(TypeError):
        plain.add_doppler_compensation(phase.copy(), 2, np.array([10]), 128)
    assert np.allclose(np.angle(fixed.add_doppler_compensation(phase.copy(), 2, np.array([10]), 128)), 0, atol=1e-6)
    with pytest.raises(IndexError):  # its result array has no rows
        plain.peak_grouping(np.array([[5, 6, 3]]), np.zeros(128 * 128), 128, 100, 1, 1, 1)
    # the complex product inside it: j c conj(v), not c v
    c, v = np.exp(-0.3j), np.exp(0.8j)
    as_written = (c.real * v.imag - c.imag * v.real) + 1j * (c.imag * v.imag + c.real * v.real)
    assert np.isclose(as_written, 1j * c * np.conj(v)) and not np.isclose(as_written, c * v)
    # the index-to-sign rule for an odd number of loops
    assert plain.DOPPLER_IDX_TO_SIGNED(127, 255) == -128
