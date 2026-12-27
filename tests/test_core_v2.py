"""Core v2 checks: CFAR threshold physics (C5, C6, C7), real-ADC CW invalid bins,
and the FMCW centre-of-sweep wavelength followed through velocity, angle, TDM-MIMO
and SAR. Every test compares against a prediction from first principles, and
radar results report velocity (Doppler vs truth) next to range."""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
import pytest

import radarbench as orad
from radarbench import cfar, sar
from radarbench.bench import SCENARIOS
from radarbench.coffeecan import coffee_can_doppler
from radarbench.simulate import simulate_frame
from radarbench.waveforms.base import C


def _within_3_sigma(hits: int, cells: int, pfa: float, slack: float = 1.0) -> bool:
    """Binomial count check. ``slack`` > 1 widens sigma for windowed (correlated) cells."""
    exp = pfa * cells
    return abs(hits - exp) <= 3 * slack * math.sqrt(exp) + 1


# ------------------------------------------------------------------ alpha maths (C1, C5)

def test_so_single_cell_alpha_matches_closed_form():
    """SO with one cell per side: s = min of two Exp(1) = Exp(2), so Pfa = 2 / (2 + alpha)
    and alpha = 2 / pfa - 2. Needs the quadrature grid to reach tiny s (C5)."""
    for pfa in (1e-3, 1e-6):
        assert cfar.alpha_go_so(1, pfa, "so", 1) == pytest.approx(2 / pfa - 2, rel=1e-6)


def test_os_quadrature_matches_rohling_closed_form_even_for_k1():
    for n, k in [(4, 1), (16, 12), (80, 60)]:
        a = cfar.alpha_os(n, k, 1e-6)  # closed form
        assert cfar.pfa_os(a, n, k, 1) == pytest.approx(1e-6, rel=1e-5)  # quadrature


def test_os_alpha_for_summed_channels_is_fast_and_matches_monte_carlo():
    """C1: the first-call alpha table no longer needs a 200k-sample simulation."""
    cfar.alpha_os.cache_clear()
    t0 = time.perf_counter()
    a = cfar.alpha_os(48, 36, 1e-4, 8)
    assert time.perf_counter() - t0 < 1.0

    def sampler(rng, n):
        cells = rng.gamma(8, 1.0, size=(n, 48))
        return np.partition(cells, 35, axis=1)[:, 35]

    assert a == pytest.approx(cfar._mc_alpha(sampler, 1e-4, 8, 200_000, 3), rel=3e-3)


def test_non_integer_os_cells_use_the_gamma_function_form():
    # real-valued N, k (an effective cell count) must agree with the quadrature
    s, w = cfar._os_grid(8.8, 6.6, 1)
    assert cfar.alpha_os(8.8, 6.6, 1e-6) == pytest.approx(cfar._alpha_from_density(s, w, 1e-6, 1), rel=1e-6)
    assert cfar.alpha_os(16.0, 12.0, 1e-6) == pytest.approx(cfar.alpha_os(16, 12, 1e-6), rel=1e-9)


# ------------------------------------------------------------------ window correlation (C6)

def test_measured_noise_correlation_matches_hann_theory():
    """Hann^2 = 3/8 - cos/2 + cos(2x)/8, so neighbouring-bin amplitude correlation is
    (1/4)/(3/8) = 2/3 and two bins apart (1/16)/(3/8) = 1/6; power correlation is |r|^2."""
    from radarbench.pipeline import noise_correlation
    wf = SCENARIOS["traffic_cw_24ghz"].waveform
    rho_d, _ = noise_correlation(wf, orad.PipelineSettings(), None, 4)
    assert rho_d[1] == pytest.approx(4 / 9, abs=0.02)
    assert rho_d[2] == pytest.approx(1 / 36, abs=0.01)
    assert rho_d[3] < 0.005
    rect, _ = noise_correlation(wf, orad.PipelineSettings(doppler_window="rect"), None, 4)
    assert rect[1] < 0.005


def test_effective_cells_formula():
    off = cfar.ring_offsets((2, 0), (8, 0))
    assert len(off) == 16
    assert cfar.effective_cells(off, [1.0]) == 16  # independent cells
    # Hann: per side of 8 contiguous cells sum_ij rho = 8 + 2(7*4/9 + 6/36) = 14.556
    expect = 16**2 / (2 * (8 + 2 * (7 * 4 / 9 + 6 / 36)))
    assert cfar.effective_cells(off, [1, 4 / 9, 1 / 36]) == pytest.approx(expect, rel=1e-9)


@pytest.mark.parametrize("method", ["ca", "os"])
def test_cw_hann_noise_only_pfa_matches_design(method):
    """C6: 16 Doppler training cells, Hann window, Pfa 1e-3, I/Q CW with 4 channels."""
    wf = SCENARIOS["traffic_cw_24ghz"].waveform
    p = orad.RadarPipeline(wf, orad.PipelineSettings(pfa=1e-3, cfar_method=method))
    ok = ~p._notch
    rng = np.random.default_rng(101)
    hits = cells = 0
    for _ in range(40):
        fr = p.process(simulate_frame(wf, [], rng=rng))
        h = (fr.power > fr.threshold)[ok]
        hits, cells = hits + int(h.sum()), cells + h.size
    # before the fix: ~1.45e-3 (CA); neighbouring Hann bins are correlated, so
    # allow sigma x 1.3 for clustered hits
    assert _within_3_sigma(hits, cells, 1e-3, slack=1.3), (hits, cells * 1e-3)


# ------------------------------------------------------------------ real-ADC CW (invalid bins)

def test_real_adc_cw_flags_the_empty_half():
    wf = coffee_can_doppler()
    va = wf.velocity_axis()
    bad = wf.invalid_doppler_bins()
    assert bad[va < -2 * abs(va[1] - va[0])].all()  # the removed (negative-velocity) half
    assert not bad[(va > 2) & (va < va.max() - 2)].any()  # the kept half
    assert dataclasses.replace(wf, complex_adc=True).invalid_doppler_bins() is None


@pytest.mark.parametrize("method", ["ca", "os"])
def test_real_adc_cw_noise_only_pfa_and_no_edge_alarms(method):
    """Before: the zeroed half trained the CFAR (false alarms near +-1045/1120 m/s and
    round-off "targets" at negative speed). After: Pfa at design, nothing at v < 0."""
    wf = coffee_can_doppler()
    for pfa in (1e-3,):
        p = orad.RadarPipeline(wf, orad.PipelineSettings(pfa=pfa, cfar_method=method, max_detections=None))
        ok = ~(p._notch | p._invalid)
        rng = np.random.default_rng(7)
        hits = cells = 0
        neg = 0
        for _ in range(60):
            fr = p.process(simulate_frame(wf, [], rng=rng))
            h = (fr.power > fr.threshold)[ok]
            hits, cells = hits + int(h.sum()), cells + h.size
            neg += sum(d.velocity < 0 for d in fr.detections)
        assert neg == 0
        assert _within_3_sigma(hits, cells, pfa, slack=1.3), (hits, cells * pfa)
    # and at the default Pfa (1e-6) a noise-only run is clean
    p = orad.RadarPipeline(wf, orad.PipelineSettings(cfar_method=method))
    rng = np.random.default_rng(8)
    assert sum(len(p.process(simulate_frame(wf, [], rng=rng)).detections) for _ in range(30)) <= 1


def test_real_adc_cw_speeds_within_one_bin():
    """+-3 m/s and 12 m/s movers: a single real channel measures speed |v| only."""
    wf = coffee_can_doppler()
    vbin = abs(wf.velocity_axis()[1] - wf.velocity_axis()[0])
    p = orad.RadarPipeline(wf, orad.PipelineSettings())
    for v in (-3.0, 3.0, 12.0):
        fr = p.process(simulate_frame(wf, [orad.Target(20, v, snr_db=10)], rng=int(abs(v) * 10 + (v < 0))))
        assert fr.detections, v
        best = min(fr.detections, key=lambda d: abs(d.velocity - abs(v)))
        assert abs(best.velocity - abs(v)) < vbin, (v, best.velocity)  # velocity vs truth
        assert all(d.velocity >= 0 for d in fr.detections)


# ------------------------------------------------------------------ starved rings (C2), quantised maps (C7)

def test_direct_cfar_with_wide_notch_has_no_nan():
    sc = SCENARIOS["street_77ghz"]
    _, raw, _ = next(sc.frames())
    p = orad.RadarPipeline(sc.waveform, orad.PipelineSettings(clutter="mti2"))
    fr = p.process(raw)
    ex = np.repeat(p._notch[:, None], fr.power.shape[1], axis=1)
    for f in (cfar.ca_cfar_2d, cfar.os_cfar_2d):
        r = f(fr.power, (2, 2), (4, 8), 1e-6, n_integrated=8, exclude=ex)
        assert np.all(np.isfinite(r.threshold))


@pytest.mark.parametrize("f", [cfar.ca_cfar_2d, cfar.os_cfar_2d])
def test_integer_quantised_map_pfa_at_design(f):
    """C7: exponential noise of mean 2 LSB, truncated to integers (FPGA output)."""
    hits = cells = 0
    for seed in range(3):
        x = np.floor(np.random.default_rng(seed).exponential(2.0, (256, 512)))
        m = f(x, (2, 2), (4, 8), 1e-4).mask[:, 12:-12]
        hits, cells = hits + int(m.sum()), cells + m.size
    assert _within_3_sigma(hits, cells, 1e-4), (hits, cells * 1e-4)  # was ~9x design


def test_very_coarse_map_warns_and_stays_below_design():
    x = np.floor(np.random.default_rng(0).exponential(0.5, (256, 512)))
    with pytest.warns(UserWarning, match="too coarsely quantised"):
        m = cfar.os_cfar_2d(x, (2, 2), (4, 8), 1e-4).mask
    assert m.mean() < 2e-4  # OS was 0.135 before


def test_continuous_maps_are_not_dithered():
    x = np.random.default_rng(0).exponential(1.0, (16, 32))
    assert np.array_equal(cfar.dequantise(x), x)
    assert not cfar.is_integer_map(x) and cfar.is_integer_map(np.floor(x * 10))


# ------------------------------------------------------------------ centre-of-sweep wavelength

def _fmcw60(**kw):
    # 58-62 GHz: the whole 4 GHz sweep is sampled (256 samples at 6.4 MHz = 40 us)
    args = dict(fc=58e9, bandwidth=4e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=6.4e6,
                n_samples=256, n_chirps=128, n_rx=4)
    args.update(kw)
    return orad.FMCW(**args)


def test_centre_frequency_and_mimo_delegation():
    wf = _fmcw60()
    assert wf.sampled_bandwidth == pytest.approx(4e9)
    assert wf.centre_frequency == pytest.approx(60e9) and wf.wavelength == pytest.approx(C / 60e9)
    m = orad.TDMMIMO(_fmcw60(n_chirps=256), n_tx=2)
    assert m.centre_frequency == wf.centre_frequency and m.wavelength == wf.wavelength and m.fc == 58e9


@pytest.mark.parametrize("mimo", [False, True])
def test_wide_sweep_velocity_within_0p2_percent_and_angle(mimo):
    """Velocity from chirp-to-chirp phase uses the centre of the sampled sweep (60 GHz,
    not the 58 GHz start: that would read 3.4 % fast). The target sits on a bin centre
    so sub-bin interpolation bias does not hide the effect."""
    wf = orad.TDMMIMO(_fmcw60(n_chirps=256), n_tx=2) if mimo else _fmcw60()
    va = wf.velocity_axis()
    v_true = float(va[np.argmin(np.abs(va - 2.0))])  # ~2 m/s, exactly on a bin
    r_true, az_true = 5.0, 20.0
    raw = simulate_frame(wf, [orad.Target(r_true, v_true, angle_deg=az_true, snr_db=10)], rng=3)
    fr = orad.RadarPipeline(wf, orad.PipelineSettings()).process(raw)
    d = max(fr.detections, key=lambda x: x.snr_db)
    assert abs(d.velocity - v_true) / v_true < 2e-3, (d.velocity, v_true)  # Doppler vs truth
    assert abs(d.range - r_true) < wf.range_resolution / 2
    assert abs(d.angle_deg - az_true) < 0.5, d.angle_deg


def test_wide_sweep_sar_uses_start_frequency_phase_and_focuses():
    """After range compression with the FFT's time origin at the first sample, the
    peak's phase at the *exact* delay tau is 2 pi (fc tau - S tau^2/2): fc is the
    start frequency, so backprojection must undo fc * tau (the per-sample model),
    not the centre frequency. Check: the focused peak keeps > 95 % of the ideal
    coherent sum, at the right place."""
    wf = _fmcw60(n_chirps=1, n_rx=1)
    pos = np.arange(-0.5, 0.5, wf.wavelength / 4)
    raw = sar.simulate_rail_sar(wf, [(0.1, 2.0, 30)], pos, noise=False)
    xg = np.arange(0.06, 0.14, 0.001)
    img = sar.backproject(raw, wf, pos, xg, np.array([2.0]))
    peak = np.abs(img[0]).max()
    ref = np.abs(wf.range_compress(raw[len(pos) // 2], "hann", 8 * wf.n_samples)).max()
    assert peak / (len(pos) * ref) > 0.95
    assert xg[np.argmax(np.abs(img[0]))] == pytest.approx(0.1, abs=0.002)


# ------------------------------------------------------------------ SNR reporting

@pytest.mark.parametrize("snr_in", [-25.0, 30.0])
def test_snr_db_follows_processing_gain_even_for_very_strong_targets(snr_in):
    """Predicted output SNR = per-sample SNR + 10 log10(n_samples * n_chirps) - 2 x 1.76 dB
    (Hann processing loss in range and in Doppler), for a target centred on a bin.
    The CFAR-local SNR saturates for the strong one (its own sidelobes train the CFAR);
    snr_db must not."""
    wf = orad.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=25.6e-6, idle_time=10e-6, sample_rate=10e6,
                   n_samples=256, n_chirps=128, n_rx=4)
    ra, va = wf.range_axis(), wf.velocity_axis()
    r, v = float(ra[80]), float(va[64 + 20])
    raw = simulate_frame(wf, [orad.Target(r, v, snr_db=snr_in)], rng=1)
    fr = orad.RadarPipeline(wf, orad.PipelineSettings()).process(raw)
    d = max(fr.detections, key=lambda x: x.power)
    predicted = snr_in + 10 * math.log10(256 * 128) - 2 * 1.76
    assert d.snr_db == pytest.approx(predicted, abs=1.5), (d.snr_db, predicted)
    assert abs(d.velocity - v) < 0.1 * abs(va[1] - va[0])  # Doppler vs truth
    assert d.cfar_snr_db <= d.snr_db + 0.5


def test_snr_db_does_not_saturate_for_an_off_bin_strong_target():
    """Halfway between bins in range and Doppler, Hann sidelobes leak into the CFAR
    ring: the CFAR-local SNR saturates near 50 dB here, while snr_db keeps tracking
    the prediction (minus 2 x 1.42 dB Hann scalloping loss)."""
    wf = orad.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=25.6e-6, idle_time=10e-6, sample_rate=10e6,
                   n_samples=256, n_chirps=128, n_rx=4)
    ra, va = wf.range_axis(), wf.velocity_axis()
    r, v = float(ra[80] + ra[81]) / 2, float(va[84] + va[85]) / 2
    for snr_in in (30.0, 45.0):
        raw = simulate_frame(wf, [orad.Target(r, v, snr_db=snr_in)], rng=1)
        d = max(orad.RadarPipeline(wf).process(raw).detections, key=lambda x: x.power)
        predicted = snr_in + 10 * math.log10(256 * 128) - 2 * 1.76 - 2 * 1.42
        assert d.snr_db == pytest.approx(predicted, abs=1.5), (snr_in, d.snr_db, predicted)
        assert d.cfar_snr_db < 55 and abs(d.velocity - v) < 0.1 * abs(va[1] - va[0])


# ------------------------------------------------------------------ slow targets next to the notch (C9)

@pytest.mark.parametrize("v_true", [-4.0, -2.0, 2.5, -6.0])
def test_notch_distortion_is_undone_for_slow_targets(v_true):
    """Mean-pulse subtraction removes part of a target within ~1.5 bins of zero: the
    peak is pushed outward (-4 m/s read -5.72 on this 3.84 m/s-bin radar) and a
    wrong-sign mirror appears. Fitting the notch's exact response recovers the truth."""
    wf = SCENARIOS["marine_3ghz"].waveform
    raw = simulate_frame(wf, [orad.Target(5000, v_true, angle_deg=5, snr_db=0)], rng=2)
    fr = orad.RadarPipeline(wf, orad.PipelineSettings()).process(raw)
    near = [d for d in fr.detections if abs(d.range - 5000) < 100]
    assert len(near) == 1, [(d.range, d.velocity) for d in near]  # no mirror
    assert abs(near[0].velocity - v_true) < 0.1, near[0].velocity  # velocity vs truth (bin 3.84 m/s)
    assert abs(near[0].range - 5000) < 30


def test_notch_refinement_with_tdm_mimo():
    wf = SCENARIOS["mimo_77ghz"].waveform
    v_true = 0.6 * wf.velocity_resolution
    raw = simulate_frame(wf, [orad.Target(15, v_true, angle_deg=10, snr_db=5)], rng=4)
    fr = orad.RadarPipeline(wf, orad.PipelineSettings()).process(raw)
    near = [d for d in fr.detections if abs(d.range - 15) < 1]
    assert len(near) == 1
    assert abs(near[0].velocity - v_true) < 0.05 * wf.velocity_resolution
    assert abs(near[0].angle_deg - 10) < 1.0


# ------------------------------------------------------------------ sidelobe blanking (C10)

@pytest.mark.parametrize("name,target", [
    ("marine_3ghz", orad.Target(5000, -8, angle_deg=5, snr_db=30)),
    ("street_77ghz", orad.Target(20, 3, angle_deg=5, snr_db=80)),
])
def test_sidelobe_filter_removes_a_strong_targets_sidelobes(name, target):
    wf = SCENARIOS[name].waveform
    counts = {}
    for f in (None, "sidelobes"):
        p = orad.RadarPipeline(wf, orad.PipelineSettings(detection_filter=f, max_detections=None))
        n = []
        for seed in range(3):
            dets = p.process(simulate_frame(wf, [target], rng=seed)).detections
            best = max(dets, key=lambda d: d.power)
            assert abs(best.velocity - target.velocity) < 0.05 and abs(best.range - target.range) < 0.5 * 30
            n.append(len(dets))
        counts[f] = np.mean(n)
    assert counts[None] >= 3 and counts["sidelobes"] <= 1.5, counts


def test_sidelobe_filter_keeps_real_targets_in_a_crowded_scene():
    from radarbench.bench import run_chain
    base = run_chain(SCENARIOS["crowded_street_77ghz"], orad.PipelineSettings()).summary
    side = run_chain(SCENARIOS["crowded_street_77ghz"], orad.PipelineSettings(detection_filter="sidelobes")).summary
    assert side["pd"] >= base["pd"] - 1e-9 and side["velocity_rmse"] <= base["velocity_rmse"] + 1e-6


def test_velocity_inside_the_notch_is_unbiased_and_its_uncertainty_is_honest():
    """No floor near zero (an earlier version snapped |v| < 0.27 resolution to +-1.02 m/s).
    Inside the notch most of the target is removed, so the velocity is noisy; the reported
    velocity_std (variance of the fit for the window- and notch-correlated noise) must match the
    actual scatter over many noise draws. Before that correlation was modelled the bins were treated
    as independent and velocity_std came out 15-20 % too large (rms / std = 0.83-0.88 over 120 draws).
    Far from the notch the last check used to expect velocity_std=None; every detection now carries
    the ordinary interpolation uncertainty, so the check is that it is NOT re-fitted."""
    wf = SCENARIOS["marine_3ghz"].waveform
    # the per-peak value: a simulated point target has no wander
    p = orad.RadarPipeline(wf, orad.PipelineSettings(uncertainty_model="crb"))
    for v in (-0.6, 0.4, 1.2):
        err, std = [], []
        for seed in range(25):
            raw = simulate_frame(wf, [orad.Target(5000, v, angle_deg=5, snr_db=0)], rng=500 + seed)
            d = [x for x in p.process(raw).detections if abs(x.range - 5000) < 100]
            assert len(d) == 1
            err.append(d[0].velocity - v)
            std.append(d[0].velocity_std)
        err, rms, s = np.array(err), float(np.sqrt(np.mean(np.square(err)))), float(np.mean(std))
        assert abs(err.mean()) < 3 * rms / 5 + 0.02, (v, err.mean())  # no systematic snap
        assert 0.7 * s < rms < 1.35 * s, (v, rms, s)  # uncertainty is honest (25 draws: rms +-15 %)
    # Far from the notch nothing is re-fitted: the detection keeps the ordinary peak-interpolation
    # uncertainty every detection carries (checked against scatter in test_detection_std_matches_scatter),
    # smaller than even the best case inside the notch (s, at 1.2 m/s), where part of the target was removed.
    fr = p.process(simulate_frame(wf, [orad.Target(5000, -20, snr_db=0)], rng=1))
    (d,) = [x for x in fr.detections if abs(x.range - 5000) < 100]
    assert fr.extras["notch_refined"] == [] and abs(d.velocity + 20) < 0.3
    assert d.velocity_std is not None and d.velocity_std < s


# ------------------------------------------------------------------ per-detection uncertainty, range-Doppler coupling
# (T3)

def _fmcw77():
    return orad.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=25.6e-6, idle_time=10e-6, sample_rate=10e6,
                     n_samples=256, n_chirps=128, n_rx=4)


@pytest.mark.parametrize("snr_in,frac", [(-25.0, 0.0), (-15.0, 0.3)])
def test_detection_std_matches_scatter(snr_in, frac):
    """Pull = error / reported std should have RMS ~1 for velocity, range and angle.
    Truth is at mid-dwell; range errors are de-meaned (the remaining ~1 mm mean is the
    parabola's deterministic bias, already inside range_std). A simulated point target: the per-peak
    value (``uncertainty_model="crb"``) is its whole error; the default adds a floor for real objects."""
    wf = _fmcw77()
    ra, va = wf.range_axis(), wf.velocity_axis()
    r, v, az = float(ra[80] + frac * (ra[1] - ra[0])), float(va[84] + frac * (va[1] - va[0])), 12.0
    p = orad.RadarPipeline(wf, orad.PipelineSettings(uncertainty_model="crb"))
    ev, er, ea, sv, sr, sa = [], [], [], [], [], []
    for seed in range(50):
        raw = simulate_frame(wf, [orad.Target(r - v * wf.dwell_time / 2, v, angle_deg=az, snr_db=snr_in)], rng=seed)
        d = max((x for x in p.process(raw).detections if abs(x.range - r) < 1), key=lambda x: x.power)
        ev.append(d.velocity - v), er.append(d.range - r), ea.append(d.angle_deg - az)
        sv.append(d.velocity_std), sr.append(d.range_std), sa.append(d.angle_std_deg)
    er = np.array(er) - np.mean(er)
    for e, s in ((ev, sv), (er, sr), (ea, sa)):
        pull = float(np.sqrt(np.mean((np.asarray(e) / np.asarray(s)) ** 2)))
        assert 0.7 < pull < 1.4, pull


def test_fmcw_range_doppler_coupling_is_removed():
    """Beat tone = S tau + f_D: a receding target at 9 m/s would read v f_c / S = 1.8 cm
    too far on this chirp (10 % of a range bin). The pipeline subtracts it."""
    wf = _fmcw77()
    ra, va = wf.range_axis(), wf.velocity_axis()
    r, v = float(ra[80]), float(va[84])
    assert v * wf.centre_frequency / wf.slope == pytest.approx(0.0177, abs=0.001)
    errs = []
    for seed in range(10):
        raw = simulate_frame(wf, [orad.Target(r - v * wf.dwell_time / 2, v, snr_db=0)], rng=seed)
        d = max(orad.RadarPipeline(wf).process(raw).detections, key=lambda x: x.power)
        errs.append(d.range - r)
        assert abs(d.velocity - v) < 0.01  # velocity vs truth
    assert abs(np.mean(errs)) < 0.003, np.mean(errs)


def test_reversed_chirps_keep_range_doppler_coupling_of_the_recorded_velocity():
    """Storing the chirps backwards (an adapter's doppler_sign=-1) negates the slow-time phase step
    but not the beat-tone shift f_D = 2 v / lambda that the range FFT sees. Prediction: with
    FMCW.chirps_reversed the pipeline reports velocity -v and range R (coupling removed with the
    recorded v); ignoring the flag would put the range off by 2 v f_c / S (about 3 range bins x 0.1)."""
    wf = orad.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                   n_samples=128, n_chirps=32)
    rev = dataclasses.replace(wf, chirps_reversed=True)
    tgt = [orad.Target(range=6.0, velocity=3.0, snr_db=25)]
    # simulate_frame honours the flag: it is the recording with its chirps stored backwards
    assert np.allclose(simulate_frame(rev, tgt, noise=False), simulate_frame(wf, tgt, noise=False)[:, ::-1, :])
    shift = 2 * 3.0 * wf.centre_frequency / wf.slope  # what ignoring the flag would cost
    assert shift > 0.015
    for seed in range(5):
        d0 = max(orad.RadarPipeline(wf).process(simulate_frame(wf, tgt, rng=seed)).detections, key=lambda x: x.snr_db)
        d1 = max(orad.RadarPipeline(rev).process(simulate_frame(rev, tgt, rng=seed)).detections,
                 key=lambda x: x.snr_db)
        assert abs(d0.velocity - 3.0) < 0.05 and abs(d1.velocity + 3.0) < 0.05  # Doppler vs truth, sign included
        # same range as the unflipped recording; vs truth, both share the few-mm bias of parabolic
        # peak interpolation on a Hann window (independent of the flip), well under the 18.5 mm shift
        assert abs(d1.range - d0.range) < 0.1 * shift and abs(d1.range - 6.0) < 0.35 * shift


def test_tdm_mimo_detection_range_std_is_finite():
    """Regression: a TDM-MIMO waveform has no ``slope`` of its own (its chirp is ``wf.base``), so the
    range error used to be modelled as an unwindowed peak; for a peak exactly on a bin that model
    gave ~1e12 m and trackers ignored range. Now the base chirp's window is used: the reported
    range_std is finite, below a range bin, and shrinks like 1/sqrt(SNR)."""
    base = orad.FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, sample_rate=10e6, n_samples=128,
                     n_chirps=64, n_rx=4)
    wf = orad.TDMMIMO(base, n_tx=2)
    ra = wf.range_axis()
    dr = float(ra[1] - ra[0])
    # the per-peak value (the default adds a 0.35 m floor)
    p = orad.RadarPipeline(wf, orad.PipelineSettings(uncertainty_model="crb"))
    stds = {}
    for snr_in in (-20.0, 0.0):
        raw = simulate_frame(wf, [orad.Target(float(ra[40]), 3.0, angle_deg=5.0, snr_db=snr_in)], rng=1)
        d = max(p.process(raw).detections, key=lambda x: x.power)
        assert d.range_std is not None and math.isfinite(d.range_std), d
        assert 0 < d.range_std < dr, (d.range_std, dr)
        stds[snr_in] = d.range_std
    assert stds[0.0] < 0.5 * stds[-20.0]


def test_extended_uncertainty_is_the_per_peak_value_plus_the_floor():
    """docs/validation.md section 13: the default error bars are sqrt(per-peak^2 + floor^2), the detections
    themselves are unchanged, and uncertainty_model="crb" gives the per-peak values exactly."""
    from radarbench.pipeline import ANGLE_STD_FLOOR_DEG, RANGE_STD_FLOOR, VELOCITY_STD_FLOOR, with_floor
    wf = _fmcw77()
    raw = simulate_frame(wf, [orad.Target(20.0, 3.0, angle_deg=10.0, snr_db=-10.0),
                              orad.Target(35.0, -6.0, angle_deg=-20.0, snr_db=-20.0)], rng=3)
    crb = orad.RadarPipeline(wf, orad.PipelineSettings(uncertainty_model="crb")).process(raw).detections
    ext = orad.RadarPipeline(wf).process(raw).detections
    assert orad.PipelineSettings().uncertainty_model == "extended" and len(crb) == len(ext) > 0
    for a, b in zip(crb, ext):
        assert (a.range, a.velocity, a.angle_deg, a.snr_db) == (b.range, b.velocity, b.angle_deg, b.snr_db)
        assert b.range_std == with_floor(a.range_std, RANGE_STD_FLOOR) >= RANGE_STD_FLOOR
        assert b.velocity_std == with_floor(a.velocity_std, VELOCITY_STD_FLOOR) >= VELOCITY_STD_FLOOR
        assert b.angle_std_deg == with_floor(a.angle_std_deg, ANGLE_STD_FLOOR_DEG) >= ANGLE_STD_FLOOR_DEG
    custom = orad.PipelineSettings(range_std_floor=0.1, velocity_std_floor=0.0, angle_std_floor_deg=0.0)
    c = orad.RadarPipeline(wf, custom).process(raw).detections
    assert [d.velocity_std for d in c] == [d.velocity_std for d in crb]
    assert np.allclose([d.range_std for d in c], [math.hypot(d.range_std, 0.1) for d in crb], rtol=1e-14, atol=0)
    with pytest.raises(ValueError, match="uncertainty_model"):
        orad.RadarPipeline(wf, orad.PipelineSettings(uncertainty_model="cramer"))


def test_interpolation_std_is_bounded_on_a_bin():
    """An unwindowed peak exactly on a bin has its neighbours at spectral nulls; the error model
    stays finite (noise floor) and never exceeds a uniform guess inside the bin."""
    from radarbench.detection import interpolation_std
    for snr in (1.0, 1e2, 1e6):
        e = interpolation_std("rect", 64, 64, 0.0, snr)
        assert math.isfinite(e) and 0 < e <= math.sqrt(1 / 12) + 1e-12


def test_notch_refinement_shortcuts_give_the_same_numbers():
    """The notch refinement reads only the fitted bins of each FFT and keeps its noise model between
    frames (speed); both must give exactly what the full reordered spectrum and a rebuild give."""
    from radarbench.processing import _doppler_bins, doppler_process

    rng = np.random.default_rng(0)
    for m, n_fft, win in [(255, 255, "hann"), (128, 128, "hann"), (64, 100, "rect"), (7, 7, "hann"), (8, 16, "hann")]:
        x = rng.normal(size=(3, m, 2)) + 1j * rng.normal(size=(3, m, 2))
        bins = np.array([0, 1, n_fft - 1, n_fft // 2, (n_fft // 2 + 3) % n_fft])
        assert _doppler_bins(x, bins, win, n_fft).tobytes() == doppler_process(x, win, n_fft)[:, bins, :].tobytes()
    pipe = orad.RadarPipeline(SCENARIOS["mimo_77ghz"].waveform, orad.PipelineSettings())
    ctx, m = pipe._context(), pipe.wf.n_pulses
    h1, g1 = pipe._slow_targets.noise_model(m, m, ctx)
    h2, g2 = pipe._slow_targets.noise_model(m, m, ctx)
    assert h1 is h2 and g1 == g2  # kept, not rebuilt
    eye = np.eye(m, dtype=complex)[:, :, None]
    ref = doppler_process(np.asarray(pipe.clutter_fn(eye, ctx)), pipe.settings.doppler_window, m)[:, :, 0]
    assert h1.tobytes() == ref.tobytes()
    assert g1 == float(np.sum(np.abs(doppler_process(eye, pipe.settings.doppler_window, m)[:, 0, 0]) ** 2))


def test_slow_targets_read_the_right_speed_with_a_real_adc():
    """Clutter removal pushes slow targets away from zero speed. That was undone for I/Q data only, so a
    real-valued ADC read a target at 0.3 of a speed cell more than one cell too fast."""
    wf = orad.FMCW(24e9, 500e6, 32e-6, 4e6, 128, 32, 5e-6, 2, complex_adc=False)
    p, cell = orad.RadarPipeline(wf), wf.velocity_resolution
    for r in (3.0, 9.0, 15.0):
        for v in (0.4, -0.4, 1.0, -1.0, 1.5):
            raw = simulate_frame(wf, [orad.Target(r, v * cell, angle_deg=10, snr_db=5)], rng=3)
            (d,) = p.process(raw).detections
            assert abs(d.velocity / cell - v) < 0.12 and abs(d.range - r) < 0.15, (r, v, d.velocity / cell)
