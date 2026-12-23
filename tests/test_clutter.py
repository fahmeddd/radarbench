"""Clutter models vs closed-form predictions (radarbench.clutter).

Every test compares a simulated quantity with an independent prediction: the
radar equation, a distribution's shape parameter, a spectrum width, a CFAR
false-alarm integral, the MTI improvement-factor formula, and finally a moving
target's range AND velocity vs truth after MTI. Fixed seeds throughout.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

import radarbench as orad
from radarbench import cfar
from radarbench import clutter as cl
from radarbench.processing import mti_filter

HW = orad.RadarHardware(tx_power_w=0.1, tx_gain_db=20, rx_gain_db=20, noise_figure_db=10)


def xband(n_rx=8, n_chirps=128):
    """10 GHz FMCW: 1.0 m range bins to 256 m, 0.97 m/s velocity bins to +-62 m/s."""
    return orad.FMCW(fc=10e9, bandwidth=150e6, chirp_duration=100e-6, idle_time=20e-6,
                     sample_rate=2.56e6, n_samples=256, n_chirps=n_chirps, n_rx=n_rx)


def mean_bin_power(wf, effect, n_frames, seed=0):
    """Average clutter power per range bin after a Hann range FFT, in units of the
    noise power per bin (so it is directly a clutter-to-noise ratio)."""
    w = orad.get_window("hann", wf.n_samples)
    acc = 0.0
    for k in range(n_frames):
        cube = effect.echo(wf, 0.0, None, HW, seed + k)
        acc = acc + (np.abs(wf.range_compress(cube, "hann")) ** 2).mean(axis=(0, 1))
    return acc / n_frames / np.sum(w**2)


# ------------------------------------------------------------------ geometry and sigma0
def test_grazing_angle_flat_and_curved_earth():
    h = 20.0
    r = np.array([25.0, 100.0, 1000.0, 10000.0])
    flat = cl.grazing_angle(r, h, "flat")
    assert np.allclose(np.sin(flat), h / r)
    curved = cl.grazing_angle(r, h, "4/3")
    a_e = 4 / 3 * cl.EARTH_RADIUS
    assert np.allclose(np.sin(curved), h / r - r / (2 * a_e) + h**2 / (2 * a_e * r))
    assert np.all(curved <= flat)
    # beyond the horizon there is no ground
    assert np.isnan(cl.grazing_angle(1.01 * cl.horizon_range(h, "4/3"), h, "4/3"))
    assert np.isnan(cl.grazing_angle(10.0, h, "flat"))  # closer than the height


def test_sigma0_models():
    psi = np.radians([1.0, 10.0])
    assert np.allclose(cl.sigma0_constant_gamma(psi, -10), 0.1 * np.sin(psi))
    # NRL: rises with sea state and grazing angle; VV > HH at low grazing (sea)
    s = lambda g, ss, p="H": 10 * np.log10(cl.sigma0_nrl_sea(math.radians(g), 10e9, ss, p))  # noqa: E731
    assert s(1, 1) < s(1, 3) < s(1, 5)
    assert s(0.3, 3) < s(1, 3) < s(10, 3)
    assert s(1, 3, "V") > s(1, 3, "H")
    # spot value straight from the published formula (X band, SS3, 1 deg, HH)
    assert s(1, 3) == pytest.approx(-43.3, abs=0.1)


# ------------------------------------------------------------------ power vs radar equation
@pytest.mark.parametrize("surface", ["land", "sea"])
def test_clutter_to_noise_matches_radar_equation(surface):
    """Measured CNR in each range bin vs sigma0 * area through the radar equation: within 1 dB."""
    wf = xband(n_rx=2)
    eff = cl.SurfaceClutter(radar_height=15, surface=surface, gamma_db=-15, sea_state=4,
                            sigma_v=0.2, azimuth_beamwidth_deg=25, r_min=40, r_max=240, seed=3)
    meas = 10 * np.log10(mean_bin_power(wf, eff, 24))
    pred = eff.predicted_cnr_db(wf, HW)
    band = slice(48, 232)
    diff = meas[band] - pred[band]
    print(f"{surface}: mean diff {diff.mean():+.2f} dB, worst bin {np.abs(diff).max():.2f} dB, "
          f"CNR {pred[50]:.1f} dB @50 m .. {pred[230]:.1f} dB @230 m")
    assert abs(diff.mean()) < 0.5
    assert np.percentile(np.abs(diff), 90) < 1.5  # single bins fluctuate (finite looks)
    # range trend: constant gamma -> sigma0*A ~ const, so CNR falls as R^-4 (12 dB per doubling)
    smooth = lambda x, i: np.mean(x[i - 5:i + 6])  # noqa: E731
    if surface == "land":
        assert smooth(meas, 60) - smooth(meas, 120) == pytest.approx(40 * math.log10(2), abs=1.0)


def test_rain_cnr_matches_radar_equation():
    wf = xband(n_rx=2)
    rain = cl.RainClutter(rain_rate_mm_h=25, r_min=30, r_max=240, az_beamwidth_deg=20,
                          el_beamwidth_deg=10, wind_radial=4.0, n_scatterers=16, seed=1)
    meas = 10 * np.log10(mean_bin_power(wf, rain, 16))
    pred = rain.predicted_cnr_db(wf, HW)
    diff = meas[40:232] - pred[40:232]
    print(f"rain: mean diff {diff.mean():+.2f} dB; eta = "
          f"{cl.rain_eta(cl.rain_reflectivity_z(25), wf.wavelength):.3g} m^2/m^3")
    assert abs(diff.mean()) < 0.5


def test_rain_mean_doppler_follows_wind():
    """Rain drifting away at 4 m/s: Doppler centroid of the clutter vs truth."""
    wf = xband(n_rx=1)
    rain = cl.RainClutter(rain_rate_mm_h=10, r_min=30, r_max=240, wind_radial=4.0, sigma_v=0.5, seed=2)
    p = 0.0
    for k in range(6):  # a few frames: one frame's centroid wanders by ~0.05 m/s (finite looks)
        cube = rain.echo(wf, 0.0, None, HW, 5 + k)
        rd = orad.doppler_process(wf.range_compress(cube, "hann"), "hann")
        p = p + (np.abs(rd[0]) ** 2)[:, 40:230].sum(1)
    v = wf.velocity_axis()
    centroid = np.sum(p * v) / np.sum(p)
    width = math.sqrt(np.sum(p * (v - centroid) ** 2) / np.sum(p))
    print(f"rain Doppler centroid {centroid:.3f} m/s (truth 4.000), spread {width:.3f} m/s")
    assert centroid == pytest.approx(4.0, abs=0.08)


# ------------------------------------------------------------------ amplitude statistics
@pytest.mark.parametrize("dist,shape", [("weibull", 1.2), ("weibull", 2.0), ("lognormal", 0.8),
                                        ("k", 0.5), ("k", 1.0), ("k", 5.0)])
def test_sampler_shape_recovered(dist, shape):
    z = cl.sample_amplitude(dist, 400_000, shape, rng=11)
    assert np.mean(np.abs(z) ** 2) == pytest.approx(1.0, rel=0.03 if dist != "k" or shape >= 1 else 0.06)
    est = {"weibull": lambda: cl.estimate_weibull_shape(z),
           "lognormal": lambda: cl.estimate_lognormal_sigma(z),
           "k": lambda: cl.estimate_k_shape(np.abs(z) ** 2)}[dist]()
    print(f"{dist}: set {shape}, recovered {est:.3f}")
    assert est == pytest.approx(shape, rel=0.05)


def test_k_moments_estimator_agrees():
    z = cl.sample_amplitude("k", 400_000, 2.0, rng=4)
    assert cl.estimate_k_shape(np.abs(z) ** 2, "moments") == pytest.approx(2.0, rel=0.1)


def test_correlated_texture_is_gamma_and_correlated():
    tex, _ = cl.correlated_gamma_texture(1.5, (200_000,), {0: 0.9}, rng=3)
    assert tex.mean() == pytest.approx(1.0, rel=0.02)
    assert tex.var() == pytest.approx(1 / 1.5, rel=0.05)   # exact gamma marginal
    rho = np.corrcoef(tex[1:], tex[:-1])[0, 1]
    assert 0.8 < rho < 0.9                                # close to, slightly below, 0.9


def _cell_powers(eff, wf, window, n_frames=60):
    """Range-cell powers divided by their radar-equation mean, over many frames."""
    pred = 10 ** (eff.predicted_cnr_db(wf, HW) / 10)
    w = orad.get_window(window, wf.n_samples)
    cells = []
    for k in range(n_frames):
        cube = eff.echo(wf, 10.0 * k, None, HW, 100 + k)   # frames 10 s apart: fresh texture
        p = np.abs(wf.range_compress(cube, window)[0, 0]) ** 2 / np.sum(w**2)
        # distributed clutter: the window does not change the CNR (see surface_cnr_db)
        cells.append(p[50:230] / pred[50:230])
    return np.concatenate(cells)


def _estimate(dist, x):
    if dist == "k":
        return cl.estimate_k_shape(x)
    if dist == "weibull":
        return cl.estimate_weibull_shape(np.sqrt(x))
    return cl.estimate_lognormal_sigma(np.sqrt(x))


@pytest.mark.parametrize("dist,shape", [("k", 0.7), ("k", 3.0), ("weibull", 1.4), ("lognormal", 0.7)])
def test_effect_range_cells_follow_distribution(dist, shape):
    """Shape parameter recovered from simulated range cells (not just from the sampler).

    One ring per range bin, on the bin centre, and no range window: each FFT bin
    then holds exactly one resolution cell, so its statistics are the cell's.
    """
    wf = xband(n_rx=1, n_chirps=16)
    res = wf.range_resolution
    eff = cl.SurfaceClutter(radar_height=15, gamma_db=-10, sigma_v=0.05, azimuth_beamwidth_deg=20,
                            r_min=39.5 * res, r_max=240.5 * res, rings_per_cell=1, jitter=False,
                            distribution=dist, shape=shape, texture_time_corr=0.0, texture_range_corr=0.0,
                            seed=7)
    x = _cell_powers(eff, wf, None)
    est = _estimate(dist, x)
    print(f"effect {dist}: set {shape}, recovered {est:.3f} from {x.size} cells")
    assert np.mean(x) == pytest.approx(1.0, rel=0.1 if dist != "k" else 0.2)
    assert est == pytest.approx(shape, rel=0.1)


def test_tapered_window_mixes_cells_unless_texture_is_correlated():
    """With a Hann window and sub-bin rings, a bin mixes ~2 cells: uncorrelated K texture then
    looks less spiky (larger nu). Texture correlated over several cells (as real sea texture
    is) keeps the bin's statistics close to the set value."""
    wf = xband(n_rx=1, n_chirps=16)
    common = dict(radar_height=15, gamma_db=-10, sigma_v=0.05, azimuth_beamwidth_deg=20, r_min=40,
                  r_max=240, distribution="k", shape=1.0, texture_time_corr=0.0, seed=7)
    nu_white = _estimate("k", _cell_powers(cl.SurfaceClutter(texture_range_corr=0.0, **common), wf, "hann", 40))
    nu_corr = _estimate("k", _cell_powers(cl.SurfaceClutter(texture_range_corr=10.0, **common), wf, "hann", 40))
    print(f"Hann, K nu=1: uncorrelated texture -> nu {nu_white:.2f}; 10 m texture correlation -> nu {nu_corr:.2f}")
    assert nu_white > 1.5
    assert nu_corr == pytest.approx(1.0, rel=0.25)


# ------------------------------------------------------------------ Doppler spectrum
@pytest.mark.parametrize("sigma_v", [0.25, 0.6])
def test_doppler_width_matches_model(sigma_v):
    """Pulse-pair spectrum width of simulated clutter cells vs the Gaussian model's sigma_v."""
    wf = xband(n_rx=1)
    eff = cl.SurfaceClutter(radar_height=15, sigma_v=sigma_v, r_min=40, r_max=240, seed=2)
    rc = wf.range_compress(eff.echo(wf, 0.0, None, HW, 9), "hann")[0][:, 50:230]  # (pulses, cells)
    est = cl.spectrum_width_pulse_pair(rc, wf.pri, wf.wavelength, axis=0)
    # and from the range-Doppler map: the averaged Hann periodogram vs its exact expectation
    # E|X(f)|^2 = sum_l r(l) c_w(l) exp(-j 2 pi f l T), with r(l) = exp(-2 pi^2 sigma_f^2 (l T)^2)
    # the clutter's correlation and c_w(l) the window's own autocorrelation.
    m = wf.n_pulses
    w = orad.get_window("hann", m)
    rd = orad.doppler_process(rc, "hann")
    p_meas = (np.abs(rd) ** 2).mean(1)
    lags = np.arange(-(m - 1), m)
    sf = 2 * sigma_v / wf.wavelength
    r = np.exp(-2 * math.pi**2 * sf**2 * (lags * wf.pri) ** 2)
    cw = np.correlate(w, w, "full")
    fd = 2 * wf.velocity_axis() / wf.wavelength       # Doppler of each bin
    p_pred = np.real(np.exp(2j * math.pi * fd[:, None] * lags[None, :] * wf.pri) @ (r * cw))
    v = wf.velocity_axis()
    sel = np.abs(v) < 8 * sigma_v + 3 * wf.velocity_resolution
    width = lambda p: math.sqrt(np.sum(p[sel] * v[sel] ** 2) / np.sum(p[sel]))  # noqa: E731
    print(f"sigma_v set {sigma_v}: pulse-pair {est:.3f} m/s; Doppler-map rms width {width(p_meas):.3f} m/s "
          f"vs expected {width(p_pred):.3f} m/s (Hann window included)")
    assert est == pytest.approx(sigma_v, rel=0.08)
    assert width(p_meas) == pytest.approx(width(p_pred), rel=0.1)


def test_wind_sets_width():
    assert cl.sigma_v_from_wind(15) > cl.sigma_v_from_wind(5) > cl.sigma_v_from_wind(1)
    # Gaussian equivalent has the rms spread of Billingsley's exponential skirt
    b = cl.billingsley_beta(8.0)
    assert cl.sigma_v_from_wind(8.0) == pytest.approx(math.sqrt(2) / b)
    x = cl.slow_time_process(4000, 128, 120e-6, 0.03, 0, spectrum="billingsley", wind_mps=8.0, rng=1)
    assert np.mean(np.abs(x) ** 2) == pytest.approx(1.0, rel=0.05)


def test_platform_motion_shifts_clutter_doppler():
    """Radar moving 10 m/s toward the scene: boresight clutter appears at -10 cos(az) m/s."""
    wf = xband(n_rx=1)
    eff = cl.SurfaceClutter(radar_height=5, sigma_v=0.05, azimuth_beamwidth_deg=6, r_min=60, r_max=240,
                            platform_velocity=10.0, seed=4)
    rd = orad.doppler_process(wf.range_compress(eff.echo(wf, 0.0, None, HW, 1), "hann"), "hann")
    p = (np.abs(rd[0]) ** 2)[:, 60:230].sum(1)
    v_peak = wf.velocity_axis()[np.argmax(p)]
    print(f"platform clutter peak {v_peak:.2f} m/s (truth about -10.0)")
    assert v_peak == pytest.approx(-10.0, abs=wf.velocity_resolution)


# ------------------------------------------------------------------ CFAR in K clutter
@pytest.mark.parametrize("nu", [0.5, 1.0, 5.0, math.inf])
def test_ca_cfar_false_alarms_in_k_clutter(nu):
    """CA-CFAR designed for Rayleigh (Pfa 1e-3) in spiky K clutter: measured vs the
    semi-analytic integral ``E_tau0[(E_tau[1/(1 + a tau/(N tau0))])^N]``.

    Geometry: every cell (CUT and training cells) has its own independent texture,
    e.g. a range CFAR on spiky sea clutter whose texture changes from cell to cell.
    In a range-Doppler map all Doppler cells at one range share a texture, so a
    Doppler-direction window would see the slowly varying case below instead."""
    n = 3_000_000
    pfa, train = 1e-3, 16
    dist = "rayleigh" if math.isinf(nu) else "k"
    x = np.abs(cl.sample_amplitude(dist, n, nu, rng=21)) ** 2
    res = cfar.cfar_1d(x, guard=1, train=train, pfa=pfa)
    meas = res.mask[100:-100].mean()
    theory = cl.ca_cfar_pfa_k(res.alpha, 2 * train, nu)
    print(f"nu={nu}: measured Pfa {meas:.2e}, theory {theory:.2e} (design {pfa:.0e})")
    assert meas == pytest.approx(theory, rel=0.1)
    if not math.isinf(nu):
        assert theory > 3 * pfa


def test_correlated_texture_keeps_cfar_honest():
    """When the texture is the same across the CFAR window, CA-CFAR is CFAR again."""
    rng = np.random.default_rng(5)
    n = 2_000_000
    tex, _ = cl.correlated_gamma_texture(0.5, (n,), {0: 0.9995}, rng=rng)
    x = tex * rng.exponential(1.0, n)
    meas = cfar.cfar_1d(x, guard=1, train=16, pfa=1e-3).mask[100:-100].mean()
    print(f"slowly varying K texture: Pfa {meas:.2e} (design 1e-3)")
    assert meas < 2e-3


# ------------------------------------------------------------------ MTI
@pytest.mark.parametrize("sigma_v", [0.3, 1.0])
@pytest.mark.parametrize("order", [1, 2])
def test_mti_improvement_factor_vs_closed_form(order, sigma_v):
    wf = xband(n_rx=1)
    x = cl.slow_time_process(6000, 128, wf.pri, wf.wavelength, sigma_v, rng=3)
    c_in = np.mean(np.abs(x) ** 2)
    c_out = np.mean(np.abs(mti_filter(x, order, axis=-1)) ** 2)
    target_gain = math.comb(2 * order, order)  # mean of |H(f)|^2 over all Doppler = sum w_k^2
    meas = 10 * math.log10(target_gain * c_in / c_out)
    theory = cl.mti_improvement_factor_db(order, sigma_v, wf.wavelength, wf.pri)
    print(f"{order + 1}-pulse canceller, sigma_v {sigma_v}: I measured {meas:.2f} dB, theory {theory:.2f} dB")
    assert meas == pytest.approx(theory, abs=0.5)


def test_mti_improvement_on_simulated_cube():
    wf = xband(n_rx=1)
    eff = cl.SurfaceClutter(radar_height=15, sigma_v=0.5, r_min=40, r_max=240, seed=6)
    rcs = [wf.range_compress(eff.echo(wf, 0.0, None, HW, 2 + k), "hann")[0][:, 50:230] for k in range(8)]
    for order in (1, 2):
        c_in = np.mean([np.mean(np.abs(rc) ** 2) for rc in rcs])
        c_out = np.mean([np.mean(np.abs(mti_filter(rc, order, axis=0)) ** 2) for rc in rcs])
        meas = 10 * math.log10(math.comb(2 * order, order) * c_in / c_out)
        theory = cl.mti_improvement_factor_db(order, 0.5, wf.wavelength, wf.pri)
        print(f"cube {order + 1}-pulse: {meas:.2f} dB vs {theory:.2f} dB")
        assert meas == pytest.approx(theory, abs=1.0)


def _detect_after_mti(wf, raw, order):
    rc = wf.range_compress(raw, "hann")
    y = mti_filter(rc, order, axis=-2) if order else rc
    rd = orad.doppler_process(y, "hann", n_fft=wf.n_pulses)
    p = orad.noncoherent_power(rd)
    res = cfar.ca_cfar_2d(p, guard=(2, 2), train=(4, 8), pfa=1e-6, n_integrated=wf.n_rx)
    return p, res.mask


def test_moving_target_detected_in_clutter_after_mti():
    """Small target (0.01 m^2) at 120 m, 7 m/s, in ground clutter ~20 dB stronger
    (per range cell, before Doppler processing). After a 3-pulse canceller it is found;
    range AND velocity are compared with the mid-dwell truth."""
    wf = xband()
    eff = cl.SurfaceClutter(radar_height=10, gamma_db=-5, sigma_v=0.15, azimuth_beamwidth_deg=25,
                            r_min=20, r_max=250, seed=8)
    tgt = orad.Target(120.0, 7.0, 0.0, rcs=0.01)
    raw = orad.simulate_frame(wf, [tgt], HW, effects=[eff], rng=12)
    truth = tgt.at(wf.dwell_time / 2)
    cnr = eff.predicted_cnr_db(wf, HW, [120.0])[0]
    snr = 10 * math.log10(orad.budget.per_sample_snr(wf, HW, 0.01, 120.0) * wf.compression_gain(None))
    p, mask = _detect_after_mti(wf, raw, 2)
    r_ax, v_ax = wf.range_axis(), wf.velocity_axis()
    ri = np.argmin(np.abs(r_ax - truth.range))
    near = np.zeros_like(mask)
    near[:, ri - 3:ri + 4] = True
    hits = np.argwhere(mask & near)
    assert len(hits), "target not detected after MTI"
    di, rj = max(hits, key=lambda h: p[h[0], h[1]])
    from radarbench.detection import parabolic_offset
    dr = parabolic_offset(p[di, rj - 1], p[di, rj], p[di, rj + 1]) * (r_ax[1] - r_ax[0])
    dv = parabolic_offset(p[di - 1, rj], p[di, rj], p[(di + 1) % len(v_ax), rj]) * (v_ax[1] - v_ax[0])
    r_err = r_ax[rj] + dr - truth.range
    v_err = v_ax[di] + dv - truth.velocity
    # static-clutter false alarms near zero velocity
    zero_rows = np.abs(v_ax) < 2 * wf.velocity_resolution
    fa_mti = int(mask[zero_rows].sum())
    _, mask_raw = _detect_after_mti(wf, raw, 0)
    fa_raw = int(mask_raw[zero_rows].sum())
    print(f"CNR/cell {cnr:.1f} dB vs target SNR/cell {snr:.1f} dB; range error {r_err * 100:+.1f} cm, "
          f"velocity error {v_err * 100:+.1f} cm/s; zero-Doppler detections {fa_raw} (no MTI) -> {fa_mti} (MTI)")
    assert cnr - snr > 15
    assert abs(r_err) < 0.5 * wf.range_resolution
    assert abs(v_err) < 0.5 * wf.velocity_resolution
    assert fa_mti < fa_raw


# ------------------------------------------------------------------ waveforms and speed
def test_single_patch_matches_simulate_frame_for_every_family():
    """One clutter patch must equal a point target at the same place, for each waveform family."""
    from radarbench.waveforms import (
        PMCW,
        TDMMIMO,
        CWDoppler,
        LFMPulse,
        PhaseCodedPulse,
        Pulsed,
        SteppedFrequency,
        barker,
        codes,
    )
    wfs = [xband(4, 32),
           orad.FMCW(24e9, 250e6, 1e-3, 128e3, 128, 16, n_rx=1, complex_adc=False),
           CWDoppler(24.125e9, 10e3, 512, 2, rx_spacing=0.006),
           Pulsed(3e9, LFMPulse(10e-6, -5e6), 1e-4, 32, 10e6, blank_during_tx=False, n_rx=2),
           Pulsed(3e9, PhaseCodedPulse(tuple(barker(13)), 1e-7), 1e-4, 16, 10e6),
           TDMMIMO(orad.FMCW(77e9, 1e9, 40e-6, 10e6, 64, 63, n_rx=4), 3),
           SteppedFrequency(fc=9.4e9, n_steps=64, freq_step=2e6, step_interval=20e-6, n_bursts=16, n_rx=4),
           PMCW(fc=79e9, code=tuple(codes.mls(7)), chip_rate=500e6, n_periods=32, n_receivers=2)]
    for wf in wfs:
        rng_m = 30.0 if not math.isfinite(wf.max_range) else min(0.4 * wf.max_range, 60.0)
        rng_m = max(rng_m, 1.5 * wf.min_range + 1)
        ref = orad.simulate_frame(wf, [orad.Target(rng_m, 0.0, 12.0, snr_db=0, elevation_deg=-3)], noise=False)
        amp = 1.0 if wf.complex_adc else math.sqrt(2)
        e = cl.synthesize_patches(wf, np.array([rng_m]), np.array([0]), np.radians([12.0]), np.radians([-3.0]),
                                  np.full((1, wf.raw_shape[1]), amp + 0j))
        mask = wf.receive_mask()
        if mask is not None:
            e = e * mask[None, None, :]
        if not wf.complex_adc:
            e = e.real
        err = np.linalg.norm(e - ref) / np.linalg.norm(ref)
        assert err < 0.01, f"{wf.family}: relative error {err:.3g}"


def test_effect_plugs_into_simulate_frame_and_is_fast():
    wf = xband()
    eff = cl.SurfaceClutter(radar_height=10, sigma_v=0.2, distribution="k", shape=1.0,
                            texture_range_corr=5.0, seed=1)
    eff.echo(wf, 0.0, None, HW, 0)  # build the grid once (a fixed clutter map)
    t = time.perf_counter()
    raw = orad.simulate_frame(wf, [], HW, effects=[eff], rng=1)
    dt = time.perf_counter() - t
    n = eff._state["grid"].n_patches
    print(f"{n} patches on a {wf.raw_shape} FMCW cube: {dt * 1000:.0f} ms")
    assert raw.shape == wf.raw_shape and n > 4000
    assert dt < 1.5
    # deterministic for a fixed seed, and a real-ADC radar gets a real cube
    fresh = [cl.SurfaceClutter(radar_height=10, sigma_v=0.2, distribution="k", shape=1.0,
                               texture_range_corr=5.0, seed=1) for _ in range(2)]
    a, b = (orad.simulate_frame(wf, [], HW, effects=[f], rng=1) for f in fresh)
    assert np.array_equal(a, b)
    real = orad.FMCW(10e9, 150e6, 100e-6, 2.56e6, 256, 16, n_rx=2, complex_adc=False)
    assert np.isrealobj(orad.simulate_frame(real, [], HW, effects=[cl.RainClutter(seed=0)], rng=0))


def test_repeated_scene_runs_are_bit_identical():
    """Studio A/B runs replay a scenario: the same effect object must give the same frames."""
    wf = xband(n_rx=2, n_chirps=32)
    eff = cl.SurfaceClutter(radar_height=10, sigma_v=0.2, distribution="k", shape=0.7, seed=3)
    tgt = [orad.Target(100.0, 5.0, snr_db=10)]
    runs = [[raw for _, raw, _ in orad.simulate_scene(wf, tgt, 3, 0.05, HW, rng=4, effects=[eff])]
            for _ in range(2)]
    assert all(np.array_equal(a, b) for a, b in zip(*runs))
    assert not np.array_equal(runs[0][0], runs[0][1])  # but frames differ from each other
