"""Two-ray surface multipath (radarbench.multipath) against closed-form theory.

Every simulation test compares with a prediction worked out independently of the
simulator (Fresnel equations, the two-ray propagation factor F, the image-target
geometry, the Ament / Miller-Brown roughness factors) and reports range AND
velocity errors of the detected direct target vs truth. Seeds are fixed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import radarbench as rb
from radarbench.multipath import (
    MATERIALS,
    Multipath,
    Surface,
    _i0e,
    apparent_elevation_bartlett,
    apparent_elevation_two_element,
    brewster_angle,
    divergence_factor,
    fresnel,
    lobe_ranges,
    permittivity,
    propagation_factor,
    reflection_coefficient,
    roughness_factor,
    two_ray_geometry,
)
from radarbench.waveforms import PMCW, TDMMIMO, CWDoppler, LFMPulse, Pulsed, SteppedFrequency, codes
from radarbench.waveforms.base import C, ura

NO_NOTCH = rb.PipelineSettings(static_clutter_removal=False)


def _xband(n_rx=1, **kw):
    base = dict(fc=10e9, bandwidth=150e6, chirp_duration=100e-6, sample_rate=5.12e6, n_samples=512,
                n_chirps=16, idle_time=10e-6, n_rx=n_rx)
    base.update(kw)
    return rb.FMCW(**base)


def _best(res):
    return max(res.detections, key=lambda d: d.snr_db)


def _fc(wf):
    return C / wf.wavelength


# --------------------------------------------------------------------------- physics units

def test_fresnel_grazing_limit_normal_incidence_and_brewster():
    for m in MATERIALS:
        eps = permittivity(m, 10e9)
        for pol in "HV":
            assert abs(fresnel(1e-6, eps, pol) + 1) < 1e-4  # skimming: perfect mirror with a sign flip
        # normal incidence: H and V are the same physical case; V's sign convention differs by -1
        n = np.sqrt(eps)
        assert fresnel(math.pi / 2, eps, "H") == pytest.approx((1 - n) / (1 + n), abs=1e-12)
        assert fresnel(math.pi / 2, eps, "V") == pytest.approx(-(1 - n) / (1 + n), abs=1e-12)
    # loss-free surface: |Gamma_V| = 0 exactly at sin(psi_B) = 1/sqrt(eps + 1)
    for e in (4.0, 15.0, 81.0):
        psi_b = math.asin(1 / math.sqrt(e + 1))
        assert brewster_angle(e) == pytest.approx(psi_b, abs=1e-4)
        assert abs(fresnel(psi_b, e, "V")) < 1e-9


def test_permittivity_matches_cited_models():
    # ITU-R P.2040 Table 3 at 10 GHz: eps' = a f^b, sigma = c f^d, eps'' = 17.98 sigma / f
    assert permittivity("concrete", 10e9) == pytest.approx(5.24 - 1j * 17.98 * 0.0462 * 10 ** 0.7822 / 10, rel=1e-3)
    assert permittivity("wet_ground", 10e9).real == pytest.approx(30 * 10 ** -0.4, rel=1e-9)
    # sea water (Debye, Klein & Swift): close to the textbook X-band value of about 55 - j38
    sea = permittivity("sea", 10e9)
    assert 50 < sea.real < 60 and 33 < -sea.imag < 42
    with pytest.raises(ValueError):
        permittivity("lava", 10e9)


def test_roughness_factors_and_large_g_limit():
    lam = 0.03
    assert roughness_factor(0.1, 0.0, lam) == 1.0
    g = 2 * math.pi * 0.05 * math.sin(0.1) / lam
    assert roughness_factor(0.1, 0.05, lam, "ament") == pytest.approx(math.exp(-2 * g * g), rel=1e-12)
    # Miller-Brown keeps more than Ament, and stays finite where I0 alone overflows
    assert roughness_factor(0.1, 0.05, lam, "miller_brown") > roughness_factor(0.1, 0.05, lam, "ament")
    rho = roughness_factor(0.5, 0.3, lam, "miller_brown")  # 2 g^2 ~ 2.7e3: I0 overflows
    x = 2 * (2 * math.pi * 0.3 * math.sin(0.5) / lam) ** 2
    assert np.isfinite(rho) and rho == pytest.approx(1 / math.sqrt(2 * math.pi * x), rel=1e-4)
    xs = np.array([0.0, 0.5, 3.0, 3.75, 3.8, 10.0, 700.0, 1e5])
    big = 1 / np.sqrt(2 * np.pi * xs[-3:]) * (1 + 1 / (8 * xs[-3:]) + 9 / (128 * xs[-3:] ** 2))
    assert np.all(np.isfinite(_i0e(xs)))
    assert _i0e(xs)[-3:] == pytest.approx(big, rel=1e-4)
    assert _i0e(np.array([0.0]))[0] == pytest.approx(1.0, abs=1e-7)


def test_spherical_geometry_tends_to_flat_and_divergence():
    ae = 4 / 3 * 6_371_000.0
    near = two_ray_geometry(10.0, (0.0, 500.0, 20.0), "flat")
    sph = two_ray_geometry(10.0, (0.0, 500.0, 20.0 - 500.0 ** 2 / (2 * ae)), "spherical")
    assert sph.path_difference == pytest.approx(near.path_difference, rel=2e-3)
    assert sph.divergence == pytest.approx(1.0, abs=1e-3)
    far = two_ray_geometry(10.0, (0.0, 20e3, 20.0 - 20e3 ** 2 / (2 * ae)), "spherical")
    # Earth curvature shortens the path difference and the convex mirror spreads the beam
    assert far.path_difference < 0.6 * 2 * 10 * 30 / 20e3
    assert 0.5 < far.divergence < 0.9
    assert far.divergence == pytest.approx(float(divergence_factor(far.d1, far.d2, far.psi, ae)), rel=1e-12)
    # equal grazing angles on both sides of the reflection point (law of reflection)
    h1p = 10 - far.d1 ** 2 / (2 * ae)
    h2p = 30 - far.d2 ** 2 / (2 * ae)
    assert math.atan2(h1p, far.d1) == pytest.approx(math.atan2(h2p, far.d2), rel=1e-3)
    with pytest.raises(ValueError, match="horizon"):
        two_ray_geometry(10.0, (0.0, 60e3, 20.0 - 60e3 ** 2 / (2 * ae)), "spherical")
    with pytest.raises(ValueError, match="surface"):
        two_ray_geometry(10.0, (0.0, 100.0, -12.0), "flat")


# --------------------------------------------------------------------------- lobing (F^4)

def test_power_vs_range_follows_F4_lobing_with_nulls_and_peaks():
    """Received power / free-space power vs range = |F|^4 (two-way), flat sea, H-pol."""
    wf = _xband()
    hr, ht = 2.0, 3.0
    mp = Multipath(radar_height=hr, surface=Surface("sea"), polarization="H")
    pl = rb.RadarPipeline(wf, NO_NOTCH)
    t_mid = wf.dwell_time / 2
    ranges = np.arange(90.0, 450.0, 2.0)
    meas, theo = [], []
    for d in ranges:
        tg = rb.CartesianTarget(0.0, d, z=ht - hr, snr_db=0)
        p0 = pl.process(rb.simulate_frame(wf, [tg], noise=False)).power.max()
        p1 = pl.process(rb.simulate_frame(wf, [tg], noise=False, effects=[mp])).power.max()
        meas.append(10 * np.log10(p1 / p0))
        theo.append(40 * np.log10(abs(mp.propagation_factor(tg, t_mid, _fc(wf)))))
    meas, theo = np.array(meas), np.array(theo)
    ok = theo > -10  # away from the nulls the dB difference is well conditioned
    err = np.abs(meas - theo)[ok]
    print(f"\nF^4 lobing: max |measured - theory| = {err.max():.2f} dB over {ok.sum()} ranges; "
          f"peak {meas.max():.2f} dB (theory {theo.max():.2f}, ideal mirror +12.04)")
    assert err.max() < 0.3
    assert meas.max() == pytest.approx(theo.max(), abs=0.15) and meas.max() > 11.5
    # nulls and peaks at the flat-Earth ranges 2 h_r h_t/(n lambda) and 4 h_r h_t/((2n+1) lambda)
    lob = lobe_ranges(hr, ht, wf.wavelength, 4)
    fine = np.linspace(90.0, 450.0, 3601)
    t0 = rb.CartesianTarget(0.0, 100.0, z=ht - hr, snr_db=0)
    f_th = 40 * np.log10(np.abs(propagation_factor(hr, ht, fine, _fc(wf), Surface("sea"), "H")))
    for n_null in lob["nulls"][lob["nulls"] > 95]:
        win = np.abs(fine - n_null) < 0.08 * n_null
        found = fine[win][np.argmin(f_th[win])]
        # and the simulated power: a deep fade right there
        tg = rb.CartesianTarget(0.0, float(found), z=ht - hr, snr_db=0)
        p0 = pl.process(rb.simulate_frame(wf, [tg], noise=False)).power.max()
        p1 = pl.process(rb.simulate_frame(wf, [tg], noise=False, effects=[mp])).power.max()
        print(f"null n: predicted {n_null:7.2f} m, exact-Fresnel {found:7.2f} m, simulated fade "
              f"{10 * np.log10(p1 / p0):6.1f} dB")
        assert found == pytest.approx(n_null, rel=0.01)
        assert 10 * np.log10(p1 / p0) < -25
    for n_peak in lob["peaks"][(lob["peaks"] > 95) & (lob["peaks"] < 450)]:
        i = int(np.argmin(np.abs(ranges - n_peak)))
        print(f"peak: predicted {n_peak:7.2f} m, simulated {meas[i]:+.2f} dB at {ranges[i]:.0f} m")
        assert meas[i] > 11.0
    del t0
    # a moving target on a peak, with noise: detected range AND velocity vs truth
    tg = rb.CartesianTarget(0.0, 268.9, vy=-7.0, z=ht - hr, snr_db=-20)
    res = pl.process(rb.simulate_frame(wf, [tg], effects=[mp], rng=11))
    d, tr = _best(res), tg.at(t_mid)
    print(f"on a lobe peak: range error {d.range - tr.range:+.3f} m, velocity error "
          f"{d.velocity - tr.velocity:+.4f} m/s (bins {wf.range_resolution:.2f} m, "
          f"{wf.velocity_resolution:.2f} m/s)")
    assert abs(d.range - tr.range) < 0.25 * wf.range_resolution
    assert abs(d.velocity - tr.velocity) < 0.1 * wf.velocity_resolution


@pytest.mark.parametrize("family", ["fmcw", "pulsed"])
def test_power_vs_range_follows_F4_with_complex_gamma(family):
    """Sea, V-pol, grazing angles 2-8 deg (around the sea's pseudo-Brewster angle, 7 deg):
    Gamma_V is strongly complex there, so the bounce phase must be applied exactly as
    Fresnel gives it (delay -> exp(-j w tau)), for FMCW and pulsed alike."""
    if family == "fmcw":
        wf = rb.FMCW(fc=10e9, bandwidth=5e6, chirp_duration=100e-6, sample_rate=2.56e6, n_samples=256,
                     n_chirps=16, idle_time=10e-6)
    else:
        wf = Pulsed(10e9, LFMPulse(1e-6, 5e6), 1e-5, 16, 10e6)
    hr, ht = 10.0, 20.0
    mp = Multipath(radar_height=hr, surface=Surface("sea"), polarization="V")
    pl = rb.RadarPipeline(wf, NO_NOTCH)
    t_mid = wf.dwell_time / 2
    phases, errs = [], []
    for d in np.arange(220.0, 860.0, 7.0):
        tg = rb.CartesianTarget(0.0, d, z=ht - hr, snr_db=0)
        g = two_ray_geometry(hr, tg._state(t_mid)[0])
        phases.append(np.angle(reflection_coefficient(g, mp.surface, _fc(wf), "V"), deg=True))
        theo = 40 * np.log10(abs(mp.propagation_factor(tg, t_mid, _fc(wf))))
        if theo <= -6:
            continue
        p0 = pl.process(rb.simulate_frame(wf, [tg], noise=False)).power.max()
        p1 = pl.process(rb.simulate_frame(wf, [tg], noise=False, effects=[mp])).power.max()
        errs.append(10 * np.log10(p1 / p0) - theo)
    errs = np.abs(errs)
    print(f"\n{family} V-pol sea: arg(Gamma_V) {min(phases):.0f} to {max(phases):.0f} deg; "
          f"max |sim - |F|^4| {errs.max():.2f} dB over {len(errs)} ranges")
    assert min(np.abs(phases)) < 150  # Gamma really is complex here, not just -1
    assert len(errs) > 30 and errs.max() < 0.5


def test_spherical_earth_effect_matches_its_propagation_factor():
    """Long range over a 4/3-Earth: the simulated power change equals |F|^4 from the
    spherical geometry (and differs from the flat-Earth answer)."""
    wf = Pulsed(10e9, LFMPulse(20e-6, 1e6), 250e-6, 16, 2e6)
    mp = Multipath(radar_height=10.0, surface=Surface("sea"), earth="spherical")
    flat = Multipath(radar_height=10.0, surface=Surface("sea"))
    pl = rb.RadarPipeline(wf, NO_NOTCH)
    ae = 4 / 3 * 6_371_000.0
    n_cmp, n_diff = 0, 0
    print()
    for d in (6e3, 9e3, 12e3, 15e3, 18e3):
        tg = rb.CartesianTarget(0.0, d, vy=5.0, z=20.0 - d * d / (2 * ae), snr_db=0)  # 30 m above the sea
        p0 = pl.process(rb.simulate_frame(wf, [tg], noise=False)).power.max()
        p1 = pl.process(rb.simulate_frame(wf, [tg], noise=False, effects=[mp])).power.max()
        th = 40 * np.log10(abs(mp.propagation_factor(tg, wf.dwell_time / 2, _fc(wf))))
        th_flat = 40 * np.log10(abs(flat.propagation_factor(tg, wf.dwell_time / 2, _fc(wf))))
        meas = 10 * np.log10(p1 / p0)
        print(f"{d / 1e3:4.0f} km: measured {meas:+6.2f} dB, spherical |F|^4 {th:+6.2f} dB, flat {th_flat:+6.2f} dB")
        if th > -10:
            assert meas == pytest.approx(th, abs=0.3)
            n_cmp += 1
        n_diff += abs(th - th_flat) > 1.0
    assert n_cmp >= 3 and n_diff >= 2


# --------------------------------------------------------------------------- roughness

@pytest.mark.parametrize("model", ["ament", "miller_brown"])
def test_roughness_reduces_lobing_depth_as_predicted(model):
    """Peak-to-null depth: 40 log10((1+|G|)/(1-|G|)) with |G| = |Gamma| rho_s."""
    wf = _xband()
    hr, ht = 2.0, 3.0
    pl = rb.RadarPipeline(wf, NO_NOTCH)
    lob = lobe_ranges(hr, ht, wf.wavelength, 2)
    d_peak, d_null = float(lob["peaks"][1]), float(lob["nulls"][1])  # 268.9 m and 201.6 m
    depths = []
    for sigma_h in (0.0, 0.05, 0.1, 0.2):
        surf = Surface("sea", rms_height=sigma_h, roughness_model=model)
        mp = Multipath(radar_height=hr, surface=surf)
        p = {}
        for name, d in (("peak", d_peak), ("null", d_null)):
            tg = rb.CartesianTarget(0.0, d, z=ht - hr, snr_db=0)
            p[name] = pl.process(rb.simulate_frame(wf, [tg], noise=False, effects=[mp])).power.max()
        meas = 10 * np.log10(p["peak"] / p["null"])
        f_pk = abs(propagation_factor(hr, ht, d_peak, _fc(wf), surf))
        f_nl = abs(propagation_factor(hr, ht, d_null, _fc(wf), surf))
        theo = 40 * np.log10(f_pk / f_nl)
        g = reflection_coefficient(two_ray_geometry(hr, (0, d_null, ht - hr)), surf, _fc(wf))
        print(f"\n{model} sigma_h={sigma_h:.2f} m: |G|={abs(g):.3f}, depth measured {meas:5.1f} dB, "
              f"theory {theo:5.1f} dB")
        if theo < 35:
            assert meas == pytest.approx(theo, abs=0.5)
        else:  # a near-perfect null: the depth is set by how exactly the null is hit
            assert meas > 35
        depths.append(meas)
    assert all(a > b for a, b in zip(depths, depths[1:]))  # rougher -> shallower lobing
    assert depths[-1] < 13  # a rough sea is a poor mirror


# --------------------------------------------------------------------------- Brewster dip

def test_vertical_polarisation_brewster_dip_from_resolved_bounce():
    """Resolve the twice-bounced echo in range and read |Gamma| off its strength.

    The rr echo is Gamma^2 (R_d/R_r)^2 times the direct echo, so
    |Gamma| = sqrt(|rr|/|dd| * (R_r/R_d)^2) from a range profile; V-pol on concrete
    dips at the Brewster angle (23.6 deg), H-pol does not.
    """
    wf = rb.FMCW(fc=10e9, bandwidth=2e9, chirp_duration=50e-6, sample_rate=10.24e6, n_samples=512,
                 n_chirps=4, idle_time=10e-6, n_rx=1)
    eps = permittivity("concrete", _fc(wf))
    psi_b = math.degrees(brewster_angle(eps))
    hr, d = 2.0, 20.0
    n_fft = 8 * 512
    ax = wf.range_axis(n_fft)
    res = {"H": [], "V": []}
    psis = np.arange(15.0, 41.0, 1.0)
    for pol in "HV":
        mp = Multipath(radar_height=hr, surface=Surface("concrete"), polarization=pol)
        for psi in psis:
            ht = d * math.tan(math.radians(psi)) - hr
            g = two_ray_geometry(hr, (0.0, d, ht - hr))
            tg = rb.CartesianTarget(0.0, d, z=ht - hr, snr_db=0)
            prof = np.abs(wf.range_compress(rb.simulate_frame(wf, [tg], noise=False, effects=[mp])[0],
                                            "hann", n_fft)).mean(0)

            def peak(r):
                w = np.abs(ax - r) < 0.04
                return prof[w].max()
            gam = math.sqrt(peak(g.r_reflected) / peak(g.r_direct)) * g.r_reflected / g.r_direct
            res[pol].append(gam)
    gv, gh = np.array(res["V"]), np.array(res["H"])
    th_v = np.abs(fresnel(np.radians(psis), eps, "V"))
    th_h = np.abs(fresnel(np.radians(psis), eps, "H"))
    i = int(np.argmin(gv))
    print(f"\nBrewster: |Gamma_V| minimum {gv[i]:.3f} at {psis[i]:.0f} deg (theory {psi_b:.2f} deg, "
          f"min {th_v.min():.3f}); max |measured - Fresnel| V {np.abs(gv - th_v).max():.3f}, "
          f"H {np.abs(gh - th_h).max():.3f}")
    assert abs(psis[i] - psi_b) <= 1.0
    assert gv[i] < 0.1 and gh.min() > 0.4
    assert np.abs(gv - th_v).max() < 0.03 and np.abs(gh - th_h).max() < 0.03


# --------------------------------------------------------------------------- image path

def test_image_path_range_and_doppler_vs_geometry():
    """A climbing target over the sea: three resolved echoes at R_d, (R_d+R_r)/2, R_r,
    each with the Doppler of its own path; direct target range AND velocity vs truth."""
    wf = rb.FMCW(fc=10e9, bandwidth=1e9, chirp_duration=50e-6, sample_rate=20.48e6, n_samples=1024,
                 n_chirps=256, idle_time=10e-6, n_rx=1)
    mp = Multipath(radar_height=10.0, surface=Surface("sea"))
    tg = rb.CartesianTarget(0.0, 120.0, vy=-10.0, z=30.0, vz=20.0, snr_db=-5)
    t_mid = wf.dwell_time / 2
    res = rb.RadarPipeline(wf, NO_NOTCH).process(rb.simulate_frame(wf, [tg], effects=[mp], rng=3))
    echoes = {e.path: e for e in mp.echoes(tg, t_mid, _fc(wf))}
    # independent flat-Earth image geometry: image at z_img = -(2 h_r + z), velocity (vx, vy, -vz)
    p = np.array([0.0, 120.0 - 10.0 * t_mid, 30.0 + 20.0 * t_mid])
    v = np.array([0.0, -10.0, 20.0])
    img, vimg = np.array([p[0], p[1], -(2 * 10.0 + p[2])]), v * np.array([1, 1, -1])
    r_d, r_r = np.linalg.norm(p), np.linalg.norm(img)
    v_d, v_r = p @ v / r_d, img @ vimg / r_r
    expect = {"dd": (r_d, v_d), "dr": ((r_d + r_r) / 2, (v_d + v_r) / 2), "rr": (r_r, v_r)}
    print()
    for name, (r, vv) in expect.items():
        assert echoes[name].range == pytest.approx(r, abs=1e-6)
        assert echoes[name].velocity == pytest.approx(vv, abs=1e-4)
        det = min(res.detections, key=lambda q: abs(q.range - r) / wf.range_resolution
                  + abs(q.velocity - vv) / wf.velocity_resolution)
        print(f"{name}: geometry R={r:8.3f} m v={vv:+7.3f} m/s | detected R={det.range:8.3f} "
              f"v={det.velocity:+7.3f} | errors {det.range - r:+.4f} m, {det.velocity - vv:+.4f} m/s")
        assert abs(det.range - r) < 0.1 * wf.range_resolution
        assert abs(det.velocity - vv) < 0.05 * wf.velocity_resolution
    # the dr + rd echoes coincide and add coherently: 2|G| times the direct voltage
    g = abs(echoes["dr"].gain)
    # read the strengths off a noise-free, 4x zero-padded map (no scalloping between bins)
    fine = rb.RadarPipeline(wf, rb.PipelineSettings(static_clutter_removal=False, range_fft_size=4096,
                                                    doppler_fft_size=1024))
    pm = fine.process(rb.simulate_frame(wf, [tg], noise=False, effects=[mp]))

    def strength(r, vv):
        w = (np.abs(pm.velocity_axis - vv) < 0.3)[:, None] & (np.abs(pm.range_axis - r) < 0.3)[None, :]
        return pm.power[w].max()
    pw = {k: strength(*expect[k]) for k in ("dd", "dr", "rr")}
    assert 10 * np.log10(pw["dr"] / pw["dd"]) == pytest.approx(20 * np.log10(2 * g), abs=0.3)
    assert 10 * np.log10(pw["rr"] / pw["dd"]) == pytest.approx(40 * np.log10(g), abs=0.3)
    # the direct target vs truth (simulate_scene's mid-dwell truth)
    tr = tg.at(t_mid)
    d = min(res.detections, key=lambda q: abs(q.range - tr.range))
    print(f"direct target vs truth: range error {d.range - tr.range:+.4f} m, velocity error "
          f"{d.velocity - tr.velocity:+.4f} m/s")
    assert abs(d.range - tr.range) < 0.05 and abs(d.velocity - tr.velocity) < 0.05


# --------------------------------------------------------------------------- elevation bias

def test_low_angle_elevation_bias_vs_theory():
    """Target and image inside one beamwidth of a vertical array: the elevation estimate
    is pulled towards (and past) the horizon exactly as the two-wave model predicts."""
    lam = C / 10e9
    wf = _xband(n_rx=16, rx_positions=ura(2, 8, lam / 2), bandwidth=30e6, sample_rate=2.56e6,
                n_samples=256, n_chirps=32)
    pv = wf.positions[:, 1]
    hr, ht = 3.0, 8.0
    mp = Multipath(radar_height=hr, surface=Surface("sea"))
    pl = rb.RadarPipeline(wf, NO_NOTCH)
    t_mid = wf.dwell_time / 2
    bw = math.degrees(0.886 * wf.wavelength / (8 * lam / 2))
    errs, biases, n_used = [], [], 0
    print(f"\nbeamwidth {bw:.1f} deg")
    for i, d in enumerate(np.arange(80.0, 301.0, 10.0)):
        tg = rb.CartesianTarget(0.0, d, vy=-5.0, z=ht - hr, snr_db=0)
        g = two_ray_geometry(hr, tg._state(t_mid)[0])
        if abs(mp.propagation_factor(tg, t_mid, _fc(wf))) < 0.5:
            continue  # inside a fade the echo is weak and the glint is noise-dominated
        G = reflection_coefficient(g, mp.surface, _fc(wf)) * g.r_direct / g.r_reflected
        theory = math.degrees(apparent_elevation_bartlett(g.el_direct, g.el_reflected, G,
                                                          g.path_difference, pv, wf.wavelength))
        res = pl.process(rb.simulate_frame(wf, [tg], effects=[mp], rng=100 + i))
        det, tr = _best(res), tg.at(t_mid)
        assert math.degrees(g.el_direct - g.el_reflected) < bw  # the classic unresolved case
        errs.append(det.elevation_deg - theory)
        biases.append(det.elevation_deg - tr.elevation_deg)
        n_used += 1
        print(f"{d:5.0f} m: true {tr.elevation_deg:5.2f}, image {math.degrees(g.el_reflected):6.2f}, "
              f"est {det.elevation_deg:6.2f}, theory {theory:6.2f} deg | range err "
              f"{det.range - tr.range:+.3f} m, velocity err {det.velocity - tr.velocity:+.4f} m/s")
        assert abs(det.range - tr.range) < 0.1 * wf.range_resolution
        assert abs(det.velocity - tr.velocity) < 0.03 * wf.velocity_resolution
    errs, biases = np.array(errs), np.array(biases)
    print(f"{n_used} ranges: |est - theory| max {np.abs(errs).max():.2f} deg, rms "
          f"{np.sqrt(np.mean(errs ** 2)):.2f} deg; bias vs truth mean {biases.mean():+.2f} deg")
    assert n_used >= 15
    assert np.abs(errs).max() < 0.35 and np.sqrt(np.mean(errs ** 2)) < 0.15
    assert np.median(biases) < -1.5  # a big systematic error, much larger than the noise
    # two-element interferometer: no image -> exact; perfect symmetric mirror with dR=0 -> horizon
    assert apparent_elevation_two_element(0.02, -0.02, 0.0, 0.0, lam / 2, lam) == pytest.approx(0.02, abs=1e-12)
    assert apparent_elevation_two_element(0.02, -0.02, 1.0, 0.0, lam / 2, lam) == pytest.approx(0.0, abs=1e-12)


# --------------------------------------------------------------------------- every family

FAMILIES = {
    "fmcw": (_xband(n_rx=2), 150.0),
    "fmcw_real": (rb.FMCW(10e9, 150e6, 100e-6, 2.56e6, 256, 16, complex_adc=False), 100.0),
    "pulsed": (Pulsed(10e9, LFMPulse(10e-6, 5e6), 1e-4, 32, 10e6, n_rx=2), 3000.0),
    "cw": (CWDoppler(10e9, 10e3, 512, 2, rx_spacing=0.015), 150.0),
    "stepped": (SteppedFrequency(fc=10e9, n_steps=64, freq_step=2e6, step_interval=20e-6, n_bursts=32, n_rx=2),
                40.0),
    "tdm_mimo": (TDMMIMO(_xband(n_rx=4, n_chirps=32), 2), 150.0),
    "pmcw": (PMCW(fc=10e9, code=tuple(codes.mls(7)), chip_rate=100e6, n_periods=64, n_receivers=2), 60.0),
}


@pytest.mark.parametrize("name", list(FAMILIES))
def test_every_waveform_family_gets_the_two_way_propagation_factor(name):
    wf, d = FAMILIES[name]
    hr = 1.5
    # choose a target height that puts the target on a lobe peak (F^4 ~ +12 dB) for this range
    ht = d * wf.wavelength / (4 * hr)
    mp = Multipath(radar_height=hr, surface=Surface("sea"))
    tg = rb.CartesianTarget(0.0, d, vy=6.0, z=ht - hr, snr_db=0)
    pl = rb.RadarPipeline(wf, NO_NOTCH)
    r0 = pl.process(rb.simulate_frame(wf, [tg], noise=False))
    r1 = pl.process(rb.simulate_frame(wf, [tg], noise=False, effects=[mp]))
    meas = 10 * np.log10(r1.power.max() / r0.power.max())
    t_mid = wf.dwell_time / 2
    theo = 40 * np.log10(abs(mp.propagation_factor(tg, t_mid, _fc(wf))))
    # detection errors from a noisy frame (a noise-free map has no noise floor for CFAR)
    d1, tr = _best(pl.process(rb.simulate_frame(wf, [tg], effects=[mp], rng=7))), tg.at(t_mid)
    print(f"\n{name}: power change {meas:+.2f} dB vs |F|^4 {theo:+.2f} dB; range error "
          f"{d1.range - tr.range if wf.measures_range else float('nan'):+.3f} m, velocity error "
          f"{d1.velocity - tr.velocity:+.4f} m/s")
    assert meas == pytest.approx(theo, abs=0.5)
    assert theo > 11.0
    if wf.measures_range:
        assert abs(d1.range - tr.range) < 0.3 * wf.range_resolution
    assert abs(d1.velocity - tr.velocity) < 0.25 * wf.velocity_resolution


def test_effect_returns_three_scatterers_per_target_and_respects_paths():
    wf = _xband()
    tg = [rb.Target(100.0, 3.0, 0.0, snr_db=10, elevation_deg=1.0), rb.CartesianTarget(5.0, 80.0, z=1.0, snr_db=0)]
    sc = Multipath(radar_height=4.0).scatterers(wf, 0.0, tg)
    assert len(sc) == 6
    assert np.all(sc.elevation_deg[[0, 2, 3, 5]] < 0)  # dr and rr arrive from below the horizon
    only = Multipath(radar_height=4.0, paths=("rr",)).scatterers(wf, 0.0, tg)
    assert len(only) == 2
    with pytest.raises(ValueError):
        fresnel(0.1, 4.0, "X")
