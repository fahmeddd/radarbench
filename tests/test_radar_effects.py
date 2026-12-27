"""Antenna patterns, phase noise, Doppler-division MIMO, and the 3-D extras (two-position and cross-polarised
echoes, free motion, lidar), each against a known answer. Pass marks were written before the code."""

from __future__ import annotations

import math

import numpy as np
import pytest

import radarbench as rb
from radarbench.budget import RadarHardware
from radarbench.shapes3d import Shape, Shapes, box, corner, dihedral, lidar, load_mesh, plate, rcs, sphere

C = 299_792_458.0
HW = RadarHardware(0.03, 12, 12, 10)


def db(x):
    return 10 * np.log10(np.abs(x))


def fmcw(**k):
    return rb.FMCW(
        **{
            **dict(
                fc=77e9,
                bandwidth=300e6,
                chirp_duration=40e-6,
                sample_rate=6.4e6,
                n_samples=256,
                n_chirps=64,
                idle_time=10e-6,
                n_rx=4,
            ),
            **k,
        }
    )


# --------------------------------------------------------------------------- two positions, two polarisations
def test_bistatic_plate_mirrors_the_wave():
    """Lit from 20 degrees left, a plate throws its glint to 20 degrees right, weaker by cos^2 in power."""
    f, a = 10e9, 0.3
    front = 4 * math.pi * a**4 * f**2 / C**2
    peak = rcs(plate(a, a), f, -20.0, listener_azimuth_deg=20.0)
    assert db(peak / front) == pytest.approx(20 * math.log10(math.cos(math.radians(20))), abs=0.1)
    # off the mirror direction it follows the sinc of the path difference across the plate
    out = np.array([10.0, 14.0, 24.0, 31.0])
    x = a / (C / f) * (np.sin(np.radians(out)) - math.sin(math.radians(20)))
    got = rcs(plate(a, a), f, -20.0, listener_azimuth_deg=out, polarization="v")
    np.testing.assert_allclose(got / peak, np.sinc(x) ** 2, atol=0.05)
    assert rcs(plate(a, a), f, 12.0, listener_azimuth_deg=12.0) == pytest.approx(float(rcs(plate(a, a), f, 12.0)), rel=1e-3)


def test_bistatic_works_both_ways():
    """Swapping sender and listener changes nothing (reciprocity); exact for a single bounce at the mirror angle."""
    b = box(0.2, 0.2, 0.2).moved(yaw_deg=20)
    one, two = rcs(b, 24e9, 0.0, listener_azimuth_deg=40.0), rcs(b, 24e9, 40.0, listener_azimuth_deg=0.0)
    assert db(one / two) == pytest.approx(0, abs=0.2)


def test_tilted_dihedral_turns_the_polarisation():
    """Two bounces mirror the field about the fold. At 45 degrees, upright becomes level completely."""
    f, d = 24e9, dihedral(0.1, 0.1)
    full = float(rcs(d, f))
    for tilt in (0.0, 22.5, 45.0):
        t = Shape(d, roll_deg=tilt)
        same, cross = float(rcs(t, f)) / full, float(rcs(t, f, polarization=("v", "h"))) / full
        assert same == pytest.approx(math.cos(math.radians(2 * tilt)) ** 2, abs=0.05)
        assert cross == pytest.approx(math.sin(math.radians(2 * tilt)) ** 2, abs=0.05)
    assert float(rcs(plate(0.1, 0.1), f, polarization=("v", "h"))) < 1e-6 * full  # one bounce does not
    assert db(rcs(plate(0.1, 0.1), f, polarization="+45") / rcs(plate(0.1, 0.1), f)) == pytest.approx(0, abs=0.01)


# --------------------------------------------------------------------------- free motion
def test_free_motion_gives_the_right_speed():
    s = Shape(plate(0.1, 0.1), motion=lambda t: ((3 * math.sin(2 * t), 20 + 5 * t**2, 1.0), (30 * t, 0, 0)))
    r, p, v, w = s._pose(0.4)
    np.testing.assert_allclose(v, (6 * math.cos(0.8), 4.0, 0.0), atol=1e-4)
    np.testing.assert_allclose(w, (0, 0, math.radians(30)), atol=1e-4)
    assert s.truth(0.4).range == pytest.approx(float(np.linalg.norm(p)))


def test_vibrating_object_against_exact_phase():
    """A small ball shaking by 1 mm at 100 Hz: the phase follows 4 pi r(t) / lambda, sidebands and all."""
    wf = rb.CWDoppler(fc=24e9, sample_rate=2e3, n_samples=60)
    path = lambda t: (0.0, 5 + 1e-3 * math.sin(2 * math.pi * 100 * t), 0.0)  # noqa: E731
    x = rb.simulate_frame(
        wf, [], effects=[Shapes(Shape(sphere(0.02, 3e-4), motion=path), snr_db=0, bounces=1)], noise=False
    ).ravel()
    r = np.array([path(t)[1] for t in np.arange(60) / 2e3])
    ref = np.exp(-4j * np.pi * r / wf.wavelength)
    assert abs(np.vdot(ref, x)) / np.linalg.norm(ref) / np.linalg.norm(x) > 0.999


def test_silent_reflector():
    """echo=False: the wall is not heard, but the corner it makes with the floor plate still is (two bounces)."""
    wf = rb.CWDoppler(fc=24e9, sample_rate=1e3, n_samples=4)
    power = lambda *s: np.mean(abs(rb.simulate_frame(wf, [], hardware=HW, effects=[Shapes(list(s))], noise=False)) ** 2)  # noqa: E731
    wall = Shape(plate(0.3, 0.3), (0, 10, 0), echo=False)
    assert power(wall) == 0
    assert power(Shape(corner(0.1), (0, 20, 0)), wall) < 1e-3 * power(Shape(corner(0.1), (0, 20, 0)))


# --------------------------------------------------------------------------- antenna
def test_antenna_weights_out_and_back():
    ant = rb.Antenna(
        azimuth=([-60, 0, 60], [-12, 0, -12]), elevation=([-20, 0, 20], [-6, 0, -6]), rx_azimuth=([-60, 0, 60], [-6, 0, -6])
    )
    assert ant.gain_db(30, 10) == pytest.approx(-9) and ant.gain_db(30, 10, receive=True) == pytest.approx(-3)
    assert ant.gain_db(80) == -60
    wf = fmcw(n_chirps=4)
    az, el = math.radians(30), math.radians(10)
    p = 20 * np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])
    small = Shape(sphere(0.02, 1e-4), p)
    for kw in (dict(targets=[rb.Target(20, 0, 30, elevation_deg=10)]), dict(targets=[], effects=[Shapes(small, bounces=1)])):
        a, b = (rb.simulate_frame(wf, hardware=HW, noise=False, antenna=q, **kw) for q in (ant, None))
        assert db(np.sum(abs(a) ** 2) / np.sum(abs(b) ** 2)) == pytest.approx(-12, abs=0.05)
    beam = rb.Antenna.beam(20, 10)
    assert beam.gain_db(10) == pytest.approx(-3.01, abs=0.01) and beam.gain_db(0, 5) == pytest.approx(-3.01, abs=0.01)


# --------------------------------------------------------------------------- phase noise
def test_phase_noise_wander_has_the_level_asked_for():
    pn = rb.PhaseNoise((1e4, 1e5, 1e6), (-70, -80, -100))
    p = pn.wander(1 << 20, 10e6, np.random.default_rng(1))
    s = np.abs(np.fft.rfft(p.reshape(256, -1) * np.hanning(4096), axis=1)) ** 2
    f = np.fft.rfftfreq(4096, 1e-7)
    # one-sided phase spectrum S = 2 L, and L is what data sheets give
    power = s.mean(0) / (10e6 * np.sum(np.hanning(4096) ** 2))
    for q in (1e5, 3e5, 1e6):
        k = abs(f - q) < 0.1 * q
        assert db(np.mean(power[k])) == pytest.approx(float(pn.level(q)), abs=0.5)


def test_phase_noise_skirt_and_range_correlation():
    """The skirt under a strong target is L(f) x 4 sin^2(pi f tau) x (bin width): far targets have more of it."""
    wf = fmcw(n_chirps=256, n_rx=1, n_samples=512, chirp_duration=80e-6)
    pn = rb.PhaseNoise((1e4, 1e7), (-80, -80))
    got = {}
    for r in (12.0, 60.0):
        x = rb.simulate_frame(wf, [rb.Target(r, snr_db=0)], noise=False, phase_noise=pn, rng=2)[0]
        w = np.hanning(512)
        s = np.mean(abs(np.fft.fft((x - x.mean(0)) * w, axis=1)) ** 2, 0) / np.sum(w) ** 2
        f0, fb = 2 * r / C * wf.slope, np.fft.fftfreq(512, 1 / wf.sample_rate)
        offset = np.abs(fb - f0)
        k = (offset > 3e5) & (offset < 1e6)
        want = np.mean(10**-8 * 4 * np.sin(np.pi * offset[k] * 2 * r / C) ** 2) * wf.sample_rate * np.sum(w**2) / np.sum(w) ** 2
        assert db(s[k].mean() / want) == pytest.approx(0, abs=1.5)
        got[r] = s[k].mean()
    assert got[60.0] > 5 * got[12.0]
    with pytest.raises(ValueError, match="FMCW"):
        rb.simulate_frame(rb.CWDoppler(24e9, 1e4, 64), [rb.Target(5, snr_db=0)], phase_noise=pn)


# --------------------------------------------------------------------------- Doppler-division MIMO
@pytest.mark.parametrize("complex_adc", [True, False])
def test_ddm_separates_transmitters(complex_adc):
    wf = rb.DDMMIMO(fmcw(n_chirps=256, complex_adc=complex_adc), n_tx=3, slots=4)
    truth = [rb.Target(20, 3.0, 12.0, rcs=1.0), rb.Target(32, -2.0, -25.0, rcs=3.0)]
    raw = rb.simulate_frame(wf, truth, HW, rng=0)
    assert raw.shape == (4, 256, 256)
    cube, plain = wf.decode(raw)
    assert plain.n_rx == 12 and cube.shape == plain.raw_shape and plain.max_velocity == pytest.approx(wf.max_velocity)
    found = rb.RadarPipeline(plain).process(cube).detections
    for m in rb.match_detections(found, truth, max_range_error=1.5, max_velocity_error=1.0):
        assert m.matched and abs(m.range_error) < 0.3 * plain.range_resolution
        assert abs(m.velocity_error) < 0.3 * plain.velocity_resolution and abs(m.angle_error_deg) < 1.0


# --------------------------------------------------------------------------- lidar and files
def test_lidar_distances():
    ball, wall = Shape(sphere(0.5, 1e-5), (0, 10, 0)), Shape(plate(10, 10), (0, 15, 0))
    seen = lidar([ball, wall], np.linspace(-5, 5, 21), [0.0, 1.0])
    a = np.radians(np.linspace(-5, 5, 21))
    level = np.isclose(seen["points"][:, 2], 0, atol=1e-9)
    r = seen["range"][level]
    inside = 100 * np.cos(a) ** 2 - (100 - 0.25)
    with np.errstate(invalid="ignore"):
        want = np.where(inside > 0, 10 * np.cos(a) - np.sqrt(np.maximum(inside, 0)), 15 / np.cos(a))
    np.testing.assert_allclose(r, want, atol=2e-3)
    np.testing.assert_array_equal(seen["shape"][level], np.where(inside > 0, 0, 1))
    assert len(lidar([ball], [0.0], [0.0], max_range=5)["range"]) == 0


def test_ply_through_trimesh(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    trimesh.creation.box((1, 2, 3)).export(tmp_path / "a.ply")
    np.testing.assert_allclose(load_mesh(tmp_path / "a.ply", scale=0.5).size, (0.5, 1.0, 1.5))
