"""3-D shapes (radarbench/shapes3d.py) against textbook reflectors, brute-force sums and a measured plate.

Pass marks were written down before the code was run: plates 0.3 dB, corners 1 dB, dihedral, ball and
cylinder 0.7 dB; range and velocity within 0.3 cell, angle within 1 degree.
"""

from __future__ import annotations

import math
import struct
import sys

import numpy as np
import pytest

import radarbench as rb
from radarbench import accel
from radarbench.budget import RadarHardware
from radarbench.shapes3d import (
    Ground,
    Mesh,
    Shape,
    Shapes,
    box,
    car,
    corner,
    cylinder,
    dihedral,
    load_mesh,
    plate,
    quadcopter,
    rcs,
    sphere,
)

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


# --------------------------------------------------------------------------- radar cross-section
@pytest.mark.parametrize("f", [10e9, 24e9, 77e9])
def test_reflectors_against_theory(f):
    lam, a = C / f, 0.3 if f < 2e10 else 0.15
    assert db(rcs(plate(a, a), f) / (4 * math.pi * a**4 / lam**2)) == pytest.approx(0, abs=0.05)
    assert db(rcs(dihedral(a, a), f) / (8 * math.pi * a**4 / lam**2)) == pytest.approx(0, abs=0.3)
    assert db(rcs(corner(a), f) / (4 * math.pi * a**4 / (3 * lam**2))) == pytest.approx(0, abs=0.4)
    assert db(rcs(corner(a, square=True), f) / (12 * math.pi * a**4 / lam**2)) == pytest.approx(0, abs=0.3)
    c = cylinder(a / 2, a, tolerance=lam / 64)
    assert db(rcs(c, f, bounces=1) / (math.pi * a**3 / lam)) == pytest.approx(0, abs=0.7)


def test_plate_pattern_follows_the_sinc():
    f, w, h = 10e9, 0.4, 0.2
    az = np.array([1.0, 3.0, 3.1, 6.0, 9.5, 20.0])
    x = 2 * w / (C / f) * np.sin(np.radians(az))
    theory = 4 * math.pi * (w * h) ** 2 * f**2 / C**2 * (np.cos(np.radians(az)) * np.sinc(x)) ** 2
    np.testing.assert_allclose(rcs(plate(w, h), f, az, edges=False), theory, rtol=0.02)
    np.testing.assert_allclose(rcs(plate(h, w), f, 0.0, az, edges=False), theory, rtol=0.02)


def test_ball_reflects_its_own_shadow_area():
    f, r = 24e9, 0.075
    ball = sphere(r, tolerance=C / f / 64)
    rng = np.random.default_rng(0)
    s = [rcs(ball.moved(yaw_deg=rng.uniform(0, 360), pitch_deg=rng.uniform(0, 180)), f, bounces=1) for _ in range(10)]
    assert db(np.mean(s) / (math.pi * r**2)) == pytest.approx(0, abs=0.7)


def test_measured_plate_near_broadside():
    """Austin RCS Benchmark Suite, problem IIB: a 10.5 x 6 inch metal plate, measured, HH, dBsm.

    Up to 20 degrees the surface itself dominates. Beyond that the edges do, which this method leaves out,
    so there it must read too low, not too high."""
    p = plate(10.5 * 0.0254, 6 * 0.0254)
    for f, seen in ((7e9, [10.8, -10.0, -11.4, -13.6]), (10.24e9, [14.1, 0.1, -10.5, -14.3])):
        ours = db(rcs(p, f, [0, 5, 10, 20], polarization="h"))
        np.testing.assert_allclose(ours, seen, atol=2.0)
    assert db(rcs(p, 10.24e9, 30.0)) < -18.2


def test_materials_follow_fresnel():
    f, eps = 24e9, 4.0
    metal = rcs(plate(0.1, 0.1), f)
    r = rcs(Shape(plate(0.1, 0.1), permittivity=eps), f)
    assert db(r / metal) == pytest.approx(20 * math.log10((2 - 1) / (2 + 1)), abs=0.01)
    assert rcs(Shape(plate(0.1, 0.1), permittivity=1.0), f) < 1e-12 * metal  # as good as air
    assert db(rcs(Shape(plate(0.1, 0.1), reflection=0.5), f) / metal) == pytest.approx(-6.02, abs=0.01)
    # a dielectric dihedral reflects upright and level waves differently: two bounces at 45 degrees
    s, c = math.sqrt(eps - 0.5), math.sqrt(0.5)
    gs, gp = (c - s) / (c + s), (eps * c - s) / (eps * c + s)
    d = Shape(dihedral(0.1, 0.1), permittivity=eps)
    m = rcs(dihedral(0.1, 0.1), f)
    assert db(rcs(d, f, polarization="v") / m) == pytest.approx(40 * math.log10(abs(gs)), abs=0.6)
    assert db(rcs(d, f, polarization="h") / m) == pytest.approx(40 * math.log10(abs(gp)), abs=1.5)


# --------------------------------------------------------------------------- through the radar
def _check(wf, shape, sigma):
    scene = Shapes(shape)
    raw = rb.simulate_frame(wf, [], hardware=HW, effects=[scene], rng=1)
    truth = shape.truth(wf.dwell_time / 2)
    cell = wf.range_resolution if wf.measures_range else 1.0
    (m,) = rb.match_detections(
        rb.RadarPipeline(wf).process(raw).detections,
        [truth],
        max_range_error=3 * cell,
        max_velocity_error=3 * wf.velocity_resolution,
    )
    assert m.matched
    if wf.measures_range:
        assert abs(m.range_error) < 0.3 * cell
    assert abs(m.velocity_error) < 0.3 * wf.velocity_resolution
    assert abs(m.angle_error_deg) < 1.0
    ours = rb.simulate_frame(wf, [], hardware=HW, effects=[scene], noise=False)
    point = rb.simulate_frame(wf, [rb.Target(truth.range, truth.velocity, truth.angle_deg, rcs=sigma)], hardware=HW, noise=False)
    assert db(np.sum(abs(ours) ** 2) / np.sum(abs(point) ** 2)) == pytest.approx(0, abs=1.0)


@pytest.mark.parametrize("kind", ["fmcw", "real", "mimo", "cw", "across"])
def test_corner_range_velocity_angle_and_power(kind):
    wf = {
        "fmcw": fmcw(),
        "across": fmcw(),
        "real": fmcw(complex_adc=False),
        "mimo": rb.TDMMIMO(fmcw(n_chirps=128), n_tx=2),
        "cw": rb.CWDoppler(fc=24e9, sample_rate=8e3, n_samples=1024, n_rx=2),
    }[kind]
    p = np.array({"mimo": (-4.0, 25.0, 0.0), "cw": (2.0, 12.0, 0.0)}.get(kind, (3.0, 18.0, 0.0)))
    v = (4.0, -3.0, 0.0) if kind == "across" else p / np.linalg.norm(p) * (3.0 if kind == "cw" else -6.0)
    shape = Shape(corner(0.1), p, v, yaw_deg=-math.degrees(math.atan2(p[0], p[1])))
    _check(wf, shape, 4 * math.pi * 0.1**4 / (3 * wf.wavelength**2))


def test_spinning_blade_against_brute_force():
    """Every sample of a turning blade's echo against a plain sum over its surface (flashes and all)."""
    length, rpm, wf = 0.25, 1200, rb.CWDoppler(fc=10e9, sample_rate=16e3, n_samples=800)
    scene = Shapes(Shape(plate(2 * length, 0.02), (0, 8, 0), spin_rpm=rpm), snr_db=0, bounces=1, edges=False)
    x = rb.simulate_frame(wf, [], effects=[scene], noise=False).ravel()
    a = rpm * 2 * np.pi / 60 * (np.arange(800) / 16e3)[:, None]
    s = (np.arange(4000) + 0.5) / 4000 * 2 * length - length
    px, py = s * np.cos(a), 8 + s * np.sin(a)
    ref = 0
    for z in (np.arange(5) + 0.5) / 5 * 0.02 - 0.01:
        r = np.sqrt(px**2 + py**2 + z**2)
        ref = ref + np.sum(abs(-np.sin(a) * px + np.cos(a) * py) / r * np.exp(-4j * np.pi * r / wf.wavelength) * (8 / r) ** 2, 1)
    ref = ref * math.sqrt(4 * math.pi) / wf.wavelength * (2 * length / 4000) * (0.02 / 5)
    assert np.max(abs(abs(x) - abs(ref))) < 0.005 * abs(ref).max()
    assert abs(np.vdot(ref, x)) / np.linalg.norm(ref) / np.linalg.norm(x) > 0.9999


def test_shadow():
    wf = fmcw()
    k = int(np.argmin(abs(wf.range_axis() - 20)))

    def power(*shapes):
        raw = rb.simulate_frame(wf, [], hardware=HW, effects=[Shapes(list(shapes))], noise=False)
        return np.sum(abs(wf.range_compress(raw)[..., k - 1 : k + 2]) ** 2)

    target = Shape(plate(0.1, 0.1), (0, 20, 0))
    screen = lambda x: Shape(plate(0.5, 0.5), (x, 10, 0), yaw_deg=30)  # noqa: E731
    assert db(power(target, screen(0)) / power(target)) < -25
    half = 0.25 * math.cos(math.radians(30))  # its edge stands in the middle of the view (9.875 m away)
    assert db(power(target, screen(half)) / power(target)) == pytest.approx(-6.0, abs=1.0)


@pytest.mark.parametrize("eps", [None, 5.0 - 0.3j])
@pytest.mark.parametrize("pol", ["v", "h"])
def test_ground_makes_the_two_ray_pattern(eps, pol):
    """A small ball over a flat ground: the field is 1 + G exp(-j k extra path), squared for there and back."""
    f, h, r = 10e9, 2.0, 0.1
    lam = C / f
    ball = sphere(r, tolerance=lam / 32)
    wf = rb.CWDoppler(fc=f, sample_rate=1e3, n_samples=4)
    y = np.linspace(40, 60, 5)
    seen, theory = [], []
    for d in y:
        p = (0.0, float(d), -0.8)  # 1.2 m above the ground
        scenes = [Shapes(Shape(ball, p), snr_db=0, bounces=1, ground=g, polarization=pol) for g in (Ground(-h, eps), None)]
        x = [rb.simulate_frame(wf, [], effects=[s], noise=False) for s in scenes]
        seen.append(np.sum(abs(x[0]) ** 2) / np.sum(abs(x[1]) ** 2))
        # the ball's near side is what reflects
        straight, bounced = math.hypot(d, 0.8) - r, math.hypot(d, h + 1.2) - r
        sin = (h + 1.2) / math.hypot(d, h + 1.2)
        if eps is None:
            g = 1.0 if pol == "v" else -1.0
        else:
            q = np.sqrt(eps - 1 + sin**2)
            g = (eps * sin - q) / (eps * sin + q) if pol == "v" else (sin - q) / (sin + q)
        theory.append(abs(1 + g * np.exp(-2j * np.pi * (bounced - straight) / lam)) ** 4)
    seen, theory = np.array(seen), np.array(theory)
    np.testing.assert_allclose(seen, theory, atol=0.12 * theory.max())


def test_echo_through_the_ground_arrives_from_below():
    """Four paths: straight both ways, one way by the ground (twice, in both orders), and by the ground both ways."""
    from radarbench.shapes3d import _trace

    h = _trace([Shape(plate(0.02, 0.02), (0, 10, 0))], 0.0, C / 77e9, 1, 200, "v", Ground(-1.0, None))
    low = math.degrees(math.atan2(2.0, 10.0))
    seen = set(zip(np.round(h.range, 1), np.round(np.degrees(np.arcsin(h.direction[:, 2])))))
    assert seen == {(10.0, 0.0), (10.1, 0.0), (10.1, -round(low)), (10.2, -round(low))}


def test_vehicles_have_the_published_size():
    def size(parts, skip=""):
        v = np.concatenate([s.mesh.vertices + s.position for s in parts if s.label.split()[0] != skip])
        return np.ptp(v, axis=0)

    np.testing.assert_allclose(size(car()), (1.92, 4.79, 1.624), atol=0.03)
    np.testing.assert_allclose(size(quadcopter(), skip="propeller"), (0.3875, 0.307, 0.1495), atol=0.012)
    hubs = np.array([s.position for s in quadcopter() if s.label.startswith("propeller")])
    assert np.linalg.norm(hubs[0] - hubs[2]) == pytest.approx(0.4388, abs=0.003)
    tip = max(np.linalg.norm(s.mesh.vertices, axis=1).max() for s in quadcopter()[3:])
    assert 2 * tip == pytest.approx(10.8 * 0.0254, abs=0.001)


def test_quadcopter_blades_widen_the_doppler():
    wf = rb.CWDoppler(fc=24e9, sample_rate=20e3, n_samples=256)

    def spread(parts):
        x = rb.simulate_frame(wf, [], effects=[Shapes(parts, snr_db=0, bounces=1, rays_across=60)], noise=False).ravel()
        s = abs(np.fft.fft(x * np.hanning(256))) ** 2
        f = abs(np.fft.fftfreq(256, 1 / 20e3))
        return db(s[(f > 500) & (f < 8000)].mean() / s[f < 100].max())

    drone = quadcopter(position=(0, 8, 4))
    assert spread(drone) > spread(drone[:3]) + 10


def test_thin_sheet():
    """A plastic sheet echoes by its thickness, and what stands behind it is still seen."""
    f, eps = 24e9, 2.6
    lam, metal = C / f, rcs(plate(0.1, 0.1), f)
    g = (math.sqrt(eps) - 1) / (math.sqrt(eps) + 1)
    for d in (0.001, lam / 4 / math.sqrt(eps), lam / 2 / math.sqrt(eps)):
        x = np.exp(-4j * np.pi * d / lam * math.sqrt(eps))
        want = abs(g * (1 - x) / (1 - g * g * x)) ** 2
        assert rcs(Shape(plate(0.1, 0.1), permittivity=eps, thickness=d), f) / metal == pytest.approx(want, abs=1e-6)
    wf = fmcw()
    k = int(np.argmin(abs(wf.range_axis() - 20)))
    behind = []
    for front in ([], [Shape(plate(0.5, 0.5), (0, 10, 0), yaw_deg=30, permittivity=eps, thickness=0.003)]):
        raw = rb.simulate_frame(wf, [], hardware=HW, effects=[Shapes([Shape(corner(0.1), (0, 20, 0)), *front])], noise=False)
        behind.append(np.sum(abs(wf.range_compress(raw)[..., k]) ** 2))
    assert db(behind[1] / behind[0]) == pytest.approx(0, abs=0.1)
    with pytest.raises(ValueError, match="permittivity"):
        Shape(plate(1, 1), thickness=0.01)


@pytest.mark.skipif("numba" not in accel.available_backends(), reason="takes minutes without Numba")
def test_car_echo_against_measured_crossover():
    """A 2022 Nissan Rogue, measured at 76-77 GHz from 30 m (US DOT report dot_79093, Fig. 16, read off the plot,
    mean of two radars, dBsm). Ours has another crossover's dimensions, so sectors only have to be close.

    The full run (every half degree, three radar heights) gave a power mean of 10.2 against 11.5 dBsm, with 7 of
    these 9 sectors within 6 dB. This is a thinned-out repeat."""
    sectors = [
        (0, 3, 10),
        (10, 30, 7.5),
        (30, 60, 5.5),
        (60, 80, 7),
        (87, 93, 22.5),
        (100, 120, 8.5),
        (120, 150, 6),
        (150, 170, 4.5),
        (177, 180, 13),
    ]
    wf = rb.CWDoppler(fc=76.5e9, sample_rate=1e3, n_samples=4)
    ours = []
    for lo, hi, _ in sectors:
        s = []
        for a in np.linspace(lo, hi, 5):
            scene = Shapes(car((0, 30, -0.43), yaw_deg=a), snr_db=0, rays_across=100)
            with accel.use_backend("numba"):
                x = rb.simulate_frame(wf, [], effects=[scene], noise=False)
            s.append(np.mean(abs(x) ** 2))
        ours.append(db(np.mean(s)))
    gap = np.array(ours) - [m for *_, m in sectors]
    assert np.sum(abs(gap) < 8) >= 6, np.round(gap, 1)
    assert abs(np.mean(gap)) < 5 and np.argmax(ours) == 4


# --------------------------------------------------------------------------- faults found by an outside check
def test_slanted_plate_has_only_its_two_edges():
    """Its inside is silent: every bit cancels against its neighbours, at every frequency of the sweep and every element."""
    wf = rb.FMCW(24e9, 1e9, 20e-6, 6.4e6, 128, 1, n_rx=6, rx_spacing=0.03)
    x = rb.simulate_frame(
        wf, [], hardware=HW, effects=[Shapes(Shape(plate(1, 1), (0, 5, 0), yaw_deg=20), bounces=1, edges=False)], noise=False
    )
    q = (np.arange(500) + 0.5) / 500 - 0.5
    u, z = np.meshgrid(q, q)
    a = math.radians(20)
    px, py = u * math.cos(a), 5 + u * math.sin(a)
    r = np.sqrt(px**2 + py**2 + z**2)
    facing = (py * math.cos(a) - px * math.sin(a)) / r
    f = wf.fc + wf.slope * wf.fast_time()
    ref = np.empty((6, 128), complex)
    for n, h in enumerate(wf.positions[:, 0]):
        path = 2 * r - h * px / r
        ref[n] = [np.sum(facing / r**2 * np.exp(2j * np.pi * g / C * path)) for g in f]
    ref *= math.sqrt(4 * np.pi) / wf.wavelength / 500**2 * np.sqrt(rb.budget.per_sample_snr(wf, HW, 1.0, 1.0))
    x, ref = x[:, 0], ref * np.exp(1j * np.angle(np.vdot(ref, x[:, 0])))
    assert np.linalg.norm(x - ref) < 0.1 * np.linalg.norm(ref)
    prof = abs(wf.range_compress(x[:1], "hann", 2048))[0]
    ax = wf.range_axis(2048)
    peaks = [ax[i] for i in range(1, 2047) if prof[i - 1] < prof[i] >= prof[i + 1] and prof[i] > 0.2 * prof.max()]
    np.testing.assert_allclose(peaks, [4.85, 5.18], atol=0.05)


def test_scan_weights_spinning_scenes_and_platform_is_refused():
    from radarbench.platform import Platform
    from radarbench.scanning import Scan

    wf = fmcw(n_rx=1)
    scene = Shapes([Shape(plate(0.3, 0.3), (0, 10, 0)), Shape(plate(0.2, 0.02), (1, 10, 0), spin_rpm=3000)], bounces=1)
    away = rb.simulate_frame(
        wf, [], hardware=HW, effects=[scene], noise=False, t0=0.5, scan=Scan.rotating(rpm=30, beamwidth_deg=5)
    )
    assert np.sum(abs(away) ** 2) < 1e-6 * np.sum(abs(rb.simulate_frame(wf, [], hardware=HW, effects=[scene], noise=False)) ** 2)
    with pytest.raises(ValueError, match="relative to the radar"):
        rb.simulate_frame(wf, [], hardware=HW, effects=[scene], platform=Platform.constant_velocity((0, 0, 0), (0, 10, 0)))


def test_edited_mesh_is_noticed():
    m = plate(1, 1)
    scene = Shapes(Shape(m, (0, 10, 0)), snr_db=0, bounces=1)
    power = lambda s: np.sum(abs(rb.simulate_frame(fmcw(n_rx=1, n_chirps=2), [], effects=[s], noise=False)) ** 2)  # noqa: E731
    before = power(scene)
    m.vertices[:] = m.moved(yaw_deg=10).vertices
    fresh = power(Shapes(Shape(Mesh(m.vertices, m.faces), (0, 10, 0)), snr_db=0, bounces=1))
    assert power(scene) == pytest.approx(fresh) and fresh < 0.01 * before


def test_underside_seen_in_the_ground():
    """A plate below the radar that faces only the radar's mirror image, 2.5 m under it."""
    p = Shape(plate(0.1, 0.1), (0, 1.0, -0.5), pitch_deg=math.degrees(math.atan2(2.5, 1.0)))
    wf = rb.CWDoppler(fc=C / 0.02, sample_rate=1e3, n_samples=4)
    scene = Shapes(p, bounces=1, ground=Ground(-1.5, None), edges=False)
    x = rb.simulate_frame(wf, [], hardware=HW, effects=[scene], noise=False)
    far = math.hypot(1.0, 2.5)
    want = rb.budget.per_sample_snr(wf, HW, 4 * math.pi * 0.1**4 / 0.02**2, far)
    assert db(np.mean(abs(x) ** 2) / want) == pytest.approx(0, abs=0.5)


def test_crossing_object_bends_its_phase():
    wf = rb.FMCW(77e9, 300e6, 20e-6, 10e6, 200, 1024)
    x0 = -30 * wf.dwell_time / 2
    ours = rb.simulate_frame(
        wf, [], effects=[Shapes(Shape(sphere(0.01, 1e-5), (x0, 30, 0), (30, 0, 0)), snr_db=0, bounces=1)], noise=False
    )
    point = rb.simulate_frame(wf, [rb.CartesianTarget(x0, 29.99, 30, 0, snr_db=0)], noise=False)
    assert abs(np.vdot(ours, point)) / np.linalg.norm(ours) / np.linalg.norm(point) > 0.99


def test_bounce_limit_does_not_count_the_ground():
    def power(b, g):
        wf = rb.CWDoppler(fc=15e9, sample_rate=1e3, n_samples=4)
        s = Shapes(Shape(corner(0.2), (0, 8, 0)), snr_db=0, bounces=b, ground=g)
        return np.mean(abs(rb.simulate_frame(wf, [], effects=[s], noise=False)) ** 2)

    air = Ground(-50.0, 1.0)  # a ground that reflects nothing
    assert power(2, air) == pytest.approx(power(2, None), rel=0.05)
    assert power(3, None) > 100 * power(2, None)


def test_warnings_beyond_what_the_radar_can_measure():
    wf = fmcw(n_rx=1, n_chirps=4)
    for shape in (
        Shape(plate(0.1, 0.1), (0, wf.max_range + 10, 0)),
        Shape(plate(0.1, 0.1), (0, 10, 0), (0, wf.max_velocity + 5, 0)),
    ):
        with pytest.warns(UserWarning, match="will appear"):
            rb.simulate_frame(wf, [], effects=[Shapes(shape, snr_db=0, bounces=1)])


# --------------------------------------------------------------------------- engines, files, errors
@pytest.mark.skipif("numba" not in accel.available_backends(), reason="Numba not installed")
def test_both_engines_agree():
    shapes = [*car((1, 15, -0.5), yaw_deg=20, detail=0.2), Shape(corner(0.2), (-1, 12, 0))]
    scene = Shapes(shapes, ground=Ground(-0.5), rays_across=60)
    out = []
    for b in ("numpy", "numba"):
        with accel.use_backend(b):
            out.append(rb.simulate_frame(fmcw(), [], hardware=HW, effects=[scene], noise=False))
    assert np.linalg.norm(out[0] - out[1]) < 1e-3 * np.linalg.norm(out[0])


def test_load_mesh(tmp_path, monkeypatch):
    b = box(1.0, 2.0, 0.5)
    t = b.vertices[b.faces]
    (tmp_path / "a.stl").write_bytes(
        b"x" * 80 + struct.pack("<I", len(t)) + b"".join(struct.pack("<12fH", 0, 0, 0, *q.ravel(), 0) for q in t)
    )
    points = ["".join("vertex %r %r %r\n" % tuple(map(float, v)) for v in q) for q in t]
    text = "solid a\n" + "".join(f"facet normal 0 0 0\nouter loop\n{q}endloop\nendfacet\n" for q in points)
    (tmp_path / "b.stl").write_text(text + "endsolid a\n")
    (tmp_path / "c.obj").write_text(
        "".join("v %r %r %r\n" % tuple(map(float, v)) for v in b.vertices) + "f 1/1 2/2 4/4 3/3\nf -4 -2 -1 -3\n"
    )
    for name in ("a.stl", "b.stl"):
        np.testing.assert_allclose(load_mesh(tmp_path / name, scale=2).size, (2.0, 4.0, 1.0), rtol=1e-6)
    assert len(load_mesh(tmp_path / "c.obj").faces) == 4
    (tmp_path / "d.ply").write_text("")
    monkeypatch.setitem(sys.modules, "trimesh", None)
    with pytest.raises(ValueError, match="pip install trimesh"):
        load_mesh(tmp_path / "d.ply")


def test_clear_errors():
    with pytest.raises(ValueError, match="does not exist"):
        Mesh([(0, 0, 0)], [(0, 0, 1)])
    with pytest.raises(ValueError, match="reaches the radar"):
        rb.simulate_frame(fmcw(), [], effects=[Shapes(Shape(box(1, 1, 1)), snr_db=0)])
    with pytest.raises(ValueError, match="hardware"):
        rb.simulate_frame(fmcw(), [], effects=[Shapes(Shape(box(1, 1, 1), (0, 9, 0)))])
    with pytest.raises(ValueError, match="below the ground"):
        rb.simulate_frame(fmcw(), [], effects=[Shapes(Shape(box(1, 1, 1), (0, 9, 0)), snr_db=0, ground=Ground(-0.2))])
    with pytest.raises(ValueError, match="polarization"):
        rcs(plate(1, 1), 1e10, polarization="x")


# --------------------------------------------------------------------------- measured real objects
def _echo(shapes, lam, polarization="v", **k):
    from radarbench.shapes3d import _trace

    h = _trace(shapes, 0.0, lam, 3, 120, polarization, **k)
    return abs(np.sum(h.amplitude / h.range**2 * np.exp(-4j * np.pi * h.range / lam))) ** 2


def test_measured_corner_reflector():
    """A metal corner with 4.3 cm legs turned in front of a 76.5 GHz radar, 3.6 m away (Advances in Radio Science 17,
    2019, p. 197, Fig. 4, CC BY 4.0, read off the plot, dB relative to straight on)."""
    az = [-30, -20, -10, 0, 10, 20, 30, 38, 39]
    measured = np.array([-10.0, -3.5, -0.7, 0.0, -0.5, -3.0, -8.9, -7.1, -7.8])
    ours = db([_echo([Shape(corner(0.043), (0, 3.6, 0), yaw_deg=a)], C / 76.5e9) for a in az])
    gap = ours - ours[3] - measured
    assert np.sqrt(np.mean(gap[:7] ** 2)) < 1.0 and np.max(abs(gap)) < 3.0, np.round(gap, 1)


def test_measured_ball_heard_from_the_side():
    """A 30 cm metal ball at 6 GHz with the listener moved round it (arXiv 2407.13749, Fig. 10), dBsm."""
    angle = [15.0, 30.0, 60.0, 90.0]
    turns = [sphere(0.15, 2.5e-4).moved(yaw_deg=37.0 * k, pitch_deg=61.0 * k) for k in range(5)]
    for pol, measured in (("v", [-10.6, -10.5, -10.6, -10.7]), ("h", [-11.0, -10.9, -10.8, -11.6])):
        ours = db(np.mean([rcs(b, 6e9, 0.0, listener_azimuth_deg=angle, polarization=pol, bounces=1) for b in turns], 0))
        np.testing.assert_allclose(ours, measured, atol=2.0)


def test_measured_dihedral_crossed_polarisation():
    """A 140 x 200 mm dihedral at 77 GHz and 3.6 m, sent at +45 and heard at -45 degrees (doi 10.1017/S1759078725102468,
    CC BY). Its lobes, at yaw angles corrected for the 0.6 degree offset the authors report, dB below the strongest."""
    lam, d = C / 77e9, dihedral(0.14 / math.sqrt(2), 0.2)
    turned = lambda roll, yaw: _echo([Shape(d.moved(roll_deg=roll), (0, 3.6, 0), yaw_deg=yaw)], lam, ("+45", "-45"))  # noqa: E731
    flat = db([turned(0, y) for y in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)])
    assert np.ptp(flat) < 1.5
    peak = max(turned(90, y) for y in np.arange(0, 1.2, 0.1))
    for yaw, measured in ((1.9, -10.6), (2.4, -14.2), (4.1, -21.0)):
        ours = db(max(turned(90, y) for y in np.arange(yaw - 0.25, yaw + 0.3, 0.05)) / peak)
        assert ours == pytest.approx(measured, abs=4.0)


def test_corner_over_a_road_seems_twice_as_high():
    """Measured with cars' radars at 10-50 m (arXiv 2312.11148): a corner reflector sends each wave back the way it came, so
    the mixed path (out straight, back by the road) is missing and the echo fades twice as fast as its height suggests."""
    lam, hr, ht = C / 76.5e9, 1.3, 1.0
    u = np.linspace(1 / 50, 1 / 25, 500)  # the extra path is 2 hr ht / distance
    shape = lambda d: [Shape(corner(0.205), (0, d, ht - hr), rays_across=40)]  # noqa: E731
    p = db([_echo(shape(1 / q), lam, ground=Ground(-hr, 8.6 - 0.2j)) / q**4 for q in u])
    s = abs(np.fft.rfft((p - np.polyval(np.polyfit(u, p, 2), u)) * np.hanning(500), 8192))
    height = np.fft.rfftfreq(8192, u[1] - u[0]) * lam / (2 * hr)
    seen = height[np.argmax(s * (height > 0.3))]
    assert seen == pytest.approx(2 * ht, rel=0.15)


# --------------------------------------------------------------------------- shortcuts that must not change answers
def test_only_shapes_without_second_bounces_skip_them():
    from radarbench.shapes3d import _convex

    assert _convex(plate(1, 1)) and _convex(box(0.1, 0.2, 0.3))
    assert not any(_convex(m) for m in (corner(0.1), dihedral(0.1, 0.1), box(1, 1, 1) + box(1, 1, 1).moved((3, 0, 0))))


def test_fewer_rays_suffice_for_a_few_flat_faces():
    angle = np.arange(-30, 31, 7.5)
    few, many = (rcs(corner(0.1), 77e9, angle, rays_across=n) for n in (None, 400))
    assert np.sqrt(np.mean(db(few / many) ** 2)) < 0.2


def test_engines_agree_on_shadows():
    from radarbench.accel import _numpy
    from radarbench.shapes3d import _Surfaces

    numba = pytest.importorskip("radarbench.accel._numba")
    s = _Surfaces(car((0, 20, -0.5)), 0.0)
    d = np.random.default_rng(0).normal(size=(3000, 3)) * (0.12, 0.02, 0.04) + (0, 1, 0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    rays = (s.corner, s.low, s.high, s.GROUP, np.zeros_like(d), d, np.full(len(d), 19.8))
    a, b = _numpy.any_hit(*rays), numba.any_hit(*rays)
    assert 0.05 < a.mean() < 0.95
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, numba.first_hit(*rays)[1] >= 0)


def test_shapes_whose_insides_or_gaps_waves_can_reach_are_not_convex():
    from radarbench.shapes3d import _convex

    loose = lambda m: Mesh(m.vertices[m.faces].reshape(-1, 3), np.arange(3 * len(m.faces)).reshape(-1, 3))  # noqa: E731
    twice = lambda m: Mesh(m.vertices, np.concatenate([m.faces, m.faces[:, ::-1]]))  # noqa: E731
    sheet = box(0.1, 0, 0.1)
    bent = sheet.moved((-0.05, 0, 0)).moved(yaw_deg=45) + sheet.moved((0.05, 0, 0)).moved(yaw_deg=-45)
    slit = twice(plate(1, 1)) + twice(plate(1, 1)).moved((0, 0.3, 0))
    for m in (corner(0.1), dihedral(0.1, 0.1), bent, slit):
        assert not any(_convex(q) for q in (m, loose(m), twice(m), loose(twice(m))))
    assert _convex(loose(box(1, 2, 3)))


def test_long_thin_shapes_get_enough_rays():
    iron = dihedral(0.05, 1.0)
    assert db(rcs(iron, 10e9, 0.0) / rcs(iron, 10e9, 0.0, rays_across=900)) == pytest.approx(0, abs=0.3)


@pytest.mark.parametrize("n_rx", [1, 2, 4, 16])
def test_turning_beam_weighs_shapes_like_points(n_rx):
    """A small ball and a point target in the same place must gain and lose the same from a 5 degree beam."""
    from radarbench.scanning import Scan

    wf = rb.FMCW(77e9, 300e6, 20e-6, 10e6, 200, 64, n_rx=n_rx)
    scan, power = Scan.rotating(rpm=30, beamwidth_deg=5), lambda x: np.mean(abs(x) ** 2)
    hw = rb.RadarHardware(1, 10, 10, 10)
    for az in (5, 23, 80, 120):
        t0 = az / 180 - wf.dwell_time / 2 + 0.004  # the beam points 0.7 degrees past it at mid-frame
        at = (10 * math.sin(math.radians(az)), 10 * math.cos(math.radians(az)), 0)
        ball = dict(targets=[], effects=[Shapes(Shape(sphere(0.03, 1e-3), at), bounces=1)])
        point = dict(targets=[rb.Target(10.0, 0.0, az)])
        gain = [
            power(rb.simulate_frame(wf, hardware=hw, noise=False, t0=t0, scan=scan, **k))
            / power(rb.simulate_frame(wf, hardware=hw, noise=False, t0=t0, **k))
            for k in (ball, point)
        ]
        assert db(gain[0] / gain[1]) == pytest.approx(0, abs=0.1), az


def test_faces_listed_twice_count_once():
    b = box(0.1, 0.2, 0.3)
    both = Mesh(b.vertices, np.concatenate([b.faces, b.faces[:, ::-1]]))
    np.testing.assert_allclose(rcs(both, 24e9, [0.0, 3.0]), rcs(b, 24e9, [0.0, 3.0]), rtol=1e-3)


def test_small_parts_far_apart_in_one_mesh():
    """Two corner reflectors 5 m apart echo the same as one mesh or as two shapes."""
    left, right = corner(0.1).moved((-2.5, 0, 0)), corner(0.1).moved((2.5, 0, 0))
    for az in (0.0, 0.2, 3.0):
        one = rcs(left + right, 10e9, az, 25.0)
        two = rcs([Shape(corner(0.1), (-2.5, 9, 0)), Shape(corner(0.1), (2.5, 9, 0))], 10e9, az, 25.0, rays_across=300)
        alone = rcs(corner(0.1), 10e9, az, 25.0)
        assert abs(math.sqrt(one) - math.sqrt(two)) < 0.05 * 2 * math.sqrt(alone)


def test_tiny_round_part_in_a_huge_model_keeps_its_faces():
    ball = sphere(0.001, 1e-6)
    both = ball + plate(1, 1).moved((2000, 0, 0))
    assert len(both._patches(1e9)) == len(ball.faces) + 2


def test_flat_box_seen_edge_on_beside_another_shape():
    scene = [Shape(box(1, 1, 0), (0, 9, 0)), Shape(corner(0.1), (0, 9, 1))]
    assert np.isfinite(rcs(scene, 10e9, [0.0, 5.0])).all()
