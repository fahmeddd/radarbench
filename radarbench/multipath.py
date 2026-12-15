"""Surface multipath: the two-ray model with a reflecting ground or sea.

First principles
----------------
A radar sitting above a flat surface reaches a target by two routes: straight
there (the *direct* path), or by bouncing off the surface on the way (the
*reflected* path). A smooth surface acts like a mirror, so the reflected path looks
exactly like a straight line to an *image* of the target: a copy of the target at
the same distance *below* the surface as the real one is above it. Seen from the
radar, that image sits at a negative elevation angle.

The echo makes the trip twice (out and back), and each leg can take either route,
so four echoes arrive together:

==========  ===============  ===============  =========================  ==================
name        out (transmit)   back (receive)   path length                arrives from
==========  ===============  ===============  =========================  ==================
``dd``      direct           direct           ``2 R_d``                  target (+elevation)
``dr``      direct           reflected        ``R_d + R_r``              image  (-elevation)
``rd``      reflected        direct           ``R_d + R_r``              target (+elevation)
``rr``      reflected        reflected        ``2 R_r``                  image  (-elevation)
==========  ===============  ===============  =========================  ==================

Every bounce multiplies the wave by the surface's *effective reflection
coefficient*

    Gamma_eff = Gamma(psi, polarisation) * rho_s(psi) * D(psi)

* ``Gamma`` is the Fresnel reflection coefficient of a smooth surface at grazing
  angle ``psi`` (angle between the ray and the surface), set by the surface's
  complex relative permittivity ``eps`` (Fresnel equations, see :func:`fresnel`).
* ``rho_s`` (0..1) is the *roughness factor*: a rough surface scatters part of the
  wave in other directions, so less of it is mirrored (Ament, or Miller-Brown, see
  :func:`roughness_factor`).
* ``D`` (0..1) is the *divergence factor*: a curved Earth is a convex mirror, which
  spreads the reflected beam (see :func:`divergence_factor`). It is 1 for a flat Earth.

When the paths are too close in length to be told apart (the usual case), the four
echoes add in one range cell. The voltage that reaches the target compared with
free space is the *pattern propagation factor*

    F = | 1 + Gamma_eff * exp(-j 2 pi dR / lambda) |,     dR = R_r - R_d,

and because the trip is made twice the received power is ``F**4`` times the
free-space value. For a flat Earth at small grazing angles, ``dR = 2 h_r h_t / d``
(radar height ``h_r``, target height ``h_t``, ground distance ``d``) and
``Gamma ~ -1``, so

    F = 2 |sin(2 pi h_r h_t / (lambda d))|,

which is zero (a *null*: the target fades away) at the ranges
``d_n = 2 h_r h_t / (n lambda)`` and 2 (a *peak*: 16 times, i.e. +12 dB, the
free-space power) at ``d = 4 h_r h_t / ((2n + 1) lambda)``.

References (see docs/references.md): Fresnel equations and two-ray lobing:
Skolnik, *Introduction to Radar Systems*, 3rd ed., sec. 8.2; Blake, *Radar
Range-Performance Analysis*, ch. 6 (also the spherical-Earth reflection geometry
and divergence factor); Beckmann & Spizzichino, *The Scattering of
Electromagnetic Waves from Rough Surfaces* (1963). Roughness: Ament (1953),
Miller, Brown & Vegh (1984). Permittivity: ITU-R P.2040 (ground, concrete),
Klein & Swift (1977) Debye model (sea water). Low-angle elevation errors:
Barton, *Radar System Analysis and Modeling*, sec. on multipath error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .waveforms.base import C

EARTH_RADIUS = 6_371_000.0  # mean Earth radius, m
EPS0 = 8.854_187_8128e-12  # vacuum permittivity, F/m

# ---------------------------------------------------------------------------
# Surface materials: complex relative permittivity eps = eps' - j eps''
# ---------------------------------------------------------------------------

# ITU-R P.2040 (Table 3): eps' = a * f**b and conductivity sigma = c * f**d S/m,
# f in GHz. Ground entries are given for 1-10 GHz; concrete for 1-100 GHz.
ITU_P2040 = {
    "concrete": (5.24, 0.0, 0.0462, 0.7822, (1.0, 100.0)),
    "dry_ground": (3.0, 0.0, 0.00015, 2.52, (1.0, 10.0)),  # "very dry ground"
    "medium_ground": (15.0, -0.1, 0.035, 1.63, (1.0, 10.0)),  # "medium dry ground"
    "wet_ground": (30.0, -0.4, 0.15, 1.30, (1.0, 10.0)),
}

# Sea water, single-relaxation Debye model with Klein & Swift (1977) values for
# 20 C and salinity 35 psu: static permittivity, high-frequency permittivity,
# relaxation time and ionic conductivity.
SEA_DEBYE = {"eps_s": 72.0, "eps_inf": 4.9, "tau": 9.2e-12, "sigma": 4.8}
# Fresh (lake) water: same Debye model, almost no ionic conductivity.
FRESH_DEBYE = {"eps_s": 80.1, "eps_inf": 4.9, "tau": 9.4e-12, "sigma": 0.01}

MATERIALS = ("sea", "fresh_water", "wet_ground", "medium_ground", "dry_ground", "concrete")


def _debye(fc: float, p: dict) -> complex:
    w = 2 * math.pi * fc
    return complex(p["eps_inf"] + (p["eps_s"] - p["eps_inf"]) / (1 + 1j * w * p["tau"])) \
        - 1j * p["sigma"] / (w * EPS0)


def permittivity(material: str, fc: float) -> complex:
    """Complex relative permittivity ``eps' - j eps''`` of a surface at frequency ``fc`` (Hz).

    ``eps'`` sets how strongly the wave slows down in the material (and so how much
    reflects); ``eps''`` (from conductivity ``sigma``: ``eps'' = sigma / (2 pi f eps0)``)
    sets how much is absorbed. Materials: ``"sea"`` and ``"fresh_water"`` (Debye
    model, Klein & Swift 1977), ``"wet_ground"``, ``"medium_ground"``,
    ``"dry_ground"`` and ``"concrete"`` (ITU-R P.2040). Outside a material's stated
    frequency range the value is extrapolated: pass your own ``eps`` to
    :class:`Surface` if you have a measurement.
    """
    if material == "sea":
        return _debye(fc, SEA_DEBYE)
    if material == "fresh_water":
        return _debye(fc, FRESH_DEBYE)
    if material not in ITU_P2040:
        raise ValueError(f"unknown material {material!r}; choose one of {MATERIALS} or pass eps=")
    a, b, c, d, _ = ITU_P2040[material]
    f = fc / 1e9
    sigma = c * f ** d
    return complex(a * f ** b, -sigma / (2 * math.pi * fc * EPS0))


# ---------------------------------------------------------------------------
# Reflection physics
# ---------------------------------------------------------------------------


def fresnel(psi, eps: complex, polarization: str = "H"):
    """Fresnel reflection coefficient of a smooth, flat surface.

    ``psi`` is the grazing angle in radians (0 = skimming the surface), ``eps`` the
    complex relative permittivity, ``polarization`` ``"H"`` (electric field parallel
    to the surface) or ``"V"`` (in the plane of incidence)::

        Gamma_H = (sin psi - sqrt(eps - cos^2 psi)) / (sin psi + sqrt(eps - cos^2 psi))
        Gamma_V = (eps sin psi - sqrt(eps - cos^2 psi)) / (eps sin psi + sqrt(eps - cos^2 psi))

    Both tend to -1 as ``psi -> 0``: at grazing incidence any surface is a perfect
    mirror that flips the wave's sign. ``|Gamma_V|`` dips to a minimum at the
    Brewster angle (``sin psi_B = 1/sqrt(eps + 1)`` for a loss-free surface).
    """
    psi = np.asarray(psi, dtype=float)
    s = np.sin(psi)
    root = np.sqrt(eps - np.cos(psi) ** 2 + 0j)
    pol = polarization.upper()
    if pol == "H":
        return (s - root) / (s + root)
    if pol == "V":
        return (eps * s - root) / (eps * s + root)
    raise ValueError("polarization must be 'H' or 'V'")


def brewster_angle(eps: complex) -> float:
    """Grazing angle (rad) where ``|Gamma_V|`` is smallest.

    For a loss-free surface this is ``asin(1/sqrt(eps' + 1))``; for a lossy one (sea
    water) the dip is shallower and found here numerically ("pseudo-Brewster" angle).
    """
    psi = np.linspace(1e-4, math.pi / 2, 200_001)
    return float(psi[np.argmin(np.abs(fresnel(psi, eps, "V")))])


def roughness_factor(psi, rms_height: float, wavelength: float, model: str = "ament"):
    """Fraction (0..1) of the mirror-like (specular) reflection a rough surface keeps.

    The *Rayleigh roughness parameter* ``g = 2 pi sigma_h sin(psi) / lambda`` (radians)
    is the typical phase scatter that random surface heights (RMS ``sigma_h``) add to
    the reflected wave. Waves with scattered phases partly cancel, so:

    * ``"ament"``:  ``rho_s = exp(-2 g^2)``  (Gaussian heights; Ament 1953);
    * ``"miller_brown"``: ``rho_s = exp(-2 g^2) I0(2 g^2)``  (sinusoidal sea waves;
      Miller, Brown & Vegh 1984), which keeps more reflection at large ``g``.
    """
    psi = np.asarray(psi, dtype=float)
    g2 = (2 * math.pi * rms_height * np.sin(psi) / wavelength) ** 2
    if model == "ament":
        return np.exp(-2 * g2)
    if model == "miller_brown":
        return _i0e(2 * g2)
    raise ValueError("model must be 'ament' or 'miller_brown'")


def divergence_factor(d1, d2, psi, earth_radius: float = 4 / 3 * EARTH_RADIUS):
    """Divergence factor of a spherical Earth (Blake, ch. 6).

        D = [1 + 2 d1 d2 / (a_e d sin(psi))]^(-1/2),   d = d1 + d2

    ``d1``/``d2`` are the ground distances from the radar/target to the reflection
    point and ``a_e`` the effective Earth radius (4/3 of the real one models normal
    atmospheric bending). A convex mirror spreads the reflected beam, so ``D < 1``.
    """
    d1, d2, psi = (np.asarray(v, dtype=float) for v in (d1, d2, psi))
    return 1 / np.sqrt(1 + 2 * d1 * d2 / (earth_radius * (d1 + d2) * np.maximum(np.sin(psi), 1e-12)))


def _i0e(x):
    """Exponentially scaled Bessel function ``exp(-x) I0(x)`` for ``x >= 0``, always finite.

    ``I0(x)`` alone overflows near ``x = 700`` (and ``inf * 0`` would give NaN), so the
    scaled form is computed directly: SciPy's ``i0e`` when it is installed, otherwise
    the polynomial approximations of Abramowitz & Stegun 9.8.1 (``x <= 3.75``) and
    9.8.2 (``x > 3.75``), accurate to about 2e-7.
    """
    x = np.asarray(x, dtype=float)
    try:
        from scipy.special import i0e
        return i0e(x)
    except ImportError:  # pragma: no cover - exercised when SciPy is absent
        pass
    out = np.empty_like(x)
    small = x <= 3.75
    t2 = (x[small] / 3.75) ** 2
    out[small] = np.exp(-x[small]) * np.polyval(
        [0.0045813, 0.0360768, 0.2659732, 1.2067492, 3.0899424, 3.5156229, 1.0], t2)
    xl = x[~small]
    u = 3.75 / xl
    out[~small] = np.polyval([0.00392377, -0.01647633, 0.02635537, -0.02057706, 0.00916281,
                              -0.00157565, 0.00225319, 0.01328592, 0.39894228], u) / np.sqrt(xl)
    return out


@dataclass
class Surface:
    """A reflecting surface.

    ``material`` is one of :data:`MATERIALS` (or give ``eps`` directly);
    ``rms_height`` is the RMS height of the surface roughness, m (0 = mirror
    smooth; a calm sea is ~0.03 m, sea state 3 ~0.3 m); ``roughness_model`` is
    ``"ament"`` or ``"miller_brown"``.
    """

    material: str = "sea"
    rms_height: float = 0.0
    eps: complex | None = None
    roughness_model: str = "ament"

    def permittivity(self, fc: float) -> complex:
        return complex(self.eps) if self.eps is not None else permittivity(self.material, fc)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@dataclass
class RayGeometry:
    """Direct and surface-reflected paths between the radar and one point.

    Lengths in m, angles in rad. ``el_direct`` is the elevation of the target seen
    from the radar; ``el_reflected`` the (negative) elevation the reflected ray
    arrives from; ``psi`` the grazing angle at the reflection point; ``d1``/``d2``
    the ground distances radar->reflection point->target; ``divergence`` is ``D``.
    """

    r_direct: float
    r_reflected: float
    el_direct: float
    el_reflected: float
    psi: float
    d1: float
    d2: float
    divergence: float

    @property
    def path_difference(self) -> float:
        return self.r_reflected - self.r_direct


def two_ray_geometry(radar_height: float, xyz, earth: str = "flat",
                     k_factor: float = 4 / 3) -> RayGeometry:
    """Direct and reflected path for a point at ``xyz`` (m, radar frame, z up from the radar).

    ``earth="flat"``: the image is the target mirrored in the plane ``z = -radar_height``,
    so ``R_r = sqrt(d^2 + (h_r + h_t)^2)`` exactly. ``earth="spherical"``: the
    reflection point on an Earth of effective radius ``k_factor * 6371 km`` is found
    from the equal-grazing-angle condition (Blake, ch. 6); heights are re-measured above the tangent plane at
    that point, ``R_r - R_d = 2 h1' h2' / d``, and the divergence factor is applied.
    """
    x, y, z = (float(v) for v in xyz)
    rho = math.hypot(x, y)  # horizontal distance in the radar's frame
    r_d = math.sqrt(rho * rho + z * z)
    el_d = math.atan2(z, rho)
    h1 = float(radar_height)
    if earth == "flat":
        h2 = h1 + z
        if h2 <= 0:
            raise ValueError("target is at or below the surface")
        r_r = math.sqrt(rho * rho + (h1 + h2) ** 2)
        psi = math.atan2(h1 + h2, rho)
        d1 = rho * h1 / (h1 + h2)
        return RayGeometry(r_d, r_r, el_d, -psi, psi, d1, rho - d1, 1.0)
    if earth != "spherical":
        raise ValueError("earth must be 'flat' or 'spherical'")
    ae = k_factor * EARTH_RADIUS
    # target height above the sphere and ground (arc) distance
    zc = ae + h1 + z
    h2 = math.hypot(zc, rho) - ae
    if h2 <= 0:
        raise ValueError("target is at or below the surface")
    d = ae * math.atan2(rho, zc)
    # Reflection point: the ray must leave the surface at the same grazing angle on
    # both sides (law of reflection). Measured from the tangent plane at distance d1,
    # psi1 = h1/d1 - d1/(2 a_e) and psi2 = h2/d2 - d2/(2 a_e) (Blake, ch. 6; the same
    # condition gives Blake's cubic). psi1 - psi2 falls monotonically with d1: bisect.
    lo, hi = 1e-9 * d, d * (1 - 1e-9)
    for _ in range(200):
        d1 = (lo + hi) / 2
        f = (h1 / d1 - d1 / (2 * ae)) - (h2 / (d - d1) - (d - d1) / (2 * ae))
        lo, hi = (d1, hi) if f > 0 else (lo, d1)
    d2 = d - d1
    h1p = h1 - d1 * d1 / (2 * ae)
    h2p = h2 - d2 * d2 / (2 * ae)
    if h1p <= 0 or h2p <= 0:
        raise ValueError("target is beyond the radar horizon (no reflection point is visible)")
    psi = math.atan2(h1p, d1) if d1 > 0 else math.pi / 2
    r_r = r_d + 2 * h1p * h2p / d
    el_r = -(psi + d1 / ae)
    return RayGeometry(r_d, r_r, el_d, el_r, psi, d1, d2, float(divergence_factor(d1, d2, psi, ae)))


def reflection_coefficient(geom: RayGeometry, surface: Surface, fc: float,
                           polarization: str = "H") -> complex:
    """``Gamma_eff = Gamma * rho_s * D`` for this geometry (one bounce)."""
    lam = C / fc
    gamma = complex(fresnel(geom.psi, surface.permittivity(fc), polarization))
    rho = float(roughness_factor(geom.psi, surface.rms_height, lam, surface.roughness_model))
    return gamma * rho * geom.divergence


def propagation_factor(radar_height: float, target_height, ground_range, fc: float,
                       surface: Surface | None = None, polarization: str = "H",
                       earth: str = "flat", pattern: Callable | None = None):
    """One-way pattern propagation factor ``F`` (complex) for flat or spherical Earth.

    ``|F|**4`` is the two-way received power relative to free space. ``pattern`` is
    an optional one-way voltage beam pattern ``g(elevation_rad)``; ``F`` then uses
    ``g(el_reflected)/g(el_direct)``. Vectorised over ``target_height``/``ground_range``.
    """
    surface = surface or Surface()
    th, gr = np.broadcast_arrays(np.asarray(target_height, float), np.asarray(ground_range, float))
    out = np.empty(th.shape, dtype=complex)
    lam = C / fc
    for idx in np.ndindex(th.shape):
        xyz = _ground_to_xyz(radar_height, th[idx], gr[idx], earth)
        g = two_ray_geometry(radar_height, xyz, earth)
        ge = reflection_coefficient(g, surface, fc, polarization)
        if pattern is not None:
            ge *= pattern(g.el_reflected) / pattern(g.el_direct)
        out[idx] = 1 + ge * np.exp(-2j * np.pi * g.path_difference / lam)
    return out if out.ndim else complex(out)


def _ground_to_xyz(radar_height, target_height, ground_range, earth="flat", k_factor=4 / 3):
    if earth == "flat":
        return (0.0, float(ground_range), float(target_height) - radar_height)
    ae = k_factor * EARTH_RADIUS
    a = ground_range / ae
    r = ae + target_height
    return (0.0, r * math.sin(a), r * math.cos(a) - ae - radar_height)


def lobe_ranges(radar_height: float, target_height: float, wavelength: float, n_max: int = 10):
    """Flat-Earth ground ranges of the first ``n_max`` nulls and peaks (``Gamma = -1``).

    Nulls where ``2 h_r h_t / (lambda d) = n`` (the bounce is a whole number of
    wavelengths longer and the sign flip cancels the direct wave); peaks half-way,
    at ``2 h_r h_t / (lambda d) = n + 1/2``. Returned farthest first.
    """
    n = np.arange(1, n_max + 1)
    k = 2 * radar_height * target_height / wavelength
    return {"nulls": k / n, "peaks": k / (n - 0.5)}


def apparent_elevation_two_element(el_direct: float, el_image: float, gamma_eff: complex,
                                   path_difference: float, spacing: float, wavelength: float) -> float:
    """Elevation (rad) a two-element vertical phase interferometer reports under multipath.

    Element ``n`` (height ``n * spacing``) receives
    ``x_n = exp(j k n s sin el_d) + G exp(j k n s sin el_i)`` with
    ``G = Gamma_eff exp(-j k dR)``. The interferometer converts the phase of
    ``x_1 conj(x_0)`` back into an angle as if a single wave had arrived. When the
    target and its image are inside one beamwidth the two waves blend into one
    tilted wavefront, so the estimate swings between them (and outside them) as
    ``dR`` changes with range. Barton's multipath elevation error.
    """
    k = 2 * math.pi / wavelength
    g = gamma_eff * np.exp(-1j * k * path_difference)
    x0 = 1 + g
    x1 = np.exp(1j * k * spacing * math.sin(el_direct)) + g * np.exp(1j * k * spacing * math.sin(el_image))
    phase = float(np.angle(x1 * np.conj(x0)))
    return math.asin(max(-1.0, min(1.0, phase / (k * spacing))))


def apparent_elevation_bartlett(el_direct: float, el_image: float, gamma_eff: complex,
                                path_difference: float, positions_v, wavelength: float,
                                grid=None) -> float:
    """Noise-free elevation (rad) at which a conventional (Bartlett) beam peaks under multipath.

    ``positions_v`` are the vertical element positions (m). The array sees the
    sum of the target wave and the image wave weighted by
    ``Gamma_eff exp(-j k dR)``; this returns the peak of ``|a(el)^H x|^2`` searched on
    ``grid`` (rad, default +-0.3 rad) and refined.
    """
    k = 2 * math.pi / wavelength
    v = np.asarray(positions_v, float)
    g = gamma_eff * np.exp(-1j * k * path_difference)
    x = np.exp(1j * k * v * math.sin(el_direct)) + g * np.exp(1j * k * v * math.sin(el_image))
    grid = np.linspace(-0.3, 0.3, 6001) if grid is None else np.asarray(grid)
    a = np.exp(1j * k * np.outer(np.sin(grid), v))
    p = np.abs(a.conj() @ x) ** 2
    i = int(np.argmax(p))
    if 0 < i < len(grid) - 1:
        den = p[i - 1] - 2 * p[i] + p[i + 1]
        off = 0.5 * (p[i - 1] - p[i + 1]) / den if den != 0 else 0.0
        return float(grid[i] + off * (grid[1] - grid[0]))
    return float(grid[i])


# ---------------------------------------------------------------------------
# Target state helpers and the four echoes
# ---------------------------------------------------------------------------


def _height(radar_height, t: float) -> float:
    """Radar height: a number, or a :class:`radarbench.platform.Platform`'s antenna height at ``t``."""
    if hasattr(radar_height, "antenna_height"):
        return float(radar_height.antenna_height(t))
    return float(radar_height)


def _position(tgt, t: float) -> np.ndarray:
    """Position (m, radar frame: x right, y boresight, z up) of a Target or CartesianTarget."""
    if hasattr(tgt, "level_position"):  # a world target seen from a moving platform (level frame)
        return np.asarray(tgt.level_position(t), dtype=float)
    if hasattr(tgt, "vx"):  # CartesianTarget (with its optional acceleration)
        if hasattr(tgt, "_state"):
            return np.asarray(tgt._state(t)[0], dtype=float)
        return np.array([tgt.x + tgt.vx * t, tgt.y + tgt.vy * t, tgt.z + tgt.vz * t])
    s = tgt.at(t)
    az, el = math.radians(s.angle_deg), math.radians(s.elevation_deg)
    return s.range * np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])


@dataclass
class PathEcho:
    """One of the four echoes of a target.

    ``range``/``velocity`` are the *two-way equivalent* range and radial velocity
    (half the total path length and half its rate of change), which is where the
    echo appears on a range-Doppler map. ``rx_elevation_deg``/``tx_elevation_deg``
    are the directions the wave arrives from / was sent to. ``gain`` is the complex
    voltage factor relative to the direct-direct echo (reflection coefficients and
    the small change in spreading loss).
    """

    path: str
    range: float
    velocity: float
    angle_deg: float
    rx_elevation_deg: float
    tx_elevation_deg: float
    gain: complex
    acceleration: float = 0.0


def path_echoes(tgt, t: float, radar_height: float, surface: Surface, fc: float,
                polarization: str = "H", earth: str = "flat", pattern: Callable | None = None,
                dt: float = 1e-2) -> list[PathEcho]:
    """The four echoes (dd, dr, rd, rr) of ``tgt`` at time ``t``.

    Path rates (Doppler) and accelerations come from the geometry at ``t - dt``,
    ``t`` and ``t + dt`` (central differences), so they follow whatever motion the
    target has: climbing, crossing, accelerating. The phase from the extra path
    length is *not* in ``gain``: it comes out of the echo delay when the echo is
    simulated, exactly as for a real wave.
    """
    geo = [two_ray_geometry(_height(radar_height, t + k * dt), _position(tgt, t + k * dt), earth)
           for k in (-1, 0, 1)]
    g0 = geo[1]
    rd = np.array([g.r_direct for g in geo])
    rr = np.array([g.r_reflected for g in geo])
    rd_dot, rr_dot = (rd[2] - rd[0]) / (2 * dt), (rr[2] - rr[0]) / (2 * dt)
    rd_acc, rr_acc = (rd[2] - 2 * rd[1] + rd[0]) / dt ** 2, (rr[2] - 2 * rr[1] + rr[0]) / dt ** 2
    G = reflection_coefficient(g0, surface, fc, polarization)
    if pattern is not None:
        G *= pattern(g0.el_reflected) / pattern(g0.el_direct)
    spread = g0.r_direct / g0.r_reflected  # amplitude ~ 1/(R_tx R_rx)
    p = _position(tgt, t)
    az = math.degrees(math.atan2(p[0], p[1]))
    ed, er = math.degrees(g0.el_direct), math.degrees(g0.el_reflected)
    half, vhalf, ahalf = (rd[1] + rr[1]) / 2, (rd_dot + rr_dot) / 2, (rd_acc + rr_acc) / 2
    return [
        PathEcho("dd", rd[1], rd_dot, az, ed, ed, 1.0 + 0j, rd_acc),
        PathEcho("dr", half, vhalf, az, er, ed, G * spread, ahalf),
        PathEcho("rd", half, vhalf, az, ed, er, G * spread, ahalf),
        PathEcho("rr", rr[1], rr_dot, az, er, er, G * G * spread * spread, rr_acc),
    ]


@dataclass
class Multipath:
    """Two-ray surface multipath as a simulation effect.

    ``radar_height`` is the radar's height above the surface (m), or a
    :class:`radarbench.platform.Platform` (the height then follows the antenna, e.g. a
    heaving ship, and image directions are turned into the tilted antenna frame). Target heights
    follow from each target's elevation (a target at elevation 0 is at the radar's
    height). ``earth`` is ``"flat"`` or ``"spherical"`` (4/3 effective Earth radius,
    with the divergence factor). ``pattern`` is an optional one-way voltage beam
    pattern in elevation, ``g(el_rad)``. ``paths`` selects which of the four echoes
    are added (the direct-direct echo is the ordinary target and is never added
    twice).
    """

    radar_height: object
    surface: Surface = field(default_factory=Surface)
    polarization: str = "H"
    earth: str = "flat"
    pattern: Callable | None = None
    paths: Sequence[str] = ("dr", "rd", "rr")

    def scatterers(self, wf, t0, targets, hardware=None, rng=None):
        """Simulation hook (:class:`radarbench.simulate.Effect`): the image echoes of every target.

        Each target's direct echo is simulated as usual; this adds its ``dr``, ``rd``
        and ``rr`` echoes as :class:`~radarbench.simulate.Scatterers` at the middle of
        the dwell, with amplitude ``sqrt(SNR_direct) * gain``. A TDM-MIMO or PMCW
        radar applies each echo's arrival direction to its transmitters too; that is
        exact for ``dd``/``rr`` and for arrays whose transmitters share one height.
        """
        from .simulate import Scatterers, _snr_linear

        fc = _carrier(wf)
        t_mid = t0 + wf.dwell_time / 2
        cols = {k: [] for k in ("range", "velocity", "azimuth_deg", "elevation_deg", "amplitude", "acceleration")}
        for tgt in targets:
            amp0 = math.sqrt(_snr_linear(wf, tgt.at(t_mid), hardware))
            for e in self.echoes(tgt, t_mid, fc):
                if e.path == "dd" or e.path not in self.paths:
                    continue
                cols["range"].append(e.range)
                cols["velocity"].append(e.velocity)
                az, el = e.angle_deg, e.rx_elevation_deg
                if hasattr(self.radar_height, "level_to_antenna"):  # level frame -> tilted antenna
                    from .platform import az_el_from_direction, direction_from_az_el
                    az, el = (float(x) for x in az_el_from_direction(
                        self.radar_height.level_to_antenna(direction_from_az_el(az, el), t_mid)))
                cols["azimuth_deg"].append(az)
                cols["elevation_deg"].append(el)
                cols["amplitude"].append(amp0 * e.gain)
                cols["acceleration"].append(e.acceleration)
        if not cols["range"]:
            return None
        return Scatterers(**{k: np.asarray(v) for k, v in cols.items()})

    def echoes(self, tgt, t: float, fc: float) -> list[PathEcho]:
        """All four echoes of ``tgt`` at time ``t`` (see :func:`path_echoes`)."""
        return path_echoes(tgt, t, self.radar_height, self.surface, fc, self.polarization,
                           self.earth, self.pattern)

    def propagation_factor(self, tgt, t: float, fc: float) -> complex:
        """One-way ``F`` for this target now (``|F|**4`` = power vs free space)."""
        p = _position(tgt, t)
        g = two_ray_geometry(_height(self.radar_height, t), p, self.earth)
        G = reflection_coefficient(g, self.surface, fc, self.polarization)
        if self.pattern is not None:
            G *= self.pattern(g.el_reflected) / self.pattern(g.el_direct)
        return complex(1 + G * np.exp(-2j * np.pi * g.path_difference * fc / C))


def _carrier(wf) -> float:
    """Carrier frequency whose wavelength sets the echo phases (Hz)."""
    try:
        return C / wf.wavelength
    except AttributeError:
        return C / wf.base.wavelength
