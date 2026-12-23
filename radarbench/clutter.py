"""Clutter: echoes from the ground, the sea and rain, and how they fool a detector.

First principles
----------------
*Clutter* is every echo you did not want: the ground, the sea surface, trees,
buildings, rain. It is not noise. Noise is made inside the receiver and is the
same everywhere; clutter is real signal reflected by the world, so it obeys the
radar equation, is strongest close in, and comes and goes with the scene.

1. **How strong is a patch of ground?** A surface has no single radar cross
   section (RCS); a bigger patch reflects more. So surfaces are described by the
   *normalised* RCS ``sigma0`` (square metres of RCS per square metre of
   ground, usually quoted in dB). A patch of area ``A`` acts like a target of RCS
   ``sigma = sigma0 * A``, and the ordinary radar equation then gives its power.
   ``sigma0`` depends mostly on the *grazing angle* ``psi``, the angle between
   the radar ray and the ground: a ray that skims the surface (small ``psi``)
   gets little back, a steep one gets a lot.

   * Land, "constant gamma" model: ``sigma0 = gamma * sin(psi)``
     (:func:`sigma0_constant_gamma`). ``gamma`` is one number per terrain type.
   * Sea, NRL model (Gregers-Hansen & Mital 2012): an empirical fit to
     Nathanson's measured tables, by sea state, frequency, polarisation and
     grazing angle (:func:`sigma0_nrl_sea`).

2. **How big is a patch?** The radar cannot tell apart echoes in one range cell
   (width ``dR``) and one azimuth slice (width ``d_az``). At low grazing angle
   that cell on the ground is ``A = R * d_az * dR / cos(psi)``
   (:func:`patch_area`). This module tiles the ground with *rings* (one per
   ``dR``) cut into azimuth patches (:func:`ring_grid`).

3. **Why does clutter fluctuate?** Each patch holds many little scatterers
   (grass blades, wave facets). Their echoes add with random phases, so the
   sum is a complex Gaussian: its amplitude is Rayleigh and its power is
   exponential (*speckle*). Real clutter is often *spikier*: the average power
   itself changes from patch to patch (a wave crest, a building). The
   **compound K model** writes the power as ``texture * speckle`` where the
   texture is gamma-distributed with *shape* ``nu`` (small ``nu`` = spiky,
   ``nu -> infinity`` = Rayleigh). Weibull and log-normal are other common
   heavy-tailed fits (:func:`sample_amplitude`).

4. **Why does clutter have a Doppler spread?** Leaves and waves move, so each
   patch's echo changes slowly from pulse to pulse. Its power spectrum versus
   radial velocity is roughly Gaussian with a standard deviation ``sigma_v`` of
   a few cm/s (calm trees) to about a metre per second (rough sea, rain).
   Billingsley's measured land-clutter spectrum (a spike at zero plus an
   exponential skirt) is available too (:func:`billingsley_spectrum`).

5. **Rain** fills a *volume*. Its reflectivity per cubic metre is
   ``eta = pi^5 |K|^2 Z / lambda^4`` where ``Z`` (mm^6/m^3) comes from the rain
   rate (Marshall-Palmer ``Z = 200 R^1.6``) and the beam's resolution volume is
   about ``pi/(8 ln 2) * R^2 theta_az theta_el dR`` (:func:`rain_eta`,
   :func:`resolution_volume`). It drifts with the wind (mean Doppler) and has a
   spread from turbulence and wind shear.

All functions are pure and vectorised (NumPy only). :class:`SurfaceClutter` and
:class:`RainClutter` wrap them as simulation *effects*: they return an extra
echo cube that :func:`radarbench.simulate_frame` adds before noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .waveforms.base import C

EARTH_RADIUS = 6.371e6  # mean Earth radius, m
K_FACTOR_STANDARD = 4.0 / 3.0  # standard-atmosphere effective Earth radius factor
KNOT = 0.514444  # m/s
MPH = 0.44704  # m/s

#: Typical constant-gamma values (dB) for land. Order-of-magnitude textbook values
#: (Nathanson; Long; Billingsley): use your own measurements when you have them.
LAND_GAMMA_DB = {
    "desert": -20.0,
    "farmland": -15.0,
    "grass": -15.0,
    "wooded hills": -10.0,
    "urban": -5.0,
}

#: Representative wind speed (m/s) for each Douglas / WMO sea state: the middle of
#: Nathanson's tabulated wind band for that state (approximate).
SEA_STATE_WIND_MPS = {
    0: 0.0,
    1: 3 * KNOT,
    2: 9.5 * KNOT,
    3: 14 * KNOT,
    4: 17.5 * KNOT,
    5: 21 * KNOT,
    6: 26.5 * KNOT,
    7: 33 * KNOT,
}

#: NRL sea-clutter coefficients (Gregers-Hansen & Mital 2012, Table 2).
_NRL = {"H": (-73.0, 20.78, 7.351, 25.65, 0.0054), "V": (-50.79, 25.93, 0.7093, 21.58, 0.00211)}


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def effective_earth_radius(earth="flat") -> float:
    """Radius used for the curved-Earth formulas (inf for ``earth='flat'``).

    ``earth`` is 'flat', '4/3' (standard refraction: rays bend down, so the
    Earth looks 4/3 larger) or a number k (radius = k * 6371 km).
    """
    if earth == "flat" or earth is None:
        return math.inf
    k = K_FACTOR_STANDARD if earth == "4/3" else float(earth)
    return k * EARTH_RADIUS


def horizon_range(radar_height: float, earth="4/3") -> float:
    """Slant range to the radar horizon, m (inf on a flat Earth): ``sqrt(2 a_e h + h^2)``."""
    a = effective_earth_radius(earth)
    if math.isinf(a):
        return math.inf
    return math.sqrt(2 * a * radar_height + radar_height**2)


def grazing_angle(range_m, radar_height: float, earth="flat"):
    """Grazing angle (rad) at the ground point a slant range ``range_m`` away.

    Flat Earth: the ray drops ``h`` over a slant path ``R``, so ``sin(psi) = h/R``.
    Curved Earth (radius ``a_e``), from the triangle radar / ground point / Earth
    centre: ``sin(psi) = (h^2 + 2 a_e h - R^2) / (2 a_e R)``. That is
    ``h/R - R/(2 a_e)`` plus a tiny term: the Earth curves away, so the ray hits
    the ground more shallowly. NaN where the point is closer than ``h`` (no
    ground) or beyond the horizon.
    """
    r = np.asarray(range_m, dtype=float)
    a = effective_earth_radius(earth)
    with np.errstate(divide="ignore", invalid="ignore"):
        if math.isinf(a):
            s = radar_height / r
        else:
            s = (radar_height**2 + 2 * a * radar_height - r**2) / (2 * a * r)
        psi = np.where((s > 0) & (s <= 1), np.arcsin(np.clip(s, 0, 1)), np.nan)
    return psi


def depression_angle(range_m, radar_height: float, earth="flat"):
    """Angle below horizontal (rad) at which the radar sees the ground point.

    Flat Earth it equals the grazing angle; on a curved Earth it is larger by the
    Earth-centre angle (about ``R / a_e``).
    """
    r = np.asarray(range_m, dtype=float)
    a = effective_earth_radius(earth)
    if math.isinf(a):
        return grazing_angle(r, radar_height, earth)
    with np.errstate(invalid="ignore"):
        s = (2 * a * radar_height + radar_height**2 + r**2) / (2 * (a + radar_height) * r)
        return np.where((s > 0) & (s <= 1), np.arcsin(np.clip(s, 0, 1)), np.nan)


def patch_area(range_m, d_range: float, d_az_rad: float, grazing_rad):
    """Ground area (m^2) of a patch one range cell deep and ``d_az`` wide: ``R d_az dR / cos(psi)``.

    The radar slices by *slant* range; projected on the ground a slice ``dR``
    deep covers ``dR / cos(psi)``. Its width is the arc ``R d_az``.
    """
    return np.asarray(range_m) * d_az_rad * d_range / np.cos(grazing_rad)


def gaussian_pattern(angle_rad, beamwidth_rad: float):
    """One-way power pattern of a Gaussian beam: ``exp(-4 ln2 (theta/theta_3dB)^2)`` (1 at boresight)."""
    return np.exp(-4 * math.log(2) * (np.asarray(angle_rad) / beamwidth_rad) ** 2)


def two_way_azimuth_integral(beamwidth_rad: float) -> float:
    """``integral G(theta)^2 d theta`` for the Gaussian beam: the *effective* azimuth width, rad.

    ``G^2 = exp(-8 ln2 theta^2/theta_3^2)`` integrates to ``theta_3 sqrt(pi / (8 ln 2))``
    (about 0.75 of the 3 dB beamwidth).
    """
    return beamwidth_rad * math.sqrt(math.pi / (8 * math.log(2)))


@dataclass
class RingGrid:
    """Patches of ground on range rings: one entry per patch (all arrays the same length).

    ``ring`` says which ring each patch belongs to (rings sorted by range);
    ``ring_range`` is the slant range of each ring.
    """

    range: np.ndarray
    azimuth: np.ndarray  # rad, positive to the right of boresight
    elevation: np.ndarray  # rad, negative = below the horizontal
    grazing: np.ndarray  # rad
    area: np.ndarray  # m^2
    ring: np.ndarray  # int ring index per patch
    ring_range: np.ndarray  # m, one per ring

    @property
    def n_patches(self) -> int:
        return len(self.range)


def ring_grid(
    r_min: float,
    r_max: float,
    ring_spacing: float,
    radar_height: float,
    azimuth_span_deg: float = 120.0,
    n_azimuth: int = 16,
    earth="flat",
    jitter: bool = True,
    rng=None,
) -> RingGrid:
    """Tile the ground between ``r_min`` and ``r_max`` into rings x azimuth patches.

    Rings are ``ring_spacing`` apart in slant range (use half a range bin or less
    so a range cell holds several); each ring is cut into ``n_azimuth`` patches
    across ``azimuth_span_deg``. ``jitter`` moves each ring and patch by a random
    fraction of its cell so the grid does not line up with FFT bins. Points
    without ground (closer than the radar height, or past the horizon) are
    dropped.
    """
    rng = np.random.default_rng(rng)
    r = np.arange(r_min, r_max, ring_spacing) + 0.5 * ring_spacing
    if jitter:
        r = r + (rng.random(r.size) - 0.5) * ring_spacing
    psi = grazing_angle(r, radar_height, earth)
    keep = np.isfinite(psi)
    r, psi = r[keep], psi[keep]
    span = math.radians(azimuth_span_deg)
    daz = span / n_azimuth
    az0 = -span / 2 + (np.arange(n_azimuth) + 0.5) * daz
    az = np.broadcast_to(az0, (r.size, n_azimuth)).copy()
    if jitter:
        az += (rng.random(az.shape) - 0.5) * daz
    ring = np.repeat(np.arange(r.size), n_azimuth)
    rr = r[ring]
    gg = psi[ring]
    return RingGrid(
        range=rr,
        azimuth=az.ravel(),
        elevation=-depression_angle(rr, radar_height, earth),
        grazing=gg,
        area=patch_area(rr, ring_spacing, daz, gg),
        ring=ring,
        ring_range=r,
    )


# ---------------------------------------------------------------------------
# Reflectivity sigma0
# ---------------------------------------------------------------------------
def sigma0_constant_gamma(grazing_rad, gamma_db: float = -15.0):
    """Land reflectivity ``sigma0 = gamma sin(psi)`` (linear m^2/m^2).

    Picture the patch as seen from the radar: its area *facing* the radar is
    ``A sin(psi)``, and ``gamma`` says what fraction of that comes back. Pass a
    terrain name from :data:`LAND_GAMMA_DB` or a number in dB.
    """
    if isinstance(gamma_db, str):
        gamma_db = LAND_GAMMA_DB[gamma_db]
    return 10 ** (gamma_db / 10) * np.sin(np.asarray(grazing_rad, dtype=float))


def sigma0_nrl_sea(grazing_rad, frequency_hz: float, sea_state: float, polarization: str = "H"):
    """Sea reflectivity from the NRL model (Gregers-Hansen & Mital 2012), linear.

    ``sigma0_dB = c1 + c2 log10(sin psi) + (27.5 + c3 psi) log10(f) / (1 + 0.95 psi)
    + c4 (SS + 1)^(1 / (2 + 0.085 psi + 0.033 SS)) + c5 psi^2``, with ``psi`` in
    degrees and ``f`` in GHz. Fitted to Nathanson's tables for 0.1-60 deg grazing,
    0.5-35 GHz and sea states 0-6 (mean error about 2 dB). ``polarization``: 'H'
    (HH) or 'V' (VV).
    """
    c1, c2, c3, c4, c5 = _NRL[polarization.upper()[0]]
    p = np.degrees(np.asarray(grazing_rad, dtype=float))
    f = frequency_hz / 1e9
    with np.errstate(divide="ignore", invalid="ignore"):
        s_db = (
            c1
            + c2 * np.log10(np.sin(np.radians(p)))
            + (27.5 + c3 * p) * math.log10(f) / (1 + 0.95 * p)
            + c4 * (sea_state + 1) ** (1.0 / (2.0 + 0.085 * p + 0.033 * sea_state))
            + c5 * p**2
        )
    return 10 ** (s_db / 10)


# ---------------------------------------------------------------------------
# Amplitude statistics
# ---------------------------------------------------------------------------
def gamma_texture(nu: float, size, rng=None) -> np.ndarray:
    """Gamma-distributed texture with mean 1 and shape ``nu`` (variance ``1/nu``)."""
    rng = np.random.default_rng(rng)
    if math.isinf(nu):
        return np.ones(size)
    return rng.gamma(nu, 1.0 / nu, size)


def _ar1_gaussian(shape, axis_rho: dict, rng) -> np.ndarray:
    """Unit-variance Gaussian field with AR(1) correlation ``rho`` along chosen axes."""
    g = rng.standard_normal(shape)
    for ax, rho in axis_rho.items():
        if rho <= 0:
            continue
        g = np.moveaxis(g, ax, 0)
        out = np.empty_like(g)
        out[0] = g[0]
        s = math.sqrt(1 - rho**2)
        for i in range(1, g.shape[0]):
            out[i] = rho * out[i - 1] + s * g[i]
        g = np.moveaxis(out, 0, ax)
    return g


def correlated_gamma_texture(
    nu: float, shape, rho: dict | None = None, rng=None, gaussian: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Gamma texture (mean 1, shape ``nu``) that is correlated between neighbours.

    Method (Gaussian copula by ranking): make a Gaussian field whose neighbours
    along axis ``a`` are correlated by ``rho[a]`` (AR(1)), then hand out sorted
    gamma samples in the same rank order. The marginal is *exactly* gamma; the
    texture correlation is close to (slightly below) ``rho``. Pass the returned
    Gaussian field back as ``gaussian`` (already advanced in time by the caller)
    to keep the texture continuous from frame to frame.

    Returns ``(texture, gaussian_field)``.
    """
    rng = np.random.default_rng(rng)
    g = _ar1_gaussian(shape, rho or {}, rng) if gaussian is None else gaussian
    if math.isinf(nu):
        return np.ones(shape), g
    vals = np.sort(rng.gamma(nu, 1.0 / nu, g.size))
    tex = np.empty(g.size)
    tex[np.argsort(g, axis=None)] = vals
    return tex.reshape(shape), g


def sample_amplitude(distribution: str, size, shape: float | None = None, rng=None) -> np.ndarray:
    """Complex clutter samples with mean power 1 (uniform random phase).

    ``distribution`` and its ``shape`` parameter:

    * 'rayleigh' — complex Gaussian (power exponential); no shape.
    * 'weibull' — amplitude Weibull with shape ``c`` (2 = Rayleigh, smaller = spikier).
    * 'lognormal' — ln(amplitude) Gaussian with standard deviation ``sigma`` (nepers).
    * 'k' — compound: gamma texture (shape ``nu``) times complex Gaussian speckle.
    """
    rng = np.random.default_rng(rng)
    d = distribution.lower()
    if d == "rayleigh":
        return (rng.standard_normal(size) + 1j * rng.standard_normal(size)) / math.sqrt(2)
    phase = np.exp(2j * np.pi * rng.random(size))
    if d == "weibull":
        c = float(shape)
        # E[a^2] = s^2 Gamma(1 + 2/c) = 1
        s = 1.0 / math.sqrt(math.gamma(1 + 2 / c))
        return s * rng.weibull(c, size) * phase
    if d == "lognormal":
        sig = float(shape)
        return np.exp(rng.normal(-(sig**2), sig, size)) * phase  # E[a^2] = exp(2mu + 2sig^2) = 1
    if d == "k":
        tex = gamma_texture(float(shape), size, rng)
        return np.sqrt(tex) * (rng.standard_normal(size) + 1j * rng.standard_normal(size)) / math.sqrt(2)
    raise ValueError("distribution must be 'rayleigh', 'weibull', 'lognormal' or 'k'")


def _ndtri(p):
    """Inverse standard-normal CDF (Acklam's rational approximation, |error| < 1.2e-9)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-300, 1 - 1e-16)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    out = np.empty_like(p)
    lo, hi = p < 0.02425, p > 1 - 0.02425
    mid = ~(lo | hi)
    q = p[mid] - 0.5
    r = q * q
    out[mid] = (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    )
    for m, sgn, pp in ((lo, 1.0, p[lo]), (hi, -1.0, 1 - p[hi])):
        q = np.sqrt(-2 * np.log(pp))
        out[m] = (
            sgn
            * (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        )
    return out


def amplitude_transform(rayleigh_amplitude, distribution: str, shape: float):
    """Map unit-power Rayleigh amplitudes to another distribution, sample by sample.

    The Rayleigh *power* ``|z|^2`` is exponential, so ``u = 1 - exp(-|z|^2)`` is
    uniform on (0, 1); feeding ``u`` into the inverse CDF of the target
    distribution gives exactly that distribution (and keeps the ordering, so a
    slowly varying input stays slowly varying). Weibull: ``s (|z|^2)^(1/c)``;
    log-normal: ``exp(-sigma^2 + sigma * Phi^-1(u))``. Both have mean power 1.
    """
    a2 = np.asarray(rayleigh_amplitude, dtype=float) ** 2
    if distribution == "weibull":
        c = float(shape)
        return a2 ** (1 / c) / math.sqrt(math.gamma(1 + 2 / c))
    if distribution == "lognormal":
        sig = float(shape)
        return np.exp(-(sig**2) + sig * _ndtri(-np.expm1(-a2)))
    raise ValueError("distribution must be 'weibull' or 'lognormal' here")


def _digamma(x):
    """Digamma psi(x) for x > 0 (recurrence up to 6, then the asymptotic series)."""
    x = np.asarray(x, dtype=float)
    res = np.zeros_like(x)
    while np.any(x < 6):
        m = x < 6
        res = res - np.where(m, 1.0 / x, 0.0)
        x = np.where(m, x + 1, x)
    f = 1.0 / (x * x)
    return res + np.log(x) - 0.5 / x - f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f / 132))))


def estimate_weibull_shape(amplitude) -> float:
    """Weibull shape ``c`` from the spread of log-amplitude: ``Var(ln a) = pi^2 / (6 c^2)``."""
    la = np.log(np.abs(np.asarray(amplitude)))
    return float(math.pi / (math.sqrt(6) * np.std(la)))


def estimate_lognormal_sigma(amplitude) -> float:
    """Log-normal ``sigma``: the standard deviation of ln(amplitude)."""
    return float(np.std(np.log(np.abs(np.asarray(amplitude)))))


def estimate_k_shape(intensity, method: str = "log") -> float:
    """K-distribution shape ``nu`` from intensity (power) samples.

    * 'moments': ``E[I^2]/E[I]^2 = 2 (1 + 1/nu)`` (speckle doubles the second moment,
      texture adds ``1/nu``).
    * 'log' (default, lower variance): ``E[ln I] - ln E[I] = psi(nu) - ln(nu) - gamma_E``,
      solved for ``nu`` by bisection (``psi`` = digamma, ``gamma_E`` = Euler's constant).
    """
    x = np.asarray(intensity, dtype=float)
    if method == "moments":
        r = np.mean(x**2) / np.mean(x) ** 2
        return float(1.0 / (r / 2 - 1)) if r > 2 else math.inf
    target = np.mean(np.log(x)) - math.log(np.mean(x)) + 0.5772156649015329
    lo, hi = math.log(1e-3), math.log(1e4)
    f = lambda ln_nu: float(_digamma(math.exp(ln_nu)) - ln_nu) - target  # noqa: E731  increasing in nu
    if f(hi) < 0:
        return math.inf
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return float(math.exp(0.5 * (lo + hi)))


def _gamma_grid(nu: float, n: int = 1500):
    """Nodes and weights for averaging over a mean-1 gamma(nu) variable (log-spaced grid)."""
    lo = math.log(1e-12) / max(nu, 0.2) if nu < 1 else -12.0 / math.sqrt(nu)
    u = np.linspace(min(lo, -12.0 / math.sqrt(nu)), math.log(1 + 40.0 / nu), n)
    t = np.exp(u)
    logpdf = nu * math.log(nu) + nu * u - nu * t - math.lgamma(nu)  # density of u = ln t
    w = np.exp(logpdf)
    w *= np.gradient(u)
    return t, w / w.sum()


def ca_cfar_pfa_k(alpha: float, n_train: int, nu: float) -> float:
    """False-alarm probability of CA-CFAR in K clutter with *independent* textures.

    CA-CFAR declares a detection when the cell under test ``X0 > (alpha/N) sum X_i``.
    Given the textures ``tau`` (power levels) of all cells, each power is
    ``tau_i`` times an exponential speckle, and for exponentials

        P(detect | tau) = prod_i 1 / (1 + alpha tau_i / (N tau0)).

    Averaging over independent gamma textures gives

        Pfa = E_tau0[ (E_tau[1 / (1 + alpha tau / (N tau0))])^N ],

    a 2-D numerical integral (no Monte Carlo). ``nu = inf`` returns the Rayleigh
    result ``(1 + alpha/N)^-N``. A small ``nu`` (spiky clutter) makes the CUT
    occasionally sit on a strong texture spike that its neighbours do not share,
    so Pfa rises well above the design value.
    """
    if math.isinf(nu):
        return float((1 + alpha / n_train) ** (-n_train))
    t, w = _gamma_grid(nu)
    inner = (w[None, :] / (1 + alpha * t[None, :] / (n_train * t[:, None]))).sum(1)
    return float(np.sum(w * inner**n_train))


# ---------------------------------------------------------------------------
# Doppler spectra
# ---------------------------------------------------------------------------
def gaussian_spectrum(velocity, sigma_v: float, mean_v: float = 0.0):
    """Gaussian clutter power spectrum vs radial velocity (integrates to 1)."""
    v = np.asarray(velocity, dtype=float)
    return np.exp(-0.5 * ((v - mean_v) / sigma_v) ** 2) / (math.sqrt(2 * math.pi) * sigma_v)


def billingsley_beta(wind_mps: float) -> float:
    """Billingsley's exponential shape factor beta (s/m) vs wind speed.

    Empirical fit to windblown-vegetation measurements (Billingsley 2002):
    ``1/beta = 0.1048 (log10 w + 0.4147)`` with ``w`` in mph. Stronger wind,
    smaller beta, wider skirt.
    """
    w = max(wind_mps / MPH, 1.0)
    return 1.0 / (0.1048 * (math.log10(w) + 0.4147))


def billingsley_dc_ac_db(wind_mps: float, frequency_hz: float) -> float:
    """Billingsley's ratio ``r`` of steady (dc) to moving (ac) clutter power, dB.

    ``r_dB = -15.5 log10(w_mph) - 12.1 log10(f_MHz) + 63.2``. More wind or a
    higher frequency (shorter wavelength, so the same leaf motion is a bigger
    phase change) moves power from the steady spike into the moving skirt.
    """
    w = max(wind_mps / MPH, 1.0)
    return -15.5 * math.log10(w) - 12.1 * math.log10(frequency_hz / 1e6) + 63.2


def billingsley_spectrum(velocity, wind_mps: float, frequency_hz: float):
    """Billingsley's windblown land-clutter spectrum, as ``(dc_fraction, ac_density(v))``.

    ``P(v) = r/(r+1) delta(v) + 1/(r+1) (beta/2) exp(-beta |v|)``: a steady
    spike from trunks and the ground plus an exponential skirt from moving
    leaves; ``r`` is the dc/ac power ratio from :func:`billingsley_dc_ac_db`.
    """
    r = 10 ** (billingsley_dc_ac_db(wind_mps, frequency_hz) / 10)
    b = billingsley_beta(wind_mps)
    v = np.asarray(velocity, dtype=float)
    return r / (r + 1), (1 / (r + 1)) * 0.5 * b * np.exp(-b * np.abs(v))


def sigma_v_from_wind(wind_mps: float, surface: str = "land") -> float:
    """Gaussian clutter velocity spread (m/s) for a wind speed (approximate).

    * land: the Gaussian with the same rms spread as Billingsley's exponential
      skirt, ``sqrt(2) / beta``.
    * sea: ``0.1 * wind`` (Nathanson's rule of thumb; sea spectra also shift
      with wind and swell direction, which this ignores).
    """
    if surface == "sea":
        return max(0.1 * wind_mps, 0.05)
    return math.sqrt(2) / billingsley_beta(wind_mps)


def spectrum_width_pulse_pair(
    slow_time, pri: float, wavelength: float, axis: int = -1, lag: int | None = None
) -> float:
    """Velocity spread (m/s) from the pulse-to-pulse correlation (pulse-pair estimator).

    For a Gaussian spectrum of width ``sigma_f`` the correlation between samples
    ``L`` pulses apart is ``rho_L = exp(-2 pi^2 sigma_f^2 (L T)^2)``, so
    ``sigma_f = sqrt(-2 ln rho_L) / (2 pi L T)`` and ``sigma_v = sigma_f lambda / 2``.
    The classic estimator uses ``L = 1``; for narrow clutter spectra ``rho_1`` is
    so close to 1 that sampling noise swamps it, so by default the first lag where
    the correlation drops below 0.8 is used. Noise-free clutter is assumed (noise
    lowers rho and widens the estimate).
    """
    x = np.moveaxis(np.asarray(slow_time), axis, -1)

    def rho(k):
        a, b = x[..., k:], x[..., :-k]
        return abs(np.sum(a * np.conj(b))) / math.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2))

    if lag is None:
        lag = x.shape[-1] // 2
        for k in range(1, x.shape[-1] // 2 + 1):
            if rho(k) < 0.8:
                lag = k
                break
    r = min(rho(lag), 1 - 1e-15)
    sf = math.sqrt(-2 * math.log(r)) / (2 * math.pi * lag * pri)
    return sf * wavelength / 2


def slow_time_process(
    n_patches: int,
    n_pulses: int,
    pri: float,
    wavelength: float,
    sigma_v: float,
    mean_v=0.0,
    spectrum: str = "gaussian",
    wind_mps: float = 5.0,
    rng=None,
) -> np.ndarray:
    """Pulse-to-pulse complex amplitudes ``(n_patches, n_pulses)`` with mean power 1.

    'gaussian' (width ``sigma_v``): white complex noise is multiplied by a square
    root of the exact pulse-to-pulse covariance ``rho(k) = exp(-2 pi^2 sigma_f^2 (kT)^2)``
    (the Fourier pair of a Gaussian spectrum; sampling at the PRI includes the
    folding of a spectrum wider than the PRF automatically).
    'billingsley' (``wind_mps``; ``wavelength`` sets the carrier): spectral method,
    white noise shaped by the square root of the exponential skirt on an FFT grid
    4x longer than the dwell (so wrap-around does not correlate the first and last
    pulses), plus a constant dc part.
    ``mean_v`` (scalar or per patch) shifts the spectrum using the canonical sign
    (receding = negative Doppler, phase ``exp(-j 2 pi f_D t)``). The effects in this
    module apply drift and platform motion in :func:`synthesize_patches` instead,
    which uses each waveform's own sign.
    """
    rng = np.random.default_rng(rng)
    n_fft = 1 << int(math.ceil(math.log2(4 * n_pulses)))
    fd = np.fft.fftfreq(n_fft, pri)
    v = fd * wavelength / 2  # velocity of each FFT bin (shift applied as a phase ramp below)
    if spectrum == "gaussian":
        if sigma_v <= 0:
            out = (
                np.ones((n_patches, 1))
                * (rng.standard_normal((n_patches, 1)) + 1j * rng.standard_normal((n_patches, 1)))
                / math.sqrt(2)
            )
            out = np.broadcast_to(out, (n_patches, n_pulses)).copy()
        else:
            # exact: colour white noise with the square root of the pulse-to-pulse
            # covariance R[i, j] = rho(|i - j|) = exp(-2 pi^2 sigma_f^2 ((i - j) T)^2), the
            # Fourier pair of a Gaussian spectrum. (Sampling a narrow spectrum on an FFT grid
            # would get rho slightly wrong, and MTI cancellation is sensitive to 1 - rho.)
            out = _colour_noise(_gaussian_covariance(n_pulses, pri, 2 * sigma_v / wavelength), n_patches, rng)
    elif spectrum == "billingsley":
        dc, ac = billingsley_spectrum(v, wind_mps, C / wavelength)
        out = math.sqrt(1 - dc) * _shape_noise(ac, n_patches, n_fft, n_pulses, rng)
        z = (rng.standard_normal((n_patches, 1)) + 1j * rng.standard_normal((n_patches, 1))) / math.sqrt(2)
        out = out + math.sqrt(dc) * z
    else:
        raise ValueError("spectrum must be 'gaussian' or 'billingsley'")
    mv = np.broadcast_to(np.asarray(mean_v, dtype=float), (n_patches,))
    if np.any(mv != 0):
        t = np.arange(n_pulses) * pri
        out = out * np.exp(-2j * np.pi * (2 * mv[:, None] / wavelength) * t[None, :])
    return out


def _gaussian_covariance(n: int, pri: float, sigma_f: float) -> np.ndarray:
    lag = np.arange(n)
    rho = np.exp(-2 * math.pi**2 * sigma_f**2 * (lag * pri) ** 2)
    return rho[np.abs(lag[:, None] - lag[None, :])]


def _colour_noise(cov: np.ndarray, n_patches: int, rng) -> np.ndarray:
    """Complex Gaussian rows with covariance ``cov`` (eigen-decomposition square root)."""
    lam, vec = np.linalg.eigh(cov)
    root = vec * np.sqrt(np.clip(lam, 0, None))[None, :]
    n = cov.shape[0]
    w = (rng.standard_normal((n_patches, n)) + 1j * rng.standard_normal((n_patches, n))) / math.sqrt(2)
    return w @ root.T


def _shape_noise(psd, n_patches, n_fft, n_pulses, rng):
    psd = np.asarray(psd, dtype=float)
    psd = psd / psd.sum()
    w = (rng.standard_normal((n_patches, n_fft)) + 1j * rng.standard_normal((n_patches, n_fft))) / math.sqrt(2)
    x = np.fft.ifft(w * np.sqrt(psd)[None, :], axis=1) * n_fft  # = sum_k W_k sqrt(psd_k) e^(..): power 1
    return x[:, :n_pulses]


def mti_improvement_factor_db(order: int, sigma_v: float, wavelength: float, pri: float) -> float:
    """Closed-form MTI improvement factor (dB) for clutter with a Gaussian spectrum.

    ``order`` = 1 is the two-pulse canceller ``x[m] - x[m-1]``; 2 is the
    three-pulse canceller (weights 1, -2, 1). With the clutter's pulse-to-pulse
    correlation ``rho_k = exp(-2 pi^2 sigma_f^2 (k T)^2)`` (``sigma_f = 2 sigma_v / lambda``):

    * clutter power gain, order 1: ``2 (1 - rho_1)``; order 2: ``6 - 8 rho_1 + 2 rho_2``;
    * target power gain averaged over all Doppler: ``sum w_k^2`` = 2 or 6;

    and the improvement factor ``I = (S/C)_out / (S/C)_in`` is their ratio. For
    narrow spectra it tends to ``2 (1/(2 pi sigma_f T))^2`` and
    ``2 (1/(2 pi sigma_f T))^4``: each extra stage multiplies I by the same large
    factor, which is why a 3-pulse canceller is so much better on slow clutter.
    """
    sf = 2 * sigma_v / wavelength
    w = np.array([(-1) ** k * math.comb(order, k) for k in range(order + 1)], dtype=float)
    lag = np.arange(order + 1)
    rho = np.exp(-2 * math.pi**2 * sf**2 * (lag * pri) ** 2)
    clut = sum(w[i] * w[j] * rho[abs(i - j)] for i in range(order + 1) for j in range(order + 1))
    return float(10 * math.log10(np.sum(w**2) / clut))


# ---------------------------------------------------------------------------
# Volume (rain) clutter
# ---------------------------------------------------------------------------
def rain_reflectivity_z(rain_rate_mm_h, a: float = 200.0, b: float = 1.6):
    """Reflectivity factor Z (mm^6/m^3) from rain rate: Marshall-Palmer ``Z = a R^b``."""
    return a * np.asarray(rain_rate_mm_h, dtype=float) ** b


def rain_eta(z_mm6_m3, wavelength: float, k2: float = 0.93):
    """Volume reflectivity eta (m^2 of RCS per m^3) from Z: ``pi^5 |K|^2 Z / lambda^4``.

    Small drops scatter like tiny dipoles (Rayleigh scattering), so the echo grows
    as ``D^6`` per drop (summed into ``Z``) and as ``1/lambda^4`` with frequency.
    ``|K|^2 = 0.93`` for liquid water. ``Z`` is converted from mm^6/m^3 to m^6/m^3
    (x 1e-18). Valid while drops are small versus the wavelength (below about
    10 GHz for heavy rain; it overestimates at mm-wave, and attenuation is ignored).
    """
    return math.pi**5 * k2 * np.asarray(z_mm6_m3) * 1e-18 / wavelength**4


def resolution_volume(range_m, az_beamwidth_rad: float, el_beamwidth_rad: float, d_range: float):
    """Volume (m^3) of one range cell inside a Gaussian beam: ``pi/(8 ln 2) R^2 th_az th_el dR``.

    The ``pi / (8 ln 2)`` (= 0.57) is the Probert-Jones factor: a Gaussian beam's
    two-way pattern integrates to less than its 3 dB width squared.
    """
    return math.pi / (8 * math.log(2)) * np.asarray(range_m) ** 2 * az_beamwidth_rad * el_beamwidth_rad * d_range


def rain_sigma_v(range_m, el_beamwidth_rad: float, shear_mps_per_km: float = 4.0, turbulence_mps: float = 1.0):
    """Rain velocity spread (m/s): turbulence and wind shear across the beam, added in quadrature.

    Shear: the wind speed changes with height by ``k`` m/s per metre, and inside
    the beam the echo power is spread in elevation like the two-way pattern
    ``G^2``, a Gaussian with standard deviation ``theta_1 / sqrt(16 ln 2) = 0.30 theta_1``
    (``theta_1`` = one-way 3 dB width). Heights spread by ``0.30 R theta_1``, so
    velocities spread by ``0.30 k R theta_1`` (Doviak & Zrnic; Nathanson's 0.42
    goes with a *two-way* beamwidth).
    """
    shear = (shear_mps_per_km / 1000.0) * np.asarray(range_m) * el_beamwidth_rad / math.sqrt(16 * math.log(2))
    return np.sqrt(turbulence_mps**2 + shear**2)


# ---------------------------------------------------------------------------
# Radar-equation predictions
# ---------------------------------------------------------------------------
def _per_sample_cnr(wf, hardware, rcs, range_m):
    from .budget import per_sample_snr

    return per_sample_snr(wf, hardware, rcs, range_m)


def surface_cnr_db(
    wf,
    hardware,
    range_m,
    radar_height: float,
    sigma0_fn,
    range_cell: float | None = None,
    azimuth_beamwidth_deg: float | None = None,
    azimuth_span_deg: float = 120.0,
    earth="flat",
):
    """Predicted clutter-to-noise ratio per range cell after range compression, dB.

    ``sigma_cell = sigma0(psi) * R dR / cos(psi) * W_az`` where ``W_az`` is the
    effective azimuth width: ``theta_3 sqrt(pi/(8 ln 2))`` for a Gaussian beam or
    the full span for a flat pattern. The radar equation turns ``sigma_cell`` into
    a per-sample CNR, and range compression multiplies it by the *unwindowed*
    compression gain (``n_samples`` for FMCW).

    Why no window loss? A window costs a point target 1.76 dB (Hann) because it
    throws away some of the signal energy, but it also widens each bin to 1.5
    bins (its noise bandwidth). Clutter spread evenly in range is like noise in
    that respect: the wider bin collects 1.5x more of it. The two cancel, so the
    clutter-to-noise ratio of distributed clutter does not depend on the window
    (point targets do). ``range_cell`` defaults to ``wf.range_resolution``, which
    for FMCW is exactly one FFT bin.
    ``sigma0_fn(psi)`` returns linear sigma0.
    """
    r = np.asarray(range_m, dtype=float)
    dr = wf.range_resolution if range_cell is None else range_cell
    if azimuth_beamwidth_deg is None:
        waz = math.radians(azimuth_span_deg)
    else:
        waz = two_way_azimuth_integral(math.radians(azimuth_beamwidth_deg))
    psi = grazing_angle(r, radar_height, earth)
    with np.errstate(divide="ignore", invalid="ignore"):  # NaN where there is no ground
        sig = sigma0_fn(psi) * r * dr / np.cos(psi) * waz
        return 10 * np.log10(_per_sample_cnr(wf, hardware, sig, r) * wf.compression_gain(None))


def rain_cnr_db(wf, hardware, range_m, rain_rate_mm_h: float, az_beamwidth_deg: float, el_beamwidth_deg: float):
    """Predicted rain clutter-to-noise ratio per range cell after range compression, dB.

    ``sigma_cell = eta * V`` with the Gaussian-beam resolution volume; window-independent,
    as for :func:`surface_cnr_db`.
    """
    r = np.asarray(range_m, dtype=float)
    eta = rain_eta(rain_reflectivity_z(rain_rate_mm_h), wf.wavelength)
    vol = resolution_volume(r, math.radians(az_beamwidth_deg), math.radians(el_beamwidth_deg), wf.range_resolution)
    with np.errstate(divide="ignore", invalid="ignore"):  # range 0 -> inf/NaN
        return 10 * np.log10(_per_sample_cnr(wf, hardware, eta * vol, r) * wf.compression_gain(None))


# ---------------------------------------------------------------------------
# Echo synthesis (vectorised over thousands of patches)
# ---------------------------------------------------------------------------
def _phase_slope(wf) -> float:
    """d(phase)/d(tau) of the waveform's native echo, rad/s (sign = its convention).

    About ``+-2 pi f_centre``. Used to give each patch the steering phase and the
    Doppler phase the waveform itself would produce, for any waveform.
    """
    base = getattr(wf, "base", wf)
    t_fast = base.fast_time()
    m = np.zeros(1, dtype=int)
    tau0 = 2 * max(base.min_range, 1.0) / C
    dt = 1e-13
    a = base.echo(np.full((1, t_fast.size), tau0), t_fast, m)
    b = base.echo(np.full((1, t_fast.size), tau0 + dt), t_fast, m)
    z = np.sum(b * np.conj(a))  # power-weighted; code-chip edges add collinear terms only
    if abs(z) < 1e-12:
        return 2 * math.pi * C / wf.wavelength
    return float(np.angle(z) / dt)


def _rows(wf) -> tuple[int, float]:
    """Recorded rows per dwell and the time between rows (a TDM-MIMO row is one chirp)."""
    base = getattr(wf, "base", wf)
    return int(wf.raw_shape[1]), float(base.pri)


def synthesize_patches(
    wf, ring_range, ring, azimuth, elevation, slow, extra_velocity=None, t0: float = 0.0
) -> np.ndarray:
    """Echo cube ``(n_rx, n_pulses, n_fast)`` from patches grouped on range rings.

    ``slow`` is ``(n_patches, n_pulses)``: each patch's complex amplitude at each
    pulse (sqrt of its per-sample power x fluctuation x internal motion). Patches
    on one ring share their range, so the fast-time echo is computed once per
    ring and the patches are first summed per ring, receiver and pulse
    (``C[n, m, ring]``); the cube is then one matrix product
    ``C (n_rx*n_pulses, rings) @ E (rings, n_fast)``. Steering (array delay) and
    Doppler (``extra_velocity`` per patch, e.g. platform motion) enter as phases
    with the waveform's own sign convention.

    Returned in the same amplitude convention as :func:`radarbench.simulate_frame`'s
    echoes: complex, before noise. A real-ADC waveform needs the factor sqrt(2)
    and the real part, which the caller applies.
    """
    base = getattr(wf, "base", wf)
    n_rows, pri_row = _rows(wf)
    k = _phase_slope(wf)
    order = np.argsort(ring, kind="stable")
    ring, azimuth, elevation, slow = ring[order], azimuth[order], elevation[order], slow[order]
    m = np.arange(n_rows)
    rec = m[::-1] if getattr(base, "chirps_reversed", False) else m
    t_m = t0 + rec * pri_row
    a = slow
    if extra_velocity is not None:
        ev = np.asarray(extra_velocity, dtype=float)[order]
        a = a * np.exp(1j * k * (2 * ev[:, None] * t_m[None, :] / C))
    u_h = np.sin(azimuth) * np.cos(elevation)
    u_v = np.sin(elevation)
    rx = base.positions
    tx = getattr(wf, "tx_pos", None)
    if tx is not None and hasattr(wf, "n_tx"):
        tx_path = tx[m % wf.n_tx] @ np.vstack([u_h, u_v])  # (n_pulses, P) metres
        a = a * np.exp(-1j * k * tx_path.T / C)
    rx_path = rx @ np.vstack([u_h, u_v])  # (n_rx, P) metres
    srx = np.exp(-1j * k * rx_path / C)
    starts = np.flatnonzero(np.r_[True, ring[1:] != ring[:-1]])
    rings_used = ring[starts]
    n_rx = rx.shape[0]
    coef = np.empty((n_rx, n_rows, rings_used.size), dtype=np.complex128)
    for n in range(n_rx):
        coef[n] = np.add.reduceat(a * srx[n][:, None], starts, axis=0).T
    tau = 2 * np.asarray(ring_range, dtype=float)[rings_used] / C
    t_fast = base.fast_time()
    n_fast = t_fast.size
    fam = getattr(base, "family", "")
    if fam == "FMCW":
        e = base.echo(tau[:, None], t_fast, m[:1])  # (rings, n_fast): same for every chirp
        return (coef.reshape(-1, rings_used.size) @ e).reshape(n_rx, n_rows, n_fast)
    # generic waveform: the echo may change from pulse to pulse (codes, stepped carriers)
    out = np.zeros((n_rx, n_rows, n_fast), dtype=np.complex128)
    for j, tj in enumerate(tau):
        e = base.echo(np.full((n_rows, n_fast), tj), t_fast, m)
        out += coef[:, :, j][:, :, None] * e[None]
    return out


# ---------------------------------------------------------------------------
# Effects
# ---------------------------------------------------------------------------
@dataclass
class SurfaceClutter:
    """Ground or sea clutter on a range-ring grid, as a simulation effect.

    Parameters
    ----------
    radar_height : antenna height above the surface, m
    surface : 'land' (constant gamma) or 'sea' (NRL model)
    gamma_db : land gamma, dB, or a terrain name from :data:`LAND_GAMMA_DB`
    sea_state : 0-6 (sea), polarization : 'H' or 'V' (sea)
    sigma0_db : force a constant sigma0 (dB) instead of a model
    distribution, shape : amplitude statistics (see :func:`sample_amplitude`);
        for 'k' the gamma texture is drawn per range cell (cells centred on the
        FFT bins), correlated over ``texture_range_corr`` metres in range
        (default: 3 range cells) and ``texture_time_corr`` seconds between frames.
        ``nu`` is the shape *per ground cell*. A tapered range window makes each bin a
        weighted mix of about 2-3 neighbouring cells, so with texture correlated over
        less than that the bins look less spiky (``nu_eff`` up to ~2.3 nu for Hann);
        with the default 3-cell correlation the bins stay close to ``nu``. Repeated
        runs are bit-identical: the texture restarts from ``seed`` whenever ``t0``
        does not increase
    sigma_v, wind_mps, spectrum : internal motion. ``sigma_v=None`` derives it
        from the wind (:func:`sigma_v_from_wind`); ``spectrum='billingsley'``
        uses Billingsley's land spectrum
    mean_v : drift of the whole surface, m/s (e.g. sea current/wind drift)
    platform_velocity : radar speed along boresight, m/s; each patch then moves at
        ``-V cos(az) cos(el)`` relative to the radar. Or a
        :class:`radarbench.platform.Platform`: each patch then gets
        ``-v_antenna . u`` with the antenna's full 3-D velocity at mid-dwell (forward,
        sideways, heave, lever-arm swing), and ``radar_height`` is taken from the
        platform's antenna height the first time the clutter map is laid out
    azimuth_beamwidth_deg : one-way 3 dB width of a Gaussian beam; None = flat
        pattern over ``azimuth_span_deg``
    r_min, r_max : extent (default: radar height to the waveform's max range)
    rings_per_cell, n_azimuth : grid density
    earth : 'flat' or '4/3'
    jitter : randomise ring and patch positions within their cells (default). Off,
        with ``rings_per_cell=1`` and ``r_min`` on a bin edge, each ring sits on an
        FFT bin centre: handy for checking per-cell statistics exactly
    seed : fixes the grid and texture (the clutter "map"); speckle and motion
        come from the simulation's rng each frame
    """

    radar_height: float = 10.0
    surface: str = "land"
    gamma_db: float | str = -15.0
    sea_state: float = 3
    polarization: str = "H"
    sigma0_db: float | None = None
    distribution: str = "rayleigh"
    shape: float | None = None
    texture_range_corr: float | None = None
    texture_time_corr: float = 1.0
    sigma_v: float | None = None
    wind_mps: float = 5.0
    spectrum: str = "gaussian"
    mean_v: float = 0.0
    platform_velocity: object = 0.0
    azimuth_beamwidth_deg: float | None = 30.0
    azimuth_span_deg: float = 120.0
    r_min: float | None = None
    r_max: float | None = None
    rings_per_cell: int = 2
    n_azimuth: int = 16
    earth: str = "flat"
    jitter: bool = True
    seed: int | None = 0
    hardware: object = None
    _state: dict = field(default_factory=dict, init=False, repr=False)

    # --- physics ----------------------------------------------------------
    def sigma0(self, grazing_rad, frequency_hz: float):
        """Linear sigma0 at these grazing angles."""
        if self.sigma0_db is not None:
            return np.full(np.shape(grazing_rad), 10 ** (self.sigma0_db / 10))
        if self.surface == "sea":
            return sigma0_nrl_sea(grazing_rad, frequency_hz, self.sea_state, self.polarization)
        return sigma0_constant_gamma(grazing_rad, self.gamma_db)

    def velocity_spread(self) -> float:
        if self.sigma_v is not None:
            return self.sigma_v
        return sigma_v_from_wind(self.wind_mps, "sea" if self.surface == "sea" else "land")

    def predicted_cnr_db(self, wf, hardware=None, range_m=None):
        """Radar-equation clutter-to-noise ratio per range cell (dB) at ``range_m`` (default: every bin)."""
        hw = hardware or self.hardware
        r = wf.range_axis() if range_m is None else range_m
        return surface_cnr_db(
            wf,
            hw,
            r,
            self.radar_height,
            lambda p: self.sigma0(p, C / wf.wavelength),
            None,
            self.azimuth_beamwidth_deg,
            self.azimuth_span_deg,
            self.earth,
        )

    # --- grid and texture (fixed map, evolving texture) --------------------
    def _grid(self, wf):
        key = (id(wf), wf.range_resolution, wf.max_range)
        if self._state.get("key") != key:
            r0 = self.r_min if self.r_min is not None else self.radar_height * 1.0001
            r1 = self.r_max if self.r_max is not None else min(wf.max_range, 1e9)
            if not math.isfinite(r1):
                raise ValueError("set r_max for a waveform without a maximum range")
            dr = wf.range_resolution / self.rings_per_cell
            grid = ring_grid(
                r0,
                r1,
                dr,
                self.radar_height,
                self.azimuth_span_deg,
                self.n_azimuth,
                self.earth,
                self.jitter,
                np.random.default_rng(self.seed),
            )
            fc = C / wf.wavelength
            g2 = 1.0
            if self.azimuth_beamwidth_deg is not None:
                g2 = gaussian_pattern(grid.azimuth, math.radians(self.azimuth_beamwidth_deg)) ** 2
            rcs = self.sigma0(grid.grazing, fc) * grid.area * g2
            self._state = {
                "key": key,
                "grid": grid,
                "rcs": rcs,
                "gauss": None,
                "t": None,
                "cell_size": wf.range_resolution,
                "rng": np.random.default_rng(None if self.seed is None else self.seed + 1),
            }
        return self._state

    def _texture(self, st, t0, n_cells):
        """Gamma texture per range cell, correlated in range (AR(1)) and from frame to frame."""
        res = st["cell_size"]
        corr = 3 * res if self.texture_range_corr is None else self.texture_range_corr
        rho_r = math.exp(-res / corr) if corr > 0 else 0.0
        if st["t"] is None or t0 <= st["t"]:
            # a new pass (time went back, e.g. a scenario run again): restart the texture
            # from the seed so repeated runs are bit-identical
            st["rng"] = np.random.default_rng(None if self.seed is None else self.seed + 1)
            st["gauss"] = None
        rng = st["rng"]
        g = st["gauss"]
        if g is not None and g.shape == (n_cells,):
            dt = abs(t0 - st["t"])
            rho_t = math.exp(-dt / self.texture_time_corr) if self.texture_time_corr > 0 else 0.0
            g = rho_t * g + math.sqrt(1 - rho_t**2) * _ar1_gaussian((n_cells,), {0: rho_r}, rng)
        tex, g = correlated_gamma_texture(self.shape, (n_cells,), {0: rho_r}, rng, gaussian=g)
        st["gauss"], st["t"] = g, t0
        return tex

    # --- the effect ---------------------------------------------------------
    def echo(self, wf, t0: float = 0.0, targets=None, hardware=None, rng=None) -> np.ndarray:
        """Clutter echo cube ``(n_rx, n_pulses, n_fast)``, complex, no noise.

        Amplitudes follow simulate_frame: ``sqrt(per-sample CNR)`` for complex
        ADCs, ``sqrt(2 x CNR)`` for real ones (take ``.real`` after summing).

        Statistics apply to each *range cell* (what a detector sees): the patches
        of one cell are summed into a reference sum (a complex Gaussian process,
        by the central limit theorem), and every patch of the cell is scaled by
        the same gain so that sum gets the chosen distribution: a gamma texture
        (K), or a memoryless amplitude transform (Weibull, log-normal) that keeps
        the phase and, nearly, the spectrum.
        """
        rng = np.random.default_rng(rng)
        hw = hardware or self.hardware
        if hw is None:
            raise ValueError("surface clutter needs RadarHardware (pass hardware=) for the radar equation")
        plat = self.platform_velocity if hasattr(self.platform_velocity, "antenna_velocity") else None
        t_mid = t0 + wf.dwell_time / 2
        if plat is not None and not self._state:  # lay the map at the platform's antenna height
            self.radar_height = float(plat.antenna_height(t_mid))
        st = self._grid(wf)
        grid = st["grid"]
        cnr = _per_sample_cnr(wf, hw, st["rcs"], grid.range)
        amp = np.sqrt(cnr if wf.complex_adc else 2 * cnr)
        slow = amp[:, None] * slow_time_process(
            grid.n_patches,
            _rows(wf)[0],
            _rows(wf)[1],
            wf.wavelength,
            self.velocity_spread(),
            0.0,
            self.spectrum,
            self.wind_mps,
            rng,
        )
        d = (self.distribution or "rayleigh").lower()
        if d != "rayleigh":
            cell = np.rint(grid.range / st["cell_size"]).astype(int)  # cells centred on bins
            cell -= cell.min()
            n_cells = int(cell.max()) + 1
            if d == "k":
                gain = np.sqrt(self._texture(st, t0, n_cells))[cell][:, None]
            else:
                zsum = np.zeros((n_cells, _rows(wf)[0]), dtype=complex)
                np.add.at(zsum, cell, slow)
                p = np.zeros(n_cells)
                np.add.at(p, cell, amp**2)
                z = zsum / np.sqrt(np.maximum(p, 1e-300))[:, None]
                gain = (amplitude_transform(np.abs(z), d, self.shape) / np.maximum(np.abs(z), 1e-300))[cell]
            slow = slow * gain
        v_extra = np.full(grid.n_patches, float(self.mean_v))
        if plat is not None:
            # stationary ground seen from a moving antenna: v_r = -v_antenna . u. The ring grid is
            # laid in the level frame (y = boresight's compass direction, z = up), so express the
            # antenna velocity there.
            v_lvl = np.einsum("ji,j->i", plat.level_rotation(t_mid), plat.antenna_velocity(t_mid))
            u = np.stack(
                [
                    np.sin(grid.azimuth) * np.cos(grid.elevation),
                    np.cos(grid.azimuth) * np.cos(grid.elevation),
                    np.sin(grid.elevation),
                ],
                axis=-1,
            )
            v_extra = v_extra - u @ v_lvl
        elif self.platform_velocity:
            v_extra = v_extra - self.platform_velocity * np.cos(grid.azimuth) * np.cos(grid.elevation)
        return synthesize_patches(
            wf, grid.ring_range, grid.ring, grid.azimuth, grid.elevation, slow, v_extra if np.any(v_extra) else None, t0
        )


@dataclass
class RainClutter:
    """Rain (volume) clutter filling the beam between ``r_min`` and ``r_max``.

    Each range ring holds ``n_scatterers`` sub-volumes spread over the beam; their
    total RCS per range cell is ``eta * V`` (:func:`rain_eta`, :func:`resolution_volume`).
    Amplitudes are complex Gaussian (rain is many independent drops), the
    spectrum Gaussian with mean = ``wind_radial`` (the wind's component along the
    beam, positive = away) and width from :func:`rain_sigma_v`.
    """

    rain_rate_mm_h: float = 10.0
    r_min: float = 0.0
    r_max: float | None = None
    az_beamwidth_deg: float = 30.0
    el_beamwidth_deg: float = 10.0
    wind_radial: float = 3.0
    shear_mps_per_km: float = 4.0
    turbulence_mps: float = 1.0
    sigma_v: float | None = None
    rings_per_cell: int = 2
    n_scatterers: int = 8
    seed: int | None = 0
    hardware: object = None

    def predicted_cnr_db(self, wf, hardware=None, range_m=None):
        """Radar-equation rain-to-noise ratio per range cell (dB) at ``range_m`` (default: every bin)."""
        r = wf.range_axis() if range_m is None else range_m
        return rain_cnr_db(
            wf, hardware or self.hardware, r, self.rain_rate_mm_h, self.az_beamwidth_deg, self.el_beamwidth_deg
        )

    def echo(self, wf, t0: float = 0.0, targets=None, hardware=None, rng=None) -> np.ndarray:
        """Rain echo cube ``(n_rx, n_pulses, n_fast)``, complex, no noise (amplitudes as simulate_frame)."""
        rng = np.random.default_rng(rng)
        hw = hardware or self.hardware
        if hw is None:
            raise ValueError("rain clutter needs RadarHardware (pass hardware=) for the radar equation")
        g = np.random.default_rng(self.seed)
        r1 = self.r_max if self.r_max is not None else wf.max_range
        dr = wf.range_resolution / self.rings_per_cell
        rr = np.arange(max(self.r_min, dr), r1, dr) + (g.random() - 0.5) * dr
        n = self.n_scatterers
        ring = np.repeat(np.arange(rr.size), n)
        r = rr[ring]
        th_a, th_e = math.radians(self.az_beamwidth_deg), math.radians(self.el_beamwidth_deg)
        # sub-volumes drawn from the two-way pattern G^2 = exp(-8 ln2 th^2 / th3^2), a Gaussian
        # of standard deviation th3 / sqrt(16 ln 2) = 0.300 th3 (th3 = one-way 3 dB width)
        az = g.normal(0, th_a / math.sqrt(16 * math.log(2)), r.size)
        el = g.normal(0, th_e / math.sqrt(16 * math.log(2)), r.size)
        eta = rain_eta(rain_reflectivity_z(self.rain_rate_mm_h), wf.wavelength)
        rcs = eta * resolution_volume(r, th_a, th_e, dr) / n
        cnr = _per_sample_cnr(wf, hw, rcs, r)
        amp = np.sqrt(cnr if wf.complex_adc else 2 * cnr)
        sv = (
            self.sigma_v
            if self.sigma_v is not None
            else float(np.mean(rain_sigma_v(r, th_e, self.shear_mps_per_km, self.turbulence_mps)))
        )
        slow = slow_time_process(r.size, _rows(wf)[0], _rows(wf)[1], wf.wavelength, sv, 0.0, "gaussian", rng=rng)
        return synthesize_patches(
            wf,
            rr,
            ring,
            az,
            el,
            amp[:, None] * slow,
            np.full(r.size, float(self.wind_radial)) if self.wind_radial else None,
            t0,
        )


def clutter_frame(wf, effects, hardware=None, t0: float = 0.0, noise: bool = True, rng=None) -> np.ndarray:
    """Clutter (+ optional unit-power noise) only, without targets: a handy test cube.

    Uses the same amplitude convention as :func:`radarbench.simulate_frame`.
    """
    rng = np.random.default_rng(rng)
    sig = sum(e.echo(wf, t0, None, hardware, rng) for e in effects)
    shape = wf.raw_shape
    if wf.complex_adc:
        out = sig + ((rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2) if noise else 0)
    else:
        out = np.real(sig) + (rng.standard_normal(shape) if noise else 0)
    return out
