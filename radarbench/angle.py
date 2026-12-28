"""Angle of arrival: steering vectors, Bartlett (delay-and-sum), MVDR and FFT,
for linear arrays (azimuth) and 2-D arrays (azimuth + elevation).

First principles
----------------
A plane wave arriving from azimuth ``az`` and elevation ``el`` reaches an
element at horizontal/vertical position ``(h, v)`` earlier than one at the
origin by the extra path ``h sin(az) cos(el) + v sin(el)``. That is a phase

    psi = 2 pi (h sin(az) cos(el) + v sin(el)) / lambda

The vector of those phases across all elements is the **steering vector**
``a(az, el)``. Finding the angle means asking "which ``a`` best matches the
phases I measured?" A horizontal line of elements only senses azimuth; adding
vertical extent (a 2-D array) also senses elevation, which is what places a
detection in 3-D space.

* **Bartlett / delay-and-sum** (``bartlett``): undo each candidate's phases and
  add the channels: ``P = |a^H x|^2 / N``. This *is* beamforming. Robust; its
  resolution is about ``lambda / aperture`` radians.
* **MVDR / Capon** (``mvdr``): for each direction, find the weights that keep
  gain 1 toward it while minimising all other received power:
  ``P = 1 / (a^H R^-1 a)``. Sharper peaks and deeper nulls, but needs a
  covariance ``R`` from several snapshots and is sensitive to calibration errors.
* **FFT** (``fft``, linear arrays only): with equal spacing, Bartlett on a uniform
  grid of ``sin(az)`` is exactly an FFT across channels.

Spacing wider than lambda/2 makes several angles produce the same phases
(grating lobes); angles beyond ``wf.unambiguous_angle_deg`` fold back.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .processing import parabolic_offset


def steering_vector(angles_deg, n_rx: int, spacing: float, wavelength: float) -> np.ndarray:
    """ULA steering vectors, shape ``(n_angles, n_rx)``."""
    pos = np.column_stack([np.arange(n_rx) * spacing, np.zeros(n_rx)])
    return array_steering(pos, wavelength, angles_deg)


def array_steering(positions: np.ndarray, wavelength: float, az_deg, el_deg=0.0) -> np.ndarray:
    """Steering vectors for arbitrary element positions ``(n_rx, 2)`` (h, v in metres).

    ``az_deg`` and ``el_deg`` broadcast together; result shape ``(n_dirs, n_rx)``.
    """
    az, el = np.broadcast_arrays(np.radians(np.atleast_1d(az_deg)), np.radians(np.atleast_1d(el_deg)))
    az, el = az.ravel(), el.ravel()
    path = np.outer(np.sin(az) * np.cos(el), positions[:, 0]) + np.outer(np.sin(el), positions[:, 1])
    return np.exp(1j * 2 * np.pi * path / wavelength)


def cfg_steering(wf, az_deg, el_deg=0.0) -> np.ndarray:
    """Steering vectors for the array described by waveform ``wf``."""
    return array_steering(wf.positions, wf.wavelength, az_deg, el_deg)


def _steer_one(positions: np.ndarray, wavelength: float, az_deg: float, el_deg: float) -> np.ndarray:
    """:func:`array_steering` for a single direction, shape ``(1, n_rx)``, without the work that many directions need:
    the fine search below calls it about 50 times per detection."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    path = positions[:, 0] * (math.sin(az) * math.cos(el)) + positions[:, 1] * math.sin(el)
    return np.exp(1j * 2 * np.pi * path / wavelength)[None, :]


@lru_cache(maxsize=4)
def _steering_grid(positions: bytes, wavelength: float, az_grid: bytes, el_grid: bytes):
    """Every direction of a coarse search grid, and its steering vectors. They depend on the radar and the grid only, so
    they are worked out once and not for every detection. (Bytes, because a cache needs keys that cannot change.)"""
    pos = np.frombuffer(positions).reshape(-1, 2)
    A, E = np.meshgrid(np.frombuffer(az_grid), np.frombuffer(el_grid), indexing="ij")
    out = A.ravel(), E.ravel(), array_steering(pos, wavelength, A.ravel(), E.ravel())
    for a in out:
        a.setflags(write=False)
    return out


def covariance(snapshots: np.ndarray) -> np.ndarray:
    """Sample covariance from snapshots shaped ``(n_snapshots, n_rx)``."""
    x = np.atleast_2d(snapshots)
    return x.T @ x.conj() / x.shape[0]


def bartlett_spectrum(x: np.ndarray, steering: np.ndarray) -> np.ndarray:
    """Delay-and-sum power for channel vector(s) ``x`` (..., n_rx) -> (..., n_dirs)."""
    y = np.dot(x, steering.conj().T)
    return np.abs(y) ** 2 / steering.shape[1]


def mvdr_spectrum(
    cov: np.ndarray,
    steering: np.ndarray,
    loading=1e-2,
    noise_power: float | None = None,
    n_snapshots: int | None = None,
) -> np.ndarray:
    """Capon/MVDR spectrum ``1 / (a^H (R + delta I)^-1 a)``.

    ``loading`` controls the diagonal loading ``delta`` (see :func:`diagonal_loading`):
    a float is that fraction of the average channel power (the original behaviour,
    default 1e-2); ``"auto"`` loads at 10x the estimated noise power; ``0`` turns
    loading off (needs at least as many independent snapshots as channels).
    """
    r = diagonal_loading(cov, loading, noise_power, n_snapshots)
    r_inv = np.linalg.inv(r)
    denom = np.einsum("an,nm,am->a", steering.conj(), r_inv, steering)
    return 1.0 / np.maximum(np.real(denom), 1e-30)


def diagonal_loading(
    cov: np.ndarray, loading=1e-2, noise_power: float | None = None, n_snapshots: int | None = None
) -> np.ndarray:
    """Return ``R + delta I``: the covariance with diagonal loading.

    Why it is needed (first principles). MVDR divides by the covariance: its
    weights are ``R^-1 a``. The eigenvalues of a covariance *estimated* from few
    snapshots are badly spread: the small (noise) ones come out too small and
    random, and ``R^-1`` amplifies exactly those, so the beam pattern grows
    random high sidelobes and the main beam can even cancel the wanted signal.
    With fewer snapshots than channels, ``R`` is singular and cannot be inverted
    at all. Adding ``delta`` to every eigenvalue puts a floor under them. The
    trade-off: as ``delta`` grows, ``(R + delta I)^-1 ~ I / delta`` and MVDR turns
    into the plain beamscan, losing its sharp nulls and resolution. A loading near
    the noise power (0 to 10 dB above it) keeps most of the resolution while
    fixing the small-snapshot problem (Carlson 1988; Van Trees 2002, sec. 6.6).

    ``loading``:

    * float ``f`` - ``delta = f * trace(R) / N`` (fraction of the average channel power);
    * ``"auto"`` - ``delta = 10 * sigma^2``: ``sigma^2`` is ``noise_power`` if given,
      otherwise the mean of the eigenvalues that MDL attributes to noise
      (:func:`estimate_n_sources` with ``n_snapshots``, default N). If that is
      zero (fewer snapshots than channels), falls back to ``f = 1e-2``;
    * ``("noise", factor)`` - ``delta = factor * sigma^2`` with ``sigma^2`` as for "auto".
    """
    cov = np.asarray(cov)
    n = cov.shape[0]
    avg = float(np.real(np.trace(cov))) / n
    if isinstance(loading, str) or isinstance(loading, tuple):
        if isinstance(loading, str):
            if loading != "auto":
                raise ValueError("loading must be a float, 'auto' or ('noise', factor)")
            factor = 10.0
        else:
            if len(loading) != 2 or loading[0] != "noise":
                raise ValueError("loading tuple must be ('noise', factor)")
            factor = float(loading[1])
        sigma2 = noise_power
        if sigma2 is None:
            lam = np.sort(np.real(np.linalg.eigvalsh(cov)))
            k = min(estimate_n_sources(cov, int(n_snapshots or n)), n - 1)
            sigma2 = float(np.mean(lam[: n - k]))
        delta = factor * sigma2 if sigma2 > 1e-12 * max(avg, 1e-300) else 1e-2 * avg
    else:
        delta = float(loading) * avg
    return cov + delta * np.eye(n)


def fft_angle(x: np.ndarray, wf, n_fft: int = 64, window="rect"):
    """Azimuth spectrum by FFT across channels (evenly spaced horizontal lines of antennas only).

    Returns ``(angles_deg, power)`` restricted to physically valid angles. The elements may be numbered in
    any order: an FFT assumes sample n sits n steps to the right, so the channels are first put in order of
    position (TI boards number theirs from right to left, which would otherwise mirror every angle). Any other layout
    raises ``ValueError``: an FFT would give a wrong angle."""
    from .processing import get_window

    x = np.asarray(x)
    line = _ula_order(wf.positions)
    if line is None:
        raise ValueError(
            "fft_angle needs at least two antennas, evenly spaced along one horizontal line; for unevenly "
            "spaced or 2-D arrays use estimate_angle or estimate_az_el with method='bartlett'"
        )
    if np.any(np.diff(line[0]) < 0):
        x = x[..., line[0]]
    w = get_window(window, wf.n_rx)
    spec = np.fft.fftshift(np.fft.fft(x * w, n=n_fft, axis=-1), axes=-1)
    u = (np.arange(n_fft) - n_fft // 2) / n_fft  # cycles per element
    s = u * wf.wavelength / wf.element_spacing  # sin(theta)
    valid = np.abs(s) <= 1
    return np.degrees(np.arcsin(s[valid])), np.abs(spec[..., valid]) ** 2


def peak_angle(angles_deg: np.ndarray, spectrum: np.ndarray) -> float:
    """Peak of an angle spectrum with parabolic (sub-grid) interpolation in dB."""
    i = int(np.argmax(spectrum))
    if 0 < i < len(spectrum) - 1:
        s = 10 * np.log10(np.maximum(spectrum[i - 1 : i + 2], 1e-30))
        step = angles_deg[i + 1] - angles_deg[i]
        return float(angles_deg[i] + parabolic_offset(*s) * step)
    return float(angles_deg[i])


GRID_METHODS = ("bartlett", "beamscan", "mvdr", "music", "iaa")
"""Angle methods that scan a grid of directions (work with any array geometry, 1-D or 2-D)."""
GRIDLESS_METHODS = ("root_music", "esprit", "unitary_esprit")
"""Angle methods solved in closed form (uniform linear arrays; unitary ESPRIT also on full 2-D grids)."""
ANGLE_METHODS = GRID_METHODS + ("fft",) + GRIDLESS_METHODS
"""Every name accepted by :func:`estimate_angle` / :func:`estimate_az_el`."""


def _snaps(x, snapshots):
    return np.asarray(x).reshape(1, -1) if snapshots is None else np.atleast_2d(snapshots)


def _spectrum_fn(x, method, snapshots, loading):
    """``f(steering) -> spectrum`` with the covariance work (inverse, eigenvectors) done once.

    Used to evaluate a method's spectrum at arbitrary (off-grid) angles while
    refining a peak. IAA is a whole-field fit, so its local refinement uses the
    conventional beam (for one dominant source its peak is the ML angle)."""
    if method == "bartlett":
        return lambda st: bartlett_spectrum(x, st)
    snaps = _snaps(x, snapshots)
    cov = covariance(snaps)
    if method in ("beamscan", "iaa"):
        return lambda st: beamscan_spectrum(cov, st)
    if method == "mvdr":
        r_inv = np.linalg.inv(diagonal_loading(cov, loading, n_snapshots=len(snaps)))
        return lambda st: 1.0 / np.maximum(np.real(np.einsum("an,nm,am->a", st.conj(), r_inv, st)), 1e-30)
    if method == "music":
        cov = cov + 1e-3 * np.real(np.trace(cov)) / len(cov) * np.eye(len(cov))
        en = np.linalg.eigh(cov)[1][:, :-1]
        return lambda st: 1.0 / np.maximum((np.abs(st.conj() @ en) ** 2).sum(axis=1), 1e-30)
    raise ValueError(f"method must be one of {ANGLE_METHODS}")


def _spectrum(x, steering, method, snapshots, loading, n_iter=15):
    if method == "iaa":
        return iaa_spectrum(_snaps(x, snapshots), steering, n_iter=n_iter)
    return _spectrum_fn(x, method, snapshots, loading)(steering)


_GOLD = (np.sqrt(5.0) - 1) / 2


def golden_max(f, lo: float, hi: float, tol: float = 1e-5) -> float:
    """Maximise a 1-D function on ``[lo, hi]`` by golden-section search.

    Why not a parabola through three grid samples: high-resolution spectra
    (MVDR, MUSIC at high SNR) have peaks much narrower than any practical grid
    step, so a parabola fitted to the samples is the wrong shape and leaves a
    bias that depends on where the truth falls between grid points. Golden
    section evaluates the spectrum itself at off-grid angles, shrinking the
    bracket by 0.618 per step, until it is ``tol`` wide; it only assumes a
    single peak inside the bracket (true within one grid step of the maximum).
    """
    a, b = float(lo), float(hi)
    c, d = b - _GOLD * (b - a), a + _GOLD * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - _GOLD * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLD * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


def _refine_1d(grid, spec, f_angle, lo_lim, hi_lim):
    """Grid peak, then golden-section maximisation of ``f_angle`` within one step of it."""
    i = int(np.argmax(spec))
    step = float(grid[1] - grid[0]) if len(grid) > 1 else 0.0
    if step == 0.0:
        return float(grid[i])
    lo, hi = max(grid[i] - step, lo_lim), min(grid[i] + step, hi_lim)
    return golden_max(f_angle, lo, hi, tol=1e-4 * step)


def estimate_angle(x, wf, method="bartlett", grid_deg=None, snapshots=None, loading=1e-2, *, n_iter: int = 15):
    """Estimate azimuth from a channel vector ``x`` (n_rx,), assuming elevation 0.

    Returns ``(angle_deg, grid_deg, spectrum)``. ``method`` is one of
    :data:`ANGLE_METHODS`:

    * ``"bartlett"`` - delay-and-sum on ``x`` alone; ``"beamscan"`` - the same
      conventional beamformer applied to the covariance of ``snapshots``;
    * ``"fft"`` - spatial FFT (uniform linear arrays);
    * ``"mvdr"`` - Capon, with ``loading`` (see :func:`diagonal_loading`);
    * ``"music"`` - MUSIC pseudo-spectrum for one source;
    * ``"iaa"`` - iterative adaptive approach (works from a single snapshot);
    * ``"root_music"``, ``"esprit"``, ``"unitary_esprit"`` - gridless, for uniform
      linear arrays; the returned spectrum is the MUSIC pseudo-spectrum for
      display, and other geometries fall back to grid MUSIC.

    For the covariance-based methods pass ``snapshots`` (n_snap, n_rx) from
    neighbouring cells; otherwise ``x`` alone is used.
    """
    if np.ptp(wf.positions[:, 0]) == 0:
        return 0.0, np.array([0.0]), np.array([1.0])
    if method == "fft":
        grid, spec = fft_angle(x, wf, n_fft=max(64, 8 * wf.n_rx))
        return peak_angle(grid, spec), grid, spec
    if grid_deg is None:
        lim = wf.unambiguous_angle_deg
        grid_deg = np.arange(-lim, lim + 1e-9, 0.5)
    grid_deg = np.asarray(grid_deg, dtype=float)
    if method in GRIDLESS_METHODS:
        snaps = _snaps(x, snapshots)
        spec = _spectrum(x, cfg_steering(wf, grid_deg), "music", snaps, loading)
        if _ula_order(wf.positions) is not None:
            ang = estimate_angles(snaps, wf, 1, method)
            if len(ang):
                return float(ang[0]), grid_deg, spec
        return peak_angle(grid_deg, spec), grid_deg, spec
    spec = _spectrum(x, cfg_steering(wf, grid_deg), method, snapshots, loading, n_iter)
    fn = _spectrum_fn(x, method, snapshots, loading)
    lim = float(np.max(np.abs(grid_deg)))
    ang = _refine_1d(grid_deg, spec, lambda t: float(fn(cfg_steering(wf, t))[0]), -lim, lim)
    return ang, grid_deg, spec


def estimate_az_el(
    x,
    wf,
    method="bartlett",
    az_grid=None,
    el_grid=None,
    snapshots=None,
    loading=1e-2,
    refine: bool = True,
    *,
    n_iter: int = 15,
) -> tuple[float, float]:
    """Estimate (azimuth, elevation) in degrees with a 2-D array.

    Searches a coarse 2-D grid, then refines each angle with a fine 1-D search
    through the peak (with parabolic interpolation). Falls back to azimuth-only
    when the array has no vertical extent. ``method`` is any of
    :data:`ANGLE_METHODS`; ``"unitary_esprit"`` on a full rectangular grid of
    elements is solved in closed form (:func:`unitary_esprit_2d`), other gridless
    methods fall back to a MUSIC scan on 2-D arrays.
    """
    if not wf.has_elevation:
        az, _, _ = estimate_angle(
            x, wf, "bartlett" if method == "fft" else method, az_grid, snapshots, loading, n_iter=n_iter
        )
        return az, 0.0
    if method == "fft":
        method = "bartlett"
    if method in GRIDLESS_METHODS:
        if method == "unitary_esprit" and _ura_layout(wf.positions) is not None:
            snaps = _snaps(x, snapshots)
            az_el = unitary_esprit_2d(covariance(snaps), 1, wf.positions, wf.wavelength)
            if len(az_el):
                return float(az_el[0, 0]), float(az_el[0, 1])
        method = "music"  # no closed form for this geometry: scan with MUSIC instead
    lim_a, lim_e = wf.unambiguous_angle_deg, wf.unambiguous_elevation_deg
    az_grid = np.arange(-lim_a, lim_a + 1e-9, 2.0) if az_grid is None else az_grid
    el_grid = np.arange(-lim_e, lim_e + 1e-9, 2.0) if el_grid is None else el_grid
    pos, lam = np.asarray(wf.positions, float), float(wf.wavelength)
    az_all, el_all, steering = _steering_grid(
        pos.tobytes(), lam, np.asarray(az_grid, float).tobytes(), np.asarray(el_grid, float).tobytes()
    )
    i = int(np.argmax(_spectrum(x, steering, method, snapshots, loading, n_iter)))
    az, el = float(az_all[i]), float(el_all[i])
    if refine:
        # Alternate golden-section maximisations of the method's own spectrum (IAA: the
        # conventional beam, see _spectrum_fn) along azimuth and elevation, first within
        # one coarse grid step, then within a quarter of it.
        fn = _spectrum_fn(x, method, snapshots, loading)
        da = float(az_grid[1] - az_grid[0]) if len(az_grid) > 1 else 2.0
        de = float(el_grid[1] - el_grid[0]) if len(el_grid) > 1 else 2.0
        for scale in (1.0, 0.25):
            az = golden_max(
                lambda t, el=el: float(fn(_steer_one(pos, lam, t, el))[0]),
                max(az - scale * da, -lim_a),
                min(az + scale * da, lim_a),
                1e-4,
            )
            el = golden_max(
                lambda t, az=az: float(fn(_steer_one(pos, lam, az, t))[0]),
                max(el - scale * de, -lim_e),
                min(el + scale * de, lim_e),
                1e-4,
            )
    return az, el


def range_angle_map(rd_cube, wf, grid_deg=None, doppler_bins=None):
    """Delay-and-sum range-azimuth power map (elevation 0), summed over Doppler bins.

    ``rd_cube`` is ``(n_rx, n_doppler, n_range)``. Returns ``(grid_deg, power)``
    with power shaped ``(n_angles, n_range)``.
    """
    if grid_deg is None:
        lim = wf.unambiguous_angle_deg
        grid_deg = np.arange(-lim, lim + 1e-9, 1.0)
    a = cfg_steering(wf, grid_deg)
    bins = range(rd_cube.shape[1]) if doppler_bins is None else doppler_bins
    out = np.zeros((len(grid_deg), rd_cube.shape[2]))
    for d in bins:
        out += np.abs(a.conj() @ rd_cube[:, d, :]) ** 2
    return grid_deg, out / wf.n_rx


# --------------------------------------------------------------------------
# subspace methods: MUSIC, ESPRIT, and how many sources there are
# --------------------------------------------------------------------------
#
# First principles: with K sources and N > K elements, the covariance matrix R
# has K large eigenvalues (signal + noise) and N - K small ones equal to the
# noise power. Their eigenvectors split space in two: the *signal subspace* is
# spanned by the sources' steering vectors, and the *noise subspace* is exactly
# perpendicular to every source steering vector. That geometric fact, not the
# beamwidth, sets the resolution — so subspace methods can separate sources
# much closer than lambda / aperture, given enough SNR and snapshots.


def forward_backward(cov: np.ndarray) -> np.ndarray:
    """Forward-backward averaging ``(R + J R* J) / 2`` for a ULA.

    Doubles the effective snapshots and partly decorrelates coherent sources
    (e.g. a target and its ground-bounce multipath).
    """
    j = np.eye(cov.shape[0])[::-1]
    return 0.5 * (cov + j @ cov.conj() @ j)


_forward_backward = forward_backward  # alias: some functions have a parameter of that name


def estimate_n_sources(cov: np.ndarray, n_snapshots: int) -> int:
    """Number of sources by the MDL (minimum description length) criterion.

    For each candidate K it compares how "flat" (noise-like) the N - K smallest
    eigenvalues are, against a penalty that grows with K, and picks the minimum.
    """
    lam = np.sort(np.maximum(np.real(np.linalg.eigvalsh(cov)), 1e-30))[::-1]
    n = len(lam)
    best, best_k = np.inf, 0
    for k in range(n):
        tail = lam[k:]
        ratio = np.exp(np.mean(np.log(tail))) / np.mean(tail)  # geometric / arithmetic mean
        mdl = -n_snapshots * (n - k) * np.log(ratio) + 0.5 * k * (2 * n - k) * np.log(n_snapshots)
        if mdl < best:
            best, best_k = mdl, k
    return best_k


def music_spectrum(cov: np.ndarray, steering: np.ndarray, n_sources: int) -> np.ndarray:
    """MUSIC pseudo-spectrum ``1 / ||E_n^H a||^2`` (peaks where a is perpendicular to noise space)."""
    _, vecs = np.linalg.eigh(cov)  # ascending eigenvalues
    en = vecs[:, : cov.shape[0] - n_sources]
    proj = np.abs(steering.conj() @ en) ** 2
    return 1.0 / np.maximum(proj.sum(axis=1), 1e-30)


def find_peaks_1d(grid: np.ndarray, spectrum: np.ndarray, n: int) -> np.ndarray:
    """The ``n`` largest local maxima of a spectrum, sub-grid interpolated, sorted by angle."""
    s = np.asarray(spectrum)
    idx = [i for i in range(1, len(s) - 1) if s[i] >= s[i - 1] and s[i] > s[i + 1]]
    idx = sorted(idx, key=lambda i: s[i], reverse=True)[:n]
    out = []
    for i in idx:
        y = 10 * np.log10(np.maximum(s[i - 1 : i + 2], 1e-30))
        out.append(grid[i] + parabolic_offset(*y) * (grid[1] - grid[0]))
    return np.sort(np.array(out))


def esprit(cov: np.ndarray, n_sources: int, wf) -> np.ndarray:
    """ESPRIT angles (deg) for a uniform linear array — no grid search.

    The array is split into two overlapping sub-arrays shifted by one element.
    Their signal subspaces differ only by a rotation whose eigenvalues are
    ``exp(j 2 pi d sin(theta) / lambda)``, so the angles come out in closed form.
    """
    _, vecs = np.linalg.eigh(cov)
    es = vecs[:, -n_sources:]
    e1, e2 = es[:-1], es[1:]
    phi = np.linalg.lstsq(e1, e2, rcond=None)[0]
    psi = np.angle(np.linalg.eigvals(phi))
    s = np.clip(psi * wf.wavelength / (2 * np.pi * wf.element_spacing), -1, 1)
    return np.sort(np.degrees(np.arcsin(s)))


def array_pattern(wf, az_deg, weights=None, steer_deg: float = 0.0, el_deg: float = 0.0) -> np.ndarray:
    """Normalised beam pattern (dB) of the receive array steered to ``steer_deg``.

    ``weights`` is a taper (name such as 'taylor' or an array) applied across
    elements; it lowers sidelobes and widens the main beam, exactly as a window
    does for an FFT.
    """
    from .processing import get_window

    n = wf.n_rx
    w = get_window(weights, n) if weights is None or isinstance(weights, (str, tuple)) else np.asarray(weights)
    a0 = cfg_steering(wf, steer_deg, el_deg)[0] * w
    a = cfg_steering(wf, az_deg, el_deg)
    p = np.abs(a.conj() @ a0) ** 2
    return 10 * np.log10(np.maximum(p / p.max(), 1e-30))


# --------------------------------------------------------------------------
# v2: beamscan, root-MUSIC, unitary ESPRIT, IAA, spatial smoothing, CRB
# --------------------------------------------------------------------------
#
# All methods below are re-derived from the textbook / paper equations
# (Van Trees, *Optimum Array Processing*, 2002; Barabell 1983; Haardt & Nossek
# 1995; Zoltowski, Haardt & Mathews 1996; Yardibi et al. 2010; Shan, Wax &
# Kailath 1985; Stoica & Nehorai 1989/1990). docs/angle_finding.md explains each
# one from first principles.


def beamscan_spectrum(cov: np.ndarray, steering: np.ndarray) -> np.ndarray:
    """Conventional (beamscan) spectrum ``a^H R a / N`` from a covariance matrix.

    This is delay-and-sum beamforming averaged over snapshots: steer a beam to
    each direction and measure the mean output power. With one snapshot it is
    exactly :func:`bartlett_spectrum`. Two sources closer than about one
    beamwidth (``lambda / aperture``) merge into one peak, however high the SNR.
    """
    p = np.einsum("an,nm,am->a", steering.conj(), cov, steering)
    return np.maximum(np.real(p), 0.0) / steering.shape[1]


def spatial_smoothing(cov: np.ndarray, subarray_size: int, forward_backward: bool = True) -> np.ndarray:
    """Spatially smoothed covariance of a uniform linear array, ``(L, L)``.

    Why: two *coherent* sources (a target and its multipath bounce, or two
    scatterers lit by the same pulse) have a fixed phase relation, so together
    they act like ONE source with a strange steering vector. The covariance then
    has a single signal eigenvalue and subspace methods find one wrong angle.

    Fix (Shan, Wax & Kailath 1985): slide an ``L``-element sub-array along the
    ``N``-element array and average the ``P = N - L + 1`` sub-array covariances.
    Each shift multiplies every source by its own phase ramp
    ``exp(j k d sin(theta_i))``; because the sources sit at different angles,
    those phases differ from shift to shift and the average decorrelates them,
    restoring one signal eigenvalue per source. Forward-backward averaging
    (Pillai & Kwon 1989) doubles the number of effective sub-arrays. Up to ``P``
    coherent sources are resolved (``2 P`` with forward-backward, while ``L > K``).
    Price: the effective aperture shrinks from ``N`` to ``L`` elements.

    The result is the covariance of an ``L``-element ULA with the same spacing.
    """
    cov = np.asarray(cov)
    n = cov.shape[0]
    L = int(subarray_size)
    if not 1 <= L <= n:
        raise ValueError(f"subarray_size must be between 1 and {n}")
    p = n - L + 1
    r = sum(cov[i : i + L, i : i + L] for i in range(p)) / p
    return _forward_backward(r) if forward_backward else r


def default_subarray_size(n_elements: int, n_sources: int) -> int:
    """A reasonable smoothing sub-array length: about 2/3 of the array (keeps most
    of the aperture) but short enough that there are at least ``n_sources``
    sub-arrays, and always longer than ``n_sources``."""
    return int(max(n_sources + 1, min(n_elements - n_sources + 1, (2 * n_elements) // 3 + 1)))


def _ula_order(positions, rtol: float = 1e-6):
    """``(order, spacing)`` if the elements form a uniform horizontal line, else None.

    ``order`` sorts the elements left to right, so covariances built in any element
    order can be rearranged into the Toeplitz form that root-MUSIC / ESPRIT need.
    """
    pos = np.asarray(positions, dtype=float).reshape(len(positions), -1)
    if pos.shape[0] < 2 or (pos.shape[1] > 1 and np.ptp(pos[:, 1]) > 0):
        return None
    order = np.argsort(pos[:, 0], kind="stable")
    dx = np.diff(pos[order, 0])
    if dx[0] <= 0 or not np.allclose(dx, dx[0], rtol=rtol, atol=1e-12):
        return None
    return order, float(dx[0])


def _ura_layout(positions, rtol: float = 1e-6):
    """``(order, n_h, n_v, d_h, d_v)`` for a full rectangular grid of elements, else None.

    ``order`` lists the elements so that index = ``ih * n_v + iv`` (horizontal
    column major), i.e. the steering vector is ``a_h(u) kron a_v(v)``.
    """
    pos = np.asarray(positions, dtype=float).reshape(-1, 2)
    xs, ys = np.unique(np.round(pos[:, 0], 9)), np.unique(np.round(pos[:, 1], 9))
    n_h, n_v = len(xs), len(ys)
    if n_h < 2 or n_v < 2 or n_h * n_v != len(pos):
        return None
    for v in (xs, ys):
        dv = np.diff(v)
        if not np.allclose(dv, dv[0], rtol=rtol, atol=1e-9):
            return None
    ih = np.searchsorted(xs, np.round(pos[:, 0], 9))
    iv = np.searchsorted(ys, np.round(pos[:, 1], 9))
    idx = ih * n_v + iv
    if len(np.unique(idx)) != len(pos):
        return None
    order = np.empty(len(pos), dtype=int)
    order[idx] = np.arange(len(pos))
    return order, n_h, n_v, float(xs[1] - xs[0]), float(ys[1] - ys[0])


def _spacing_wavelength(wf_or_spacing, wavelength=None):
    if wavelength is not None:
        return float(wf_or_spacing), float(wavelength)
    ula = _ula_order(wf_or_spacing.positions)
    d = ula[1] if ula is not None else wf_or_spacing.element_spacing
    return float(d), float(wf_or_spacing.wavelength)


def _phase_to_deg(psi, d, wavelength):
    """Inter-element phase ``psi = k d sin(theta)`` -> angle in degrees."""
    s = np.asarray(psi) * wavelength / (2 * np.pi * d)
    return np.degrees(np.arcsin(np.clip(s, -1, 1)))


def root_music(
    cov: np.ndarray, n_sources: int, wf=None, *, spacing: float | None = None, wavelength: float | None = None
) -> np.ndarray:
    """Root-MUSIC angles (deg, sorted) for a uniform linear array (Barabell 1983).

    MUSIC looks for directions whose steering vector is perpendicular to the
    noise subspace, i.e. where ``a^H E_n E_n^H a = 0``. For a ULA the steering
    vector is a list of powers of one complex number, ``a = [1, z, z^2, ...]``
    with ``z = exp(j k d sin(theta))``, so that expression is a *polynomial* in
    ``z`` (coefficients = sums along the diagonals of ``C = E_n E_n^H``). Instead
    of scanning a grid we take its roots: each source gives a root on (or, with
    noise, near) the unit circle, whose phase is ``k d sin(theta)``. No grid
    means no grid error, and the radial error of a root does not move the angle,
    which makes root-MUSIC slightly more accurate than spectral MUSIC at low SNR.

    ``cov`` must be in left-to-right element order (``esprit``'s convention); pass
    ``wf`` (spacing and wavelength are read from it) or ``spacing`` + ``wavelength``.
    """
    cov = np.asarray(cov)
    n = cov.shape[0]
    d, lam = (spacing, wavelength) if wf is None else _spacing_wavelength(wf)
    if not 0 < n_sources < n:
        raise ValueError("need 0 < n_sources < number of elements")
    _, vecs = np.linalg.eigh(cov)
    en = vecs[:, : n - n_sources]
    c = en @ en.conj().T
    # a^H C a = sum_k z^k * (sum of the k-th super-diagonal of C), k = -(n-1)..(n-1)
    coeffs = np.array([np.trace(c, offset=k) for k in range(n - 1, -n, -1)])
    roots = np.roots(coeffs)
    roots = roots[np.abs(roots) <= 1.0 + 1e-9]  # roots come in pairs (z, 1/z*): keep the inner one
    roots = roots[np.argsort(np.abs(1.0 - np.abs(roots)))][:n_sources]
    return np.sort(_phase_to_deg(np.angle(roots), d, lam))


def _unitary_q(n: int) -> np.ndarray:
    """Sparse unitary matrix ``Q_n`` with ``Pi Q_n* = Q_n`` (left-Pi-real); it maps
    each centro-Hermitian matrix to a real one (Haardt & Nossek 1995)."""
    m = n // 2
    eye, ex = np.eye(m), np.eye(m)[::-1]
    if n % 2 == 0:
        return np.block([[eye, 1j * eye], [ex, -1j * ex]]) / np.sqrt(2)
    z = np.zeros((m, 1))
    return np.block([[eye, z, 1j * eye], [z.T, np.sqrt(2) * np.ones((1, 1)), z.T], [ex, z, -1j * ex]]) / np.sqrt(2)


def _unitary_signal_subspace(cov, q, n_sources):
    j = np.eye(cov.shape[0])[::-1]
    r_fb = 0.5 * (cov + j @ cov.conj() @ j)
    t = np.real(q.conj().T @ r_fb @ q)  # real symmetric: all the work is in real arithmetic
    _, vecs = np.linalg.eigh(t)
    return vecs[:, -n_sources:]


def _selection_pair(q_left, j2, q_right):
    k = q_left.conj().T @ j2 @ q_right
    return 2 * np.real(k), 2 * np.imag(k)


def unitary_esprit(
    cov: np.ndarray, n_sources: int, wf=None, *, spacing: float | None = None, wavelength: float | None = None
) -> np.ndarray:
    """Unitary ESPRIT angles (deg, sorted) for a uniform linear array.

    ESPRIT uses the fact that the array minus its last element and the array
    minus its first element see every source with the same amplitude, apart
    from a phase step ``exp(j k d sin(theta))`` per source. Unitary ESPRIT
    (Haardt & Nossek 1995) first applies forward-backward averaging and a
    fixed unitary transform that makes the covariance *real*; the rotational
    invariance then becomes ``K1 E Y = K2 E Y``-style real equations whose
    eigenvalues are ``tan(psi / 2)``. Benefits over plain ESPRIT: about 4x
    less arithmetic (real instead of complex), the forward-backward
    averaging for free (it decorrelates pairs of coherent sources), and the
    estimates always come out exactly on the unit circle (real eigenvalues).
    """
    cov = np.asarray(cov)
    n = cov.shape[0]
    d, lam = (spacing, wavelength) if wf is None else _spacing_wavelength(wf)
    if not 0 < n_sources < n:
        raise ValueError("need 0 < n_sources < number of elements")
    es = _unitary_signal_subspace(cov, _unitary_q(n), n_sources)
    k1, k2 = _selection_pair(_unitary_q(n - 1), np.eye(n)[1:], _unitary_q(n))
    y = np.linalg.lstsq(k1 @ es, k2 @ es, rcond=None)[0]
    omega = np.real(np.linalg.eigvals(y))
    return np.sort(_phase_to_deg(2 * np.arctan(omega), d, lam))


def unitary_esprit_2d(cov: np.ndarray, n_sources: int, positions, wavelength: float) -> np.ndarray:
    """2-D unitary ESPRIT for a full rectangular grid of elements (Zoltowski, Haardt & Mathews 1996).

    Returns ``(n_sources, 2)`` rows of ``(azimuth_deg, elevation_deg)``.

    The grid has two shift invariances: one column to the right multiplies a
    source by ``exp(j mu_u)``, ``mu_u = k d_h sin(az) cos(el)``; one row up by
    ``exp(j mu_v)``, ``mu_v = k d_v sin(el)``. Each gives a real matrix ``Y_u``,
    ``Y_v`` exactly as in :func:`unitary_esprit`. They share eigenvectors, so the
    eigenvalues of the complex matrix ``Y_u + j Y_v`` are
    ``tan(mu_u / 2) + j tan(mu_v / 2)``: the real and imaginary parts give the two
    angles of the *same* source, paired automatically.
    ``cov`` may be in any element order; it is rearranged using ``positions``.
    """
    lay = _ura_layout(positions)
    if lay is None:
        raise ValueError("unitary_esprit_2d needs a full rectangular grid of elements")
    order, n_h, n_v, d_h, d_v = lay
    cov = np.asarray(cov)[np.ix_(order, order)]
    q = np.kron(_unitary_q(n_h), _unitary_q(n_v))
    es = _unitary_signal_subspace(cov, q, n_sources)
    ku1, ku2 = _selection_pair(np.kron(_unitary_q(n_h - 1), _unitary_q(n_v)), np.kron(np.eye(n_h)[1:], np.eye(n_v)), q)
    kv1, kv2 = _selection_pair(np.kron(_unitary_q(n_h), _unitary_q(n_v - 1)), np.kron(np.eye(n_h), np.eye(n_v)[1:]), q)
    yu = np.linalg.lstsq(ku1 @ es, ku2 @ es, rcond=None)[0]
    yv = np.linalg.lstsq(kv1 @ es, kv2 @ es, rcond=None)[0]
    lam = np.linalg.eigvals(yu + 1j * yv)
    k = 2 * np.pi / wavelength
    u = 2 * np.arctan(lam.real) / (k * d_h)  # sin(az) cos(el)
    v = np.clip(2 * np.arctan(lam.imag) / (k * d_v), -1, 1)  # sin(el)
    el = np.arcsin(v)
    az = np.arcsin(np.clip(u / np.maximum(np.cos(el), 1e-12), -1, 1))
    out = np.column_stack([np.degrees(az), np.degrees(el)])
    return out[np.argsort(out[:, 0])]


def iaa_spectrum(snapshots: np.ndarray, steering: np.ndarray, n_iter: int = 15, tol: float = 1e-4) -> np.ndarray:
    """Iterative adaptive approach (IAA) power spectrum (Yardibi et al. 2010).

    ``snapshots`` is ``(n_snap, n_rx)`` and may hold a **single** snapshot;
    ``steering`` is ``(n_dirs, n_rx)`` and should cover the whole field of view.
    Returns the estimated power arriving from each direction.

    Why it works with one snapshot: MVDR needs the covariance ``R`` of the
    *interference plus noise*, normally averaged from many snapshots. IAA builds
    ``R`` from its own current picture of the scene instead,
    ``R = sum_k P_k a_k a_k^H`` (every grid direction, weighted by its estimated
    power), then re-estimates each direction's amplitude with the MVDR-like
    weighted least-squares fit ``s_k = a_k^H R^-1 y / (a_k^H R^-1 a_k)``, and
    repeats. Starting from the beamscan picture, each pass suppresses the
    sidelobes of strong sources that were smearing over weak ones, so peaks
    sharpen to well below a beamwidth. It needs no source count, no
    snapshot averaging and works for coherent sources. Cost: one N x N
    inverse per iteration, plus a full-field grid.
    """
    y = np.atleast_2d(np.asarray(snapshots)).T  # (N, M)
    a = np.asarray(steering).T  # (N, K)
    n, m = y.shape
    aa = np.real(np.sum(np.abs(a) ** 2, axis=0))
    p = np.mean(np.abs(a.conj().T @ y) ** 2, axis=1) / aa**2  # beamscan start
    eye = np.eye(n)
    for _ in range(int(n_iter)):
        r = (a * p) @ a.conj().T
        r = r + 1e-10 * max(float(np.real(np.trace(r))) / n, 1e-300) * eye
        ria = np.linalg.solve(r, a)  # R^-1 a_k, all k at once
        den = np.real(np.sum(a.conj() * ria, axis=0))
        s = (ria.conj().T @ y) / np.maximum(den, 1e-300)[:, None]
        p_new = np.mean(np.abs(s) ** 2, axis=1)
        done = np.sum(np.abs(p_new - p)) <= tol * np.sum(p)
        p = p_new
        if done:
            break
    return p


def estimate_angles(
    snapshots,
    wf,
    n_sources: int,
    method: str = "root_music",
    *,
    grid_deg=None,
    smoothing: int | bool | None = None,
    forward_backward: bool = False,
    loading=1e-2,
    n_iter: int = 15,
    refine: bool = False,
) -> np.ndarray:
    """Angles (deg, sorted) of ``n_sources`` sources from array snapshots.

    ``snapshots`` is ``(n_snap, n_rx)`` (one row = one channel vector; a single
    ``(n_rx,)`` vector is allowed). ``method``: ``"beamscan"``, ``"mvdr"``,
    ``"music"``, ``"iaa"`` (grid search, the ``n_sources`` highest peaks) or
    ``"root_music"``, ``"esprit"``, ``"unitary_esprit"`` (closed form).

    ``smoothing`` (uniform linear arrays): a sub-array length ``L``, or ``True``
    for :func:`default_subarray_size`, to decorrelate coherent sources with
    :func:`spatial_smoothing` (forward-backward included). ``forward_backward``
    alone applies only :func:`forward_backward`. IAA ignores both (it does not need them).
    ``refine=True`` polishes the result of any method with :func:`ml_refine`
    (deterministic maximum likelihood started from the method's answer, and also
    from "split" starts that undo a merged peak; the best-fitting result is kept,
    see :func:`_ml_refine_best`);
    recommended with IAA, whose peaks for sources closer than a beamwidth are
    pulled toward each other, and with ESPRIT (about 1.3x the CRB on its own).
    Beamscan peaks more than :data:`BEAMSCAN_SIDELOBE_DB` below the strongest are
    discarded as possible sidelobes.
    Fewer peaks than ``n_sources`` may be returned when the spectrum has fewer
    (that is what "not resolved" looks like).

    Ported methods (:data:`PORTED_METHODS`, uniform linear arrays; each verified against its library,
    docs/validation.md section 11): ``"doatools_bartlett"``, ``"doatools_mvdr"``, ``"doatools_music"``,
    ``"min_norm"`` (grid search with doatools' peak picking), ``"doatools_root_music"``,
    ``"doatools_esprit"`` (least squares with row weights), ``"esprit_tls"`` (total least squares),
    ``"cml"``, ``"aml"``, ``"wsf"`` (maximum-likelihood-type searches started from root-MUSIC) from
    doatools.py; ``"clean_sc"`` from Acoular; ``"srp_phat"`` from pyroomacoustics.
    """
    x = np.atleast_2d(np.asarray(snapshots))
    cov = covariance(x)
    ula = _ula_order(wf.positions)
    if ula is not None:
        order, d = ula
        cov = cov[np.ix_(order, order)]
        x = x[:, order]
    lam = wf.wavelength
    n = cov.shape[0]
    if smoothing and method != "iaa":
        if ula is None:
            raise ValueError("spatial smoothing needs a uniform linear array")
        L = default_subarray_size(n, n_sources) if smoothing is True else int(smoothing)
        cov, n = spatial_smoothing(cov, L, True), L
    elif forward_backward and method != "iaa":
        if ula is None:
            raise ValueError("forward-backward averaging needs a uniform linear array")
        cov = _forward_backward(cov)
    if method in PORTED_METHODS:
        if ula is None:
            raise ValueError(f"{method} (a ported method) needs a uniform linear array")
        if grid_deg is None:
            lim = wf.unambiguous_angle_deg
            grid_deg = np.arange(-lim, lim + 1e-9, 0.1)
        est = _ported_angles(method, x, cov, n, d, lam, n_sources, np.asarray(grid_deg, dtype=float))
        return _ml_refine_best(snapshots, wf, est) if refine and len(est) else est
    if method in GRIDLESS_METHODS:
        if ula is None:
            raise ValueError(f"{method} needs a uniform linear array; use 'music' or 'iaa' for this geometry")
        fn = {"root_music": root_music, "unitary_esprit": unitary_esprit}.get(method)
        if fn is not None:
            est = fn(cov, n_sources, spacing=d, wavelength=lam)
        else:
            est = esprit(cov, n_sources, _SimpleULA(n, d, lam))
        return _ml_refine_best(snapshots, wf, est) if refine and len(est) else est
    if grid_deg is None:
        lim = wf.unambiguous_angle_deg
        grid_deg = np.arange(-lim, lim + 1e-9, 0.1)
    grid_deg = np.asarray(grid_deg, dtype=float)
    if ula is not None:
        steer = steering_vector(grid_deg, n, d, lam)
    else:
        steer = cfg_steering(wf, grid_deg)
    if method == "beamscan" or method == "bartlett":
        spec = beamscan_spectrum(cov, steer)
    elif method == "mvdr":
        spec = mvdr_spectrum(cov, steer, loading, n_snapshots=len(x))
    elif method == "music":
        spec = music_spectrum(cov, steer, n_sources)
    elif method == "iaa":
        spec = iaa_spectrum(x, steer if ula is None else steering_vector(grid_deg, x.shape[1], d, lam), n_iter)
    else:
        raise ValueError(
            "method must be one of 'beamscan', 'mvdr', 'music', 'iaa', 'root_music', "
            f"'esprit', 'unitary_esprit', or a ported method {PORTED_METHODS}"
        )
    peaks = find_peaks_1d(grid_deg, spec, n_sources)
    if method in ("beamscan", "bartlett") and len(peaks) > 1:
        # A uniform array's highest sidelobe is ~13 dB below its main lobe, so a beamscan
        # peak weaker than that cannot be told apart from a sidelobe: drop it (a genuinely
        # weaker source is masked too - an inherent limit of the conventional beam).
        level = np.interp(peaks, grid_deg, spec)
        peaks = peaks[level >= level.max() * 10 ** (-BEAMSCAN_SIDELOBE_DB / 10)]
    return _ml_refine_best(snapshots, wf, peaks) if refine and len(peaks) else peaks


PORTED_METHODS = (
    "doatools_bartlett",
    "doatools_mvdr",
    "doatools_music",
    "min_norm",
    "doatools_root_music",
    "doatools_esprit",
    "esprit_tls",
    "cml",
    "aml",
    "wsf",
    "clean_sc",
    "srp_phat",
)
"""Methods ported from published libraries, accepted by :func:`estimate_angles` (uniform linear arrays):
doatools.py (MIT; :mod:`radarbench.angle_doatools`), Acoular (BSD-3; ``"clean_sc"``,
:mod:`radarbench.angle_cleansc`) and pyroomacoustics (MIT; ``"srp_phat"``, :mod:`radarbench.angle_srp`).
docs/validation.md (section 11) shows each gives its library's answers."""


def _ported_angles(method, x, cov, n, d, lam, n_sources, grid_deg) -> np.ndarray:
    """Angles (deg, sorted) by a ported method; ``cov`` (n x n, left-to-right order, smoothed if asked),
    ``x`` the (reordered) snapshots, ``d`` the spacing, ``lam`` the wavelength."""
    from . import angle_doatools as dt

    loc = dt.ula_locations(n, d)
    grid = np.radians(grid_deg)
    k = int(n_sources)

    def spec(f):
        ok, est = dt.spectrum_estimate(f, loc, lam, k, grid=grid)
        return np.degrees(est) if ok else np.array([])

    if method == "doatools_bartlett":
        return spec(lambda A: dt.f_bartlett(A, cov))
    if method == "doatools_mvdr":
        return spec(lambda A: dt.f_mvdr(A, cov))
    if method == "doatools_music":
        en = dt.get_noise_subspace(cov, k)
        return spec(lambda A: dt.f_music(A, en))
    if method == "min_norm":
        return spec(lambda A: dt.min_norm_spectrum(A, cov, k))
    if method in ("doatools_root_music", "doatools_esprit", "esprit_tls"):
        if method == "doatools_root_music":
            ok, est = dt.root_music_1d(cov, k, lam, d)
        else:
            ok, est = dt.esprit_1d(cov, k, lam, d, formulation="tls" if method == "esprit_tls" else "ls")
        if not ok:
            return np.array([])
        est = np.degrees(np.asarray(est, dtype=float))
        return np.sort(est[np.isfinite(est)])
    if method in ("cml", "aml", "wsf"):
        # Starting angles (doatools leaves the start to the user): root-MUSIC on the same covariance,
        # or ESPRIT if root-MUSIC finds too few roots or roots off the unit circle's valid range.
        ok, x0 = dt.root_music_1d(cov, k, lam, d)
        if not ok or not np.all(np.isfinite(x0)):
            x0 = dt.esprit_1d(cov, k, lam, d)[1]
            x0 = np.where(np.isfinite(x0), x0, 0.0)
        fn = {"cml": dt.cml_estimate, "aml": dt.aml_estimate, "wsf": dt.wsf_estimate}[method]
        ok, est = fn(cov, x0, loc, lam)
        return np.sort(np.degrees(est)) if ok else np.array([])
    steer = steering_vector(grid_deg, n, d, lam)
    if method == "clean_sc":
        from .angle_cleansc import clean_sc_angles

        return clean_sc_angles(cov, steer / n, grid_deg, k)
    if method == "srp_phat":
        from .angle_srp import srp_phat_spectrum

        if x.shape[1] != n:
            raise ValueError("srp_phat works on the snapshots: spatial smoothing does not apply")
        return find_peaks_1d(grid_deg, srp_phat_spectrum(x, steer), k)
    raise ValueError(f"unknown ported method {method!r}")


def ml_residual(snapshots, wf, angles_deg) -> float:
    """Deterministic maximum-likelihood cost of a set of source angles.

    The received power the angles *cannot* explain: ``trace(P_perp(A) R)``, where
    ``A`` holds their steering vectors and ``P_perp(A)`` removes everything in the
    span of ``A``. Smaller is a better fit; :func:`ml_refine` minimises it.
    """
    r = covariance(np.atleast_2d(np.asarray(snapshots)))
    return _ml_cost(r, wf, np.atleast_1d(np.asarray(angles_deg, dtype=float)))


def _ml_cost(r, wf, angles):
    a = cfg_steering(wf, angles).T  # (N, K)
    q, _ = np.linalg.qr(a)
    return float(np.real(np.trace(r)) - np.real(np.einsum("nk,nm,mk->", q.conj(), r, q)))


def _ml_refine_best(snapshots, wf, init_deg) -> np.ndarray:
    """:func:`ml_refine` from the method's answer AND from "split" starts; keep the best fit.

    Why: two sources closer than a beamwidth often show up in a spectrum (IAA,
    MUSIC) as ONE merged peak in the middle, plus a spurious second peak from
    noise or a sidelobe far away. ML refinement only searches locally, so started
    from that answer it keeps the spurious angle. A "split" start replaces one
    answer by two angles a quarter beamwidth either side of another answer (where
    a merged pair would be). All starts are refined, and the one whose angles
    leave the least unexplained power (:func:`ml_residual`) wins - the
    maximum-likelihood choice, so a genuinely distant second source still wins
    when it explains the data better.
    """
    th = np.sort(np.asarray(init_deg, dtype=float))
    starts = [th]
    if len(th) >= 2:
        bw = wf.angle_resolution_deg if np.isfinite(wf.angle_resolution_deg) else 5.0
        lim = wf.unambiguous_angle_deg
        r = covariance(np.atleast_2d(np.asarray(snapshots)))
        for i in range(len(th)):
            others = [j for j in range(len(th)) if j != i]
            # drop the other answer that explains least (its removal raises the cost least)
            drop = min(others, key=lambda j: _ml_cost(r, wf, np.delete(th, j)))
            keep = np.delete(th, [i, drop])
            split = np.clip(th[i] + np.array([-0.25, 0.25]) * bw, -lim, lim)
            starts.append(np.sort(np.r_[keep, split]))
    best, best_cost = None, np.inf
    for s0 in starts:
        est = ml_refine(snapshots, wf, s0)
        c = ml_residual(snapshots, wf, est)
        if c < best_cost - 1e-12 * abs(best_cost if np.isfinite(best_cost) else 1.0):
            best, best_cost = est, c
    return best


def ml_refine(snapshots, wf, init_deg, n_sweeps: int = 4, half_width_deg: float | None = None) -> np.ndarray:
    """Refine starting angles to the deterministic maximum-likelihood estimate.

    With white Gaussian noise, the most likely angles are those whose steering
    vectors, taken together, explain the most received energy: they minimise
    ``trace(P_perp(A) R)``, the power left over after projecting the data onto
    the span of ``A = [a(theta_1) ... a(theta_K)]``. That K-dimensional search is
    done by *alternating projection* (Ziskind & Wax 1988): hold all angles but
    one fixed, search that one on a fine local grid (parabolic sub-grid
    interpolation), move to the next, and repeat for ``n_sweeps``.

    Why: grid methods such as IAA find the right *number* of sources and roughly
    where they are, but their peaks for close sources are pulled toward each
    other (each peak still contains a little of its neighbour). ML has no such
    bias and reaches the Cramer-Rao bound at high SNR, even from one snapshot,
    but it needs a good start (it is a non-convex search). IAA + ML gives both.
    """
    x = np.atleast_2d(np.asarray(snapshots))
    r = covariance(x)
    th = np.sort(np.asarray(init_deg, dtype=float)).copy()
    if len(th) == 0:
        return th
    bw = wf.angle_resolution_deg if np.isfinite(wf.angle_resolution_deg) else 5.0
    hw = 0.5 * bw if half_width_deg is None else half_width_deg
    lim = wf.unambiguous_angle_deg

    def residual(angles):
        return _ml_cost(r, wf, angles)

    for sweep in range(int(n_sweeps)):  # coarse: one angle at a time
        step = hw / (10 * 2**sweep)
        for k in range(len(th)):
            grid = np.clip(th[k] + np.arange(-10, 11) * step, -lim, lim)
            cost = np.array([residual(np.r_[th[:k], g, th[k + 1 :]]) for g in grid])
            i = int(np.argmin(cost))
            th[k] = grid[i]
            if 0 < i < len(grid) - 1:
                th[k] += parabolic_offset(-cost[i - 1], -cost[i], -cost[i + 1]) * step
    # fine: joint Newton steps. Close sources are strongly coupled (moving one
    # changes the best position of the other), which one-at-a-time search follows
    # only slowly; a Newton step on all angles together jumps along that valley.
    h = 1e-3 * max(hw, 1e-3)
    kk = len(th)
    f0 = residual(th)
    for _ in range(30):
        eye = np.eye(kk) * h
        grad = np.array([(residual(th + eye[i]) - residual(th - eye[i])) / (2 * h) for i in range(kk)])
        hess = np.empty((kk, kk))
        for i in range(kk):
            for j in range(i, kk):
                hess[i, j] = hess[j, i] = (
                    residual(th + eye[i] + eye[j])
                    - residual(th + eye[i] - eye[j])
                    - residual(th - eye[i] + eye[j])
                    + residual(th - eye[i] - eye[j])
                ) / (4 * h * h)
        try:
            w, v = np.linalg.eigh(hess)
            step_vec = -(v / np.maximum(w, 1e-12 * max(abs(w).max(), 1e-300))) @ (v.T @ grad)
        except np.linalg.LinAlgError:
            break
        step_vec = np.clip(step_vec, -hw, hw)
        t = 1.0
        while t > 1e-4:
            cand = np.clip(th + t * step_vec, -lim, lim)
            fc = residual(cand)
            if fc < f0:
                break
            t *= 0.5
        else:
            break
        moved = np.max(np.abs(cand - th))
        th, f0 = cand, fc
        if moved < 1e-6:
            break
    return np.sort(th)


BEAMSCAN_SIDELOBE_DB = 13.0
"""Peaks of a beamscan spectrum more than this far below the strongest are treated as sidelobes."""


class _SimpleULA:
    """Minimal stand-in for a waveform (spacing + wavelength) used after smoothing."""

    def __init__(self, n, spacing, wavelength):
        self.n_rx, self.element_spacing, self.wavelength = n, spacing, wavelength
        self.positions = np.column_stack([np.arange(n) * spacing, np.zeros(n)])


# --------------------------------------------------------------------------
# Cramer-Rao bound: the best accuracy any unbiased estimator can reach
# --------------------------------------------------------------------------


def crb_angle_deg(
    positions,
    wavelength: float,
    angles_deg,
    snr_db,
    n_snapshots: int = 1,
    model: str = "deterministic",
    source_cov=None,
) -> np.ndarray:
    """Cramer-Rao bound on azimuth: smallest possible 1-sigma error (deg) per source.

    Parameters
    ----------
    positions : array ``(n,)`` or ``(n, 2)``
        Element positions in metres (horizontal; a vertical column is ignored).
    angles_deg : float or sequence
        True source azimuths.
    snr_db : float or sequence
        Per-element, per-snapshot SNR of each source (power / noise power).
    n_snapshots : int
        Number of independent snapshots ``M``.
    model : "deterministic" or "stochastic"
        *deterministic* (conditional) treats the source waveforms as unknown fixed
        numbers; *stochastic* treats them as Gaussian random. They agree at high
        SNR; the stochastic bound is larger by about ``1 + 1 / (N * SNR)`` for
        one source.
    source_cov : optional ``(K, K)``
        Source covariance (normalised to noise power). Default: uncorrelated,
        ``diag(10**(snr_db/10))``. A singular one (coherent sources) is allowed
        for the deterministic model only if it stays full rank.

    Notes
    -----
    First principles: the phase across the array is ``k x_n sin(theta)``. A small
    change of angle changes element ``n``'s phase in proportion to its position;
    noise hides small phase changes, so the bound is
    ``var >= 1 / (2 M SNR k^2 cos^2(theta) sum (x_n - mean x)^2)`` for one source
    (deterministic model). It falls as 1/SNR, 1/M, and 1/aperture^2 (actually
    ``N^3`` for a ULA, because both the number of elements and their spread grow).
    For several sources the general matrix form is used (Stoica & Nehorai 1989,
    1990):

    ``CRB_det = 1/(2M) [Re{(D^H P_A_perp D) .* P^T}]^-1``
    ``CRB_sto = 1/(2M) [Re{(D^H P_A_perp D) .* (P A^H R^-1 A P)^T}]^-1``

    with ``D = d a / d theta`` and ``P_A_perp`` the projector onto what the
    steering vectors cannot explain: a second source close by "explains away"
    part of the phase slope, which is why the bound grows as sources approach.
    """
    pos = np.asarray(positions, dtype=float)
    x = pos[:, 0] if pos.ndim == 2 else pos
    th = np.radians(np.atleast_1d(np.asarray(angles_deg, dtype=float)))
    kk = len(th)
    snr = np.broadcast_to(10 ** (np.asarray(snr_db, dtype=float) / 10), (kk,))
    k = 2 * np.pi / wavelength
    a = np.exp(1j * k * np.outer(x, np.sin(th)))  # (N, K)
    dmat = 1j * k * x[:, None] * np.cos(th)[None, :] * a
    p = np.diag(snr).astype(complex) if source_cov is None else np.asarray(source_cov, dtype=complex)
    n = len(x)
    proj = np.eye(n) - a @ np.linalg.pinv(a)
    h = dmat.conj().T @ proj @ dmat
    if model == "deterministic":
        w = p
    elif model == "stochastic":
        r = a @ p @ a.conj().T + np.eye(n)
        w = p @ a.conj().T @ np.linalg.solve(r, a) @ p
    else:
        raise ValueError("model must be 'deterministic' or 'stochastic'")
    fim = 2 * n_snapshots * np.real(h * w.T)
    crb = np.linalg.inv(fim)
    return np.degrees(np.sqrt(np.maximum(np.real(np.diag(crb)), 0.0)))


def crb_angle_deg_wf(
    wf, angles_deg, snr_db, n_snapshots: int = 1, model: str = "deterministic", source_cov=None
) -> np.ndarray:
    """:func:`crb_angle_deg` for the array of waveform ``wf`` (azimuth, elevation 0)."""
    return crb_angle_deg(wf.positions, wf.wavelength, angles_deg, snr_db, n_snapshots, model, source_cov)


def rmse_vs_crb(
    estimator,
    wf,
    angles_deg,
    snr_db,
    n_snapshots: int,
    n_trials: int = 200,
    rng=None,
    coherent: bool = False,
    random_amplitude: bool = True,
):
    """Monte Carlo check of an angle estimator against the Cramer-Rao bound.

    ``estimator(snapshots) -> angles (deg)`` is called on ``n_trials`` simulated
    data sets: unit-power noise, sources at ``angles_deg`` with per-element
    ``snr_db``. Source amplitudes are complex Gaussian per snapshot
    (``random_amplitude``) or fixed magnitude with random phase; ``coherent``
    gives every source the same waveform (fixed relative phase per trial).

    Returns ``(rmse_deg, crb_deg, resolved_fraction)`` per source. A trial counts
    as resolved when the estimator returns one angle per source and each lies
    closer to its own truth than half the separation; the RMSE uses resolved
    trials. ``crb_deg`` is the deterministic (conditional) bound evaluated for each
    trial's actual source waveforms ``P = S^H S / M`` and averaged as a variance,
    which is the right comparison when the waveforms are not averaged out (few
    snapshots, coherent sources).
    """
    rng = np.random.default_rng(rng)
    th = np.sort(np.atleast_1d(np.asarray(angles_deg, dtype=float)))
    kk, n = len(th), wf.n_rx
    amp = np.sqrt(np.broadcast_to(10 ** (np.asarray(snr_db, float) / 10), (kk,)))
    a = cfg_steering(wf, th)  # (K, N)
    sep = np.min(np.diff(th)) if kk > 1 else np.inf
    errs, crb_var, ok = [], [], 0
    for _ in range(n_trials):
        shape = (n_snapshots, 1 if coherent else kk)
        if random_amplitude:
            s = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
        else:
            s = np.exp(1j * rng.uniform(0, 2 * np.pi, shape))
        if coherent:
            s = s * np.exp(1j * rng.uniform(0, 2 * np.pi, kk))[None, :]
        s = s * amp
        noise = (rng.standard_normal((n_snapshots, n)) + 1j * rng.standard_normal((n_snapshots, n))) / np.sqrt(2)
        est = np.sort(np.asarray(estimator(s @ a + noise), dtype=float))
        p_hat = s.T @ s.conj() / n_snapshots
        try:
            crb_var.append(
                crb_angle_deg(wf.positions, wf.wavelength, th, 0.0, n_snapshots, "deterministic", p_hat) ** 2
            )
        except np.linalg.LinAlgError:
            pass
        if len(est) == kk and np.all(np.abs(est - th) < sep / 2):
            ok += 1
            errs.append(est - th)
    rmse = np.sqrt(np.mean(np.square(errs), axis=0)) if errs else np.full(kk, np.inf)
    crb = np.sqrt(np.mean(crb_var, axis=0)) if crb_var else np.full(kk, np.nan)
    return rmse, crb, ok / n_trials


# --------------------------------------------------------------------------
# pipeline integration: named angle stages and a factory for custom options
# --------------------------------------------------------------------------


def angle_stage(method: str = "iaa", *, loading=1e-2, n_iter: int = 15, use_neighbours: bool = True, grid_deg=None):
    """Make an angle stage for :class:`~radarbench.pipeline.RadarPipeline`.

    ``PipelineSettings(angle_method=angle_stage("mvdr", loading="auto"))`` uses
    Capon with automatic diagonal loading; the registered names ``"beamscan"``,
    ``"iaa"``, ``"root_music"``, ``"esprit"`` and ``"unitary_esprit"`` are this
    factory with its defaults. ``use_neighbours`` takes the detected cell and its
    3x3 range-Doppler neighbours as snapshots (they hold the same target, so the
    covariance-based methods get extra SNR); ``False`` uses the cell alone
    (the true single-snapshot case). On a 2-D array the stage returns azimuth
    and elevation (:func:`estimate_az_el`).
    """
    if method not in ANGLE_METHODS:
        raise ValueError(f"method must be one of {ANGLE_METHODS}")

    def stage(x, ctx):
        from .registry import _snapshots

        wf = ctx.wf
        if np.ptp(wf.positions[:, 0]) == 0 and not wf.has_elevation:
            return 0.0, 0.0
        snaps = _snapshots(ctx) if use_neighbours else None
        grid = grid_deg if grid_deg is not None else ctx.settings.angle_grid_deg
        return estimate_az_el(x, wf, method, grid, None, snaps, loading, n_iter=n_iter)

    stage.__name__ = f"angle_{method}"
    stage.__doc__ = f"Angle stage using {method!r} (built by radarbench.angle.angle_stage)."
    return stage


def _register_builtin_stages():
    from . import registry

    descriptions = {
        "beamscan": "Conventional beamscan on the covariance of the cell + 3x3 neighbours (resolution ~ one beamwidth)",
        "iaa": "Iterative adaptive approach: super-resolution from a single snapshot, no source count needed",
        "root_music": "Root-MUSIC (uniform linear arrays): MUSIC solved as polynomial roots, no grid error",
        "esprit": "ESPRIT (uniform linear arrays): closed-form angle from the sub-array phase shift",
        "unitary_esprit": "Unitary ESPRIT: real-valued ESPRIT with forward-backward averaging; 2-D on full grids",
    }
    for name, desc in descriptions.items():
        if name not in dict(registry.available("angle")):
            registry._builtin("angle", name, desc)(angle_stage(name))


_register_builtin_stages()
