"""Turn CFAR hits into a list of target detections (range, velocity, angle, SNR).

First principles
----------------
A real target lights up several neighbouring cells (window spreading, a target
that falls between bins, range migration), so CFAR returns a small blob of
hits per target. Two steps clean that up:

1. **Peak grouping** keeps only hits that are the local maximum of their
   neighbourhood, so one target -> one detection.
2. **Sub-bin interpolation** fits a parabola through the peak and its two
   neighbours (in dB). The vertex lands between bins, which typically improves
   range and velocity accuracy several-fold over "nearest bin".

Finally the complex values of the peak cell on every receive channel form the
vector whose phase pattern gives azimuth (and elevation, with a 2-D array; see
:mod:`radarbench.angle`). Range + azimuth + elevation is a point in 3-D space.

Radars that do not measure range (CW Doppler) report ``range = nan``.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .angle import estimate_az_el
from .processing import parabolic_offset


@dataclass
class Detection:
    """One detected target in one frame.

    ``snr_db`` is the peak power over the *noise floor* of its range column (a
    robust median over Doppler, see ``pipeline.noise_floor``), i.e. the SNR a
    radar engineer would quote, after the range and Doppler FFTs and per receiver (adding the receivers' powers does not
    raise it; ``budget.processing_gain_db(..., coherent_rx=False)`` is the matching gain).
    ``cfar_snr_db`` is power over the CFAR's local
    noise estimate: for a very strong target that estimate includes the target's
    own window sidelobes, so it saturates (around 20 dB with a Hann window) and
    says how far the peak stood above its *neighbourhood*, not above the noise
    (None when the detection did not come from the radarbench pipeline).
    ``velocity_std``, ``range_std`` and ``angle_std_deg`` are 1-sigma uncertainties
    of this detection's estimates, set by the pipeline from its SNR and the
    processing (see :func:`interpolation_std` and :func:`angle_std_deg`) plus, by
    default, a floor for the frame-to-frame wander of a real object's echo
    (``PipelineSettings.uncertainty_model``; docs/validation.md section 13), so a
    tracker can weight each measurement by how good it really is. Slow targets
    re-fitted next to the clutter notch carry their own (larger) velocity_std
    (``RadarPipeline._refine_near_notch``). None = not estimated.
    """

    range: float
    velocity: float
    angle_deg: float
    snr_db: float
    power: float
    range_bin: int
    doppler_bin: int
    elevation_deg: float = 0.0
    cfar_snr_db: float | None = None  # None (not NaN) so that equal detections compare equal
    velocity_std: float | None = None  # 1-sigma velocity uncertainty, m/s, when estimated
    range_std: float | None = None  # 1-sigma range uncertainty, m, when estimated
    angle_std_deg: float | None = None  # 1-sigma azimuth uncertainty, degrees, when estimated
    #: Azimuth if the speed read has really wrapped round 1, 2, ... times (``PipelineSettings.wrapped_angles``).
    wrapped_angles_deg: tuple | None = None

    @property
    def x(self) -> float:
        """Cross-range (to the side), m."""
        return self.range * math.cos(math.radians(self.elevation_deg)) * math.sin(math.radians(self.angle_deg))

    @property
    def y(self) -> float:
        """Along boresight, m."""
        return self.range * math.cos(math.radians(self.elevation_deg)) * math.cos(math.radians(self.angle_deg))

    @property
    def z(self) -> float:
        """Height above boresight plane, m."""
        return self.range * math.sin(math.radians(self.elevation_deg))


def local_maxima(
    power: np.ndarray, mask: np.ndarray, size: tuple[int, int] = (3, 3), wrap: tuple[bool, bool] = (True, False)
) -> np.ndarray:
    """Keep CFAR hits that are the largest value in a ``size`` neighbourhood."""
    hd, hr = size[0] // 2, size[1] // 2

    def pad(a, width, circular):
        if circular:
            return np.pad(a, width, mode="wrap")
        return np.pad(a, width, mode="constant", constant_values=-np.inf)

    p = pad(power, ((hd, hd), (0, 0)), wrap[0])
    p = pad(p, ((0, 0), (hr, hr)), wrap[1])
    mx = sliding_window_view(p, (2 * hd + 1, 2 * hr + 1)).max(axis=(-1, -2))
    return mask & (power >= mx)


def interpolation_std(window, n: int, n_fft: float, delta: float, snr_eff: float) -> float:
    """1-sigma error, in bins, of the 3-point parabolic (dB) peak interpolation.

    First principles. A target at fractional bin offset ``delta`` gives three
    noiseless bin values ``s_k = A W(k - delta)`` (k = -1, 0, 1), where W is the
    window's spectrum on the (zero-padded) ``n_fft`` grid. The estimate is
    ``delta_hat = 0.5 (L_-1 - L_1) / (L_-1 - 2 L_0 + L_1)`` with L in dB. Two error
    sources:

    * **noise**: complex noise n_k changes each L_k by ``(20/ln 10) Re(n_k / s_k)``
      to first order. Window bins share noise (correlation ``R(l) = sum w^2
      e^{-j 2 pi l m / n_fft} / sum w^2``), so the 3x3 covariance of the L_k is
      ``C_kl = 2 (10/ln 10)^2 Re(R(k-l) |s_0|^2 / (s_k s_l^*)) / snr_eff``, and the
      variance of delta_hat is ``g^T C g`` with g the gradient of the formula.
      ``snr_eff`` is the linear peak SNR times the number of channels summed
      (non-coherent integration averages the noise on L).
    * **bias**: a parabola is not the exact shape of the window's main lobe, so even
      without noise delta_hat is a little off; that deterministic error at this
      ``delta`` is added in quadrature (a tracker sees it as extra noise).

    The bin levels used are the *expected* powers, ``|s_k|^2 + |s_0|^2 / snr_eff``
    (signal plus the noise floor). Without the floor, an unwindowed peak exactly on
    a bin has neighbours at exact spectral nulls, the linearisation divides by ~0 and
    the answer explodes (~1e12 bins); with it, a neighbour can sit no lower than the
    noise. The result is also capped at ``sqrt(1/12 + delta^2)``: the estimate is
    clipped to the peak bin (+-0.5), so it can never be worse than a uniform guess
    inside that bin.

    Returns NaN when the three points do not form a peak.
    """
    from .processing import get_window

    w = get_window(window, int(n))
    m = np.arange(int(n))
    k = np.array([-1.0, 0.0, 1.0])
    s = np.exp(-2j * np.pi * np.outer(k - delta, m) / n_fft) @ w
    lags = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    r = (np.exp(-2j * np.pi * np.outer(lags, m) / n_fft) @ (w * w)) / np.sum(w * w)
    p0 = float(np.abs(s[1]) ** 2)
    if not p0 > 0:
        return float("nan")
    snr_eff = max(float(snr_eff), 1e-30)
    p = np.abs(s) ** 2 + p0 / snr_eff  # expected power: the noise floor bounds how deep a neighbour can be
    s = np.where(np.abs(s) > 0, s / np.maximum(np.abs(s), 1e-300), 1.0) * np.sqrt(p)
    a, b, c = 10 * np.log10(p)
    den = a - 2 * b + c
    if den >= 0:
        return float("nan")
    bias = 0.5 * (a - c) / den - delta
    g = np.array([(0.5 * den - 0.5 * (a - c)) / den**2, (a - c) / den**2, (-0.5 * den - 0.5 * (a - c)) / den**2])
    kk = np.arange(3)
    lag_idx = (kk[:, None] - kk[None, :]) + 2
    cov = 2 * (10 / math.log(10)) ** 2 * np.real(r[lag_idx] * p0 / (s[:, None] * np.conj(s[None, :])))
    var = float(g @ cov @ g) / snr_eff
    return float(min(math.sqrt(max(var, 0.0) + bias**2), math.sqrt(1.0 / 12.0 + delta**2)))


def angle_std_deg(wf, snr_lin: float, az_deg: float) -> float | None:
    """1-sigma azimuth error (degrees) from the Cramer-Rao bound of the array.

    First principles: a plane wave from azimuth az gives element i the phase
    ``k x_i sin(az)`` (k = 2 pi / lambda). Estimating u = sin(az) from N channels
    that each have SNR S (after range/Doppler processing) has variance at least
    ``1 / (2 S k^2 sum (x_i - mean x)^2)``: a wider array (bigger spread of x)
    and a stronger echo both pin the angle down. Converting u to degrees divides by
    cos(az) (an angle near endfire is poorly determined). Bartlett/FFT beamforming
    reach this bound for a single target at high SNR. None for a single element.
    """
    x = np.asarray(wf.positions, dtype=float)[:, 0]
    spread = float(np.sum((x - x.mean()) ** 2))
    if spread <= 0 or not snr_lin > 0:
        return None
    kw = 2 * math.pi / wf.wavelength
    su = 1.0 / math.sqrt(2 * snr_lin * kw * kw * spread)
    return float(math.degrees(su / max(math.cos(math.radians(az_deg)), 0.1)))


def extract_detections(
    rd_cube: np.ndarray,
    power: np.ndarray,
    mask: np.ndarray,
    noise: np.ndarray,
    wf,
    range_axis: np.ndarray,
    velocity_axis: np.ndarray,
    angle_method: str = "bartlett",
    angle_grid_deg: np.ndarray | None = None,
    max_detections: int | None = 64,
) -> list[Detection]:
    """Build :class:`Detection` objects from grouped CFAR hits."""
    n_d, n_r = power.shape
    db = 10 * np.log10(np.maximum(power, 1e-30))
    dr = range_axis[1] - range_axis[0] if len(range_axis) > 1 else 0.0
    dv = velocity_axis[1] - velocity_axis[0] if len(velocity_axis) > 1 else 0.0
    idx = np.argwhere(mask)
    order = np.argsort(power[mask])[::-1]
    idx = idx[order]
    if max_detections is not None:
        idx = idx[:max_detections]

    out: list[Detection] = []
    for d, r in idx:
        d, r = int(d), int(r)
        # range sub-bin
        if 0 < r < n_r - 1 and n_r > 2:
            r_off = parabolic_offset(db[d, r - 1], db[d, r], db[d, r + 1])
        else:
            r_off = 0.0
        # doppler sub-bin (circular axis)
        v_off = parabolic_offset(db[(d - 1) % n_d, r], db[d, r], db[(d + 1) % n_d, r])
        rng_m = float(range_axis[r] + r_off * dr)
        vel = float(velocity_axis[d] + v_off * dv)

        x = rd_cube[:, d, r]
        snaps = None
        if angle_method == "mvdr":
            dd = [(d + k) % n_d for k in (-1, 0, 1)]
            rr = sorted({min(max(r + k, 0), n_r - 1) for k in (-1, 0, 1)})
            snaps = rd_cube[:, dd][:, :, rr].reshape(wf.n_rx, -1).T
        ang, el = estimate_az_el(x, wf, angle_method, angle_grid_deg, None, snaps)

        snr = float(10 * np.log10(max(power[d, r], 1e-30) / max(noise[d, r], 1e-30)))
        out.append(Detection(rng_m, vel, ang, snr, float(power[d, r]), r, d, el))
    return out


def _group_xy(dets, xy_gap: float, velocity_gap: float, noise_sigmas: float, method: str) -> np.ndarray:
    """Group labels for :func:`cluster_detections` with ``space="xy"``: distance on the ground (x, y) and in
    Doppler. Pair i, j is close when (d_xy / g_ij)^2 + (dv / velocity_gap)^2 <= 1, with
    g_ij = sqrt(xy_gap^2 + noise_sigmas^2 (s_i^2 + s_j^2)) and s the detection's position error along the
    line joining them. "chain": single linkage; "seeded": the strongest free detection takes its close ones."""
    n = len(dets)
    r = np.array([d.range for d in dets], float)
    th = np.radians([d.angle_deg for d in dets])
    p = np.column_stack([r * np.sin(th), r * np.cos(th)])
    v = np.array([d.velocity for d in dets], float)
    d = p[:, None, :] - p[None, :, :]
    dist = np.linalg.norm(d, axis=2)
    g2 = np.full((n, n), xy_gap**2)
    if noise_sigmas > 0:
        rs = np.array([d_.range_std or 0.0 for d_ in dets], float)
        cs = r * np.radians([d_.angle_std_deg or 0.0 for d_ in dets])  # cross-range error, m
        u = np.column_stack([np.sin(th), np.cos(th)])  # line of sight
        with np.errstate(invalid="ignore", divide="ignore"):
            e = np.where(dist[..., None] > 0, d / dist[..., None], 0.0)  # unit vector i -> j
        along = np.abs(np.einsum("ijk,ik->ij", e, u))  # cos of angle to i's line of sight
        var_i = (rs[:, None] * along) ** 2 + (cs[:, None] ** 2) * (1 - along**2)
        along_j = np.abs(np.einsum("ijk,jk->ij", e, u))
        var_j = (rs[None, :] * along_j) ** 2 + (cs[None, :] ** 2) * (1 - along_j**2)
        g2 = g2 + noise_sigmas**2 * (var_i + var_j)
    dv = np.where(np.isfinite(v[:, None] - v[None, :]), v[:, None] - v[None, :], np.inf)
    close = dist**2 / g2 + (dv / velocity_gap) ** 2 <= 1.0
    labels = np.full(n, -1)
    if method == "chain":
        g = 0
        for i in range(n):
            if labels[i] >= 0:
                continue
            stack, labels[i] = [i], g
            while stack:
                k = stack.pop()
                for j in np.flatnonzero(close[k] & (labels < 0)):
                    labels[j] = g
                    stack.append(j)
            g += 1
    else:
        for g, i in enumerate(np.argsort([-d_.power for d_ in dets], kind="stable")):
            if labels[i] < 0:
                labels[close[i] & (labels < 0)] = g
    return labels


def cluster_detections(
    detections,
    range_gap: float = 1.0,
    velocity_gap: float = 2.0,
    angle_gap_deg: float | None = 10.0,
    position: str = "centroid",
    method: str = "seeded",
    uncertainty: str = "spread",
    space: str = "polar",
    xy_gap: float = 2.5,
    noise_sigmas: float = 0.0,
) -> list[Detection]:
    """Merge the detections that belong to one object into a single detection.

    First principles: a radar's resolution cell is small (centimetres to tens of
    centimetres in range, a fraction of a m/s in Doppler), and most real objects
    are bigger than that. A car fills several range cells; a walking person's arms
    and legs move at different speeds, so their echo spreads over several Doppler
    cells (micro-Doppler). After CFAR and peak picking, one object therefore often
    gives several detections. Fed straight to a tracker, each starts its own track:
    on real 77 GHz car-radar data (Gao et al., see ``docs/validation.md``) that
    meant 7-9 tracks per object.

    Two ways to decide which detections belong together, both measuring distance
    in units of (``range_gap``, ``velocity_gap``, ``angle_gap_deg``), combined as a
    Euclidean distance:

    * ``method="seeded"`` (default): take the strongest detection not yet in a
      group as a seed; every other free detection within distance 1 of the *seed*
      joins its group; repeat. A group can never be wider than twice the gaps, so a
      weak object next to a strong one keeps its own detection. On the Gao et al.
      cyclist recording this keeps the cyclist covered where chaining lost it.
    * ``method="chain"``: single linkage (DBSCAN with one point per core): two
      detections within distance 1 are linked and links are followed, so a group
      can grow without limit. Better for long objects seen as a string of
      detections (a train, a wall), worse next to other objects.

    Each group becomes one detection with the strongest member's SNR and
    uncertainties and the group's total power, placed at ``position``:
    ``"centroid"`` (power-weighted centre in range, velocity and angle) or
    ``"peak"`` (the strongest member's own values). ``angle_gap_deg=None``
    ignores angle (range-Doppler maps with no angle, or a single-channel radar).

    ``uncertainty`` sets the ``range_std`` / ``velocity_std`` of a merged
    detection. ``"spread"`` (the default since December 2026) adds,
    in quadrature, the power-weighted spread of the members' ranges and
    velocities: a group's centre is only as certain as where its echoes sit.
    From one frame to the next the brightest parts of a car (front, wheels,
    rear) swap, so the centre of its echoes jumps by up to its length; told the
    single-echo uncertainty (a few cm), a tracker rejects those jumps as a new
    object. ``"member"`` (the default before December 2026) keeps the strongest
    member's values, which describe how well *one echo* was measured. A
    single-detection group keeps its own values.

    ``space="xy"`` (opt-in, needs angles) measures the distance on the ground instead: positions
    ``x, y`` in metres (gap ``xy_gap``) and Doppler (gap ``velocity_gap``). In range and angle a fixed
    angle gap means very different distances: 10 deg is 0.9 m at 5 m but 8.7 m at 50 m, so a car
    close by is split while two cars far away are joined. On the ground the gap is what it says.
    ``noise_sigmas`` > 0 widens the position gap of each pair by that many standard deviations of
    their position errors (``range_std`` along the line of sight, range x ``angle_std_deg`` across
    it, from the detections), since two echoes of one object can only be judged as close as they are
    measured. With ``space="xy"`` and ``uncertainty="spread"`` the merged detection's
    ``angle_std_deg`` also includes the spread of the members' angles.

    The trade-off: objects closer than the gaps in *every* coordinate merge. Two
    people walking side by side at the same speed become one detection, as they
    would for any radar that cannot resolve them. Choose gaps just larger than one
    object's spread and smaller than the separation you need to keep.
    """
    from dataclasses import replace

    from .pointcloud import dbscan

    if position not in ("centroid", "peak"):
        raise ValueError("position must be 'centroid' or 'peak'")
    if method not in ("seeded", "chain"):
        raise ValueError("method must be 'seeded' or 'chain'")
    if uncertainty not in ("member", "spread"):
        raise ValueError("uncertainty must be 'member' or 'spread'")
    if space not in ("polar", "xy"):
        raise ValueError("space must be 'polar' or 'xy'")
    dets = list(detections)
    if len(dets) < 2:
        return dets
    cols = [np.array([d.range for d in dets]) / range_gap, np.array([d.velocity for d in dets]) / velocity_gap]
    use_angle = angle_gap_deg is not None and all(math.isfinite(d.angle_deg) for d in dets)
    if use_angle:
        cols.append(np.array([d.angle_deg for d in dets]) / angle_gap_deg)
    pts = np.column_stack(cols)
    xy = space == "xy" and all(math.isfinite(d.angle_deg) for d in dets)
    if xy:
        labels = _group_xy(dets, xy_gap, velocity_gap, noise_sigmas, method)
    elif method == "chain":
        labels = dbscan(pts, eps=1.0, min_samples=1)
    else:
        labels = np.full(len(dets), -1)
        for g, i in enumerate(np.argsort([-d.power for d in dets], kind="stable")):
            if labels[i] >= 0:
                continue
            near = (labels < 0) & (np.linalg.norm(pts - pts[i], axis=1) <= 1.0)
            labels[near] = g
    out = []
    for lab in np.unique(labels):
        members = [d for d, lb in zip(dets, labels) if lb == lab]
        if len(members) == 1:
            out.append(members[0])
            continue
        w = np.array([max(d.power, 0.0) for d in members])
        w = w / w.sum() if w.sum() > 0 else np.full(len(members), 1.0 / len(members))
        best = max(members, key=lambda d: d.power)
        if position == "peak":
            out.append(replace(best, power=float(sum(d.power for d in members))))
            continue

        def mean(attr, w=w, members=members):
            return float(np.dot(w, [getattr(d, attr) for d in members]))

        extra: dict = {}
        if uncertainty == "spread" and xy:
            ang = np.array([d.angle_deg for d in members], float)
            a_var = float(np.dot(w, (ang - np.dot(w, ang)) ** 2))
            extra["angle_std_deg"] = float(math.sqrt((best.angle_std_deg or 0.0) ** 2 + a_var))
        if uncertainty == "spread":

            def spread_std(attr, own, w=w, members=members):
                vals = np.array([getattr(d, attr) for d in members], float)
                var = float(np.dot(w, (vals - np.dot(w, vals)) ** 2))
                return float(math.sqrt((own or 0.0) ** 2 + var))

            extra.update(
                {
                    "range_std": spread_std("range", best.range_std),
                    "velocity_std": spread_std("velocity", best.velocity_std),
                }
            )
        out.append(
            replace(
                best,
                range=mean("range"),
                velocity=mean("velocity"),
                angle_deg=mean("angle_deg") if (use_angle or xy) else best.angle_deg,
                power=float(sum(d.power for d in members)),
                **extra,
            )
        )
    out.sort(key=lambda d: d.range)
    return out


@functools.lru_cache(maxsize=64)
def _gamma_median(k: int) -> float:
    """Median of Gamma(k, 1) (mean k), by bisection on its survival function.

    Cached: it depends only on k, and noise_floor asks for it on every frame (80
    bisection steps each time otherwise)."""
    from .cfar import _gamma_q

    lo, hi = 0.0, k + 10.0 * math.sqrt(k) + 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(_gamma_q(k, mid)) > 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def noise_floor(power: np.ndarray, n_integrated: int = 1, exclude_rows=None) -> np.ndarray:
    """Mean noise power per range column, robust to strong targets (shape ``(n_range,)``).

    Why not the CFAR's own estimate: CFAR averages a small ring around the cell, and
    a strong target's window sidelobes (Hann: -31 dB at 1.5 bins, falling slowly)
    land in that ring, so "SNR" against it saturates near alpha (~20 dB) however
    strong the target is. Here each range column is summarised by the *median* over
    all Doppler bins (excluding notch / invalid rows): a target fills only a few
    Doppler bins, so the median sees almost pure noise. For Gamma(K) noise (K summed
    channels) the median is a fixed fraction of the mean, so mean = median * K /
    median(Gamma(K, 1)).
    """
    p = np.asarray(power, dtype=float)
    rows = np.ones(p.shape[0], bool) if exclude_rows is None else ~np.asarray(exclude_rows, bool)
    if rows.sum() < 3:
        rows = np.ones(p.shape[0], bool)
    k = max(1, int(n_integrated))
    return np.median(p[rows], axis=0) * k / _gamma_median(k)


def with_floor(std: float | None, floor: float) -> float | None:
    """``sqrt(std^2 + floor^2)``: an error bar widened by an independent error source (None stays None)."""
    if std is None:
        return None
    return float(math.sqrt(std * std + floor * floor))
