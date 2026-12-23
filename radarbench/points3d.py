r"""Dense 3-D point clouds from raw MIMO-FMCW samples, for a radar that itself moves (opt-in).

Why a second chain
------------------
:class:`radarbench.RadarPipeline` looks for *moving objects from a fixed radar*: it removes everything that stands
still, asks for a very low false-alarm rate, and gives each detected cell one direction. Carry the radar through a
room and the picture changes: walls, floor and furniture are the targets, they all move relative to the radar, and
one range-Doppler cell often holds two of them (the walls left and right of a corridor are at the same distance and
approach at the same speed). This module is for that case. It was developed and tested on ColoRadar recordings from a
hand-carried TI AWR1843 (docs/validation.md, section 17).

The steps
---------
1. **Range FFT and Doppler FFT per virtual antenna**, then the usual TDM correction (the phase an object gains
   between one transmitter's chirp and the next). Nothing is subtracted for standing still.
2. **Cells to look at**: the two CFAR passes that TI documents (Doppler, then range, on the sum of logs; see
   :mod:`radarbench.ti_style`), with a low threshold, and a peak along Doppler. This step may let noise through: the
   last step decides.
3. **Directions, one reflector at a time.** Write what the antennas measured in a cell as a sum of plane waves plus
   noise,

   .. math:: \mathbf x = \sum_{k=1}^{K} a_k\,\mathbf s(u_k, w_k) + \mathbf n,\qquad
             s_m(u, w) = e^{\,j 2\pi (p_m u + q_m w)/\lambda}

   where :math:`(p_m, q_m)` is antenna m's position (right, up), :math:`u = \sin(az)\cos(el)` and
   :math:`w = \sin(el)`. Find the strongest wave (the peak of :math:`|\mathbf s^H \mathbf x|^2`, refined between
   grid points), subtract it, find the next in what is left, then go back and re-fit each wave with the others
   removed. This is the RELAX method (Li and Stoica, IEEE Trans. Signal Processing 44(2), 1996). Without the
   re-fitting, each reflector bends the other's direction, height above all.
4. **Is it a point?** A wave of power :math:`P = M |a|^2` (M antennas) is kept if it stands out from the receiver noise
   N *and* from what the model could not explain, the residual power E:

   .. math:: Q = 10\log_{10}\frac{P}{N} + 10\log_{10}\frac{P}{E} \ge Q_{\min}

   A strong cell whose antennas do not agree on any direction (several reflectors, or a sidelobe) has a large E and is
   dropped; a CFAR alone would keep it.

Q adds two different questions, so a faint echo fails even if all antennas agree on it. That costs surfaces outdoors,
where ground and plants echo weakly (docs/validation.md, section 19). The default settings (also named
:data:`TWO_CHECKS`) ask the two questions separately: P/N at least 18 dB *and* P/E at least 6.5 dB. It was chosen on
ten used recordings and then proven on twelve new ones (section 21); it is what :func:`points_3d` uses unless told
otherwise.

Range and speed come from a parabola through the peak and its neighbours, not from the bin centre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .detection import Detection
from .pointcloud import PointCloud
from .processing import doppler_process, remove_static_clutter
from .ti_style import LogCFAR, log_cfar_1d


@dataclass(frozen=True)
class Points3DSettings:
    """Settings of :func:`points_3d`. The defaults are the proven ones (docs/validation.md, section 21). Every limit
    that is not None must be met."""

    range_window: str = "blackman"
    doppler_window: str = "hann"
    clutter_removal: bool = False  # True only for a radar that stands still
    doppler_cfar: LogCFAR = field(default_factory=lambda: LogCFAR("ca", 8, 4, True, 6.0))
    range_cfar: LogCFAR = field(default_factory=lambda: LogCFAR("caso", 8, 4, False, 6.0))
    max_sources: int = 2  # reflectors per range-Doppler cell
    min_share: float = 0.1  # a further reflector needs this share of the strongest one's power
    min_snr_db: float | None = 18.0  # P/N
    min_fit_db: float | None = 6.5  # P/E
    min_quality_db: float | None = None  # Q, their sum
    min_range: float | None = None  # m; None = half a range bin
    max_range: float | None = None
    n_refits: int = 4


#: The defaults: separate limits on strength and agreement.
TWO_CHECKS = Points3DSettings()
#: The settings of rounds 1 and 2: one limit on the sum Q. Fewer unsupported points, but finds too few surfaces outdoors
#: (section 19).
ONE_LIMIT = Points3DSettings(min_snr_db=None, min_fit_db=None, min_quality_db=42.0)


@dataclass
class Points3DResult:
    """One frame: the cloud, the same points as detections, and per point its quality Q and the cell's reflectors."""

    cloud: PointCloud
    detections: list[Detection]
    quality_db: np.ndarray
    n_sources: np.ndarray
    noise: np.ndarray  # noise power per channel in every range bin


def _check_enough_antennas(wf, max_sources: int) -> None:
    """Step 4 needs numbers left over after the fit. M antennas give 2 M real numbers; each wave uses up 2 for its
    complex amplitude and 1 per measured angle. At least as many must be left as were used, i.e. ``M >= max_sources
    (2 + angles)``. With fewer the fit explains almost anything: with 2 antennas, 58 % (one wave) and 94 % (two
    waves) of cells filled with random values, which come from no direction at all, still reach Q = 42 dB (30 dB of
    signal per antenna).

    This is the least that works, not a recommendation. With the default limits such cells still pass in about 31 %
    of cases with 3 antennas and one wave, 16 % with 6 antennas and two waves, and 0.1 % with the 12 antennas the
    evidence was made with."""
    p = np.unique(np.round(np.asarray(wf.positions, float) / wf.wavelength, 6), axis=0)
    angles = int(np.ptp(p[:, 0]) > 1e-6) + int(np.ptp(p[:, 1]) > 1e-6)
    need = max(3, max_sources * (2 + angles))
    if len(p) < need:
        hint = "; max_sources=1 needs fewer" if max_sources > 1 and len(p) >= max(3, 2 + angles) else ""
        raise ValueError(
            f"points_3d with max_sources={max_sources} needs at least {need} (virtual) antennas at different "
            f"places, got {len(p)}: with fewer it cannot check whether the antennas agree on a "
            f"direction{hint}. RadarPipeline works with any number"
        )


class _Array:
    """Plane-wave model of a planar array in direction cosines (u to the right, w up)."""

    def __init__(self, wf):
        self.p = np.asarray(wf.positions, float) / wf.wavelength
        self.vertical = bool(np.ptp(self.p[:, 1]) > 1e-6)
        self.horizontal = bool(np.ptp(self.p[:, 0]) > 1e-6)

        def step(x):
            s = np.unique(np.round(x, 9))
            return float(np.min(np.diff(s))) if len(s) > 1 else np.inf

        # directions repeat every 1 / spacing in u and w: search one period at most, and |u|, |w| <= 0.99
        self.lim = [min(0.99, 0.5 / step(self.p[:, i])) if np.isfinite(step(self.p[:, i])) else 0.0 for i in (0, 1)]
        self.h = [0.25 / max(np.ptp(self.p[:, i]) + 0.5, 1.0) for i in (0, 1)]  # a quarter of a beamwidth
        axes = [
            np.linspace(-m, m, max(2, 2 * math.ceil(m / h) + 1)) if m else np.zeros(1) for m, h in zip(self.lim, self.h)
        ]
        u, w = (g.ravel() for g in np.meshgrid(*axes, indexing="ij"))
        ok = u**2 + w**2 <= 0.98
        self.u, self.w = u[ok], w[ok]
        self.grid = self.steer(self.u, self.w)

    def steer(self, u, w):
        return np.exp(2j * np.pi * (np.multiply.outer(u, self.p[:, 0]) + np.multiply.outer(w, self.p[:, 1])))

    def strongest(self, x):
        """``(u, w, amplitude)`` of the best single plane wave for every row of x (n, antennas)."""
        i = np.argmax(np.abs(x @ self.grid.conj().T) ** 2, axis=1)
        d = [self.u[i].copy(), self.w[i].copy()]
        h = [0.5 * v for v in self.h]
        for _ in range(4):
            for ax in (0, 1):
                if not self.lim[ax]:
                    continue
                # power a step to either side: the step only turns antenna m by 2 pi h p_m, the same for every row
                step = np.exp(2j * np.pi * h[ax] * self.p[:, ax])
                aligned = x * self.steer(*d).conj()
                lo, mid, hi = (np.abs(v) ** 2 for v in (aligned @ step, aligned.sum(axis=1), aligned @ step.conj()))
                curve = lo - 2 * mid + hi
                s = np.where(curve < 0, 0.5 * (lo - hi) / np.where(curve == 0, 1.0, curve), np.sign(hi - lo))
                d[ax] = np.clip(d[ax] + np.clip(s, -1, 1) * h[ax], -self.lim[ax], self.lim[ax])
            shrink = np.sqrt(np.maximum(1.0, (d[0] ** 2 + d[1] ** 2) / 0.985))
            d = [v / shrink for v in d]
            h = [v / 2 for v in h]
        return d[0], d[1], np.sum(x * self.steer(*d).conj(), axis=1) / x.shape[1]


def relax_directions(
    x: np.ndarray,
    wf,
    noise,
    max_sources: int = 2,
    min_share: float = 0.1,
    min_snr: float = 12.0,
    n_refits: int = 4,
    _array=None,
):
    """RELAX per snapshot: up to ``max_sources`` plane waves in every row of ``x`` (n, antennas).

    ``noise`` is the noise power per antenna, one value per row. A wave counts if its power ``M |a|^2`` is at least
    ``min_snr`` times the noise and ``min_share`` of the first one's. Returns ``(u, w, amplitude, active, residual)``
    with shapes (n, max_sources) and the residual power per row, summed over antennas.
    """
    arr = _array or _Array(wf)
    x = np.atleast_2d(np.asarray(x, complex))
    n, m = x.shape
    noise = np.broadcast_to(np.asarray(noise, float), n)
    u, w = np.zeros((n, max_sources)), np.zeros((n, max_sources))
    a, on = np.zeros((n, max_sources), complex), np.zeros((n, max_sources), bool)

    def without(rows, keep):
        r = x[rows].copy()
        for j in keep:
            r -= a[rows, j][:, None] * arr.steer(u[rows, j], w[rows, j])
        return r

    live = np.arange(n)
    for k in range(max_sources):
        if not len(live):
            break
        uu, ww, aa = arr.strongest(without(live, range(k)))
        p = m * np.abs(aa) ** 2
        ok = p >= min_snr * noise[live]
        if k:
            ok &= p >= min_share * m * np.abs(a[live, 0]) ** 2
        live = live[ok]
        u[live, k], w[live, k], a[live, k], on[live, k] = uu[ok], ww[ok], aa[ok], True
        if k and len(live):
            for _ in range(n_refits):
                for j in range(k + 1):
                    u[live, j], w[live, j], a[live, j] = arr.strongest(
                        without(live, [i for i in range(k + 1) if i != j])
                    )
    left = x.copy()
    for j in range(max_sources):
        left -= (a[:, j] * on[:, j])[:, None] * arr.steer(u[:, j], w[:, j])
    return u, w, a, on, np.sum(np.abs(left) ** 2, axis=1)


def _gamma_quantile(k: int, q: float) -> float:
    """x with P(sum of k unit exponentials <= x) = q, by bisection on ``1 - exp(-x) sum_{i<k} x^i / i!``."""
    lo, hi = 0.0, k + 20.0 * math.sqrt(k) + 20.0
    for _ in range(80):
        x = 0.5 * (lo + hi)
        term = tail = math.exp(-x)
        for i in range(1, k):
            term *= x / i
            tail += term
        lo, hi = (x, hi) if 1.0 - tail < q else (lo, x)
    return 0.5 * (lo + hi)


def noise_per_range(power: np.ndarray, n_channels: int, quantile: float = 0.25) -> np.ndarray:
    """Noise power per channel in every range bin, from the quiet part of each range's Doppler spectrum.

    ``power`` (Doppler, range) is summed over channels. For pure noise it follows a Gamma law with ``n_channels``
    looks, whose 25 % point is a known multiple of the mean; a low quantile is used, not the median, because a moving
    radar's surroundings can fill half of the Doppler axis.
    """
    return np.quantile(power, quantile, axis=0) / _gamma_quantile(int(n_channels), quantile)


def _parabola(lo, mid, hi):
    curve = lo - 2 * mid + hi
    return np.where(curve < 0, np.clip(0.5 * (lo - hi) / np.where(curve == 0, 1.0, curve), -0.5, 0.5), 0.0)


def points_3d(
    raw: np.ndarray, wf, settings: Points3DSettings | None = None, t: float = 0.0, frame: int = 0
) -> Points3DResult:
    """Raw samples of one frame ``(n_rx, n_chirps, n_samples)`` -> a 3-D point cloud (see the module's notes).
    ``settings`` defaults to
    :data:`TWO_CHECKS`.

    ``wf`` is an :class:`~radarbench.FMCW` or :class:`~radarbench.TDMMIMO` waveform. Without a raised antenna every
    point has z = 0. Samples that are not finite, or too few antennas for step 4 (12 are plenty; a horizontal line
    needs 6, or 3 with ``max_sources=1``), raise a ``ValueError``. ``snr_db`` is a point's power over the noise after
    both FFTs and the sum over antennas. """
    s = settings or TWO_CHECKS
    raw = np.asarray(raw)
    if raw.shape != wf.raw_shape:
        raise ValueError(f"raw shape {raw.shape} != (n_rx, n_chirps, n_samples) {wf.raw_shape}")
    if s.max_sources < 1:
        raise ValueError("max_sources must be at least 1")
    _check_enough_antennas(wf, s.max_sources)
    bad = raw.size - int(np.count_nonzero(np.isfinite(raw)))
    if bad:  # one NaN spreads over a whole range row or Doppler column in the FFTs and empties the cloud
        raise ValueError(f"raw has {bad} sample(s) that are NaN or infinite; repair or drop the frame first")
    x = wf.to_virtual(raw) if hasattr(wf, "to_virtual") else raw
    rc = wf.range_compress(x, s.range_window, None)
    if s.clutter_removal:
        rc = remove_static_clutter(rc)
    rd = doppler_process(rc, s.doppler_window)
    ra, va = wf.range_axis(None), wf.velocity_axis(None)
    dr, dv = ra[1] - ra[0], va[1] - va[0]
    if hasattr(wf, "compensate_doppler"):
        rd = wf.compensate_doppler(rd, va)
    m, n_d, n_r = rd.shape
    log_map = np.sum(np.log2(np.maximum(np.abs(rd), 1e-300)), axis=0)
    power = np.sum(np.abs(rd) ** 2, axis=0)
    noise = np.maximum(noise_per_range(power, m), 1e-300)
    hits = log_cfar_1d(log_map, s.doppler_cfar, m, axis=0)[0] & log_cfar_1d(log_map, s.range_cfar, m, axis=1)[0]
    hits &= (log_map >= np.roll(log_map, 1, 0)) & (log_map >= np.roll(log_map, -1, 0))
    hits[:, ra < (0.5 * dr if s.min_range is None else s.min_range)] = False
    if s.max_range is not None:
        hits[:, ra > s.max_range] = False
    hits[:, -1] = False  # no neighbour to interpolate with
    d, r = np.nonzero(hits)
    if not len(d):
        return Points3DResult(PointCloud(), [], np.zeros(0), np.zeros(0, int), noise)
    u, w, a, on, left = relax_directions(rd[:, d, r].T, wf, noise[r], s.max_sources, s.min_share, n_refits=s.n_refits)
    p = m * np.abs(a) ** 2
    snr = 10 * np.log10(np.maximum(p, 1e-300) / noise[r][:, None])
    quality = snr + 10 * np.log10(np.maximum(p, 1e-300) / np.maximum(left, 1e-12 * power[d, r])[:, None])
    keep = np.ones_like(on)
    for value, limit in ((snr, s.min_snr_db), (quality - snr, s.min_fit_db), (quality, s.min_quality_db)):
        if limit is not None:
            keep &= value >= limit
    i, j = np.nonzero(on & keep)
    db = 10 * np.log10(np.maximum(power, 1e-300))
    v = va[d] + _parabola(db[(d - 1) % n_d, r], db[d, r], db[(d + 1) % n_d, r]) * dv
    rng = ra[r] + _parabola(db[d, np.maximum(r - 1, 0)], db[d, r], db[d, r + 1]) * dr
    chirp = getattr(wf, "base", wf)  # range-Doppler coupling, as in RadarPipeline
    if hasattr(chirp, "slope"):
        rng = rng - v * chirp.centre_frequency / chirp.slope * (-1 if getattr(chirp, "chirps_reversed", False) else 1)
    y = np.sqrt(np.maximum(1 - u**2 - w**2, 0.0))
    dets = [
        Detection(
            float(rng[c]),
            float(v[c]),
            math.degrees(math.atan2(u[c, k], y[c, k])),
            float(snr[c, k]),
            float(p[c, k]),
            int(r[c]),
            int(d[c]),
            math.degrees(math.asin(w[c, k])),
        )
        for c, k in zip(i, j)
    ]
    return Points3DResult(PointCloud.from_detections(dets, t, frame), dets, quality[i, j], on.sum(axis=1)[i], noise)
