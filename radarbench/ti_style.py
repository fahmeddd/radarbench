r"""The detection and angle steps TI documents for its mmWave demo, as an opt-in second chain.

Why it exists: to compare :class:`radarbench.RadarPipeline` with the chain Texas Instruments describes
for its own radars, on the same raw data (docs/validation.md, section 15). It is **not** TI's code and not
RadarBench's default. It is written from TI's public documents:

* *MIMO Radar*, SWRA554A: one 2D-FFT per virtual antenna, a non-coherent sum, detection, a Doppler
  correction, then an FFT across the antennas;
* *mmWave SDK User Guide* 3.6: the ``cfarCfg`` command (averaging mode, window, guard, wrap, threshold in
  dB compared in the log2 domain), static clutter removal = subtract the mean chirp, peak grouping;
* *mmWave SDK training*, SLYP721: the CFAR's first pass runs along Doppler, the second along range.

First principles
----------------
1. Range FFT, mean-chirp removal and Doppler FFT per virtual antenna, giving :math:`X_c[d, r]`.
2. **Detection map**: :math:`S[d, r] = \sum_c \log_2 |X_c[d, r]|`. A sum of logs is the log of a product,
   so S follows the *geometric* mean of the channels; RadarBench's own chain sums powers (the arithmetic
   mean). One weak channel pulls S down much more than it pulls a sum of powers.
3. **CFAR in logs**: a cell is kept if :math:`S > T + \text{(mean of } S \text{ over nearby cells)}`, first
   along Doppler (cells on both sides, wrapping round), then along range (the *smaller* of the two sides:
   "CASO", kinder to targets behind a strong one, but with more false alarms). A fixed T in dB is not a
   false-alarm probability: the rate depends on the number of channels and cells.
4. **Peak grouping**: keep a hit only if no neighbour in the 3 x 3 cells around it is larger.
5. **Angle**: undo the phase the target gained between transmitters, zero-pad the horizontal row of
   antennas to 64 points, FFT, take the biggest bin: :math:`u = \sin(az)\cos(el)`. With an elevated row,
   the phase between the two rows' FFT values *at that same bin* gives :math:`w = \sin(el)`.
6. :math:`x = R u,\; z = R w,\; y = \sqrt{R^2 - x^2 - z^2}`. Nothing is interpolated: range, speed and
   angle are bin centres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .detection import Detection, local_maxima
from .processing import doppler_process, remove_static_clutter

DB_PER_LOG2 = 20 * math.log10(2)  # one unit of log2 |X| is 6.02 dB


@dataclass(frozen=True)
class LogCFAR:
    """One ``cfarCfg`` line. ``window`` and ``guard`` are cells on each side; ``threshold_db`` is per channel."""

    mode: str = "ca"  # "ca" (both sides), "caso" (smaller side), "cago" (greater side)
    window: int = 8
    guard: int = 4
    wrap: bool = True
    threshold_db: float = 15.0


@dataclass(frozen=True)
class TIStyleSettings:
    """Settings of :func:`ti_style_points`.

    The CFAR values are those of a TI demo configuration printed by MathWorks (``cfarCfg -1 1 0 8 4 4 1 15 1``
    and ``cfarCfg -1 0 2 8 4 3 0 15 1``). TI's guide does not say how the dB threshold scales with the number
    of summed channels; here it is per channel, an assumption.
    """

    range_window: str = "hann"
    doppler_window: str = "hann"
    clutter_removal: bool = True
    doppler_cfar: LogCFAR = field(default_factory=LogCFAR)
    range_cfar: LogCFAR = field(default_factory=lambda: LogCFAR("caso", 8, 4, False, 15.0))
    angle_fft_size: int = 64
    # The next four are off by default. A board's configuration can switch them on (docs/validation.md, section 17).
    grouping: str = "both"  # peaks among the 3 x 3 neighbours, or "doppler": the two Doppler neighbours only
    second_peak: float | None = None  # also report a second angle whose power is at least this share of the first's
    max_points: int | None = None  # a board's output buffer: keep the first points in the board's order
    first_range_bin: int = 0  # ignore nearer range bins


#: What the TI board in the ColoRadar recordings was running, worked out from its output on two tuning recordings
#: (docs/validation.md, section 17): the smallest margin of any reported point over either CFAR's noise is 8.0 dB,
#: points stop at 160 per frame, and moving and fixed reflectors are both kept.
COLORADAR_BOARD = TIStyleSettings(
    range_window="blackman",
    clutter_removal=False,
    doppler_cfar=LogCFAR(threshold_db=8.0),
    range_cfar=LogCFAR("caso", 8, 4, False, 8.0),
    grouping="doppler",
    second_peak=0.25,
    max_points=160,
    first_range_bin=1,
)


@dataclass
class TIStyleResult:
    """One frame: detections, the kept cells, and the map they came from."""

    detections: list[Detection]
    cells: np.ndarray  # (n, 2): Doppler bin, range bin, one row per detection
    log_map: np.ndarray  # sum over channels of log2 |X|, (n_doppler, n_range)
    range_axis: np.ndarray
    velocity_axis: np.ndarray
    rd_cube: np.ndarray  # after TDM compensation, (n_channels, n_doppler, n_range)


def log_cfar_1d(s: np.ndarray, cfg: LogCFAR, n_channels: int, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``(mask, noise)`` of a one-dimensional log-domain CFAR along ``axis``.

    Without ``wrap``, cells too close to an edge to have a full window on both sides use the side that is
    inside the map (for every mode).
    """
    x = np.moveaxis(np.asarray(s, float), axis, -1)
    n, w, g = x.shape[-1], int(cfg.window), int(cfg.guard)
    if 2 * (w + g) >= n:
        raise ValueError(f"2 * (window + guard) = {2 * (w + g)} must be smaller than the axis length {n}")
    if cfg.mode not in ("ca", "caso", "cago"):
        raise ValueError(f"unknown CFAR mode {cfg.mode!r}; choose 'ca', 'caso' or 'cago'")
    lags = np.arange(g + 1, g + w + 1)
    i = np.arange(n)
    left = x[..., (i[:, None] - lags) % n].mean(axis=-1)
    right = x[..., (i[:, None] + lags) % n].mean(axis=-1)
    noise = {"ca": 0.5 * (left + right), "caso": np.minimum(left, right), "cago": np.maximum(left, right)}[cfg.mode]
    if not cfg.wrap:
        noise = np.where(i < w + g, right, np.where(i >= n - w - g, left, noise))
    mask = x > noise + cfg.threshold_db / DB_PER_LOG2 * n_channels
    return np.moveaxis(mask, -1, axis), np.moveaxis(noise, -1, axis)


def _rows(wf):
    """``(azimuth channels, their step, elevated channels, height)``: the longest horizontal line of virtual
    antennas and, if there is one, a second row centred over it. Positions in wavelengths."""
    p = np.asarray(wf.positions, float) / wf.wavelength
    levels = np.unique(np.round(p[:, 1], 6))
    rows = [np.flatnonzero(np.isclose(p[:, 1], v, atol=1e-5)) for v in levels]
    rows = [r[np.argsort(p[r, 0], kind="stable")] for r in rows]
    if len(rows) > 2:
        raise ValueError("the TI-style angle step needs one or two horizontal rows of antennas")
    az = max(rows, key=len)
    step = np.diff(p[az, 0])
    if len(az) < 2 or not np.allclose(step, step[0], atol=1e-6) or not step[0] > 0:
        raise ValueError("the azimuth row must be evenly spaced")
    if len(rows) == 1:
        return az, float(step[0]), None, 0.0
    el = rows[0] if rows[1] is az else rows[1]
    if not np.isclose(p[el, 0].mean(), p[az, 0].mean(), atol=1e-6) or (
        len(el) > 1 and not np.allclose(np.diff(p[el, 0]), step[0], atol=1e-6)
    ):
        raise ValueError("the elevated row must be centred over the azimuth row with the same spacing")
    return az, float(step[0]), el, float(p[el[0], 1] - p[az[0], 1])


def direction_cosines(x: np.ndarray, wf, n_fft: int = 64, bins=None) -> tuple[np.ndarray, np.ndarray]:
    r"""``(u, w)`` per snapshot from ``x`` (n_snapshots, n_channels): the angle FFT and the two-row phase.

    :math:`u = \sin(az)\cos(el)` is the centre of the biggest FFT bin. For w, both rows are read at that bin
    :math:`\psi_k`. A row whose middle sits at horizontal position m has phase :math:`m(\psi - \psi_k)` plus
    :math:`2\pi h w/\lambda` for its height h. The rows share the same middle, so the horizontal part
    cancels exactly in :math:`\arg(P_2 P_1^*)`, even when the target lies between bins.
    ``bins`` reads the direction at these FFT bins (one per snapshot) instead of at the biggest.
    """
    x = np.atleast_2d(np.asarray(x))
    az, step, el, height = _rows(wf)
    p = np.asarray(wf.positions, float)[:, 0] / wf.wavelength
    spec = np.fft.fft(x[:, az], n=n_fft, axis=-1)
    k = np.argmax(np.abs(spec), axis=-1) if bins is None else np.asarray(bins)
    freq = np.where(k < n_fft // 2, k, k - n_fft) / n_fft  # cycles per element
    u = freq / step
    if el is None:
        return u, np.zeros(len(x))
    mid = p[az].mean()
    beam = np.exp(-2j * np.pi * u[:, None] * (p[None, :] - mid))
    p1 = np.sum(x[:, az] * beam[:, az], axis=-1)
    p2 = np.sum(x[:, el] * beam[:, el], axis=-1)
    return u, np.angle(p2 * np.conj(p1)) / (2 * np.pi * height)


def second_direction_bin(power: np.ndarray, share: float) -> np.ndarray:
    """Per row of angle-FFT ``power`` (n_snapshots, n_fft): the bin of a second peak, or -1.

    Walk down both sides of the highest peak until the power rises again: everything passed is the first peak's
    own lobe. The highest bin outside it counts if it holds at least ``share`` of the first peak's power.
    """
    power = np.atleast_2d(power)
    n = power.shape[1]
    out = np.full(len(power), -1)
    for i, p in enumerate(power):
        k = int(np.argmax(p))
        a = b = 0
        while a < n - 1 and p[(k - a - 1) % n] < p[(k - a) % n]:
            a += 1
        while b < n - 1 - a and p[(k + b + 1) % n] < p[(k + b) % n]:
            b += 1
        rest = (k + np.arange(b + 1, n - a)) % n
        if len(rest):
            j = rest[np.argmax(p[rest])]
            if p[j] >= share * p[k]:
                out[i] = j
    return out


def ti_style_points(raw: np.ndarray, wf, settings: TIStyleSettings | None = None) -> TIStyleResult:
    """Raw samples of one frame ``(n_rx, n_chirps, n_samples)`` -> points, the way TI's documents describe.

    ``wf`` is an :class:`~radarbench.FMCW` or :class:`~radarbench.TDMMIMO` waveform. Returns a
    :class:`TIStyleResult`; ``PointCloud.from_detections(result.detections)`` makes a cloud. ``snr_db`` is per
    channel, over the range CFAR's noise. Directions with :math:`u^2 + w^2 > 1` do not exist and are dropped.
    """
    s = settings or TIStyleSettings()
    raw = np.asarray(raw)
    if raw.shape != wf.raw_shape:
        raise ValueError(f"raw shape {raw.shape} != (n_rx, n_chirps, n_samples) {wf.raw_shape}")
    x = wf.to_virtual(raw) if hasattr(wf, "to_virtual") else raw
    rc = wf.range_compress(x, s.range_window, None)
    if s.clutter_removal:
        rc = remove_static_clutter(rc)
    rd = doppler_process(rc, s.doppler_window)
    ra, va = wf.range_axis(None), wf.velocity_axis(None)
    n_ch = rd.shape[0]
    log_map = np.sum(np.log2(np.maximum(np.abs(rd), 1e-300)), axis=0)
    m_d, _ = log_cfar_1d(log_map, s.doppler_cfar, n_ch, axis=0)
    m_r, noise = log_cfar_1d(log_map, s.range_cfar, n_ch, axis=1)
    hits = m_d & m_r
    hits[:, : s.first_range_bin] = False
    if s.grouping == "both":
        cells = np.argwhere(local_maxima(log_map, hits))
    elif s.grouping == "doppler":
        cells = np.argwhere(hits & (log_map >= np.roll(log_map, 1, 0)) & (log_map >= np.roll(log_map, -1, 0)))
    else:
        raise ValueError(f"unknown grouping {s.grouping!r}; choose 'both' or 'doppler'")
    if s.max_points is not None:  # the board lists Doppler FFT bins 0, 1, ... n/2 - 1, -n/2 ... -1, ranges ascending
        bin_ = np.mod(np.round(va[cells[:, 0]] / (va[1] - va[0])).astype(int), len(va))
        cells = cells[np.lexsort((cells[:, 1], bin_))]
    if hasattr(wf, "compensate_doppler"):
        rd = wf.compensate_doppler(rd, va)
    dets: list[Detection] = []
    keep = np.zeros(len(cells), bool)
    if len(cells):
        x = rd[:, cells[:, 0], cells[:, 1]].T
        u, w = direction_cosines(x, wf, s.angle_fft_size)
        if s.second_peak is not None:
            two = second_direction_bin(
                np.abs(np.fft.fft(x[:, _rows(wf)[0]], n=s.angle_fft_size, axis=-1)) ** 2, s.second_peak
            )
            extra = np.flatnonzero(two >= 0)
            u2, w2 = direction_cosines(x[extra], wf, s.angle_fft_size, two[extra]) if len(extra) else (u[:0], w[:0])
            order = np.argsort(np.r_[np.arange(len(cells)), extra + 0.5], kind="stable")
            cells, u, w = np.concatenate([cells, cells[extra]])[order], np.r_[u, u2][order], np.r_[w, w2][order]
        keep = u**2 + w**2 <= 1.0
        if s.max_points is not None:
            keep &= np.cumsum(keep) <= s.max_points
        for (d, r), uu, ww in zip(cells[keep], u[keep], w[keep]):
            el = math.asin(ww)
            az = math.atan2(uu, math.sqrt(max(1.0 - uu * uu - ww * ww, 0.0)))
            snr = (log_map[d, r] - noise[d, r]) / n_ch * DB_PER_LOG2
            dets.append(
                Detection(
                    float(ra[r]),
                    float(va[d]),
                    math.degrees(az),
                    float(snr),
                    float(np.sum(np.abs(rd[:, d, r]) ** 2)),
                    int(r),
                    int(d),
                    math.degrees(el),
                )
            )
    return TIStyleResult(dets, cells[keep], log_map, ra, va, rd)
