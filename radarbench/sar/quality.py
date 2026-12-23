"""Image quality against theory: resolution, sidelobes, position and moving-target shifts.

First principles
----------------
The image of a single point is the system's *impulse response* (IPR). Three
numbers summarise it, measured on a cut through the peak along range and along
cross-range:

* **Resolution** = the -3 dB width of the main lobe. For a flat spectrum of
  width B (range) the IPR is a sinc whose -3 dB width is ``0.886 c / (2B)``;
  ``c / (2B)`` itself is the peak-to-first-null distance (Rayleigh). In
  cross-range the "bandwidth" is the spread of look angles: a straight aperture
  L at range R gives ``lambda R / (2L)``, and in general an angular span
  Delta-theta gives ``lambda / (4 sin(Delta-theta / 2))`` (the same thing for
  small angles). Tapering (windowing) widens the lobe by a known factor.
* **PSLR** (peak sidelobe ratio): highest sidelobe / peak. -13.26 dB for a sinc,
  about -31.5 dB with a Hann taper.
* **ISLR** (integrated sidelobe ratio): energy outside the main lobe / energy in
  it. About -9.7 dB for a sinc (main lobe between the first nulls).

The window factors are not hard-coded: :func:`window_irf` measures them from the
window itself, so any window in :mod:`radarbench.processing` has a prediction.

Moving targets (Raney 1971; Jakowatz sec. 5; Richards ch. 8)
-----------------------------------------------------------
A scatterer that moves *radially* at v_r (positive = receding) adds
``v_r * t`` to its range history. To first order that is the same linear range
change a stationary scatterer a distance ``-R v_r / V`` further along the track
would have (V = platform speed), so the image shows the target displaced in
cross-range by

    delta_x = - R * v_r / V

-- the famous "train off the track" effect. Why: the image puts every scatterer
where its echo's range stops changing (zero Doppler). For a still scatterer that
is the track position closest to it. For a receding one, the platform must
already be moving *towards* it fast enough to cancel v_r, which happens
``R v_r / V`` *before* the closest point, i.e. behind it along the direction of
travel. So V here is the platform velocity along +x **with its sign**
(:attr:`Track.velocity_x`): a platform travelling towards -x (V < 0) displaces
the same target the opposite way. :func:`moving_target_shift` gives the
prediction; :func:`radial_velocity_from_shift` inverts a measured shift into a
velocity, which is how we check Doppler against truth in a SAR image.
"""

from __future__ import annotations

import numpy as np

from ..processing import get_window
from ..waveforms.base import C
from .compress import bandwidth, centre_wavelength

# --------------------------------------------------------------------------
# 1-D impulse-response measurement
# --------------------------------------------------------------------------


def measure_irf(values: np.ndarray, coords: np.ndarray, index: int | None = None) -> dict:
    """Peak position, -3 dB width, PSLR and ISLR of a 1-D cut through a peak.

    ``values`` may be complex or magnitude; ``coords`` must be uniformly spaced
    and fine (at least ~4 samples per -3 dB width). The main lobe runs between the
    first minima either side of the peak; sidelobe energy is summed over the rest
    of the cut. ``index`` measures the lobe at that sample instead of the cut's
    global maximum (for a cut that also crosses a brighter neighbour). (The walk to the first minimum starts below
    -10 dB, so a little ripple on the main lobe's skirt does not end the main lobe early.)"""
    p = np.abs(np.asarray(values)) ** 2
    x = np.asarray(coords, float)
    n = len(p)
    i = int(np.argmax(p)) if index is None else int(index)
    pk = p[i]
    nan = float("nan")
    res = {"peak": nan, "width_3db": nan, "pslr_db": nan, "islr_db": nan, "peak_value": float(np.sqrt(pk))}
    if n < 5 or pk <= 0:
        return res
    dx = x[1] - x[0]
    # sub-sample peak: parabola through log-magnitude
    if 0 < i < n - 1:
        y0, y1, y2 = np.log(p[i - 1 : i + 2] + 1e-300)
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        res["peak"] = float(x[i] + np.clip(off, -0.5, 0.5) * dx)
    else:
        res["peak"] = float(x[i])
    half = pk / 2

    def crossing(direction):
        j = i
        while 0 <= j + direction < n and p[j + direction] > half:
            j += direction
        k = j + direction
        if not 0 <= k < n:
            return None
        # linear interpolation of power between j (above) and k (below)
        f = (p[j] - half) / (p[j] - p[k])
        return x[j] + f * (x[k] - x[j])

    lo, hi = crossing(-1), crossing(+1)
    if lo is not None and hi is not None:
        res["width_3db"] = float(hi - lo)

    def null(direction):
        # walk down the main lobe to -10 dB first (so a small ripple on the lobe's skirt cannot
        # end it early), then on to the first minimum
        j = i
        while 0 <= j + direction < n and p[j + direction] > pk * 0.1:
            j += direction
        while 0 <= j + direction < n and p[j + direction] < p[j]:
            j += direction
        return j

    a, b = null(-1), null(+1)
    side = np.concatenate([p[:a], p[b + 1 :]])
    main = p[a : b + 1]
    if len(side) and (a > 0 or b < n - 1):
        res["pslr_db"] = float(10 * np.log10(side.max() / pk))
        res["islr_db"] = float(10 * np.log10(side.sum() / main.sum()))
    return res


def window_irf(window="rect", n: int = 256, oversample: int = 64) -> dict:
    """Theory for a taper: -3 dB width (in units of the un-tapered Rayleigh resolution),
    PSLR and ISLR of the spectrum of ``window`` (computed, not tabulated).

    For 'rect' this returns width 0.886, PSLR -13.26 dB, ISLR about -9.7 dB.
    """
    w = get_window(window, n)
    m = n * oversample
    s = np.fft.fftshift(np.fft.fft(w, m))
    u = (np.arange(m) - m // 2) / oversample  # in Rayleigh units (bins of the un-padded FFT)
    sel = np.abs(u) <= 60
    r = measure_irf(s[sel], u[sel])
    return {"width_factor": r["width_3db"], "pslr_db": r["pslr_db"], "islr_db": r["islr_db"]}


# --------------------------------------------------------------------------
# theory
# --------------------------------------------------------------------------


def range_resolution_theory(wf, window="rect") -> float:
    """Predicted -3 dB range width, m: ``width_factor(window) * c / (2 B)``."""
    return float(window_irf(window)["width_factor"] * C / (2 * bandwidth(wf)))


def cross_range_resolution_theory(wavelength: float, range_m: float, aperture_m: float, window="rect") -> float:
    """Predicted -3 dB cross-range width, m: ``width_factor(window) * lambda R / (2 L)``."""
    return float(window_irf(window)["width_factor"] * wavelength * range_m / (2 * aperture_m))


def angular_resolution(wavelength: float, delta_theta: float, window="rect") -> float:
    """Predicted -3 dB cross-range width for an angular span ``delta_theta`` (rad):
    ``width_factor * lambda / (4 sin(delta_theta / 2))``. Use with
    :meth:`Track.angular_span` for curved (e.g. circular) apertures."""
    return float(window_irf(window)["width_factor"] * wavelength / (4 * np.sin(delta_theta / 2)))


def moving_target_shift(range_m: float, radial_velocity: float, platform_speed: float) -> float:
    """Predicted cross-range displacement of a radially moving target: ``-R v_r / V`` (m).

    ``radial_velocity``: + = receding. ``platform_speed``: the platform's velocity along +x
    *with its sign* (:attr:`Track.velocity_x`); pass a negative value for a platform that
    travelled towards -x, and the predicted shift changes sign with it.
    """
    return float(-range_m * radial_velocity / platform_speed)


def radial_velocity_from_shift(shift_m: float, range_m: float, platform_speed: float) -> float:
    """Invert :func:`moving_target_shift`: ``v_r = -shift * V / R`` (m/s, + = receding;
    V signed along +x, as there)."""
    return float(-shift_m * platform_speed / range_m)


def grating_lobe_offsets(wavelength: float, spacing: float, sin_target: float = 0.0) -> list[float]:
    """Directions (sin of angle) where an under-sampled aperture repeats a target.

    Two-way phase changes by ``4 pi d sin(theta) / lambda`` per step, so the
    pattern repeats every ``Delta sin(theta) = lambda / (2 d)``. With ``d <= lambda/4``
    the repeat lies outside the visible region (|sin| <= 1) for any target.
    """
    step = wavelength / (2 * spacing)
    out = []
    for m in (-2, -1, 1, 2):
        s = sin_target + m * step
        if abs(s) <= 1:
            out.append(float(s))
    return out


# --------------------------------------------------------------------------
# 2-D point-target analysis
# --------------------------------------------------------------------------


def _local_peak(mag: np.ndarray, xg, yg, x0, y0, radius_x, radius_y, nearest: bool = False):
    """Pixel of the peak near (x0, y0). ``nearest=False``: the brightest pixel in the box.
    ``nearest=True``: of the local maxima in the box within 6 dB of its brightest, the one
    closest to (x0, y0) (so two resolved neighbours each find their own peak)."""
    sel = (np.abs(xg[None, :] - x0) <= radius_x) & (np.abs(yg[:, None] - y0) <= radius_y)
    if not sel.any():
        return None
    m = np.where(sel, mag, -1)
    iy, ix = np.unravel_index(int(np.argmax(m)), m.shape)
    if not nearest:
        return iy, ix
    pad = np.pad(m, 1, constant_values=-1)
    core = pad[1:-1, 1:-1]
    is_max = sel & (core >= 0.5 * m[iy, ix])
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                is_max &= core >= pad[1 + dy : pad.shape[0] - 1 + dy, 1 + dx : pad.shape[1] - 1 + dx]
    cand = np.argwhere(is_max)
    if len(cand) == 0:
        return iy, ix
    d = np.hypot((xg[cand[:, 1]] - x0) / max(radius_x, 1e-12), (yg[cand[:, 0]] - y0) / max(radius_y, 1e-12))
    j = int(np.argmin(d))
    return int(cand[j, 0]), int(cand[j, 1])


def impulse_response(img: np.ndarray, x_grid, y_grid, near=None, radius=None) -> dict:
    """Measure the point response near ``near = (x, y)`` (default: the brightest pixel).

    Cuts run along the grid axes through the local peak: along x (cross-range for a
    track along x) and along y (range, for a target near broadside). Returns
    ``x, y`` (sub-pixel peak), ``cross_range`` and ``range`` dicts from
    :func:`measure_irf`, and ``peak_value``. ``radius = (rx, ry)`` limits the search.
    """
    xg, yg = np.asarray(x_grid, float), np.asarray(y_grid, float)
    mag = np.abs(img)
    if near is None:
        iy, ix = np.unravel_index(int(np.argmax(mag)), mag.shape)
    else:
        rx, ry = radius if radius is not None else (np.inf, np.inf)
        found = _local_peak(mag, xg, yg, near[0], near[1], rx, ry)
        if found is None:
            raise ValueError("no pixels inside the search radius")
        iy, ix = found
    cr = measure_irf(mag[iy, :], xg)
    rg = measure_irf(mag[:, ix], yg)
    # re-centre the sub-pixel peak on the local maximum (the cut's global max could be another target)
    cr_loc = measure_irf(mag[iy, max(ix - 2, 0) : ix + 3], xg[max(ix - 2, 0) : ix + 3])
    rg_loc = measure_irf(mag[max(iy - 2, 0) : iy + 3, ix], yg[max(iy - 2, 0) : iy + 3])
    return {
        "x": cr_loc["peak"],
        "y": rg_loc["peak"],
        "cross_range": cr,
        "range": rg,
        "peak_value": float(mag[iy, ix]),
        "index": (int(iy), int(ix)),
    }


def radial_cuts(
    img: np.ndarray, x_grid, y_grid, point, origin=(0.0, 0.0), half_length: float = 5.0, step: float | None = None
) -> dict:
    """Range and cross-range cuts through ``point`` along the line of sight from ``origin``.

    For a target off to the side, "range" is along the line from the track centre
    to the target and "cross-range" is perpendicular to it -- not the grid's y and x.
    The magnitude image is sampled along both lines by bilinear interpolation and
    measured with :func:`measure_irf`. Returns ``{"range": ..., "cross_range": ...}``.
    """
    from .omegak import _bilinear

    xg, yg = np.asarray(x_grid, float), np.asarray(y_grid, float)
    step = step or 0.25 * min(xg[1] - xg[0], yg[1] - yg[0])
    p, o = np.asarray(point, float)[:2], np.asarray(origin, float)[:2]
    u = (p - o) / np.linalg.norm(p - o)
    v = np.array([u[1], -u[0]])
    s = np.arange(-half_length, half_length + step / 2, step)
    mag = np.abs(img)
    out = {}
    for name, d in (("range", u), ("cross_range", v)):
        q = p[None, :] + s[:, None] * d[None, :]
        out[name] = measure_irf(_bilinear(mag, xg, yg, q[:, 0], q[:, 1]), s)
    return out


def _isolated_cut(mag_line: np.ndarray, coords: np.ndarray, centre_index: int, half_width_m: float):
    lo = np.searchsorted(coords, coords[centre_index] - half_width_m)
    hi = np.searchsorted(coords, coords[centre_index] + half_width_m)
    return mag_line[lo:hi], coords[lo:hi], centre_index - lo


def point_target_metrics(
    img, x_grid, y_grid, truth, wf, aperture_m: float, window="hann", aperture_window=None
) -> dict:
    """Summary metrics for an image of known point targets (the Studio SAR table).

    ``truth`` is a list of ``(x, y, ...)``; ``aperture_m`` the synthetic-aperture
    length. Each target is searched within about 2 resolution cells of truth and
    counts as found only at a distinct local maximum (two targets merged into one
    peak count once, with the closer target); its
    cuts are limited to +/- 12 cells so neighbours do not count as sidelobes.
    Keys: ``range_error_m``, ``cross_range_error_m`` (RMS peak offset),
    ``range_res_m``, ``cross_range_res_m`` (mean measured -3 dB widths),
    ``range_res_theory_m``, ``cross_range_res_theory_m`` (mean over targets),
    ``pslr_db``, ``islr_db`` (worst over targets and both cuts), ``n_found``.
    NaN where undefined (e.g. no truth).
    """
    nan = float("nan")
    keys = [
        "range_error_m",
        "cross_range_error_m",
        "range_res_m",
        "cross_range_res_m",
        "range_res_theory_m",
        "cross_range_res_theory_m",
        "pslr_db",
        "islr_db",
    ]
    out = {k: nan for k in keys}
    out["n_found"] = 0
    if not truth:
        return out
    xg, yg = np.asarray(x_grid, float), np.asarray(y_grid, float)
    mag = np.abs(img)
    lam = centre_wavelength(wf)
    rr_th = range_resolution_theory(wf, window if window is not None else "rect")
    errs_r, errs_x, w_r, w_x, th_x, psl, isl, claimed = [], [], [], [], [], [], [], []
    for t in truth:
        x0, y0 = float(t[0]), float(t[1])
        r0 = float(np.hypot(x0, y0))
        cr_th = cross_range_resolution_theory(lam, r0, aperture_m, aperture_window or "rect")
        th_x.append(cr_th)
        found = _local_peak(mag, xg, yg, x0, y0, 2 * cr_th, 2 * rr_th, nearest=True)
        if found is None:
            continue
        iy, ix = found
        # must be a real peak, not just the edge of the search box sitting on a sidelobe ...
        if mag[iy, ix] < 0.1 * mag.max():
            continue
        # ... a true local maximum ...
        nb = mag[max(iy - 1, 0) : iy + 2, max(ix - 1, 0) : ix + 2]
        if mag[iy, ix] < nb.max():
            continue
        # ... and not a peak already claimed by another target (two merged targets = one found)
        if any(abs(iy - a) <= 1 and abs(ix - b) <= 1 for a, b in claimed):
            continue
        claimed.append((iy, ix))
        line_x, cx, jx = _isolated_cut(mag[iy, :], xg, ix, 12 * cr_th)
        line_y, cy, jy = _isolated_cut(mag[:, ix], yg, iy, 12 * rr_th)
        mx, my = measure_irf(line_x, cx, jx), measure_irf(line_y, cy, jy)
        out["n_found"] += 1
        errs_x.append(mx["peak"] - x0)
        errs_r.append(my["peak"] - y0)
        w_x.append(mx["width_3db"])
        w_r.append(my["width_3db"])
        psl += [mx["pslr_db"], my["pslr_db"]]
        isl += [mx["islr_db"], my["islr_db"]]

    def rms(v):
        v = np.asarray(v, float)
        return float(np.sqrt(np.nanmean(v**2))) if len(v) and np.isfinite(v).any() else nan

    def mean(v):
        v = np.asarray(v, float)
        return float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else nan

    def worst(v):
        v = np.asarray(v, float)
        return float(np.nanmax(v)) if len(v) and np.isfinite(v).any() else nan

    out.update(
        range_error_m=rms(errs_r),
        cross_range_error_m=rms(errs_x),
        range_res_m=mean(w_r),
        cross_range_res_m=mean(w_x),
        range_res_theory_m=rr_th,
        cross_range_res_theory_m=mean(th_x),
        pslr_db=worst(psl),
        islr_db=worst(isl),
    )
    return out


def image_entropy(img: np.ndarray) -> float:
    """Shannon entropy of the normalised image intensity (lower = sharper / better focused)."""
    p = np.abs(img) ** 2
    p = p / p.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def image_contrast(img: np.ndarray) -> float:
    """std(|img|^2) / mean(|img|^2): rises as energy concentrates into sharp points."""
    p = np.abs(img) ** 2
    return float(p.std() / p.mean())
