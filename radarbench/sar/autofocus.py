"""Phase-gradient autofocus (PGA): measuring and removing the phase error of a bad track.

Why autofocus is needed
-----------------------
SAR focuses by predicting each echo's phase from the antenna position. The
prediction needs the path to a small fraction of a wavelength: a line-of-sight
error of lambda/8 changes the two-way phase by 90 degrees. At 10 GHz that is
3.75 mm -- far better than GPS, and much better than a hand-pushed cart. A
smooth (quadratic) error smears every point into a broad blob; a random error
raises the floor around every point. Autofocus estimates the error *from the
image itself*.

How PGA works (Wahl et al. 1994; Jakowatz et al. ch. 4)
-------------------------------------------------------
When the error depends only on the pulse (the same for every scatterer -- true
for a small spotlight scene), each range line of the image is the ideal line
convolved with one common blur kernel. The FFT of a range line along
cross-range is the "phase history": it carries the true scatterer's phase times
the common error ``exp(j e(n))``. PGA iterates:

1. **Centre-shift**: circularly shift the brightest pixel of each range line to
   the centre, removing each scatterer's own position (a linear phase).
2. **Window**: keep only a window around the centre, isolating the blur of that
   dominant scatterer from its neighbours. Start wide (as wide as the blur) and
   shrink as the image sharpens.
3. **Estimate the gradient**: ``de(n) = angle( sum_lines g(n) conj(g(n-1)) )`` --
   the phase difference between neighbouring aperture samples, averaged over many
   range lines, each weighted by its own energy (the maximum-likelihood
   estimator of Jakowatz & Eichel).
4. **Integrate** the gradient to get ``e(n)``, remove its mean and linear trend (they
   only move the whole image), and multiply the phase history of the *whole*
   image by ``exp(-j e(n))``.

Repeat until the correction is tiny. No model of the error is needed: PGA finds
quadratic, cubic and random errors alike.
"""

from __future__ import annotations

import numpy as np


def _to_history(img: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft(img, axis=-1), axes=-1)


def _from_history(h: np.ndarray) -> np.ndarray:
    return np.fft.ifft(np.fft.ifftshift(h, axes=-1), axis=-1)


def pga(
    img: np.ndarray,
    axis: int = 1,
    n_iter: int = 12,
    min_window: int | None = None,
    tol_rad: float = 0.02,
    line_fraction: float = 0.5,
    return_history: bool = False,
    support_db: float = -20.0,
    shrink: float = 0.7,
):
    """Phase-gradient autofocus of a complex image.

    Parameters
    ----------
    img : numpy.ndarray
        Complex image.
    axis : int
        The cross-range axis of ``img`` (1 for ``(y, x)`` images from a track along x).
    n_iter : int
        Maximum number of iterations.
    min_window : int
        Narrowest centre window, pixels (default n//8). The window decides how
        finely the error can be resolved along the aperture: a window W pixels
        wide resolves features about n/W aperture samples long, so a narrow
        window only sees smooth errors.
    tol_rad : float
        Stop when the RMS correction of one iteration falls below this, rad.
    line_fraction : float
        Use the brightest fraction of range lines (lines with a dominant
        scatterer; dark lines only add noise to the estimate).
    return_history : bool
        Also return the RMS correction of every iteration.
    support_db : float
        Aperture samples whose energy is more than this far below the strongest
        are treated as empty (no signal) and left uncorrected.

    Returns
    -------
    tuple
        ``(focused_image, phase_error)``: ``phase_error`` (rad, one value per
        cross-range FFT bin, i.e. per aperture sample, centred order) is the
        total error PGA found and removed. With ``return_history`` a third item
        lists the RMS correction of every iteration.
    """
    support_db_lin = 10 ** (support_db / 10)
    g = np.moveaxis(np.asarray(img, dtype=complex), axis, -1).copy()
    if g.ndim == 1:
        g = g[None, :]
    n_lines, n = g.shape
    total = np.zeros(n)
    hist = []
    win = None
    for _ in range(n_iter):
        mag = np.abs(g)
        energy = mag.max(axis=1)
        k = max(1, int(round(line_fraction * n_lines)))
        lines = np.argsort(energy)[::-1][:k]
        sel = g[lines]
        # 1. centre-shift the brightest pixel of each line to index 0 (circular)
        peaks = np.argmax(np.abs(sel), axis=1)
        sh = np.stack([np.roll(row, -p) for row, p in zip(sel, peaks)])
        # 2. window: width from the -10 dB extent of the averaged intensity, shrinking each pass
        avg = np.mean(np.abs(sh) ** 2, axis=0)
        avg_c = np.roll(avg, n // 2)
        above = np.flatnonzero(avg_c > avg_c.max() * 0.1)
        width = int(above[-1] - above[0] + 1) if len(above) else n
        width = int(1.5 * width)
        win = width if win is None else min(width, int(shrink * win))
        win = int(np.clip(win, min_window if min_window is not None else max(5, n // 8), n))
        idx = (np.arange(n) + n // 2) % n - n // 2  # signed distance from index 0
        sh = np.where(np.abs(idx) <= win // 2, sh, 0)
        # 3. phase-gradient estimate (energy-weighted ML form)
        h = _to_history(sh)
        prod = np.sum(h[:, 1:] * np.conj(h[:, :-1]), axis=0)
        # only aperture samples that actually hold signal are estimated; outside that support the
        # 'phase history' is noise, and correcting it would just sharpen noise
        wgt = np.sum(np.abs(h) ** 2, axis=0)
        wgt = wgt / max(wgt.max(), 1e-300)
        support = wgt > support_db_lin
        dphi = np.where(support[1:] & support[:-1], np.angle(prod), 0.0)
        phi = np.concatenate([[0.0], np.cumsum(dphi)])
        wgt = np.where(support, wgt, 0.0)
        # 4. remove mean and linear trend (they only shift the image), weighted by aperture energy
        nn = np.arange(n)
        if np.count_nonzero(wgt > 1e-6) >= 2:
            coef = np.polyfit(nn, phi, 1, w=np.sqrt(wgt))
            phi = phi - np.polyval(coef, nn)
        phi = phi - np.sum(wgt * phi) / max(wgt.sum(), 1e-300)
        rms = float(np.sqrt(np.sum(wgt * phi**2) / max(wgt.sum(), 1e-300)))
        hist.append(rms)
        phi = np.where(support, phi, 0.0)
        g = _from_history(_to_history(g) * np.exp(-1j * phi)[None, :])
        total += phi
        if rms < tol_rad:
            break
    out = np.moveaxis(g.reshape(np.moveaxis(np.asarray(img), axis, -1).shape), -1, axis)
    if return_history:
        return out, total, hist
    return out, total


def apply_phase_error(img: np.ndarray, phase: np.ndarray, axis: int = 1) -> np.ndarray:
    """Multiply the cross-range phase history of ``img`` by ``exp(j phase)`` (inject a known error)."""
    g = np.moveaxis(np.asarray(img, dtype=complex), axis, -1)
    return np.moveaxis(_from_history(_to_history(g) * np.exp(1j * np.asarray(phase))), -1, axis)


def residual_phase_rms(true_error: np.ndarray, estimate: np.ndarray, weights: np.ndarray | None = None) -> float:
    """RMS of ``true - estimate`` after removing mean and linear trend (which only shift the image).

    The difference is first wrapped to (-pi, pi] and unwrapped, because a 2 pi
    step between two aperture samples is physically no error at all.
    """
    r = np.unwrap(np.angle(np.exp(1j * (np.asarray(true_error, float) - np.asarray(estimate, float)))))
    n = np.arange(len(r))
    w = np.ones(len(r)) if weights is None else np.asarray(weights, float)
    coef = np.polyfit(n, r, 1, w=np.sqrt(w))
    r = r - np.polyval(coef, n)
    r = r - np.sum(w * r) / w.sum()
    return float(np.sqrt(np.sum(w * r * r) / w.sum()))


def pga_backprojection(img: np.ndarray, x_grid, y_grid, track, wavelength: float, z: float = 0.0, **kw):
    """PGA for a backprojected image on an (x, y) grid (track along x).

    Why two extra steps: in a backprojected image, the pulse at track position
    x_p shows up at cross-range spatial frequency ``2k (x_p - x0) / R``. It depends
    on *where the target is* (x0 and R), so the "one blur kernel for everybody"
    model PGA relies on fails for a wide or deep scene. So, before PGA:

    1. multiply by ``exp(-j 2 k_c |q - A_mid|)`` (A_mid = track centre, k_c at the
       band centre): this removes each pixel's own look-direction carrier, leaving
       frequency ``2k x_p / R`` for every target at range R;
    2. resample each range row in *angle*, ``x' = x_mid + (x - x_mid) R_ref / R``,
       so the frequency becomes ``2k x_p / R_ref`` for every row.

    Now one aperture sample maps to one spatial frequency everywhere (as in a
    polar-format image). PGA runs along x, and both steps are undone.

    Image width matters: a row W metres wide pins its spectrum down only every
    ``2 pi / W`` rad/m, so the grid must be several times wider than the blur
    (and than the targets' spread) or PGA cannot represent the error. Form the
    image for autofocus on a generous x extent and crop afterwards. Returns
    ``(focused_image, phase_error)`` like :func:`pga` (plus the history if
    ``return_history=True``).
    """
    xg, yg = np.asarray(x_grid, float), np.asarray(y_grid, float)
    X, Y = np.meshgrid(xg, yg)
    a = track.positions[len(track) // 2]
    r_mid = np.sqrt((X - a[0]) ** 2 + (Y - a[1]) ** 2 + (z - a[2]) ** 2)
    ramp = np.exp(-2j * (2 * np.pi / wavelength) * r_mid)
    rho = np.sqrt((yg - a[1]) ** 2 + (z - a[2]) ** 2)
    rho_ref = float(np.median(rho))
    g = img * ramp

    def rescale(rows, forward):
        out = np.empty_like(rows)
        for i, r in enumerate(rho):
            s = r / rho_ref if forward else rho_ref / r
            xs = a[0] + (xg - a[0]) * s  # where to read the original row
            out[i] = np.interp(xs, xg, rows[i].real, 0, 0) + 1j * np.interp(xs, xg, rows[i].imag, 0, 0)
        return out

    res = pga(rescale(g, True), axis=1, **kw)
    return (rescale(res[0], False) / ramp,) + tuple(res[1:])
