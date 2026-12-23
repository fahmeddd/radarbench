"""Range-migration (omega-k) imaging with Stolt interpolation, for straight uniform tracks.

First principles
----------------
Record ``D(x, k) = sum exp(-j 2 k R)`` with ``R = sqrt((x - x0)^2 + rho0^2)``
along a straight track (positions x every dx) at wavenumbers k across the band.
A Fourier transform along the track turns each scatterer's hyperbola into
(method of stationary phase; Soumekh ch. 4, Cumming & Wong ch. 8,
Carrara et al. ch. 10):

    D(kx, k) ~ exp(-j kx x0 - j sqrt(4k^2 - kx^2) rho0)

So with ``ky = sqrt(4k^2 - kx^2)`` the data are a plain 2-D Fourier transform of
the scene, ``exp(-j (kx x0 + ky rho0))``, just sampled on a *curved* grid. The
algorithm:

1. FFT along the track -> ``D(kx, k)``.
2. Reference-function multiply: ``exp(+j ky r_ref)`` focuses the reference
   range ``r_ref`` perfectly and leaves the rest slowly varying (easy to resample).
3. **Stolt interpolation**: resample each kx row from uniform k onto uniform ky
   (``k = sqrt(ky^2 + kx^2) / 2``) with a windowed-sinc interpolator. This one
   step corrects range migration for *every* range at once -- the hyperbola
   curvature, range walk from squint, and the change of focus with range.
4. 2-D inverse Fourier transform -> image in (x, slant range rho). Here it is
   evaluated directly at the requested pixels (a DFT as two matrix products),
   which is exact and avoids interpolating the image afterwards.

It is exact for a straight, uniformly sampled track and much faster than
backprojection (FFTs instead of pulses x pixels), which is why many coffee-can
references use it. It cannot handle curved or noisy tracks; use backprojection
(or autofocus) for those.

Output: magnitudes match backprojection (a ``sqrt(rho)`` radiometric factor
from the stationary-phase step is undone); the phase reference differs, so
compare magnitudes, not phases.
"""

from __future__ import annotations

import numpy as np

from ..processing import get_window
from .compress import sinc_interp, wavenumber_data
from .geometry import Track, rail_track


def _bilinear(img: np.ndarray, xa: np.ndarray, ya: np.ndarray, xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of ``img (len(ya), len(xa))`` (ascending axes) at points (xq, yq)."""
    fx = (xq - xa[0]) / (xa[1] - xa[0])
    fy = (yq - ya[0]) / (ya[1] - ya[0])
    ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
    ok = (ix >= 0) & (ix < len(xa) - 1) & (iy >= 0) & (iy < len(ya) - 1)
    ix, iy = np.clip(ix, 0, len(xa) - 2), np.clip(iy, 0, len(ya) - 2)
    tx, ty = fx - ix, fy - iy
    v = (
        (1 - tx) * (1 - ty) * img[iy, ix]
        + tx * (1 - ty) * img[iy, ix + 1]
        + (1 - tx) * ty * img[iy + 1, ix]
        + tx * ty * img[iy + 1, ix + 1]
    )
    return np.where(ok, v, 0)


def omega_k(
    raw: np.ndarray,
    wf,
    positions_x=None,
    x_grid=None,
    y_grid=None,
    window="hann",
    upsample: int = 4,
    r_ref: float | None = None,
    aperture_window=None,
    pad_x: int = 2,
    track: Track | None = None,
    return_native: bool = False,
):
    """Omega-k (range-migration) image of a straight, uniformly sampled track along x.

    Same calling convention as :func:`~radarbench.sar.backproject`: returns a complex
    image ``(len(y_grid), len(x_grid))`` in the plane z = 0. The track may sit at
    any constant ``y`` and height ``z``; slant range is mapped to ground range ``y``
    exactly. The final inverse transform is evaluated directly at the grid's x
    columns and y rows (a matrix DFT), so no image-domain interpolation is needed.
    ``upsample`` is accepted for API symmetry with backprojection and ignored.
    ``pad_x`` zero-pads along the track so energy from outside the track span does
    not wrap around. ``return_native=True`` also returns
    ``(image, x_axis, slant_range_axis)``.
    """
    if isinstance(positions_x, Track):
        track = positions_x
    elif track is None:
        track = rail_track(positions_x)
    if not track.is_straight_uniform():
        raise ValueError("omega-k needs a straight, evenly spaced track along x (use backproject otherwise)")
    order = np.argsort(track.x)
    xs = track.x[order]
    dx = float(np.mean(np.diff(xs)))
    yt, zt = float(track.positions[0, 1]), float(track.positions[0, 2])
    d, k = wavenumber_data(np.atleast_2d(raw)[order], wf, window)
    n_x, n_k = d.shape
    if aperture_window is not None:
        d = d * get_window(aperture_window, n_x)[:, None]
    if y_grid is None:
        raise ValueError("give x_grid and y_grid (the output image grid)")
    yg = np.asarray(y_grid, float)
    rho_of_y = np.sqrt((yg - yt) ** 2 + zt**2)
    if r_ref is None:
        r_ref = float(0.5 * (rho_of_y.min() + rho_of_y.max()))

    # 1. FFT along the track (zero-padded)
    xg = np.asarray(x_grid, float)
    # Range gate + decimate in k: only echoes whose slant range can reach a pixel matter. Keeping just
    # those range bins lets the band be sampled more coarsely (fewer k samples, smaller Stolt grid) and
    # stops echoes from outside the scene folding into it.
    d, k = _range_gate(
        d,
        k,
        float(rho_of_y.min()),
        float(np.sqrt(rho_of_y.max() ** 2 + (np.max(np.abs(np.concatenate([xg.min() - xs, xg.max() - xs])))) ** 2)),
    )
    n_k = len(k)
    xc = 0.5 * (xs[0] + xs[-1])
    span = 2 * max(np.max(np.abs(xg - xc)), 0.5 * (xs[-1] - xs[0])) + (xs[-1] - xs[0])  # image + track
    nx_fft = int(2 ** np.ceil(np.log2(max(max(pad_x, 1) * n_x, span / dx))))
    big = np.zeros((nx_fft, n_k), dtype=complex)
    big[:n_x] = d
    dkx = np.fft.fft(big, axis=0)
    kx = 2 * np.pi * np.fft.fftfreq(nx_fft, dx)
    # 2. reference function multiply
    # Only look angles that join a track point to a pixel can hold signal: |kx| <= 2k sin(theta_max).
    # Cropping there keeps the Stolt grid (and memory) to what the scene needs, and drops noise.
    dxs = np.array([xg.min() - xs[-1], xg.max() - xs[0]])
    rho_min = max(float(rho_of_y.min()), 1e-6)
    sin_max = min(1.0, 1.05 * float(np.max(np.abs(dxs) / np.hypot(dxs, rho_min))))
    four_k2 = 4 * k[None, :] ** 2 - kx[:, None] ** 2
    valid = (four_k2 > 0) & (np.abs(kx[:, None]) <= 2 * k[None, :] * sin_max)
    ky_of_k = np.sqrt(np.where(valid, four_k2, 0))
    dkx = np.where(valid, dkx * np.exp(1j * ky_of_k * r_ref), 0)
    # 3. Stolt: uniform ky grid inside the band that most kx rows cover
    dk = k[1] - k[0]
    ky_lo = 2 * k.min() * np.sqrt(max(1 - sin_max**2, 0.0))
    ky_hi = 2 * k.max()
    n_ky = int(np.ceil((ky_hi - ky_lo) / (2 * dk))) + 1
    ky = ky_lo + np.arange(n_ky) * 2 * dk
    st = np.zeros((nx_fft, n_ky), dtype=complex)
    rows = max(1, int(4_000_000 // max(n_ky, 1)))  # bound memory: a block of kx rows at a time
    for r0 in range(0, nx_fft, rows):
        sl = slice(r0, r0 + rows)
        u = (0.5 * np.sqrt(ky[None, :] ** 2 + kx[sl, None] ** 2) - k[0]) / dk
        st[sl] = np.where((u >= 0) & (u <= n_k - 1), sinc_interp(dkx[sl], u), 0)
    del dkx
    # 4. inverse transforms evaluated directly at the output x columns (exact: no interpolation in x,
    #    so a squinted target's fast cross-range carrier cannot ripple its peak) ...
    ex = np.exp(1j * (xg[:, None] - xs[0]) * kx[None, :]) / nx_fft  # (n_xout, nx_fft)
    img_x = ex @ st  # (n_xout, n_ky)
    del st
    x_axis = xg
    # ... and in range directly at each output row's slant range (it depends only on y for a track at
    # constant y, z), so nothing is interpolated: a squinted target's shifted range band cannot ripple.
    rq = np.sqrt((yg - yt) ** 2 + zt**2)
    kern = np.exp(1j * ky[:, None] * (rq[None, :] - r_ref))  # (n_ky, n_y)
    out = (img_x @ kern).T  # (y, x)
    # radiometric correction: the stationary-phase amplitude of omega-k falls as 1/sqrt(rho) while
    # backprojection's coherent sum does not; multiplying by sqrt(rho / r_ref) makes the two agree
    out = out * (np.sqrt(rq / r_ref) * nx_fft)[:, None]
    img, rho_axis = out, rq
    if return_native:
        return out, (img, x_axis, rho_axis)
    return out


def _range_gate(d: np.ndarray, k: np.ndarray, r_lo: float, r_hi: float, margin_cells: float = 8.0):
    """Keep only slant ranges in [r_lo, r_hi] (plus a margin) and resample k as coarsely as that allows.

    ``D(k) = sum a exp(-j 2 k R)``: an FFT over the uniform k samples is a range profile
    (bin m <-> R = pi m / (N dk)). Zeroing bins outside the gate and taking an inverse FFT
    of only the N' kept bins gives exact samples of the gated signal on a grid N/N'
    times coarser in k (Nyquist: a signal confined to a range span W needs
    dk <= pi / W).
    """
    n = d.shape[-1]
    dk = k[1] - k[0]
    cell = np.pi / (n * dk)  # metres per range bin
    # D carries exp(-j 2 n dk R), so range R sits at FFT bin m = -R / cell (mod n)
    m_lo = int(np.floor(-r_hi / cell - margin_cells))
    m_hi = int(np.ceil(-max(r_lo, 0.0) / cell + margin_cells))
    n_new = int(2 ** np.ceil(np.log2(max(m_hi - m_lo + 1, 16) * 1.25)))
    if n_new >= n:
        return d, k
    g = np.fft.fft(d, axis=-1)
    idx = (m_lo + np.arange(n_new)) % n  # bins m_lo .. m_lo + n_new - 1 (wrapping for negative ranges)
    gp = g[..., idx]
    nn = np.arange(n_new)
    d_new = np.fft.ifft(gp, axis=-1) * (n_new / n) * np.exp(2j * np.pi * m_lo * nn / n_new)[None, :]
    return d_new, k[0] + nn * dk * n / n_new
