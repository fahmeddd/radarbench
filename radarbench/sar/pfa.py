"""Polar-format imaging (PFA) for spotlight data.

First principles
----------------
In spotlight mode every pulse looks at the same scene centre O. First remove
the phase of O itself from every pulse (``motion compensation to scene centre``):
multiply wavenumber sample k of pulse n by ``exp(+j 2 k |A_n - O|)``. What is left
for a scatterer at offset q from O is, in the far field,

    exp(-j 2k (|A_n - O - q| - |A_n - O|)) ~ exp(+j K_n . q),   K_n = 2k u_n

with ``u_n`` the unit vector from O towards the antenna. So each pulse fills one
*radial line* of the scene's 2-D Fourier transform, at the angle the radar
looked from, and the data lie on a **polar grid** of spatial frequencies
(Jakowatz et al. ch. 3; Carrara et al. ch. 3). Resample them onto a rectangular
grid -- here the classic two 1-D steps, range then azimuth ("keystone") -- and one
2-D FFT gives the image.

Validity: the plane-wave step assumes the scene is small compared with the
range (scene radius ``r0`` stays focused while roughly
``r0 < 2 rho_x sqrt(R / lambda)``, Jakowatz eq. 3.68); further out, wavefront
curvature defocuses. Use backprojection (exact) for large scenes.
"""

from __future__ import annotations

import numpy as np

from .compress import sinc_interp, wavenumber_data
from .geometry import Track
from .omegak import _bilinear


def polar_format(
    raw: np.ndarray,
    wf,
    track: Track,
    scene_centre=(0.0, 0.0, 0.0),
    x_grid=None,
    y_grid=None,
    window="hann",
    upsample: int = 2,
    return_native: bool = False,
):
    """Polar-format image of spotlight data, resampled onto ``(len(y_grid), len(x_grid))`` at z = 0.

    Works for any track that keeps ``scene_centre`` in view over a modest angle
    (linear or circular arc). The image is at baseband (compare magnitudes). With
    ``return_native=True`` also returns ``(img, X, Y)`` on the algorithm's own
    (rotated) grid, which is the natural input for :func:`~radarbench.sar.pga`
    (its cross-range axis is exactly the Fourier pair of the aperture).
    """
    d, k = wavenumber_data(np.atleast_2d(raw), wf, window)
    o = np.asarray(scene_centre, float)
    if len(o) == 2:
        o = np.array([o[0], o[1], 0.0])
    a = track.positions
    rel = a - o[None, :]
    rc = np.linalg.norm(rel, axis=1)
    d = d * np.exp(2j * k[None, :] * rc[:, None])  # motion compensation to scene centre
    u = rel / rc[:, None]
    uh = u[:, :2]  # ground-plane projection (z of the scene is 0)
    e_r = uh.mean(0)
    e_r /= np.linalg.norm(e_r)
    e_a = np.array([-e_r[1], e_r[0]])
    c = uh @ e_r  # 'cos' factor per pulse (includes depression angle)
    s = uh @ e_a
    # step 1 (range): resample each pulse so K_r = 2 k c lands on one common grid
    n_k = len(k)
    kr_lo, kr_hi = np.max(2 * k[0] * c), np.min(2 * k[-1] * c)
    kr = np.linspace(kr_lo, kr_hi, n_k)
    dk = k[1] - k[0]
    uu = (kr[None, :] / (2 * c[:, None]) - k[0]) / dk
    d1 = sinc_interp(d, uu)  # (n_pulses, n_k): rows pulses, columns common K_r
    # step 2 (azimuth): along each K_r column, K_a = K_r * s/c; resample onto a uniform K_a grid
    t = s / c
    order = np.argsort(t)
    t, d1 = t[order], d1[order]
    n_p = len(t)
    ka_lo, ka_hi = kr_lo * t[0], kr_lo * t[-1]  # inscribed rectangle
    ka = np.linspace(ka_lo, ka_hi, n_p)
    d2 = np.zeros((n_p, n_k), dtype=complex)
    for j in range(n_k):
        tq = ka / kr[j]
        fi = np.interp(tq, t, np.arange(n_p))  # fractional pulse index (t is near-uniform)
        d2[:, j] = sinc_interp(d1[:, j][None, :], fi[None, :])[0]
    # image: f(r, a) = sum D exp(-j (K_r r + K_a a)) -> forward 2-D FFT, zero-padded
    na_fft = int(2 ** np.ceil(np.log2(max(1, upsample) * n_p)))
    nr_fft = int(2 ** np.ceil(np.log2(max(1, upsample) * n_k)))
    img = np.fft.fftshift(np.fft.fft2(d2, (na_fft, nr_fft)), axes=(0, 1))
    dka, dkr = ka[1] - ka[0], kr[1] - kr[0]
    a_ax = np.fft.fftshift(np.fft.fftfreq(na_fft, dka / (2 * np.pi)))
    r_ax = np.fft.fftshift(np.fft.fftfreq(nr_fft, dkr / (2 * np.pi)))
    # fft2 gives sum_n D exp(-j n dK q) = f(q) exp(+j K_lo q), and near a peak f(q) carries
    # exp(-j K_mid q); multiplying by exp(+j (K_mid - K_lo) q) leaves a smooth (baseband) image.
    img = img * np.exp(1j * 0.5 * (ka_hi - ka_lo) * a_ax)[:, None] * np.exp(1j * 0.5 * (kr_hi - kr_lo) * r_ax)[None, :]
    if x_grid is None:
        R, A = np.meshgrid(r_ax, a_ax)
        X = o[0] + R * e_r[0] + A * e_a[0]
        Y = o[1] + R * e_r[1] + A * e_a[1]
        return img, X, Y
    xq, yq = np.meshgrid(np.asarray(x_grid, float), np.asarray(y_grid, float))
    qr = (xq - o[0]) * e_r[0] + (yq - o[1]) * e_r[1]
    qa = (xq - o[0]) * e_a[0] + (yq - o[1]) * e_a[1]
    out = _bilinear(img.T, a_ax, r_ax, qa, qr)
    if return_native:
        R, A = np.meshgrid(r_ax, a_ax)
        return out, (img, o[0] + R * e_r[0] + A * e_a[0], o[1] + R * e_r[1] + A * e_a[1])
    return out
