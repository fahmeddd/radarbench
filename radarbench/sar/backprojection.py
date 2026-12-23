"""Time-domain backprojection: the most general (and most transparent) SAR image former.

First principles
----------------
For every pixel P and every pulse n, compute the distance ``R_n = |P - A_n|`` from
the antenna position A_n to the pixel, read the range-compressed pulse at R_n,
and multiply by ``exp(+j phi(R_n))`` to undo the phase an echo from exactly that
distance would carry. Add over pulses. If a scatterer really sits at P, every
term has had its phase undone and they add *in phase*: N pulses give N times the
amplitude. Anywhere else the phases are scrambled and the sum stays small.

That is the whole algorithm (Soumekh ch. 4; Jakowatz et al. sec. 2.5). It makes
no approximation about the track (straight, curved, noisy, 3-D), the beam
(stripmap, spotlight, squint) or the wavefront (near field is exact), which is why
it is the reference against which faster algorithms are checked. Its cost is
``pulses x pixels`` operations; here the work is vectorised over a chunk of pixels
at a time so memory stays bounded (``chunk_elems`` complex numbers in flight).

FMCW details
~~~~~~~~~~~~
* Phase model: after range compression the peak at the exact delay tau carries
  ``-2 pi (fc tau - S tau^2 / 2)``, with fc the frequency at the first ADC
  sample. The second term is the residual video phase; it is removed exactly
  per pixel (not approximated).
* ``motion='within_chirp'``: the platform keeps moving during a long chirp, so
  the beat frequency picks up a Doppler term and the echo appears displaced in
  range by ``fc * Rdot / S`` (Rdot = rate of change of the pixel's range). The
  profile is then read at ``R_n + fc * Rdot / S``; the phase is still that of
  the start-of-chirp range, because the FFT's time origin is the first sample.
"""

from __future__ import annotations

import numpy as np

from ..processing import get_window
from ..waveforms.base import C
from .compress import is_fmcw, phase_reference, range_profiles
from .geometry import Track, rail_track


def _pixel_grid(x_grid, y_grid, z: float) -> tuple[np.ndarray, tuple]:
    X, Y = np.meshgrid(np.asarray(x_grid, float), np.asarray(y_grid, float))
    return np.stack([X.ravel(), Y.ravel(), np.full(X.size, float(z))], axis=1), X.shape


def backproject(
    raw: np.ndarray,
    wf,
    positions_x=None,
    x_grid=None,
    y_grid=None,
    upsample: int = 8,
    window="hann",
    positions_y: np.ndarray | None = None,
    *,
    track: Track | None = None,
    z: float = 0.0,
    pixels: np.ndarray | None = None,
    motion: str = "stop_and_hop",
    geometry: str = "near",
    far_ref=None,
    aperture_window=None,
    chunk_elems: int = 2_000_000,
) -> np.ndarray:
    """Complex SAR image by time-domain backprojection.

    Parameters
    ----------
    raw : ``(n_pulses, n_fast)`` native receiver samples (FMCW beat samples, real or
        complex; pulsed baseband samples).
    wf : the waveform that recorded them; its own range compression is used.
    positions_x : rail x-positions (legacy form) **or** a :class:`Track`.
    x_grid, y_grid : pixel coordinates (m) of an image in the plane ``z``;
        the result is ``(len(y_grid), len(x_grid))``. Or give ``pixels (M, 3)``
        and get ``(M,)`` back.
    upsample : range-profile interpolation factor (8 keeps the linear
        interpolation error below about 1 %).
    window : range window (e.g. 'hann'; 'rect' for the narrowest peak).
    track : platform track (alternative to ``positions_x``).
    motion : 'stop_and_hop' or 'within_chirp' (FMCW only, see module notes).
    geometry : 'near' (exact) or 'far' (plane-wave ranges about ``far_ref``).
    aperture_window : taper across pulses (e.g. 'hann') to lower cross-range sidelobes.
    """
    if isinstance(positions_x, Track):
        track = positions_x
    elif track is None:
        if positions_x is None:
            raise ValueError("give positions_x or track")
        track = rail_track(positions_x, positions_y)
    raw = np.atleast_2d(raw)
    if raw.shape[0] != len(track):
        raise ValueError(f"raw has {raw.shape[0]} pulses but the track has {len(track)} positions")
    rc, r_axis = range_profiles(raw, wf, window, upsample)
    n_p, n_r = rc.shape
    r0, dr = float(r_axis[0]), float(r_axis[1] - r_axis[0])
    if pixels is None:
        pts, shape = _pixel_grid(x_grid, y_grid, z)
    else:
        pts, shape = np.asarray(pixels, float).reshape(-1, 3), np.asarray(pixels).shape[:-1]
    a = track.positions
    w = np.ones(n_p) if aperture_window is None else get_window(aperture_window, n_p)
    within = motion == "within_chirp"
    if within and not is_fmcw(wf):
        raise ValueError("motion='within_chirp' applies to FMCW (dechirp) data only")
    if motion not in ("stop_and_hop", "within_chirp"):
        raise ValueError("motion must be 'stop_and_hop' or 'within_chirp'")
    vel = track.velocities if within else None
    if geometry == "far":
        o = np.asarray(far_ref if far_ref is not None else pts.mean(0), float)
        d_o = o[None, :] - a
        r_o = np.linalg.norm(d_o, axis=1)
    elif geometry != "near":
        raise ValueError("geometry must be 'near' or 'far'")
    flat = rc.ravel()
    base = (np.arange(n_p) * n_r)[:, None]
    out = np.zeros(len(pts), dtype=complex)
    step = max(1, int(chunk_elems // n_p))
    for s in range(0, len(pts), step):
        p = pts[s : s + step]
        diff = p[None, :, :] - a[:, None, :]  # (n_p, m, 3)
        if geometry == "near":
            r = np.sqrt(np.sum(diff * diff, axis=-1))
        else:
            r = r_o[:, None] + np.einsum("pmk,pk->pm", p[None, :, :] - o, d_o) / r_o[:, None]
        r_read = r
        if within:
            rdot = -np.einsum("pmk,pk->pm", diff, vel) / np.maximum(r, 1e-12)
            r_read = r + wf.fc * rdot / wf.slope
        u = (r_read - r0) / dr
        i0 = np.floor(u).astype(np.int64)
        frac = u - i0
        ok = (i0 >= 0) & (i0 < n_r - 1)
        i0c = np.clip(i0, 0, n_r - 2)
        v = (1 - frac) * flat[base + i0c] + frac * flat[base + i0c + 1]
        ph = np.exp(1j * phase_reference(wf, 2 * r / C))
        out[s : s + step] = np.sum(np.where(ok, v * ph, 0) * w[:, None], axis=0)
    return out.reshape(shape)
