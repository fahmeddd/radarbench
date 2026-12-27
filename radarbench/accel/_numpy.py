"""NumPy reference implementations of the accelerated kernels (always available).

These define the right answer: the Numba and CuPy versions are tested against them.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BLOCK_BYTES = 32 * 2**20
"""Size of one block of gathered training cells. 32 MB is big enough that NumPy's
per-call overhead is negligible, small enough to keep memory use flat for any map."""


def check():
    return True


def ring_index(tmask, padded_shape):
    """Flat offsets (into the padded map) of the training cells relative to a window's corner."""
    dd, rr = np.nonzero(np.asarray(tmask, bool))
    return (dd * padded_shape[1] + rr).astype(np.intp)


def _row_blocks(shape, n_cells):
    d, r = shape
    step = max(1, int(BLOCK_BYTES // max(1, r * n_cells * 8)))
    for i in range(0, d, step):
        yield i, min(d, i + step)


def _gather(flat, off, i0, i1, n_cols, padded_cols):
    """Training cells of rows i0..i1-1 as an array (rows, n_cols, n_train), one fancy-index gather.

    Why a flat gather: ``win[i][:, tmask]`` on a 4-D strided view walks the window
    with NumPy's generic iterator; a precomputed integer index into the flat map is a
    single tight copy loop, and doing several rows per call amortises the call cost.
    """
    rows = np.arange(i0, i1)
    corner = rows[:, None] * padded_cols + np.arange(n_cols)[None, :]
    return flat[corner[:, :, None] + off[None, None, :]]


def os_noise(padded, tmask, k, shape):
    """k-th smallest (1-based) training cell of every cell of a ``shape`` map.

    ``padded`` is the map padded by the window's half-size on each side (as
    :func:`radarbench.cfar._pad2` makes it), ``tmask`` the boolean training-cell mask of
    the window. One Doppler row at a time (memory stays ~1 row of windows):
    ``np.partition`` only puts the k-th value in place (average O(N) per cell, and
    NumPy runs it with SIMD instructions), and the k-th smallest value of a set is
    unique, so this equals sorting bit for bit.
    """
    win = sliding_window_view(np.asarray(padded, dtype=float), tmask.shape)  # (D, R, wd, wr), no copy
    out = np.empty(shape)
    for i in range(shape[0]):
        out[i] = np.partition(win[i][:, tmask], k - 1, axis=1)[:, k - 1]
    return out


def os_noise_excluded(padded_masked, tmask, k_table, shape):
    """OS noise when some cells may not train: they are +inf in ``padded_masked``.

    For each cell, n_v = number of finite training cells and k = ``k_table[n_v]``;
    the noise is the k-th smallest training cell (inf when n_v = 0, as with a sort,
    because the excluded cells sort to the end). Returns ``(noise, n_v)``.
    A Doppler row whose windows touch no excluded cell (all rows but those near the
    notch) needs one ``np.partition`` with a single k; only the other rows are sorted.
    """
    padded = np.asarray(padded_masked, dtype=float)
    win = sliding_window_view(padded, tmask.shape)
    n = int(np.count_nonzero(tmask))
    k_table = np.asarray(k_table, dtype=np.intp)
    k_full = int(k_table[n])
    clean = sliding_window_view(np.isfinite(padded).all(axis=1), tmask.shape[0]).all(axis=1)
    noise = np.empty(shape)
    n_v = np.empty(shape, dtype=int)
    for i in range(shape[0]):
        cells = win[i][:, tmask]
        if clean[i]:
            noise[i] = np.partition(cells, k_full - 1, axis=1)[:, k_full - 1]
            n_v[i] = n
        else:
            srt = np.sort(cells, axis=1)  # excluded (inf) cells sort to the end
            nv = np.isfinite(srt).sum(axis=1)
            noise[i] = np.take_along_axis(srt, (k_table[nv] - 1)[:, None], axis=1)[:, 0]
            n_v[i] = nv
    return noise, n_v


def phase(tau, fc, slope, phase_kind):
    """Phase (rad) an echo at exact delay tau carries after range compression (sign removed).

    "fmcw": 2 pi (fc tau - S tau^2 / 2), fc = frequency at the first ADC sample, the
    second term being the residual video phase; "carrier": 2 pi fc tau.
    Same expression as :func:`radarbench.sar.compress.phase_reference`.
    """
    if phase_kind == "fmcw":
        return 2 * np.pi * (fc * tau - 0.5 * slope * tau * tau)
    if phase_kind == "carrier":
        return 2 * np.pi * fc * tau
    raise ValueError("phase_kind must be 'fmcw' or 'carrier'")


def backproject_sum(rc, r0, dr, positions, pts, weights, *, fc, slope, phase_kind, chunk_elems=2_000_000):
    """sum_n w_n * rc_n(R_n) * exp(+j phase(2 R_n / c)) for every pixel; R_n = |pixel - antenna_n|.

    ``rc`` (n_pulses, n_r) range profiles on the uniform axis ``r0 + i * dr``, read by
    linear interpolation; a pixel whose range falls outside ``[r0, r0 + (n_r-1) dr)``
    gets nothing from that pulse. ``positions`` (n_pulses, 3) antenna, ``pts`` (M, 3)
    pixels, ``weights`` (n_pulses,) aperture taper. Near-field, stop-and-hop geometry.
    This is the chunked loop of :func:`radarbench.sar.backproject`, unchanged: it keeps
    ``chunk_elems`` complex numbers per temporary in flight to bound memory.
    """
    from ..waveforms.base import C

    rc = np.asarray(rc)
    a = np.asarray(positions, float)
    pts = np.asarray(pts, float)
    w = np.asarray(weights, float)
    n_p, n_r = rc.shape
    flat = rc.ravel()
    base = (np.arange(n_p) * n_r)[:, None]
    out = np.zeros(len(pts), dtype=complex)
    step = max(1, int(chunk_elems // n_p))
    for s in range(0, len(pts), step):
        p = pts[s : s + step]
        diff = p[None, :, :] - a[:, None, :]  # (n_p, m, 3)
        r = np.sqrt(np.sum(diff * diff, axis=-1))
        u = (r - r0) / dr
        i0 = np.floor(u).astype(np.int64)
        frac = u - i0
        ok = (i0 >= 0) & (i0 < n_r - 1)
        i0c = np.clip(i0, 0, n_r - 2)
        v = (1 - frac) * flat[base + i0c] + frac * flat[base + i0c + 1]
        ph = np.exp(1j * phase(2 * r / C, fc, slope, phase_kind))
        out[s : s + step] = np.sum(np.where(ok, v * ph, 0) * w[:, None], axis=0)
    return out


# ---- rays against triangles (shapes3d) ----
def any_hit(corner, low, high, group, origin, direction, far):
    """Whether anything is met, see :func:`radarbench.accel.any_hit`."""
    return first_hit(corner, low, high, group, origin, direction, far)[1] >= 0


def first_hit(corner, low, high, group, origin, direction, far):
    """Nearest triangle along each ray, see :func:`radarbench.accel.first_hit`.

    The rays walk down the tree of boxes together: at each box, only those that enter it (and have not
    already met something nearer) go on to its two halves.
    """
    best, face = np.array(far, dtype=float), np.full(len(origin), -1, dtype=np.int64)
    if not len(origin):
        return best, face
    leaves = (len(low) + 1) // 2
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        inv = 1.0 / direction
        todo = [(0, np.arange(len(origin)))]
        while todo:
            node, r = todo.pop()
            if low[node, 0] > high[node, 0]:  # empty box
                continue
            t1, t2 = (low[node] - origin[r]) * inv[r], (high[node] - origin[r]) * inv[r]
            near, away = np.fmin(t1, t2).max(1), np.fmax(t1, t2).min(1)
            r = r[(away >= near) & (away > 0) & (near < best[r])]
            if not len(r):
                continue
            if node < leaves - 1:
                todo += [(2 * node + 2, r), (2 * node + 1, r)]
                continue
            o, d = origin[r], direction[r]
            first = (node - leaves + 1) * group
            for f in range(first, min(first + group, len(corner))):
                a, e1, e2 = corner[f]
                h = np.cross(d, e2)
                det = h @ e1
                q0 = o - a
                u = np.einsum("ij,ij->i", q0, h) / det
                q = np.cross(q0, e1)
                v = np.einsum("ij,ij->i", d, q) / det
                t = (q @ e2) / det
                ok = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0) & (t < best[r])
                k = r[ok]
                best[k], face[k] = t[ok], f
    return best, face
