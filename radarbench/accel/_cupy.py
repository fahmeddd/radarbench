"""CuPy (NVIDIA GPU) versions of the accelerated kernels. Optional, not a dependency.

Why a GPU helps, from first principles
--------------------------------------
A CPU has a few cores, each very fast at one thing after another. A GPU has
thousands of simpler cores that all run the *same* instruction on different data
at once. Backprojection (every pixel independently sums over pulses) and CFAR
(every cell independently looks at its ring) are exactly that shape of work. The
catch is the PCIe bus between computer memory and GPU memory (~10-25 GB/s): the
data must be copied over and the result copied back, so the GPU wins only when
there is a lot of arithmetic per byte moved (big SAR images, many CFAR maps).

The code mirrors the NumPy reference line by line with ``xp`` (the CuPy module)
in place of ``np``. Results match the reference to floating-point tolerance
(GPU sin/cos/exp may differ in the last bits); the k-th-smallest selections are
exact. Install CuPy for your CUDA version (e.g. ``pip install cupy-cuda12x``),
then ``radarbench.accel.set_backend("cupy")``.

``xp`` can be replaced (``_cupy.xp = some_module``) by any module with the NumPy
API plus ``asnumpy``; the tests do that with a NumPy-backed stand-in, because
this machine has no GPU.
"""

from __future__ import annotations

import numpy as np

from . import _numpy
from ._numpy import any_hit, first_hit  # noqa: F401  (no GPU version yet: runs on the processor)

xp = None  # the array module: cupy once check() succeeded (or a stand-in set by tests)


def check():
    global xp
    if xp is None:
        import cupy  # noqa: F401  (ImportError -> backend unavailable)

        if cupy.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("CuPy is installed but no CUDA device was found")
        xp = cupy
    return True


def _to_host(a):
    return xp.asnumpy(a) if hasattr(xp, "asnumpy") else np.asarray(a)


def _gather(flat, off, i0, i1, n_cols, padded_cols):
    rows = xp.arange(i0, i1)
    corner = rows[:, None] * padded_cols + xp.arange(n_cols)[None, :]
    return flat[corner[:, :, None] + off[None, None, :]]


def os_noise(padded, tmask, k, shape):
    padded = np.ascontiguousarray(padded, dtype=float)
    off = xp.asarray(_numpy.ring_index(tmask, padded.shape))
    flat = xp.asarray(padded.ravel())
    out = xp.empty(tuple(shape))
    for i0, i1 in _numpy._row_blocks(shape, int(off.shape[0])):
        cells = _gather(flat, off, i0, i1, shape[1], padded.shape[1])
        out[i0:i1] = xp.partition(cells, k - 1, axis=-1)[..., k - 1]
    return _to_host(out)


def os_noise_excluded(padded_masked, tmask, k_table, shape):
    padded = np.ascontiguousarray(padded_masked, dtype=float)
    off = xp.asarray(_numpy.ring_index(tmask, padded.shape))
    n = int(off.shape[0])
    flat = xp.asarray(padded.ravel())
    kt = xp.asarray(np.asarray(k_table, dtype=np.intp))
    k_full = int(np.asarray(k_table)[n])
    noise = xp.empty(tuple(shape))
    n_v = xp.empty(tuple(shape), dtype=int)
    for i0, i1 in _numpy._row_blocks(shape, n):
        cells = _gather(flat, off, i0, i1, shape[1], padded.shape[1])
        nv = xp.isfinite(cells).sum(axis=-1)
        # one sort for the whole block keeps the GPU busy; inf (excluded) sorts last
        srt = xp.sort(cells, axis=-1)
        kv = xp.where(nv == n, k_full, kt[nv])
        noise[i0:i1] = xp.take_along_axis(srt, (kv - 1)[..., None], axis=-1)[..., 0]
        n_v[i0:i1] = nv
    return _to_host(noise), _to_host(n_v).astype(int)


def backproject_sum(rc, r0, dr, positions, pts, weights, *, fc, slope, phase_kind, chunk_elems=2_000_000):
    from ..waveforms.base import C

    if phase_kind not in ("fmcw", "carrier"):
        raise ValueError("phase_kind must be 'fmcw' or 'carrier'")
    rc = xp.asarray(np.asarray(rc))
    a = xp.asarray(np.asarray(positions, float))
    pts_h = np.asarray(pts, float).reshape(-1, 3)
    w = xp.asarray(np.asarray(weights, float))
    n_p, n_r = rc.shape
    flat = rc.ravel()
    base = (xp.arange(n_p) * n_r)[:, None]
    out = xp.zeros(len(pts_h), dtype=complex)
    step = max(1, int(chunk_elems // n_p))
    for s in range(0, len(pts_h), step):
        p = xp.asarray(pts_h[s : s + step])
        diff = p[None, :, :] - a[:, None, :]
        r = xp.sqrt(xp.sum(diff * diff, axis=-1))
        u = (r - r0) / dr
        i0 = xp.floor(u).astype(np.int64)
        frac = u - i0
        ok = (i0 >= 0) & (i0 < n_r - 1)
        i0c = xp.clip(i0, 0, n_r - 2)
        v = (1 - frac) * flat[base + i0c] + frac * flat[base + i0c + 1]
        tau = 2 * r / C
        ph = 2 * np.pi * (fc * tau - 0.5 * slope * tau * tau) if phase_kind == "fmcw" else 2 * np.pi * fc * tau
        out[s : s + step] = xp.sum(xp.where(ok, v * xp.exp(1j * ph), 0) * w[:, None], axis=0)
    return _to_host(out)
