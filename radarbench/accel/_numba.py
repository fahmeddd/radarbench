"""Numba (JIT-compiled CPU) versions of the accelerated kernels.

Why compiling helps, from first principles
------------------------------------------
Numba translates these plain-Python loops into machine code the first time they
run (the *JIT*, just-in-time, compile: a few seconds once; the result is cached on
disk in ``__pycache__`` so later sessions start quickly). After that each loop
iteration is a handful of processor instructions instead of ~100 ns of
interpreter work. On top of that:

* **No temporaries.** NumPy backprojection computes a distance array, then an
  index array, then a phase array, each written to and read back from main
  memory. Here every pixel's numbers stay in processor registers, so memory
  traffic drops to reading the inputs once.
* **Reusing the neighbour's work (OS-CFAR).** Moving the CFAR window one range
  cell to the right changes only the cells at its left and right edges (18 of
  248 for the default ring). Instead of selecting the k-th smallest of all 248
  again, the kernel keeps a short *sorted* list of the values ranked around k and
  only adds/removes the edge cells, so most cells cost ~36 comparisons instead of
  a full selection. This is an algorithmic change, not just compilation: NumPy
  cannot express "carry state from one cell to the next".
* **All cores.** ``prange`` splits rows (CFAR) or pixels (SAR) across CPU threads;
  each output is written by exactly one thread, so the answer does not depend on
  the thread count or scheduling.

Selections return exactly the same number as NumPy (the k-th smallest value of a
set is unique). The SAR sum adds the same terms in a different order and uses the
platform's sin/cos, so it agrees to ~1e-12 relative, far below any physical
meaning.
"""

from __future__ import annotations

import math

import numba
import numpy as np
from numba import njit, prange

from . import _numpy

HALF = 24
"""After a rebuild the sorted list holds the values ranked k-HALF .. k+HALF."""


def check():
    return numba.__version__


def edge_offsets(tmask, padded_cols):
    """Flat offsets of the training cells that leave / enter when the window moves one column right.

    For each window row with training columns T: column t leaves if t-1 is not in T
    (relative to the old corner) and enters if t+1 is not in T (relative to the new
    corner). Works for any training mask, not only the rectangular ring.
    """
    t = np.asarray(tmask, bool)
    left = t & ~np.pad(t, ((0, 0), (1, 0)))[:, :-1]
    right = t & ~np.pad(t, ((0, 0), (0, 1)))[:, 1:]
    dl, rl = np.nonzero(left)
    da, ra = np.nonzero(right)
    return (dl * padded_cols + rl).astype(np.int64), (da * padded_cols + ra).astype(np.int64)


@njit(cache=True, nogil=True)
def _lower_bound(s, m, x):
    lo, hi = 0, m
    while lo < hi:
        mid = (lo + hi) >> 1
        if s[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, nogil=True)
def _select(buf, lo, hi, k):
    """Place the k-th smallest of buf[lo:hi+1] at index k, smaller ones before it and larger
    ones after it (Hoare quickselect, median-of-three pivot)."""
    while hi > lo:
        mid = (lo + hi) >> 1
        a = buf[lo]
        b = buf[mid]
        c = buf[hi]
        if a < b:
            piv = b if b < c else (c if a < c else a)
        else:
            piv = a if a < c else (c if b < c else b)
        i = lo
        j = hi
        while i <= j:
            while buf[i] < piv:
                i += 1
            while buf[j] > piv:
                j -= 1
            if i <= j:
                t = buf[i]
                buf[i] = buf[j]
                buf[j] = t
                i += 1
                j -= 1
        if k <= j:
            hi = j
        elif k >= i:
            lo = i
        else:
            return


@njit(cache=True, nogil=True)
def _insertion_sort(buf, lo, hi):
    for i in range(lo + 1, hi):
        x = buf[i]
        j = i - 1
        while j >= lo and buf[j] > x:
            buf[j + 1] = buf[j]
            j -= 1
        buf[j + 1] = x


@njit(cache=True, parallel=True)
def _os_slide_kernel(flat, off, rem, add, n_rows, n_cols, padded_cols, k_table, fixed_k0):
    """k-th smallest training cell for every cell, sliding along each row.

    Invariant: with A = the current ring's values sorted ascending (excluded cells are
    +inf and sort last), ``s[:m] == A[lo:lo+m]``. Removing a value x below s[0]
    lowers every rank by one (lo -= 1); x inside [s[0], s[m-1]] is necessarily in s
    and is deleted there; x above s[m-1] changes nothing. Adding is the mirror image.
    If the wanted rank leaves [lo, lo+m) the list is rebuilt by selection from scratch.
    ``fixed_k0 >= 0``: one rank for every cell; otherwise k = k_table[n_finite].
    """
    noise = np.empty((n_rows, n_cols))
    n_v = np.empty((n_rows, n_cols), dtype=np.int64)
    n = off.shape[0]
    for i in prange(n_rows):
        s = np.empty(n)
        buf = np.empty(n)
        lo = 0
        m = 0
        nv = 0
        valid = False
        for r in range(n_cols):
            corner = i * padded_cols + r
            if valid:
                for q in range(rem.shape[0]):
                    x = flat[corner - 1 + rem[q]]
                    if x != np.inf:
                        nv -= 1
                    if m == 0:
                        continue
                    if x < s[0]:
                        lo -= 1
                    elif x <= s[m - 1]:
                        p = _lower_bound(s, m, x)
                        if p >= m or s[p] != x:  # cannot happen for a consistent list; be safe
                            valid = False
                        else:
                            for t in range(p, m - 1):
                                s[t] = s[t + 1]
                            m -= 1
                for q in range(add.shape[0]):
                    x = flat[corner + add[q]]
                    if x != np.inf:
                        nv += 1
                    if m == 0:
                        continue
                    if x < s[0]:
                        lo += 1
                    elif x <= s[m - 1]:
                        p = _lower_bound(s, m, x)
                        for t in range(m, p, -1):
                            s[t] = s[t - 1]
                        s[p] = x
                        m += 1
                if m == 0:
                    valid = False
            k0 = fixed_k0 if fixed_k0 >= 0 else k_table[nv] - 1
            if not valid or k0 < lo or k0 >= lo + m:
                nv = 0
                for q in range(n):
                    x = flat[corner + off[q]]
                    buf[q] = x
                    if x != np.inf:
                        nv += 1
                k0 = fixed_k0 if fixed_k0 >= 0 else k_table[nv] - 1
                # values ranked a..b-1, in order: two selections then a short sort
                # (cheaper than sorting all n values)
                a = max(0, k0 - HALF)
                b = min(n, k0 + HALF + 1)
                _select(buf, 0, n - 1, a)
                if b - 1 > a:
                    _select(buf, a + 1, n - 1, b - 1)
                _insertion_sort(buf, a, b)
                for t in range(a, b):
                    s[t - a] = buf[t]
                lo = a
                m = b - a
                valid = True
            elif m > 4 * HALF:  # keep the list short: trim it back around rank k
                a = max(0, k0 - lo - HALF)
                b = min(m, k0 - lo + HALF + 1)
                for t in range(a, b):
                    s[t - a] = s[t]
                lo += a
                m = b - a
            noise[i, r] = s[k0 - lo]
            n_v[i, r] = nv
    return noise, n_v


def _not_total_order(a) -> bool:
    """True if the map holds NaN or -inf. Selection by comparison needs a total order (NaN
    has none), and the reference counts -inf as 'not finite'; such maps take the NumPy path."""
    if not a.size:
        return False
    lo = np.min(a)
    return bool(np.isnan(lo) or lo == -np.inf)


def _run(padded, tmask, k_table, fixed_k0, shape):
    off = _numpy.ring_index(tmask, padded.shape).astype(np.int64)
    rem, add = edge_offsets(tmask, padded.shape[1])
    return _os_slide_kernel(
        padded.ravel(),
        off,
        rem,
        add,
        int(shape[0]),
        int(shape[1]),
        int(padded.shape[1]),
        np.asarray(k_table, dtype=np.int64),
        int(fixed_k0),
    )


def os_noise(padded, tmask, k, shape):
    padded = np.ascontiguousarray(padded, dtype=np.float64)
    if _not_total_order(padded):
        return _numpy.os_noise(padded, tmask, k, shape)
    noise, _ = _run(padded, tmask, np.zeros(1, np.int64), int(k) - 1, shape)
    return noise


def os_noise_excluded(padded_masked, tmask, k_table, shape):
    padded = np.ascontiguousarray(padded_masked, dtype=np.float64)
    if _not_total_order(padded):
        return _numpy.os_noise_excluded(padded, tmask, k_table, shape)
    noise, n_v = _run(padded, tmask, k_table, -1, shape)
    return noise, n_v.astype(int)


@njit(cache=True, parallel=True)
def _bp_kernel(rc_re, rc_im, r0, dr, ax, ay, az, w, px, py, pz, fc, slope, fmcw, c_light):
    n_p, n_r = rc_re.shape
    m = px.shape[0]
    out_re = np.zeros(m)
    out_im = np.zeros(m)
    two_pi = 2.0 * np.pi
    for j in prange(m):
        sr = 0.0
        si = 0.0
        for n in range(n_p):
            dx = px[j] - ax[n]
            dy = py[j] - ay[n]
            dz = pz[j] - az[n]
            r = math.sqrt(dx * dx + dy * dy + dz * dz)
            u = (r - r0) / dr
            fu = math.floor(u)
            if not (fu >= 0.0 and fu < n_r - 1):  # outside the profile (or NaN): contributes 0
                continue
            i0 = int(fu)
            frac = u - fu
            vr = (1.0 - frac) * rc_re[n, i0] + frac * rc_re[n, i0 + 1]
            vi = (1.0 - frac) * rc_im[n, i0] + frac * rc_im[n, i0 + 1]
            tau = 2.0 * r / c_light
            if fmcw:
                ph = two_pi * (fc * tau - 0.5 * slope * tau * tau)
            else:
                ph = two_pi * fc * tau
            c = math.cos(ph)
            s = math.sin(ph)
            sr += w[n] * (vr * c - vi * s)
            si += w[n] * (vr * s + vi * c)
        out_re[j] = sr
        out_im[j] = si
    return out_re, out_im


def backproject_sum(rc, r0, dr, positions, pts, weights, *, fc, slope, phase_kind, chunk_elems=2_000_000):
    from ..waveforms.base import C

    if phase_kind not in ("fmcw", "carrier"):
        raise ValueError("phase_kind must be 'fmcw' or 'carrier'")
    rc = np.asarray(rc)
    a = np.ascontiguousarray(np.asarray(positions, float).T)
    p = np.ascontiguousarray(np.asarray(pts, float).reshape(-1, 3).T)
    im = np.ascontiguousarray(rc.imag, dtype=np.float64) if np.iscomplexobj(rc) else np.zeros(rc.shape)
    re, im = _bp_kernel(
        np.ascontiguousarray(rc.real, dtype=np.float64),
        im,
        float(r0),
        float(dr),
        a[0],
        a[1],
        a[2],
        np.ascontiguousarray(weights, dtype=np.float64),
        p[0],
        p[1],
        p[2],
        float(fc),
        float(slope or 0.0),
        phase_kind == "fmcw",
        float(C),
    )
    return re + 1j * im


# ---- rays against triangles (shapes3d) ----
@njit(cache=True, nogil=True)
def _enter(low, high, node, o, inv, best):
    """Distance at which a ray enters a box, or infinity if it misses (or only gets there too late)."""
    near, away = 0.0, best
    for k in range(3):
        t1, t2 = (low[node, k] - o[k]) * inv[k], (high[node, k] - o[k]) * inv[k]
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > near:
            near = t1
        if t2 < away:
            away = t2
    return near if near <= away else np.inf


@njit(cache=True, nogil=True, error_model="numpy")
def _meet(corner, f, o, d, nearest):
    """Distance at which a ray meets triangle ``f``, or infinity if it misses or meets it beyond ``nearest``."""
    ex, ey, ez = corner[f, 1, 0], corner[f, 1, 1], corner[f, 1, 2]
    gx, gy, gz = corner[f, 2, 0], corner[f, 2, 1], corner[f, 2, 2]
    hx, hy, hz = d[1] * gz - d[2] * gy, d[2] * gx - d[0] * gz, d[0] * gy - d[1] * gx
    det = hx * ex + hy * ey + hz * ez
    sx, sy, sz = o[0] - corner[f, 0, 0], o[1] - corner[f, 0, 1], o[2] - corner[f, 0, 2]
    u = (sx * hx + sy * hy + sz * hz) / det
    if not (u >= -1e-9 and u <= 1 + 1e-9):
        return np.inf
    qx, qy, qz = sy * ez - sz * ey, sz * ex - sx * ez, sx * ey - sy * ex
    v = (d[0] * qx + d[1] * qy + d[2] * qz) / det
    if not (v >= -1e-9 and u + v <= 1 + 1e-9):
        return np.inf
    t = (qx * gx + qy * gy + qz * gz) / det
    return t if t > 0 and t < nearest else np.inf


@njit(cache=True, parallel=True, error_model="numpy")
def _first_hit(corner, low, high, group, origin, direction, far, any_will_do):
    n, m = len(origin), len(corner)
    leaves = (len(low) + 1) // 2
    best, face = far.copy(), np.full(n, -1, dtype=np.int64)
    for block in prange((n + 255) // 256):
        stack, enters = np.empty(64, dtype=np.int64), np.empty(64)
        blocker = -1  # rays next to each other are often stopped by the same triangle
        for i in range(256 * block, min(256 * block + 256, n)):
            o = (origin[i, 0], origin[i, 1], origin[i, 2])
            d = (direction[i, 0], direction[i, 1], direction[i, 2])
            inv = (1.0 / d[0], 1.0 / d[1], 1.0 / d[2])
            nearest, which = far[i], -1
            if any_will_do and blocker >= 0 and _meet(corner, blocker, o, d, nearest) < np.inf:
                face[i] = blocker
                continue
            stack[0], enters[0], top = 0, _enter(low, high, 0, o, inv, nearest), 1
            while top:
                top -= 1
                node = stack[top]
                if not enters[top] < nearest:
                    continue
                if node < leaves - 1:
                    p, q = 2 * node + 1, 2 * node + 2
                    a = _enter(low, high, p, o, inv, nearest) if low[p, 0] <= high[p, 0] else np.inf
                    b = _enter(low, high, q, o, inv, nearest) if low[q, 0] <= high[q, 0] else np.inf
                    if a > b:
                        p, q, a, b = q, p, b, a
                    if b < np.inf:
                        stack[top], enters[top] = q, b
                        top += 1
                    if a < np.inf:  # the nearer half is looked at first
                        stack[top], enters[top] = p, a
                        top += 1
                    continue
                first = (node - leaves + 1) * group
                for f in range(first, min(first + group, m)):
                    t = _meet(corner, f, o, d, nearest)
                    if t < np.inf:
                        nearest, which = t, f
                        if any_will_do:
                            break
                if any_will_do and which >= 0:
                    blocker = which
                    break
            best[i], face[i] = nearest, which
    return best, face


def first_hit(corner, low, high, group, origin, direction, far):
    c = np.ascontiguousarray
    return _first_hit(c(corner), c(low), c(high), int(group), c(origin), c(direction), np.array(far, dtype=float), False)


def any_hit(corner, low, high, group, origin, direction, far):
    c = np.ascontiguousarray
    return _first_hit(c(corner), c(low), c(high), int(group), c(origin), c(direction), np.array(far, dtype=float), True)[1] >= 0
