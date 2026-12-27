"""The pre-speed-up code, kept only so benchmarks can time "before" honestly.

``with before():`` temporarily swaps these in:
* OS-CFAR selection: per-row ``np.partition`` on a boolean-masked window view, and a
  full ``np.sort`` of every row when cells are excluded (the original loops);
* ``_log_gamma_cdf_sf`` evaluated on the whole grid at once (no cache blocking);
* ``_box_sum_1d`` with ``np.take`` index arrays;
* ``_gamma_median`` without its cache.
Not part of the library; never imported by it.
"""

from __future__ import annotations

import contextlib
import math
import types

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from radarbench import accel, cfar, detection


def os_noise(padded, tmask, k, shape):
    win = sliding_window_view(padded, tmask.shape)
    noise = np.empty(shape)
    for i in range(shape[0]):
        noise[i] = np.partition(win[i][:, tmask], k - 1, axis=1)[:, k - 1]
    return noise


def os_noise_excluded(padded_masked, tmask, k_table, shape):
    win = sliding_window_view(padded_masked, tmask.shape)
    noise = np.empty(shape)
    n_train = np.empty(shape, dtype=int)
    for i in range(shape[0]):
        cells = np.sort(win[i][:, tmask], axis=1)
        n_v = np.isfinite(cells).sum(axis=1)
        k_v = np.asarray(k_table)[n_v]
        noise[i] = np.take_along_axis(cells, (k_v - 1)[:, None], axis=1)[:, 0]
        n_train[i] = n_v
    return noise, n_train


def log_gamma_cdf_sf(k, z):
    z = np.asarray(z, dtype=float)
    lz = np.log(z)
    i = np.arange(k)
    log_terms = i[:, None] * lz[None, :] - np.array([math.lgamma(j + 1) for j in i])[:, None]
    m = log_terms.max(axis=0)
    log_sf = -z + m + np.log(np.exp(log_terms - m).sum(axis=0))
    j = np.arange(k, k + int(4 * k + 400))
    lt = j[:, None] * lz[None, :] - np.array([math.lgamma(x + 1) for x in j])[:, None]
    m2 = lt.max(axis=0)
    log_cdf_series = -z + m2 + np.log(np.exp(lt - m2).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_cdf_compl = np.log1p(-np.exp(np.minimum(log_sf, 0.0)))
    log_cdf = np.where(log_sf < math.log(0.5), log_cdf_compl, log_cdf_series)
    return log_cdf, np.minimum(log_sf, 0.0)


def box_sum_1d(x, half, axis):
    c = np.cumsum(x, axis=axis)
    zero_shape = list(x.shape)
    zero_shape[axis] = 1
    c = np.concatenate([np.zeros(zero_shape), c], axis=axis)
    n = x.shape[axis] - 2 * half
    hi = np.take(c, np.arange(2 * half + 1, 2 * half + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return hi - lo


_REF_BACKEND = types.SimpleNamespace(os_noise=os_noise, os_noise_excluded=os_noise_excluded,
                                     backproject_sum=accel._numpy.backproject_sum)


@contextlib.contextmanager
def before():
    saved = (dict(accel._state), cfar._log_gamma_cdf_sf, cfar._box_sum_1d, detection._gamma_median)
    accel._state.update(active="numpy", module=_REF_BACKEND)
    cfar._log_gamma_cdf_sf = log_gamma_cdf_sf
    cfar._box_sum_1d = box_sum_1d
    detection._gamma_median = detection._gamma_median.__wrapped__
    try:
        yield
    finally:
        accel._state.clear()
        accel._state.update(saved[0])
        cfar._log_gamma_cdf_sf, cfar._box_sum_1d, detection._gamma_median = saved[1:]
