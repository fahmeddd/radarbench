# Adapted from pyroomacoustics (https://github.com/LCAV/pyroomacoustics), version 0.11.0, under
# the MIT License: the steered response power with phase transform of pyroomacoustics.doa.srp.SRP
# (author Eric Bezzam), for one frequency. pyroomacoustics' copyright notice and licence follow;
# the full text is also in THIRD_PARTY_LICENSES at the root of this repository.
#
# Copyright (c) 2014-2017 EPFL-LCAV
# Copyright (c) 2018-2026 Robin Scheibler and pyroomacoustics contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""SRP-PHAT (steered response power with phase transform), ported from pyroomacoustics (MIT).

First principles
----------------
Beamscan steers a beam to each direction and measures the power. Its weakness is that a strong
channel (or a strong snapshot) dominates the sum. The *phase transform* divides every antenna's
sample by its own magnitude first, so each sample keeps only its phase; then the beam is steered as
usual. Only the phase pattern across the array, which is what carries the angle, decides the answer.
In acoustics this makes the peak sharp in reverberant rooms; in radar it makes the answer insensitive
to receiver gain errors, at the cost of treating weak (noisy) snapshots as equal to strong ones.

pyroomacoustics works on many frequencies of a microphone signal; a radar range-Doppler cell is one
frequency, so the port keeps the sum over frequency bins with a single bin. The arithmetic follows
``SRP._process`` term by term.
"""

from __future__ import annotations

import numpy as np

__all__ = ["srp_phat_spectrum", "TOL"]

TOL = 1e-14
"""Magnitudes below this are raised to it before the phase transform (pyroomacoustics ``doa.tol``)."""


def srp_phat_spectrum(snapshots, steering) -> np.ndarray:
    """SRP-PHAT spectrum for one frequency (pyroomacoustics ``SRP._process``).

    ``snapshots``: ``(n_snap, M)`` channel vectors (RadarBench's layout); ``steering``: ``(G, M)``
    mode vectors, one per direction. Returns ``(G,)``: the average, over snapshots and element pairs,
    of the phase-only beam output, plus the constant pyroomacoustics adds (``M`` per snapshot).
    """
    X = np.atleast_2d(np.asarray(snapshots)).T  # (M, S), as pyroomacoustics' X[:, k, :]
    M, S = X.shape
    absX = np.abs(X)
    absX[absX < TOL] = TOL
    pX = X / absX
    CC = np.dot(pX, np.conj(pX).T)[None]  # one frequency bin
    ar = np.arange(M)
    av = ar[:, None]
    mask_triu = (av < av.T).flatten()
    CC_flat = CC.reshape((-1, CC.shape[-2] * CC.shape[-2]))[:, mask_triu]
    num_freq = 1
    num_pairs = M * (M - 1) / 2
    DC_offset = S * M * num_freq
    steering = np.asarray(steering)
    out = np.zeros(steering.shape[0])
    for n in range(steering.shape[0]):
        mode_vec = steering[n][None, :]
        mode_mat = np.conj(mode_vec[:, :, None]) * mode_vec[:, None, :]
        mode_mat_flat = mode_mat.reshape((-1, M * M))[:, mask_triu]
        R = CC_flat.real * mode_mat_flat.real - CC_flat.imag * mode_mat_flat.imag
        sum_val = 2.0 * np.sum(R) + DC_offset
        out[n] = sum_val / S / num_freq / num_pairs
    return out
