# Adapted from Acoular (https://github.com/acoular/acoular), version 26.08, under the BSD
# 3-Clause License: the CLEAN-SC loop of acoular.fbeamform.BeamformerCleansc._calc and the
# custom-steering-vector beamformer kernels of acoular.fastFuncs. Acoular's copyright notice and
# licence follow; the full text is also in THIRD_PARTY_LICENSES at the root of this repository.
#
# BSD 3-Clause License
#
# Copyright (c) Acoular Development Team
#
# Redistribution and use in source and binary forms, with or without modification, are permitted
# provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this list of
#    conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice, this list of
#    conditions and the following disclaimer in the documentation and/or other materials provided
#    with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors may be used to
#    endorse or promote products derived from this software without specific prior written
#    permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
# IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
# FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
# OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
"""CLEAN-SC (Sijtsma 2007), ported from Acoular's ``BeamformerCleansc`` (BSD-3-Clause).

First principles
----------------
A beamscan map is the true picture of the sources blurred by the array's beam pattern (its
*point-spread function*): every source also shows up as sidelobes around it, and a weak source
next to a strong one hides under the strong one's sidelobes. CLEAN removes the blur one source at a
time: find the highest point of the map, assume a source is there, subtract that source's whole
contribution (main lobe and sidelobes) from the data, and repeat. The "SC" (*source coherence*)
version does not subtract a theoretical beam pattern; it subtracts the part of the measured
cross-spectral (covariance) matrix that is spatially coherent with the peak, so it works even when
the real array differs from the model. ``damp`` (0.6) removes only part of each source per step,
which makes the procedure stable.

What it is good at in radar: a weak echo next to a strong one, more than a beamwidth apart. What it
cannot do: separate two equal sources closer than a beamwidth (it starts from the beamscan map, where
they are one peak).

The port is narrowband (one frequency, as a radar range-Doppler cell is) and takes the steering
vectors as an input (Acoular's "custom" steering path). :func:`radarbench.angle.estimate_angles`
calls it with plane-wave steering vectors divided by the number of elements, which is what Acoular's
default ``'true level'`` formulation gives for a far-field source.
"""
from __future__ import annotations

import numpy as np

__all__ = ["beamformer_csm", "beamformer_eig", "clean_sc", "clean_sc_angles"]


def _norm_factor(n_mics: int, r_diag: bool, r_diag_norm: float = 0.0) -> float:
    """Acoular ``BeamformerBase.sig_loss_norm``: the factor making up for the removed CSM diagonal."""
    if not r_diag:
        return 1.0
    if r_diag_norm == 0.0:
        return float(n_mics) / (float(n_mics) - 1)
    return r_diag_norm


def beamformer_csm(csm, steer, norm_factor: float, r_diag: bool = True) -> np.ndarray:
    """Conventional beamformer map ``h^H C h`` per steering vector ``h`` (rows of ``steer``), with the
    CSM diagonal left out if ``r_diag``, times ``norm_factor`` (Acoular
    ``_freqBeamformer_SpecificSteerVec_FullCSM`` / ``_CsmRemovedDiag``)."""
    st = np.asarray(steer)
    full = np.real(np.einsum("gm,mn,gn->g", st.conj(), csm, st))
    if r_diag:
        full = full - np.real(np.einsum("m,gm->g", np.diag(csm), st.conj() * st))
    return full * norm_factor


def beamformer_eig(eig_val, eig_vec, steer, norm_factor: float, r_diag: bool = True) -> np.ndarray:
    """The same map for ``C = sum_e lambda_e v_e v_e^H`` given by eigenvalues and eigenvectors (Acoular
    ``_freqBeamformer_EigValProb_SpecificSteerVec_FullCSM`` / ``_CsmRemovedDiag``)."""
    st = np.asarray(steer)
    out = np.zeros(st.shape[0])
    for e in range(len(eig_val)):
        temp1 = eig_vec[:, e].conj()[None, :] * st
        full = np.real(np.abs(temp1.sum(axis=1)) ** 2)
        if r_diag:
            full = full - np.real((temp1 * temp1.conj()).sum(axis=1))
        out = out + full * eig_val[e]
    return out * norm_factor


def clean_sc(csm, steer, *, damp: float = 0.6, n_iter: int = 0, stopn: int = 3, r_diag: bool = True,
             r_diag_norm: float = 0.0) -> np.ndarray:
    """CLEAN-SC map for one frequency (Acoular ``BeamformerCleansc._calc``; Sijtsma 2007).

    ``csm``: cross-spectral (covariance) matrix ``(M, M)``; ``steer``: steering vectors ``(G, M)``,
    one per grid point. Defaults are Acoular's: ``damp`` 0.6; ``n_iter`` 0 = automatic (at most
    ``2 M`` iterations, stopping when the peak stops falling over ``stopn`` iterations); the CSM
    diagonal removed (``r_diag``). Returns the clean map ``(G,)``: the power found at each grid point
    (zero almost everywhere). Acoular keeps this map in 32-bit floats; the port keeps 64-bit floats.
    """
    csm = np.array(csm, dtype="complex128", copy=True)
    steer = np.asarray(steer, dtype="complex128")
    n_mics = csm.shape[0]
    normfactor = _norm_factor(n_mics, r_diag, r_diag_norm)
    result = np.zeros(steer.shape[0])
    J = n_mics * 2 if not n_iter else n_iter
    powers = np.zeros(J, "d")
    h = beamformer_csm(csm, steer, normfactor, r_diag)
    for j in range(J):
        xi_max = h.argmax()
        powers[j] = hmax = h[xi_max]
        result[xi_max] += damp * hmax
        if j > stopn and hmax > powers[j - stopn]:
            break
        wmax = steer[xi_max][np.newaxis] * np.sqrt(normfactor)
        wmax = wmax[0].conj()
        hh = wmax.copy()
        D1 = np.dot(csm.T - np.diag(np.diag(csm)), wmax) / hmax
        ww = wmax.conj() * wmax
        for _ in range(20):
            H = hh.conj() * hh
            hh = (D1 + H * wmax) / np.sqrt(1 + np.dot(ww, H))
        hh = hh[:, np.newaxis]
        csm1 = hmax * (hh * hh.conj().T)
        h1 = beamformer_eig(np.array((hmax,)), hh.conj(), steer, normfactor, r_diag)
        h -= damp * h1
        csm -= damp * csm1.T
    return result


def clean_sc_angles(csm, steer, grid_deg, n_sources: int, **kwargs) -> np.ndarray:
    """Angles (deg, sorted) of the ``n_sources`` strongest CLEAN-SC components (RadarBench's use of the
    map; the selection is RadarBench's, not Acoular's)."""
    cmap = clean_sc(csm, steer, **kwargs)
    nz = np.flatnonzero(cmap > 0)
    if not len(nz):
        return np.array([])
    pick = nz[np.argsort(cmap[nz])[::-1][:n_sources]]
    return np.sort(np.asarray(grid_deg, dtype=float)[pick])
