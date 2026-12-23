"""Simulated SAR raw data for any waveform, track, beam and scene.

First principles
----------------
For pulse n the antenna is at ``A(t)`` and a scatterer at ``Q(t)``; the echo's
round-trip delay is ``tau = 2 |Q - A| / c``. Each waveform's own ``echo`` method
turns delays into receiver samples (a dechirped beat tone for FMCW, a delayed
pulse for pulsed radar), so SAR data for every radar the library models comes
from the same few lines.

Two motion models
~~~~~~~~~~~~~~~~~
* ``'stop_and_hop'``: the platform (and target) are frozen while one chirp/pulse
  is recorded, then jump to the next position. Exact for a coffee-can rail
  (the radar really stops) and an excellent approximation for short pulses.
* ``'within_chirp'``: the delay is recomputed at *every ADC sample* from the
  positions at that instant. For a long FMCW chirp on a moving platform this
  matters: the range changes during the chirp, which shifts the beat frequency
  by ``fc * dR/dt / S`` (range-Doppler coupling) and so displaces the echo in
  range by ``fc * dR/dt / S`` metres.

Two geometry models
~~~~~~~~~~~~~~~~~~~
* ``'near'`` (exact): spherical wavefronts, ``R = |Q - A|``.
* ``'far'``: plane waves from a reference point O (``far_ref``; default
  the first scatterer): ``R ~ |O - A| + (Q - O).(O - A)/|O - A|``.
  This is the approximation polar-format imaging assumes; simulating it lets you
  see which errors come from the geometry and which from the algorithm.
"""

from __future__ import annotations

import math

import numpy as np

from ..budget import per_sample_snr
from ..waveforms.base import C
from .geometry import Beam, Track, as_scatterers


def _ranges(platform: np.ndarray, target: np.ndarray, geometry: str, far_ref) -> np.ndarray:
    if geometry == "near":
        return np.linalg.norm(target - platform, axis=-1)
    if geometry == "far":
        o = np.asarray(far_ref, float)
        d = o - platform
        ro = np.linalg.norm(d, axis=-1)
        return ro + np.sum((target - o) * d, axis=-1) / ro
    raise ValueError("geometry must be 'near' or 'far'")


def simulate_sar(
    wf,
    track: Track,
    scatterers,
    beam: Beam | None = None,
    motion: str = "stop_and_hop",
    geometry: str = "near",
    far_ref=None,
    hardware=None,
    noise: bool = True,
    rng=None,
) -> np.ndarray:
    """Raw SAR data ``(len(track), n_fast)``: one chirp/pulse per track position, receiver 0.

    ``scatterers``: ``(x, y, snr_db)`` tuples or :class:`~radarbench.simulate.CartesianTarget`
    (which may move: ``vx, vy, vz``). ``snr_db`` is the per-sample SNR (noise has
    unit power per sample), or give ``rcs`` + ``hardware`` and the radar equation
    sets it at each scatterer's mid-track range. Track timestamps are the time of
    each chirp's first ADC sample (pulsed: the transmit time).
    """
    if motion not in ("stop_and_hop", "within_chirp"):
        raise ValueError("motion must be 'stop_and_hop' or 'within_chirp'")
    rng = np.random.default_rng(rng)
    targets = as_scatterers(scatterers)
    n_pos = len(track)
    t_fast = wf.fast_time()
    n_fast = len(t_fast)
    if far_ref is None and geometry == "far":
        far_ref = (targets[0].x, targets[0].y, targets[0].z) if targets else (0.0, 0.0, 0.0)
    sig = np.zeros((n_pos, n_fast), dtype=complex)
    pulse_index = np.arange(n_pos)
    mid = track.positions[n_pos // 2]
    for tg in targets:
        q0 = np.array([tg.x, tg.y, tg.z])
        qv = np.array([tg.vx, tg.vy, tg.vz])
        if tg.snr_db is not None:
            snr = 10 ** (tg.snr_db / 10)
        elif hardware is not None:
            snr = float(per_sample_snr(wf, hardware, tg.rcs, float(np.linalg.norm(q0 - mid))))
        else:
            raise ValueError("each scatterer needs snr_db, or pass hardware= so SNR follows from rcs")
        amp = math.sqrt(snr) if getattr(wf, "complex_adc", True) else math.sqrt(2 * snr)
        if motion == "stop_and_hop":
            t = track.times
            a = track.positions
            q = q0[None, :] + t[:, None] * qv[None, :]
            r = _ranges(a, q, geometry, far_ref)
            tau = np.repeat((2 * r / C)[:, None], n_fast, axis=1)
            gain = np.ones(n_pos) if beam is None else beam.gain(a, q)
        else:
            t = track.times[:, None] + t_fast[None, :]
            a = track.position_at(t)
            q = q0 + t[..., None] * qv
            r = _ranges(a, q, geometry, far_ref)
            tau = 2 * r / C
            gain = np.ones(n_pos) if beam is None else beam.gain(a[:, 0], q[:, 0])
        sig += (amp * gain)[:, None] * wf.echo(tau, t_fast, pulse_index)
    if getattr(wf, "complex_adc", True):
        out = sig
        if noise:
            out = out + (rng.standard_normal(sig.shape) + 1j * rng.standard_normal(sig.shape)) / math.sqrt(2)
    else:
        out = sig.real
        if noise:
            out = out + rng.standard_normal(sig.shape)
    mask = wf.receive_mask()
    if mask is not None:
        out = out * mask[None, :]
    return out
