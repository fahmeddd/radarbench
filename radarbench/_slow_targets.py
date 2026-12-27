"""The speed of targets that hardly move, corrected for what clutter removal does to them.

Taking away everything that stands still also takes a bite out of an echo that moves slowly, and
pushes its measured speed away from zero. :class:`SlowTargetCorrection` undoes that; the
:class:`~radarbench.pipeline.RadarPipeline` calls it after detection.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from . import registry
from .detection import noise_floor, parabolic_offset, with_floor
from .processing import _doppler_bins, doppler_process


class SlowTargetCorrection:
    """Works for one :class:`~radarbench.pipeline.RadarPipeline`, whose waveform and settings it reads."""

    def __init__(self, pipe):
        self.pipe = pipe
        self._tone_sign = None
        self._noise_cache = None

    def tone_sign(self) -> float:
        """+1 or -1: which way a slow-time tone exp(+-j 4 pi v m T / lambda) must turn
        to land at velocity v on ``velocity_axis`` (fixed by the library's phase
        convention; measured once instead of hard-coded)."""
        if self._tone_sign is None:
            wf, va = self.pipe.wf, self.pipe.velocity_axis
            v0 = 0.3 * float(np.max(va))
            m = np.arange(wf.n_pulses)
            spec = doppler_process(
                np.exp(1j * 4 * np.pi * v0 * m * wf.pri / wf.wavelength)[None, :, None], "rect", len(va)
            )
            self._tone_sign = 1.0 if abs(va[int(np.argmax(np.abs(spec[0, :, 0])))] - v0) < abs(v0) else -1.0
        return self._tone_sign

    def noise_model(self, M: int, n_fft: int, ctx):
        """``(h_notch, cell_gain)`` for :meth:`refine`, computed once per pipeline.

        Row m of ``h_notch`` is what a unit impulse on pulse m becomes in the Doppler bins after
        the notch, the Doppler window and the FFT; ``cell_gain`` is the noise power per cell over
        the per-pulse noise power (no notch). Both depend only on the pulse count, the FFT size and
        the Doppler window, not on the data, so they are kept instead of being rebuilt every frame
        (two FFTs of an M x M identity matrix).
        """
        win = self.pipe.settings.doppler_window
        key = (M, n_fft, win if isinstance(win, str) else np.asarray(win).tobytes())
        cache = self._noise_cache
        if cache is None or cache[0] != key:
            eye = np.eye(M, dtype=complex)[:, :, None]
            h_notch = doppler_process(np.asarray(self.pipe.clutter_fn(eye, ctx)), win, n_fft)[:, :, 0]
            h_plain = doppler_process(eye, win, n_fft)[:, :, 0]
            cell_gain = float(np.sum(np.abs(h_plain[:, 0]) ** 2))  # noise power per cell / per-pulse noise power
            cache = self._noise_cache = (key, h_notch, cell_gain)
        return cache[1], cache[2]

    def refine(self, dets, rd, power, ctx):
        """Correct the velocity of slow targets distorted by the zero-velocity notch.

        Why this is needed (first principles): the ``notch`` clutter stage subtracts
        the window-weighted *mean pulse*. For a target moving at Doppler frequency f
        that mean is not zero when f is within ~1.5 resolution bins of zero: the
        subtraction removes a slice of the target itself, with the window's
        zero-velocity spectral shape. What is left is the target's peak minus a copy
        of the window centred on zero, so the remaining peak is pushed *away* from
        zero (a -4 m/s boat reads -5.7 m/s on a 3.8 m/s-bin radar) and a second lobe
        appears on the other side of zero (a wrong-sign "mirror" detection).

        The distortion is exactly known, so it can be undone: for a candidate
        velocity v, push a pure tone at v through the *same* notch and Doppler FFT
        to get the expected spectrum g_v around the peak; the measured spectrum on
        each channel is y = A * g_v + noise with an unknown complex amplitude A. The
        least-squares (maximum-likelihood, for white noise) v maximises
        sum_ch |g_v^H y_ch|^2 / |g_v|^2. We scan v over +-3 resolution bins around
        the detection and interpolate the best score. A mirror lobe fits back to the
        same true velocity as the main peak and is then dropped as a duplicate.

        Applied only with the built-in ``notch`` stage, to detections within 3 velocity
        resolutions of zero. Assumes one target per range cell near zero velocity.
        A real-valued ADC gives every echo a mirror image at minus its range, turning the
        other way. The range FFT keeps the two apart, except in the first few range bins and
        for a CW radar, which has no range: those detections are left as they are. Returns (detections, list of refined indices).

        Each refined detection carries ``velocity_std`` (1-sigma, m/s: the variance of
        this least-squares fit for the real noise, whose Doppler bins the window and the
        notch make correlated; for independent bins it would be the Cramer-Rao bound). Inside the notch the
        information really is gone: a target at exactly zero is deleted, and one at 0.1 of a resolution keeps only a
        few percent of its energy, so its velocity is noisy (marine radar,
        3.8 m/s resolution, 0 dB per-sample target: rms error 0.5 m/s at +-0.3 m/s,
        0.1 m/s at +-1.2 m/s). Use ``velocity_std`` to decide how far to trust it.
        Known limit: for |v| below ~0.1 of a velocity resolution the fit is nonlinear at
        the low SNR that is left, and the reported std can be optimistic by ~20 %.
        """
        wf, va = self.pipe.wf, self.pipe.velocity_axis
        real = not getattr(wf, "complex_adc", True)
        if (
            not dets
            or self.pipe.clutter_fn is not registry._BUILTINS["clutter"]["notch"].func
            or (real and not wf.measures_range)
            or len(va) < 8
        ):
            return dets, []
        vres = wf.velocity_resolution
        first = (
            3 * len(self.pipe.range_axis) / wf.raw_shape[2] if real else 0
        )  # nearest range bin free of the mirror echo
        near = [i for i, d in enumerate(dets) if abs(d.velocity) < 3 * vres and d.range_bin >= first]
        if not near:
            return dets, []
        n_fft, M = len(va), wf.n_pulses
        dv = abs(va[1] - va[0])
        half = int(math.ceil(2 * vres / dv))
        m = np.arange(M)
        sgn = self.tone_sign()
        # Noise model for the uncertainty: white receiver noise per pulse, pushed through the
        # same notch, Doppler window and FFT as the data. Row m of H is what a unit impulse on
        # pulse m becomes in the Doppler bins, so the noise covariance across bins is
        # sigma_pulse^2 * H^T conj(H). The window (and the notch) make neighbouring bins
        # correlated; treating them as independent overstates the error by ~15-20 %.
        h_notch, cell_gain = self.noise_model(M, n_fft, ctx)
        out = list(dets)
        refined = []
        excl = None if ctx.exclude is None else ctx.exclude[:, 0]
        floor = noise_floor(power, ctx.n_integrated, excl)
        for i in near:
            d = dets[i]
            cand = d.velocity + np.arange(-3 * vres, 3 * vres + 1e-12, vres / 40)
            tones = np.exp(sgn * 1j * 4 * np.pi * cand[:, None] * m[None, :] * wf.pri / wf.wavelength)
            bins = (d.doppler_bin + np.arange(-half, half + 1)) % n_fft
            # (n_cand, n_bins): the notched tones' Doppler spectra, read only at the fitted bins
            G = _doppler_bins(
                np.asarray(self.pipe.clutter_fn(tones[:, :, None], ctx)), bins, self.pipe.settings.doppler_window, n_fft
            )[:, :, 0]
            y = rd[:, bins, d.range_bin]  # (n_ch, n_bins)
            norm = np.sum(np.abs(G) ** 2, axis=1)
            ok = norm > 1e-9 * norm.max()  # only exactly v = 0 (fully removed) is undefined
            score = np.where(ok, np.sum(np.abs(np.conj(G) @ y.T) ** 2, axis=1) / np.maximum(norm, 1e-30), -np.inf)
            j = int(np.argmax(score))
            v_hat = float(cand[j])
            if 0 < j < len(cand) - 1 and np.all(np.isfinite(score[j - 1 : j + 2])):
                v_hat += parabolic_offset(*score[j - 1 : j + 2]) * (cand[1] - cand[0])
            # Honest uncertainty. Linearise the model around the fit: y_ch = A_ch (g + dv g') + n_ch,
            # g' = dg/dv. The least-squares fit above estimates
            #   dv = sum_ch Re(A_ch^* (P g')^H n_ch) / (sum_ch |A_ch|^2 |P g'|^2),
            # where P removes the part of g' along g (that part only changes A). Its variance,
            # for noise covariance C across the fitted bins, is
            #   var(v) = (P g')^H C (P g') / (2 sum_ch |A_ch|^2 |P g'|^4)
            # which is the Cramer-Rao bound sigma^2 / (2 sum |A|^2 |P g'|^2) when C = sigma^2 I.
            # Here C is the real (window- and notch-correlated) covariance from H above.
            # Near zero the notch has removed most of the target, |P g'| is small and the
            # variance grows: the number says how far to trust the velocity.
            jj = min(max(j, 1), len(cand) - 2)
            gj = G[jj]
            dg = (G[jj + 1] - G[jj - 1]) / (cand[jj + 1] - cand[jj - 1])
            pdg = dg - gj * (np.vdot(gj, dg) / max(np.vdot(gj, gj).real, 1e-30))
            amp2 = np.abs(np.conj(gj) @ y.T) ** 2 / max(np.vdot(gj, gj).real, 1e-30) ** 2
            sigma2 = floor[d.range_bin] / max(1, ctx.n_integrated)  # noise power per cell, per channel
            pdg2 = float(np.vdot(pdg, pdg).real)
            quad = sigma2 / cell_gain * float(np.sum(np.abs(np.conj(h_notch[:, bins]) @ pdg) ** 2))  # (Pg')^H C (Pg')
            den = 2 * float(np.sum(amp2)) * pdg2**2
            std = float(np.sqrt(quad / den)) if den > 0 and quad > 0 else float("inf")
            if self.pipe.settings.uncertainty_model == "extended":
                std = with_floor(std, self.pipe.settings.velocity_std_floor)
            out[i] = dataclasses.replace(d, velocity=float(v_hat), velocity_std=std)
            refined.append(i)
        # mirror lobes now sit on the same velocity as their main peak: keep the strongest
        drop = set()
        for a in sorted(refined, key=lambda k: -out[k].power):
            if a in drop:
                continue
            for b in refined:
                if (
                    b != a
                    and b not in drop
                    and abs(out[b].range_bin - out[a].range_bin) <= 1
                    and abs(out[b].velocity - out[a].velocity) < 0.5 * vres
                    and out[b].power <= out[a].power
                ):
                    drop.add(b)
        keep = [k for k in range(len(out)) if k not in drop]
        return [out[k] for k in keep], [keep.index(k) for k in refined if k not in drop]
