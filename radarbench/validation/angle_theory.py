"""Angle estimators against theory: RMSE against the Cramer-Rao bound, and resolution of two sources.

Two questions, both on simulated data from an 8-element half-wavelength uniform linear array (the
TI AWR1843's virtual array), as set in ``tests/evidence/beamforming/bar.json`` before the results:

1. **How close to the best possible accuracy?** The Cramer-Rao bound (CRB) is the smallest error
   variance any unbiased method can have. :func:`rmse_study` measures each estimator's root-mean-square
   error over many random trials and divides it by the stochastic CRB (the right bound when the source
   signals are random, as here). A ratio near 1 means nothing can do much better. Below a *threshold*
   SNR every method starts to fail badly (it confuses noise for a source, or merges two sources), and
   the CRB no longer describes it; so the ratio is only judged where the method resolves at least 95 %
   of trials.

2. **How close can two sources be and still be told apart?** :func:`resolution_study` sweeps the
   separation of two equal sources and counts how often each method returns one answer near each.
   Theory gives two yardsticks:

   * the *beamscan limit* (:func:`beamscan_limit_deg`): with perfect knowledge of the covariance, the
     beamscan spectrum of two equal sources has a dip between them only if they are far enough apart
     (about one beamwidth); closer, it shows one peak and no amount of data helps;
   * *Smith's statistical resolution limit* (:func:`smith_limit_deg`; S. T. Smith, IEEE Trans. Signal
     Processing 53(5), 2005): two sources are resolvable once their separation is larger than the
     error spread of the estimated separation itself (from the CRB). It shrinks with SNR and snapshots,
     which is why high-resolution methods beat the beamwidth.
"""

from __future__ import annotations

import numpy as np

from .. import angle as rba
from .. import angle_doatools as dt

N_ELEMENTS = 8
SPACING = 0.5  # wavelengths
WAVELENGTH = 1.0


class _ULA:
    """A minimal waveform-like object for :func:`radarbench.angle.estimate_angles` (positions, wavelength)."""

    def __init__(self, n=N_ELEMENTS, d=SPACING, lam=WAVELENGTH):
        self.n_rx, self.element_spacing, self.wavelength = n, d * lam, lam
        self.positions = np.column_stack([np.arange(n) * d * lam, np.zeros(n)])
        self.unambiguous_angle_deg = 90.0
        self.angle_resolution_deg = float(np.degrees(2.0 / n))


def _doatools_music_refined(x, k, wf):
    r = rba.covariance(x)
    loc = dt.ula_locations(wf.n_rx, wf.element_spacing)
    en = dt.get_noise_subspace(r, k)
    ok, est = dt.spectrum_estimate(lambda A: dt.f_music(A, en), loc, wf.wavelength, k, refine_estimates=True)
    return np.degrees(est) if ok else np.array([])


#: name -> estimator(snapshots (T, M), n_sources, wf) -> angles (deg)
ESTIMATORS = {
    "root_music": lambda x, k, wf: rba.estimate_angles(x, wf, k, "root_music"),
    "esprit": lambda x, k, wf: rba.estimate_angles(x, wf, k, "esprit"),
    "doatools_root_music": lambda x, k, wf: rba.estimate_angles(x, wf, k, "doatools_root_music"),
    "doatools_esprit": lambda x, k, wf: rba.estimate_angles(x, wf, k, "doatools_esprit"),
    "esprit_tls": lambda x, k, wf: rba.estimate_angles(x, wf, k, "esprit_tls"),
    "wsf": lambda x, k, wf: rba.estimate_angles(x, wf, k, "wsf"),
    "aml": lambda x, k, wf: rba.estimate_angles(x, wf, k, "aml"),
    "cml": lambda x, k, wf: rba.estimate_angles(x, wf, k, "cml"),
    "doatools_music_refined": _doatools_music_refined,
}
#: extra estimators reported in the resolution study only
RESOLUTION_EXTRA = {
    "beamscan": lambda x, k, wf: rba.estimate_angles(x, wf, k, "beamscan"),
    "music": lambda x, k, wf: rba.estimate_angles(x, wf, k, "music"),
    "min_norm": lambda x, k, wf: rba.estimate_angles(x, wf, k, "min_norm"),
    "iaa": lambda x, k, wf: rba.estimate_angles(x, wf, k, "iaa"),
    "iaa+ml": lambda x, k, wf: rba.estimate_angles(x, wf, k, "iaa", refine=True),
    "clean_sc": lambda x, k, wf: rba.estimate_angles(x, wf, k, "clean_sc"),
    "srp_phat": lambda x, k, wf: rba.estimate_angles(x, wf, k, "srp_phat"),
}


def simulate(rng, angles_deg, snr_db, n_snapshots, wf):
    """Snapshots ``(T, M)``: complex Gaussian sources (stochastic model) of per-element SNR ``snr_db``,
    unit white noise."""
    th = np.atleast_1d(np.asarray(angles_deg, dtype=float))
    a = rba.cfg_steering(wf, th)  # (K, M)
    amp = np.sqrt(10 ** (snr_db / 10))
    k = len(th)
    s = (rng.standard_normal((n_snapshots, k)) + 1j * rng.standard_normal((n_snapshots, k))) / np.sqrt(2) * amp
    noise = (rng.standard_normal((n_snapshots, wf.n_rx)) + 1j * rng.standard_normal((n_snapshots, wf.n_rx))) / np.sqrt(
        2
    )
    return s @ a + noise


def crb_sto_deg(angles_deg, snr_db, n_snapshots, wf=None) -> np.ndarray:
    """Stochastic CRB standard deviation (deg) per source (the ported doatools ``crb_sto_farfield_1d``)."""
    wf = wf or _ULA()
    th = np.radians(np.atleast_1d(angles_deg))
    c = dt.crb_sto_farfield_1d(
        dt.ula_locations(wf.n_rx, wf.element_spacing), th, wf.wavelength, 10 ** (snr_db / 10), 1.0, n_snapshots
    )
    return np.degrees(np.sqrt(np.diag(c)))


def _resolved(est, th, half_beam: float = 0.5 * np.degrees(2.0 / N_ELEMENTS)):
    """One finite estimate per source, each closer to its own truth than half the separation (one
    source: than half a beamwidth, 7.16 deg)."""
    est = np.sort(np.asarray(est, dtype=float))
    if len(est) != len(th) or not np.all(np.isfinite(est)):
        return False
    lim = np.min(np.diff(th)) / 2 if len(th) > 1 else half_beam
    return bool(np.all(np.abs(est - th) < lim))


def rmse_study(estimators=None, scenarios=None, n_trials: int = 400, n_snapshots: int = 27, seed: int = 0) -> dict:
    """RMSE over resolved trials, the stochastic CRB and the resolved fraction, per estimator, scenario and SNR.

    ``scenarios`` default to the bar's: A (one source at 20 deg; 0, 10, 20 dB) and B (two equal sources at
    -3 and +5 deg; 10, 20, 30 dB). Each SNR point uses the same random draws for every estimator.
    """
    wf = _ULA()
    estimators = ESTIMATORS if estimators is None else estimators
    scenarios = scenarios or {"A": ([20.0], (0.0, 10.0, 20.0)), "B": ([-3.0, 5.0], (10.0, 20.0, 30.0))}
    out = {}
    for sname, (th, snrs) in scenarios.items():
        th = np.sort(np.asarray(th, dtype=float))
        for snr in snrs:
            rng = np.random.default_rng([seed, int(snr * 10), len(th)])
            data = [simulate(rng, th, snr, n_snapshots, wf) for _ in range(n_trials)]
            crb = crb_sto_deg(th, snr, n_snapshots, wf)
            for name, fn in estimators.items():
                errs, ok = [], 0
                for x in data:
                    try:
                        est = np.sort(np.asarray(fn(x, len(th), wf), dtype=float))
                    except (np.linalg.LinAlgError, ValueError):
                        est = np.array([])
                    if _resolved(est, th):
                        ok += 1
                        errs.append(est - th)
                rmse = np.sqrt(np.mean(np.square(errs), axis=0)) if errs else np.full(len(th), np.inf)
                out[(sname, snr, name)] = {
                    "rmse_deg": rmse.tolist(),
                    "crb_deg": crb.tolist(),
                    "ratio": (rmse / crb).tolist(),
                    "resolved": ok / n_trials,
                }
    return out


def beamscan_limit_deg(snr_db: float = 20.0, wf=None, step: float = 0.01) -> float:
    """Smallest separation (deg) of two equal uncorrelated sources, symmetric about broadside, at which
    the beamscan spectrum of the *exact* covariance ``A P A^H + I`` shows a dip between them."""
    wf = wf or _ULA()
    grid = np.arange(-30.0, 30.0 + 1e-9, 0.005)
    st = rba.cfg_steering(wf, grid)
    p = 10 ** (snr_db / 10)
    for sep in np.arange(step, 40.0, step):
        th = np.array([-sep / 2, sep / 2])
        a = rba.cfg_steering(wf, th).T
        r = p * a @ a.conj().T + np.eye(wf.n_rx)
        spec = rba.beamscan_spectrum(r, st)
        mid = int(np.argmin(np.abs(grid)))
        if spec[mid] < spec[mid + 1] * (1 - 1e-12):  # broadside is a local minimum: two peaks
            return float(sep)
    return float("nan")


def smith_limit_deg(snr_db: float, n_snapshots: int = 27, wf=None, step: float = 0.01) -> float:
    """Smith's (2005) statistical resolution limit: the smallest separation delta (deg) with
    ``delta >= sqrt(var(theta2_hat - theta1_hat))``, the variance from the stochastic CRB."""
    wf = wf or _ULA()
    loc = dt.ula_locations(wf.n_rx, wf.element_spacing)
    for sep in np.arange(step, 40.0, step):
        th = np.radians([-sep / 2, sep / 2])
        c = dt.crb_sto_farfield_1d(loc, th, wf.wavelength, 10 ** (snr_db / 10), 1.0, n_snapshots)
        sd = np.degrees(np.sqrt(max(c[0, 0] + c[1, 1] - 2 * c[0, 1], 0.0)))
        if sep >= sd:
            return float(sep)
    return float("nan")


def resolution_study(
    estimators=None, separations=None, snrs=(10.0, 20.0), n_trials: int = 200, n_snapshots: int = 27, seed: int = 1
) -> dict:
    """Fraction of trials resolved per (estimator, SNR, separation): two equal uncorrelated sources at
    ``+-sep/2``; the same draws for every estimator."""
    wf = _ULA()
    if estimators is None:
        estimators = dict(ESTIMATORS, **RESOLUTION_EXTRA)
    separations = np.arange(1.0, 20.0 + 1e-9, 0.5) if separations is None else np.asarray(separations, float)
    out = {}
    for snr in snrs:
        for sep in separations:
            th = np.array([-sep / 2, sep / 2])
            rng = np.random.default_rng([seed, int(snr * 10), int(sep * 100)])
            data = [simulate(rng, th, snr, n_snapshots, wf) for _ in range(n_trials)]
            for name, fn in estimators.items():
                ok = 0
                for x in data:
                    try:
                        ok += _resolved(fn(x, 2, wf), th)
                    except (np.linalg.LinAlgError, ValueError):
                        pass
                out[(name, float(snr), float(sep))] = ok / n_trials
    return out


def fifty_percent_separation(curve: dict, name: str, snr: float) -> float:
    """Separation (deg) at which the resolved fraction first crosses 0.5 (linear interpolation), from a
    :func:`resolution_study` result."""
    pts = sorted((s, p) for (n, sn, s), p in curve.items() if n == name and sn == snr)
    for (s0, p0), (s1, p1) in zip(pts, pts[1:]):
        if p0 < 0.5 <= p1:
            return float(s0 + (0.5 - p0) * (s1 - s0) / (p1 - p0))
    if pts and pts[0][1] >= 0.5:
        return float(pts[0][0])
    return float("nan")
