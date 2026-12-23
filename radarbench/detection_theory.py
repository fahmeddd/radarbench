"""Detection theory: how likely is a radar to see a target, and how much SNR does it need?

First principles
----------------
1. **Detection is a coin toss weighted by SNR.** After processing, each
   range/Doppler cell holds a number: noise alone, or noise plus an echo. The
   detector compares that number (its *power*) with a threshold ``T``. Noise is
   random, so sometimes noise alone crosses ``T`` (a **false alarm**,
   probability ``Pfa``) and sometimes an echo plus noise stays below it (a
   **miss**; the probability of crossing is ``Pd``). Raising ``T`` trades fewer
   false alarms for more misses. The only way to get both a high ``Pd`` and a
   low ``Pfa`` is more signal-to-noise ratio (SNR).

2. **Noise statistics fix the threshold.** Receiver noise is complex Gaussian,
   so its power in one cell is exponentially distributed. Normalise the noise
   power to 1 and sum the powers of ``N`` pulses (non-coherent integration): the
   noise-only sum is Gamma(N)-distributed, so ``Pfa = Q(N, T)``, the upper
   regularised incomplete gamma function. Given ``Pfa`` we solve for ``T``
   exactly (:func:`threshold_from_pfa`); no tables, no approximations.

3. **Targets fluctuate.** A real target is many scatterers (wing tips, engine
   inlets, rotor blades) whose echoes add with phases that depend on the exact
   viewing angle. Turn the target by a fraction of a degree and the sum changes,
   so the echo power ``sigma`` is itself random. Swerling (1960) gave four
   models, plus the steady case 0:

   ============  ======================  ======================================
   case          power distribution      changes ...
   ============  ======================  ======================================
   0 (steady)    constant                never (sphere, corner reflector)
   1             exponential (chi^2, 2)  scan to scan (many equal scatterers)
   2             exponential (chi^2, 2)  pulse to pulse
   3             chi^2 with 4 DOF        scan to scan (one big + many small)
   4             chi^2 with 4 DOF        pulse to pulse
   ============  ======================  ======================================

   "Scan to scan" means constant over the ``N`` pulses that are integrated, but
   independent from one look to the next. "Pulse to pulse" means independent
   for every pulse (fast tumbling, or frequency agility).

4. **One exact formula for all five cases.** Given the target power, the summed
   power of a constant echo in noise is a *Poisson mixture of Gamma variables*:
   ``Pd = sum_k Poisson(k; N*snr) * Q(N + k, T)``. This is the series form of
   Marcum's Q function. If the target's total energy over the ``N`` pulses is
   itself Gamma-distributed with shape ``m`` (``m = 1`` case 1, ``2`` case 3,
   ``N`` case 2, ``2N`` case 4), averaging the Poisson weights over it turns
   them into negative-binomial weights:

       Pd = sum_k NegBin(k; m, p = m / (m + N*snr)) * Q(N + k, T)

   The sum is exact; it is truncated only where ``Q(N + k, T)`` equals 1 to
   machine precision, and the remaining probability mass is added in closed
   form. The classic closed forms (Swerling, DiFranco & Rubin, Meyer & Mayer)
   are in :func:`pd_closed_form` and the tests check that both agree.

5. **Coherent vs non-coherent integration.** Adding ``N`` complex samples
   (coherent: an FFT) multiplies the signal amplitude by ``N`` and the noise
   power by ``N``: SNR grows by ``N``. Adding ``N`` powers (non-coherent: after
   the magnitude) throws the phase away first, so it gains less than ``N``; the
   shortfall is the **integration loss**. Coherent gain needs the echoes to add
   in step: a target whose phase is random from pulse to pulse (cases 2 and 4)
   gains nothing from coherent addition (its echo powers add like noise), so for
   those cases non-coherent integration is the right tool. Fluctuation also costs SNR (the
   **fluctuation loss**): a fading target needs a high average SNR to be seen
   in its deep fades.

SNR convention: ``snr_db`` everywhere is the average SNR of **one pulse** (one
sample entering the integrator) unless stated otherwise. For coherent
integration the integrated SNR is ``snr * N``.

References (see docs/references.md): Marcum (1960), Swerling (1960), DiFranco
& Rubin (1968), Meyer & Mayer (1973), Albersheim (1981), Shnidman (1998,
2002), Richards (2014) ch. 6, Skolnik (2001) ch. 2. Re-implemented from these
sources; no third-party code.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

__all__ = [
    "CASES",
    "gamma_p",
    "gamma_q",
    "threshold_from_pfa",
    "pfa_from_threshold",
    "probability_of_detection",
    "pd_closed_form",
    "monte_carlo_pd",
    "roc_curve",
    "required_snr_db",
    "shnidman_snr_db",
    "detectability_factor_db",
    "coherent_integration_gain_db",
    "noncoherent_integration_gain_db",
    "integration_loss_db",
    "fluctuation_loss_db",
    "binary_integration_probability",
    "m_of_n_pd",
    "m_of_n_required_snr_db",
    "optimal_m",
    "plot_roc",
    "plot_pd_vs_snr",
]

#: Swerling case -> (fluctuation shape per *scan*, whether it decorrelates pulse to pulse).
#: ``shape`` is the Gamma shape of one look's power factor (chi^2 DOF / 2); ``None`` = steady.
CASES = {0: (None, False), 1: (1, False), 2: (1, True), 3: (2, False), 4: (2, True)}

_EPS = 1e-16
_TINY = 1e-300


def _check_case(swerling) -> int:
    s = int(swerling)
    if s not in CASES:
        raise ValueError(f"swerling must be 0, 1, 2, 3 or 4, got {swerling!r}")
    return s


def _check_integration(integration: str) -> str:
    if integration not in ("noncoherent", "coherent"):
        raise ValueError("integration must be 'noncoherent' or 'coherent'")
    return integration


# --------------------------------------------------------------------------
# incomplete gamma (no SciPy dependency)
# --------------------------------------------------------------------------


def _gamma_pq(a: float, x: float) -> tuple[float, float]:
    """Regularised incomplete gamma ``(P(a, x), Q(a, x))`` for a > 0, x >= 0.

    ``P`` is the CDF of a Gamma(a, 1) variable and ``Q = 1 - P`` its tail.
    Series for x < a + 1 (P accurate), Lentz continued fraction otherwise
    (Q accurate); in each region the other one is ~0.1 or larger, so
    ``1 - (accurate one)`` loses nothing that matters.
    """
    if x <= 0.0:
        return 0.0, 1.0
    log_pre = a * math.log(x) - x
    if x < a + 1.0:
        term = total = 1.0 / a
        ap = a
        for _ in range(100000):
            ap += 1.0
            term *= x / ap
            total += term
            if term < total * _EPS:
                break
        p = math.exp(log_pre - math.lgamma(a)) * total
        p = min(p, 1.0)
        return p, 1.0 - p
    b = x + 1.0 - a
    c = 1.0 / _TINY
    d = 1.0 / b
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = _TINY if abs(d) < _TINY else d
        c = b + an / c
        c = _TINY if abs(c) < _TINY else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    q = min(math.exp(log_pre - math.lgamma(a)) * h, 1.0)
    return 1.0 - q, q


def gamma_p(a: float, x: float) -> float:
    """Lower regularised incomplete gamma: P(Gamma(a, 1) <= x). ``a = 0`` gives 1."""
    if a == 0:
        return 1.0
    return _gamma_pq(float(a), float(x))[0]


def gamma_q(a: float, x: float) -> float:
    """Upper regularised incomplete gamma: P(Gamma(a, 1) > x). ``a = 0`` gives 0."""
    if a == 0:
        return 0.0
    return _gamma_pq(float(a), float(x))[1]


# --------------------------------------------------------------------------
# threshold <-> Pfa
# --------------------------------------------------------------------------


def pfa_from_threshold(threshold: float, n_pulses: int = 1) -> float:
    """False-alarm probability of the threshold test ``sum of N noise powers > threshold``.

    Noise power is normalised to 1 per pulse, so the noise-only sum of ``N``
    square-law samples is Gamma(N, 1) and ``Pfa = Q(N, threshold)``.
    """
    return gamma_q(int(n_pulses), threshold)


@lru_cache(maxsize=4096)
def _threshold(pfa: float, n: int) -> float:
    if not 0.0 < pfa < 1.0:
        raise ValueError("pfa must be in (0, 1)")
    if n < 1:
        raise ValueError("n_pulses must be >= 1")
    if n == 1:
        return -math.log(pfa)  # exponential tail: Pfa = exp(-T)
    target = math.log(pfa)
    lo, hi = 0.0, float(n) + 10.0 * math.sqrt(n) - math.log(pfa) + 10.0
    while math.log(max(gamma_q(n, hi), _TINY)) > target:
        hi *= 2.0
    t = 0.5 * (lo + hi)
    for _ in range(200):  # safeguarded Newton on log Q (smooth, monotone)
        q = gamma_q(n, t)
        f = math.log(max(q, _TINY)) - target
        if f > 0:
            lo = t
        else:
            hi = t
        log_pdf = (n - 1) * math.log(t) - t - math.lgamma(n) if t > 0 else -math.inf
        step = f * q / math.exp(log_pdf) if (log_pdf > -700 and q > 0) else 0.0
        t_new = t + step
        if not lo < t_new < hi:
            t_new = 0.5 * (lo + hi)
        if abs(t_new - t) < 1e-13 * max(1.0, t):
            return t_new
        t = t_new
    return t


def threshold_from_pfa(pfa: float, n_pulses: int = 1) -> float:
    """Detection threshold (in units of one pulse's noise power) for a given Pfa.

    Solves ``Q(N, T) = pfa`` exactly. For one pulse this is ``T = -ln(pfa)``:
    a false alarm rate of 1e-6 needs a threshold 13.8 times (11.4 dB above) the
    mean noise power.
    """
    return _threshold(float(pfa), int(n_pulses))


# --------------------------------------------------------------------------
# Pd: exact series (negative-binomial / Poisson mixture of Gamma tails)
# --------------------------------------------------------------------------


def _log_weights(k: np.ndarray, lam: float, m) -> np.ndarray:
    """log of P(K = k) for the count K mixing the Gamma tails.

    ``m is None``: Poisson(lam) (steady target). Otherwise negative binomial with
    shape m and mean lam (Poisson averaged over a Gamma(m, lam/m) energy).
    """
    lgk1 = np.array([math.lgamma(v + 1.0) for v in k])
    if m is None:
        return k * math.log(lam) - lam - lgk1
    lgkm = np.array([math.lgamma(v + m) for v in k])
    return (
        lgkm - lgk1 - math.lgamma(m) + m * (math.log(m) - math.log(m + lam)) + k * (math.log(lam) - math.log(m + lam))
    )


def _weight_tail(kmax: int, lam: float, m) -> float:
    """P(K >= kmax) for the mixing count, computed directly (no 1 - cdf cancellation)."""
    if m is None:
        return gamma_p(kmax, lam)  # Poisson tail = lower incomplete gamma
    if float(m).is_integer():
        m = int(m)
        # NegBin(m, p) tail = P(Binomial(kmax + m - 1, p) <= m - 1), exact for integer m.
        n_tot = kmax + m - 1
        log_p = math.log(m) - math.log(m + lam)
        log_q = math.log(lam) - math.log(m + lam)
        j = np.arange(m, dtype=float)
        lg = np.array([math.lgamma(v + 1.0) + math.lgamma(n_tot - v + 1.0) for v in j])
        logs = math.lgamma(n_tot + 1.0) - lg + j * log_p + (n_tot - j) * log_q
        top = logs.max()
        return float(math.exp(top) * np.exp(logs - top).sum())
    # Non-integer shape: sum the (geometrically decaying) terms directly.
    total, start = 0.0, kmax
    while start < kmax + 10_000_000:
        k = np.arange(start, start + 4096, dtype=float)
        w = np.exp(_log_weights(k, lam, m))
        total += float(w.sum())
        if w[-1] < 1e-30 * max(total, _TINY) and w[-1] <= w[0]:
            break
        start += 4096
    return total


def _pd_series(lam: float, threshold: float, n: int, m) -> float:
    """Pd = sum_k w_k Q(n + k, T): mixing weights w (Poisson or neg. binomial)."""
    t = threshold
    if lam <= 0.0:
        return gamma_q(n, t)
    kmax = max(2, int(math.ceil(t + 12.0 * math.sqrt(t) + 40.0 - n)))
    k = np.arange(kmax, dtype=float)
    a = n + k
    # Gamma(a) density term at t: d_a = t^a e^-t / a!  so Q(a+1) = Q(a) + d_a.
    log_d = a * math.log(t) - t - np.array([math.lgamma(v + 1.0) for v in a])
    d = np.exp(log_d)
    q_n = gamma_q(n, t)
    q = q_n + np.concatenate(([0.0], np.cumsum(d[:-1])))  # upward: sums of positives (stable)
    p_end = gamma_p(n + kmax, t)
    p = p_end + np.cumsum(d[::-1])[::-1]  # downward: P(a) = P(a+1) + d_a (stable)
    w = np.exp(_log_weights(k, lam, m))
    lower = float(np.dot(w, np.minimum(p, 1.0)))  # = 1 - Pd (up to P(n+kmax, t) ~ 0)
    if lower > 0.5:  # small Pd: sum the tails directly for full relative precision
        upper = float(np.dot(w, np.minimum(q, 1.0))) + _weight_tail(kmax, lam, m)
        return min(max(upper, 0.0), 1.0)
    return min(max(1.0 - lower, 0.0), 1.0)


def _shape_total(swerling: int, n: int):
    """Gamma shape of the target's total energy over n non-coherently integrated pulses."""
    shape, fast = CASES[swerling]
    if shape is None:
        return None
    return shape * n if fast else shape


def _pd_scalar(snr_lin: float, pfa: float, n: int, swerling: int, integration: str) -> float:
    if integration == "coherent":
        # The N complex samples are summed first, leaving ONE sample to threshold.
        # Scan-to-scan targets (0, 1, 3) keep one amplitude and phase over the pulses, so
        # the echoes add in step: the sum has SNR N*snr and the same fluctuation model.
        # Pulse-to-pulse targets (2, 4) get a new random phase every pulse, so their echoes
        # add like noise: echo power and noise power both grow by N and the SNR stays snr.
        # Case 2: the sum of N independent complex Gaussians is complex Gaussian -> case 1
        # statistics (exact). Case 4: the summed power has E[P^2]/E[P]^2 = 2 - 1/(2N);
        # a Gamma(m) power with the same ratio has m = 2N/(2N-1) (exact for N = 1, where
        # it is case 3; tends to case 1 as N grows). Moment-matched approximation.
        if swerling in (2, 4):
            shape = 1.0 if swerling == 2 else 2.0 * n / (2.0 * n - 1.0)
            t = threshold_from_pfa(pfa, 1)
            return _pd_series(snr_lin, t, 1, shape)
        snr_lin, n = snr_lin * n, 1
    t = threshold_from_pfa(pfa, n)
    return _pd_series(n * snr_lin, t, n, _shape_total(swerling, n))


def probability_of_detection(snr_db, pfa, n_pulses: int = 1, swerling: int = 0, integration: str = "noncoherent"):
    """Exact probability of detection for a square-law detector.

    Parameters
    ----------
    snr_db : float or array
        Average SNR of one pulse, dB.
    pfa : float or array
        False-alarm probability of the final threshold test.
    n_pulses : int
        Pulses integrated before the threshold.
    swerling : 0..4
        Target fluctuation model (see module docstring).
    integration : 'noncoherent' (sum of powers) or 'coherent' (sum of complex samples).
        Coherent: cases 0, 1, 3 are detected on one sample of SNR ``N * snr``; cases 2
        and 4 (random phase every pulse) get no coherent gain (SNR stays ``snr``), with
        case-1 statistics for case 2 (exact) and a moment-matched Gamma power of shape
        ``2N/(2N-1)`` for case 4 (exact at N = 1; within ~0.012 in Pd of Monte Carlo
        for N = 2..8).

    Returns
    -------
    float or ndarray
        Pd; an array broadcast over ``snr_db`` and ``pfa``.

    Notes
    -----
    Example: a steady target at 13.2 dB single-pulse SNR with Pfa = 1e-6 is
    detected 90 % of the time; a Swerling 1 target at the same average SNR only
    about 53 % of the time (exactly ``Pfa^(1/(1+snr))`` for one pulse).
    """
    s = _check_case(swerling)
    integ = _check_integration(integration)
    n = int(n_pulses)
    if n < 1:
        raise ValueError("n_pulses must be >= 1")
    snr_b, pfa_b = np.broadcast_arrays(np.asarray(snr_db, dtype=float), np.asarray(pfa, dtype=float))
    out = np.empty(snr_b.shape)
    for idx in np.ndindex(snr_b.shape):
        out[idx] = _pd_scalar(10.0 ** (snr_b[idx] / 10.0), float(pfa_b[idx]), n, s, integ)
    return float(out) if out.ndim == 0 else out


# --------------------------------------------------------------------------
# classic closed forms (independent cross-checks of the series)
# --------------------------------------------------------------------------


def pd_closed_form(snr_db: float, pfa: float, n_pulses: int = 1, swerling: int = 1) -> float:
    """Textbook closed-form Pd for Swerling cases 1-4, non-coherent integration.

    * Case 1 (Swerling 1960; Richards 2014 sec. 6.3): with ``c = 1 + 1/(N snr)``,
      ``Pd = 1 - P(N-1, T) + c^(N-1) P(N-1, T/c) exp(-T/(1 + N snr))``; ``N = 1``
      reduces to ``Pd = Pfa^(1/(1+snr))``.
    * Case 2: every pulse is an independent exponential with mean ``1 + snr``,
      so the sum is Gamma(N, 1 + snr) and ``Pd = Q(N, T/(1 + snr))``.
    * Case 3 (Meyer & Mayer 1973): separate forms for ``N <= 2`` and ``N > 2``.
    * Case 4: the moment-generating function of the summed power is
      ``(1+s)^N / (1 + c s)^(2N)`` with ``c = 1 + snr/2``. Writing
      ``1 + s = ((1 + c s) + (c - 1))/c`` and expanding binomially shows the sum is a
      binomial mixture of Gamma variables:
      ``Pd = sum_j C(N, j) c^-j (1 - 1/c)^(N-j) Q(2N - j, T/c)``
      (equivalent to the DiFranco & Rubin series, but finite).

    These suffer cancellation at extreme Pd; prefer :func:`probability_of_detection`.
    """
    s = _check_case(swerling)
    if s == 0:
        raise ValueError("case 0 has no elementary closed form; use probability_of_detection (Marcum Q)")
    n = int(n_pulses)
    x = 10.0 ** (snr_db / 10.0)
    t = threshold_from_pfa(pfa, n)
    if s == 1:
        if n == 1:
            return math.exp(-t / (1.0 + x))
        c = 1.0 + 1.0 / (n * x)
        return 1.0 - gamma_p(n - 1, t) + c ** (n - 1) * gamma_p(n - 1, t / c) * math.exp(-t / (1.0 + n * x))
    if s == 2:
        return gamma_q(n, t / (1.0 + x))
    if s == 3:
        b = 1.0 + n * x / 2.0
        k0 = (1.0 + 2.0 / (n * x)) ** (n - 2) * (1.0 + t / b - 2.0 * (n - 2) / (n * x)) * math.exp(-t / b)
        if n <= 2:
            return k0
        lead = math.exp((n - 1) * math.log(t) - t - math.lgamma(n - 1)) / b
        return lead + 1.0 - gamma_p(n - 1, t) + k0 * gamma_p(n - 1, t / (1.0 + 2.0 / (n * x)))
    c = 1.0 + x / 2.0
    total = 0.0
    for j in range(n + 1):
        logw = (
            math.lgamma(n + 1)
            - math.lgamma(j + 1)
            - math.lgamma(n - j + 1)
            - j * math.log(c)
            + ((n - j) * math.log(1.0 - 1.0 / c) if n > j else 0.0)
        )
        total += math.exp(logw) * gamma_q(2 * n - j, t / c)
    return total


# --------------------------------------------------------------------------
# Monte Carlo (the generative model, written out)
# --------------------------------------------------------------------------


def monte_carlo_pd(
    snr_db: float,
    pfa: float,
    n_pulses: int = 1,
    swerling: int = 0,
    integration: str = "noncoherent",
    n_trials: int = 100_000,
    seed: int = 0,
    chunk: int = 50_000,
) -> float:
    """Estimate Pd by simulating noise and a fluctuating echo, trial by trial.

    Each trial: draw the target's power factor ``u`` (once per trial for scan-to-scan
    cases 1 and 3, once per pulse for 2 and 4; ``u = 1`` for case 0; mean 1), form
    ``N`` complex samples ``sqrt(snr u) e^{j phi} + noise`` with unit-power complex
    Gaussian noise, integrate (sum of powers, or power of the complex sum divided by
    N), and compare with the exact threshold. Scan-to-scan targets keep one phase
    over the pulses (they are coherent); pulse-to-pulse targets get a new phase
    every pulse. The standard error of the estimate is ``sqrt(Pd (1 - Pd) / n_trials)``.
    """
    s = _check_case(swerling)
    integ = _check_integration(integration)
    n = int(n_pulses)
    shape, fast = CASES[s]
    snr = 10.0 ** (snr_db / 10.0)
    rng = np.random.default_rng(seed)
    t = threshold_from_pfa(pfa, 1 if integ == "coherent" else n)
    hits = 0
    done = 0
    while done < n_trials:
        b = min(chunk, n_trials - done)
        if shape is None:
            u = np.ones((b, 1))
        else:
            u = rng.gamma(shape, 1.0 / shape, size=(b, n if fast else 1))
        phase = rng.uniform(0.0, 2.0 * np.pi, size=(b, n if fast else 1))
        sig = np.sqrt(snr * u) * np.exp(1j * phase)
        noise = (rng.standard_normal((b, n)) + 1j * rng.standard_normal((b, n))) / math.sqrt(2.0)
        z = sig + noise
        stat = np.abs(z.sum(axis=1)) ** 2 / n if integ == "coherent" else (np.abs(z) ** 2).sum(axis=1)
        hits += int((stat > t).sum())
        done += b
    return hits / n_trials


# --------------------------------------------------------------------------
# ROC and required SNR
# --------------------------------------------------------------------------


def roc_curve(snr_db: float, pfa=None, n_pulses: int = 1, swerling: int = 0, integration: str = "noncoherent"):
    """Receiver operating characteristic: Pd as a function of Pfa at a fixed SNR.

    Returns ``(pfa, pd)`` arrays. ``pfa`` defaults to 60 log-spaced values from
    1e-12 to 0.5. Each point is one choice of threshold: lowering it moves you up
    and to the right along the curve (more detections, more false alarms).
    """
    pfa = np.logspace(-12, math.log10(0.5), 60) if pfa is None else np.asarray(pfa, dtype=float)
    pd = probability_of_detection(np.full(pfa.shape, float(snr_db)), pfa, n_pulses, swerling, integration)
    return pfa, np.asarray(pd)


def _solve_increasing(f, target: float, lo: float = -60.0, hi: float = 120.0, iters: int = 200) -> float:
    """Bisection for f(x) = target with f increasing (x in dB)."""
    if f(hi) < target:
        return math.inf
    if f(lo) >= target:
        return -math.inf
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    return 0.5 * (lo + hi)


def required_snr_db(
    pd: float, pfa: float, n_pulses: int = 1, swerling: int = 0, integration: str = "noncoherent"
) -> float:
    """Single-pulse SNR (dB) needed to reach ``pd`` at ``pfa``: exact root of the Pd curve.

    This is the *detectability factor* used in the radar range equation. Published
    check values (N = 1, Pd = 0.9, Pfa = 1e-6): steady 13.2 dB, Swerling 1/2 21.1 dB.
    Returns -inf if ``pd <= pfa`` (noise alone already crosses the threshold that often)
    and +inf if unreachable below 120 dB.
    """
    if not (0.0 < pd < 1.0 and 0.0 < pfa < 1.0):
        raise ValueError("pd and pfa must be in (0, 1)")
    s = _check_case(swerling)
    integ = _check_integration(integration)
    n = int(n_pulses)
    if pd <= pfa:
        return -math.inf
    return _solve_increasing(lambda x: _pd_scalar(10.0 ** (x / 10.0), pfa, n, s, integ), pd)


def detectability_factor_db(
    pd: float, pfa: float, n_pulses: int = 1, swerling: int = 0, integration: str = "noncoherent"
) -> float:
    """Detectability factor ``D(N)``: the per-pulse SNR the radar equation must deliver (dB).

    Same as :func:`required_snr_db`; the name used in Skolnik/Barton-style range
    calculations. Including the fluctuation (``swerling``) here, instead of using a
    single steady-target SNR, is what makes a range prediction honest.
    """
    return required_snr_db(pd, pfa, n_pulses, swerling, integration)


def shnidman_snr_db(pd: float, pfa: float, n_pulses: int = 1, swerling: int = 0) -> float:
    """Shnidman's closed-form approximation of the required single-pulse SNR (dB).

    Non-coherent integration of ``N`` pulses, any Swerling case. Fluctuation enters
    through ``K``, the chi-square degrees of freedom/2 of the total target energy
    (inf, 1, N, 2, 2N for cases 0-4). Stated accuracy about 0.5 dB for
    0.1 <= Pd <= 0.99, 1e-9 <= Pfa <= 1e-3, 1 <= N <= 100 (Shnidman 2002; Richards 2014).

    Measured error against the exact :func:`required_snr_db` over that range
    (Pfa 1e-9/1e-6/1e-3, N 1-100): steady target within 0.3 dB; cases 1-4 within
    0.5 dB for 0.3 <= Pd <= 0.9, but up to about 1 dB at the corners (Pd = 0.1,
    0.95, 0.99, mostly cases 1 and 2; worst 1.04 dB). The SNR returned is per pulse.
    Use :func:`required_snr_db` for exact values.
    """
    s = _check_case(swerling)
    if not (0.0 < pd < 1.0 and 0.0 < pfa < 1.0):
        raise ValueError("pd and pfa must be in (0, 1)")
    n = int(n_pulses)
    k = {0: math.inf, 1: 1.0, 2: float(n), 3: 2.0, 4: 2.0 * n}[s]
    alpha = 0.0 if n < 40 else 0.25
    eta = math.sqrt(-0.8 * math.log(4.0 * pfa * (1.0 - pfa))) + math.copysign(
        math.sqrt(-0.8 * math.log(4.0 * pd * (1.0 - pd))), pd - 0.5
    )
    x_inf = eta * (eta + 2.0 * math.sqrt(n / 2.0 + (alpha - 0.25)))
    if math.isinf(k):
        c_db = 0.0
    else:
        if not 0.1 <= pd <= 0.99:
            raise ValueError("Shnidman's fluctuation correction is defined for 0.1 <= pd <= 0.99")
        c1 = (((17.7006 * pd - 18.4496) * pd + 14.5339) * pd - 3.525) / k
        c_db = c1
        if pd > 0.872:
            c_db += (
                math.exp(27.31 * pd - 25.14) + (pd - 0.8) * (0.7 * math.log(1e-5 / pfa) + (2.0 * n - 20.0) / 80.0)
            ) / k
    return 10.0 * math.log10(10.0 ** (c_db / 10.0) * x_inf / n)


# --------------------------------------------------------------------------
# integration gain / loss, fluctuation loss
# --------------------------------------------------------------------------


def coherent_integration_gain_db(n_pulses: int) -> float:
    """Coherent integration gain, dB: ``10 log10(N)`` (amplitudes add, noise powers add)."""
    return 10.0 * math.log10(int(n_pulses))


def noncoherent_integration_gain_db(pd: float, pfa: float, n_pulses: int, swerling: int = 0) -> float:
    """How much less per-pulse SNR ``N`` non-coherently integrated pulses need than one pulse, dB.

    ``G = D(1) - D(N)``: exact, from :func:`required_snr_db`. Always below
    ``10 log10(N)`` for a steady target. For fluctuating targets with independent
    pulses it can exceed it, because averaging also removes the fades.
    """
    return required_snr_db(pd, pfa, 1, swerling) - required_snr_db(pd, pfa, n_pulses, swerling)


def integration_loss_db(pd: float, pfa: float, n_pulses: int, swerling: int = 0) -> float:
    """Non-coherent integration loss, dB: coherent gain minus non-coherent gain.

    The price of discarding phase before adding pulses (square-law detection mixes
    signal with noise: the ``2 Re(s n*)`` cross term adds noise that coherent
    addition would have averaged away).
    """
    return coherent_integration_gain_db(n_pulses) - noncoherent_integration_gain_db(pd, pfa, n_pulses, swerling)


def fluctuation_loss_db(
    pd: float, pfa: float, n_pulses: int = 1, swerling: int = 1, integration: str = "noncoherent"
) -> float:
    """Extra average SNR a fluctuating target needs relative to a steady one, dB.

    ``L_f = D(case) - D(steady)`` at the same Pd, Pfa and N. Large at high Pd
    (about 8 dB for case 1 at Pd = 0.9, N = 1) because the radar must still see the
    target in its fades. Can be negative at low Pd (a fading target sometimes
    flares up).
    """
    return required_snr_db(pd, pfa, n_pulses, swerling, integration) - required_snr_db(
        pd, pfa, n_pulses, 0, integration
    )


# --------------------------------------------------------------------------
# binary (M-of-N) integration
# --------------------------------------------------------------------------


def binary_integration_probability(p: float, m: int, n: int) -> float:
    """Probability that at least ``m`` of ``n`` independent trials succeed (each with prob ``p``).

    ``sum_{k=m}^{n} C(n, k) p^k (1-p)^(n-k)``. Summed term by term (all positive), so
    it stays accurate when ``p`` is tiny, as single-pulse false-alarm rates are.
    """
    m, n = int(m), int(n)
    if not 1 <= m <= n:
        raise ValueError("need 1 <= m <= n")
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    return float(
        sum(
            math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq)
            for k in range(m, n + 1)
        )
    )


@lru_cache(maxsize=4096)
def _single_pfa(pfa: float, m: int, n: int) -> float:
    """Per-pulse Pfa that makes the m-of-n rule's overall Pfa equal ``pfa`` (log bisection)."""
    lo, hi = -700.0, 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if binary_integration_probability(math.exp(mid), m, n) < pfa:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return math.exp(0.5 * (lo + hi))


def _laguerre(shape: int, n_nodes: int = 80):
    """Nodes/weights to average g(u) over u ~ Gamma(shape, 1/shape) (mean 1)."""
    x, w = np.polynomial.laguerre.laggauss(n_nodes)
    if shape == 1:
        return x, w
    return x / shape, w * x ** (shape - 1) / math.gamma(shape)


def m_of_n_pd(snr_db: float, pfa: float, m: int, n: int, swerling: int = 0) -> float:
    """Pd of binary integration: declare a target if at least ``m`` of ``n`` pulses cross.

    ``pfa`` is the *overall* false-alarm probability; the per-pulse threshold is set
    so the m-of-n rule hits it. Per-pulse detections are independent for cases 0,
    2, 4 (binomial). For scan-to-scan cases 1 and 3 they are only independent
    *given* the target's power, so the binomial result is averaged over the power
    distribution (Gauss-Laguerre quadrature).
    """
    s = _check_case(swerling)
    p1 = _single_pfa(float(pfa), int(m), int(n))
    t = threshold_from_pfa(p1, 1)
    x = 10.0 ** (snr_db / 10.0)
    shape, fast = CASES[s]
    if shape is None or fast:
        p_single = _pd_series(x, t, 1, shape)
        return binary_integration_probability(p_single, m, n)
    nodes, weights = _laguerre(shape)
    vals = np.array([binary_integration_probability(_pd_series(x * u, t, 1, None), m, n) for u in nodes])
    return float(np.clip(np.dot(weights, vals), 0.0, 1.0))


def m_of_n_required_snr_db(pd: float, pfa: float, m: int, n: int, swerling: int = 0) -> float:
    """Per-pulse SNR (dB) the m-of-n rule needs for overall ``pd`` at overall ``pfa``."""
    if not (0.0 < pd < 1.0 and 0.0 < pfa < 1.0):
        raise ValueError("pd and pfa must be in (0, 1)")
    return _solve_increasing(lambda v: m_of_n_pd(v, pfa, m, n, swerling), pd, iters=80)


def optimal_m(n: int, pd: float = 0.9, pfa: float = 1e-6, swerling: int = 0) -> tuple[int, float]:
    """The ``m`` that minimises the per-pulse SNR an m-of-n detector needs.

    Brute force over m = 1..n with exact Pd. Returns ``(m, snr_db)``. The optimum is
    shallow: neighbouring m usually cost only a few tenths of a dB more. Shnidman
    (1998) fits ``m_opt ~ 10^b n^a`` (a = 0.8, b = -0.02 for a steady target).
    """
    best = (1, math.inf)
    for m in range(1, int(n) + 1):
        v = m_of_n_required_snr_db(pd, pfa, m, n, swerling)
        if v < best[1]:
            best = (m, v)
    return best


# --------------------------------------------------------------------------
# plots (matplotlib optional)
# --------------------------------------------------------------------------


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install radarbench[plot]") from exc
    return plt


def plot_roc(
    snr_db_values=(5, 8, 10, 13, 16), n_pulses: int = 1, swerling: int = 0, integration: str = "noncoherent", ax=None
):
    """ROC curves (Pd vs Pfa, log Pfa axis), one per SNR. Returns the axes."""
    plt = _plt()
    ax = ax or plt.subplots(figsize=(7, 5))[1]
    for snr in snr_db_values:
        pfa, pd = roc_curve(snr, None, n_pulses, swerling, integration)
        ax.semilogx(pfa, pd, label=f"{snr:g} dB")
    ax.set_xlabel("Probability of false alarm, Pfa")
    ax.set_ylabel("Probability of detection, Pd")
    ax.set_title(f"ROC, Swerling {swerling}, N = {n_pulses} ({integration})")
    ax.set_ylim(0, 1)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(title="SNR per pulse", fontsize=8)
    return ax


def plot_pd_vs_snr(
    pfa: float = 1e-6, n_pulses: int = 1, cases=(0, 1, 2, 3, 4), snr_db=None, integration: str = "noncoherent", ax=None
):
    """Pd vs single-pulse SNR, one curve per Swerling case. Returns the axes."""
    plt = _plt()
    ax = ax or plt.subplots(figsize=(7, 5))[1]
    snr_db = np.linspace(-5, 35, 161) if snr_db is None else np.asarray(snr_db, dtype=float)
    for c in cases:
        ax.plot(
            snr_db,
            probability_of_detection(snr_db, pfa, n_pulses, c, integration),
            label="steady (0)" if c == 0 else f"Swerling {c}",
        )
    ax.set_xlabel("SNR per pulse (dB)")
    ax.set_ylabel("Probability of detection, Pd")
    ax.set_title(f"Pd vs SNR, Pfa = {pfa:g}, N = {n_pulses} ({integration})")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    return ax
