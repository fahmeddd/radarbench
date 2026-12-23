"""Phase codes for pulse compression, their sidelobe metrics, and mismatched filters.

First principles
----------------
A phase-coded pulse is a long pulse cut into ``N`` short *chips*; each chip is
sent with its own carrier phase. The receiver correlates the echo with the code
(the matched filter). When the echo lines up with the reference every chip adds
in phase, so the output peak is ``N`` times one chip's amplitude; at every other
alignment the chips add with scrambled phases and mostly cancel. What is left
over at the other alignments is the **range sidelobe** pattern, and it is the
code's *aperiodic autocorrelation*

    r[k] = sum_n c[n + k] conj(c[n]),     k = -(N-1) ... N-1.

Why sidelobes matter: a strong target's sidelobes sit at *other ranges*. A weak
target at one of those ranges has to be stronger than the sidelobe to be seen,
so the **peak sidelobe level** (PSL, largest |r[k]| off the peak divided by
r[0] = N) sets how big a brightness difference the radar can tolerate between
neighbours. The **integrated sidelobe level** (ISL, total sidelobe energy over
peak energy) sets how much the sidelobes of *many* scatterers (clutter) raise
the floor.

Families provided here (all from the radar literature, see docs/references.md):

==================  ======================================  ====================================
Code                Phase law                               PSL (aperiodic)
==================  ======================================  ====================================
Barker              published +/-1 table, N <= 13            1/N (best possible for binary)
min-peak-sidelobe   published +/-1 table, N = 2 ... 68       1/N ... 4/N (proven optimal)
Frank (N = M^2)     2 pi i k / M                             -> 1/(pi sqrt N)
P1, P2 (N = M^2)    Frank variants, symmetric phase steps   -> 1/(pi sqrt N)
P3, P4 (any N)      sampled linear FM                       -> 0.48 / sqrt N  (derived below)
Zadoff-Chu          pi u n (n + N mod 2) / N                 P3-like; zero *periodic* sidelobes
m-sequence          maximal-length shift register, +/-1     ~1/sqrt N; periodic sidelobes -1/N
==================  ======================================  ====================================

*Periodic* (circular) autocorrelation matters for continuous-wave radars that
repeat the code without gaps (PMCW, :mod:`radarbench.waveforms.pmcw`): there the
receiver sees a circular shift of the code. Frank, P1, P3, P4 and Zadoff-Chu
codes have **zero** periodic sidelobes ("perfect" sequences; P3 only for even
N, the others for every length); an m-sequence has a flat -1 (i.e.
``-20 log10 N`` dB).

P3/P4 PSL from first principles: the P3 code is ``c[n] = exp(j pi n^2 / N)``, so
``c[n+k] conj(c[n]) = exp(j pi k^2/N) exp(j 2 pi n k / N)`` and the sum over the
``N-k`` overlapping chips is a geometric series:

    |r[k]| = |sin(pi k (N - k) / N) / sin(pi k / N)|.

For ``1 << k << N`` this is ``N |sin(pi k^2/N)| / (pi k)``; maximising over k
(``tan u = 2u`` with ``u = pi k^2 / N``, u = 1.1656) gives
``PSL = 0.8512 / sqrt(pi N) = 0.480 / sqrt(N)`` -- about 3.5 dB worse than Frank.
P4 differs from P3 by a factor ``(-1)^n``, which does not change |r[k]|.

Mismatched filters
------------------
The matched filter maximises SNR, but nothing forces us to use it. A slightly
different, longer receive filter ``h`` can trade a small SNR loss for much lower
sidelobes. The **least-squares mismatched filter** chooses ``h`` (K taps) to make
the filter output ``y = c * h`` as close as possible to an ideal spike
``d = [0 ... 0 1 0 ... 0]``: minimise ``||C h - d||^2`` where ``C`` is the
convolution matrix of the code. Its SNR loss relative to the matched filter is
(Cauchy-Schwarz)

    loss = |h^H c_aligned|^2 / (||h||^2 ||c||^2)  <= 1,

reported by :func:`mismatch_loss_db`. Barker-13 with a 39-tap filter goes from
-22.3 dB to -38.5 dB PSL for 0.20 dB of SNR (52 taps: -48 dB).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .pulsed import barker, frank, p4

__all__ = [
    "barker",
    "frank",
    "p1",
    "p2",
    "p3",
    "p4",
    "zadoff_chu",
    "mps_binary",
    "MPS_PSL",
    "mls",
    "autocorrelation",
    "periodic_autocorrelation",
    "psl_db",
    "isl_db",
    "periodic_psl_db",
    "ls_mismatched_filter",
    "MismatchedFilter",
    "mismatch_loss_db",
]


# --------------------------------------------------------------------------
# polyphase codes
# --------------------------------------------------------------------------


def p1(m: int) -> np.ndarray:
    """P1 polyphase code of length ``m^2`` (Lewis & Kretschmer, 1981).

    Phase of chip (i, k), i, k = 1..m (row-major):
    ``-(pi/m) (m - (2i - 1)) ((i - 1) m + (k - 1))``.

    Why it exists: the Frank code is a staircase approximation of a linear FM
    that starts at the band edge; P1 re-orders the steps so the centre frequency
    is at the carrier (symmetric phase steps). That keeps the same PSL as Frank
    (``-> 1/(pi m)``) but makes the code far more tolerant of receiver band-limiting
    (the large phase jumps sit at the pulse ends, where a filter hurts least).
    """
    if m < 2:
        raise ValueError("m must be >= 2")
    i, k = np.meshgrid(np.arange(1, m + 1), np.arange(1, m + 1), indexing="ij")
    return np.exp(-1j * np.pi / m * (m - (2 * i - 1)) * ((i - 1) * m + (k - 1))).ravel()


def p2(m: int) -> np.ndarray:
    """P2 polyphase code of length ``m^2``, m even (Lewis & Kretschmer, 1981).

    Phase of chip (i, k): ``(pi / (2m)) (m + 1 - 2i) (m + 1 - 2k)``.
    Symmetric (palindromic) phases, Frank-like PSL ``-> 1/(pi m)``, and the same
    band-limiting tolerance as P1. For odd m the code is not palindromic and its
    sidelobes are poor, so odd m is refused.
    """
    if m < 2 or m % 2:
        raise ValueError("P2 needs an even m >= 2")
    i, k = np.meshgrid(np.arange(1, m + 1), np.arange(1, m + 1), indexing="ij")
    return np.exp(1j * np.pi / (2 * m) * (m + 1 - 2 * i) * (m + 1 - 2 * k)).ravel()


def p3(n: int) -> np.ndarray:
    """P3 polyphase code of length n: ``exp(j pi k^2 / n)``, k = 0..n-1 (Lewis & Kretschmer, 1982).

    This is a linear-FM chirp sampled once per chip, starting at the carrier. Like
    an LFM pulse it is Doppler tolerant (a Doppler shift moves the peak instead
    of destroying it). PSL ``-> 0.48 / sqrt(n)`` (see module docstring); zero
    periodic sidelobes for even n (for odd n use P4 or Zadoff-Chu, which are
    perfect at every length).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    k = np.arange(n)
    return np.exp(1j * np.pi * k**2 / n)


def zadoff_chu(n: int, root: int = 1) -> np.ndarray:
    """Zadoff-Chu sequence of length n and root u (Chu, 1972; Frank & Zadoff, 1962).

    ``exp(-j pi u k (k + n mod 2) / n)``, k = 0..n-1, with ``gcd(u, n) = 1``.

    Properties (tested): constant amplitude, **zero periodic autocorrelation** at
    every non-zero lag (CAZAC), a DFT of constant magnitude (its energy is spread
    evenly over the band, like an ideal chirp), and between two roots u1, u2 with
    ``gcd(u1 - u2, n) = 1`` a periodic cross-correlation of constant magnitude
    ``sqrt(n)``. The last property is why different roots can be given to
    different transmitters (code-division MIMO): each leaks only ``1/sqrt(n)``
    into another's matched filter.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if math.gcd(int(root), int(n)) != 1:
        raise ValueError("root must be coprime with n")
    k = np.arange(n)
    return np.exp(-1j * np.pi * root * k * (k + (n % 2)) / n)


# --------------------------------------------------------------------------
# binary codes
# --------------------------------------------------------------------------

# Minimum-peak-sidelobe (MPS) binary codes, lengths 2-68: (proven minimum PSL, hex).
# Hex -> code: write the value as n bits, most significant first; bit 1 -> -1, bit 0 -> +1.
# Source: Leukhin & Potekhin, "Binary sequences with minimum peak sidelobe level up to
# length 68" (arXiv:1212.4930, 2012), extending Coxson & Russo (2005) and Nunn & Coxson
# (2008). Every entry is verified by tests/test_waveforms_v2.py (its PSL is recomputed).
_MPS = {
    2: (1, "0"),
    3: (1, "1"),
    4: (1, "2"),
    5: (1, "02"),
    6: (2, "02"),
    7: (1, "0D"),
    8: (2, "1A"),
    9: (2, "02C"),
    10: (2, "02C"),
    11: (1, "0ED"),
    12: (2, "0A6"),
    13: (1, "00CA"),
    14: (2, "00CA"),
    15: (2, "0329"),
    16: (2, "1DDA"),
    17: (2, "0192B"),
    18: (2, "0168C"),
    19: (2, "0EEDA"),
    20: (2, "04D4E"),
    21: (2, "005D39"),
    22: (3, "013538"),
    23: (3, "084BA3"),
    24: (3, "31FAB6"),
    25: (2, "031FAB6"),
    26: (3, "07015B2"),
    27: (3, "0F1112D"),
    28: (2, "4B7770E"),
    29: (3, "04B7770E"),
    30: (3, "03F6D5CE"),
    31: (3, "07E736D5"),
    32: (3, "01E5AACC"),
    33: (3, "003CB5599"),
    34: (3, "0CC01E5AA"),
    35: (3, "00796AB33"),
    36: (3, "3314A083E"),
    37: (3, "031D5AD93F"),
    38: (3, "003C34AA66"),
    39: (3, "13350BEF3C"),
    40: (3, "2223DC3A5A"),
    41: (3, "038EA520364"),
    42: (3, "04447B874B4"),
    43: (3, "005B2ACCE1C"),
    44: (3, "202E2714B96"),
    45: (3, "02AF0CC6DBF6"),
    46: (3, "03C0CF7B6556"),
    47: (3, "069A7E851988"),
    48: (3, "24AC8847B87C"),
    49: (4, "05E859E984451"),
    50: (4, "038FE23225492"),
    51: (3, "0E3F88C89524B"),
    52: (4, "05FB6D5D9D8E3"),
    53: (4, "00FF66EAE96B1C"),
    54: (4, "043B48A28793B3"),
    55: (4, "1658A2BC0A133B"),
    56: (4, "0C790164F6752A"),
    57: (4, "01B4DE3455B93BF"),
    58: (4, "008D89574E1349E"),
    59: (4, "1CAD63EFF126A2E"),
    60: (4, "119D01522ED3C34"),
    61: (4, "0024BA568EB83731"),
    62: (4, "000C67247C59568B"),
    63: (4, "1B3412F0501539CE"),
    64: (4, "26C9FD5F5A1D798C"),
    65: (4, "04015762C784EC369"),
    66: (4, "03FEF2CCB0B8CAC54"),
    67: (4, "073C2FADC44255264"),
    68: (4, "562B8CA48E0C9027E"),
}

#: Proven minimum peak sidelobe (in units of one chip) of any binary code of each length.
MPS_PSL = {n: p for n, (p, _) in _MPS.items()}


def mps_binary(n: int) -> np.ndarray:
    """A minimum-peak-sidelobe binary (+/-1) code of length n (2 <= n <= 68).

    "Minimum peak sidelobe" means an exhaustive search proved that *no* binary
    code of that length has a lower peak sidelobe; ``MPS_PSL[n]`` gives that
    minimum (1 for the Barker lengths, 2 up to 21 and at 25 and 28, 3 up to 48
    and at 51, 4 up to 68). Use these when you need a binary code longer than
    Barker-13: e.g. 48 chips at PSL 3/48 = -24.1 dB.
    """
    if n not in _MPS:
        raise ValueError(f"MPS table covers lengths 2-68, not {n}")
    v = int(_MPS[n][1], 16)
    bits = [(v >> (n - 1 - i)) & 1 for i in range(n)]
    return np.array([1.0 - 2.0 * b for b in bits])


# Feedback taps of primitive polynomials over GF(2) (Fibonacci LFSR, taps counted from 1).
# Primitivity is verified by the tests (period exactly 2^n - 1).
_MLS_TAPS = {
    2: (2, 1),
    3: (3, 2),
    4: (4, 3),
    5: (5, 3),
    6: (6, 5),
    7: (7, 6),
    8: (8, 6, 5, 4),
    9: (9, 5),
    10: (10, 7),
    11: (11, 9),
    12: (12, 11, 10, 4),
    13: (13, 12, 11, 8),
    14: (14, 13, 12, 2),
    15: (15, 14),
    16: (16, 15, 13, 4),
}


def mls(n_bits: int) -> np.ndarray:
    """Maximal-length sequence (m-sequence) of length ``2^n_bits - 1`` as +/-1.

    Generated by a linear-feedback shift register whose feedback polynomial is
    primitive, so it steps through every non-zero state before repeating
    (Golomb, *Shift Register Sequences*). Its **periodic** autocorrelation is N
    at lag 0 and exactly -1 at every other lag, which is why binary PMCW radars
    use it: after circular correlation the sidelobes sit at ``-20 log10 N``.
    Its aperiodic sidelobes are much higher (~1/sqrt N), so it is a poor choice
    for a single isolated pulse.
    """
    if n_bits not in _MLS_TAPS:
        raise ValueError(f"m-sequences available for n_bits in {sorted(_MLS_TAPS)}")
    taps = _MLS_TAPS[n_bits]
    state = [1] * n_bits
    out = np.empty(2**n_bits - 1)
    for i in range(len(out)):
        out[i] = state[-1]
        fb = 0
        for t in taps:
            fb ^= state[t - 1]
        state = [fb] + state[:-1]
    return 1.0 - 2.0 * out


# --------------------------------------------------------------------------
# sidelobe metrics
# --------------------------------------------------------------------------


def autocorrelation(code) -> np.ndarray:
    """Aperiodic autocorrelation ``r[k] = sum_n c[n+k] conj(c[n])``, k = -(N-1)..N-1 (length 2N-1)."""
    c = np.asarray(code, complex)
    return np.correlate(c, c, mode="full")


def periodic_autocorrelation(code) -> np.ndarray:
    """Periodic (circular) autocorrelation, lags 0..N-1 (via the FFT)."""
    c = np.asarray(code, complex)
    s = np.fft.fft(c)
    return np.fft.ifft(np.abs(s) ** 2)


def psl_db(code) -> float:
    """Peak sidelobe level of the aperiodic autocorrelation, dB relative to the peak."""
    r = np.abs(autocorrelation(code))
    n = len(code)
    return float(20 * np.log10(np.max(np.delete(r, n - 1)) / r[n - 1])) if n > 1 else -np.inf


def isl_db(code) -> float:
    """Integrated sidelobe level: total sidelobe energy / peak energy, dB."""
    r = np.abs(autocorrelation(code)) ** 2
    n = len(code)
    return float(10 * np.log10(np.sum(np.delete(r, n - 1)) / r[n - 1]))


def periodic_psl_db(code) -> float:
    """Peak *periodic* sidelobe, dB (-inf for a perfect sequence, floored at -300 dB)."""
    r = np.abs(periodic_autocorrelation(code))
    return float(20 * np.log10(max(np.max(r[1:]) / r[0], 1e-15)))


# --------------------------------------------------------------------------
# least-squares mismatched filter
# --------------------------------------------------------------------------


def ls_mismatched_filter(code, n_taps: int | None = None, loading: float = 0.0) -> tuple[np.ndarray, int]:
    """Least-squares mismatched receive filter for a code (or any sampled pulse).

    Returns ``(h, offset)``: K filter taps and the index of the tap that lines up
    with the first chip of the code. Apply it as a correlator,
    ``y[n] = sum_j x[n + j - offset] conj(h[j])``, so the output peak stays at the
    echo's true delay (``MismatchedFilter`` and ``Pulsed.range_compress`` do this).

    How: the filter output for the code is the convolution ``y = C g`` with
    ``g = conj(h[::-1])`` (C = (N+K-1) x K convolution matrix of the code). Ask for
    a perfect spike d at the centre of y and solve the normal equations
    ``(C^H C + loading * ||c||^2 I) g = C^H d``. ``loading`` (diagonal loading, a
    small positive number such as 1e-3) limits the SNR loss when the code is
    oversampled or its spectrum has deep nulls; 0 is the pure LS solution. The
    result is scaled so its response to the code peaks at ``||c||^2`` (the matched
    filter's peak), which keeps amplitudes comparable.

    Default ``n_taps = 3 N``: the usual textbook choice; longer filters lower
    sidelobes further with diminishing returns.
    """
    c = np.asarray(code, complex).ravel()
    n = len(c)
    k = int(n_taps or 3 * n)
    if k < n:
        raise ValueError("a mismatched filter needs at least as many taps as the code")
    m = n + k - 1
    cm = np.zeros((m, k), complex)
    for j in range(k):
        cm[j : j + n, j] = c
    d = np.zeros(m, complex)
    centre = (m - 1) // 2
    d[centre] = 1.0
    a = cm.conj().T @ cm + loading * np.vdot(c, c).real * np.eye(k)
    g = np.linalg.solve(a, cm.conj().T @ d)
    h = np.conj(g[::-1])
    # Alignment: correlate the code (padded with K zeros each side) with h; output t is
    # sum_j c[j - (K - t)] conj(h[j]), i.e. the correlator output at lag 0 for offset K - t.
    # The offset is the t of the response peak, so the peak lands at the echo's true delay.
    resp = np.correlate(np.concatenate([np.zeros(k), c, np.zeros(k)]), h, mode="valid")
    offset = int(k - np.argmax(np.abs(resp)))
    peak = np.abs(resp).max()
    h = h * (np.vdot(c, c).real / peak)
    return h, offset


def mismatch_loss_db(code, h, offset: int) -> float:
    """SNR loss of filter ``h`` vs. the matched filter for this code, dB (>= 0).

    Peak signal out = ``|sum_i conj(h[offset + i]) c[i]|``; noise power out =
    ``||h||^2`` per unit input noise. The matched filter achieves ``||c||^2``
    signal and ``||c||^2`` noise, i.e. SNR gain ``||c||^2``; the ratio is the loss.
    """
    c = np.asarray(code, complex).ravel()
    h = np.asarray(h, complex).ravel()
    seg = np.zeros(len(c), complex)
    lo, hi = max(0, -offset), min(len(c), len(h) - offset)
    seg[lo:hi] = h[offset + lo : offset + hi]
    gain = abs(np.vdot(seg, c)) ** 2 / np.vdot(h, h).real
    return float(-10 * np.log10(gain / np.vdot(c, c).real))


@dataclass(frozen=True)
class MismatchedFilter:
    """A receive filter to use instead of the matched filter in ``Pulsed.range_compress``.

    Pass it where a range window goes, e.g.
    ``PipelineSettings(range_window=MismatchedFilter.least_squares(wf.reference()))``.
    ``taps`` are complex filter coefficients and ``offset`` is the tap aligned with
    the start of the pulse (so detections keep their true range).
    """

    taps: tuple
    offset: int
    label: str = "mismatched"
    _arr: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "taps", tuple(complex(t) for t in self.taps))
        object.__setattr__(self, "_arr", np.asarray(self.taps, complex))

    @classmethod
    def least_squares(cls, reference, n_taps: int | None = None, loading: float = 0.0) -> "MismatchedFilter":
        """Design with :func:`ls_mismatched_filter` from a sampled pulse (``Pulsed.reference()``)."""
        h, off = ls_mismatched_filter(reference, n_taps, loading)
        return cls(tuple(h), off, f"ls{len(h)}")

    @property
    def array(self) -> np.ndarray:
        return self._arr

    def gain(self, reference) -> float:
        """Linear SNR gain for a unit-amplitude pulse ``reference``: ``|h^H s|^2 / ||h||^2``."""
        c = np.asarray(reference, complex)
        return float(np.vdot(c, c).real * 10 ** (-mismatch_loss_db(c, self._arr, self.offset) / 10))

    def loss_db(self, reference) -> float:
        """SNR loss relative to the matched filter for ``reference``, dB."""
        return mismatch_loss_db(reference, self._arr, self.offset)

    def __str__(self):  # stable key for pipeline caches
        return f"MismatchedFilter({self.label}, off={self.offset}, sum={complex(np.sum(self._arr)):.12g})"
