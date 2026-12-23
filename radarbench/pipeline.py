"""One call from raw receiver data to detections, for any waveform.

::

    raw (n_rx, n_pulses, n_fast)
      -> [chirp offset removal]         processing.remove_chirp_offset (FMCW, opt-in)
      -> [static clutter removal]       processing.remove_static_clutter
      -> range compression              waveform.range_compress  (FFT / matched filter / none)
      -> Doppler FFT                    processing.doppler_process
      -> non-coherent power over Rx     processing.noncoherent_power
      -> CFAR                           cfar.ca_cfar_2d / cfar.os_cfar_2d
      -> peak grouping + interpolation  detection.local_maxima / extract_detections
      -> azimuth (+ elevation)          angle.estimate_az_el
    = FrameResult (maps + list of Detection)  ->  pointcloud.PointCloud.from_frame

Only the range-compression step differs between pulsed, FMCW and CW radars;
everything else is shared. Each stage is a plain function, so you can call them
yourself or replace one (e.g. your own CFAR) without touching the rest.

Pluggable stages
----------------
Five stages are looked up in :mod:`radarbench.registry`, so you can swap them by
name or pass your own function in :class:`PipelineSettings`:

* ``clutter``          (``"notch"`` default, ``"none"``, ``"mti1"``, ``"mti2"``)
* ``cfar_method``      (``"ca"`` default, ``"os"``, ``"log"``)
* ``angle_method``     (``"bartlett"`` default, ``"mvdr"``, ``"music"``, ``"fft"``, ``"beamscan"``,
  ``"iaa"``, ``"root_music"``, ``"esprit"``, ``"unitary_esprit"``; or ``angle.angle_stage(...)``)
* ``beamform``         (None = off, ``"none"``, ``"whiten"``, ``"project"``: spatial interference
  rejection on the range-Doppler cube before the power map, see :mod:`radarbench.beamforming`)
* ``detection_filter`` (None = keep all, ``"none"``, ``"sidelobes"`` = drop a strong
  target's range/Doppler sidelobes, or your post-filter)

Example: ``PipelineSettings(cfar_method=my_cfar)`` where
``def my_cfar(power, ctx): return power > 30 * power.mean()``.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass, field
from typing import Callable, Union

import numpy as np

from . import registry
from .cfar import CFARResult
from .detection import Detection, angle_std_deg, interpolation_std, local_maxima, parabolic_offset
from .processing import _doppler_bins, chirp_offset_noise, doppler_process, noncoherent_power, remove_chirp_offset
from .waveforms.fmcw import FMCW

StageSpec = Union[str, Callable]


CFAR_LOOKS = ("channels", "measured", "balanced")
"""Values of :attr:`PipelineSettings.cfar_looks`."""


#: Error-bar floors of ``uncertainty_model="extended"`` (docs/validation.md section 13): the frame-to-frame
#: wander of a real object's detection that the per-peak (Cramer-Rao-type) value leaves out. Fitted on the
#: tuning recordings of the TI AWR1843 camera-truth data only (the value that makes the RMS of
#: error / error bar equal 1 there), rounded up to two significant figures.
RANGE_STD_FLOOR = 0.35
VELOCITY_STD_FLOOR = 0.8
ANGLE_STD_FLOOR_DEG = 2.2
UNCERTAINTY_MODELS = ("extended", "crb")
CHIRP_OFFSETS = ("keep", "mean")
"""Values of :attr:`PipelineSettings.chirp_offset`."""


def with_floor(std: float | None, floor: float) -> float | None:
    """``sqrt(std^2 + floor^2)``: an error bar widened by an independent error source (None stays None)."""
    if std is None:
        return None
    return float(math.sqrt(std * std + floor * floor))


@dataclass
class PipelineSettings:
    """Knobs for :class:`RadarPipeline`. Defaults are a sensible starting point.

    The four pluggable stages (``clutter``, ``cfar_method``, ``angle_method``,
    ``detection_filter``) take either a name registered in
    :mod:`radarbench.registry` or a function with the stage's signature.
    """

    range_window: str | None = "default"  # 'default' = the waveform's own (Hann FMCW, rect pulsed)
    doppler_window: str = "hann"
    range_fft_size: int | None = None
    doppler_fft_size: int | None = None
    static_clutter_removal: bool = True  # False is a shortcut for clutter="none"
    cfar_method: StageSpec = "ca"  # 'ca', 'os', 'log', a plugin name, or f(power, ctx)
    cfar_guard: tuple[int, int] = (2, 2)  # (doppler, range) cells each side
    cfar_train: tuple[int, int] = (4, 8)
    pfa: float = 1e-6
    # True = flatten the noise floor across range before CFAR (cfar ``equalise=True``): recommended on
    # real raw data, where filter roll-off, leakage and phase-noise stripes make plain CFAR run hot
    cfar_equalise: bool = False
    os_k_frac: float = 0.75
    # 'bartlett', 'mvdr', 'music', 'fft', 'beamscan', 'iaa', 'root_music', 'esprit', 'unitary_esprit', or f(x, ctx)
    angle_method: StageSpec = "bartlett"
    angle_grid_deg: np.ndarray | None = None
    min_range: float | None = None  # ignore closer detections; None = waveform blind range
    min_abs_velocity: float = 0.0  # ignore |v| below this, m/s
    max_detections: int | None = 64
    channel_calibration: np.ndarray | None = None  # per-channel correction (calibration.estimate_calibration)
    clutter: StageSpec = "notch"  # 'notch', 'none', 'mti1', 'mti2', or f(cube, ctx)
    detection_filter: StageSpec | None = None  # None = keep all detections, or f(dets, ctx)
    beamform: StageSpec | None = None  # None = off; 'none', 'whiten', 'project', or f(rd_cube, ctx)
    # How many independent "looks" the built-in CFARs assume the summed noise has (opt-in, default unchanged):
    # "channels" = one per channel, as always; "measured" = measure each range column's looks from the
    # channels (cfar.effective_looks) and pass them as looks=; "balanced" = first give every channel the
    # same noise level in the columns with too few looks (cfar.balance_channels), then measure again. The
    # stable CFAR scope (docs/maturity.md) is "balanced" with cfar_equalise=True and neighbours 0.
    cfar_looks: str = "channels"
    cfar_balance_neighbours: int = 0  # "balanced" only: also balance this many columns each side (2 = Hann)
    cfar_signal_gate: float | None = None  # "measured"/"balanced": keep K where no channel dominates (e.g. 0.5)
    # Per-detection error bars (range_std, velocity_std, angle_std_deg); docs/validation.md section 13.
    # "extended" (default since 17 Dec 2026): the per-peak value plus, in quadrature, a floor for the wander
    # of a real object's echo (several scatterers, body parts, centroid jumps). "crb": the per-peak value
    # alone (the old default: right for a single point reflector, tens to hundreds of times too small on people).
    # An error bar the chain cannot estimate stays None under either model (no floor): the tracker then uses its
    # own range_std / velocity_std (docs/validation.md section 13, "Failures, honestly").
    uncertainty_model: str = "extended"
    range_std_floor: float = RANGE_STD_FLOOR  # m, used by "extended"
    velocity_std_floor: float = VELOCITY_STD_FLOOR  # m/s, used by "extended"
    angle_std_floor_deg: float = ANGLE_STD_FLOOR_DEG  # degrees, used by "extended"
    # FMCW only (opt-in), against false points at 0 m: "mean" subtracts each chirp's mean before the range FFT, which
    # removes the receivers' offset and slow noise, keeps the noise level and the range of close echoes right (Hann
    # window), and reports nothing from bins closer than half a range resolution cell unless min_range says
    # otherwise. "keep" = the samples as recorded. Known costs (docs/validation.md section 16):
    #  * ghosts: an echo of ordinary strength (about 40 dB SNR and up) that does not turn a whole number of times per
    #    chirp has a mean of its own; subtracting it can add a false point in the LAST range bin at the echo's speed;
    #  * points tracked one by one, without grouping: the median radial velocity error grew from -0.08 to -0.13 and
    #    from -0.07 to -0.12 m/s on the two recordings checked. Tracks from grouped points did not change.
    chirp_offset: str = "keep"

    @property
    def clutter_stage(self) -> StageSpec:
        """The clutter stage actually used (``static_clutter_removal=False`` turns the
        default ``"notch"`` into ``"none"``; any other explicit choice wins)."""
        if not self.static_clutter_removal and isinstance(self.clutter, str) and self.clutter == "notch":
            return "none"
        return self.clutter


@dataclass
class FrameResult:
    """Everything produced for one dwell.

    ``threshold`` is NaN everywhere when a CFAR stage returned only a mask
    (it did not say what threshold it used).
    """

    rd_cube: np.ndarray  # complex (n_rx, n_doppler, n_range)
    power: np.ndarray  # (n_doppler, n_range)
    threshold: np.ndarray
    noise: np.ndarray
    mask: np.ndarray  # final detection cells after grouping
    detections: list[Detection]
    range_axis: np.ndarray
    velocity_axis: np.ndarray
    extras: dict = field(default_factory=dict)


_CORR_CACHE: dict = {}


def noise_correlation(wf, settings, range_window, max_lag: int = 32, invalid_rows=None):
    """Power correlation of noise between nearby cells of the power map, by bin lag.

    Returns ``(rho_doppler, rho_range)``: ``rho[l]`` = correlation of the noise
    power in two cells l bins apart (``rho[0] = 1``).

    Why: windows (Hann ...) and matched filters smear each noise sample over
    neighbouring bins, so nearby cells are not independent. CFAR thresholds
    assume they are; :func:`radarbench.cfar.effective_cells` turns these numbers
    into the equivalent number of independent training cells.

    How (first principles, works for any waveform): push one dwell of pure
    receiver noise (fixed seed) through this radar's own range compression and
    Doppler FFT, measure the complex correlation r(l) between cells l bins apart,
    averaged over the whole map and all channels, and square its magnitude (for
    complex Gaussian noise the power correlation is |r|^2). The small positive
    bias of a squared estimate (about 1 / number of cell pairs) is subtracted.
    The clutter stage is left out (a plugin could be stateful); bins the waveform
    marks invalid are left out of the average.
    """
    from .simulate import simulate_frame

    key = (
        repr(wf),
        str(range_window),
        str(settings.doppler_window),
        settings.range_fft_size,
        settings.doppler_fft_size,
        max_lag,
    )
    if key in _CORR_CACHE:
        return _CORR_CACHE[key]
    raw = simulate_frame(wf, [], rng=np.random.default_rng(20261213))
    if hasattr(wf, "to_virtual"):
        raw = wf.to_virtual(raw)
    rc = wf.range_compress(raw, range_window, settings.range_fft_size)
    rd = doppler_process(rc, settings.doppler_window, settings.doppler_fft_size or wf.n_pulses)
    n_d, n_r = rd.shape[1], rd.shape[2]
    ok = np.ones(n_d, bool) if invalid_rows is None else ~np.asarray(invalid_rows, bool)

    def corr_doppler(lag):
        pair = ok & np.roll(ok, -lag)
        if lag >= n_d or not pair.any():
            return 0.0
        a, b = rd[:, pair, :], np.roll(rd, -lag, axis=1)[:, pair, :]
        r = np.vdot(b.ravel(), a.ravel()) / np.sqrt(
            np.vdot(a.ravel(), a.ravel()).real * np.vdot(b.ravel(), b.ravel()).real
        )
        return max(0.0, abs(r) ** 2 - 1.0 / a.size)

    def corr_range(lag):
        if lag >= n_r:
            return 0.0
        a, b = rd[:, ok, : n_r - lag], rd[:, ok, lag:]
        r = np.vdot(b.ravel(), a.ravel()) / np.sqrt(
            np.vdot(a.ravel(), a.ravel()).real * np.vdot(b.ravel(), b.ravel()).real
        )
        return max(0.0, abs(r) ** 2 - 1.0 / a.size)

    rho_d = np.array([1.0] + [corr_doppler(l) for l in range(1, max_lag + 1)])
    rho_r = np.array([1.0] + [corr_range(l) for l in range(1, max_lag + 1)])
    _CORR_CACHE[key] = (rho_d, rho_r)
    return rho_d, rho_r


_OS_EFF_CACHE: dict = {}


def os_train_efficiency(wf, settings, range_window, guard, train, invalid_rows=None, min_cells: int = 40000) -> float:
    """N_eff / N for the built-in OS-CFAR, calibrated on this radar's own processed noise.

    Why OS needs its own number: :func:`radarbench.cfar.effective_cells` matches the
    *variance* of an average, which is right for CA-CFAR. An ordered statistic
    (the k-th smallest training cell) reacts to correlation differently, and the
    variance-matched N_eff over-corrects it (measured Pfa ~0.4x design for the
    16-cell CW ring with a Hann window).

    How: push dwells of pure noise (fixed seed) through range compression and the
    Doppler FFT, compute the OS noise estimate s of many cells whose whole ring is
    valid, and find the alpha that gives the requested Pfa *on that sample*:
    mean_i Q(K, alpha s_i) = pfa (the cell under test is independent of its ring
    because the guard cells are wider than the window's correlation). Then pick the
    N_eff whose independent-cell OS formula gives that same alpha, so cells with a
    reduced ring (notch exclusion) can still be scaled consistently.
    """
    from .cfar import _alpha_os_eff, _gamma_q, _solve_decreasing, ring_offsets
    from .simulate import simulate_frame

    s = settings
    key = (
        repr(wf),
        str(range_window),
        str(s.doppler_window),
        s.range_fft_size,
        s.doppler_fft_size,
        tuple(guard),
        tuple(train),
        float(s.pfa),
        float(s.os_k_frac),
        None if invalid_rows is None else np.flatnonzero(invalid_rows).tobytes(),
    )
    if key in _OS_EFF_CACHE:
        return _OS_EFF_CACHE[key]
    K = wf.n_rx
    off = ring_offsets(guard, train)
    n = len(off)
    k = max(1, min(n, int(round(s.os_k_frac * n))))
    od, orr = guard[0] + train[0], guard[1] + train[1]
    rng = np.random.default_rng(20261214)
    samples = []
    for _ in range(40):
        raw = simulate_frame(wf, [], rng=rng)
        if hasattr(wf, "to_virtual"):
            raw = wf.to_virtual(raw)
        rd = doppler_process(
            wf.range_compress(raw, range_window, s.range_fft_size), s.doppler_window, s.doppler_fft_size or wf.n_pulses
        )
        p = noncoherent_power(rd)
        n_d, n_r = p.shape
        ok = np.ones(n_d, bool) if invalid_rows is None else ~np.asarray(invalid_rows, bool)
        # Normalise each range column so noise power per cell has mean K (Gamma(K) in the
        # formulas). Per column, because a pulsed radar's receiver is blanked while it
        # transmits (zero columns) and filter edges can change the noise level with range.
        col = p[ok].mean(axis=0)
        live = col > 0.5 * np.median(col[col > 0]) if np.any(col > 0) else np.zeros(n_r, bool)
        p = p / np.where(live, col, 1.0)[None, :] * K
        ring_ok = ok.copy()
        for dd in range(-od, od + 1):
            ring_ok &= np.roll(ok, -dd)
        rows = np.flatnonzero(ring_ok)
        col_ok = live.copy()
        for dr in range(-orr, orr + 1):
            col_ok &= np.roll(live, -dr)
        col_ok[:orr] = False
        if orr:
            col_ok[n_r - orr :] = False
        cols = np.flatnonzero(col_ok)
        if rows.size == 0 or cols.size == 0:
            break
        cd, cr = np.meshgrid(rows, cols, indexing="ij")
        cd, cr = cd.ravel(), cr.ravel()
        if cd.size > min_cells:
            pick = rng.choice(cd.size, min_cells, replace=False)
            cd, cr = cd[pick], cr[pick]
        vals = p[(cd[:, None] + off[None, :, 0]) % n_d, cr[:, None] + off[None, :, 1]]
        samples.append(np.partition(vals, k - 1, axis=1)[:, k - 1])
        if sum(x.size for x in samples) >= min_cells:
            break
    if not samples:
        _OS_EFF_CACHE[key] = 1.0
        return 1.0
    est = np.concatenate(samples)
    a_emp = _solve_decreasing(lambda a: float(np.mean(_gamma_q(K, a * est))), s.pfa)
    lo, hi = 1.0 / n, 1.0
    if a_emp <= _alpha_os_eff(n, k, s.pfa, K, 1.0):
        eff = 1.0
    else:
        for _ in range(14):  # alpha falls as eff rises: bisection to ~1e-4
            mid = 0.5 * (lo + hi)
            if _alpha_os_eff(n, k, s.pfa, K, mid) > a_emp:
                lo = mid
            else:
                hi = mid
        eff = 0.5 * (lo + hi)
    _OS_EFF_CACHE[key] = eff
    return eff


@functools.lru_cache(maxsize=64)
def _gamma_median(k: int) -> float:
    """Median of Gamma(k, 1) (mean k), by bisection on its survival function.

    Cached: it depends only on k, and noise_floor asks for it on every frame (80
    bisection steps each time otherwise)."""
    from .cfar import _gamma_q

    lo, hi = 0.0, k + 10.0 * math.sqrt(k) + 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(_gamma_q(k, mid)) > 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def noise_floor(power: np.ndarray, n_integrated: int = 1, exclude_rows=None) -> np.ndarray:
    """Mean noise power per range column, robust to strong targets (shape ``(n_range,)``).

    Why not the CFAR's own estimate: CFAR averages a small ring around the cell, and
    a strong target's window sidelobes (Hann: -31 dB at 1.5 bins, falling slowly)
    land in that ring, so "SNR" against it saturates near alpha (~20 dB) however
    strong the target is. Here each range column is summarised by the *median* over
    all Doppler bins (excluding notch / invalid rows): a target fills only a few
    Doppler bins, so the median sees almost pure noise. For Gamma(K) noise (K summed
    channels) the median is a fixed fraction of the mean, so mean = median * K /
    median(Gamma(K, 1)).
    """
    p = np.asarray(power, dtype=float)
    rows = np.ones(p.shape[0], bool) if exclude_rows is None else ~np.asarray(exclude_rows, bool)
    if rows.sum() < 3:
        rows = np.ones(p.shape[0], bool)
    k = max(1, int(n_integrated))
    return np.median(p[rows], axis=0) * k / _gamma_median(k)


def _noise_from_mask(power: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Noise estimate for a CFAR stage that returned only a mask: per range column,
    the mean power of the cells it did *not* flag (used for the reported SNR)."""
    keep = ~mask
    cnt = keep.sum(axis=0)
    col = np.where(cnt > 0, (power * keep).sum(axis=0) / np.maximum(cnt, 1), power.mean(axis=0))
    return np.broadcast_to(np.maximum(col, 1e-30), power.shape).copy()


class RadarPipeline:
    """Process raw dwells from one radar (any :class:`~radarbench.waveforms.Waveform`)."""

    def __init__(self, waveform, settings: PipelineSettings | None = None):
        self.wf = waveform
        self.settings = settings or PipelineSettings()
        s = self.settings
        if s.uncertainty_model not in UNCERTAINTY_MODELS:
            raise ValueError(f"uncertainty_model must be one of {UNCERTAINTY_MODELS}, got {s.uncertainty_model!r}")
        if s.chirp_offset not in CHIRP_OFFSETS:
            raise ValueError(f"chirp_offset must be one of {CHIRP_OFFSETS}, got {s.chirp_offset!r}")
        if s.chirp_offset != "keep" and not isinstance(getattr(waveform, "base", waveform), FMCW):
            raise ValueError(
                f"chirp_offset={s.chirp_offset!r} needs an FMCW waveform (only there is a constant "
                f"offset '0 m'), got {type(waveform).__name__}"
            )
        self.range_window = waveform.default_range_window if s.range_window == "default" else s.range_window
        self.range_axis = waveform.range_axis(s.range_fft_size)
        if s.chirp_offset != "keep":
            self._prepare_chirp_offset()
        self.velocity_axis = waveform.velocity_axis(s.doppler_fft_size)
        # Look the stages up once (a hot-reloaded plugin takes effect in the next pipeline).
        self.clutter_fn = registry.resolve("clutter", s.clutter_stage)
        self.cfar_fn = registry.resolve("cfar", s.cfar_method)
        self.angle_fn = registry.resolve("angle", s.angle_method)
        self.filter_fn = None if s.detection_filter is None else registry.resolve("detections", s.detection_filter)
        self.beamform_fn = None if s.beamform is None else registry.resolve("beamform", s.beamform)
        # Doppler rows emptied by clutter removal: keep them out of CFAR training.
        self._notch = registry.notch_bins_for(self.clutter_fn, waveform, s, len(self.velocity_axis))
        # Doppler bins the waveform itself leaves empty (real-ADC CW): neither training
        # cells nor places a detection may come from.
        self._invalid = self._invalid_bins(waveform, s, len(self.velocity_axis))
        self._eff_cache: dict = {}
        self._rho_d = None
        self.frame_index = 0
        if s.cfar_looks not in CFAR_LOOKS:
            raise ValueError(f"cfar_looks must be one of {CFAR_LOOKS}, not {s.cfar_looks!r}")
        if int(s.cfar_balance_neighbours) < 0:
            raise ValueError("cfar_balance_neighbours must be 0 or more")
        if s.cfar_signal_gate is not None and not 0 < float(s.cfar_signal_gate) <= 1:
            raise ValueError("cfar_signal_gate must be None or in (0, 1]")

    def _prepare_chirp_offset(self) -> None:
        """What ``chirp_offset="mean"`` does to the noise and to echoes near 0 m, worked out once.

        Noise: the removal leaves less noise in range bins 0, 1 and the last (:func:`processing.chirp_offset_noise`).
        CFAR would take those quiet cells for the noise level around them and raise too many alarms in bins 2 to
        11, so each bin is scaled back to the common level (signal and noise alike: the SNR is unchanged).

        Echoes: a tone that makes only one or two turns per chirp has a small mean of its own, which goes with the
        offset. That bends its peak, so the usual three-point interpolation reads up to 0.2 bins wrong. The
        distortion is known exactly: :meth:`_range_near_zero` compares with tones put through the same steps.
        """
        wf, s = self.wf, self.settings
        chirp = getattr(wf, "base", wf)
        n = chirp.n_samples
        n_fft = int(s.range_fft_size or n)
        cell = n_fft / n  # FFT bins per range resolution cell
        if int(5 * cell) >= len(self.range_axis):
            raise ValueError(
                f"chirp_offset={s.chirp_offset!r}: too few samples per chirp ({n}). It compares echoes near "
                "0 m over 5 range bins, which takes about 6 I/Q or 12 real samples; use chirp_offset='keep'"
            )
        left = chirp_offset_noise(self.range_window, n, n_fft)[: len(self.range_axis)]
        self._offset_gain = np.where(left > 0.05, 1 / np.sqrt(np.maximum(left, 0.05)), 1.0)
        pos = np.arange(0.1, 4.0, 0.02)  # candidate ranges, in resolution cells
        bins = np.arange(-int(2 * cell) if chirp.complex_adc else 0, int(5 * cell) + 1)
        tones = np.exp(2j * np.pi * pos[:, None] * np.arange(n) / n)
        if not chirp.complex_adc:
            tones = np.stack([tones.real, tones.imag])  # a real tone's phase matters: keep both quadratures
        # the plain FMCW range FFT: a subclass's own may expect one row per chirp of a whole frame
        g = FMCW.range_compress(chirp, remove_chirp_offset(tones), self.range_window, s.range_fft_size)
        g = (g * self._offset_gain)[..., bins]
        self._near_zero = {
            "last": int(2.5 * cell) if n >= 16 else -1,
            "bins": bins,
            "cell": cell,
            "pos": pos,
            "tones": g if chirp.complex_adc else None,
        }
        if not chirp.complex_adc:  # orthonormal pair per candidate
            self._near_zero["pairs"] = np.linalg.qr(np.transpose(g, (1, 2, 0)))[0]

    def _range_near_zero(self, x) -> float:
        """Least-squares range (in FFT bins) of one echo close to 0 m; ``x``: channels x range bins.

        Each candidate tone is scaled freely on every channel; the best one explains the most energy."""
        z = self._near_zero
        y = x[:, z["bins"]]
        if z["tones"] is not None:
            score = np.sum(np.abs(np.conj(z["tones"]) @ y.T) ** 2, 1) / np.sum(np.abs(z["tones"]) ** 2, 1)
        else:
            score = np.sum(np.abs(np.einsum("pbq,cb->pcq", np.conj(z["pairs"]), y)) ** 2, axis=(1, 2))
        j = int(np.argmax(score))
        step = parabolic_offset(*score[j - 1 : j + 2]) if 0 < j < len(score) - 1 else 0.0
        return float(z["pos"][j] + step * (z["pos"][1] - z["pos"][0])) * z["cell"]

    @staticmethod
    def _invalid_bins(wf, s, n_doppler):
        fn = getattr(wf, "invalid_doppler_bins", None)
        nb = None if fn is None else fn(n_doppler, s.doppler_window)
        if nb is None:
            return None
        nb = np.asarray(nb, dtype=bool)
        if nb.shape != (n_doppler,):
            raise ValueError(
                f"{type(wf).__name__}.invalid_doppler_bins returned shape {nb.shape}, expected ({n_doppler},)"
            )
        return nb if nb.any() else None

    def _context(self) -> registry.StageContext:
        s = self.settings
        return registry.StageContext(
            self.wf,
            s,
            self.range_axis,
            self.velocity_axis,
            self.wf.n_rx,
            self._notch,
            None,
            self.frame_index,
            tuple(s.cfar_guard),
            tuple(s.cfar_train),
            invalid_bins=self._invalid,
        )

    def process(self, raw: np.ndarray) -> FrameResult:
        wf, s = self.wf, self.settings
        raw = np.asarray(raw)
        if raw.ndim == 2:
            raw = raw[None]
        if raw.shape != wf.raw_shape:
            raise ValueError(f"raw shape {raw.shape} != (n_rx, n_pulses, n_fast) {wf.raw_shape}")

        if hasattr(wf, "to_virtual"):  # TDM-MIMO: regroup chirps into virtual channels
            raw = wf.to_virtual(raw)
        if s.chirp_offset != "keep":
            raw = remove_chirp_offset(raw)
        ctx = self._context()

        # ---- clutter stage (slow-time filtering of the raw cube) ----
        x = np.asarray(self.clutter_fn(raw, ctx))
        if (
            x.ndim != 3
            or x.shape[0] != raw.shape[0]
            or x.shape[2] != raw.shape[2]
            or not 1 <= x.shape[1] <= raw.shape[1]
        ):
            raise ValueError(
                f"clutter stage {registry.stage_name(s.clutter_stage)!r} returned shape {x.shape}; it must keep "
                f"n_rx={raw.shape[0]} and n_fast={raw.shape[2]} and have 1..{raw.shape[1]} pulses"
            )

        self._n_slow = x.shape[1]  # pulses left after the clutter stage (MTI drops some)
        # ---- range compression + Doppler FFT ----
        rc = wf.range_compress(x, self.range_window, s.range_fft_size)
        if s.chirp_offset != "keep":
            rc = rc * self._offset_gain
        # If the clutter stage dropped pulses (MTI), zero-pad the Doppler FFT back to
        # the original length so the bins still match ``velocity_axis``.
        rd = doppler_process(rc, s.doppler_window, s.doppler_fft_size or wf.n_pulses)
        rd_slots = rd  # before MIMO compensation: one scaled tone per channel (used by the notch refinement)
        if hasattr(wf, "compensate_doppler"):
            rd = wf.compensate_doppler(rd, self.velocity_axis)
        if s.channel_calibration is not None:
            rd = rd * np.asarray(s.channel_calibration)[:, None, None]
        excl_rows = None
        for rows in (self._notch, self._invalid):
            if rows is not None:
                excl_rows = rows if excl_rows is None else (excl_rows | rows)
        if excl_rows is not None:
            ctx.exclude = np.repeat(excl_rows[:, None], rd.shape[2], axis=1)
        ctx.rd_cube = rd

        # ---- beamform stage (optional): spatial interference rejection before detection ----
        rd_det = rd
        if self.beamform_fn is not None:
            out = self.beamform_fn(rd, ctx)
            rd_det = np.asarray(getattr(out, "cube", out))
            if rd_det.ndim != 3 or rd_det.shape[1:] != rd.shape[1:] or rd_det.shape[0] < 1:
                raise ValueError(
                    f"beamform stage {registry.stage_name(s.beamform)!r} returned a cube of shape "
                    f"{rd_det.shape}; expected (n_out, {rd.shape[1]}, {rd.shape[2]})"
                )
            ctx.beamform = out
            ctx.n_integrated = rd_det.shape[0]
        power = noncoherent_power(rd_det)
        if s.cfar_looks != "channels" and rd_det.shape[0] >= 2 and power.shape[1] > 1:
            power, ctx.looks = self._measured_looks(rd_det, power, ctx)

        # ---- CFAR stage ----
        if power.shape[1] == 1:  # no range axis (CW): CFAR runs along Doppler only
            ctx.guard, ctx.train = (ctx.guard[0], 0), (max(ctx.train[0], 8), 0)
        ctx.train_efficiency = self._train_efficiency(ctx.guard, ctx.train)
        res = self._run_cfar(power, ctx)

        mask = res.mask.copy()
        min_range = wf.min_range if s.min_range is None else s.min_range
        if s.min_range is None and s.chirp_offset != "keep":  # what is left in bin 0 is residue: no echo peaks there
            min_range = max(min_range, 0.5 * wf.range_resolution)
        if min_range > 0 and wf.measures_range:
            mask[:, self.range_axis < min_range] = False
        if s.min_abs_velocity > 0:
            mask[np.abs(self.velocity_axis) < s.min_abs_velocity, :] = False
        if self._invalid is not None:  # no echo can be there: anything found is round-off noise
            mask[self._invalid, :] = False
        # which bin holds a peak is a question about the echo: undo the noise scaling of the bins beside 0 m for it
        mask = local_maxima(power if s.chirp_offset == "keep" else power / self._offset_gain**2, mask)

        # ---- angle stage (inside detection extraction) + detection filter ----
        dets = self._extract(rd, power, mask, res.noise, ctx)
        rd_ref = rd_slots
        if self.beamform_fn is not None:
            # The notch refinement fits each channel separately, so it holds for any linear
            # mix of channels: give it the same channels the power map was made from.
            t = getattr(ctx.beamform, "transform", None)
            if t is None or hasattr(wf, "compensate_doppler"):
                rd_ref = None  # not linear, or MIMO (its Doppler compensation does not commute with T)
            else:
                cal = s.channel_calibration
                base = rd_slots if cal is None else rd_slots * np.asarray(cal)[:, None, None]
                rd_ref = np.tensordot(np.asarray(t), base, axes=([1], [0]))
        if rd_ref is not None:
            dets, refined = self._refine_near_notch(dets, rd_ref, power, ctx)
        else:
            refined = []
        if self.filter_fn is not None:
            out = self.filter_fn(dets, ctx)
            if out is None or isinstance(out, (str, bytes)) or not hasattr(out, "__iter__"):
                raise ValueError(
                    f"detection_filter {registry.stage_name(s.detection_filter)!r} returned {type(out).__name__}; "
                    "it must return a list of Detection objects (did you forget `return`?)"
                )
            dets = list(out)
            if not all(isinstance(d, Detection) for d in dets):
                raise ValueError(
                    f"detection_filter {registry.stage_name(s.detection_filter)!r} must return Detection objects only"
                )
        self.frame_index += 1
        return FrameResult(
            rd,
            power,
            res.threshold,
            res.noise,
            mask,
            dets,
            self.range_axis,
            self.velocity_axis,
            {
                "cfar_alpha": res.alpha,
                "cfar_n_train": res.n_train,
                "notch_bins": self._notch,
                "invalid_bins": self._invalid,
                "notch_refined": refined,
                "beamform": ctx.beamform,
            },
        )

    def _measured_looks(self, cube, power, ctx):
        """``(power, looks)`` for ``cfar_looks="measured"`` / ``"balanced"`` (see :class:`PipelineSettings`).

        Why: the CFAR threshold assumes the summed noise of K channels is Gamma(K). Where one channel
        carries extra noise the sum behaves like fewer looks and a CFAR set for K runs hot there.
        ``cfar.effective_looks`` measures the looks per range column; ``balance_channels`` first evens
        out the channels' noise in the flagged columns (the configuration scored in docs/validation.md,
        section 8). The angle stage still sees the un-balanced channels. Both measurements leave out the
        rows in ``ctx.exclude``: the clutter notch and also the Doppler rows the waveform marks invalid
        (``invalid_doppler_bins``), which hold no real noise.
        """
        from .cfar import balance_channels, effective_looks

        s, k = self.settings, int(ctx.n_integrated)
        if self._rho_d is None:  # Doppler bins' power correlation (one window, so measured once)
            self._rho_d = noise_correlation(self.wf, s, self.range_window, 8, self._invalid)[0]
        rho = self._rho_d
        gate = None if s.cfar_signal_gate is None else float(s.cfar_signal_gate)
        looks = effective_looks(cube, ctx.exclude, k, rho_doppler=rho, signal_gate=gate)
        if s.cfar_looks == "balanced" and np.any(looks < k):
            cube = balance_channels(cube, looks[0] < k, ctx.exclude, neighbours=int(s.cfar_balance_neighbours))
            power = noncoherent_power(cube)
            looks = effective_looks(cube, ctx.exclude, k, rho_doppler=rho, signal_gate=gate)
        return power, looks

    def _train_efficiency(self, guard, train) -> float:
        """N_eff / N of this ring for this radar's bin-to-bin noise correlation (cached).

        The built-in OS-CFAR gets its own Pfa-matched value
        (:func:`os_train_efficiency`); every other CFAR (CA and plugins) the
        variance-matched one (:func:`radarbench.cfar.effective_cells`).
        """
        key = (tuple(guard), tuple(train))
        if self._eff_cache.get("key") != key:
            from .cfar import effective_cells, ring_offsets

            if self.cfar_fn is registry._BUILTINS["cfar"]["os"].func:
                eff = os_train_efficiency(self.wf, self.settings, self.range_window, guard, train, self._invalid)
            else:
                lag = 2 * max(guard[0] + train[0], guard[1] + train[1]) + 1
                rho_d, rho_r = noise_correlation(self.wf, self.settings, self.range_window, lag, self._invalid)
                off = ring_offsets(guard, train)
                eff = effective_cells(off, rho_d, rho_r) / len(off)
            self._eff_cache = {"key": key, "eff": eff}
        return self._eff_cache["eff"]

    def _notch_model_sign(self) -> float:
        """+1 or -1: which way a slow-time tone exp(+-j 4 pi v m T / lambda) must turn
        to land at velocity v on ``velocity_axis`` (fixed by the library's phase
        convention; measured once instead of hard-coded)."""
        if not hasattr(self, "_tone_sign"):
            wf, va = self.wf, self.velocity_axis
            v0 = 0.3 * float(np.max(va))
            m = np.arange(wf.n_pulses)
            spec = doppler_process(
                np.exp(1j * 4 * np.pi * v0 * m * wf.pri / wf.wavelength)[None, :, None], "rect", len(va)
            )
            self._tone_sign = 1.0 if abs(va[int(np.argmax(np.abs(spec[0, :, 0])))] - v0) < abs(v0) else -1.0
        return self._tone_sign

    def _notch_noise_model(self, M: int, n_fft: int, ctx):
        """``(h_notch, cell_gain)`` for :meth:`_refine_near_notch`, computed once per pipeline.

        Row m of ``h_notch`` is what a unit impulse on pulse m becomes in the Doppler bins after
        the notch, the Doppler window and the FFT; ``cell_gain`` is the noise power per cell over
        the per-pulse noise power (no notch). Both depend only on the pulse count, the FFT size and
        the Doppler window, not on the data, so they are kept instead of being rebuilt every frame
        (two FFTs of an M x M identity matrix).
        """
        win = self.settings.doppler_window
        key = (M, n_fft, win if isinstance(win, str) else np.asarray(win).tobytes())
        cache = self.__dict__.get("_notch_noise_cache")
        if cache is None or cache[0] != key:
            eye = np.eye(M, dtype=complex)[:, :, None]
            h_notch = doppler_process(np.asarray(self.clutter_fn(eye, ctx)), win, n_fft)[:, :, 0]
            h_plain = doppler_process(eye, win, n_fft)[:, :, 0]
            cell_gain = float(np.sum(np.abs(h_plain[:, 0]) ** 2))  # noise power per cell / per-pulse noise power
            cache = self._notch_noise_cache = (key, h_notch, cell_gain)
        return cache[1], cache[2]

    def _refine_near_notch(self, dets, rd, power, ctx):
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

        Applied only with the built-in ``notch`` stage and I/Q (complex) data, to
        detections within 3 velocity resolutions of zero. Assumes one target per
        range cell near zero velocity. Returns (detections, list of refined indices).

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
        wf, va = self.wf, self.velocity_axis
        if (
            not dets
            or self.clutter_fn is not registry._BUILTINS["clutter"]["notch"].func
            or not getattr(wf, "complex_adc", True)
            or len(va) < 8
        ):
            return dets, []
        vres = wf.velocity_resolution
        near = [i for i, d in enumerate(dets) if abs(d.velocity) < 3 * vres]
        if not near:
            return dets, []
        n_fft, M = len(va), wf.n_pulses
        dv = abs(va[1] - va[0])
        half = int(math.ceil(2 * vres / dv))
        m = np.arange(M)
        sgn = self._notch_model_sign()
        # Noise model for the uncertainty: white receiver noise per pulse, pushed through the
        # same notch, Doppler window and FFT as the data. Row m of H is what a unit impulse on
        # pulse m becomes in the Doppler bins, so the noise covariance across bins is
        # sigma_pulse^2 * H^T conj(H). The window (and the notch) make neighbouring bins
        # correlated; treating them as independent overstates the error by ~15-20 %.
        h_notch, cell_gain = self._notch_noise_model(M, n_fft, ctx)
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
                np.asarray(self.clutter_fn(tones[:, :, None], ctx)), bins, self.settings.doppler_window, n_fft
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
            if self.settings.uncertainty_model == "extended":
                std = with_floor(std, self.settings.velocity_std_floor)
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

    def _measurement_std(self, snr_db, v_off, r_off, az, dv, dr, ctx):
        """Per-detection 1-sigma errors (velocity m/s, range m, azimuth deg).

        Velocity and range: :func:`radarbench.detection.interpolation_std` for this
        window, FFT size and sub-bin offset at the detection's SNR (times the number
        of channels summed). An FMCW chirp (or the base chirp of a TDM-MIMO waveform)
        uses the pipeline's range window and the chirp's sample count. For radars whose range comes from a matched
        filter rather than a windowed FFT, the range main lobe is modelled as an unwindowed (rect) one of the
        waveform's resolution. Azimuth: the array's Cramer-Rao bound (:func:`radarbench.detection.angle_std_deg`).

        These per-peak values say how precisely *one point-like peak* is located. With
        ``uncertainty_model="extended"`` (the default) each is widened by a floor,
        ``sqrt(std^2 + floor^2)``, for what they leave out on a real object: its echo is the
        sum of several scatterers (a torso, arms and legs; a car's front, wheels and rear), the
        strongest of which changes from frame to frame, so the detection wanders by tenths of a
        metre and of a m/s whatever the SNR (docs/validation.md section 13).
        """
        wf, s = self.wf, self.settings
        snr = 10 ** (snr_db / 10)
        k = max(1, int(ctx.n_integrated))
        n_slow = getattr(self, "_n_slow", wf.n_pulses)
        v_std = r_std = None
        if dv and np.isfinite(snr):
            sb = interpolation_std(
                s.doppler_window, n_slow, len(self.velocity_axis) * n_slow / wf.n_pulses, v_off, k * snr
            )
            v_std = float(sb * abs(dv)) if np.isfinite(sb) else None
        if wf.measures_range and dr and np.isfinite(snr):
            q = wf.range_resolution / abs(dr)  # range bins per resolution cell (zero-padding factor)
            chirp = getattr(wf, "base", wf)  # TDM-MIMO: the range FFT is the base chirp's
            if hasattr(chirp, "slope"):
                n = len(chirp.fast_time())
                sb = interpolation_std(self.range_window, n, q * n, r_off, k * snr)
            else:
                sb = interpolation_std("rect", 64, q * 64, r_off, k * snr)
            r_std = float(sb * abs(dr)) if np.isfinite(sb) else None
        a_std = angle_std_deg(wf, snr, az) if wf.n_rx > 1 else None
        if s.uncertainty_model == "extended":
            v_std = with_floor(v_std, s.velocity_std_floor)
            r_std = with_floor(r_std, s.range_std_floor)
            a_std = with_floor(a_std, s.angle_std_floor_deg)
        return v_std, r_std, a_std

    def _run_cfar(self, power, ctx) -> CFARResult:
        name = registry.stage_name(self.settings.cfar_method)
        out = self.cfar_fn(power, ctx)
        if isinstance(out, CFARResult):
            if np.shape(out.mask) != power.shape:
                raise ValueError(
                    f"cfar stage {name!r} returned a mask of shape {np.shape(out.mask)}, "
                    f"expected the power map's shape {power.shape}"
                )
            thr = np.broadcast_to(np.asarray(out.threshold, dtype=float), power.shape)
            noise = out.noise
            noise = (
                _noise_from_mask(power, np.asarray(out.mask, bool))
                if noise is None
                else np.broadcast_to(np.asarray(noise, dtype=float), power.shape)
            )
            return CFARResult(np.asarray(out.mask, dtype=bool), thr, noise, out.alpha, out.n_train)
        m = np.asarray(out)
        if m.shape != power.shape:
            raise ValueError(
                f"cfar stage {name!r} must return a CFARResult or a bool mask shaped like the "
                f"power map {power.shape}; got {type(out).__name__} with shape {m.shape}"
            )
        m = m.astype(bool)
        return CFARResult(m, np.full(power.shape, np.nan), _noise_from_mask(power, m), None, None)

    def _extract(self, rd, power, mask, noise, ctx) -> list[Detection]:
        """Grouped CFAR hits -> Detection list (sub-bin range/velocity, angle stage)."""
        s, _wf = self.settings, self.wf
        n_d, n_r = power.shape
        db = 10 * np.log10(np.maximum(power, 1e-30))
        ra, va = self.range_axis, self.velocity_axis
        dr = ra[1] - ra[0] if len(ra) > 1 else 0.0
        dv = va[1] - va[0] if len(va) > 1 else 0.0
        idx = np.argwhere(mask)
        idx = idx[np.argsort(power[mask])[::-1]]
        if s.max_detections is not None:
            idx = idx[: s.max_detections]
        name = registry.stage_name(s.angle_method)
        excl = None if ctx.exclude is None else ctx.exclude[:, 0]
        floor = noise_floor(power, ctx.n_integrated, excl) if len(idx) else None
        # FMCW range-Doppler coupling: a moving target's echo is also shifted by its
        # Doppler frequency f_D = 2 v / lambda, and the range FFT cannot tell that shift
        # from extra delay: the beat tone sits at S tau + f_D, so range reads too far
        # by f_D c / (2 S) = v f_c / S (S = chirp slope, f_c = centre of the sampled
        # sweep; 1.8 cm at 9 m/s for a 77 GHz, 39 MHz/us chirp: ~10 % of a range bin).
        # The velocity is known from the Doppler FFT, so the shift is removed.
        # The fast-time shift and the chirp-to-chirp phase step come from the same echo
        # phase 2 pi f tau(t), so they always agree *in the order the chirps were recorded*.
        # A reader that negated velocities by storing the chirps backwards
        # (``chirps_reversed``, an adapter's doppler_sign=-1) flips only the slow-time
        # step: the beat-tone shift still belongs to the velocity as recorded, -v here.
        chirp = getattr(_wf, "base", _wf)
        coupling = (getattr(chirp, "centre_frequency", 0.0) / chirp.slope) if hasattr(chirp, "slope") else 0.0
        if getattr(chirp, "chirps_reversed", False):
            coupling = -coupling
        out: list[Detection] = []
        for d, r in idx:
            d, r = int(d), int(r)
            r_off = parabolic_offset(db[d, r - 1], db[d, r], db[d, r + 1]) if 0 < r < n_r - 1 and n_r > 2 else 0.0
            if s.chirp_offset != "keep" and r <= self._near_zero["last"]:
                r_off = self._range_near_zero(rd[:, d, :]) - r
            v_off = parabolic_offset(db[(d - 1) % n_d, r], db[d, r], db[(d + 1) % n_d, r])
            ctx.cell = (d, r)
            ang = self.angle_fn(rd[:, d, r], ctx)
            if np.ndim(ang) == 0:
                az, el = float(ang), 0.0
            else:
                try:
                    az, el = (float(a) for a in ang)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"angle stage {name!r} must return (az_deg, el_deg) or az_deg; got {ang!r}"
                    ) from None
            local = float(10 * np.log10(max(power[d, r], 1e-30) / max(noise[d, r], 1e-30)))
            fl = floor[r] if floor[r] > 0 else noise[d, r]
            snr = float(10 * np.log10(max(power[d, r], 1e-30) / max(fl, 1e-30)))
            v_std, r_std, a_std = self._measurement_std(snr, v_off, r_off, az, dv, dr, ctx)
            vel = float(va[d] + v_off * dv)
            out.append(
                Detection(
                    float(ra[r] + r_off * dr) - vel * coupling,
                    vel,
                    az,
                    snr,
                    float(power[d, r]),
                    r,
                    d,
                    el,
                    local,
                    v_std,
                    r_std,
                    a_std,
                )
            )
        ctx.cell = None
        return out
