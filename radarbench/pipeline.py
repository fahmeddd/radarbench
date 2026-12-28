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

import warnings
from dataclasses import dataclass, field
from typing import Callable, Union

import numpy as np

from . import registry
from ._slow_targets import SlowTargetCorrection
from .cfar import CFARResult
from .detection import (
    Detection,
    angle_std_deg,
    interpolation_std,
    local_maxima,
    noise_floor,
    parabolic_offset,
    with_floor,
)
from .processing import chirp_offset_noise, doppler_process, noncoherent_power, remove_chirp_offset
from .waveforms.fmcw import FMCW
from .waveforms.mimo import TDMMIMO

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
    max_range: float | None = None  # ignore farther detections, m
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
    # TDM-MIMO only (opt-in): also work out each detection's angle for the case that its speed has wrapped round
    # (Detection.wrapped_angles_deg). GNNTracker(v_max=...) then picks the one that goes with the true speed.
    wrapped_angles: bool = False

    @classmethod
    def for_recordings(cls, waveform, **changes) -> "PipelineSettings":
        """Settings for data from a real radar; ``changes`` are any other settings, and win.

        The plain defaults suit a simulated radar, whose noise is equally strong at every range. In a real one it is not.
        The transmitter leaks straight into the receivers, and its slow noise fills the nearest metre; filters shape the
        rest. So this turns on what the defaults leave off:

        * ``cfar_equalise=True``: compare each range with its own usual noise level;
        * ``chirp_offset="mean"`` (FMCW): remove the receivers' constant offset, which looks like an object at 0 m;
        * ``min_range``: nothing closer than 0.5 m (or 5 % of a short radar's range), where the leakage sits. An object
          really that close is hidden too: pass ``min_range=0`` to see it;
        * ``max_range`` (FMCW with I/Q samples): all but the last range step. Distances go round like the hours on a clock, so
          the last step is the neighbour of 0 m, and what leaks at 0 m shows up there too.
        """
        s: dict = {}
        if waveform.measures_range:
            s["cfar_equalise"] = True
            s["min_range"] = max(float(waveform.min_range), min(0.5, 0.05 * float(waveform.max_range)))
            chirp = getattr(waveform, "base", waveform)
            if isinstance(chirp, FMCW) and chirp.n_samples >= (32 if chirp.complex_adc else 64):
                s["chirp_offset"] = "mean"
                if chirp.complex_adc:
                    s["max_range"] = float(waveform.max_range - 1.5 * waveform.range_resolution)
        return cls(**{**s, **changes})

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
        if not hasattr(waveform, "default_range_window") and hasattr(waveform, "decode"):
            raise TypeError(
                f"{type(waveform).__name__} frames must be separated by transmitter first: call its decode(), and give "
                "RadarPipeline the waveform it returns or documents"
            )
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
        self._warn_if_padding_hides_targets()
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
        self._slow_targets = SlowTargetCorrection(self)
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

    def _warn_if_padding_hides_targets(self) -> None:
        """A longer FFT spreads one echo over more cells; past the guard cells, a target raises its own threshold."""
        s = self.settings
        cells = (
            ("doppler", s.doppler_fft_size, self.wf.n_pulses),
            ("range", s.range_fft_size, getattr(self.wf, "n_samples", None)),
        )
        for (axis, size, own), guard in zip(cells, s.cfar_guard):
            if size and own and size / own > max(guard, 2) and s.cfar_method in ("ca", "log"):
                warnings.warn(
                    f"{axis}_fft_size={size} is {size / own:.0f} times the radar's own {own}, so an echo is wider than the "
                    f"{guard} guard cells and strong targets can hide themselves: use about {round(2 * size / own)} guard "
                    f"cells in {axis} (cfar_guard=(doppler, range))",
                    stacklevel=3,
                )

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
        if not np.isfinite(raw.sum()):  # an FFT spreads one bad sample over the whole map: every echo would vanish
            bad = int(np.count_nonzero(~np.isfinite(raw)))
            raise ValueError(
                f"{bad} of {raw.size} raw samples are NaN or infinite, which would hide every target. Skip this frame, "
                "or set those samples to 0"
            )

        if hasattr(wf, "to_virtual"):  # TDM-MIMO: regroup chirps into virtual channels
            raw = wf.to_virtual(raw)
        if s.chirp_offset != "keep":
            raw = remove_chirp_offset(raw)
        ctx = self._context()

        # ---- clutter stage (slow-time filtering of the raw cube) ----
        x = self._remove_clutter(raw, ctx)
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
        ctx.exclude = self._rows_without_noise(rd.shape[2])
        ctx.rd_cube = rd

        # ---- beamform stage (optional): spatial interference rejection before detection ----
        rd_det = rd
        if self.beamform_fn is not None:
            rd_det = self._beamform(rd, ctx)
        power = noncoherent_power(rd_det)
        if s.cfar_looks != "channels" and rd_det.shape[0] >= 2 and power.shape[1] > 1:
            power, ctx.looks = self._measured_looks(rd_det, power, ctx)

        # ---- CFAR stage ----
        if power.shape[1] == 1:  # no range axis (CW): CFAR runs along Doppler only
            ctx.guard, ctx.train = (ctx.guard[0], 0), (max(ctx.train[0], 8), 0)
        ctx.train_efficiency = self._train_efficiency(ctx.guard, ctx.train)
        res = self._run_cfar(power, ctx)

        mask = self._keep_peaks(res.mask, power)

        # ---- angle stage (inside detection extraction) + detection filter ----
        dets = self._extract(rd, power, mask, res.noise, ctx)
        rd_ref = self._cube_for_refinement(rd_slots, ctx)
        if rd_ref is not None:
            dets, refined = self._slow_targets.refine(dets, rd_ref, power, ctx)
        else:
            refined = []
        if self.filter_fn is not None:
            dets = self._filter(dets, ctx)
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

    def _remove_clutter(self, raw, ctx) -> np.ndarray:
        """The clutter stage's output, after checking that a plugin kept the data's shape."""
        x = np.asarray(self.clutter_fn(raw, ctx))
        if (
            x.ndim != 3
            or x.shape[0] != raw.shape[0]
            or x.shape[2] != raw.shape[2]
            or not 1 <= x.shape[1] <= raw.shape[1]
        ):
            raise ValueError(
                f"clutter stage {registry.stage_name(self.settings.clutter_stage)!r} returned shape {x.shape}; it must keep "
                f"n_rx={raw.shape[0]} and n_fast={raw.shape[2]} and have 1..{raw.shape[1]} pulses"
            )
        return x

    def _rows_without_noise(self, n_range: int) -> np.ndarray | None:
        """Cells that hold no receiver noise (emptied by clutter removal or by the waveform), or None."""
        excl_rows = None
        for rows in (self._notch, self._invalid):
            if rows is not None:
                excl_rows = rows if excl_rows is None else (excl_rows | rows)
        if excl_rows is not None:
            return np.repeat(excl_rows[:, None], n_range, axis=1)
        return None

    def _beamform(self, rd, ctx) -> np.ndarray:
        """The beamform stage's cube, after checking its shape."""
        out = self.beamform_fn(rd, ctx)
        rd_det = np.asarray(getattr(out, "cube", out))
        if rd_det.ndim != 3 or rd_det.shape[1:] != rd.shape[1:] or rd_det.shape[0] < 1:
            raise ValueError(
                f"beamform stage {registry.stage_name(self.settings.beamform)!r} returned a cube of shape "
                f"{rd_det.shape}; expected (n_out, {rd.shape[1]}, {rd.shape[2]})"
            )
        ctx.beamform = out
        ctx.n_integrated = rd_det.shape[0]
        return rd_det

    def _keep_peaks(self, hits, power) -> np.ndarray:
        """CFAR hits that are allowed (range and speed limits, usable rows) and are the highest of their neighbours."""
        s = self.settings
        mask = hits.copy()
        min_range = self.wf.min_range if s.min_range is None else s.min_range
        if s.min_range is None and s.chirp_offset != "keep":  # what is left in bin 0 is residue: no echo peaks there
            min_range = max(min_range, 0.5 * self.wf.range_resolution)
        if min_range > 0 and self.wf.measures_range:
            if s.min_range is None and self.wf.min_range > 0:
                # An echo from just past the blind zone peaks at the nearest range step, which can lie just inside it.
                min_range -= 0.5 * float(self.range_axis[1] - self.range_axis[0])
            mask[:, self.range_axis < min_range] = False
        if s.max_range is not None and self.wf.measures_range:
            mask[:, self.range_axis > s.max_range] = False
        if s.min_abs_velocity > 0:
            mask[np.abs(self.velocity_axis) < s.min_abs_velocity, :] = False
        if self._invalid is not None:  # no echo can be there: anything found is round-off noise
            mask[self._invalid, :] = False
        # which bin holds a peak is a question about the echo: undo the noise scaling of the bins beside 0 m for it
        mask = local_maxima(power if s.chirp_offset == "keep" else power / self._offset_gain**2, mask)
        return mask

    def _cube_for_refinement(self, rd_slots, ctx) -> np.ndarray | None:
        """The channels in which a slow target is still a single tone, or None if beamforming mixed them otherwise."""
        rd_ref = rd_slots
        if self.beamform_fn is not None:
            # The notch refinement fits each channel separately, so it holds for any linear
            # mix of channels: give it the same channels the power map was made from.
            t = getattr(ctx.beamform, "transform", None)
            if t is None or hasattr(self.wf, "compensate_doppler"):
                rd_ref = None  # not linear, or MIMO (its Doppler compensation does not commute with T)
            else:
                cal = self.settings.channel_calibration
                base = rd_slots if cal is None else rd_slots * np.asarray(cal)[:, None, None]
                rd_ref = np.tensordot(np.asarray(t), base, axes=([1], [0]))
        return rd_ref

    def _filter(self, dets, ctx) -> list[Detection]:
        """The detection filter's output, after checking its type."""
        out = self.filter_fn(dets, ctx)
        if out is None or isinstance(out, (str, bytes)) or not hasattr(out, "__iter__"):
            raise ValueError(
                f"detection_filter {registry.stage_name(self.settings.detection_filter)!r} returned {type(out).__name__}; "
                "it must return a list of Detection objects (did you forget `return`?)"
            )
        dets = list(out)
        if not all(isinstance(d, Detection) for d in dets):
            raise ValueError(
                f"detection_filter {registry.stage_name(self.settings.detection_filter)!r} must return Detection objects only"
            )
        return dets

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

    def _angles_if_wrapped(self, channels, ctx) -> tuple | None:
        """Azimuth of one echo for every way its speed may have wrapped (TDM-MIMO only).

        Transmitter m sends m pulses later than the first, so the echo's phase there has turned further, by an amount
        the pipeline takes out with the speed as read. If the true speed is k spans of twice the limit away, transmitter
        m keeps a phase of ``2 pi k m / n_tx``: always the same few steps, whatever the speed. So k = 1 ... n_tx - 1
        are all the cases there are.
        """
        n_tx = getattr(self.wf, "n_tx", 1)
        if not isinstance(self.wf, TDMMIMO) or n_tx < 2:
            return None
        turn = np.repeat(np.arange(n_tx), self.wf.base.n_rx)
        out = []
        for k in range(1, n_tx):
            found = self.angle_fn(channels * np.exp(2j * np.pi * k * turn / n_tx), ctx)
            out.append(float(np.ravel(found)[0]))
        return tuple(out)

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
            others = self._angles_if_wrapped(rd[:, d, r], ctx) if s.wrapped_angles else None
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
                    others,
                )
            )
        ctx.cell = None
        return out
