"""Synthetic target injection: add simulated targets with known truth to a real recording.

First principles: why this works
--------------------------------
A radar receiver (antenna, amplifiers, mixer, filters, ADC) is *linear* as long
as nothing saturates: if echo A on its own produces samples ``a`` and echo B on
its own produces ``b``, then A and B together produce ``a + b``. Noise is
just one more thing added on top. So

    recording of (real scene + extra target)  =  real recording  +  extra target's echo alone

where "the extra target's echo alone" is computed with *no* noise (the real
recording already contains all the noise there is). That is all injection
does: it simulates the extra target's echo with RadarBench's own simulator,
for exactly the same radar settings (the same :class:`~radarbench.waveforms.Waveform`
object: same chirp / pulse, sample rate, number of chirps, antenna layout),
converts it into the recording's units, and adds it.

Because *we* chose the target, its truth (range, radial velocity, angle,
strength) is known exactly, even inside a real recording where nothing else is.
That lets you measure how well a detector or tracker finds weak targets in
*your* radar's real noise and clutter: the detection rate and the range AND
velocity errors against the injected truth.

Two ways to set the strength
----------------------------
* **SNR mode** (``Target(..., snr_db=...)``): the strength is given relative to
  the noise *of this recording*, measured robustly from the data itself (see
  :func:`estimate_noise_power`). ``snr_reference='range_doppler'`` (default)
  means the SNR of the target's cell in one channel's range-Doppler map, the
  number a detector sees and :class:`~radarbench.detection.Detection` reports as
  ``snr_db``; ``'sample'`` means the SNR of one raw ADC sample, before any FFT.
* **RCS mode** (``Target(..., rcs=...)`` with ``snr_db=None`` and ``hardware=``):
  the radar equation turns RCS and range into received power, measured in units
  of the receiver's thermal noise ``k T0 F B``. To turn that into ADC counts you
  need the recording's *ADC scale*: how many counts of amplitude one unit of
  ``sqrt(k T0 F B)`` produces. Measure it once from a corner reflector of known
  RCS with :func:`calibrate_adc_scale` and pass it as ``scale=``. With the
  default ``scale='noise'`` the measured noise floor is assumed to be exactly
  ``k T0 F B`` (true only if nothing else adds noise; say so when you report).

What is recorded
----------------
:class:`InjectionRecord` stores exactly what went in: each target's range,
velocity and angle at the dwell start and at the dwell centre (the centre is
the "truth" a range-Doppler estimate should match, as in
:func:`~radarbench.simulate.simulate_scene`), its SNR and RCS, and the scale used.
It round-trips through JSON. :func:`score` matches detections against it and
reports, per injected target, whether it was found and its range AND velocity
error.

External simulators
-------------------
:func:`from_external_cube` reshapes a raw baseband array produced by another
simulator into RadarBench's ``(n_rx, n_pulses, n_fast)`` layout and fixes its
sign conventions; :func:`inject_echo` then adds it. RadarBench never imports
or contains code from such simulators: it only reads a NumPy array.
See ``docs/injection.md``.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass, field, replace
from typing import Sequence

import numpy as np

from .budget import RadarHardware, per_sample_snr
from .processing import doppler_process, get_window, noncoherent_power, range_doppler, window_loss
from .simulate import CartesianTarget, Target, simulate_frame

__all__ = [
    "InjectionRecord",
    "InjectedTarget",
    "InjectionScore",
    "InjectionClippingError",
    "inject_targets",
    "inject_echo",
    "estimate_noise_power",
    "calibrate_adc_scale",
    "score",
    "score_table",
    "from_external_cube",
    "suggest_convention",
]

RECORD_VERSION = 1


class InjectionClippingError(ValueError):
    """The recording plus the injected echo would exceed the ADC's range (see ``on_clip``)."""


# ---------------------------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------------------------
@dataclass
class InjectedTarget:
    """Exact truth of one injected target.

    ``range``/``velocity`` are at the *centre* of the dwell (what a range-Doppler
    estimate measures); ``range_at_start`` is at the dwell start ``t0``.
    ``snr_db_sample`` is the SNR of one raw sample and ``snr_db_range_doppler`` the
    SNR of the target's (bin-centred) cell in one channel's range-Doppler map, both
    relative to the recording's noise power. ``rcs`` is None in SNR mode.
    ``amplitude`` is the echo's per-sample amplitude in recording units; ``scale``
    is the factor that turned simulator units into recording units.
    """

    label: str
    range: float
    velocity: float
    angle_deg: float
    elevation_deg: float
    range_at_start: float
    mode: str  # "snr", "rcs" or "external"
    snr_db_sample: float
    snr_db_range_doppler: float
    rcs: float | None
    amplitude: float
    scale: float

    def as_target(self) -> Target:
        """The truth as a :class:`~radarbench.simulate.Target` (state at the dwell centre)."""
        return Target(
            self.range,
            self.velocity,
            self.angle_deg,
            rcs=1.0 if self.rcs is None else self.rcs,
            snr_db=self.snr_db_sample,
            label=self.label,
            elevation_deg=self.elevation_deg,
        )


@dataclass
class InjectionRecord:
    """Everything needed to score, reproduce or audit one injection (JSON-serialisable)."""

    targets: list[InjectedTarget]
    waveform_family: str
    waveform_repr: str
    raw_shape: list[int]
    dtype: str
    t0: float
    dwell_time: float
    noise_power: float  # recording units^2 per raw sample (complex: E|x|^2; real: E[x^2])
    noise_source: str  # "estimated" or "given"
    scale_mode: str  # "noise" or "adc_scale"
    adc_scale: float | None
    snr_reference: str
    range_bin: float  # m per range bin (nan when the radar does not measure range)
    velocity_bin: float  # m/s per Doppler bin
    range_window: str | None
    doppler_window: str
    clipping: dict = field(default_factory=dict)
    version: int = RECORD_VERSION
    notes: str = ""

    def truth(self) -> list[Target]:
        """Injected truth as Targets at the dwell centre (feed to ``match_detections``)."""
        return [t.as_target() for t in self.targets]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(_json_safe(self.to_dict()), indent=indent)

    @classmethod
    def from_dict(cls, d: dict) -> "InjectionRecord":
        d = dict(d)
        d["targets"] = [InjectedTarget(**{k: _from_json_float(v) for k, v in t.items()}) for t in d["targets"]]
        for k in ("range_bin", "velocity_bin", "noise_power", "t0", "dwell_time"):
            d[k] = _from_json_float(d[k])
        if d.get("adc_scale") is not None:
            d["adc_scale"] = _from_json_float(d["adc_scale"])
        return cls(**d)

    @classmethod
    def from_json(cls, text: str) -> "InjectionRecord":
        return cls.from_dict(json.loads(text))

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path) -> "InjectionRecord":
        with open(path, encoding="utf-8") as f:
            return cls.from_json(f.read())


def _json_safe(x):
    """JSON has no NaN/Inf: store them as strings so the file stays standard JSON."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (float, np.floating)):
        f = float(x)
        return f if math.isfinite(f) else repr(f)  # 'nan', 'inf', '-inf'
    if isinstance(x, np.integer):
        return int(x)
    return x


def _from_json_float(v):
    if isinstance(v, str) and v in ("nan", "inf", "-inf"):
        return float(v)
    return v


# ---------------------------------------------------------------------------------------------
# noise floor
# ---------------------------------------------------------------------------------------------
_REF_CACHE: dict = {}


def _power_map(x: np.ndarray, wf) -> np.ndarray:
    """|range-compressed + Doppler-FFT|^2 per channel, with no clutter removal.

    Only used to *compare* the recording's noise with unit noise passed through the
    very same (linear) transform, so it does not matter that for a TDM-MIMO or PMCW
    recording this is the physical, not the virtual, cube.
    """
    try:
        rc = wf.range_compress(x, wf.default_range_window, None)
    except Exception:  # a waveform whose compression needs another layout: Doppler FFT alone
        rc = x
    return np.abs(doppler_process(rc, "hann")) ** 2


def _reference(wf, shape: tuple, seed) -> tuple[np.ndarray, np.ndarray, float]:
    """Unit-power noise through :func:`_power_map`: mean power per range column, the
    mask of cells used for the noise estimate, and the median power of those cells.

    Enough reference frames are drawn for >= 100 000 cells (median error ~0.5 %).
    """
    key = (repr(wf), tuple(shape), seed)
    if key not in _REF_CACHE:
        rng = np.random.default_rng(seed)
        first = _power_map(simulate_frame(wf, [], noise=True, rng=rng).reshape(shape), wf)
        n_frames = int(min(max(4, math.ceil(1e5 / first.size)), 200))
        p = np.stack(
            [first]
            + [_power_map(simulate_frame(wf, [], noise=True, rng=rng).reshape(shape), wf) for _ in range(n_frames - 1)]
        )  # (frames, n_rx, rows, cols)
        col_mean = p.mean(axis=(0, 1, 2))  # noise per column (pulsed blanking makes columns differ)
        cell_mean = p.mean(axis=(0, 1))  # (rows, cols): cells a waveform leaves empty (blanking, one-sided CW)
        valid = np.broadcast_to(cell_mean > 1e-3 * np.median(cell_mean[cell_mean > 0]), p.shape[1:]).copy()
        rows = p.shape[2]
        zero = rows - 1 - rows // 2  # zero-velocity row after fftshift + flip
        if rows >= 8:  # static clutter / DC / Tx leakage live at zero Doppler: never use them
            valid[:, max(zero - 1, 0) : zero + 2, :] = False
        ref_median = float(np.median(p[:, valid]))
        _REF_CACHE[key] = (col_mean, valid, ref_median)
        if len(_REF_CACHE) > 32:
            _REF_CACHE.pop(next(iter(_REF_CACHE)))
    return _REF_CACHE[key]


def estimate_noise_power(raw: np.ndarray, waveform, *, rng=0) -> float:
    """Noise power per raw sample of a recording, in its own units, estimated robustly.

    First principles: in a range-Doppler map most cells hold only noise, and a few
    hold targets. The *median* cell ignores the few bright ones, whereas the mean
    would be dragged up by them. Unit-power noise pushed through the exact same
    transform gives the median that noise power 1 would produce; the ratio of the two
    medians is the recording's noise power per sample. The zero-velocity rows are
    left out (static clutter, DC offset and transmitter leakage sit there).

    Returns ``E|x|^2`` for complex data or ``E[x^2]`` for real data: the same "power
    per sample" in which :func:`~radarbench.simulate_frame` gives its noise the value 1.
    Valid while targets fill well under half of the map (normally a few percent).
    """
    x = _as_cube(raw, waveform)
    col_mean, valid, ref_median = _reference(waveform, x.shape, rng)
    p = _power_map(x.astype(complex) if np.iscomplexobj(x) else x.astype(float), waveform)
    return float(np.median(p[valid]) / ref_median)


def _as_cube(raw, wf) -> np.ndarray:
    x = np.asarray(raw)
    if x.ndim == 2 and wf.raw_shape[0] == 1:
        x = x[None]
    if x.shape != tuple(wf.raw_shape):
        raise ValueError(
            f"raw shape {np.shape(raw)} does not match the waveform's (n_rx, n_pulses, n_fast) "
            f"{wf.raw_shape}: injection needs the recording's exact settings"
        )
    return x


def _rd_gain(wf, range_window="default", doppler_window="hann") -> float:
    """Linear SNR gain from one raw sample to one bin-centred range-Doppler cell of one channel."""
    rw = wf.default_range_window if (isinstance(range_window, str) and range_window == "default") else range_window
    return float(wf.compression_gain(rw) * wf.n_pulses / window_loss(get_window(doppler_window, wf.n_pulses)))


def _bins(wf) -> tuple[float, float]:
    vax = wf.velocity_axis()
    dv = float(abs(vax[1] - vax[0])) if len(vax) > 1 else float("nan")
    if not wf.measures_range:
        return float("nan"), dv
    rax = wf.range_axis()
    return (float(abs(rax[1] - rax[0])) if len(rax) > 1 else float("nan")), dv


# ---------------------------------------------------------------------------------------------
# adding with a clipping guard
# ---------------------------------------------------------------------------------------------
def _add_guarded(raw: np.ndarray, echo: np.ndarray, adc_limits, on_clip: str) -> tuple[np.ndarray, dict]:
    if on_clip not in ("raise", "warn", "ignore"):
        raise ValueError("on_clip must be 'raise', 'warn' or 'ignore'")
    raw = np.asarray(raw)
    is_int = np.issubdtype(raw.dtype, np.integer)
    if is_int and np.iscomplexobj(echo) and np.any(np.abs(echo.imag) > 0):
        raise ValueError(
            "integer recordings are real-valued, but this waveform's echo is complex (I/Q). "
            "Convert the recording to complex I + jQ first (e.g. raw[..., 0] + 1j * raw[..., 1])."
        )
    if adc_limits is None and is_int:
        info = np.iinfo(raw.dtype)
        adc_limits = (float(info.min), float(info.max))
    elif adc_limits is not None and np.isscalar(adc_limits):
        adc_limits = (-float(adc_limits), float(adc_limits))
    if np.iscomplexobj(echo) and not np.iscomplexobj(raw):
        if np.any(np.abs(echo.imag) > 0):
            raise ValueError(
                "the recording is real-valued but the waveform describes complex (I/Q) samples: "
                "use the same complex_adc setting as the recording"
            )
        echo = echo.real
    out = raw.astype(np.complex128 if np.iscomplexobj(raw) else np.float64) + echo
    info: dict = {
        "limits": None if adc_limits is None else [float(adc_limits[0]), float(adc_limits[1])],
        "policy": on_clip,
        "n_clipped": 0,
        "already_clipped": 0,
        "peak_fraction_of_full_scale": None,
    }
    if adc_limits is None:
        return out, info
    lo, hi = float(adc_limits[0]), float(adc_limits[1])
    parts_in = [raw.real, raw.imag] if np.iscomplexobj(raw) else [raw]
    already = int(sum(np.count_nonzero((p <= lo) | (p >= hi)) for p in parts_in))
    parts = [out.real, out.imag] if np.iscomplexobj(out) else [out]
    over = int(sum(np.count_nonzero((p < lo) | (p > hi)) for p in parts))
    full = max(abs(lo), abs(hi))
    info.update(
        n_clipped=over,
        already_clipped=already,
        peak_fraction_of_full_scale=float(max(np.max(np.abs(p)) for p in parts) / full),
    )
    if already:
        warnings.warn(
            f"the recording itself already touches the ADC limits in {already} samples: the receiver "
            "was not linear there, so an injected target is not a faithful copy of a real one",
            stacklevel=3,
        )
    if over:
        msg = (
            f"injection pushes {over} samples beyond the ADC range [{lo:g}, {hi:g}]: a real target this "
            "strong would have clipped the ADC. Lower its SNR/RCS, or pass on_clip='warn' to clip like the ADC"
        )
        if on_clip == "raise":
            raise InjectionClippingError(msg)
        if on_clip == "warn":
            warnings.warn(msg, stacklevel=3)
    if over or is_int:
        if np.iscomplexobj(out):
            out = np.clip(out.real, lo, hi) + 1j * np.clip(out.imag, lo, hi)
        else:
            out = np.clip(out, lo, hi)
    if is_int:
        out = np.rint(out).astype(raw.dtype)
    return out, info


# ---------------------------------------------------------------------------------------------
# injection
# ---------------------------------------------------------------------------------------------
def inject_targets(
    raw: np.ndarray,
    waveform,
    targets: Sequence[Target | CartesianTarget],
    hardware: RadarHardware | None = None,
    *,
    scale: float | str = "noise",
    rng=None,
    t0: float = 0.0,
    snr_reference: str = "range_doppler",
    noise_power: float | None = None,
    range_window="default",
    doppler_window: str = "hann",
    adc_limits=None,
    on_clip: str = "raise",
) -> tuple[np.ndarray, InjectionRecord]:
    """Add noise-free simulated targets to a recorded dwell; return ``(new_raw, record)``.

    Parameters
    ----------
    raw : the recording, shape ``waveform.raw_shape`` (``(n_pulses, n_fast)`` also
        accepted for one channel). Complex or real float, or a real integer type
        (int16 ADC counts...), which turns on the clipping guard automatically.
    waveform : the radar settings the recording was made with. It must be the same
        as the recording's (chirp, sample rate, chirps per frame, antenna positions,
        TDM order...): otherwise the injected target is not what this radar would
        have recorded.
    targets : :class:`~radarbench.simulate.Target` / ``CartesianTarget``. A target
        with ``snr_db`` set uses SNR mode; one with ``snr_db=None`` uses RCS mode
        (``rcs`` and ``hardware`` through the radar equation). States are at time
        ``t0`` (the dwell start, relative to the targets' own time zero).
    hardware : :class:`~radarbench.budget.RadarHardware`, needed for RCS mode.
    scale : RCS mode only. ``'noise'`` assumes the recording's measured noise floor
        equals the receiver's thermal noise ``k T0 F B``; a number is the ADC scale
        from :func:`calibrate_adc_scale` (recording amplitude per sqrt(k T0 F B)).
    rng : seed for the *reference* noise used to measure the noise floor. Nothing
        random is ever added to the recording.
    snr_reference : ``'range_doppler'`` (SNR of the target's bin-centred cell in one
        channel's range-Doppler map, as ``Detection.snr_db`` reports) or ``'sample'``
        (SNR of one raw sample).
    noise_power : the recording's noise power per sample, if you know it; otherwise it
        is measured with :func:`estimate_noise_power`.
    range_window, doppler_window : windows the range-Doppler SNR refers to (the
        pipeline defaults).
    adc_limits : ``(lo, hi)`` or a full-scale number for float data that came from a
        limited ADC (e.g. ``1.0`` for normalised samples). Integer data uses its type's limits.
    on_clip : ``'raise'`` (default) raises :class:`InjectionClippingError` if any
        sample would leave the ADC range; ``'warn'`` clips like the ADC would and warns;
        ``'ignore'`` clips silently (integer data) or leaves float data unclipped.

    Returns
    -------
    new_raw : numpy.ndarray
        The recording plus the injected echoes, with the same shape and dtype as ``raw``.
    record : InjectionRecord
        The exact injected truth, for scoring with :func:`score`.
    """
    if snr_reference not in ("range_doppler", "sample"):
        raise ValueError("snr_reference must be 'range_doppler' or 'sample'")
    wf = waveform
    x = _as_cube(raw, wf)
    if noise_power is None:
        noise_power = estimate_noise_power(x, wf, rng=0 if rng is None else rng)
        noise_source = "estimated"
    else:
        noise_source = "given"
    noise_power = float(noise_power)
    if not noise_power > 0:
        raise ValueError("the recording's noise power is zero: is it all zeros, or already noise-free?")
    if isinstance(scale, str):
        if scale != "noise":
            raise ValueError("scale must be 'noise' or a number from calibrate_adc_scale")
        rcs_scale, scale_mode, adc_scale = math.sqrt(noise_power), "noise", None
    else:
        if not float(scale) > 0:
            raise ValueError("scale must be positive")
        rcs_scale, scale_mode, adc_scale = float(scale), "adc_scale", float(scale)

    gain = _rd_gain(wf, range_window, doppler_window)
    sigma = math.sqrt(noise_power)
    echo = np.zeros(x.shape, dtype=complex)
    injected: list[InjectedTarget] = []
    t_mid = t0 + wf.dwell_time / 2
    for i, raw_tgt in enumerate(targets):
        start = raw_tgt.at(t0)
        mid = raw_tgt.at(t_mid)
        if abs(start.velocity) > wf.max_velocity:
            warnings.warn(
                f"injected velocity {start.velocity:+.2f} m/s exceeds this radar's unambiguous "
                f"+/-{wf.max_velocity:.2f} m/s: it will appear aliased",
                stacklevel=2,
            )
        if start.snr_db is not None:
            mode = "snr"
            snr_s = 10 ** (start.snr_db / 10) / (gain if snr_reference == "range_doppler" else 1.0)
            tscale = sigma
            rcs = None
        else:
            if hardware is None:
                raise ValueError(
                    f"target {i} has no snr_db: give it snr_db=..., or pass hardware= (and scale=) "
                    "so its RCS sets the strength through the radar equation"
                )
            mode = "rcs"
            snr_s = float(per_sample_snr(wf, hardware, start.rcs, start.range))
            tscale = rcs_scale
            rcs = float(start.rcs)
        # unit-noise simulation (snr in simulator units), then into recording units
        unit = replace(start, snr_db=10 * math.log10(snr_s))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # range-folding warning is re-issued below with context
            e = simulate_frame(wf, [unit], hardware=None, noise=False).reshape(x.shape)
        echo += tscale * e
        if wf.measures_range and start.range > wf.max_range:
            warnings.warn(
                f"injected range {start.range:.1f} m is beyond the unambiguous {wf.max_range:.1f} m: "
                "it will appear folded",
                stacklevel=2,
            )
        snr_vs_rec = snr_s * tscale**2 / noise_power  # per-sample SNR relative to *this recording's* noise
        injected.append(
            InjectedTarget(
                label=start.label or f"injected_{i}",
                range=float(mid.range) if wf.measures_range else float("nan"),
                velocity=float(mid.velocity),
                angle_deg=float(mid.angle_deg),
                elevation_deg=float(mid.elevation_deg),
                range_at_start=float(start.range),
                mode=mode,
                snr_db_sample=10 * math.log10(snr_vs_rec),
                snr_db_range_doppler=10 * math.log10(snr_vs_rec * gain),
                rcs=rcs,
                amplitude=float(math.sqrt(snr_s) * tscale),
                scale=float(tscale),
            )
        )

    if not np.iscomplexobj(x) and not wf.complex_adc:
        echo = echo.real
    new, clip = _add_guarded(np.asarray(raw), echo.reshape(np.shape(raw)), adc_limits, on_clip)
    rbin, vbin = _bins(wf)
    rw = wf.default_range_window if (isinstance(range_window, str) and range_window == "default") else range_window
    record = InjectionRecord(
        targets=injected,
        waveform_family=getattr(wf, "family", type(wf).__name__),
        waveform_repr=repr(wf),
        raw_shape=list(x.shape),
        dtype=str(np.asarray(raw).dtype),
        t0=float(t0),
        dwell_time=float(wf.dwell_time),
        noise_power=noise_power,
        noise_source=noise_source,
        scale_mode=scale_mode,
        adc_scale=adc_scale,
        snr_reference=snr_reference,
        range_bin=rbin,
        velocity_bin=vbin,
        range_window=rw if (rw is None or isinstance(rw, str)) else repr(rw),
        doppler_window=str(doppler_window),
        clipping=clip,
    )
    if not np.iscomplexobj(np.asarray(raw)) and np.iscomplexobj(new):
        new = new.real
    return new, record


def inject_echo(
    raw: np.ndarray,
    waveform,
    echo: np.ndarray,
    truth: Sequence[Target] = (),
    *,
    gain: float = 1.0,
    snr_db: float | None = None,
    noise_power: float | None = None,
    adc_limits=None,
    on_clip: str = "raise",
) -> tuple[np.ndarray, InjectionRecord]:
    """Add a ready-made, noise-free echo cube (e.g. from :func:`from_external_cube`) to a recording.

    ``truth`` lists what that echo contains (state at the dwell centre), for scoring.
    The echo is multiplied by ``gain``; or, with ``snr_db``, scaled so that its
    strongest range-Doppler cell (averaged over channels) has that SNR against the
    recording's noise. The echo must be noise-free: the recording already has noise.
    """
    wf = waveform
    x = _as_cube(raw, wf)
    e = _as_cube(echo, wf)
    if noise_power is None:
        noise_power = estimate_noise_power(x, wf)
        src = "estimated"
    else:
        src = "given"
    col_mean, _valid, _ = _reference(wf, x.shape, 0)
    pe = _power_map(e, wf).mean(axis=0) / np.where(col_mean > 0, col_mean, 1.0)
    peak_snr = float(pe.max() / noise_power) if noise_power > 0 else float("inf")
    if snr_db is not None:
        if peak_snr <= 0:
            raise ValueError("the echo cube is all zeros")
        gain = math.sqrt(10 ** (snr_db / 10) / peak_snr)
    e = e * gain
    peak_db = 10 * math.log10(max(peak_snr * gain**2, 1e-300))
    if not np.iscomplexobj(x) and not wf.complex_adc and np.iscomplexobj(e):
        e = e.real
    new, clip = _add_guarded(np.asarray(raw), np.asarray(e).reshape(np.shape(raw)), adc_limits, on_clip)
    if not np.iscomplexobj(np.asarray(raw)) and np.iscomplexobj(new):
        new = new.real
    rbin, vbin = _bins(wf)
    targets = [
        InjectedTarget(
            label=t.label or f"external_{i}",
            range=float(t.range),
            velocity=float(t.velocity),
            angle_deg=float(t.angle_deg),
            elevation_deg=float(t.elevation_deg),
            range_at_start=float("nan"),
            mode="external",
            snr_db_sample=float("nan"),
            snr_db_range_doppler=peak_db,
            rcs=None if t.snr_db is not None else float(t.rcs),
            amplitude=float("nan"),
            scale=float(gain),
        )
        for i, t in enumerate(truth)
    ]
    record = InjectionRecord(
        targets=targets,
        waveform_family=getattr(wf, "family", type(wf).__name__),
        waveform_repr=repr(wf),
        raw_shape=list(x.shape),
        dtype=str(np.asarray(raw).dtype),
        t0=0.0,
        dwell_time=float(wf.dwell_time),
        noise_power=float(noise_power),
        noise_source=src,
        scale_mode="external",
        adc_scale=None,
        snr_reference="range_doppler",
        range_bin=rbin,
        velocity_bin=vbin,
        range_window=None,
        doppler_window="hann",
        clipping=clip,
        notes=f"external echo; strongest cell {peak_db:.2f} dB above the noise (channel average)",
    )
    return new, record


# ---------------------------------------------------------------------------------------------
# ADC-scale calibration
# ---------------------------------------------------------------------------------------------
def calibrate_adc_scale(
    raw: np.ndarray,
    waveform,
    reflector_range: float,
    reflector_rcs: float,
    hardware: RadarHardware,
    *,
    reflector_angle_deg: float = 0.0,
    reflector_velocity: float = 0.0,
    background: np.ndarray | None = None,
    search_bins: int = 3,
    half_width: int = 4,
    noise_power: float | None = None,
) -> float:
    """ADC scale of a recording, from a corner reflector of known RCS at a known range.

    Returns the recording amplitude produced by a per-sample amplitude of
    ``sqrt(k T0 F B)`` (one unit of the simulator's noise-normalised scale): pass it
    to :func:`inject_targets` as ``scale=`` and RCS-mode targets come out as strong
    as real ones would.

    First principles: the radar equation predicts the reflector's echo power in units
    of ``k T0 F B``; the recording shows it in ADC counts squared. Their ratio is the
    scale squared. Both are measured as *energy* summed over the reflector's range
    bins (``+/- half_width`` around its peak) and all Doppler bins, minus the noise
    those cells hold; energy, unlike the peak, does not depend on where between
    two bins the reflector happens to sit. Pass ``background`` (the same scene without
    the reflector, same settings) to remove clutter and leakage at that range first:
    a static reflector shares the zero-velocity bin with every static object.
    """
    wf = waveform
    x = _as_cube(raw, wf).astype(complex if np.iscomplexobj(raw) else float)
    if background is not None:
        x = x - _as_cube(background, wf)
    if noise_power is None:
        noise_power = estimate_noise_power(_as_cube(raw, wf), wf)
    if not wf.measures_range:
        raise ValueError("ADC-scale calibration from a reflector needs a radar that measures range")
    col_mean, _valid, _ = _reference(wf, x.shape, 0)
    pm = _power_map(x, wf)
    p_meas = pm.sum(axis=(0, 1))  # energy per range column, all channels and Doppler rows
    rax = wf.range_axis()
    n_cols = len(p_meas)
    expect = int(np.argmin(np.abs(rax[:n_cols] - reflector_range)))
    lo, hi = max(expect - search_bins, 0), min(expect + search_bins + 1, n_cols)
    peak = lo + int(np.argmax(p_meas[lo:hi]))
    cols = slice(max(peak - half_width, 0), min(peak + half_width + 1, n_cols))
    noise_energy = noise_power * pm.shape[0] * pm.shape[1] * col_mean[cols].sum()
    e_meas = float(p_meas[cols].sum() - noise_energy)
    tgt = Target(reflector_range, reflector_velocity, reflector_angle_deg, rcs=reflector_rcs)
    tmpl = simulate_frame(wf, [tgt], hardware=hardware, noise=False).reshape(x.shape)
    p_t = _power_map(tmpl, wf).sum(axis=(0, 1))
    tp = int(np.argmax(p_t))
    e_tmpl = float(p_t[max(tp - half_width, 0) : tp + half_width + 1].sum())
    if e_meas <= 0 or e_tmpl <= 0:
        raise ValueError("no reflector energy above the noise near that range: check reflector_range and settings")
    # 1-sigma uncertainty of the scale from the noise in those cells: the noise energy itself fluctuates
    # (N cells, each exponential) and so does the signal-x-noise cross term (variance 2 E_signal sigma_cell)
    n_cells = pm.shape[0] * pm.shape[1] * (cols.stop - cols.start)
    cell = noise_energy / n_cells
    rel = 0.5 * math.sqrt(n_cells * cell**2 + 2 * e_meas * cell) / e_meas
    if rel > 0.02:
        warnings.warn(
            f"the reflector is weak against the noise in its bins: the ADC scale is uncertain by about "
            f"{100 * rel:.1f} % (1 sigma). A bigger reflector, a closer one or more chirps helps",
            stacklevel=2,
        )
    return float(math.sqrt(e_meas / e_tmpl))


# ---------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------
@dataclass
class InjectionScore:
    """Result for one injected target (errors are estimate minus injected truth)."""

    label: str
    detected: bool
    range_error: float
    velocity_error: float
    range_error_bins: float
    velocity_error_bins: float
    angle_error_deg: float
    measured_snr_db: float
    injected_snr_db: float


def score(
    result_or_detections, record: InjectionRecord, *, max_range_bins: float = 3.0, max_velocity_bins: float = 3.0
) -> list[InjectionScore]:
    """Was each injected target detected, and how far off were its range AND velocity?

    ``result_or_detections`` is a :class:`~radarbench.pipeline.FrameResult` or a list of
    :class:`~radarbench.detection.Detection`. Matching uses
    :func:`~radarbench.metrics.match_detections` with tolerances of ``max_*_bins``
    bins. A real target that happens to sit within those tolerances of an injected
    one can be matched instead: inject away from real targets when you score.
    """
    from .metrics import match_detections

    dets = list(getattr(result_or_detections, "detections", result_or_detections))
    rb = record.range_bin if math.isfinite(record.range_bin) else 1.0
    vb = record.velocity_bin
    matches = match_detections(
        dets, record.truth(), max_range_error=max_range_bins * rb, max_velocity_error=max_velocity_bins * vb
    )
    out = []
    for inj, m in zip(record.targets, matches):
        rerr = m.range_error if math.isfinite(record.range_bin) else float("nan")
        out.append(
            InjectionScore(
                label=inj.label,
                detected=bool(m.matched),
                range_error=rerr,
                velocity_error=m.velocity_error,
                range_error_bins=rerr / record.range_bin if math.isfinite(record.range_bin) else float("nan"),
                velocity_error_bins=m.velocity_error / vb,
                angle_error_deg=m.angle_error_deg,
                measured_snr_db=m.snr_db,
                injected_snr_db=inj.snr_db_range_doppler,
            )
        )
    return out


def score_table(scores: Sequence[InjectionScore]) -> str:
    """Plain-text table of :func:`score` results (range AND velocity error, in metres and bins)."""
    lines = [
        f"{'target':<14}{'found':>6}{'range err':>12}{'(bins)':>8}{'vel err':>12}{'(bins)':>8}"
        f"{'SNR in':>8}{'SNR out':>9}"
    ]
    for s in scores:
        if not s.detected:
            lines.append(f"{s.label:<14}{'no':>6}   (missed; injected at {s.injected_snr_db:.1f} dB)")
            continue
        lines.append(
            f"{s.label:<14}{'yes':>6}{s.range_error:>+10.3f} m{s.range_error_bins:>+8.2f}"
            f"{s.velocity_error:>+8.3f} m/s{s.velocity_error_bins:>+8.2f}"
            f"{s.injected_snr_db:>7.1f}{s.measured_snr_db:>9.1f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# external simulators
# ---------------------------------------------------------------------------------------------
_AXIS_NAMES = {
    "rx": "rx",
    "channel": "rx",
    "channels": "rx",
    "antenna": "rx",
    "receiver": "rx",
    "chirp": "chirp",
    "chirps": "chirp",
    "pulse": "chirp",
    "pulses": "chirp",
    "slow": "chirp",
    "sample": "sample",
    "samples": "sample",
    "fast": "sample",
    "adc": "sample",
    "frame": "frame",
    "frames": "frame",
}


def from_external_cube(
    cube: np.ndarray, waveform, *, axes: str = "rx,chirp,sample", doppler_sign: int = +1, conjugate: bool = False
):
    """Reshape a raw baseband array from another simulator into RadarBench's layout.

    Returns ``(raw, waveform)``: ``raw`` is ``(n_rx, n_pulses, n_fast)`` (or
    ``(n_frames, n_rx, n_pulses, n_fast)`` if ``axes`` has a ``frame`` axis), and
    ``waveform`` is the waveform to process it with (the same one, or for FMCW a copy
    with ``chirps_reversed`` toggled when ``doppler_sign=-1``, see below).

    ``axes`` names the input's axes in order, e.g. ``"rx,chirp,sample"`` (also
    accepted: channel, pulse, fast, frame...). A 2-D input without ``rx`` is one channel.

    Sign conventions (check them with one known target, :func:`suggest_convention`):

    * ``conjugate=True`` if the other simulator's baseband phase is the complex
      conjugate of RadarBench's. RadarBench's FMCW raw data is the mixer output
      ``Tx * conj(Rx)``: a target gives a *positive* beat frequency. If a target at
      a known range shows up at the mirror range (far end of the range axis), the
      convention is conjugated.
    * ``doppler_sign=-1`` if, after that, ranges are right but every velocity has
      the wrong sign (positive must mean moving *away*). The chirps are put in
      reverse order; for FMCW the returned waveform has ``chirps_reversed`` toggled
      so range-Doppler coupling is still removed with the right sign.

    No code from any other simulator is used: this function only transposes, conjugates
    and reverses a NumPy array.
    """
    if doppler_sign not in (1, -1):
        raise ValueError("doppler_sign must be +1 or -1")
    names = [_AXIS_NAMES.get(a.strip().lower()) for a in axes.split(",")]
    if None in names or len(set(names)) != len(names):
        raise ValueError(f"axes={axes!r}: use distinct names from rx/channel, chirp/pulse, sample/fast, frame")
    x = np.asarray(cube)
    if x.ndim != len(names):
        raise ValueError(f"cube has {x.ndim} axes but axes={axes!r} names {len(names)}")
    if "rx" not in names:
        x = np.expand_dims(x, 0)
        names = ["rx"] + names
    order = (["frame"] if "frame" in names else []) + ["rx", "chirp", "sample"]
    missing = [n for n in ("chirp", "sample") if n not in names]
    if missing:
        raise ValueError(f"axes must include {missing}")
    x = np.transpose(x, [names.index(n) for n in order])
    if tuple(x.shape[-3:]) != tuple(waveform.raw_shape):
        raise ValueError(
            f"after reordering the cube is (n_rx, n_pulses, n_fast) = {x.shape[-3:]}, but the waveform "
            f"expects {waveform.raw_shape}: check axes= and the radar settings"
        )
    if conjugate:
        x = np.conj(x)
    wf = waveform
    if np.iscomplexobj(x) and not wf.complex_adc:
        if np.max(np.abs(x.imag)) > 1e-9 * max(np.max(np.abs(x.real)), 1e-300):
            raise ValueError(
                "the cube is complex but the waveform has complex_adc=False (real ADC): "
                "pass the real channel only, or use complex_adc=True"
            )
        x = x.real
    if doppler_sign == -1:
        if hasattr(wf, "to_virtual") or getattr(wf, "family", "") == "PMCW":
            raise ValueError(
                "doppler_sign=-1 is not supported for MIMO waveforms (reversing the chirps also "
                "reverses the transmitter order); export with the right sign instead"
            )
        x = x[..., ::-1, :]
        if hasattr(wf, "chirps_reversed"):
            wf = replace(wf, chirps_reversed=not wf.chirps_reversed)
    return np.ascontiguousarray(x), wf


def suggest_convention(
    cube: np.ndarray, waveform, target: Target, *, axes: str = "rx,chirp,sample", tie_bins: float = 0.5
) -> dict:
    """Try the four sign conventions on a noise-free external cube of ONE known target.

    Returns ``{"conjugate": bool, "doppler_sign": int, "ambiguous": bool, "table": [...]}``;
    each table row gives the peak's range, velocity and (with several channels) angle,
    and their errors, for one choice. The answer is the choice whose peak lands on the
    known range AND velocity AND angle.

    Place the known target so that the four choices look different:

    * a clearly **non-zero velocity** (otherwise the Doppler sign cannot be seen);
    * **away from half the maximum range** for complex FMCW data: conjugation moves a
      target at range R to the mirror range ``max_range - R``, which is the same bin
      when R is near ``max_range / 2``;
    * with several receivers, a clearly **non-zero angle**: conjugation also flips
      the angle's sign (Doppler reversal does not), which settles the range tie above.

    If two choices still fit within ``tie_bins`` (range + velocity bins, plus angle
    in units of the angle resolution), ``ambiguous`` is True and a warning says why.
    """
    rows = []
    multi = waveform.n_rx > 1 and np.ptp(np.asarray(waveform.positions)[:, 0]) > 0
    for conj in (False, True):
        for sign in (1, -1):
            raw, wf = from_external_cube(cube, waveform, axes=axes, doppler_sign=sign, conjugate=conj)
            if raw.ndim == 4:
                raw = raw[0]
            if hasattr(wf, "to_virtual"):
                raw = wf.to_virtual(raw)
            rd = range_doppler(raw, wf, range_window="default", static_clutter_removal=False)
            if hasattr(wf, "compensate_doppler"):
                rd = wf.compensate_doppler(rd, wf.velocity_axis())
            p = noncoherent_power(rd)
            k, j = np.unravel_index(int(np.argmax(p)), p.shape)
            v = float(wf.velocity_axis()[k])
            r = float(wf.range_axis()[j]) if wf.measures_range else float("nan")
            rbin, vbin = _bins(wf)
            er = abs(r - target.range) / rbin if math.isfinite(rbin) else 0.0
            ev = abs(v - target.velocity) / vbin
            row = {
                "conjugate": conj,
                "doppler_sign": sign,
                "range": r,
                "velocity": v,
                "range_error_bins": er,
                "velocity_error_bins": ev,
            }
            cost = er + ev
            if multi:
                from .angle import array_steering, bartlett_spectrum

                grid = np.linspace(-90.0, 90.0, 721)
                spec = bartlett_spectrum(rd[:, k, j], array_steering(wf.positions, wf.wavelength, grid))
                ang = float(grid[int(np.argmax(spec))])
                res = wf.angle_resolution_deg if math.isfinite(wf.angle_resolution_deg) else 10.0
                row.update(angle_deg=ang, angle_error_res=abs(ang - target.angle_deg) / res)
                cost += row["angle_error_res"]
            row["cost"] = cost
            rows.append(row)
    order = sorted(rows, key=lambda d: d["cost"])
    best = order[0]
    ambiguous = order[1]["cost"] - best["cost"] < tie_bins
    if ambiguous:
        warnings.warn(
            "suggest_convention is ambiguous: two sign conventions fit the known target equally well. "
            "Use a target with a clearly non-zero velocity, away from half the maximum range, and "
            "(with several receivers) at a clearly non-zero angle",
            stacklevel=2,
        )
    return {
        "conjugate": best["conjugate"],
        "doppler_sign": best["doppler_sign"],
        "ambiguous": bool(ambiguous),
        "table": rows,
    }
