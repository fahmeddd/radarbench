"""Stage registry: swap any processing stage for your own function, by name.

First principles
----------------
:class:`~radarbench.pipeline.RadarPipeline` is a chain of stages. Each stage takes
an array, transforms it, and hands it on::

    raw cube --[clutter]--> range FFT --> Doppler FFT --> power map
             --[cfar]--> detection mask --> peak grouping
             --[angle]--> (azimuth, elevation) per detection
             --[detections]--> final list of Detection objects

The bracketed stages are *pluggable*: the pipeline looks each one up in this
registry by a short name (``"ca"``, ``"mvdr"``, ...). To try a new idea (say a
better CFAR) you write one Python function, decorate it, and select it by name;
nothing else in the chain changes, so any difference in the results is caused
by your stage alone::

    from radarbench.registry import register

    @register("cfar", "my_cfar", description="one line shown in the app")
    def my_cfar(power, ctx):          # power: (n_doppler, n_range), linear power
        return power > 20 * power.mean()   # a bool mask, or a CFARResult

Stage kinds and what each function receives / returns (``ctx`` is always last):

============  ===================================  ===================================
kind          input                                output
============  ===================================  ===================================
clutter       raw cube ``(n_rx, n_pulses, n_fast)``  cube with the same n_rx and n_fast;
              (before range compression; for       n_pulses may shrink (e.g. MTI)
              TDM-MIMO the *virtual* channels)
cfar          power map ``(n_doppler, n_range)``     ``CFARResult`` or bool mask
angle         channel vector ``(n_rx,)`` at the      ``(az_deg, el_deg)`` (or just az_deg)
              detected cell (``ctx.cell``)
detections    ``list[Detection]``                    ``list[Detection]`` (filtered)
beamform      range-Doppler cube ``(n_rx, n_doppler,  ``BeamformResult`` (``.cube`` shaped
              n_range)`` before the power map       ``(n_out, n_doppler, n_range)``) or that cube
============  ===================================  ===================================

Plugins are ordinary ``.py`` files. :func:`load_plugin` imports one afresh each
time it is called, so you can edit a plugin and reload it without restarting
Python: the new version replaces the old registrations from the same file.
"""

from __future__ import annotations

import importlib.util
import itertools
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .cfar import CFARResult

KINDS = ("clutter", "cfar", "angle", "detections", "sar_image", "beamform")
"""Stage kinds. ``sar_image`` (SAR image formers, owned by :mod:`radarbench.sar`) has the
signature ``f(raw, ctx) -> complex image (len(ctx["y_grid"]), len(ctx["x_grid"]))``
where ``raw`` is ``(n_positions, n_fast)`` native samples and ``ctx`` is a *dict*
(wf, positions_x, positions_y, x_grid, y_grid, track, window, upsample); it is not
part of :class:`RadarPipeline`, and its built-ins are registered when
:mod:`radarbench.sar` is imported."""


class UnknownStageError(KeyError, ValueError):
    """Asked for a stage name that is not registered (a KeyError *and* a ValueError)."""

    def __str__(self):  # KeyError would otherwise wrap the message in quotes
        return str(self.args[0]) if self.args else ""


class PluginError(RuntimeError):
    """A plugin file could not be imported (syntax error, exception at import, ...)."""


# --------------------------------------------------------------------------
# context handed to every stage
# --------------------------------------------------------------------------


@dataclass
class StageContext:
    """Everything a stage might need besides its main input array.

    Attributes
    ----------
    wf : Waveform
        The radar (wavelength, array geometry, resolutions, ...).
    settings : PipelineSettings
        All pipeline knobs (``pfa``, ``cfar_guard``, ``cfar_train``, windows ...).
    range_axis, velocity_axis : ndarray
        Metres per range bin, m/s per Doppler bin (negative = approaching).
    n_integrated : int
        How many receive channels were summed into the power map. Noise power in
        one complex FFT cell is exponentially distributed; the sum of K such
        cells is Gamma(K)-distributed, which a CFAR needs to set its threshold.
    notch_bins : bool array (n_doppler,) or None
        Doppler bins emptied by the clutter stage. Their noise has been partly
        removed, so a CFAR should not use them as *training* cells.
    rd_cube : complex ndarray (n_rx, n_doppler, n_range) or None
        The range-Doppler data per channel (None during the clutter stage).
    frame_index : int
        0, 1, 2 ... counts dwells processed by this pipeline (for multi-frame ideas).
    guard, train : (int, int)
        CFAR guard / training cells (doppler, range) *actually* to use. Equal to
        the settings except for CW radars (one range bin): then (g, 0), (t, 0).
    exclude : bool array like the power map, or None
        ``notch_bins`` and ``invalid_bins`` expanded to the full map (ready for
        ``ca_cfar_2d(exclude=)``): cells a CFAR must not use as training cells.
    cell : (doppler_bin, range_bin) or None
        Set during the angle stage: which cell the channel vector came from, so
        a method can also use its neighbours in ``rd_cube`` as extra snapshots.
    invalid_bins : bool array (n_doppler,) or None
        Doppler bins the *waveform* says hold no real signal (e.g. the emptied
        negative-velocity half of a real-ADC CW spectrum, see
        ``Waveform.invalid_doppler_bins``). Not training cells, and the pipeline
        drops any detection there.
    beamform : object or None
        What the ``beamform`` stage returned for this frame (a
        :class:`~radarbench.beamforming.BeamformResult` for the built-ins: its
        ``covariance`` lets the ``adaptive`` angle stage null the same interference).
    looks : ndarray (1, n_range) or None
        Set only with ``PipelineSettings(cfar_looks="measured")`` or ``"balanced"``: how many
        independent looks the summed noise of each range column really has (``cfar.effective_looks``).
        The built-in CFARs pass it as ``looks=``; None = K = ``n_integrated`` everywhere.
    train_efficiency : float
        N_eff / N (<= 1): how many *independent* noise samples the CFAR's
        training cells are worth, per cell, given that windowed FFT bins share
        noise with their neighbours (measured for this radar by the pipeline; see
        ``cfar.effective_cells``). Pass it as ``cell_efficiency=`` to the CFAR
        functions so the requested Pfa is met. 1.0 = independent cells.
    """

    wf: Any
    settings: Any
    range_axis: np.ndarray
    velocity_axis: np.ndarray
    n_integrated: int = 1
    notch_bins: np.ndarray | None = None
    rd_cube: np.ndarray | None = None
    frame_index: int = 0
    guard: tuple[int, int] = (2, 2)
    train: tuple[int, int] = (4, 8)
    exclude: np.ndarray | None = None
    cell: tuple[int, int] | None = None
    invalid_bins: np.ndarray | None = None  # keep these last: Studio builds StageContext positionally
    train_efficiency: float = 1.0
    beamform: Any = None  # what the beamform stage returned (e.g. a BeamformResult with .covariance)
    looks: np.ndarray | None = None  # measured looks per range column (PipelineSettings.cfar_looks), or None


# --------------------------------------------------------------------------
# the registry itself
# --------------------------------------------------------------------------


@dataclass
class _Entry:
    func: Callable
    description: str
    source: str  # "builtin", a plugin file path, or the defining module's name


_REGISTRY: dict[str, dict[str, _Entry]] = {k: {} for k in KINDS}
_BUILTINS: dict[str, dict[str, _Entry]] = {k: {} for k in KINDS}
_loading_source: str | None = None  # set while load_plugin executes a file
_plugin_names: dict[str, set] = {}  # plugin path -> {(kind, name)} it registered last time
_just_registered: set = set()  # filled while load_plugin executes a file
_counter = itertools.count()


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"unknown stage kind {kind!r}; the pluggable stages are {list(KINDS)}")


def _first_doc_line(func) -> str:
    doc = (getattr(func, "__doc__", None) or "").strip()
    return doc.splitlines()[0].strip() if doc else ""


def register(
    kind: str,
    name: str,
    func: Callable | None = None,
    *,
    description: str = "",
    replace: bool = False,
    notch_bins: Callable | None = None,
):
    """Register ``func`` as stage ``name`` of ``kind``. Works as a decorator too.

    ``replace`` lets you overwrite a name registered elsewhere (including a
    built-in). Re-registering from the *same* plugin file or module is always
    allowed, so hot-reloading a plugin just works.

    ``notch_bins`` (clutter stages only, optional) is ``f(wf, settings, n_doppler)
    -> bool array`` naming the Doppler bins your filter empties, so CFAR can
    leave them out of its noise estimate. It is stored as ``func.notch_bins``.
    """
    _check_kind(kind)
    if not isinstance(name, str) or not name:
        raise ValueError("stage name must be a non-empty string")

    def deco(f):
        if not callable(f):
            raise TypeError(f"register({kind!r}, {name!r}) needs a function, got {type(f).__name__}")
        source = _loading_source or getattr(f, "__module__", "") or "?"
        old = _REGISTRY[kind].get(name)
        if old is not None and old.source != source and not replace:
            raise ValueError(
                f"a {kind} stage called {name!r} already exists (from {old.source}). "
                f"Pick another name, or pass replace=True to overwrite it."
            )
        if notch_bins is not None:
            f.notch_bins = notch_bins
        _REGISTRY[kind][name] = _Entry(f, description or _first_doc_line(f), source)
        if _loading_source is not None:
            _just_registered.add((kind, name))
        return f

    return deco if func is None else deco(func)


def unregister(kind: str, name: str) -> None:
    """Remove a registration. If it had overwritten a built-in, the built-in comes back."""
    _check_kind(kind)
    _REGISTRY[kind].pop(name, None)
    if name in _BUILTINS[kind]:
        _REGISTRY[kind][name] = _BUILTINS[kind][name]


def get(kind: str, name: str) -> Callable:
    """The function registered as ``name`` for stage ``kind``."""
    _check_kind(kind)
    try:
        return _REGISTRY[kind][name].func
    except KeyError:
        names = ", ".join(repr(n) for n in _REGISTRY[kind]) or "(none)"
        raise UnknownStageError(
            f"no {kind} stage called {name!r}. Registered {kind} stages: {names}. "
            f"If it lives in a plugin file, load it first with radarbench.registry.load_plugin(path)."
        ) from None


def available(kind: str) -> list[tuple[str, str]]:
    """``[(name, description), ...]`` for one stage kind, built-ins first."""
    _check_kind(kind)
    return [(n, e.description) for n, e in _REGISTRY[kind].items()]


def source_of(kind: str, name: str) -> str:
    """Where a stage came from: ``"builtin"``, a plugin path, or a module name."""
    get(kind, name)
    return _REGISTRY[kind][name].source


def resolve(kind: str, spec) -> Callable:
    """Turn a setting (a registry name or a function) into the stage function."""
    if callable(spec):
        return spec
    if isinstance(spec, str):
        return get(kind, spec)
    raise TypeError(f"the {kind} stage must be a registered name (str) or a function, got {spec!r}")


def stage_name(spec) -> str:
    """Readable name of a stage setting (its registry name, or the function's name)."""
    if isinstance(spec, str):
        return spec
    return getattr(spec, "__name__", repr(spec))


def load_plugin(path) -> list[tuple[str, str]]:
    """Import a plugin ``.py`` file (afresh every call) and return what it registered.

    Returns ``[(kind, name), ...]``. Registrations that an earlier version of
    the same file made but this version no longer makes are removed. If the
    file fails to import, :class:`PluginError` is raised with the reason, and
    the previous (working) registrations from that file are kept.
    """
    global _loading_source
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise PluginError(f"plugin file not found: {p}")
    key = str(p)
    before = {k: dict(v) for k, v in _REGISTRY.items()}
    mod_name = f"radarbench_plugin_{''.join(c if c.isalnum() else '_' for c in p.stem)}_{next(_counter)}"
    spec = importlib.util.spec_from_file_location(mod_name, p)
    if spec is None or spec.loader is None:
        raise PluginError(f"cannot import {p} (is it a .py file?)")
    module = importlib.util.module_from_spec(spec)
    _loading_source = key
    _just_registered.clear()
    try:
        sys.modules[mod_name] = module  # lets dataclasses / pickling inside the plugin work
        spec.loader.exec_module(module)
    except Exception as exc:
        # roll back anything half-registered by the broken version
        for k in KINDS:
            _REGISTRY[k].clear()
            _REGISTRY[k].update(before[k])
        raise PluginError(f"error while importing plugin {p.name}: {type(exc).__name__}: {exc}") from exc
    finally:
        _loading_source = None
        sys.modules.pop(mod_name, None)
    now = set(_just_registered)
    for k, n in _plugin_names.get(key, set()) - now:
        unregister(k, n)
    _plugin_names[key] = now
    return sorted(now, key=lambda kn: (KINDS.index(kn[0]), kn[1]))


def load_plugin_dir(folder) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Load every ``*.py`` in a folder. Returns (registered, {file: error message})."""
    done, errors = [], {}
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        return done, errors
    for f in sorted(folder.glob("*.py")):
        if f.name.startswith("_"):
            continue
        try:
            done += load_plugin(f)
        except PluginError as exc:
            errors[str(f)] = str(exc)
    return done, errors


def notch_bins_for(clutter_func, wf, settings, n_doppler: int):
    """Doppler bins a clutter stage empties (bool array) or None if unknown/none."""
    fn = getattr(clutter_func, "notch_bins", None)
    if fn is None:
        return None
    nb = fn(wf, settings, n_doppler)
    if nb is None:
        return None
    nb = np.asarray(nb, dtype=bool)
    if nb.shape != (n_doppler,):
        raise ValueError(f"notch_bins of the clutter stage has shape {nb.shape}, expected ({n_doppler},)")
    return nb if nb.any() else None


# --------------------------------------------------------------------------
# built-in stages
# --------------------------------------------------------------------------


def _builtin(kind, name, description, notch_bins=None):
    def deco(f):
        global _loading_source
        _loading_source = "builtin"
        try:
            register(kind, name, f, description=description, notch_bins=notch_bins)
        finally:
            _loading_source = None
        _BUILTINS[kind][name] = _REGISTRY[kind][name]
        return f

    return deco


# ---- clutter ---------------------------------------------------------------


@_builtin("clutter", "none", "No clutter removal: stationary objects (and leakage) stay in the data")
def clutter_none(cube, ctx):
    """Pass the data through unchanged."""
    return cube


def _notch_bins_mean(wf, settings, n_doppler):
    from .processing import clutter_notch_bins

    return clutter_notch_bins(settings.doppler_window, wf.n_pulses, n_doppler)


@_builtin(
    "clutter",
    "notch",
    "Subtract the window-weighted mean pulse: removes exactly-stationary echoes (zero-velocity notch)",
    notch_bins=_notch_bins_mean,
)
def clutter_notch(cube, ctx):
    """A perfectly still object returns the same echo every pulse; subtracting the
    (Doppler-window-weighted) average pulse deletes it and nothing that moves."""
    from .processing import get_window, remove_static_clutter

    return remove_static_clutter(cube, axis=-2, weights=get_window(ctx.settings.doppler_window, cube.shape[-2]))


def _mti_notch(order):
    def notch(wf, settings, n_doppler):
        # MTI is a filter along slow time with power gain |2 sin(pi f_d T)|^(2*order).
        # White noise comes out *coloured*: very quiet near zero Doppler, so those
        # cells would drag a CFAR's noise estimate down. Flag bins whose gain is
        # more than 20 dB below the canceller's average noise gain C(2*order, order).
        # (Cells deep inside the notch then have no training cells left and cannot
        # be detected at all: they are MTI "blind speeds", by design.)
        v = wf.velocity_axis(n_doppler)
        g = np.abs(2 * np.sin(np.pi * (2 * v / wf.wavelength) * wf.pri)) ** (2 * order)
        return g < 0.01 * math.comb(2 * order, order)

    return notch


@_builtin(
    "clutter",
    "mti1",
    "Two-pulse MTI canceller x[m]-x[m-1]: also removes slowly swaying clutter",
    notch_bins=_mti_notch(1),
)
def clutter_mti1(cube, ctx):
    """First-order moving-target-indication canceller (one pulse shorter)."""
    from .processing import mti_filter

    return mti_filter(cube, order=1, axis=-2)


@_builtin(
    "clutter",
    "mti2",
    "Three-pulse MTI canceller (1,-2,1): wider, deeper notch around zero velocity",
    notch_bins=_mti_notch(2),
)
def clutter_mti2(cube, ctx):
    """Second-order MTI canceller (two pulses shorter); attenuates slow targets more."""
    from .processing import mti_filter

    return mti_filter(cube, order=2, axis=-2)


# ---- cfar --------------------------------------------------------------------


MIN_TRAIN_FRACTION = 0.25
"""A cell whose ring keeps fewer than this fraction of its training cells after
the clutter-notch exclusion falls back to the full (un-excluded) ring."""


def _with_fallback(run, power, ctx):
    """Run a CFAR with the notch exclusion, but never leave a cell without training.

    Why: excluding the notch rows from training is right when only a few rows are
    affected (their noise was removed, they would bias the estimate low). A wide
    notch (e.g. a 3-pulse MTI) can cover the whole training ring of the cells in
    its middle; with zero training cells the threshold is undefined (inf x 0) and
    those cells could never detect, even a strong slow target the filter only
    attenuated. Such starved cells use the ordinary ring instead.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        if ctx.exclude is None:
            return run(None)
        res = run(ctx.exclude)
        gd, gr = ctx.guard
        td, tr = ctx.train
        n_full = (2 * (gd + td) + 1) * (2 * (gr + tr) + 1) - (2 * gd + 1) * (2 * gr + 1)
        starved = np.asarray(res.n_train) < max(1, MIN_TRAIN_FRACTION * n_full)
        if not np.any(starved):
            return res
        full = run(None)
        alpha = np.broadcast_to(np.asarray(res.alpha, dtype=float), power.shape).copy()
        n_train = np.broadcast_to(np.asarray(res.n_train), power.shape).copy()
        thr, noise = res.threshold.copy(), res.noise.copy()
        thr[starved], noise[starved] = full.threshold[starved], full.noise[starved]
        alpha[starved] = np.broadcast_to(np.asarray(full.alpha, dtype=float), power.shape)[starved]
        n_train[starved] = np.broadcast_to(np.asarray(full.n_train), power.shape)[starved]
        mask = np.where(starved, full.mask, res.mask)  # each mask is relative to its (dithered) map
        return CFARResult(mask, thr, noise, alpha, n_train)


def _equalise(power, ctx) -> bool:
    """``PipelineSettings.cfar_equalise``, for 2-D maps only (a single range bin has no range floor)."""
    return bool(getattr(ctx.settings, "cfar_equalise", False)) and np.ndim(power) == 2 and np.shape(power)[1] > 1


@_builtin("cfar", "ca", "Cell-averaging CFAR: noise = mean of the training ring (best in uniform noise)")
def cfar_ca(power, ctx):
    """2-D CA-CFAR with exact threshold for the requested Pfa."""
    from .cfar import ca_cfar_2d

    return _with_fallback(
        lambda ex: ca_cfar_2d(
            power,
            ctx.guard,
            ctx.train,
            ctx.settings.pfa,
            n_integrated=ctx.n_integrated,
            exclude=ex,
            cell_efficiency=ctx.train_efficiency,
            equalise=_equalise(power, ctx),
            looks=ctx.looks,
        ),
        power,
        ctx,
    )


@_builtin("cfar", "os", "Ordered-statistic CFAR: noise = k-th smallest training cell (robust to nearby targets)")
def cfar_os(power, ctx):
    """2-D OS-CFAR (k = os_k_frac of the training cells)."""
    from .cfar import os_cfar_2d

    def run(ex):
        if power.shape[1] == 1 and ctx.guard[1] == 0 and ctx.train[1] == 0:
            return _os_doppler_only(
                power,
                ctx.guard[0],
                ctx.train[0],
                ctx.settings.pfa,
                ctx.settings.os_k_frac,
                ctx.n_integrated,
                ex,
                ctx.train_efficiency,
            )
        return os_cfar_2d(
            power,
            ctx.guard,
            ctx.train,
            ctx.settings.pfa,
            ctx.settings.os_k_frac,
            n_integrated=ctx.n_integrated,
            exclude=ex,
            cell_efficiency=ctx.train_efficiency,
            equalise=_equalise(power, ctx),
            looks=ctx.looks,
        )

    return _with_fallback(run, power, ctx)


def _os_doppler_only(power, gd, td, pfa, k_frac, n_integrated, exclude, cell_efficiency=1.0):
    """OS-CFAR for a map with a single range bin (CW radars), vectorised.

    Gives the same result as ``os_cfar_2d`` (circular Doppler axis, excluded
    cells left out of the sorted training list), but sorts every cell's
    training window in one NumPy call instead of looping over thousands of rows.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    from .cfar import _alpha_os_eff, dequantise

    x = dequantise(power[:, 0])
    if exclude is not None:
        x = np.where(np.asarray(exclude, bool)[:, 0], np.inf, x)  # excluded cells sort to the end
    o = gd + td
    win = sliding_window_view(np.pad(x, o, mode="wrap"), 2 * o + 1)  # (n, 2o+1)
    cells = np.sort(np.concatenate([win[:, :td], win[:, td + 2 * gd + 1 :]], axis=1), axis=1)
    n_v = np.isfinite(cells).sum(axis=1)
    k_v = np.clip(np.rint(k_frac * n_v).astype(int), 1, np.maximum(n_v, 1))
    noise = np.take_along_axis(cells, (k_v - 1)[:, None], axis=1)[:, 0]
    alpha = np.full(x.shape, np.inf)
    for n, k in set(zip(n_v.tolist(), k_v.tolist())):
        if n >= 1:
            alpha[(n_v == n) & (k_v == k)] = _alpha_os_eff(n, k, pfa, n_integrated, cell_efficiency)
    noise = np.where(np.isfinite(noise), noise, 0.0)
    thr = (alpha * noise)[:, None]
    cut = dequantise(power[:, 0])[:, None]  # the cells under test, dithered like the training cells
    return CFARResult(cut > thr, thr, noise[:, None], alpha[:, None], n_v[:, None])


@_builtin("cfar", "log", "Log-CFAR: CA-CFAR on log-detected power (geometric mean, resists strong interferers)")
def cfar_log(power, ctx):
    """2-D log-CFAR calibrated for the requested Pfa."""
    from .cfar import log_cfar_2d

    return _with_fallback(
        lambda ex: log_cfar_2d(
            power,
            ctx.guard,
            ctx.train,
            ctx.settings.pfa,
            n_integrated=ctx.n_integrated,
            exclude=ex,
            cell_efficiency=ctx.train_efficiency,
            equalise=_equalise(power, ctx),
            looks=ctx.looks,
        ),
        power,
        ctx,
    )


# ---- angle ---------------------------------------------------------------------


def _snapshots(ctx):
    """The detected cell and its 3x3 (Doppler x range) neighbours, as (n_snap, n_rx)."""
    if ctx.cell is None or ctx.rd_cube is None:
        return None
    d, r = ctx.cell
    n_d, n_r = ctx.rd_cube.shape[1:]
    dd = [(d + k) % n_d for k in (-1, 0, 1)]
    rr = sorted({min(max(r + k, 0), n_r - 1) for k in (-1, 0, 1)})
    return ctx.rd_cube[:, dd][:, :, rr].reshape(ctx.rd_cube.shape[0], -1).T


@_builtin("angle", "bartlett", "Delay-and-sum beam scan: robust, resolution ~ one beamwidth")
def angle_bartlett(x, ctx):
    """Steer a beam over a grid of angles; the peak of the output power is the angle."""
    from .angle import estimate_az_el

    return estimate_az_el(x, ctx.wf, "bartlett", ctx.settings.angle_grid_deg)


@_builtin("angle", "mvdr", "Capon/MVDR beamformer from the 3x3 neighbouring cells: sharper peaks")
def angle_mvdr(x, ctx):
    """Minimum-variance beamformer; the covariance comes from neighbouring cells."""
    from .angle import estimate_az_el

    return estimate_az_el(x, ctx.wf, "mvdr", ctx.settings.angle_grid_deg, None, _snapshots(ctx))


@_builtin("angle", "fft", "Spatial FFT over the channels (fast; uniform arrays)")
def angle_fft(x, ctx):
    """Zero-padded FFT across the array elements."""
    from .angle import estimate_az_el

    return estimate_az_el(x, ctx.wf, "fft", ctx.settings.angle_grid_deg)


@_builtin("angle", "music", "MUSIC subspace method, one source, from the 3x3 neighbouring cells")
def angle_music(x, ctx):
    """Find the angle whose steering vector is most orthogonal to the noise subspace."""
    from .angle import cfg_steering, covariance, forward_backward, golden_max, music_spectrum, peak_angle

    wf = ctx.wf
    if np.ptp(wf.positions[:, 0]) == 0 and not wf.has_elevation:
        return 0.0, 0.0
    snaps = _snapshots(ctx)
    snaps = np.asarray(x)[None, :] if snaps is None else snaps
    cov = covariance(snaps)
    lin_h = np.ptp(wf.positions[:, 1]) == 0 and np.allclose(np.diff(np.sort(wf.positions[:, 0])), wf.element_spacing)
    if lin_h:
        cov = forward_backward(cov)  # valid for a uniform linear array
    cov = cov + 1e-3 * np.trace(cov).real / len(cov) * np.eye(len(cov))
    lim = wf.unambiguous_angle_deg
    if not wf.has_elevation:
        grid = (
            np.asarray(ctx.settings.angle_grid_deg)
            if ctx.settings.angle_grid_deg is not None
            else np.arange(-lim, lim + 1e-9, 0.5)
        )
        # Coarse grid finds the right peak; golden-section search on the MUSIC
        # spectrum itself then refines it off-grid. A parabola through grid
        # samples is the wrong shape for MUSIC's very narrow peaks and leaves a
        # bias that depends on where the truth falls between grid points.
        spec = music_spectrum(cov, cfg_steering(wf, grid), 1)
        i = int(np.argmax(spec))
        if 0 < i < len(grid) - 1:
            f = lambda a: float(music_spectrum(cov, cfg_steering(wf, np.array([a])), 1)[0])  # noqa: E731
            return golden_max(f, grid[i - 1], grid[i + 1]), 0.0
        return peak_angle(grid, spec), 0.0
    lim_e = wf.unambiguous_elevation_deg
    az_g, el_g = np.arange(-lim, lim + 1e-9, 2.0), np.arange(-lim_e, lim_e + 1e-9, 2.0)
    A, E = np.meshgrid(az_g, el_g, indexing="ij")
    spec = music_spectrum(cov, cfg_steering(wf, A.ravel(), E.ravel()), 1)
    i = int(np.argmax(spec))
    az, el = float(A.ravel()[i]), float(E.ravel()[i])
    fa = np.clip(np.arange(az - 3, az + 3.01, 0.25), -lim, lim)
    az = peak_angle(fa, music_spectrum(cov, cfg_steering(wf, fa, el), 1))
    fe = np.clip(np.arange(el - 3, el + 3.01, 0.25), -lim_e, lim_e)
    el = peak_angle(fe, music_spectrum(cov, cfg_steering(wf, az, fe), 1))
    return az, el


# ---- detections ------------------------------------------------------------------


@_builtin("detections", "none", "Keep every detection unchanged")
def detections_none(dets, ctx):
    """No post-filter."""
    return dets


_PSF_CACHE: dict = {}
SIDELOBE_MARGIN_DB = 3.0
"""Headroom: a detection up to this much *above* a stronger target's sidelobe envelope
still counts as that target's sidelobe (noise adds to a sidelobe and can lift it a little)."""


def point_spread_envelope(wf, settings, range_window):
    """Sidelobe envelope of this radar's processing, in power relative to the peak.

    Returns ``(env_doppler, env_range)``: ``env[l]`` = the highest power, relative to
    the main peak, that a point target puts ``l`` bins away along Doppler (same range
    column) or along range (same Doppler row).

    First principles: every FFT / matched filter turns a point target into a main
    lobe plus sidelobes (Hann window: -31 dB, rectangular / unweighted LFM pulse
    compression: -13 dB, falling with distance). A strong target's sidelobes can
    cross the CFAR threshold and look like extra targets. The envelope is measured,
    not assumed: noiseless point targets (on a bin centre and a quarter and half a
    bin off, since off-bin targets have higher sidelobes) are pushed through this
    radar's own range compression and Doppler FFT, and the largest relative power
    at each lag (and its neighbour lag, to cover sub-bin shifts) is kept.
    """
    from .processing import doppler_process, noncoherent_power
    from .simulate import Target, simulate_frame

    key = (
        repr(wf),
        str(range_window),
        str(settings.doppler_window),
        settings.range_fft_size,
        settings.doppler_fft_size,
    )
    if key in _PSF_CACHE:
        return _PSF_CACHE[key]
    ra = wf.range_axis(settings.range_fft_size)
    va = wf.velocity_axis(settings.doppler_fft_size)
    n_d = len(va)
    dv = abs(va[1] - va[0]) if n_d > 1 else 0.0
    measures = wf.measures_range and len(ra) > 2
    if measures:
        good = np.flatnonzero(ra > max(wf.min_range, 0.0) * 1.05 + 1e-9)
        r_idx = int(good[len(good) // 3]) if good.size else len(ra) // 3
        dr = abs(ra[1] - ra[0])
    env_d = np.zeros(n_d // 2 + 1)
    env_r = np.zeros(len(ra))
    for frac in (0.0, 0.25, 0.5):
        d_idx = n_d // 2 + n_d // 8
        tgt = Target(
            range=float(ra[r_idx] + frac * dr) if measures else 100.0,
            velocity=float(va[d_idx] + frac * dv),
            snr_db=60.0,
        )
        raw = simulate_frame(wf, [tgt], noise=False)
        if hasattr(wf, "to_virtual"):
            raw = wf.to_virtual(raw)
        rd = doppler_process(
            wf.range_compress(raw, range_window, settings.range_fft_size),
            settings.doppler_window,
            settings.doppler_fft_size or wf.n_pulses,
        )
        p = noncoherent_power(rd)
        d0, r0 = np.unravel_index(int(np.argmax(p)), p.shape)
        peak = p[d0, r0]
        col = p[:, r0] / peak
        lag_d = np.minimum(np.abs(np.arange(n_d) - d0), n_d - np.abs(np.arange(n_d) - d0))
        np.maximum.at(env_d, lag_d, col)
        if measures:
            row = p[d0, :] / peak
            lag_r = np.abs(np.arange(p.shape[1]) - r0)
            np.maximum.at(env_r, lag_r, row)
    # cover sub-bin shifts: a lag can be one bin closer or further than its nominal value
    for e in (env_d, env_r):
        e[:] = np.maximum(e, np.maximum(np.r_[e[1:], 0.0], np.r_[0.0, e[:-1]]))
        e[0] = 1.0
    _PSF_CACHE[key] = (env_d, env_r)
    return env_d, env_r


@_builtin(
    "detections", "sidelobes", "Drop detections that a stronger target's measured range/Doppler sidelobes can explain"
)
def detections_sidelobes(dets, ctx):
    """Sidelobe blanking: remove detections explainable as a stronger target's sidelobes.

    A detection B is dropped when a stronger detection A sits on the same Doppler
    row (|row difference| <= 1) or the same range column, and B's power is no more
    than ``SIDELOBE_MARGIN_DB`` above what A's measured sidelobe envelope
    (:func:`point_spread_envelope`) puts at B's distance from A. Anything stronger
    than that cannot be A's sidelobe and is kept. The price (textbook masking): a
    real weak target hidden under a strong target's sidelobes is dropped too.
    """
    if len(dets) < 2:
        return dets
    s = ctx.settings
    rw = ctx.wf.default_range_window if s.range_window == "default" else s.range_window
    env_d, env_r = point_spread_envelope(ctx.wf, s, rw)
    n_d = len(ctx.velocity_axis)
    margin = 10 ** (SIDELOBE_MARGIN_DB / 10)
    order = sorted(range(len(dets)), key=lambda i: -dets[i].power)
    kept: list[int] = []
    for i in order:
        b = dets[i]
        side = False
        for j in kept:
            a = dets[j]
            if a.range_bin < 0 or b.range_bin < 0 or a.doppler_bin < 0 or b.doppler_bin < 0:
                continue
            dd = abs(a.doppler_bin - b.doppler_bin)
            dd = min(dd, n_d - dd)
            dr = abs(a.range_bin - b.range_bin)
            lim = 0.0
            if dd <= 1 and dr < len(env_r):
                lim = max(lim, env_r[dr])
            if dr <= 1 and dd < len(env_d):
                lim = max(lim, env_d[dd])
            if lim > 0 and b.power <= a.power * lim * margin and (dd > 1 or dr > 1):
                side = True
                break
        if not side:
            kept.append(i)
    return [dets[i] for i in sorted(kept)]
