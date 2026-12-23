"""Ready-made SAR scenes, coffee-can recordings, and a single ``form_image`` entry point.

This is the GUI-free API that RadarBench Studio's SAR view uses (agreed with
studio-engineer; keep names and keys stable):

* :class:`SARScene` -- raw data + waveform + rail/track + default image grid + truth.
* :data:`SAR_SCENES` -- name -> zero-argument factory returning a SARScene.
* :func:`load_coffeecan_sar` -- a SAR-mode coffee-can WAV as a SARScene (no truth).
* :data:`IMAGE_FORMERS` -- name -> ``f(raw, ctx) -> complex image``; the same
  functions are registered as stage kind ``"sar_image"`` in :mod:`radarbench.registry`.
* :func:`form_image` -- one call: scene in, focused complex image out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .backprojection import backproject
from .geometry import Track, rail_track
from .omegak import omega_k
from .simdata import simulate_sar


@dataclass
class SARScene:
    """Everything needed to form and judge one SAR image.

    ``raw`` is ``(n_positions, n_fast)`` native samples; ``positions_x`` (m, along the
    rail) and optional ``positions_y``; ``x_grid`` / ``y_grid`` the default image grid
    (x along the rail, y boresight, y > 0); ``truth`` a list of ``(x, y, label)``
    point scatterers or None for recordings. ``track`` optionally carries full 3-D
    positions and timestamps.
    """

    name: str
    description: str
    wf: object
    raw: np.ndarray
    positions_x: np.ndarray
    x_grid: np.ndarray
    y_grid: np.ndarray
    positions_y: np.ndarray | None = None
    truth: list | None = None
    track: Track | None = None
    meta: dict = field(default_factory=dict)

    def get_track(self) -> Track:
        """The scene's track (built from positions_x / positions_y when none was given)."""
        return self.track if self.track is not None else rail_track(self.positions_x, self.positions_y)

    @property
    def aperture_m(self) -> float:
        """Synthetic-aperture length: span of the positions plus one step, m."""
        return self.get_track().length

    def context(self, window="hann", upsample: int = 8, aperture_window=None) -> dict:
        """The ``ctx`` dict passed to image formers."""
        return dict(
            wf=self.wf,
            positions_x=self.positions_x,
            positions_y=self.positions_y,
            x_grid=self.x_grid,
            y_grid=self.y_grid,
            track=self.get_track(),
            window=window,
            upsample=upsample,
            aperture_window=aperture_window,
        )


# --------------------------------------------------------------------------
# image formers (registry stage kind "sar_image")
# --------------------------------------------------------------------------


def backprojection_stage(raw, ctx) -> np.ndarray:
    """Time-domain backprojection: exact for any track; cost grows with pulses x pixels."""
    return backproject(
        raw,
        ctx["wf"],
        ctx.get("track") or rail_track(ctx["positions_x"], ctx.get("positions_y")),
        ctx["x_grid"],
        ctx["y_grid"],
        upsample=ctx.get("upsample", 8),
        window=ctx.get("window", "hann"),
        aperture_window=ctx.get("aperture_window"),
    )


def omega_k_stage(raw, ctx) -> np.ndarray:
    """Omega-k (range migration + Stolt): fast FFT imaging for straight, evenly spaced rails."""
    tr = ctx.get("track") or rail_track(ctx["positions_x"], ctx.get("positions_y"))
    return omega_k(
        raw,
        ctx["wf"],
        tr,
        ctx["x_grid"],
        ctx["y_grid"],
        window=ctx.get("window", "hann"),
        upsample=max(2, min(int(ctx.get("upsample", 4)), 8)),
        aperture_window=ctx.get("aperture_window"),
    )


IMAGE_FORMERS: dict[str, Callable] = {"backprojection": backprojection_stage, "omega_k": omega_k_stage}


def _register_stages() -> None:
    try:
        from .. import registry
    except ImportError:  # pragma: no cover
        return
    if "sar_image" not in getattr(registry, "KINDS", ()):
        return
    for name, f in IMAGE_FORMERS.items():
        try:
            registry._builtin("sar_image", name, (f.__doc__ or "").strip().splitlines()[0])(f)
        except Exception:  # an already-registered name (re-import): leave it
            pass


_register_stages()


def form_image(
    scene: SARScene,
    method: str = "backprojection",
    window="hann",
    upsample: int = 8,
    autofocus: bool = False,
    aperture_window=None,
):
    """Focused complex image ``(len(y_grid), len(x_grid))`` of a scene.

    ``method`` is a key of :data:`IMAGE_FORMERS` (or any registered ``sar_image``
    stage). ``autofocus=True`` runs phase-gradient autofocus afterwards
    (:func:`~radarbench.sar.pga_backprojection`). ``aperture_window`` tapers across
    positions: lower cross-range sidelobes for a wider main lobe.
    """
    f = IMAGE_FORMERS.get(method)
    if f is None:
        from .. import registry

        f = registry.get("sar_image", method)
    img = f(scene.raw, scene.context(window, upsample, aperture_window))
    if autofocus:
        from .autofocus import pga_backprojection

        img = pga_backprojection(img, scene.x_grid, scene.y_grid, scene.get_track(), scene.wf.wavelength)[0]
    return img


# --------------------------------------------------------------------------
# coffee-can recordings
# --------------------------------------------------------------------------


def load_coffeecan_sar(
    path,
    step_m: float = 0.0508,
    preset: str | None = None,
    f_start: float | None = None,
    f_stop: float | None = None,
    polarity: str | None = None,
    max_stop_s: float | None = None,
    subtract_mean: bool = True,
    reverse: bool = False,
    x_grid=None,
    y_grid=None,
    rail_direction: str | None = None,
    **kw,
) -> SARScene:
    """A SAR-mode coffee-can WAV as a :class:`SARScene` (truth None).

    The radar stops at rail positions ``step_m`` apart (2 inches in the MIT
    course); the ramps at each stop are averaged by
    :func:`radarbench.coffeecan.sar_positions`. ``preset`` (e.g. ``'mit_example'`` for
    MIT's own recordings: 2260-2590 MHz sweep, inverted channels, first 0.25 s of
    each stop) fills in the sweep and polarity; explicit arguments win.

    ``subtract_mean`` removes the average profile over all positions, as MIT's
    processing does. Why: anything that looks the same from every rail position --
    Tx-to-Rx leakage, the cart itself -- has no cross-range information and would
    otherwise paint a bright smear at short range; real scatterers change phase
    from stop to stop and survive.

    ``rail_direction`` says which way the cart moved during the recording, in the
    image's own axes (x to the right as seen from behind the radar looking
    down-range, y down-range):

    * ``'+x'`` (default; also ``'left_to_right'``): the first stop is at the left
      end of the rail and each later stop is ``step_m`` further right.
    * ``'-x'`` (also ``'right_to_left'``): the cart started at the right end.

    Why it matters, from first principles: a WAV file only stores stops in the
    order they were recorded. Imaging needs each stop's *position*. A scatterer
    at cross-range x0 is closest to the radar when the radar is at x0, so it is
    focused at whichever x the loader assigned to the stops where it was closest.
    Assign the stops in the wrong direction and every scatterer lands at -x0: a
    perfect left-right mirror, still sharp, so the image *looks* fine. The
    recording cannot tell the two cases apart; only you know which way you
    pushed the cart. With the default, a reflector placed to the right of the
    rail's centre appears at +x when the cart really moved left to right
    (checked with a hand-written beat signal in ``tests/test_sar.py``).

    MIT's published warehouse image (``preset='mit_example'``) matches
    ``rail_direction='-x'``: MIT's script numbers the stops with increasing
    cross-range ``Xa`` but its final ``fliplr(rot90(...))`` plots that axis
    reversed, so its "Crossrange (ft)" axis points opposite to ``Xa``. That is a
    plotting choice, not a processing error on either side (see docs/sar.md).

    ``reverse=True`` is the older spelling of ``rail_direction='-x'`` and still works.
    Extra ``kw`` go to ``sar_positions``.
    """
    from .. import coffeecan as cc

    direction = _rail_direction(rail_direction, reverse)
    p = dict(cc.PRESETS.get(preset, {})) if preset else {}
    if preset and preset not in cc.PRESETS:
        raise ValueError(f"unknown coffee-can preset {preset!r}; choose from {sorted(cc.PRESETS)}")
    f_start = f_start if f_start is not None else p.get("f_start", cc.DEFAULT_F_START)
    f_stop = f_stop if f_stop is not None else p.get("f_stop", cc.DEFAULT_F_STOP)
    polarity = polarity if polarity is not None else p.get("polarity", "auto")
    if max_stop_s is None and preset == "mit_example":
        max_stop_s = 0.25
    ramp_s = p.get("ramp_s", cc.RAMP_S)
    fs, data = cc.read_wav(str(path), dtype=np.float32)
    sync, video = cc.split_channels(data)
    del data
    prof = cc.sar_positions(sync, video, fs, ramp_s=ramp_s, polarity=polarity, max_stop_s=max_stop_s, **kw)
    if subtract_mean and len(prof) > 1:
        prof = prof - prof.mean(axis=0, keepdims=True)
    wf = cc.coffee_can_fmcw(f_start=f_start, f_stop=f_stop, ramp_s=ramp_s, fs=fs)
    pos = (np.arange(len(prof)) - (len(prof) - 1) / 2) * step_m
    if direction == "-x":
        pos = pos[::-1].copy()  # first recorded stop is at the right (+x) end
    if x_grid is None:
        x_grid = np.arange(-25.0, 25.0 + 1e-9, 0.25)
    if y_grid is None:
        y_grid = np.arange(2.0, min(wf.max_range, 120.0), 0.15)
    return SARScene(
        name=str(path),
        description=f"coffee-can SAR recording, {len(prof)} rail positions "
        f"{step_m * 100:.2f} cm apart, sweep {f_start / 1e6:.0f}-{f_stop / 1e6:.0f} MHz",
        wf=wf,
        raw=prof,
        positions_x=pos,
        x_grid=np.asarray(x_grid, float),
        y_grid=np.asarray(y_grid, float),
        truth=None,
        meta=dict(
            fs=fs,
            preset=preset,
            polarity=polarity,
            subtract_mean=subtract_mean,
            reverse=direction == "-x",
            rail_direction=direction,
        ),
    )


_DIRECTIONS = {"+x": "+x", "left_to_right": "+x", "-x": "-x", "right_to_left": "-x"}


def _rail_direction(rail_direction, reverse: bool) -> str:
    """Resolve ``rail_direction`` (and the older ``reverse`` flag) to '+x' or '-x'."""
    if rail_direction is None:
        return "-x" if reverse else "+x"
    d = _DIRECTIONS.get(str(rail_direction).strip().lower())
    if d is None:
        raise ValueError(f"rail_direction must be one of {sorted(_DIRECTIONS)}, got {rail_direction!r}")
    if reverse and d != "-x":
        raise ValueError("reverse=True means rail_direction='-x'; pass only one of them")
    return d


# --------------------------------------------------------------------------
# built-in simulated scenes
# --------------------------------------------------------------------------


def _coffee_can_wf():
    from .. import coffeecan as cc

    return cc.coffee_can_fmcw()


def _coffee_points() -> SARScene:
    wf = _coffee_can_wf()
    pos = (np.arange(48) - 23.5) * 0.0508  # 8 ft rail, 2-inch steps
    truth = [(-3.0, 25.0, "A"), (4.0, 40.0, "B"), (0.0, 30.0, "C")]
    raw = simulate_sar(wf, Track.rail(pos), [(x, y, 5.0) for x, y, _ in truth], rng=11)
    return SARScene(
        "coffee_can_points",
        "MIT coffee-can radar (2.4 GHz ISM sweep), 8 ft rail in 2-inch steps, three corner reflectors",
        wf,
        raw,
        pos,
        np.arange(-8, 8, 0.05),
        np.arange(20, 45, 0.1),
        truth=truth,
    )


def _coffee_close_pair() -> SARScene:
    wf = _coffee_can_wf()
    pos = (np.arange(48) - 23.5) * 0.0508
    tr = Track.rail(pos)
    # Two reflectors at the same range return *in phase*; two in-phase sincs only show a dip once
    # they are about 1.5 x lambda R / (2 L) apart (the Rayleigh spacing gives none). At 1.6 x an
    # untapered aperture separates them by ~5 dB and a Hann-tapered one merges them: an A/B test.
    sep = 1.6 * wf.wavelength * 30.0 / (2 * tr.length)
    truth = [(-sep / 2, 30.0, "left"), (sep / 2, 30.0, "right")]
    raw = simulate_sar(wf, tr, [(x, y, 10.0) for x, y, _ in truth], rng=12)
    return SARScene(
        "coffee_can_close_pair",
        f"two in-phase reflectors {sep:.2f} m apart at 30 m (1.6 x "
        "lambda R / 2L): an untapered aperture separates them, a Hann-tapered one merges them",
        wf,
        raw,
        pos,
        np.arange(-4, 4, 0.02),
        np.arange(26, 34, 0.05),
        truth=truth,
    )


def _fmcw77_rail() -> SARScene:
    from ..waveforms import FMCW

    wf = FMCW(
        fc=76.5e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6, n_samples=400, n_chirps=1
    )
    v = wf.wavelength / 4 / wf.pri  # lambda/4 per chirp: about 19.5 m/s (a car passing a parked row)
    n = 400
    tr = Track.linear([-(n - 1) * v * wf.pri / 2, 0, 0], [v, 0, 0], n, wf.pri)
    truth = [(-0.5, 12.0, "A"), (0.4, 14.0, "B"), (0.0, 16.0, "C")]
    raw = simulate_sar(wf, tr, [(x, y, 0.0) for x, y, _ in truth], rng=13)
    return SARScene(
        "fmcw77_rail",
        "77 GHz automotive FMCW on a car at ~70 km/h, side-looking, lambda/4 per chirp",
        wf,
        raw,
        tr.x,
        np.arange(-1.5, 1.5, 0.01),
        np.arange(11, 17, 0.02),
        truth=truth,
        track=tr,
    )


def _pulsed_points() -> SARScene:
    from ..waveforms import LFMPulse, Pulsed

    wf = Pulsed(
        fc=3.0e9,
        pulse=LFMPulse(width=2e-6, bandwidth_hz=150e6),
        pri=8e-6,
        n_pulses=1,
        sample_rate=200e6,
        blank_during_tx=False,
    )
    lam = wf.wavelength
    n = 400
    tr = Track.rail((np.arange(n) - (n - 1) / 2) * lam / 4)
    truth = [(-4.0, 300.0, "A"), (4.0, 306.0, "B")]
    raw = simulate_sar(wf, tr, [(x, y, 0.0) for x, y, _ in truth], rng=14)
    return SARScene(
        "pulsed_points",
        "3 GHz pulsed LFM radar (150 MHz chirp) on a rail, lambda/4 steps",
        wf,
        raw,
        tr.x,
        np.arange(-10, 10, 0.1),
        np.arange(294, 312, 0.1),
        truth=truth,
        track=tr,
    )


SAR_SCENES: dict[str, Callable[[], SARScene]] = {
    "coffee_can_points": _coffee_points,
    "coffee_can_close_pair": _coffee_close_pair,
    "fmcw77_rail": _fmcw77_rail,
    "pulsed_points": _pulsed_points,
}
