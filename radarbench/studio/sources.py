"""Where frames come from: simulated scenarios, recordings of any radar, and maps a radar has already processed."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def is_real(source) -> bool:
    """Whether ``source`` holds raw data of a real radar (and not of a simulation, whose truth is known)."""
    from ..bench import FileSource

    return isinstance(source, FileSource) and not isinstance(source, TruthRecording)


def parse_params(text: str | None) -> dict:
    """``"n_rx=4, fc=77e9, layout=virtual"`` -> ``{"n_rx": 4, "fc": 77e9, "layout": "virtual"}``."""
    out = {}
    for part in filter(None, (q.strip() for q in (text or "").split(","))):
        if "=" not in part:
            raise ValueError(f"expected key=value, got {part!r}")
        k, v = (x.strip() for x in part.split("=", 1))
        for conv in (int, float):
            try:
                out[k] = conv(v)
                break
            except ValueError:
                continue
        else:
            out[k] = {"true": True, "false": False, "none": None}.get(v.lower(), v)
    return out


class _Reiterable:
    """An iterable that opens a fresh reader every time it is iterated, so the
    recording can be read more than once (e.g. A and B run one after the other)."""

    def __init__(self, make):
        self._make = make

    def __iter__(self):
        return iter(self._make())


FILE_KINDS = ("device", "raw", "dca1000", "wav_doppler", "wav_ranging", "aeris10")


@dataclass
class FileParams:
    """Everything needed to read a recording and describe its waveform.

    * ``raw``: flat binary, frames of ``(n_rx, n_pulses, n_fast)``.
    * ``dca1000``: TI mmWave + DCA1000 ``adc_data.bin`` (complex, 2 LVDS lanes).
    * ``wav_doppler`` / ``wav_ranging``: MIT coffee-can radar audio recording
      (left = sync, right = video) in Doppler (CW) or ranging (FMCW) mode.
    * ``aeris10``: AERIS-10 capture (raw USB stream ``.bin`` or GUI ``.h5``);
      frames are already range-Doppler maps (see :class:`MapSource`).
    * ``device``: any radar with an adapter in :mod:`radarbench.devices`;
      ``extra["device"]`` names the adapter ("" = auto-detect from the file
      name) and ``extra["params"]`` holds its keyword parameters.
    """

    kind: str = "raw"
    path: str = ""
    # FMCW waveform (raw / dca1000)
    fc: float = 77e9
    bandwidth: float = 1.0e9
    chirp_duration: float = 40e-6
    idle_time: float = 10e-6
    sample_rate: float = 10e6
    n_rx: int = 4
    n_pulses: int = 128  # chirps per frame (per transmitter for dca1000)
    n_fast: int = 256  # ADC samples per chirp
    n_tx: int = 1
    sample_format: str = "complex64"
    order: str = "pulse,rx,fast"
    offset_bytes: int = 0
    # coffee-can
    wav_block: int = 4410  # Doppler mode: audio samples per frame (0.1 s at 44.1 kHz)
    ramps_per_frame: int = 16  # ranging mode
    max_frames: int | None = None
    # +1 = trust the file's velocity sign; -1 = flip it (for receivers whose mixer mirrors the
    # spectrum, so an object walking away reads as approaching). See doppler_sign_support().
    doppler_sign: int = 1
    extra: dict = field(default_factory=dict)


def make_file_source(p: FileParams):
    """Build a :class:`radarbench.bench.FileSource` (truth = None) from :class:`FileParams`."""
    from .. import coffeecan, datasets
    from ..bench import FileSource
    from ..waveforms import FMCW

    path = str(Path(p.path))
    if not Path(path).is_file():
        raise FileNotFoundError(f"no such file: {path}")
    sign = _check_sign(p.doppler_sign)
    if sign == -1 and p.kind not in ("aeris10", "device", "raw"):
        raise ValueError(doppler_sign_support(p.kind)[1])
    if p.kind == "aeris10":
        return aeris10_source(
            path, subframe=int(p.extra.get("subframe", 0)), max_frames=p.max_frames, doppler_sign=sign
        )
    if p.kind == "device":
        return make_device_source(
            path, p.extra.get("device") or None, p.extra.get("params"), p.max_frames, doppler_sign=sign
        )
    if p.kind == "raw":
        real = p.sample_format.endswith("_real")
        wf = FMCW(
            fc=p.fc,
            bandwidth=p.bandwidth,
            chirp_duration=p.chirp_duration,
            idle_time=p.idle_time,
            sample_rate=p.sample_rate,
            n_samples=p.n_fast,
            n_chirps=p.n_pulses,
            n_rx=p.n_rx,
            complex_adc=not real,
            chirps_reversed=sign == -1,
        )  # see _flip_slow_time
        frames = _Reiterable(
            lambda: (
                _flip_slow_time(c, sign)
                for c in datasets.read_raw_cube(
                    path, p.n_rx, p.n_pulses, p.n_fast, p.sample_format, p.order, p.offset_bytes, p.max_frames
                )
            )
        )
    elif p.kind == "dca1000":
        wf = FMCW(
            fc=p.fc,
            bandwidth=p.bandwidth,
            chirp_duration=p.chirp_duration,
            idle_time=p.idle_time,
            sample_rate=p.sample_rate,
            n_samples=p.n_fast,
            n_chirps=p.n_pulses,
            n_rx=p.n_rx * p.n_tx,
        )
        frames = _Reiterable(
            lambda: datasets.read_ti_dca1000(path, p.n_fast, p.n_pulses, p.n_rx, p.n_tx, p.max_frames, "virtual")
        )
    elif p.kind == "wav_doppler":
        fs, data = coffeecan.read_wav(path)
        # which channel is the video? coffeecan.split_channels decides from the signals themselves
        # (sync = the square wave; with sync off, video = the louder channel), so swapped cables work
        _, video = coffeecan.split_channels(data, fs=fs)
        # A single real audio channel has a mirror-symmetric spectrum: every target appears at
        # +f_D AND -f_D, so speed is measured but its sign (towards / away) is not - a one-channel
        # radar cannot tell. The real samples go to the pipeline unchanged (complex_adc=False):
        # radarbench's CW waveform keeps one half of the spectrum, which reads as positive speeds,
        # and marks the emptied half (Waveform.invalid_doppler_bins) so the CFAR neither trains
        # on those near-zero cells (they would drag its noise estimate down and cause false
        # alarms at the edges) nor reports detections there.
        wf = coffeecan.coffee_can_doppler(fs=fs, block=p.wav_block)
        n = p.wav_block

        def gen():
            k = 0
            for s in range(0, len(video) - n + 1, n):
                if p.max_frames is not None and k >= p.max_frames:
                    return
                blk = video[s : s + n] - np.mean(video[s : s + n])
                yield blk.astype(float).reshape(1, n, 1)
                k += 1

        frames = _Reiterable(gen)
    elif p.kind == "wav_ranging":
        fs, data = coffeecan.read_wav(path)
        sync, video = coffeecan.split_channels(data, fs=fs)
        _, prof = coffeecan.ranging_profiles(sync, video, fs)
        m = p.ramps_per_frame
        wf = coffeecan.coffee_can_fmcw(fs=fs, n_ramps=m)
        if len(prof) < m:
            raise ValueError(
                f"only {len(prof)} ramps found in {Path(path).name}; need {m} per frame "
                "(is the sync channel on the left?)"
            )

        def gen():
            for k, s in enumerate(range(0, len(prof) - m + 1, m)):
                if p.max_frames is not None and k >= p.max_frames:
                    return
                yield prof[s : s + m][None]

        frames = _Reiterable(gen)
    else:
        raise ValueError(f"unknown file kind {p.kind!r}; choose from {FILE_KINDS}")
    # re-iterable: every pass opens a fresh reader
    return FileSource(frames, wf, name=Path(path).name, description=f"recording ({p.kind})")


@dataclass
class MapFrame:
    """One already-processed frame. ``power`` is None for detection-only data (points/speed/tracks)."""

    t: float
    power: np.ndarray | None = None  # (n_doppler, n_range) linear power, velocity ascending
    range_axis: np.ndarray | None = None
    velocity_axis: np.ndarray | None = None
    detections: list | None = None  # detections the *device* made (shown for comparison / used as input)
    tracks: list | None = None  # tracks the device made: dicts with x, y (+ vx, vy, id ...)


class MapSource:
    """Frames that arrive *already processed* (range-Doppler maps, or detections).

    Some radars do the FFTs on board and only send results. Then the stages
    before CFAR (clutter removal, windows, range/Doppler FFTs) cannot be
    changed, so only the later stages of chains A and B run:

    * ``kind == "rd"`` (a map per frame, e.g. AERIS-10): **CFAR** + peak
      grouping + **detection filter**. The device's own detections, if any, are
      drawn as magenta diamonds for comparison.
    * ``kind == "points"`` / ``"speed"`` / ``"tracks"`` (only detections or
      tracks): the **detection filter** of A and B runs on the device's
      detections, and radarbench's tracker follows each chain's output.

    ``make_frames`` is a zero-argument function returning an iterator of
    :class:`MapFrame` (called afresh for every run).
    """

    is_map_source = True

    def __init__(
        self,
        make_frames,
        kind: str = "rd",
        name: str = "recording",
        description: str = "",
        waveform=None,
        frame_period: float = 0.1,
    ):
        self._make = make_frames
        self.kind = kind
        self.name = name
        self.description = description
        self.waveform = waveform
        self.n_frames = None
        self.frame_period = frame_period

    def maps(self):
        return iter(self._make())


def aeris10_source(path, subframe: int = 0, max_frames: int | None = None, doppler_sign: int = 1) -> MapSource:
    """AERIS-10 capture (raw USB stream ``.bin`` or GUI ``.h5``) as a :class:`MapSource`.

    The AERIS-10 radar's FPGA does range compression and the Doppler FFT itself
    and streams 64-range x 32-Doppler maps (two staggered-PRF sub-frames of 16
    Doppler bins). Chains A and B run their CFAR on sub-frame ``subframe``;
    the FPGA's own CFAR flags (velocity unwrapped across the two PRFs by
    :func:`radarbench.aeris10.detections`) are shown for comparison.
    """
    from .. import aeris10

    path = str(path)

    def make():
        reader = (
            aeris10.read_hdf5(path) if Path(path).suffix.lower() in (".h5", ".hdf5") else aeris10.read_capture(path)
        )
        for i, fr in enumerate(reader):
            if max_frames is not None and i >= max_frames:
                return
            power, ra, va = fr.to_radarbench_power(subframe, doppler_sign)
            order = np.argsort(va)  # keep velocity ascending whichever sign was chosen
            yield MapFrame(
                i * 32 * aeris10.PRI_LONG,
                power[order],
                ra,
                va[order],
                aeris10.detections(fr, doppler_sign=doppler_sign),
            )

    return MapSource(
        make,
        "rd",
        Path(path).name,
        "AERIS-10 capture (already range-Doppler processed)",
        aeris10.aeris10_waveform("long", subframe),
        32 * aeris10.PRI_LONG,
    )


def _points_to_detections(points) -> list:
    """radarbench PointCloud -> list of Detection (no range/Doppler bins: -1)."""
    from ..detection import Detection

    if points is None:
        return []
    n = len(np.atleast_1d(points.range))
    snr = np.atleast_1d(points.snr_db) if len(np.atleast_1d(points.snr_db)) == n else np.zeros(n)
    el = np.atleast_1d(points.elevation_deg) if len(np.atleast_1d(points.elevation_deg)) == n else np.zeros(n)
    return [
        Detection(
            float(points.range[k]),
            float(points.velocity[k]),
            float(points.azimuth_deg[k]),
            float(snr[k]),
            0.0,
            -1,
            -1,
            float(el[k]),
        )
        for k in range(n)
    ]


def _rd_to_power(rd, axes: dict | None):
    """Device map -> (power[doppler, range], range_axis, velocity_axis) with velocity ascending."""
    rd = np.asarray(rd)
    power = np.abs(rd) ** 2 if np.iscomplexobj(rd) else rd.astype(float)
    axes = axes or {}
    dims = tuple(axes.get("dims", ("doppler", "range")))
    if dims == ("range", "doppler"):
        power = power.T
    elif dims != ("doppler", "range"):
        raise ValueError(f"Studio can show range-Doppler maps only; this device's map has dims {dims}")
    ra = np.asarray(axes.get("range", np.arange(power.shape[1])), dtype=float)
    va = np.asarray(axes.get("velocity", np.arange(power.shape[0])), dtype=float)
    order = np.argsort(va)
    return power[order], ra, va[order]


def device_names() -> list[tuple[str, str, str]]:
    """``[(name, kind, description)]`` of the device adapters in :mod:`radarbench.devices` (may be empty)."""
    try:
        from .. import devices

        return list(devices.list_devices())
    except Exception:
        return []


def _check_sign(sign) -> int:
    try:
        sign = int(sign)
    except (TypeError, ValueError):
        sign = 0
    if sign not in (1, -1):
        raise ValueError(f"doppler_sign must be +1 or -1, got {sign!r}")
    return sign


def _flip_slow_time(cube, sign: int):
    """Negate every velocity in a raw cube ``(n_rx, n_pulses, n_fast)`` by reversing the pulse order.

    Why this works: a target at radial speed v advances the echo phase by the same step
    -4*pi*v*T/lambda from one pulse to the next (T = pulse spacing). Reading the pulses
    backwards turns every step into its opposite, exactly what a target at -v would give;
    range (which lives in fast time) is untouched. The waveform must then say
    ``chirps_reversed=True``: the beat tone still carries the Doppler shift of the velocity
    as recorded, and the pipeline needs that sign to remove the range-Doppler coupling.
    """
    return cube if sign == 1 else np.ascontiguousarray(np.asarray(cube)[:, ::-1, :])


def doppler_sign_support(kind: str, device: str | None = None) -> tuple[bool, str]:
    """Can Studio flip the velocity sign for this source? ``(ok, plain-language reason)``.

    A receiver measures velocity from the direction the echo phase turns, chirp to chirp.
    If its mixer swaps I and Q (or uses -sin instead of +sin), the spectrum is mirrored and
    every object moving away reads as approaching. Documentation cannot always prove which
    way a given board is wired, so adapters accept ``doppler_sign=-1``; check once with
    someone walking *away* from the radar: their velocity must read positive.
    """
    if kind == "wav_doppler":
        return False, (
            "A coffee-can recording in Doppler mode has a single real audio channel. A real signal "
            "cannot tell +f from -f, so the direction (towards / away) is unknowable and there is "
            "nothing to flip: only the speed is measured."
        )
    if kind == "wav_ranging":
        return False, (
            "The coffee-can ranging decoder follows the published design, whose sign is fixed by the "
            "ramp direction; no flip is needed."
        )
    if kind == "dca1000":
        return False, (
            "For TI DCA1000 captures use File type 'Any radar (device adapters)' with device "
            "ti-dca1000, which has its own documented doppler_sign switch (it also handles TDM-MIMO "
            "phase correction consistently)."
        )
    if kind in ("raw", "aeris10"):
        return True, "flip by reversing the order of the pulses (raw) or the velocity axis (AERIS-10)"
    if kind == "device":
        if not device:
            return True, "applies once the device is known (auto-detected from the file name)"
        try:
            import inspect

            from .. import devices

            adapter = devices.get_device(device)
            if "doppler_sign" in inspect.signature(adapter.open).parameters:
                return True, f"{device} accepts doppler_sign"
            src = inspect.getsource(type(adapter))
        except Exception:
            return False, f"unknown device {device!r}"
        if "doppler_sign" in src:
            return True, f"{device} accepts doppler_sign"
        return False, (
            f"The {device} adapter has no doppler_sign option: its velocity sign is fixed by its "
            "format documentation, so there is nothing to flip."
        )
    return False, f"no Doppler-sign switch for file kind {kind!r}"


def make_device_source(
    path, device: str | None = None, params: dict | None = None, max_frames=None, doppler_sign: int = 1
):
    """Open any radar's recording through the :mod:`radarbench.devices` adapter registry.

    Routing by the adapter's ``kind``:

    * ``raw`` -> :class:`radarbench.bench.FileSource`: the **full** chains A and B run.
    * ``rd`` -> :class:`MapSource`: CFAR onward.
    * ``points`` / ``speed`` / ``tracks`` -> :class:`MapSource`: detection filter + tracker, display.
    """
    from .. import devices
    from ..bench import FileSource

    path = str(path)
    if not Path(path).exists():
        raise FileNotFoundError(f"no such file: {path}")
    params = dict(params or {})
    if not device:
        cands = devices.guess_device(path)
        if len(cands) != 1:
            names = [n for n, _, _ in device_names()]
            raise ValueError(
                f"cannot tell which device recorded {Path(path).name}: matching adapters "
                f"{cands or 'none'}. Pick one from the list (installed: {names or 'none yet'})."
            )
        device = cands[0]
    adapter = devices.get_device(device)
    kind = adapter.kind
    sign = _check_sign(doppler_sign)
    if sign == -1:
        ok, why = doppler_sign_support("device", device)
        if not ok:
            raise ValueError(why)
        if int(params.get("doppler_sign", 1)) == -1:
            raise ValueError(
                "doppler_sign=-1 given twice (Studio switch and device settings): the two flips "
                "would cancel. Use only one."
            )
        params["doppler_sign"] = -1
    name = f"{Path(path).name} [{device}]"

    def frames():
        for k, fr in enumerate(devices.open_recording(path, device, **params)):
            if max_frames is not None and k >= max_frames:
                return
            yield fr

    if kind == "raw":
        first = next(iter(frames()), None)
        if first is None or first.raw is None:
            raise ValueError(f"{device}: the recording contains no raw frames")
        if first.waveform is None:
            raise ValueError(
                f"{device}: the adapter could not describe the waveform; give its parameters "
                "(see the adapter's documentation)"
            )
        if (first.meta or {}).get("truth") is not None:  # e.g. a radarbench .orad.npz saved from a simulation
            return TruthRecording(frames, first.waveform, name, adapter.description + " (with ground truth)")
        return FileSource(
            _Reiterable(lambda: (f.raw for f in frames())), first.waveform, name=name, description=adapter.description
        )

    def make():
        for k, fr in enumerate(frames()):
            dets = list(fr.detections) if fr.detections is not None else _points_to_detections(fr.points)
            if kind == "rd" and fr.rd is not None:
                power, ra, va = _rd_to_power(fr.rd, fr.rd_axes)
                yield MapFrame(fr.t, power, ra, va, dets or None, fr.tracks)
            else:
                yield MapFrame(fr.t, None, None, None, dets, fr.tracks)

    return MapSource(make, kind, name, adapter.description, None)


class TruthRecording:
    """A recording of raw frames that also stores the true targets of every frame.

    radarbench's native format (``.orad.npz``) can save a simulation together with
    its truth. Then a recording can be scored exactly like a scenario: pd,
    false alarms and range / velocity / angle errors. Moving targets are
    scored; stationary ones are real objects that count neither as hits nor as
    false alarms (as in :class:`radarbench.bench.Scenario`).

    Implements the source protocol of :mod:`radarbench.bench`: ``.waveform``,
    ``.n_frames``, ``.frames()`` and ``.frames_full()``.
    """

    def __init__(self, make_frames, waveform, name="recording", description=""):
        self._make = make_frames
        self.waveform = waveform
        self.name = name
        self.description = description
        self.n_frames = None
        self.frame_period = waveform.dwell_time

    @staticmethod
    def _polar(t):
        return t.at(0.0) if not hasattr(t, "velocity") else t  # CartesianTarget -> polar Target now

    def frames_full(self, n_frames=None):
        """Yield ``(t, raw, scored_truth, all_truth)`` (bench's source protocol)."""
        for k, fr in enumerate(self._make()):
            if n_frames is not None and k >= n_frames:
                return
            all_truth = [self._polar(t) for t in (fr.meta or {}).get("truth") or []]
            scored = [t for t in all_truth if abs(t.velocity) > 0]
            yield fr.t, np.asarray(fr.raw), scored, all_truth

    def frames(self, n_frames=None):
        for t, raw, scored, _ in self.frames_full(n_frames):
            yield t, raw, scored

    _frames_full = frames_full  # older name, kept for compatibility


def export_scenario(name: str, path, n_frames: int | None = None) -> int:
    """Save a scenario's raw frames *with truth* as a radarbench native recording (``.orad.npz``).

    Useful to share exactly the data a comparison ran on, or to try the
    recording-reading path with known answers. Returns the number of frames.
    """
    from ..devices import Frame, native

    sc = get_scenario(name, n_frames)
    frames, truth = [], []
    for t, raw, _, all_truth in sc.frames_full():
        frames.append(Frame(t=t, raw=raw, waveform=sc.waveform))
        truth.append(all_truth)
    native.write_recording(
        str(path), frames, waveform=sc.waveform, truth=truth, attrs={"scenario": name, "description": sc.description}
    )
    return len(frames)


def scenario_names() -> list[tuple[str, str]]:
    from ..bench import SCENARIOS

    return [(k, getattr(v, "description", "")) for k, v in SCENARIOS.items()]


def get_scenario(name: str, n_frames: int | None = None):
    """A scenario by name, optionally with a different number of frames."""
    from ..bench import SCENARIOS

    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}")
    sc = SCENARIOS[name]
    if n_frames:
        sc = sc.with_(n_frames=int(n_frames))
    return sc
