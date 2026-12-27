"""MATLAB ``.mat`` files, in and out.

Many radar engineers keep recordings and results in MATLAB. This module reads their raw data into RadarBench and
writes RadarBench's data so that MATLAB opens it with a plain ``load``.

Reading
-------
A ``.mat`` file is a set of named arrays. It says nothing about which axis is which or how the radar was set, so
unless RadarBench wrote the file you have to say both::

    radar = rb.FMCW(fc=77e9, ...)                                  # your radar's settings
    for frame in open_recording("run1.mat", device="matlab", waveform=radar):
        result = rb.RadarPipeline(frame.waveform).process(frame.raw)

``dims`` names the axes. The default, ``("fast", "rx", "pulse")``, is the *radar data cube* of MathWorks' Phased Array
System Toolbox and Radar Toolbox: samples within a pulse, then array elements, then pulses. A fourth axis may be
``"frame"`` (several recordings in one array) or ``"tx"`` (transmitters that took turns, one after another: pulses are
then put back in the order they were sent). ``variable`` names the array; without it, the only suitable one is taken.

Signs
-----
* **FMCW.** MATLAB's ``dechirp(x, xref)`` computes ``xref .* conj(x)``. That is RadarBench's own model: the beat tone is
  at positive frequency and moving away is positive speed. Data mixed the other way round shows targets mirrored in
  range (at ``max_range - R``): pass ``conjugate=True``.
* **Pulsed.** The echo's phase is ``exp(-j 2 pi fc tau)`` in both.
* **Left and right.** In MATLAB azimuth grows to the *left* of the direction the array looks, in RadarBench to the
  right; and ``phased.ULA`` numbers its elements from right to left. ``mirror=True`` reverses the receivers, which
  turns data from such an array into RadarBench's left-to-right order (one transmitter only; otherwise give the real
  antenna positions in the waveform).
* **Chirped pulses.** MATLAB's ``phased.LinearFMWaveform`` sweeps from 0 to B by default, RadarBench's ``LFMPulse`` from
  -B/2 to B/2. Read without care, ranges come out short by a quarter of the pulse's length (c tau / 4). Simulate with
  ``'SweepInterval','Symmetric'``, or shift the data by -B/2 in frequency before writing it.

``doppler_sign=-1`` flips the speeds of a radar with one transmitter by reversing the order of its pulses.

Writing
-------
:func:`write_matlab` stores ``data`` (samples x receivers x pulses x frames, single precision), ``t``, a struct ``radar``
with the settings in SI units, and, when frames carry detections, a struct ``detections`` with one column vector per
quantity. In MATLAB::

    s = load('run1.mat');
    plot(abs(fft(s.data(:, 1, 1, 1))))      % beat spectrum of the first receiver, first pulse, first frame

Files up to version 7 need SciPy (``pip install scipy``), version 7.3 needs h5py (``pip install "radarbench[hdf5]"``).
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from ..detection import Detection
from . import Adapter, Frame, register_device
from .native import waveform_from_dict, waveform_to_dict

CUBE = ("fast", "rx", "pulse")  # MathWorks' radar data cube
_AXES = ("fast", "rx", "pulse", "tx", "frame")
_COLUMNS = {
    "range": "range",
    "velocity": "velocity",
    "azimuth_deg": "angle_deg",
    "elevation_deg": "elevation_deg",
    "snr_db": "snr_db",
}  # in the file: in RadarBench


def load_mat(path) -> dict:
    """Every variable of a ``.mat`` file as NumPy arrays, structs as nested dicts, axes in MATLAB's order."""
    with open(path, "rb") as fh:
        head = fh.read(8)
    if head.startswith(b"\x89HDF") or b"7.3" in _header(path):
        try:
            import h5py
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError('this is a version 7.3 .mat file: pip install "radarbench[hdf5]"') from e
        with h5py.File(path, "r") as fh:
            return {k: _from_hdf5(v) for k, v in fh.items() if not k.startswith("#")}
    try:
        from scipy.io import loadmat
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError("reading .mat files needs SciPy: pip install scipy") from e
    return {k: _plain(v) for k, v in loadmat(path, simplify_cells=False).items() if not k.startswith("__")}


def _header(path) -> bytes:
    with open(path, "rb") as fh:
        return fh.read(116)


def _plain(v):
    if isinstance(v, np.ndarray) and v.dtype.names:  # a struct (1 x 1), or a struct array
        one = [{n: _plain(x[n]) for n in v.dtype.names} for x in v.ravel()]
        return one[0] if len(one) == 1 else one
    if isinstance(v, np.ndarray) and v.dtype == object:
        return [_plain(x) for x in v.ravel()]
    return v


def _from_hdf5(v):
    if hasattr(v, "items"):
        return {k: _from_hdf5(x) for k, x in v.items()}
    a = v[()]
    if v.attrs.get("MATLAB_empty", 0):
        return np.zeros((0, 0))
    if a.dtype.names == ("real", "imag"):
        a = a["real"] + 1j * a["imag"]
    if v.attrs.get("MATLAB_class", b"") == b"char":
        return "".join(chr(int(c)) for c in np.asarray(a).T.ravel())
    return np.asarray(a).T if a.dtype != object else a  # HDF5 lists MATLAB's axes backwards


def _text(v) -> str:
    return v if isinstance(v, str) else "".join(str(x) for x in np.asarray(v).ravel())


def _pick(everything: dict, variable, n_dims: int) -> tuple[str, np.ndarray]:
    if variable is not None:
        found = everything
        for part in variable.split("."):  # "run.adc" is field adc of struct run
            if not isinstance(found, dict) or part not in found:
                raise KeyError(f"no variable {variable!r}; the file holds {sorted(everything)}")
            found = found[part]
        return variable, np.asarray(found)
    fit = {k: v for k, v in everything.items() if isinstance(v, np.ndarray) and v.dtype.kind in "fciu" and v.size > 1}
    if not fit and any(isinstance(v, list) for v in everything.values()):
        raise ValueError("this file holds arrays of structs or cells: save the raw data as one plain numeric array")
    many = {k: v for k, v in fit.items() if v.ndim == n_dims} or {k: v for k, v in fit.items() if v.ndim > 1}
    if len(many) != 1:
        shapes = {k: v.shape for k, v in fit.items()}
        raise ValueError(f"say which variable holds the raw data (variable=...): the file has {shapes}")
    return next(iter(many.items()))


def to_cube(data, dims=CUBE) -> np.ndarray:
    """Rearrange an array with axes ``dims`` to ``(frame, rx, pulse, fast)``, transmitters taking turns pulse by pulse."""
    dims = tuple(dims)
    if len(set(dims)) != len(dims) or not {"fast", "pulse"} <= set(dims) <= set(_AXES):
        raise ValueError(f"dims must name each axis once, from {_AXES}, with 'fast' and 'pulse' among them; got {dims}")
    a = np.asarray(data)
    while a.ndim < len(dims):  # MATLAB drops axes of length 1 at the end
        a = a[..., None]
    if a.ndim != len(dims):
        raise ValueError(f"the array has {a.ndim} axes {a.shape}, dims names {len(dims)}: {dims}")
    for name in ("frame", "rx", "tx"):
        if name not in dims:
            a, dims = a[..., None], (*dims, name)
    a = a.transpose([dims.index(n) for n in ("frame", "rx", "pulse", "tx", "fast")])
    return a.reshape(a.shape[0], a.shape[1], -1, a.shape[-1])


@register_device
class Matlab(Adapter):
    """MATLAB ``.mat`` raw data -> raw frames of shape ``(n_rx, n_pulses, n_fast)``.

    Params: ``waveform`` (your radar's settings; not needed for files written by :func:`write_matlab`), ``variable``
    (name of the array, ``"run.adc"`` for a field of a struct), ``dims`` (names of its axes, default MathWorks' radar data
    cube), ``frame_period`` (s, between frames of one file), ``conjugate``, ``mirror`` (receivers right to left),
    ``doppler_sign``. See the top of this module.
    """

    name = "matlab"
    description = "MATLAB .mat raw data (radar data cube), or a file written by write_matlab"
    kind = "raw"
    file_patterns = ("*.mat",)
    tested_on = (
        "Raw frames of a TI AWR1843 that their owners published as .mat files read identically to the validated loader "
        "(docs/validation.md, section 5). Echoes built by hand with MATLAB's dechirp formula give the right range, "
        "velocity and side. "
        "No file has yet been exchanged with a running MATLAB."
    )
    vendor_docs = (
        "https://www.mathworks.com/help/phased/gs/radar-data-cube.html",
        "https://www.mathworks.com/help/phased/ref/dechirp.html",
        "https://www.mathworks.com/help/pdf_doc/matlab/matfile_format.pdf",
    )

    def open(
        self,
        path,
        waveform=None,
        variable: str | None = None,
        dims=None,
        frame_period: float | None = None,
        conjugate: bool = False,
        mirror: bool = False,
        doppler_sign: int = 1,
    ) -> Iterator[Frame]:
        everything = load_mat(path)
        ours = isinstance(everything.get("radar"), dict) and "radarbench_waveform" in everything["radar"]
        if ours:
            waveform = waveform or waveform_from_dict(json.loads(_text(everything["radar"]["radarbench_waveform"])))
            variable, dims = variable or "data", dims or (*CUBE, "frame")
        if waveform is None:
            raise ValueError("a .mat file does not say how the radar was set: pass waveform=, for example rb.FMCW(...)")
        dims = tuple(dims or CUBE)
        name, data = _pick(everything, variable, len(dims))
        cube = to_cube(data, dims)
        want = tuple(waveform.raw_shape)
        if cube.shape[1:] != want:
            raise ValueError(
                f"variable {name!r} {np.shape(data)} read as {dims} gives (receivers, pulses, samples) = {cube.shape[1:]}, "
                f"but the waveform expects {want}: check dims= and the waveform"
            )
        if doppler_sign < 0:
            if hasattr(waveform, "base"):
                raise ValueError("doppler_sign=-1 needs a radar with one transmitter")
            cube = cube[:, :, ::-1]
            if hasattr(waveform, "chirps_reversed"):  # a mover's range at mid-frame depends on the order, so say so
                waveform = replace(waveform, chirps_reversed=not waveform.chirps_reversed)
        if conjugate:
            cube = np.conj(cube)
        if mirror and hasattr(waveform, "base"):
            raise ValueError(
                "mirror=True works for a radar with one transmitter. With several, give rx_positions and tx_positions in your "
                "waveform where they really are, x to the right"
            )
        if mirror:
            cube = cube[:, ::-1]
        t = np.ravel(everything["t"]) if ours and "t" in everything else None
        step = waveform.dwell_time if frame_period is None else float(frame_period)
        found = everything.get("detections") if ours else None
        for k, raw in enumerate(cube):
            yield Frame(
                t=float(t[k]) if t is not None else k * step,
                raw=raw,
                waveform=waveform,
                detections=_detections(found, k) if isinstance(found, dict) else None,
                meta={"frame_number": k, "device_convention": "MATLAB radar data cube; + = receding after dechirp"},
            )


def _detections(columns: dict, frame: int) -> list:
    pick = np.ravel(columns["frame"]) == frame + 1  # MATLAB counts from 1
    out = []
    for row in zip(*(np.ravel(columns[n])[pick] for n in _COLUMNS)):
        d = {n: float(v) for n, v in zip(_COLUMNS.values(), row)}
        out.append(Detection(**d, power=10 ** (d["snr_db"] / 10), range_bin=-1, doppler_bin=-1))
    return out


def write_matlab(path, frames: Iterable[Frame] | np.ndarray, waveform=None) -> Path:
    """Write raw frames (and their detections, if any) to a ``.mat`` file that MATLAB's ``load`` opens.

    ``frames`` are :class:`~radarbench.devices.Frame` objects, or raw arrays ``(n_rx, n_pulses, n_fast)`` together with
    ``waveform``. All must come from the same radar settings. Up to 2 GB per file (a limit of the format).
    """
    from scipy.io import savemat

    if isinstance(frames, np.ndarray) and frames.ndim == 3:
        frames = [frames]
    frames = [f if isinstance(f, Frame) else Frame(t=math.nan, raw=np.asarray(f), waveform=waveform) for f in frames]
    if not frames or any(f.raw is None for f in frames):
        raise ValueError("write_matlab needs at least one frame, each with raw data")
    wf = waveform or frames[0].waveform
    if wf is None:
        raise ValueError("pass waveform=: the file should say how the radar was set")
    said = waveform_to_dict(wf)
    if any(f.waveform is not None and waveform_to_dict(f.waveform) != said for f in frames):
        raise ValueError("all frames in one file must have the same waveform")
    data = np.stack([f.raw for f in frames]).transpose(3, 1, 2, 0)  # samples x receivers x pulses x frames
    data = data.astype(np.complex64 if np.iscomplexobj(data) else np.float32)
    if data.nbytes >= 2**31:
        raise ValueError(f"{data.nbytes / 1e9:.1f} GB is more than a .mat file of this version holds (2 GB): write fewer frames")
    base = getattr(wf, "base", wf)
    radar = {"type": type(wf).__name__, "radarbench_waveform": json.dumps(said)}
    names = ("fc", "bandwidth", "chirp_duration", "sample_rate", "n_samples", "n_chirps", "n_pulses", "idle_time", "pri")
    for n in (*names, "n_tx", "n_rx", "slope", "centre_frequency", "wavelength", "range_resolution", "max_range", "max_velocity"):
        v = getattr(wf, n, getattr(base, n, None))  # wf first: transmitters taking turns lower max_velocity
        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
            radar[n] = float(v)
    radar["positions_m"] = np.asarray(wf.positions, dtype=float)  # x to the right, z up, one row per (virtual) channel
    t = [f.t if math.isfinite(f.t) else k * wf.dwell_time for k, f in enumerate(frames)]
    out = {"data": data, "t": np.array(t)[:, None], "radar": radar}
    rows = [
        (k + 1, *(float(getattr(d, n, math.nan)) for n in _COLUMNS.values()))
        for k, f in enumerate(frames)
        for d in f.detections or []
    ]
    if any(f.detections is not None for f in frames):
        table = np.array(rows, dtype=float).reshape(-1, 1 + len(_COLUMNS))
        out["detections"] = {n: table[:, [k]] for k, n in enumerate(("frame", *_COLUMNS))}
    out["readme"] = (
        "RadarBench. data: samples x receivers x pulses x frames. SI units, angles in degrees. Velocity + = moving away. "
        "Azimuth + = to the right of where the array looks (MATLAB's own functions count to the left)."
    )
    path = Path(path)
    if path.suffix != ".mat":
        path = path.with_name(path.name + ".mat")
    savemat(path, out, do_compression=True, oned_as="column")
    return path


__all__ = ["Matlab", "load_mat", "to_cube", "write_matlab"]
