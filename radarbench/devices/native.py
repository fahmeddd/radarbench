"""radarbench native recording format (``.orad.npz``): save anything, load anywhere.

First principles
----------------
A recording is only useful later if it carries *everything needed to
interpret it*. Raw ADC samples without the chirp slope are just numbers; a
range-Doppler map without its axes is a picture. So a radarbench recording stores
three things together:

1. **The data**, frame by frame, of any kind (raw ADC cube, range-Doppler map,
   point cloud, detections, tracks) — see :mod:`radarbench.devices`.
2. **The waveform**: the exact :class:`~radarbench.waveforms.Waveform` (FMCW,
   pulsed with its pulse shape and code, CW, TDM-MIMO with transmitter
   positions...), so :class:`~radarbench.RadarPipeline` can process raw frames
   again with no guessing.
3. **Truth**, when the data was simulated: where the targets really were,
   so detections can be scored later (range *and* velocity).

Container (version 1)
---------------------
A standard NumPy ``.npz`` file (a zip archive of ``.npy`` arrays; readable by
``numpy.load`` in any language binding that reads ``.npy``). No pickles: it is
always loaded with ``allow_pickle=False``, so opening a file cannot run code.

* ``__radarbench__`` — ``uint8`` array holding UTF-8 JSON metadata::

      {"format": "radarbench-recording", "version": 1,
       "waveforms": [<waveform description>, ...],
       "attrs": {...},                       # free-form recording info
       "frames": [{"t": 0.0, "waveform": 0 | null,
                   "raw": <array ref>, "rd": <ref>, "rd_axes": {...},
                   "points": {"x": <ref>, ...}, "detections": {...},
                   "tracks": [...], "meta": {...}, "truth": [...]}, ...]}

  Files written before the project was renamed (former name: see CHANGELOG.md) use
  that name in both markers (``__<former>__`` entry, ``"<former>-recording"``). The
  layout is otherwise identical and they are read exactly like new files.

* every array is a separate entry; in the JSON it appears as
  ``{"__ndarray__": "<entry name>"}``. Entry names are ``f<k>/<path>``.

JSON encodings: tuples ``{"__tuple__": [...]}``, complex numbers
``{"__complex__": [re, im]}``, floats as Python's shortest exact repr
(NaN/Infinity allowed), so every number round-trips **bit-exactly**.

Waveform description: ``{"class": "FMCW", "fields": {...}}`` where fields are
the dataclass constructor fields, nested for ``Pulsed.pulse`` and
``TDMMIMO.base``. Only classes from :mod:`radarbench.waveforms` (or ones added
with :func:`register_waveform_class`) are rebuilt on load — a file can never
name an arbitrary class to instantiate.

Truth: a list of targets per frame, each ``{"class": "Target" | "CartesianTarget",
"fields": {...}}`` (velocity + = receding, the radarbench convention). Stored
verbatim; by convention each frame's truth is the targets' state **at that
frame's time** ``t`` (mid-dwell, as :func:`radarbench.simulate_scene` yields it),
so readers use it directly (``Target``) or with ``.at(0.0)``
(``CartesianTarget``) without shifting time.

Versioning: readers accept ``version <= FORMAT_VERSION`` and refuse newer
files with a clear message. Unknown keys are ignored (forward compatible).

Studio and other adapters export with :func:`write_recording` (or
:func:`save_frames`) and import with :func:`read_recording` /
``open_recording(path, device="radarbench")``.

``hardware_verified = False``: this is radarbench's own format, there is no
hardware to verify against; round trips are tested exactly.
"""

from __future__ import annotations

import dataclasses
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from . import Adapter, Frame, register_device

# The markers follow the package name, so new files say "__radarbench__" / "radarbench-recording".
# Files written before the project was renamed (under its former name, see CHANGELOG.md) carry the old
# markers, and they must still open: the reader also accepts the LEGACY markers. Only the names
# differ; the layout is byte-for-byte the same.
#
# Why the old name is glued together from two pieces: the rename was done by a script that
# rewrote the old name everywhere in the source tree. It also rewrote the strings that were meant
# to recognise OLD files, which silently broke reading them. Spelled as "open" + "rad", the text
# never contains the old name, so no future search-and-replace can turn it into the new one.
_PKG = __name__.split(".")[0]
_OLD_PKG = "open" + "rad"  # the project's first name; see the note above
_OLD_PKGS = (_OLD_PKG, "radar" + "forge")  # every earlier name (0.3.0 shipped as the second)
FORMAT_NAME = f"{_PKG}-recording"
FORMAT_VERSION = 1
META_KEY = f"__{_PKG}__"
LEGACY_META_KEYS = tuple(k for k in (f"__{o}__" for o in _OLD_PKGS) if k != META_KEY)
LEGACY_FORMAT_NAMES = tuple(n for n in (f"{o}-recording" for o in _OLD_PKGS) if n != FORMAT_NAME)
NATIVE_CONVENTION = "radarbench: x right, y boresight, z up; velocity + = receding (stored as written)"

# --------------------------------------------------------------------------
# waveform <-> JSON
# --------------------------------------------------------------------------

_EXTRA_CLASSES: dict[str, type] = {}


def register_waveform_class(cls):
    """Allow a custom (dataclass) Waveform or Pulse subclass to be rebuilt on load."""
    _EXTRA_CLASSES[cls.__name__] = cls
    return cls


def _allowed_classes() -> dict[str, type]:
    from .. import waveforms as W
    from ..simulate import CartesianTarget, Target

    # Every waveform and pulse class the library ships. MismatchedFilter is not part of a
    # waveform (it is a receive filter, passed as PipelineSettings.range_window), but it may be
    # stored in a recording's attrs together with the settings used.
    out = {
        n: getattr(W, n)
        for n in (
            "FMCW",
            "TDMMIMO",
            "DDMMIMO",
            "Pulsed",
            "CWDoppler",
            "RectPulse",
            "LFMPulse",
            "PhaseCodedPulse",
            "NLFMPulse",
            "SteppedFrequency",
            "PMCW",
            "MismatchedFilter",
        )
    }
    out.update(Target=Target, CartesianTarget=CartesianTarget)
    out.update(_EXTRA_CLASSES)
    return out


def _encode(obj):
    """Python/numpy value -> JSON-able value (exact for floats, tuples, complex)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        if type(obj).__name__ not in _allowed_classes():
            raise TypeError(
                f"{type(obj).__name__} is not a registered waveform/target class (use register_waveform_class)"
            )
        flds = {f.name: _encode(getattr(obj, f.name)) for f in dataclasses.fields(obj) if f.init}
        return {"class": type(obj).__name__, "fields": flds}
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj)
    if isinstance(obj, (complex, np.complexfloating)):
        return {"__complex__": [float(obj.real), float(obj.imag)]}
    if isinstance(obj, tuple):
        return {"__tuple__": [_encode(v) for v in obj]}
    if isinstance(obj, list):
        return [_encode(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _encode(v) for k, v in obj.items()}
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray) and obj.ndim == 0:
        return _encode(obj.item())
    raise TypeError(f"cannot store {type(obj).__name__} in waveform/attrs JSON")


def _decode(obj):
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    if isinstance(obj, dict):
        if "__tuple__" in obj:
            return tuple(_decode(v) for v in obj["__tuple__"])
        if "__complex__" in obj:
            re, im = obj["__complex__"]
            return complex(re, im)
        if "class" in obj and "fields" in obj and len(obj) == 2:
            classes = _allowed_classes()
            name = obj["class"]
            if name not in classes:
                raise ValueError(
                    f"recording names class {name!r}, which is not a radarbench waveform/target "
                    "class; register it with register_waveform_class to load it"
                )
            return classes[name](**{k: _decode(v) for k, v in obj["fields"].items()})
        return {k: _decode(v) for k, v in obj.items()}
    return obj


def waveform_to_dict(wf) -> dict:
    """Exact JSON-able description of a waveform (all fields, nested pulses/bases)."""
    return _encode(wf)


def waveform_from_dict(d: dict):
    """Rebuild a waveform from :func:`waveform_to_dict` output."""
    return _decode(d)


# --------------------------------------------------------------------------
# generic values with arrays inside (meta, rd_axes, tracks)
# --------------------------------------------------------------------------


class _ArrayStore:
    def __init__(self):
        self.arrays: dict[str, np.ndarray] = {}

    def put(self, name: str, arr) -> dict:
        a = np.asarray(arr)
        if a.dtype == object:
            raise TypeError(f"{name}: object arrays cannot be stored (no pickles in radarbench recordings)")
        self.arrays[name] = a
        return {"__ndarray__": name}

    def encode(self, obj, prefix: str):
        """Like _encode but numpy arrays (ndim>0) go to separate entries."""
        if isinstance(obj, np.ndarray) and obj.ndim > 0:
            return self.put(prefix, obj)
        if isinstance(obj, dict):
            d = {str(k): self.encode(v, f"{prefix}/{k}") for k, v in obj.items()}
            # a user dict that looks like one of our markers is wrapped so it reads back as a dict
            if set(d) == {"class", "fields"} or any(k.startswith("__") for k in d):
                return {"__dict__": d}
            return d
        if isinstance(obj, list):
            return [self.encode(v, f"{prefix}/{i}") for i, v in enumerate(obj)]
        if isinstance(obj, tuple):
            return {"__tuple__": [self.encode(v, f"{prefix}/{i}") for i, v in enumerate(obj)]}
        if isinstance(obj, bytes):
            return {"__bytes__": obj.hex()}
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type) and type(obj).__name__ == "Detection":
            return {"__detection__": _encode(dataclasses.asdict(obj))}
        return _encode(obj)


def _decode_with(obj, npz):
    if isinstance(obj, list):
        return [_decode_with(v, npz) for v in obj]
    if isinstance(obj, dict):
        if "__dict__" in obj and len(obj) == 1:
            return {k: _decode_with(v, npz) for k, v in obj["__dict__"].items()}
        if "__ndarray__" in obj and len(obj) == 1:
            return npz[obj["__ndarray__"]]
        if "__tuple__" in obj:
            return tuple(_decode_with(v, npz) for v in obj["__tuple__"])
        if "__bytes__" in obj:
            return bytes.fromhex(obj["__bytes__"])
        if "__detection__" in obj:
            from ..detection import Detection

            return Detection(**obj["__detection__"])
        if "__complex__" in obj or ("class" in obj and "fields" in obj and len(obj) == 2):
            return _decode(obj)
        return {k: _decode_with(v, npz) for k, v in obj.items()}
    return obj


# Detection columns stored. Files written before a field existed simply lack its column; the
# reader then leaves the Detection default (e.g. cfar_snr_db = nan), so old files keep opening.
_DET_FIELDS = (
    "range",
    "velocity",
    "angle_deg",
    "snr_db",
    "power",
    "range_bin",
    "doppler_bin",
    "elevation_deg",
    "cfar_snr_db",
)
_DET_OPTIONAL = ("cfar_snr_db",)  # default None in Detection: stored as NaN, read back as None


def _det_value(det, field):
    """A Detection field as a number for its column: missing or None -> NaN (float columns)."""
    v = getattr(det, field, None)
    return float("nan") if v is None and not field.endswith("_bin") else v


# --------------------------------------------------------------------------
# writer
# --------------------------------------------------------------------------


def write_recording(
    path,
    frames: Iterable[Frame],
    waveform=None,
    truth: Sequence | None = None,
    attrs: dict | None = None,
    compress: bool = False,
) -> Path:
    """Write frames to a radarbench native recording.

    Parameters
    ----------
    path : output file; ``.orad.npz`` is the conventional suffix (used as given).
    frames : :class:`~radarbench.devices.Frame` objects of any kind (may mix kinds).
    waveform : default waveform for frames whose ``Frame.waveform`` is None.
    truth : optional per-frame list of targets (``Target`` / ``CartesianTarget``).
        A frame may also carry truth in ``frame.meta["truth"]``.
    attrs : free-form JSON-able recording information (device name, notes...).
    compress : zip-deflate the arrays (smaller, slower).
    """
    store = _ArrayStore()
    wfs: list = []
    wf_json: list = []
    out_frames = []
    for k, fr in enumerate(frames):
        p = f"f{k}"
        d: dict[str, Any] = {"t": float(fr.t)}
        wf = fr.waveform if fr.waveform is not None else waveform
        if wf is None:
            d["waveform"] = None
        else:
            idx = next((i for i, w in enumerate(wfs) if w is wf or w == wf), None)
            if idx is None:
                wfs.append(wf)
                wf_json.append(waveform_to_dict(wf))
                idx = len(wfs) - 1
            d["waveform"] = idx
        if fr.raw is not None:
            d["raw"] = store.put(f"{p}/raw", fr.raw)
        if fr.rd is not None:
            d["rd"] = store.put(f"{p}/rd", fr.rd)
        if fr.rd_axes is not None:
            d["rd_axes"] = store.encode(dict(fr.rd_axes), f"{p}/rd_axes")
        if fr.points is not None:
            from ..pointcloud import PointCloud

            pc = fr.points
            d["points"] = {f: store.put(f"{p}/points/{f}", getattr(pc, f)) for f in PointCloud.FIELDS}
        if fr.detections is not None:
            d["detections"] = {
                f: store.put(
                    f"{p}/detections/{f}",
                    np.array([_det_value(x, f) for x in fr.detections], dtype=int if f.endswith("_bin") else float),
                )
                for f in _DET_FIELDS
            }
        if fr.tracks is not None:
            d["tracks"] = store.encode(list(fr.tracks), f"{p}/tracks")
        meta = dict(fr.meta)
        tr = meta.pop("truth", None)
        if truth is not None and k < len(truth) and truth[k] is not None:
            tr = truth[k]
        if tr is not None:
            d["truth"] = [_encode(t) for t in tr]
        d["meta"] = store.encode(meta, f"{p}/meta")
        out_frames.append(d)

    header = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "waveforms": wf_json,
        "attrs": store.encode(dict(attrs or {}), "attrs"),
        "frames": out_frames,
    }
    blob = json.dumps(header, allow_nan=True, separators=(",", ":")).encode("utf-8")
    store.arrays[META_KEY] = np.frombuffer(blob, dtype=np.uint8)
    path = Path(path)
    with open(path, "wb") as fh:  # open the handle ourselves so numpy keeps the exact file name
        (np.savez_compressed if compress else np.savez)(fh, **store.arrays)
    return path


def save_frames(path, frames, **kwargs) -> Path:
    """Alias of :func:`write_recording` (for exporters such as Studio)."""
    return write_recording(path, frames, **kwargs)


def save_simulation(path, wf, scene: Iterable, attrs: dict | None = None) -> Path:
    """Save the output of :func:`radarbench.simulate_scene` (``(t, raw, truth)`` tuples) with truth."""
    frames, truth = [], []
    for t, raw, tr in scene:
        frames.append(Frame(t=t, raw=raw, waveform=wf))
        truth.append(tr)
    return write_recording(path, frames, truth=truth, attrs=attrs)


# --------------------------------------------------------------------------
# reader
# --------------------------------------------------------------------------


@dataclass
class Recording:
    """An opened native recording. Frames are loaded lazily, one at a time."""

    path: Path
    header: dict
    waveforms: list = field(default_factory=list)
    attrs: dict = field(default_factory=dict)
    _npz: Any = None

    @property
    def version(self) -> int:
        return int(self.header["version"])

    def __len__(self) -> int:
        return len(self.header["frames"])

    @property
    def waveform(self):
        """The first (usually only) waveform, or None."""
        return self.waveforms[0] if self.waveforms else None

    def kinds(self) -> set:
        """Which data kinds the frames carry."""
        names = {"raw": "raw", "rd": "rd", "points": "points", "tracks": "tracks", "detections": "points"}
        return {names[k] for f in self.header["frames"] for k in names if k in f}

    def frame(self, k: int) -> Frame:
        d = self.header["frames"][k]
        z = self._npz
        fr = Frame(t=float(d.get("t", 0.0)))
        if d.get("waveform") is not None:
            fr.waveform = self.waveforms[d["waveform"]]
        if "raw" in d:
            fr.raw = _decode_with(d["raw"], z)
        if "rd" in d:
            fr.rd = _decode_with(d["rd"], z)
        if "rd_axes" in d:
            fr.rd_axes = _decode_with(d["rd_axes"], z)
        if "points" in d:
            from ..pointcloud import PointCloud

            fr.points = PointCloud(
                **{f: _decode_with(ref, z) for f, ref in d["points"].items() if f in PointCloud.FIELDS}
            )
        if "detections" in d:
            from ..detection import Detection

            cols = {f: _decode_with(ref, z) for f, ref in d["detections"].items()}
            n = len(cols["range"])
            fr.detections = [
                Detection(
                    **{
                        f: (int(cols[f][i]) if f.endswith("_bin") else float(cols[f][i]))
                        for f in _DET_FIELDS
                        if f in cols and not (f in _DET_OPTIONAL and np.isnan(cols[f][i]))
                    }
                )
                for i in range(n)
            ]
        if "tracks" in d:
            fr.tracks = _decode_with(d["tracks"], z)
        fr.meta = _decode_with(d.get("meta", {}), z) or {}
        fr.meta.setdefault("frame_number", k)
        fr.meta.setdefault("device_convention", NATIVE_CONVENTION)
        if "truth" in d:
            fr.meta["truth"] = [_decode(t) for t in d["truth"]]
        return fr

    def __iter__(self) -> Iterator[Frame]:
        for k in range(len(self)):
            yield self.frame(k)

    @property
    def truth(self) -> list:
        return [[_decode(t) for t in f.get("truth", [])] for f in self.header["frames"]]

    def close(self):
        if self._npz is not None:
            self._npz.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_recording(path) -> Recording:
    """Open a radarbench native recording (never unpickles)."""
    path = Path(path)
    if not zipfile.is_zipfile(path):
        raise ValueError(f"{path.name} is not a radarbench recording (.npz zip expected)")
    z = np.load(path, allow_pickle=False)
    key = next((k for k in (META_KEY,) + LEGACY_META_KEYS if k in z.files), None)
    if key is None:
        z.close()
        raise ValueError(f"{path.name} is an .npz without the {META_KEY!r} entry: not a {_PKG} recording")
    header = json.loads(bytes(z[key]).decode("utf-8"))
    if header.get("format") not in (FORMAT_NAME,) + LEGACY_FORMAT_NAMES:
        z.close()
        raise ValueError(f"{path.name}: unknown format {header.get('format')!r}")
    if int(header.get("version", 0)) > FORMAT_VERSION:
        z.close()
        raise ValueError(
            f"{path.name} is format version {header['version']}; this radarbench reads up to "
            f"{FORMAT_VERSION}. Upgrade radarbench."
        )
    wfs = [waveform_from_dict(w) for w in header.get("waveforms", [])]
    attrs = _decode_with(header.get("attrs", {}), z)
    return Recording(path, header, wfs, attrs, z)


@register_device
class RadarBenchNative(Adapter):
    name = "radarbench"
    description = "radarbench native recording (.orad.npz): any frame kind + exact waveform + truth"
    kind = "raw"  # container: frames may be raw, rd, points, detections or tracks (see Recording.kinds())
    file_patterns = ("*.orad.npz", "*.orad")
    vendor_docs = (
        "https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html",
        "radarbench/devices/native.py (this module's docstring is the specification)",
    )
    hardware_verified = False

    def open(self, path, **params) -> Iterator[Frame]:
        rec = read_recording(path)
        try:
            yield from rec
        finally:
            rec.close()
