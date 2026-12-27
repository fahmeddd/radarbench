"""Device adapters: read (or stream) data from anyone's radar into radarbench.

First principles: radars differ in *what* they hand you, not in physics.
Every recording is one of five kinds of data, from rawest to most processed:

==========  ============================================  ==================
kind        what each frame holds                          radarbench object
==========  ============================================  ==================
raw         ADC samples (n_rx, n_pulses, n_fast)           numpy array + Waveform
rd          range-Doppler (or range-angle) map             numpy array + axes
points      detections as a point cloud                    PointCloud
tracks      tracked objects                                 list of dicts
speed       speed/range readouts (simple sensors)           list of Detection
==========  ============================================  ==================

An adapter turns one product's file or stream into :class:`Frame` objects of
the right kind, with a :class:`~radarbench.waveforms.Waveform` when the device's
configuration is known, so the rest of radarbench (pipeline, CFAR, tracker,
point clouds, Studio) works unchanged.

Writing an adapter::

    from radarbench.devices import Adapter, Frame, register_device

    @register_device
    class MyRadar(Adapter):
        name = "myradar"
        description = "MyCo X1 radar, .bin recordings"
        kind = "raw"
        file_patterns = ("*.bin",)

        def open(self, path, **params):
            for raw in ...:
                yield Frame(t=..., raw=raw, waveform=self.waveform(**params))
"""

from __future__ import annotations

import difflib
import fnmatch
import importlib
import pkgutil
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

KINDS = ("raw", "rd", "points", "tracks", "speed")


@dataclass
class Frame:
    """One frame from any radar. Fill the fields your device provides."""

    t: float = 0.0
    raw: np.ndarray | None = None  # (n_rx, n_pulses, n_fast), receiver-native, see waveform
    waveform: Any = None  # radarbench Waveform describing raw/rd axes, if known
    rd: np.ndarray | None = None  # map, real power or complex; layout in rd_axes
    rd_axes: dict | None = None  # e.g. {"dims": ("doppler", "range"), "range": arr, "velocity": arr}
    points: Any = None  # radarbench.pointcloud.PointCloud
    detections: list | None = None  # list[radarbench.Detection]
    tracks: list | None = None  # list of dicts: id, x, y, z, vx, vy, vz (+ anything else)
    meta: dict = field(default_factory=dict)  # device-specific extras (frame number, temperatures, ...)


class Adapter:
    """Base class. Subclasses set the class attributes and implement :meth:`open`."""

    name: str = ""
    description: str = ""
    kind: str = "raw"
    file_patterns: tuple = ()
    vendor_docs: tuple = ()  # URLs of the format documentation the adapter was written from
    hardware_verified: bool = False  # True only once tested against a real device's recording

    def open(self, path, **params) -> Iterator[Frame]:  # pragma: no cover - interface
        raise NotImplementedError

    def matches(self, path) -> bool:
        return any(fnmatch.fnmatch(Path(path).name.lower(), p.lower()) for p in self.file_patterns)


_REGISTRY: dict[str, Adapter] = {}


def register_device(cls):
    """Class decorator: make an adapter available by name."""
    inst = cls()
    if not inst.name or inst.kind not in KINDS:
        raise ValueError(f"adapter {cls.__name__} needs a name and a kind in {KINDS}")
    _REGISTRY[inst.name] = inst
    return cls


DISCOVERY_ERRORS: dict[str, str] = {}  # module -> why it is not listed (see list_devices)


def _discover():
    for m in pkgutil.iter_modules(__path__):
        if m.name.startswith("_"):
            continue
        try:
            importlib.import_module(f"{__name__}.{m.name}")
        except ModuleNotFoundError as e:
            if e.name and e.name.split(".")[0] == "radarbench":
                raise  # a bug inside radarbench, not a missing optional package
            DISCOVERY_ERRORS[m.name] = f"optional package missing: {e.name}"
            warnings.warn(f"radarbench device module '{m.name}' skipped: needs '{e.name}'", stacklevel=2)


def list_devices() -> list[tuple[str, str, str]]:
    """``[(name, kind, description), ...]`` of every available adapter."""
    _discover()
    return sorted((a.name, a.kind, a.description) for a in _REGISTRY.values())


def get_device(name: str) -> Adapter:
    _discover()
    if name not in _REGISTRY:
        near = difflib.get_close_matches(name, _REGISTRY, 1, 0.5)
        hint = f"did you mean {near[0]!r}? " if near else ""
        raise ValueError(f"no device named {name!r}: {hint}The names are {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[name]


def guess_device(path) -> list[str]:
    """Adapter names whose file patterns match ``path`` (several may)."""
    _discover()
    return sorted(a.name for a in _REGISTRY.values() if a.matches(path))


def open_recording(path, device: str | None = None, **params) -> Iterator[Frame]:
    """Open a recording with the named adapter (or the only one whose pattern matches)."""
    if device is None:
        cands = guess_device(path)
        if len(cands) != 1:
            raise ValueError(f"say which device: candidates for {Path(path).name} are {cands or 'none'}")
        device = cands[0]
    return get_device(device).open(path, **params)
