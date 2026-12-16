"""An opt-in on-disk cache of per-frame detections, so repeated validation runs skip work that has not changed.

Why
---
The real-data checks run the same detection chain (FFTs, CFAR, angle finding) over the same recordings
again and again, while often only the step *after* it (grouping, the tracker) is being changed. On a raw
ADC recording the detection chain costs about three times as much as the tracker. This module saves each
recording's per-frame detections once and hands them back on the next run, unchanged to the last bit.

It is **off** unless the environment variable ``RADARBENCH_CACHE_DIR`` names a folder. With it off,
:func:`frame_detections` simply calls the detection function frame by frame, exactly as the code did
before the cache existed.

When is a saved result reused?
------------------------------
Only when *everything* that produced it is the same. The entry's name is a SHA-256 hash of:

* the input files: path, size and modification time of every frame file, in order;
* the calling function's name (``tag``) and the settings it passes (``params``), hashed by value
  (arrays by their bytes, dataclasses field by field, functions by their source code);
* the source code of the detection functions passed in ``code``, plus the module-level constants and
  same-module helper functions they use (followed recursively);
* the source code of every RadarBench module that can feed a detection, i.e. the whole package except
  the tracker, the desktop app, the plotting helpers and the validation harnesses (whose detection
  functions are covered by the previous point);
* the processing stages registered under the built-in names and under any name in ``params`` (so a
  plugin that replaces a built-in, or that the settings select, is hashed too);
* RadarBench's version, the active compute backend, and the Python, NumPy and SciPy versions.

One limit: code *outside* RadarBench reached through another module (a plugin stage calling a helper
from your own package) is not followed; clear the cache folder after changing such a helper.

Change any of these and the hash changes, so the old entry is simply never found again (delete the folder
to reclaim the space). Anything that cannot be hashed safely (an object of unknown type in the
settings, a function without source code) turns the cache off for that call instead of guessing.

What is stored
--------------
Plain NumPy arrays in a ``.npz`` file, read back with ``allow_pickle=False``: one row per detection with
every field of :class:`radarbench.detection.Detection` as a float64, a type code per field (so ``None``,
``int``, ``float`` and NumPy scalar types come back as exactly the type that went in), and the frame ids
and detection counts. Each field value round-trips bit for bit.
"""
from __future__ import annotations

import dataclasses
import enum
import functools
import hashlib
import inspect
import json
import os
import platform
import sys
import tempfile
import types
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np

ENV_VAR = "RADARBENCH_CACHE_DIR"
FORMAT = 1  # bump when the file layout changes

#: Package files that cannot change a detection: the tracker, the desktop app, plots and the validation
#: harnesses (a harness's detection functions are hashed through ``code`` instead). Paths relative to
#: the package folder; a folder name excludes everything under it.
EXCLUDED_SOURCES = ("tracking.py", "tracking_stonesoup.py", "plotting.py", "studio", "validation")


class Uncacheable(TypeError):
    """A value the key cannot describe safely; the caller then runs without the cache."""


def cache_dir() -> Path | None:
    """The cache folder from ``$RADARBENCH_CACHE_DIR``, or None (cache off)."""
    d = os.environ.get(ENV_VAR, "").strip()
    return Path(d) if d else None


# ------------------------------------------------------------------------------------- hashing by value

def _src(obj) -> str:
    try:
        return inspect.getsource(obj)
    except (OSError, TypeError) as exc:
        raise Uncacheable(f"no source code for {obj!r}") from exc


def _code_names(code: types.CodeType) -> set:
    names = set(code.co_names)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            names |= _code_names(c)
    return names


def _canon_function(fn, seen: set):
    """A function by its source, its defaults and closure, its attributes, and the module-level
    constants and same-module functions it refers to (recursively)."""
    if id(fn) in seen:
        return ["fn-seen", fn.__module__, fn.__qualname__]
    seen.add(id(fn))
    out = ["fn", fn.__module__, fn.__qualname__, _src(fn), _canon(fn.__defaults__, seen),
           _canon(fn.__kwdefaults__, seen)]
    if fn.__closure__:
        try:
            out.append(["closure", [_canon(c.cell_contents, seen) for c in fn.__closure__]])
        except ValueError as exc:  # an empty cell
            raise Uncacheable(f"{fn.__qualname__} has an unset closure variable") from exc
    if getattr(fn, "__dict__", None):
        out.append(["attrs", _canon(dict(fn.__dict__), seen)])
    g = fn.__globals__
    refs = []
    for name in sorted(_code_names(fn.__code__)):
        if name not in g:
            continue  # a builtin or an attribute name
        v = g[name]
        if isinstance(v, types.ModuleType):
            continue  # covered by the package source hash and the library versions
        if isinstance(v, type):
            if v.__module__ == fn.__module__:
                refs.append([name, ["class", _src(v)]])
            continue  # a class from elsewhere: covered by the package hash / library versions
        if callable(v) and getattr(v, "__module__", None) != fn.__module__:
            continue  # imported from elsewhere: covered by the package hash / library versions
        refs.append([name, _canon(v, seen)])
    out.append(["globals", refs])
    return out


def _canon(x, seen: set | None = None):
    """A JSON-able description of ``x`` that is equal for equal values and different otherwise."""
    seen = set() if seen is None else seen
    if isinstance(x, np.generic):  # before float: np.float64 is a float subclass
        return ["npscalar", x.dtype.str, hashlib.sha256(np.asarray(x).tobytes()).hexdigest()]
    if x is None or isinstance(x, (bool, int, str)):
        return [type(x).__name__, x]
    if isinstance(x, float):
        return ["float", repr(x)]
    if isinstance(x, bytes):
        return ["bytes", hashlib.sha256(x).hexdigest()]
    if isinstance(x, enum.Enum):
        return ["enum", type(x).__qualname__, x.name]
    if isinstance(x, np.ndarray):
        if x.dtype.hasobject:
            raise Uncacheable("object array")
        a = np.ascontiguousarray(x)
        return ["ndarray", a.dtype.str, list(a.shape), hashlib.sha256(a.tobytes()).hexdigest()]
    if isinstance(x, (list, tuple)):
        return [type(x).__name__, [_canon(v, seen) for v in x]]
    if isinstance(x, (set, frozenset)):
        return [type(x).__name__, sorted((_canon(v, seen) for v in x), key=json.dumps)]
    if isinstance(x, dict):
        items = [[_canon(k, seen), _canon(v, seen)] for k, v in x.items()]
        return ["dict", sorted(items, key=lambda kv: json.dumps(kv[0]))]
    if isinstance(x, types.ModuleType):  # by name: RadarBench's source and the library versions are hashed
        return ["module", x.__name__]
    if isinstance(x, slice):
        return ["slice", _canon((x.start, x.stop, x.step), seen)]
    if isinstance(x, os.PathLike):
        return ["path", os.fspath(x)]
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return ["dataclass", type(x).__module__, type(x).__qualname__,
                [[f.name, _canon(getattr(x, f.name), seen)] for f in dataclasses.fields(x)]]
    if isinstance(x, functools.partial):
        return ["partial", _canon(x.func, seen), _canon(x.args, seen), _canon(x.keywords, seen)]
    if isinstance(x, types.MethodType):
        return ["method", _canon(x.__self__, seen), _canon(x.__func__, seen)]
    if isinstance(x, types.FunctionType):
        return _canon_function(x, seen)
    if callable(x) and isinstance(getattr(x, "__wrapped__", None), types.FunctionType):
        return ["wrapped", type(x).__qualname__, _canon(x.__wrapped__, seen)]  # e.g. functools.lru_cache
    if isinstance(x, (types.BuiltinFunctionType, np.ufunc)):
        return ["builtin", getattr(x, "__module__", None) or "", getattr(x, "__qualname__", x.__name__)]
    raise Uncacheable(f"cannot hash a {type(x).__name__} by value")


@functools.lru_cache(maxsize=1)
def _package_sources() -> str:
    """SHA-256 over the source of every package module that can affect a detection."""
    root = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        rel = f.relative_to(root)
        if rel.parts[0] in EXCLUDED_SOURCES:
            continue
        h.update(rel.as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def package_digest() -> str:
    """The package source hash. Computed once per process: the cache is for runs, not for live editing
    inside one interpreter (a module changed after import is not what runs anyway)."""
    return _package_sources()


def _strings(x, out: set) -> set:
    if isinstance(x, str):
        out.add(x)
    elif isinstance(x, dict):
        for k, v in x.items():
            _strings(k, out), _strings(v, out)
    elif isinstance(x, (list, tuple, set, frozenset)):
        for v in x:
            _strings(v, out)
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        for f in dataclasses.fields(x):
            _strings(getattr(x, f.name), out)
    return out


def _stages(params) -> dict:
    """The registered stages a run can reach: every built-in name (whatever is registered under it
    now) and every name that appears as a string in ``params``. Other plugins cannot be used by it."""
    from radarbench import registry
    names = _strings(params, set())
    return {k: {n: e.func for n, e in registry._REGISTRY[k].items() if n in registry._BUILTINS[k] or n in names}
            for k in registry.KINDS}


def _environment(params=None) -> list:
    import radarbench
    from radarbench import accel
    try:
        import scipy
        scipy_v = scipy.__version__
    except ImportError:
        scipy_v = None
    stages = _stages(params)
    return [radarbench.__version__, accel.get_backend(), sys.version, platform.machine(), np.__version__,
            scipy_v, package_digest(), _canon(stages)]


def _file_fingerprints(frames) -> list:
    out = []
    for fid, path in frames:
        p = Path(path).resolve()
        st = p.stat()
        out.append([fid, str(p), st.st_size, st.st_mtime_ns])
    return out


def entry_key(tag: str, frames, params=None, code: Iterable[Callable] = ()) -> str:
    """The SHA-256 name of a cache entry (raises :class:`Uncacheable`)."""
    desc = [FORMAT, tag, _file_fingerprints(frames), _canon(params), [_canon(f) for f in code], _environment(params)]
    return hashlib.sha256(json.dumps(desc, separators=(",", ":")).encode()).hexdigest()


# ----------------------------------------------------------------------------- detections <-> arrays

_TYPES = (type(None), float, int, bool, np.float64, np.float32, np.int64, np.int32, np.bool_)
_CODE = {t: i for i, t in enumerate(_TYPES)}


def _fields():
    from radarbench.detection import Detection
    return Detection, [f.name for f in dataclasses.fields(Detection)]


def encode(dets) -> tuple[np.ndarray, np.ndarray]:
    """(values float64 (n, fields), type codes int8 (n, fields)); raises :class:`Uncacheable` for any
    value that would not come back bit for bit."""
    Detection, names = _fields()
    vals = np.zeros((len(dets), len(names)), np.float64)
    kinds = np.zeros((len(dets), len(names)), np.int8)
    for i, d in enumerate(dets):
        if type(d) is not Detection:
            raise Uncacheable(f"not a Detection: {type(d).__name__}")
        for j, n in enumerate(names):
            v = getattr(d, n)
            t = type(v)
            if t not in _CODE:
                raise Uncacheable(f"Detection.{n} has type {t.__name__}")
            kinds[i, j] = _CODE[t]
            if v is None:
                continue
            f = float(v)
            if t in (int, np.int64, np.int32) and int(f) != int(v):
                raise Uncacheable(f"Detection.{n} = {v} does not fit a float64 exactly")
            vals[i, j] = f
    return vals, kinds


def decode(vals: np.ndarray, kinds: np.ndarray) -> list:
    Detection, names = _fields()
    out = []
    for row, krow in zip(vals.tolist(), kinds.tolist()):
        kw = {}
        for n, v, k in zip(names, row, krow):
            t = _TYPES[k]
            if t is type(None):
                kw[n] = None
            elif t in (int, np.int64, np.int32):
                kw[n] = t(int(v))
            elif t in (bool, np.bool_):
                kw[n] = t(bool(v))
            else:
                kw[n] = t(v)
        out.append(Detection(**kw))
    return out


# ---------------------------------------------------------------------------------------- the cache

def _load(path: Path, frame_ids: list, n_fields: int):
    try:
        with np.load(path, allow_pickle=False) as z:
            if int(z["format"]) != FORMAT or z["frame_ids"].tolist() != frame_ids:
                return None
            vals, kinds, counts = z["values"], z["kinds"], z["counts"]
    except Exception:  # noqa: BLE001 - a damaged or foreign file is a miss, and gets rewritten
        return None
    if vals.shape[1:] != (n_fields,) or kinds.shape != vals.shape or counts.sum() != len(vals):
        return None
    edges = np.concatenate([[0], np.cumsum(counts)])
    return [(fid, decode(vals[a:b], kinds[a:b])) for fid, a, b in zip(frame_ids, edges[:-1], edges[1:])]


def _save(path: Path, frame_ids: list, enc: list, n_fields: int) -> None:
    vals = np.concatenate([v for v, _ in enc]) if enc else np.zeros((0, n_fields))
    kinds = np.concatenate([k for _, k in enc]) if enc else np.zeros((0, n_fields), np.int8)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, format=np.int64(FORMAT), frame_ids=np.asarray(frame_ids, np.int64),
                     counts=np.asarray([len(v) for v, _ in enc], np.int64), values=vals, kinds=kinds)
        os.replace(tmp, path)  # atomic: a reader sees the old file or the whole new one
    except OSError:
        pass  # an unwritable cache folder only costs the speed-up


def frame_detections(tag: str, frames, compute: Callable, *, params=None,
                     code: Iterable[Callable] = ()) -> Iterator[tuple[int, list]]:
    """Yield ``(frame id, detections)`` for each ``(frame id, file)`` in ``frames``, in order.

    ``compute(frame_id)`` returns that frame's list of :class:`~radarbench.detection.Detection`; it is
    called frame by frame, exactly as a plain loop would, unless the cache is on and holds this run.
    ``params`` are the settings that shape the detections and ``code`` the functions that make them
    (both go into the key; see the module docstring). Frame ids must be integers.
    A run that stops before the last frame (or raises) saves nothing.
    """
    frames = [(int(fid), path) for fid, path in frames]
    root = cache_dir()
    key = None
    if root is not None:
        try:
            key = entry_key(tag, frames, params, code)
        except Uncacheable:
            key = None
    if key is None:
        for fid, _ in frames:
            yield fid, compute(fid)
        return
    _, names = _fields()
    path = root / tag.replace("/", "_").replace(":", "_") / f"{key}.npz"
    ids = [fid for fid, _ in frames]
    hit = _load(path, ids, len(names)) if path.is_file() else None
    if hit is not None:
        yield from hit
        return
    enc, ok = [], True
    for fid in ids:
        dets = compute(fid)
        if ok:
            try:
                enc.append(encode(dets))
            except Uncacheable:
                ok = False
        yield fid, dets
    if ok:
        _save(path, ids, enc, len(names))
