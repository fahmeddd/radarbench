"""Optional speed-ups: choose the engine that runs the library's heaviest inner loops.

First principles: why the same maths can run at very different speeds
--------------------------------------------------------------------
A computer spends time on three things: doing arithmetic, moving numbers between
memory and the processor, and (in Python) *deciding what to do next*. Plain
Python pays the third cost on every single operation (looking up types, creating
objects), about 50-100 ns each; the arithmetic itself takes about 1 ns. NumPy
removes that overhead by handing whole arrays to compiled C loops, which is why
the library is written with arrays everywhere. But some algorithms do not map
onto whole-array operations:

* **OS-CFAR** needs the k-th smallest of ~250 training cells *around every
  cell*. NumPy has to copy those cells out and partially sort each group, so it
  moves ~250x more data than the map holds.
* **SAR backprojection** visits every (pulse, pixel) pair. NumPy builds big
  temporary arrays (distances, indices, phases) for a chunk of pixels, writes
  them to memory and reads them back several times.

Three interchangeable *backends* run those loops:

========  ==========================================================================
numpy     the reference: always available, always the default. Every other backend
          is tested to give the same answer (bit-exact for selections and masks,
          within ~1e-9 relative for sums of sines and cosines).
numba     the same loops written in plain Python and compiled to machine code by
          Numba (``pip install "radarbench[fast]"``). Each cell is computed start to
          finish while its numbers sit in the processor's cache: no temporaries,
          no Python overhead, and the work is split across CPU cores.
cupy      the loops as GPU array code (CuPy, needs an NVIDIA GPU; install CuPy
          yourself). A GPU runs thousands of cells at once, which pays off for big
          images once the data has been copied over the PCIe bus.
========  ==========================================================================

Choose with ``radarbench.accel.set_backend("numba")`` (or "numpy", "cupy",
"auto" = fastest available) or the environment variable ``RADARBENCH_BACKEND``
(``RADARBENCH_BACKEND`` is accepted too and wins if both are set). If the requested backend cannot be
imported, the library silently uses NumPy; :func:`get_backend` and
:func:`backend_info` tell you what is really in use, and why.
"""

from __future__ import annotations

import importlib
import os

from . import _numpy

BACKENDS = ("numpy", "numba", "cupy")
# The old name is spelled in two pieces so the package rename (radarbench -> radarbench)
# leaves it intact as a fallback for existing scripts.
ENV_VARS = ("RADARBENCH_BACKEND", "OPEN" + "RAD_BACKEND")

_state = {"requested": "numpy", "active": "numpy", "reason": "default", "module": _numpy}
_probe_cache: dict = {}


def _load(name: str):
    """Import a backend module, or return (None, reason). Cached: imports are slow."""
    if name == "numpy":
        return _numpy, ""
    if name in _probe_cache:
        return _probe_cache[name]
    try:
        mod = importlib.import_module(f"._{name}", __name__)
        mod.check()  # raises ImportError (missing library) or RuntimeError (no device)
        res = (mod, "")
    except Exception as exc:  # noqa: BLE001 - any failure means "not available here"
        res = (None, f"{type(exc).__name__}: {exc}")
    _probe_cache[name] = res
    return res


def available_backends() -> list[str]:
    """Backends that can actually run on this machine (numpy is always first)."""
    return [b for b in BACKENDS if _load(b)[0] is not None]


def set_backend(name: str | None = "numpy") -> str:
    """Select the engine for the accelerated loops; returns the backend actually in use.

    ``name``: "numpy" (default, reference), "numba", "cupy" or "auto" (the first
    available of cupy, numba, numpy). None reads ``RADARBENCH_BACKEND``. An
    unavailable backend falls back to NumPy without an error, because results do
    not depend on the backend, only speed does; check the return value or
    :func:`backend_info` if speed matters.
    """
    if name is None:
        name = next((os.environ[v] for v in ENV_VARS if os.environ.get(v)), "numpy")
    req = str(name).strip().lower()
    if req not in BACKENDS + ("auto",):
        raise ValueError(f"unknown backend {name!r}; choose from {BACKENDS + ('auto',)}")
    order = ("cupy", "numba", "numpy") if req == "auto" else (req,)
    reasons = []
    for cand in order:
        mod, why = _load(cand)
        if mod is not None:
            _state.update(requested=req, active=cand, module=mod, reason="; ".join(reasons) if reasons else "available")
            return cand
        reasons.append(f"{cand} unavailable ({why})")
    _state.update(requested=req, active="numpy", module=_numpy, reason="; ".join(reasons) + "; using numpy")
    return "numpy"


def get_backend() -> str:
    """Name of the backend in use ("numpy", "numba" or "cupy")."""
    return _state["active"]


def backend_info() -> dict:
    """What was asked for, what runs, why, and what this machine offers."""
    return {
        "requested": _state["requested"],
        "active": _state["active"],
        "reason": _state["reason"],
        "available": available_backends(),
    }


class use_backend:
    """Context manager: ``with use_backend("numba"): ...`` then restore the previous choice."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self._saved = dict(_state)
        return set_backend(self.name)

    def __exit__(self, *exc):
        _state.clear()
        _state.update(self._saved)
        return False


def _impl():
    return _state["module"]


# ---- the accelerated kernels (each backend module implements the same functions) ----


def os_noise(padded, tmask, k: int, shape):
    """k-th smallest (1-based) training cell around every cell; see :func:`_numpy.os_noise`."""
    return _impl().os_noise(padded, tmask, k, shape)


def os_noise_excluded(padded_masked, tmask, k_table, shape):
    """k-th smallest *finite* training cell, k from the cell's own count; see ``_numpy``."""
    return _impl().os_noise_excluded(padded_masked, tmask, k_table, shape)


def backproject_sum(rc, r0, dr, positions, pts, weights, *, fc, slope, phase_kind, chunk_elems=2_000_000):
    """Coherent backprojection sum (near field, stop-and-hop); see :func:`_numpy.backproject_sum`."""
    return _impl().backproject_sum(
        rc, r0, dr, positions, pts, weights, fc=fc, slope=slope, phase_kind=phase_kind, chunk_elems=chunk_elems
    )


def first_hit(corner, low, high, group: int, origin, direction, far):
    """The nearest triangle along each ray, for :mod:`radarbench.shapes3d`: ``(distance, triangle number or -1)``.

    ``corner`` (F, 3, 3): one corner of each triangle and the two sides leaving it. ``low``, ``high``: a
    binary tree of boxes (node k holds 2k+1 and 2k+2) whose last level holds ``group`` triangles each.
    ``far``: per ray, the distance beyond which hits do not count. Both engines give the same answer.
    """
    return _impl().first_hit(corner, low, high, group, origin, direction, far)


def any_hit(corner, low, high, group, origin, direction, far):
    """Whether each ray meets any triangle within ``far``: quicker than :func:`first_hit` when that is all that matters."""
    return _impl().any_hit(corner, low, high, group, origin, direction, far)


set_backend(None)  # honour RADARBENCH_BACKEND at import; otherwise numpy

__all__ = [
    "BACKENDS",
    "available_backends",
    "backend_info",
    "backproject_sum",
    "any_hit",
    "first_hit",
    "get_backend",
    "os_noise",
    "os_noise_excluded",
    "set_backend",
    "use_backend",
]
