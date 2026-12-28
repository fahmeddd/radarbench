"""From frames to what the plots draw: positions, the slice at one range, and speeds beyond the radar's limit."""

from __future__ import annotations

import math

import numpy as np


def truth_points(truth) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(range, velocity, x, y) arrays for a list of truth targets (may be None/empty)."""
    if not truth:
        z = np.zeros(0)
        return z, z, z, z
    r = np.array([float(t.range) for t in truth])
    v = np.array([float(t.velocity) for t in truth])
    az = np.radians([float(getattr(t, "angle_deg", 0.0)) for t in truth])
    el = np.radians([float(getattr(t, "elevation_deg", 0.0)) for t in truth])
    return r, v, r * np.cos(el) * np.sin(az), r * np.cos(el) * np.cos(az)


def detection_points(dets) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(range, velocity, x, y) arrays for a list of :class:`~radarbench.detection.Detection`."""
    if not dets:
        z = np.zeros(0)
        return z, z, z, z
    r = np.array([d.range for d in dets], dtype=float)
    v = np.array([d.velocity for d in dets], dtype=float)
    x = np.array([d.x for d in dets], dtype=float)
    y = np.array([d.y for d in dets], dtype=float)
    return r, v, x, y


def cfar_cut(frame, range_bin: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(velocity axis, power dB, threshold dB) at one range bin of a FrameResult.

    The threshold is NaN where a plugin returned only a mask (no threshold to show).
    """
    p = np.asarray(frame.power)
    rb = int(np.clip(range_bin, 0, p.shape[1] - 1))
    pw = 10 * np.log10(np.maximum(p[:, rb], 1e-30))
    # Rows emptied by clutter removal sit hundreds of dB down and would squash the plot:
    # clip power and threshold at 40 dB below the median (typical noise) of this cut.
    floor = float(np.median(pw)) - 40.0
    pw = np.maximum(pw, floor)
    thr = getattr(frame, "threshold", None)
    if thr is None or np.shape(thr) != p.shape:
        th = np.full(p.shape[0], np.nan)
    else:
        t = np.asarray(thr, dtype=float)[:, rb]
        with np.errstate(divide="ignore", invalid="ignore"):
            th = np.where(np.isfinite(t) & (t > 0), np.maximum(10 * np.log10(np.maximum(t, 1e-30)), floor), np.nan)
    order = np.argsort(frame.velocity_axis)
    return np.asarray(frame.velocity_axis)[order], pw[order], th[order]


def rd_db(frame, dynamic_range_db: float = 60.0) -> np.ndarray:
    """Range-Doppler power in dB, clipped to ``dynamic_range_db`` below the peak, rows sorted by velocity."""
    p = 10 * np.log10(np.maximum(np.asarray(frame.power, dtype=float), 1e-30))
    order = np.argsort(frame.velocity_axis)
    p = p[order]
    return np.maximum(p, p.max() - dynamic_range_db)


LOW_UNAMBIGUOUS_SPEED = 3.0  # m/s: below this, ordinary walkers / cyclists can exceed the limit


def unambiguous_speed(velocity_axis) -> float:
    """Largest speed (m/s) the Doppler axis can show without wrapping: about wavelength / (4 T).

    The axis of an N-point Doppler FFT spans exactly one ambiguity interval, from -v_max to
    +v_max (minus one bin), so v_max = (span + one bin) / 2.
    """
    va = np.sort(np.asarray(velocity_axis, float))
    if len(va) < 2:
        return math.nan
    dv = float(np.median(np.diff(va)))
    return (float(va[-1] - va[0]) + dv) / 2.0


def wrap_speed(v: float, v_max: float) -> float:
    """Where a true radial speed ``v`` appears on an axis that wraps at +-``v_max``."""
    return (v + v_max) % (2 * v_max) - v_max


AMBIGUITY_HELP = (
    "Why speeds can wrap around (aliasing), from first principles:\n"
    "The radar measures speed from how much the echo's phase turns between two looks spaced T seconds apart: "
    "phase step = 4*pi*v*T / wavelength. A phase can only be told apart within one turn (-pi to +pi), so the "
    "largest speed that can be measured without confusion is v_max = wavelength / (4T). A target faster than "
    "that turns the phase by more than half a circle and looks like a slower one: its reading 'wraps around' to "
    "the other side of the axis, like a wagon wheel in a film that seems to spin backwards.\n"
    "Example: coffee-can ranging mode makes one look per 40 ms ramp, wavelength 12.2 cm, so v_max = "
    "0.122 / (4 x 0.04) = 0.77 m/s; a person walking at 2 m/s shows as 2 - 1.53 = +0.47 m/s.\n"
    "To measure faster targets: look more often (shorter T), or use a mode built for speed (e.g. the "
    "coffee-can radar's Doppler mode)."
)


def ambiguity_note(velocity_axis, detections=None, threshold: float = LOW_UNAMBIGUOUS_SPEED) -> str | None:
    """Plain-language warning when the radar's unambiguous speed is low, or a detection sits near the
    edge of the Doppler axis (where wrapped, faster targets land). None when there is nothing to say."""
    v_max = unambiguous_speed(velocity_axis)
    if not math.isfinite(v_max) or v_max <= 0:
        return None
    near_edge = [d for d in (detections or []) if abs(getattr(d, "velocity", 0.0)) > 0.8 * v_max]
    if v_max >= threshold and not near_edge:
        return None
    text = (
        f"Speed limit: this radar can only measure speeds up to +-{v_max:.2f} m/s (= wavelength / 4T). "
        f"Faster targets wrap around"
    )
    if v_max < threshold:
        text += f" - e.g. 2 m/s would read {wrap_speed(2.0, v_max):+.2f} m/s"
    text += "."
    if near_edge:
        text += f" {len(near_edge)} detection(s) sit near the edge of the axis and may be faster targets, wrapped."
    return text


def ellipse_points(cx: float, cy: float, cov, n_sigma: float = 2.0, n: int = 40) -> np.ndarray:
    """Points of the n-sigma ellipse of a 2x2 covariance (eigen-decomposition: axes = sqrt(eigenvalues))."""
    if cov is None or not np.all(np.isfinite(cov)):
        return np.zeros((0, 2))
    w, v = np.linalg.eigh(np.asarray(cov, float))
    w = np.sqrt(np.maximum(w, 0.0)) * n_sigma
    a = np.linspace(0, 2 * np.pi, n)
    pts = (v @ (w[:, None] * np.vstack([np.cos(a), np.sin(a)]))).T
    return pts + np.array([cx, cy])


def truth_with_velocity(truth, source_targets=None, t: float | None = None) -> list:
    """Truth for track scoring, with the full 2-D velocity wherever it is physically known.

    * A :class:`~radarbench.simulate.CartesianTarget` moves in a straight line: position and
      (vx, vy) at time ``t`` are exact.
    * A polar :class:`~radarbench.simulate.Target` moves *radially* with fixed angles
      (``Target.at``), so its velocity vector is the radial speed along the line of
      sight: (vx, vy) = v * (sin az, cos az) * cos(el).

    ``truth`` holds the per-frame snapshots (labels select which objects are scored);
    ``source_targets`` the scenario's own target objects (looked up by label).
    """
    from ..tracking import TruthPoint

    by_label = {getattr(o, "label", None): o for o in (source_targets or [])}
    out = []
    for i, snap in enumerate(truth or []):
        lab = getattr(snap, "label", "") or f"truth{i}"
        src = by_label.get(lab)
        if src is not None and hasattr(src, "vx") and t is not None:
            out.append(
                TruthPoint(
                    lab,
                    src.x + src.vx * t,
                    src.y + src.vy * t,
                    src.vx,
                    src.vy,
                    float(getattr(snap, "velocity", math.nan)),
                )
            )
            continue
        az, el = (
            math.radians(float(getattr(snap, "angle_deg", 0.0))),
            math.radians(float(getattr(snap, "elevation_deg", 0.0) or 0.0)),
        )
        r, v = float(snap.range), float(snap.velocity)
        radial_only = src is None or not hasattr(src, "vx")  # polar Target: angles held constant
        vx, vy = (v * math.sin(az) * math.cos(el), v * math.cos(az) * math.cos(el)) if radial_only else (math.nan,) * 2
        out.append(TruthPoint(lab, r * math.cos(el) * math.sin(az), r * math.cos(el) * math.cos(az), vx, vy, v))
    return out
