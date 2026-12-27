"""Optional matplotlib helpers (``pip install radarbench[plot]``)."""

from __future__ import annotations

import numpy as np

from .angle import range_angle_map
from .processing import to_db


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install radarbench[plot]") from exc
    return plt


def plot_range_doppler(result, ax=None, dynamic_range_db: float = 60.0, show_detections: bool = True, truth=None):
    """Plot a range-Doppler map (echo strength in dB; radial speed along the bottom, distance up the side).

    Brighter pixels show stronger echoes against the receiver noise floor.
    Detections found by CFAR and peak grouping appear as open red circles, and
    passing ``truth`` (a sequence of :class:`~radarbench.simulate.Target`) marks
    where the real targets sit as white crosses with their labels. When both
    detections and truth are shown, a thin line joins each truth target to its
    nearest matched detection (:func:`~radarbench.metrics.match_detections`),
    so range and velocity errors are visible at a glance.

    For a radar without range (CW Doppler) this draws the 1-D Doppler spectrum
    (power in dB vs radial velocity), with truth targets drawn as vertical
    lines at their true velocities.
    """
    from .metrics import match_detections

    plt = _plt()
    ax = ax or plt.subplots(figsize=(8, 5))[1]
    img = to_db(result.power)
    vmax = img.max()
    r, v = result.range_axis, result.velocity_axis
    truth_list = [] if truth is None else [t if hasattr(t, "range") else t.at(0.0) for t in truth]
    if img.shape[1] == 1:
        ax.plot(v, img[:, 0], lw=1)
        ax.plot(v, to_db(result.threshold[:, 0]), "--", lw=1, label="CFAR threshold")
        dets = result.detections if show_detections else []
        for idx, d in enumerate(dets):
            lbl = "detections" if truth is not None and idx == 0 else None
            ax.plot(d.velocity, to_db(np.array([d.power]))[0], "o", mfc="none", mec="r", ms=10, label=lbl)
        for idx, tgt in enumerate(truth_list):
            lbl = "truth" if idx == 0 else None
            ax.axvline(tgt.velocity, color="c", ls=":", lw=1.2, label=lbl)
            if tgt.label:
                ax.annotate(
                    tgt.label,
                    xy=(tgt.velocity, vmax),
                    xytext=(4, -4),
                    textcoords="offset points",
                    color="c",
                    fontsize=8,
                    va="top",
                )
        ax.set_xlabel("Radial velocity (m/s, + = away)")
        ax.set_ylabel("Power (dB)")
        ax.set_ylim(vmax - dynamic_range_db, vmax + 3)
        ax.set_title("Doppler spectrum")
        ax.legend(fontsize=8)
        return ax
    dv, dr = (v[1] - v[0]) / 2, (r[1] - r[0]) / 2
    im = ax.imshow(
        img.T,
        aspect="auto",
        origin="lower",
        extent=[v[0] - dv, v[-1] + dv, r[0] - dr, r[-1] + dr],  # each cell is drawn around its own value
        vmin=vmax - dynamic_range_db,
        vmax=vmax,
        cmap="viridis",
    )
    if show_detections:
        for idx, d in enumerate(result.detections):
            lbl = "detections" if truth is not None and idx == 0 else None
            ax.plot(d.velocity, d.range, "o", mfc="none", mec="r", ms=10, label=lbl)
    if truth_list:
        for idx, tgt in enumerate(truth_list):
            lbl = "truth" if idx == 0 else None
            ax.plot(tgt.velocity, tgt.range, "x", color="w", mew=1.8, ms=8, label=lbl)
            if tgt.label:
                ax.annotate(
                    tgt.label,
                    xy=(tgt.velocity, tgt.range),
                    xytext=(5, 4),
                    textcoords="offset points",
                    color="w",
                    fontsize=8,
                )
        if show_detections and result.detections:
            line_labeled = False
            for m in match_detections(result.detections, truth_list):
                if not m.matched:
                    continue
                lbl = "match" if not line_labeled else None
                line_labeled = True
                ax.plot(
                    [m.truth.velocity, m.truth.velocity + m.velocity_error],
                    [m.truth.range, m.truth.range + m.range_error],
                    "-",
                    color="w",
                    lw=0.9,
                    alpha=0.85,
                    label=lbl,
                )
        ax.legend(loc="best", fontsize=8)
    ax.set_xlabel("Radial velocity (m/s, + = away)")
    ax.set_ylabel("Range (m)")
    ax.set_title("Range-Doppler map")
    plt.colorbar(im, ax=ax, label="Power (dB)")
    return ax


def plot_range_angle(result, wf, ax=None, dynamic_range_db: float = 40.0):
    """Range-azimuth map (delay-and-sum, summed over Doppler) in dB."""
    plt = _plt()
    ax = ax or plt.subplots(figsize=(8, 5))[1]
    grid, p = range_angle_map(result.rd_cube, wf)
    img = to_db(p)
    vmax = img.max()
    r = result.range_axis
    im = ax.imshow(
        img,
        aspect="auto",
        origin="lower",
        extent=[r[0], r[-1], grid[0], grid[-1]],
        vmin=vmax - dynamic_range_db,
        vmax=vmax,
        cmap="magma",
    )
    ax.set_xlabel("Range (m)")
    ax.set_ylabel("Azimuth (deg)")
    ax.set_title("Range-angle map")
    plt.colorbar(im, ax=ax, label="Power (dB)")
    return ax


def plot_tracks(tracks, ax=None, detections_history=None):
    """Top-down x-y view of tracks (and optional raw detections).

    :class:`~radarbench.Tracker` tracks are drawn as the path so far. The other trackers' tracks hold only where the
    object is now: those are drawn as a dot, with a line to where it will be in one second.
    """
    plt = _plt()
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    if detections_history:
        pts = [(d.x, d.y) for frame in detections_history for d in frame if np.isfinite(d.range)]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, ".", color="0.7", ms=3, label="detections")
    for tr in tracks:
        if hasattr(tr, "history"):
            h = np.array([s for _, s in tr.history])
            ax.plot(h[:, 0], h[:, 1], "-", lw=2, label=f"track {tr.id}")
        elif np.all(np.isfinite(tr.state)):
            x, y, vx, vy = tr.state
            ax.plot([x, x + vx], [y, y + vy], "o-", lw=2, markevery=[0], label=f"track {tr.id}")
    ax.plot(0, 0, "k^", ms=10, label="radar")
    ax.set_xlabel("x (m, cross-range)")
    ax.set_ylabel("y (m, boresight)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Tracks (top-down)")
    return ax


def plot_spectrogram(
    spec,
    ax=None,
    dynamic_range_db: float = 50.0,
    title: str = "Micro-Doppler spectrogram",
    v_limits: tuple | None = None,
):
    """Velocity vs time spectrogram in dB; ``v_limits`` zooms the velocity axis."""
    plt = _plt()
    ax = ax or plt.subplots(figsize=(8, 4))[1]
    img = spec.db.T
    vmax = img.max()
    im = ax.imshow(
        img,
        aspect="auto",
        origin="lower",
        extent=[spec.times[0], spec.times[-1], spec.velocities[0], spec.velocities[-1]],
        vmin=vmax - dynamic_range_db,
        vmax=vmax,
        cmap="jet",
    )
    if v_limits is not None:
        ax.set_ylim(*v_limits)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Radial velocity (m/s)")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="Power (dB)")
    return ax


def plot_pointcloud(cloud, labels=None, ax=None, color_by: str = "velocity"):
    """3-D scatter of a point cloud, coloured by velocity, SNR or cluster label."""
    plt = _plt()
    if ax is None:
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection="3d")
    if labels is not None:
        c, cmap = labels, "tab10"
    else:
        c, cmap = getattr(cloud, color_by), "coolwarm" if color_by == "velocity" else "viridis"
    sc = ax.scatter(cloud.x, cloud.y, cloud.z, c=c, cmap=cmap, s=12)
    ax.scatter([0], [0], [0], marker="^", c="k", s=60)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m, boresight)")
    ax.set_zlabel("z (m, up)")
    ax.set_title("Radar point cloud")
    if labels is None:
        plt.colorbar(sc, ax=ax, label=color_by, shrink=0.6)
    return ax


def plot_rti(times, ranges, db, ax=None, dynamic_range_db: float = 40.0, max_range: float | None = None):
    """Range-time-intensity image (e.g. from ``coffeecan.range_time_intensity``)."""
    plt = _plt()
    ax = ax or plt.subplots(figsize=(8, 5))[1]
    r_hi = ranges[-1] if max_range is None else max_range
    keep = ranges <= r_hi
    im = ax.imshow(
        db[:, keep],
        aspect="auto",
        origin="lower",
        cmap="jet",
        extent=[ranges[0], ranges[keep][-1], times[0], times[-1]],
        vmin=-dynamic_range_db,
        vmax=0,
    )
    ax.set_xlabel("Range (m)")
    ax.set_ylabel("Time (s)")
    ax.set_title("Range-time intensity")
    plt.colorbar(im, ax=ax, label="dB")
    return ax


def plot_sar(img, x_grid, y_grid, ax=None, dynamic_range_db: float = 40.0):
    """SAR image in dB (e.g. from ``sar.backproject``)."""
    from .sar import image_db

    plt = _plt()
    ax = ax or plt.subplots(figsize=(7, 6))[1]
    im = ax.imshow(
        image_db(img, dynamic_range_db),
        origin="lower",
        cmap="gray",
        aspect="equal",
        extent=[x_grid[0], x_grid[-1], y_grid[0], y_grid[-1]],
        vmin=-dynamic_range_db,
        vmax=0,
    )
    ax.set_xlabel("Cross-range x (m)")
    ax.set_ylabel("Down-range y (m)")
    ax.set_title("SAR image")
    plt.colorbar(im, ax=ax, label="dB")
    return ax
