"""See a recording: open it, find the moving objects, and draw them.

From a terminal::

    radarbench view capture_Raw_0.bin                    # a window with a play button
    radarbench view capture_Raw_0.bin --save walk.gif    # or a file: .gif, .png, .mp4

It draws the range-Doppler map (speed along the bottom, distance up the side) and the scene from above, and prints one line
per object. The three steps are here for your own code too: :func:`read` processes a recording, :func:`describe` puts it in
words and :func:`draw` makes the picture. The window and the files need Matplotlib, the words do not.

First principles: a radar does not record a picture. It records echoes, and every kind of file holds them at another stage:
raw samples, a finished map, points or plain speed readings. So this processes whatever is still missing, and leaves the
rest as the radar made it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .detection import cluster_detections
from .devices import get_device, guess_device, open_recording
from .pipeline import PipelineSettings, RadarPipeline
from .processing import to_db
from .tracking_gnn import GNNTracker

__all__ = ["Shot", "View", "read", "describe", "draw", "show", "save"]


@dataclass
class Shot:
    """One moment of a recording. ``tracks`` holds ``(number, x, y, vx, vy)``: x to the right, y ahead (m, m/s)."""

    t: float
    detections: list
    tracks: list = field(default_factory=list)
    echoes: set = field(default_factory=set)  # numbers of the tracks that are likely the echo of another, off a wall
    power: np.ndarray | None = None  # (speed, range), linear


@dataclass
class View:
    """A processed recording. ``range_axis`` and ``velocity_axis`` belong to every shot's ``power``."""

    name: str
    device: str
    kind: str  # what the file held: raw, rd, points, tracks or speed
    shots: list[Shot]
    waveform: object = None
    range_axis: np.ndarray | None = None
    velocity_axis: np.ndarray | None = None
    min_range: float = 0.0  # points closer than this were left out
    more: bool = False  # the recording goes on after the last shot


def read(path, device: str | None = None, frames: int | None = 300, settings=None, min_range=None, **params) -> View:
    """Open a recording and process it up to detections and tracks.

    ``frames`` limits how much is read (None = all). Raw recordings are processed with
    :meth:`PipelineSettings.for_recordings <radarbench.PipelineSettings.for_recordings>` unless ``settings`` says otherwise.
    ``params`` go to the reader, for example ``cfg=`` for a TI board (see docs/devices.md).
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"no such file: {path}")
    if device is None:
        fits = guess_device(path)
        if len(fits) != 1:
            what = (
                f"{len(fits)} radars use names like it: {', '.join(fits)}" if fits else "no radar uses a name like it"
            )
            raise ValueError(
                f"cannot tell which radar made {Path(path).name} ({what}). Say which with --device (device= in Python); "
                "`radarbench devices` lists them"
            )
        device = fits[0]
        if device == "raw-binary" and "waveform" not in params:
            raise ValueError(
                f"{Path(path).name} looks like bare numbers, which do not say how the radar was set. Say which radar made it "
                "with --device (device= in Python; `radarbench devices` lists them), or describe it (docs/devices.md, raw-binary)"
            )
    view = View(Path(path).name, device, get_device(device).kind, [])
    pipe = tracker = walls = None
    for f in open_recording(path, device, **params):
        if frames is not None and len(view.shots) >= frames:
            view.more = True
            break
        shot = Shot(float(f.t), _detections(f))
        if f.raw is not None:
            if f.waveform is None:
                raise ValueError(
                    f"{device} could not work out the radar's settings from this file (see docs/devices.md)"
                )
            if pipe is None or f.waveform != pipe.wf:
                limit = {} if min_range is None else {"min_range": min_range}
                pipe = RadarPipeline(f.waveform, settings or PipelineSettings.for_recordings(f.waveform, **limit))
                tracker = GNNTracker(use_angle="auto") if f.waveform.measures_range else None
                walls = _WallEchoes()
                view.waveform, view.min_range = f.waveform, pipe.settings.min_range or 0.0
            r = pipe.process(f.raw)
            order = np.argsort(r.velocity_axis)
            shot.detections, shot.power = r.detections, r.power[order]
            view.range_axis, view.velocity_axis = r.range_axis, r.velocity_axis[order]
            if tracker is not None:
                points = _one_per_object(r.detections)
                shot.tracks = _tracks(tracker, points, f.t)
                shot.echoes = walls.judge(shot.tracks, points, f.t)
        elif f.rd is not None:
            shot.power, view.range_axis, view.velocity_axis = _map(f.rd, f.rd_axes)
        if f.tracks:
            shot.tracks = [(d["id"], d["x"], d["y"], d.get("vx", 0.0), d.get("vy", 0.0)) for d in f.tracks]
        view.shots.append(shot)
    if not view.shots:
        raise ValueError(f"{view.name} holds no frames")
    return view


def _detections(frame) -> list:
    """The points a radar already found by itself, as detections."""
    from .detection import Detection

    if frame.detections is not None:
        return list(frame.detections)
    p = frame.points
    if p is None:
        return []
    columns = np.broadcast_arrays(p.range, p.velocity, p.azimuth_deg, p.snr_db, p.elevation_deg)
    return [Detection(float(r), float(v), float(a), float(s), 0.0, -1, -1, float(e)) for r, v, a, s, e in zip(*columns)]


def _map(rd, axes) -> tuple:
    """A device's own range-Doppler map as (power, range axis, velocity axis), slowest speed first."""
    axes, rd = axes or {}, np.asarray(rd)
    dims = tuple(axes.get("dims", ("doppler", "range")))
    if set(dims) != {"doppler", "range"}:
        return None, None, None  # a map over angle: nothing to draw here
    power = np.abs(rd) ** 2 if np.iscomplexobj(rd) else rd.astype(float)
    power = power if dims[0] == "doppler" else power.T
    v = np.asarray(axes.get("velocity", np.arange(power.shape[0])), float)
    order = np.argsort(v)
    return power[order], np.asarray(axes.get("range", np.arange(power.shape[1])), float), v[order]


def _one_per_object(detections) -> list:
    """A person's legs and body give several echoes. Those that belong together count as one."""
    has_angle = any(math.isfinite(d.angle_deg) for d in detections)
    return cluster_detections(detections, angle_gap_deg=10.0 if has_angle else None)


def _tracks(tracker, points, t) -> list:
    out = []
    for tr in tracker.update(points, t):
        s = np.asarray(tr.state, float)
        if tracker.use_angle is True:
            out.append((tr.id, *map(float, s[:4])))
        else:  # no angle: distance and speed only, drawn straight ahead
            out.append((tr.id, 0.0, float(tr.range), 0.0, float(tr.radial_velocity)))
    return out


class _WallEchoes:
    """Which tracks are likely the echo of another object, by way of a wall.

    First principles: indoors, part of a person's echo reaches the radar straight, and part goes round by a wall. The way
    round is longer, so the copy looks farther away. A wall gives back only part of what hits it, so the copy is weaker than
    a real person at that distance would be (an echo fades with the 4th power of distance, which is taken out here). And
    it moves when the person moves, the same way, and not faster. A track that fits all of this is likely a copy.

    It is a guess. It is never used to drop anything: a small object behind a big one, both going the same way, fits too.
    """

    weaker_db, memory = 10.0, 1.5  # dB after taking out distance; s

    def __init__(self):
        self.seen: dict = {}  # number -> [(t, range, speed, dB), ...]

    def judge(self, tracks, points, t) -> set:
        now = {}
        for n, *state in tracks:
            r, v = _range_speed(*state)
            near = [d.power for d in points if abs(d.range - r) < 0.6 and abs(d.velocity - v) < 1.5 and d.power > 0]
            old = [x for x in self.seen.get(n, []) if t - x[0] <= self.memory]
            now[n] = [*old, (t, r, v, 10 * math.log10(max(near)) if near else math.nan)]
        self.seen = now
        return {a for a in now if any(self._copy(now[a], now[b]) for b in now if b != a)}

    def _copy(self, far, near) -> bool:
        other = {x[0]: x for x in near}
        pairs = [(x, other[x[0]]) for x in far if x[0] in other]
        _, r, v, db = np.array([a for a, _ in pairs]).T
        _, r0, v0, db0 = np.array([b for _, b in pairs]).T
        weaker = db - db0 + 40 * np.log10(np.maximum(r, 1e-3) / np.maximum(r0, 1e-3))
        if np.min(r - r0) < 0.3 or not np.isfinite(weaker).any() or np.nanmedian(weaker) > -self.weaker_db:
            return False
        speed, speed0 = float(np.median(v)), float(np.median(v0))
        if speed0 < 0:
            speed, speed0 = -speed, -speed0
        return speed0 > 0.3 and 0.2 * speed0 <= speed <= speed0 + 0.4


def _range_speed(x, y, vx, vy) -> tuple[float, float]:
    r = math.hypot(x, y)
    return r, (x * vx + y * vy) / r if r else 0.0


def _objects(view: View) -> list:
    """``(number, [(t, range, speed), ...])`` of every tracked object, the longest-seen first."""
    seen: dict = {}
    for s in view.shots:
        for n, *state in s.tracks:
            seen.setdefault(n, []).append((s.t, *_range_speed(*state)))
    return sorted(seen.items(), key=lambda item: -len(item[1]))


def describe(view: View, objects: int = 8) -> str:
    """The recording in words: what made it, how much there is, and the objects seen longest."""
    n, wf, first, last = len(view.shots), view.waveform, view.shots[0], view.shots[-1]
    span = last.t - first.t
    out = [f"{view.name}: {n} frame{'s' * (n != 1)}, {span:.1f} s, read as {view.device}"]
    if view.more:
        out[0] += " (there is more: --frames)"
    if wf is not None:
        reach = f"distance up to {wf.max_range:.1f} m, " if wf.measures_range else ""
        out.append(f"radar: {wf.fc / 1e9:.1f} GHz, {reach}speed up to ±{wf.max_velocity:.1f} m/s")
    counts = [len(s.detections) for s in view.shots]
    out.append(f"points: {np.mean(counts):.1f} per frame")
    if view.min_range > 0:
        blind = wf is not None and view.min_range <= wf.min_range
        why = "where it cannot listen because it is still sending" if blind else "where the radar hears itself"
        out[-1] += (
            f" (closer than {view.min_range:.2f} m left out, {why}"
            + ("" if blind else ": --min-range 0 keeps them")
            + ")"
        )
    rows = [(k, h) for k, h in _objects(view) if len(h) > 1]
    copies = {k for k, h in rows if 2 * sum(k in s.echoes for s in view.shots) > len(h)}
    rows = [(k, h) for k, h in rows if k not in copies]
    if rows:
        out.append("")
        out.append("object   seen from   to        distance           speed (+ = moving away)")
        for k, h in rows[:objects]:
            (t0, r0, _), (t1, r1, _) = h[0], h[-1]
            v = float(np.median([x[2] for x in h]))
            out.append(
                f"{k:>6}   {t0 - first.t:7.1f} s   {t1 - first.t:5.1f} s   {r0:5.1f} -> {r1:5.1f} m   {v:+6.1f} m/s"
            )
        if len(rows) > objects:
            out.append(f"   ... and {len(rows) - objects} seen for a shorter time")
        if copies:
            some = "1 more is likely an echo" if len(copies) == 1 else f"{len(copies)} more are likely echoes"
            out.append(f"{some} of these by way of a wall: farther, weaker, moving along.")
    return "\n".join(out)


class _Picture:
    """The figure, and how it changes from frame to frame."""

    def __init__(self, view: View):
        import matplotlib.pyplot as plt

        self.view = view
        shots = view.shots
        ranged = [d for s in shots for d in s.detections if math.isfinite(d.range)]
        self.has_map = shots[0].power is not None
        self.is_line = self.has_map and shots[0].power.shape[1] == 1  # a radar that measures speed, not distance
        from_above = [d for d in ranged if math.isfinite(d.angle_deg)] or any(s.tracks for s in shots)
        self.has_top = bool(from_above) and not self.is_line
        self.is_log = not self.has_map and not self.has_top  # speed readings: one curve over time
        n = max(1, self.has_map + self.has_top)
        self.fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 5.6), squeeze=False, layout="constrained")
        axes = list(axes[0])
        if self.is_log:
            self._log(axes[0])
        if self.has_map:
            (self._line if self.is_line else self._map)(axes.pop(0))
        if self.has_top:
            self._top(axes.pop(0), ranged)

    def _limits(self) -> tuple[float, float]:
        """Brightness from the usual noise level to the strongest echo beyond the leakage."""
        v = self.view
        keep = v.range_axis >= v.min_range if v.range_axis is not None and len(v.range_axis) > 1 else slice(None)
        db = to_db(np.stack([s.power[:, keep] for s in v.shots[:: max(1, len(v.shots) // 20)]]))
        db = db[np.isfinite(db)]
        lo, hi = float(np.median(db)), float(np.percentile(db, 99.99))
        return lo, max(hi, lo + 10)

    def _map(self, ax):
        r, v = self.view.range_axis, self.view.velocity_axis
        dr, dv = (r[1] - r[0]) / 2, (v[1] - v[0]) / 2
        lo, hi = self._limits()
        extent = [v[0] - dv, v[-1] + dv, r[0] - dr, r[-1] + dr]
        blank = np.zeros((len(r), len(v)))
        self.im = ax.imshow(blank, aspect="auto", origin="lower", extent=extent, vmin=lo, vmax=hi, cmap="viridis")
        self.fig.colorbar(self.im, ax=ax, label="Echo strength (dB)")
        (self.rings,) = ax.plot([], [], "o", mfc="none", mec="r", ms=9)
        ax.set(xlabel="Speed (m/s, + = moving away)", ylabel="Distance (m)", title="Range-Doppler map")

    def _line(self, ax):
        lo, hi = self._limits()
        (self.im,) = ax.plot(self.view.velocity_axis, np.full(len(self.view.velocity_axis), lo), lw=1)
        (self.rings,) = ax.plot([], [], "o", mfc="none", mec="r", ms=9)
        ax.set(xlabel="Speed (m/s, + = moving away)", ylabel="Echo strength (dB)", title="Doppler spectrum")
        ax.set_ylim(lo - 10, hi + 5)

    def _top(self, ax, ranged):
        far = [d.range for d in ranged] + [math.hypot(x, y) for s in self.view.shots for _, x, y, *_ in s.tracks]
        reach = 1.1 * float(np.percentile(far, 99)) if far else 10.0
        behind = any(abs(d.angle_deg) > 90 for d in ranged)
        (self.points,) = ax.plot([], [], "o", color="0.65", ms=4, label="points")
        (self.copies,) = ax.plot(
            [], [], "o", mfc="none", mec="tab:orange", alpha=0.5, ms=7, label="likely echoes off a wall"
        )
        if not any(s.echoes for s in self.view.shots):
            self.copies.set_label("_none")
        (self.objects,) = ax.plot([], [], "o", color="tab:orange", ms=9, label="objects, and where they are in 1 s")
        if not any(s.tracks for s in self.view.shots):
            self.objects.set_label("_none")
        self.arrows, self.labels, self.top = [], [], ax
        ax.plot(0, 0, "k^", ms=10, label="radar")
        ax.set(xlim=(-reach, reach), ylim=(-reach if behind else -0.05 * reach, reach))
        ax.set(
            xlabel="Left / right (m)",
            ylabel="Ahead (m)",
            title="From above"
            if any(math.isfinite(d.angle_deg) for d in ranged)
            else "Distance only: one receiver has no angle",
        )
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2, fontsize=8, frameon=False)

    def _log(self, ax):
        rows = [(s.t, d.velocity) for s in self.view.shots for d in s.detections if math.isfinite(d.velocity)]
        t, v = np.array(rows or [(0.0, np.nan)]).T
        ax.plot(t - self.view.shots[0].t, v, ".-", lw=0.8)
        ax.set(xlabel="Time (s)", ylabel="Speed (m/s, + = moving away)", title="Speed over time")

    def show(self, k: int):
        s = self.view.shots[k]
        self.fig.suptitle(f"{self.view.name}, {s.t - self.view.shots[0].t:.2f} s")
        if self.has_map:
            v = [d.velocity for d in s.detections]
            if self.is_line:
                self.im.set_ydata(to_db(s.power[:, 0]))
                self.rings.set_data(v, [float(to_db(np.array([d.power]))[0]) for d in s.detections])
            else:
                self.im.set_data(to_db(s.power).T)
                self.rings.set_data(v, [d.range for d in s.detections])
        if self.has_top:
            seen = [d for d in s.detections if math.isfinite(d.range) and math.isfinite(d.angle_deg)]
            self.points.set_data([d.x for d in seen], [d.y for d in seen])
            real = [o for o in s.tracks if o[0] not in s.echoes]
            self.objects.set_data([o[1] for o in real], [o[2] for o in real])
            self.copies.set_data([o[1] for o in s.tracks if o not in real], [o[2] for o in s.tracks if o not in real])
            for old in self.arrows + self.labels:
                old.remove()
            self.arrows, self.labels = [], []
            for k, (n, x, y, vx, vy) in enumerate(sorted(real, key=lambda o: math.hypot(o[1], o[2]))):
                self.arrows += self.top.plot([x, x + vx], [y, y + vy], "-", color="tab:orange", lw=2)
                if k >= 4:  # name the nearest few: more would be written over each other
                    continue
                r, v = _range_speed(x, y, vx, vy)
                text = f"{n}: {r:.1f} m, {v:+.1f} m/s"
                self.labels.append(
                    self.top.annotate(
                        text, (x, y), (8, 6), textcoords="offset points", fontsize=8, annotation_clip=True
                    )
                )


def draw(view: View, frame: int | None = None):
    """A Matplotlib figure of one frame (default: the one with most tracked objects)."""
    picture = _Picture(view)
    if frame is None:
        frame = max(range(len(view.shots)), key=lambda k: (len(view.shots[k].tracks), len(view.shots[k].detections)))
    picture.show(frame)
    return picture.fig


def _frame_time(view: View) -> float:
    """Seconds per frame as recorded, kept between 0.03 and 0.5 so that it can be watched."""
    t = np.array([s.t for s in view.shots])
    step = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    return min(max(step, 0.03), 0.5) if math.isfinite(step) else 0.1


def save(view: View, path) -> Path:
    """Write ``.gif`` or ``.mp4`` (the whole recording; mp4 needs ffmpeg), or one frame as ``.png``, ``.pdf``, ``.svg``."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    path = Path(path)
    if path.suffix.lower() in (".gif", ".mp4"):
        picture = _Picture(view)
        step = 1 if picture.is_log else len(view.shots)
        film = FuncAnimation(picture.fig, picture.show, frames=step, interval=1000 * _frame_time(view))
        film.save(path, writer="pillow" if path.suffix.lower() == ".gif" else "ffmpeg", dpi=90)
        plt.close(picture.fig)
    else:
        fig = draw(view)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return path


def show(view: View) -> None:
    """Open a window: a slider for the time, and the space bar or the button to play and pause."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, Slider

    picture = _Picture(view)
    fig, n = picture.fig, len(view.shots)
    picture.show(0)
    if n > 1 and not picture.is_log:
        fig.get_layout_engine().set(rect=(0, 0.09, 1, 0.91))
        slider = Slider(fig.add_axes([0.16, 0.025, 0.72, 0.03]), "frame", 0, n - 1, valinit=0, valstep=1)
        button = Button(fig.add_axes([0.03, 0.02, 0.07, 0.045]), "pause")
        timer = fig.canvas.new_timer(interval=int(1000 * _frame_time(view)))
        playing = [True]

        def toggle(*_):
            playing[0] = not playing[0]
            button.label.set_text("pause" if playing[0] else "play")
            fig.canvas.draw_idle()

        def moved(k):
            picture.show(int(k))
            fig.canvas.draw_idle()

        slider.on_changed(moved)
        button.on_clicked(toggle)
        fig.canvas.mpl_connect("key_press_event", lambda e: toggle() if e.key == " " else None)
        timer.add_callback(lambda: slider.set_val((slider.val + 1) % n) if playing[0] else None)
        timer.start()
    plt.show()
