"""Make the animated range-Doppler map shown in the README (docs/img/readme_range_doppler.gif).

What the picture is, from first principles
------------------------------------------
An FMCW radar sends many frequency "chirps". One FFT over the samples of each chirp turns
echo delay into a frequency, i.e. **range**; a second FFT across chirps turns the echo's
phase step from chirp to chirp into the Doppler frequency, i.e. **radial velocity**. The
result is a 2-D image, the *range-Doppler map*: distance across, radial speed up,
brightness = echo strength. A moving object is a bright spot.

This script simulates a 77 GHz street scene for a few seconds: a car drives towards the
radar while a pedestrian walks away. For every frame it runs ``RadarPipeline`` (FFTs,
CFAR detection, sub-bin interpolation), draws a box round each detection, and writes a
caption comparing the car's measured range AND velocity with the truth.

Only matplotlib and Pillow are used. Run from the repository folder:

    python scripts/make_readme_gif.py            # writes docs/img/readme_range_doppler.gif
    python scripts/make_readme_gif.py --out x.gif --frames 20
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

import radarbench as rb  # noqa: E402

NAVY, CYAN, ORANGE = "#070b14", "#3ee6ff", "#ff7a2a"
TEXT, MUTED = "#e6f1ff", "#7f8ea8"
OUT = Path(__file__).resolve().parents[1] / "docs" / "img" / "readme_range_doppler.gif"

# Echo strength colour scale: noise stays navy, strong echoes go cyan then white.
CMAP = LinearSegmentedColormap.from_list("radarbench", [NAVY, "#0d2a4a", "#137a9c", CYAN, "#ffffff"])


def scene_at(t: float) -> list[rb.Target]:
    """True positions at time t (s). Positive velocity = moving away from the radar."""
    car_v, ped_v = -9.0, 1.3
    return [rb.Target(range=44.0 + car_v * t, velocity=car_v, angle_deg=4, snr_db=8, label="car"),
            rb.Target(range=9.0 + ped_v * t, velocity=ped_v, angle_deg=-12, snr_db=-2, label="pedestrian")]


def render_frame(radar, result, truth, t: float, dpi: int) -> Image.Image:
    r_ax, v_ax = result.range_axis, result.velocity_axis
    noise = np.median(result.power)
    img = 10 * np.log10(np.maximum(result.power / noise, 1e-12))  # dB above the typical noise

    fig = plt.figure(figsize=(7.2, 4.05), dpi=dpi, facecolor=NAVY)
    ax = fig.add_axes([0.09, 0.2, 0.88, 0.68], facecolor=NAVY)
    ax.imshow(img.T, origin="lower", aspect="auto", cmap=CMAP, vmin=3, vmax=45, interpolation="nearest",
              extent=[v_ax[0], v_ax[-1], r_ax[0], r_ax[-1]])
    dr, dv = radar.range_resolution, radar.velocity_resolution
    for det in result.detections:  # box = what the detector found
        ax.add_patch(Rectangle((det.velocity - 3 * dv, det.range - 10 * dr), 6 * dv, 20 * dr,
                               fill=False, ec=ORANGE, lw=1.6))
    for tg in truth:
        ax.text(tg.velocity, tg.range + 13 * dr, tg.label, color=ORANGE, fontsize=8, ha="center",
                va="bottom", family="monospace")
    ax.set_xlim(-14, 14)
    ax.set_ylim(0, 48)
    ax.set_xlabel("radial velocity (m/s), + = moving away", color=MUTED, fontsize=9)
    ax.set_ylabel("range (m)", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color("#1c2840")
    fig.text(0.09, 0.93, "RadarBench  ·  77 GHz range-Doppler map", color=CYAN, fontsize=11,
             family="monospace", weight="bold")
    fig.text(0.97, 0.93, f"t = {t:4.1f} s", color=MUTED, fontsize=9, family="monospace", ha="right")

    car = truth[0]
    m = rb.match_detections(result.detections, [car])[0]
    if m.matched:
        caption = (f"car  measured vs truth:  range {car.range + m.range_error:5.2f} m / {car.range:5.2f} m"
                   f"   velocity {car.velocity + m.velocity_error:+6.2f} / {car.velocity:+6.2f} m/s")
    else:
        caption = "car  not detected this frame"
    fig.text(0.5, 0.045, caption, color=TEXT, fontsize=8.5, family="monospace", ha="center")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=NAVY)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--step", type=float, default=0.15, help="seconds of scene time between frames")
    ap.add_argument("--ms", type=int, default=170, help="display time per GIF frame, ms")
    ap.add_argument("--dpi", type=int, default=100)
    args = ap.parse_args(argv)

    radar = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                    sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=4)
    pipe = rb.RadarPipeline(radar)
    frames, worst_r, worst_v = [], 0.0, 0.0
    for k in range(args.frames):
        t = k * args.step
        scene = scene_at(t)
        result = pipe.process(rb.simulate_frame(radar, scene, rng=k))
        truth = [tg.at(radar.dwell_time / 2) for tg in scene]  # FFTs measure the mid-frame state
        m = rb.match_detections(result.detections, truth[:1])[0]
        if m.matched:
            worst_r, worst_v = max(worst_r, abs(m.range_error)), max(worst_v, abs(m.velocity_error))
        frames.append(render_frame(radar, result, truth, t, args.dpi))

    # One shared 64-colour palette keeps colours steady from frame to frame and the file small.
    palette = frames[len(frames) // 2].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    gif = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gif[0].save(args.out, save_all=True, append_images=gif[1:], duration=args.ms, loop=0,
                optimize=True, disposal=1)
    size = args.out.stat().st_size
    print(f"wrote {args.out}  ({size / 1e6:.2f} MB, {len(gif)} frames, {len(gif) * args.ms / 1000:.1f} s)")
    print(f"car, worst error over all frames: range {worst_r * 100:.1f} cm, velocity {worst_v * 100:.1f} cm/s")
    return args.out


if __name__ == "__main__":
    main()
