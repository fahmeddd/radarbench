"""Detections in, tracks out, in ASTERIX: the format many displays and trackers already understand.

Simulated plots of one aircraft and some false ones are written as category 048. They are then read back as if
another radar had sent them, tracked, and the tracks written as category 062.

Run:  python examples/asterix_in_out.py
"""

import math
import tempfile
from pathlib import Path

import numpy as np

import radarbench as rb
from radarbench.devices import Frame, open_recording
from radarbench.devices.asterix import tracks_to_asterix, write_asterix

rng = np.random.default_rng(1)
folder = Path(tempfile.mkdtemp())
NORTH = 30.0  # the radar points 30 degrees clockwise from north


def plot(r, v, az):
    return rb.Detection(r, v, az, 15.0, 1.0, 0, 0)


# 1. a radar sees an aircraft (60 m/s, moving away) and two false plots per second
VX, VY, plots = 20.0, 56.6, []
for t in range(40):
    x, y = 500 + VX * t, 5000 + VY * t
    r = math.hypot(x, y)
    real = plot(r + rng.normal(0, 5), (x * VX + y * VY) / r + rng.normal(0, 0.5),
                math.degrees(math.atan2(x, y)) + rng.normal(0, 0.2))
    false = [plot(rng.uniform(500, 12000), rng.uniform(-80, 80), rng.uniform(-60, 60)) for _ in range(2)]
    plots.append((36000.0 + t, [real, *false]))  # seconds since midnight UTC
write_asterix(folder / "plots.ast", plots, boresight_deg=NORTH, sac=1, sic=1, simulated=True)

# 2. read them back and track
tracker, tracked = rb.Tracker(range_std=5.0, angle_std_deg=0.3, velocity_std=0.6), []
for f in open_recording(folder / "plots.ast", device="asterix", boresight_deg=NORTH):
    tracked.append(Frame(t=f.t, tracks=list(tracker.update(f.detections, t=f.t))))

# 3. write the tracks; a live system would send each block as one UDP packet instead
write_asterix(folder / "tracks.ast", tracked, boresight_deg=NORTH, sac=1, sic=2, simulated=True)
packets = tracks_to_asterix(tracked[-1].tracks, tracked[-1].t, boresight_deg=NORTH, sac=1, sic=2, simulated=True)

last = list(open_recording(folder / "tracks.ast", boresight_deg=NORTH))[-1]
x, y = 500 + VX * 39, 5000 + VY * 39
print(f"files in {folder}")
print(f"aircraft: ({x:.0f}, {y:.0f}) m, ({VX:.1f}, {VY:.1f}) m/s")
for tr in last.tracks:
    print(f"track {tr['id']}: ({tr['x']:.0f}, {tr['y']:.0f}) m, ({tr['vx']:.1f}, {tr['vy']:.1f}) m/s")
print(f"last update as a packet ({len(packets[0])} bytes): {packets[0].hex()}")
