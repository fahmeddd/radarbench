"""The MIT coffee-can radar, all three modes, through real WAV files.

This script *synthesises* recordings in the exact format the radar produces
(stereo WAV, left = sync, right = video, 44.1 kHz), then reads them back with the
same functions you would use on your own recordings:

    fs, data = coffeecan.read_wav("my_recording.wav")

Run:  python examples/coffee_can.py
"""

import numpy as np

import radarbench as orad
from radarbench import coffeecan as cc
from radarbench import sar

radar = cc.coffee_can_fmcw()  # 2.40-2.50 GHz, 20 ms up-ramp, audio-rate sampling
print(radar.summary())
print(f"Video filter (15 kHz) limits range to {cc.video_bandwidth_max_range(radar):.0f} m\n")

# ---- Mode 1: Doppler (CW) --------------------------------------------------------
cc.synthesize_recording("doppler", "doppler.wav", duration=3, targets=[orad.Target(30, -12, snr_db=0)], rng=2)
fs, data = cc.read_wav("doppler.wav")
_, video = cc.split_channels(data)
t_d, speeds, d_db = cc.doppler_time(video, cc.coffee_can_doppler())
print(f"Doppler mode: car speed {np.mean([cc.peak_speed(speeds, r) for r in d_db]):.2f} m/s (truth 12; "
      "one real audio channel cannot tell approaching from receding)")

# ---- Mode 2: ranging (RTI) ---------------------------------------------------------
cc.synthesize_recording("ranging", "ranging.wav", duration=6,
                        targets=[orad.Target(20, 1.0, snr_db=0, label="walker"),
                                 orad.Target(60, 0, snr_db=10, label="wall")], rng=1)
fs, data = cc.read_wav("ranging.wav")
sync, video = cc.split_channels(data)
t_r, profiles = cc.ranging_profiles(sync, video, fs)
ranges, rti = cc.range_time_intensity(profiles, radar, mti=True)
track = ranges[np.argmax(rti, axis=1)]
rate = np.polyfit(t_r[1:], track, 1)[0]
print(f"Ranging mode: {len(t_r)} ramps; walker range rate {rate:.3f} m/s (truth 1.0); "
      f"wall at 60 m removed by the 2-pulse canceller")

# ---- Mode 3: SAR -------------------------------------------------------------------
rail = np.arange(0, 2.44, 0.0508) - 1.22  # 8 ft rail, 2-inch steps
scene = [(-3, 25, 5), (4, 40, 5), (5.5, 40, 5)]  # (x, y, SNR dB)
cc.synthesize_recording("sar", "sar.wav", scatterers=scene, rail_positions=rail, ramps_per_position=4, rng=3)
fs, data = cc.read_wav("sar.wav")
sync, video = cc.split_channels(data)
stops = cc.sar_positions(sync, video, fs)
x_grid, y_grid = np.arange(-10, 10, 0.1), np.arange(15, 50, 0.25)
image = sar.backproject(stops, radar, rail, x_grid, y_grid)
res = sar.cross_range_resolution(radar.wavelength, 40, np.ptp(rail))
print(f"SAR mode: {len(stops)} rail positions found from sync gaps; cross-range resolution at 40 m "
      f"~{res:.1f} m, so the two targets 1.5 m apart are separated")

try:
    import matplotlib.pyplot as plt

    from radarbench.plotting import plot_rti, plot_sar

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].imshow(d_db.T, aspect="auto", origin="lower", cmap="jet", vmin=-40, vmax=0,
                   extent=[t_d[0], t_d[-1], speeds[0], speeds[-1]])
    axes[0].set_ylim(0, 25)
    axes[0].set(xlabel="Time (s)", ylabel="Speed (m/s)", title="Doppler mode")
    plot_rti(t_r[1:], ranges, rti, axes[1], max_range=100)
    plot_sar(image, x_grid, y_grid, axes[2])
    fig.tight_layout()
    fig.savefig("coffee_can.png", dpi=110)
    print("\nSaved coffee_can.png")
except ImportError:
    pass
