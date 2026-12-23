"""Template: run your own recordings through the library.

Fill in the waveform numbers and file layout for your radar, then:
  1. check the loader against a known target (corner reflector at a measured range),
  2. get detections and a point cloud per frame,
  3. label tracks and build a micro-Doppler training set from real data.

Run:  python examples/real_data.py path/to/recording.bin
"""

import sys

import radarbench as orad

# FeatureSet, features_from_recording and read_ti_dca1000 are used in the commented-out alternatives below
from radarbench.datasets import FeatureSet, features_from_recording, read_raw_cube, read_ti_dca1000  # noqa: F401
from radarbench.pointcloud import PointCloud

# ---- 1. describe YOUR radar (these numbers are placeholders) ---------------
# Example: a TI-style 77 GHz evaluation board, 1 TX x 4 RX.
radar = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                  sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=4)

path = sys.argv[1] if len(sys.argv) > 1 else None
if path is None:
    print("usage: python examples/real_data.py recording.bin  (edit the radar and layout first)")
    sys.exit(0)

# ---- 2. pick the reader that matches your file -----------------------------
# Generic flat binary: describe sample type and axis order (slowest first).
frames = read_raw_cube(path, n_rx=radar.n_rx, n_pulses=radar.n_pulses, n_fast=radar.n_samples,
                       sample_format="int16_iq", order="pulse,rx,fast")
# TI mmWave + DCA1000 capture instead:
# frames = read_ti_dca1000(path, n_samples=radar.n_samples, n_chirps=radar.n_chirps, n_rx=4, n_tx=1)

# ---- 3. process ---------------------------------------------------------------
pipe = orad.RadarPipeline(radar)
dwells, clouds = [], []
for k, raw in enumerate(frames):
    result = pipe.process(raw)
    clouds.append(PointCloud.from_frame(result, t=k * radar.dwell_time, frame=k))
    dwells.append(raw)
    if k == 0:
        print("First frame detections (check against a known target):")
        for d in result.detections[:10]:
            print(f"  {d.range:8.2f} m  {d.velocity:7.2f} m/s  az {d.angle_deg:6.1f}  el {d.elevation_deg:5.1f}"
                  f"  SNR {d.snr_db:5.1f} dB")
PointCloud.concatenate(clouds).to_pcd("recording.pcd")
print(f"Processed {len(dwells)} frames -> recording.pcd")

# ---- 4. label a target and add it to a real training set ---------------------
# Pick a target you know (e.g. from video): its range and azimuth.
# Note: rotor micro-Doppler needs a short chirp period (high max velocity).
# features = features_from_recording(dwells[10:30], radar, range_m=14.0, az_deg=8.0)
# fs = FeatureSet.from_csv("real_features.csv")   # or FeatureSet() to start
# fs.add(features, "human", note=f"{path} frames 10-30")
# fs.to_csv("real_features.csv")
# Then: SoftmaxClassifier().fit(fs.X, fs.y, fs.class_names)
