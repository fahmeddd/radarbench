# ROS 2

ROS 2 is the system many robots run on. Its programs do not call each other: each *publishes* messages on named topics, and whoever listens gets them.
RadarBench can take part live, or work on recordings without ROS installed.

## Live

With your ROS 2 set up (`source /opt/ros/jazzy/setup.bash`) and RadarBench installed for the same Python:

```bash
python -m radarbench.devices.ros_live capture_Raw_0.bin                 # play a recording at its own speed
python -m radarbench.devices.ros_live run1.orad.npz --loop
python -m radarbench.devices.ros_live --dca1000 --cfg profile.cfg       # a TI board as it measures
```

| Topic | Message | What it holds |
|---|---|---|
| `radar/points` | `sensor_msgs/PointCloud2` | detections: x, y, z, `velocity` (m/s, + = moving away), `snr` (dB) |
| `radar/range_doppler` | `sensor_msgs/Image`, 32FC1 | power in dB, a row per speed, a column per range |
| `radar/tracks` | `visualization_msgs/MarkerArray` | an arrow for each object (its movement in one second), with number, distance and speed |

In RViz set *Fixed Frame* to `radar` and add the topics. Axes follow ROS: x ahead, y to the left, z up.

In your own node, `radarbench.devices.ros_live.frame_messages` makes the messages and `publish(frames, node=...)` does the whole job.

## Recordings, without ROS

`open_recording("drive.mcap")` reads ROS 2 bags (`.mcap` and `.db3`), and `radarbench.devices.ros` writes them. See [supported radars](devices.md).
[Naming objects](validation/24_two_views.md) works on both.

## How far it is checked

The node was run on ROS 2 Jazzy with an independent listener that knows nothing of RadarBench: every frame arrived, on time, with two simulated targets at the right distance, side and speed, from a file and
from packets sent like a DCA1000's. It has not yet been run with a real board attached. *Alpha.*
