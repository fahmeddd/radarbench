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

The node uses `PipelineSettings.for_recordings`, so the transmitter's own leakage near 0 m does not show up as an object.

### On a robot that moves

Give the node the robot's odometry, and where the radar sits on the robot: `x` ahead, `y` to the left, `z` up (m), and the direction it looks (degrees, + = to the left).

```bash
python -m radarbench.devices.ros_live --dca1000 --cfg profile.cfg --odom /odom --mount 0.4 0.2 0.3 15
```

First principles: a radar measures how fast an object comes closer *to the radar*. Drive toward a wall at 1 m/s and the wall reads $-1$ m/s, just like a person walking at you. For something that stands still
in the direction $\mathbf u$ (a vector of length 1), the reading is

$$ v_\text{read} = -\,\mathbf u \cdot \mathbf v_\text{radar}, \qquad \mathbf v_\text{radar} = \mathbf v_\text{robot} + \boldsymbol\omega \times \mathbf d . $$

The second part is there because a robot that turns at $\boldsymbol\omega$ swings a radar mounted $\mathbf d$ away from its centre around. The node takes this out, so tracks have speeds over ground, in the odometry's frame: things that move are orange,
things that stand still grey. When no odometry comes for half a second it says so and sends no tracks, rather than wrong ones. The points stay as measured, in the frame `radar`; to see both in RViz, your robot must publish the
transform between the two frames. Odometry must be live, so replay it together with the recording.

In your own node, `radarbench.devices.ros_live.frame_messages` makes the messages and `publish(frames, node=...)` does the whole job.

## Recordings, without ROS

`open_recording("drive.mcap")` reads ROS 2 bags (`.mcap` and `.db3`), and `radarbench.devices.ros` writes them. See [supported radars](devices.md).
[Naming objects](validation/24_two_views.md) works on both.

## How far it is checked

The node was run on ROS 2 Jazzy with an independent listener that knows nothing of RadarBench: every frame arrived, on time, with two simulated targets at the right distance, side and speed, from a file and
from packets sent like a DCA1000's. With odometry, a simulated robot drove and turned while a separate program sent `/odom`:
three posts stood still within 0.1 m of their true places, and a person walking at 1.0 m/s was followed with the right speed and direction. It has not yet been run with a real board or on a real robot. *Alpha.*
