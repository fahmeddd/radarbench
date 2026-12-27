# 24. Points and range-Doppler picture together: people, cyclists and cars

**Outcome: beta. Both views together name objects better than either alone:** 80 % right against 75 % for the points and 74 % for the range-Doppler picture (guessing: 33 %), with whole days held out. This is a comparison, not an exam.

## Why two views

A **point cloud** says where the echoes are: a car is wide and strong, a person small and weak. It keeps only what stands out from the noise. The **range-Doppler picture** keeps everything at the object's distance, so it also shows swinging legs or turning
wheels that are too weak to become points. The two fail in different situations.

`radarbench.twoviews` measures 13 numbers of an object's points and 26 of its cut-out range-Doppler picture, follows the object for a second, and trains one classifier per view. Their log-probabilities are averaged. If one view is missing at a moment, the other decides alone.

## The test

22 recordings of a TI AWR1843 (77 GHz, 8 virtual antennas; Gao et al., see section 5) on four days, ten looks a second. Objects are found by the radar alone; the camera's labels only say what the nearest labelled object is. For the picture, all antennas are pointed at the object.
Each day is scored by classifiers trained on the other three.

| right, average over recordings | points only | range-Doppler only | **both** |
|---|---|---|---|
| person (13 recordings) | 86.0 % | 81.9 % | 85.3 % |
| cyclist (11) | 70.2 % | 68.6 % | **74.7 %** |
| car (13) | 68.3 % | 71.2 % | **80.7 %** |
| **average** | 74.8 % | 73.9 % | **80.2 %** |

The gain over the points alone is 5.4 percentage points [0.8, 11.0], over the picture alone 6.3 [2.6, 10.5] (95 %, over recordings). With single recordings held out instead of days, the gain over the points is 3.1 [-1.5, 8.9]: smaller, and not certain. People gain nothing.

## Read this before you rely on it

* **Not an exam.** All 22 recordings had been used by earlier work here, and no pass marks were set beforehand.
* An object without a label nearby is not scored, so nothing is said about clutter being given a name. Every object gets one of the classes; there is no "unknown".
* Buses and trucks count as cars (one recording); motorbikes are left out. One radar, one city.
* Objects that stand still are removed by the standard pipeline before either view is taken.
* A single-antenna radar gives points without direction; then the points say much less. The recordings behind `dronebird` (section 23) are of that kind, so drones have not been tested with both views.

## In ROS 2

`radarbench.devices.ros_naming.ObjectNamer` takes `sensor_msgs/PointCloud2` and, if there, the range-Doppler picture as `sensor_msgs/Image` (32FC1, dB), and answers with `vision_msgs/Detection3DArray`:

```python
from radarbench.devices import ros
from radarbench.devices.ros_naming import ObjectNamer
from radarbench.twoviews import TwoViewClassifier

namer = ObjectNamer(TwoViewClassifier.load("my_model"), range_step=0.223, speed_step=0.063)
for topic, kind, t, msg in ros.read_bag("drive.mcap"):
    if topic == "/radar/range_doppler":
        namer.picture(msg)
    elif topic == "/radar/points":
        for thing in namer.points(msg).detections:
            print(t, thing.id, thing.name, thing.position)
```

This works on recorded bags without ROS installed. `examples/ros2_object_namer.py` is the live node. **The messages** were checked byte for byte against an independent ROS 2 library (`rosbags`), **this live node has not yet been run on a ROS 2 system** ([the one that publishes a radar's points](../ros2.md) has), and no bag from a real
radar driver has been tried.

## Repeat it

`validation.two_views.table` (about 15 minutes on two cores), `held_out_scores`, `rates` and `gain`; the figures are in `tests/evidence/twoviews/results.json`. No trained model is included.
