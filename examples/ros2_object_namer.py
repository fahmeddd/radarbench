"""Live ROS 2 node: names the objects a radar sees.

    ros2 run ... or simply:  python examples/ros2_object_namer.py --model my_model --range-step 0.22 --speed-step 0.063

Listens to /radar/points (sensor_msgs/PointCloud2: x, y, velocity, snr) and, if there, /radar/range_doppler
(sensor_msgs/Image, 32FC1, dB; see radarbench.devices.ros_naming). Publishes /radar/objects
(vision_msgs/Detection3DArray), which RViz shows with the vision_msgs plugin. Change topics with --points, --picture, --out.

Needs a sourced ROS 2 with rclpy and vision_msgs, and a model you trained and saved (TwoViewClassifier.save)."""

import argparse


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="folder written by TwoViewClassifier.save")
    ap.add_argument("--range-step", type=float, help="metres per column of the range-Doppler picture")
    ap.add_argument("--speed-step", type=float, help="m/s per row of the range-Doppler picture")
    ap.add_argument(
        "--doppler-sign", type=int, choices=(1, -1), default=1, help="-1 if the points' speed is + towards the radar"
    )
    ap.add_argument("--points", default="/radar/points")
    ap.add_argument("--picture", default="/radar/range_doppler")
    ap.add_argument("--out", default="/radar/objects")
    a = ap.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, PointCloud2
    from vision_msgs.msg import Detection3DArray

    from radarbench.devices import ros
    from radarbench.devices.ros_naming import ObjectNamer
    from radarbench.twoviews import TwoViewClassifier

    namer = ObjectNamer(TwoViewClassifier.load(a.model), a.range_step, a.speed_step, doppler_sign=a.doppler_sign)
    rclpy.init()
    node = Node("radarbench_object_namer")
    out = node.create_publisher(Detection3DArray, a.out, 10)

    def on_points(raw):  # raw=True hands over the bytes, which RadarBench reads itself
        answer = namer.points(ros.deserialize_pointcloud2(raw))
        out.publish(deserialize_message(ros.serialize_detections(answer), Detection3DArray))

    node.create_subscription(PointCloud2, a.points, on_points, qos_profile_sensor_data, raw=True)
    if a.range_step and a.speed_step:
        node.create_subscription(
            Image, a.picture, lambda raw: namer.picture(ros.deserialize_image(raw)), qos_profile_sensor_data, raw=True
        )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == "__main__":
    main()
