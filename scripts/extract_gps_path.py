#!/usr/bin/env python3
"""Pre-extract the ego trajectory from a ROS2 rosbag into a single .npz file.

Reads the GNSS source (default /gnss/odometry; /gnss/pose also works) and
writes:
    timestamps_ns  (N,)    int64    header-stamp nanoseconds, monotone
    xy             (N, 2)  float64  position in the source's local frame [m]
    heading        (N,)    float64  yaw [rad], 0 = +x_local, CCW positive
    altitude       (N,)    float64  z [m] (informational only)

The TFv6 inference node loads this file, looks up the ego pose by the
incoming frame's timestamp, walks forward along the path to pick target
points at configured distances, then rotates them into the ego frame.

Usage:
    python3 extract_gps_path.py \\
        --bag /home/ulrikyi/master/naplab-niro/rosbag \\
        --output /home/ulrikyi/master/naplab-niro/rosbag/gps_path.npz
"""

import argparse
import math
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def _quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


def _open_reader(bag_path: str) -> rosbag2_py.SequentialReader:
    is_mcap = any(Path(bag_path).glob("*.mcap"))
    storage_id = "mcap" if is_mcap else "sqlite3"
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=bag_path, storage_id=storage_id),
        rosbag2_py.ConverterOptions("", ""),
    )
    return reader


def extract(bag_path: str, output: str, topic: str) -> None:
    reader = _open_reader(bag_path)
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if topic not in types:
        gnss_like = sorted(t for t in types if "gnss" in t.lower())
        raise SystemExit(
            f"Topic {topic!r} not found in {bag_path}. GNSS-ish topics: {gnss_like}"
        )
    msg_cls = get_message(types[topic])
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))

    timestamps = []
    xs, ys, zs, yaws = [], [], [], []
    while reader.has_next():
        recv_topic, raw, _ = reader.read_next()
        if recv_topic != topic:
            continue
        msg = deserialize_message(raw, msg_cls)
        # nav_msgs/Odometry  → msg.pose.pose.{position,orientation}
        # PoseStamped         → msg.pose.{position,orientation}
        pose = msg.pose.pose if hasattr(msg.pose, "pose") else msg.pose
        pos, ori = pose.position, pose.orientation
        stamp_ns = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        timestamps.append(stamp_ns)
        xs.append(pos.x)
        ys.append(pos.y)
        zs.append(pos.z)
        yaws.append(_quat_to_yaw(ori.x, ori.y, ori.z, ori.w))

    if not timestamps:
        raise SystemExit(f"No messages read on {topic}")

    ts = np.asarray(timestamps, dtype=np.int64)
    xy = np.column_stack([xs, ys]).astype(np.float64)
    heading = np.asarray(yaws, dtype=np.float64)
    altitude = np.asarray(zs, dtype=np.float64)

    order = np.argsort(ts, kind="stable")
    ts, xy, heading, altitude = ts[order], xy[order], heading[order], altitude[order]

    np.savez_compressed(
        output, timestamps_ns=ts, xy=xy, heading=heading, altitude=altitude
    )
    arc_len_m = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    dur_s = float((ts[-1] - ts[0]) / 1e9)
    print(
        f"Wrote {output}: {len(ts)} samples, "
        f"duration {dur_s:.1f}s, path length {arc_len_m:.1f}m"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bag", required=True, help="Path to rosbag directory")
    p.add_argument("--output", default="gps_path.npz")
    p.add_argument("--topic", default="/gnss/odometry")
    args = p.parse_args()
    extract(args.bag, args.output, args.topic)


if __name__ == "__main__":
    main()
