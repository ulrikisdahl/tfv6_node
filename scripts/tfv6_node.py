#!/usr/bin/env python3
"""ROS2 inference node for the TFv6 vision-only model, adapted for the
naplab-niro rosbag (real-world driving, no CARLA, no route node).

Inputs in this rosbag:
  /cameras/{front,left,rear,right}/image_compressed  foxglove_msgs/CompressedVideo  (h264)
  /vehicle/state                                     car_control/VehicleState       (v_ego in km/h)
  /gnss/velocity                                     geometry_msgs/TwistStamped     (optional speed source)

Outputs:
  /tfv6/predicted_path    nav_msgs/Path     future waypoints in ego frame
  /tfv6/predicted_route   nav_msgs/Path     route checkpoints in ego frame
  /tfv6/target_speed      std_msgs/Float32  scalar m/s

The model was trained on 6 CARLA cameras stitched into a 2304x384 strip.
This bag only has 4 cameras, so we duplicate them into the 6 slots via a
configurable `camera_slot_mapping`. Default: [front, front, front, rear,
rear, rear]. This is a known mismatch -- predictions will be degraded, but
the goal here is just to see the model run end-to-end on real data.

Planning inputs (target points + command) are synthesized inside the node
for the rosbag case: command is hardcoded to LANEFOLLOW (4) and the three
target points are placed along the ego x-axis at configurable distances.
For a curved route this is wrong, but for a "drive straight" smoke test
it is enough.

Inference is driven by a timer that grabs the latest decoded frame from
each camera -- no ApproximateTimeSynchronizer (each h264 decoder has its
own buffer delay, so sync would frequently drop frames).
"""

import json
import math
import os
import sys
import time
from pathlib import Path
from threading import Lock
from typing import Optional, Sequence

import av  # PyAV: pip install av
import cv2
import numpy as np
import rclpy
import torch
from rclpy.node import Node

from foxglove_msgs.msg import CompressedVideo
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Path as PathMsg
from std_msgs.msg import Float32

from car_control.msg import VehicleState

LEAD_ROOT = os.environ.get(
    "LEAD_PROJECT_ROOT", "/home/ulrikyi/master/sim/mixture-of-styles"
)
if LEAD_ROOT not in sys.path:
    sys.path.insert(0, LEAD_ROOT)

from lead.tfv6.tfv6 import TFv6  # noqa: E402
from lead.training.config_training import TrainingConfig  # noqa: E402

NUM_MODEL_CAMS = 6
CAM_W = 384
CAM_H = 384
JPEG_QUALITY = 95


def _split_thirds(img: np.ndarray) -> list[np.ndarray]:
    """Split a wide image horizontally into 3 equal thirds (left, mid, right).

    Used by camera_input_mode='split_thirds' so the front camera fills the
    three "front" model slots and the rear camera fills the three "rear"
    slots, approximating the CARLA-style wide stitched view.
    """
    w = img.shape[1]
    w3 = w // 3
    return [img[:, 0:w3], img[:, w3:2 * w3], img[:, 2 * w3:3 * w3]]


def command_to_one_hot(cmd: int) -> np.ndarray:
    if cmd < 1 or cmd > 6:
        cmd = 4
    out = np.zeros(6, dtype=np.float32)
    out[cmd - 1] = 1.0
    return out


class _GpsPath:
    """Pre-extracted ego trajectory used to synthesize target points.

    Produced offline by extract_gps_path.py. At inference time we look up the
    pose corresponding to the latest camera frame (nearest-timestamp), walk
    forward along the recorded path until each requested distance, then
    rotate the resulting points into the ego frame (x forward, y left).
    """

    def __init__(
        self,
        timestamps_ns: np.ndarray,
        xy: np.ndarray,
        heading: np.ndarray,
    ) -> None:
        self.timestamps_ns = timestamps_ns
        self.xy = xy
        self.heading = heading

    def _nearest_idx(self, timestamp_ns: int) -> int:
        idx = int(np.searchsorted(self.timestamps_ns, timestamp_ns))
        if idx <= 0:
            return 0
        if idx >= len(self.timestamps_ns):
            return len(self.timestamps_ns) - 1
        before = self.timestamps_ns[idx - 1]
        after = self.timestamps_ns[idx]
        return idx - 1 if (timestamp_ns - before) <= (after - timestamp_ns) else idx

    def get_target_points_ego(
        self, timestamp_ns: int, distances: Sequence[float]
    ) -> np.ndarray:
        idx = self._nearest_idx(timestamp_ns)
        ego_xy = self.xy[idx]
        ego_yaw = float(self.heading[idx])

        # Arc length along the path starting at idx; cum[k] = distance to idx+k.
        seg_lens = np.linalg.norm(np.diff(self.xy[idx:], axis=0), axis=1)
        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))

        out_world = []
        for d in distances:
            if cum[-1] <= d:
                out_world.append(self.xy[-1])
                continue
            k = int(np.searchsorted(cum, d))
            if k <= 0:
                out_world.append(self.xy[idx])
            else:
                t = (d - cum[k - 1]) / (cum[k] - cum[k - 1])
                p = self.xy[idx + k - 1] + t * (self.xy[idx + k] - self.xy[idx + k - 1])
                out_world.append(p)
        out_world = np.asarray(out_world)

        # World → ego: rotate by -ego_yaw. Ego axes: x forward, y left.
        delta = out_world - ego_xy
        c = math.cos(ego_yaw)
        s = math.sin(ego_yaw)
        x_ego = delta[:, 0] * c + delta[:, 1] * s
        y_ego = -delta[:, 0] * s + delta[:, 1] * c
        return np.column_stack([x_ego, y_ego])


def _load_gps_path(path: str) -> _GpsPath:
    data = np.load(path)
    return _GpsPath(
        timestamps_ns=data["timestamps_ns"].astype(np.int64),
        xy=data["xy"].astype(np.float64),
        heading=data["heading"].astype(np.float64),
    )


class TFv6VisionOnlyNode(Node):
    def __init__(self) -> None:
        super().__init__("tfv6_vision_only")

        # ---------- Parameters ----------
        self.declare_parameter("checkpoint_dir", "")
        self.declare_parameter(
            "camera_topics",
            [
                "/cameras/front/image_compressed",
                "/cameras/left/image_compressed",
                "/cameras/rear/image_compressed",
                "/cameras/right/image_compressed",
            ],
        )
        # Maps each of the 6 model slots (left-to-right in the stitched strip)
        # to an index into `camera_topics`. Default replicates front and rear.
        # If you know the training-time layout, set this accordingly.
        self.declare_parameter("camera_slot_mapping", [0, 0, 0, 2, 2, 2])

        # How to feed the 4 physical cameras into the 6 model slots:
        #   "duplicate"     -- pick each slot from camera_topics via
        #                      camera_slot_mapping (default 3xfront + 3xrear).
        #   "split_thirds"  -- split the front image horizontally into 3 strips
        #                      (left/mid/right) for slots 0-2, and the rear
        #                      image likewise for slots 3-5. camera_slot_mapping
        #                      is ignored. The 3 stitched fronts then look like
        #                      one wide frame, which is closer to the CARLA
        #                      6-cam training layout than naive duplication.
        self.declare_parameter("camera_input_mode", "duplicate")
        # In split_thirds mode, which entries of camera_topics supply the
        # front and rear images. Defaults match the canonical ordering above.
        self.declare_parameter("split_front_index", 0)
        self.declare_parameter("split_rear_index", 2)

        # Speed source: "vehicle_state" reads v_ego (km/h) from VehicleState;
        # "twist" reads magnitude of /gnss/velocity twist.linear.
        self.declare_parameter("speed_source", "vehicle_state")
        self.declare_parameter("vehicle_state_topic", "/vehicle/state")
        self.declare_parameter("twist_topic", "/gnss/velocity")

        # Planning inputs. command is forced to LANEFOLLOW.
        # If gps_path_file is set, target points are sampled forward along the
        # pre-extracted ego trajectory at these arc-length distances [m] from
        # the current pose. If empty, fall back to a straight line on ego x.
        self.declare_parameter("target_point_distances_m", [5.0, 6.0, 7.0]) #[2.0, 4.0, 6.0])
        self.declare_parameter("hardcoded_command", 4)
        self.declare_parameter("gps_path_file", "")
        # If set, append one JSONL record per inference tick with the camera
        # timestamp, ego speed, and predicted waypoints. Consumed offline by
        # compare_waypoints.py to compare against the driver's actual path.
        self.declare_parameter("waypoint_log_file", "")
        # If set, save the exact image fed to the model each tick -- the
        # stitched 6-slot strip after resize and the JPEG round-trip -- as
        # <stamp_ns>.jpg in this folder. Works in both 'duplicate' and
        # 'split_thirds' modes. The folder is created if missing.
        self.declare_parameter("input_image_dir", "")
        # Only used when waypoint_log_file is set: how long (wall-clock
        # seconds) without a new camera frame before we conclude the bag
        # has finished playing and stop running inference / writing the log.
        self.declare_parameter("bag_idle_timeout_s", 2.0)

        self.declare_parameter("inference_rate_hz", 5.0)
        self.declare_parameter("ego_frame_id", "base_link")
        self.declare_parameter("device", "cuda:0")

        ckpt_dir = self.get_parameter("checkpoint_dir").value
        if not ckpt_dir:
            raise RuntimeError(
                "Set parameter 'checkpoint_dir', e.g. "
                ".../outputs/checkpoints/vision_only"
            )

        # ---------- Build model ----------
        self.device = torch.device(self.get_parameter("device").value)
        with open(os.path.join(ckpt_dir, "config.json")) as f:
            cfg = json.load(f)
        cfg["radar_detection"] = False
        cfg["use_radars"] = False
        self.config = TrainingConfig(cfg)
        self.net = TFv6(self.device, self.config).to(self.device)

        weight_files = sorted(p for p in Path(ckpt_dir).iterdir() if p.suffix == ".pth")
        if not weight_files:
            raise RuntimeError(f"No .pth weights in {ckpt_dir}")
        state = torch.load(
            str(weight_files[0]), map_location=self.device, weights_only=True
        )
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
        missing, unexpected = self.net.load_state_dict(state, strict=False)
        radar_unexpected = [k for k in unexpected if k.startswith("radar_detector.")]
        non_radar_unexpected = [k for k in unexpected if not k.startswith("radar_detector.")]
        if missing:
            self.get_logger().warn(f"Missing weight keys: {missing[:5]} ...")
        if non_radar_unexpected:
            self.get_logger().warn(
                f"Unexpected (non-radar) weight keys: {non_radar_unexpected[:5]} ..."
            )
        self.get_logger().info(
            f"Loaded {weight_files[0].name} (skipped {len(radar_unexpected)} radar keys)"
        )
        self.net.eval()
        torch.backends.cudnn.benchmark = True

        # ---------- Camera decoders + frame cache ----------
        self.cam_topics = list(self.get_parameter("camera_topics").value)
        self.camera_input_mode = str(self.get_parameter("camera_input_mode").value)
        if self.camera_input_mode not in ("duplicate", "split_thirds"):
            raise RuntimeError(
                f"camera_input_mode must be 'duplicate' or 'split_thirds', got "
                f"{self.camera_input_mode!r}"
            )
        self.slot_mapping = [int(x) for x in self.get_parameter("camera_slot_mapping").value]
        if self.camera_input_mode == "duplicate":
            if len(self.slot_mapping) != NUM_MODEL_CAMS:
                raise RuntimeError(
                    f"camera_slot_mapping must have {NUM_MODEL_CAMS} entries, got {len(self.slot_mapping)}"
                )
            if max(self.slot_mapping) >= len(self.cam_topics) or min(self.slot_mapping) < 0:
                raise RuntimeError(
                    f"camera_slot_mapping {self.slot_mapping} indexes outside camera_topics ({len(self.cam_topics)})"
                )
        else:
            self.split_front_index = int(self.get_parameter("split_front_index").value)
            self.split_rear_index = int(self.get_parameter("split_rear_index").value)
            for idx, name in ((self.split_front_index, "split_front_index"),
                              (self.split_rear_index, "split_rear_index")):
                if idx < 0 or idx >= len(self.cam_topics):
                    raise RuntimeError(
                        f"{name}={idx} indexes outside camera_topics "
                        f"({len(self.cam_topics)} entries)"
                    )
        # One-time log on first stitched frame so the user can confirm sizes.
        self._logged_input_layout = False

        self._frame_lock = Lock()
        self._latest_frame: list[Optional[np.ndarray]] = [None] * len(self.cam_topics)
        self._latest_stamp_ns = 0
        # Wall-clock time of the last camera-stamp advance, used to detect
        # bag-playback end when waypoint_log_file is set.
        self._last_advance_wall_t: Optional[float] = None
        self._stopped = False
        self._decoders = [av.CodecContext.create("h264", "r") for _ in self.cam_topics]

        # ---------- Optional pre-extracted GPS path ----------
        gps_file = self.get_parameter("gps_path_file").value
        if gps_file:
            self.gps_path: Optional[_GpsPath] = _load_gps_path(gps_file)
            self.get_logger().info(
                f"Loaded GPS path: {len(self.gps_path.timestamps_ns)} samples "
                f"({gps_file})"
            )
        else:
            self.gps_path = None
            self.get_logger().warn(
                "gps_path_file not set; using straight-ahead synthetic TPs"
            )

        wp_log = self.get_parameter("waypoint_log_file").value
        self._wp_log = open(wp_log, "w") if wp_log else None
        self._bag_idle_timeout_s = float(
            self.get_parameter("bag_idle_timeout_s").value
        )
        if self._wp_log is not None:
            self.get_logger().info(
                f"Logging predicted waypoints to {wp_log}; will stop after "
                f"{self._bag_idle_timeout_s:.1f}s without a new camera frame"
            )

        img_dir = self.get_parameter("input_image_dir").value
        self._img_counter = 0
        if img_dir:
            self._input_image_dir: Optional[Path] = Path(img_dir)
            self._input_image_dir.mkdir(parents=True, exist_ok=True)
            self.get_logger().info(
                f"Saving model input images to {self._input_image_dir}"
            )
        else:
            self._input_image_dir = None

        for i, topic in enumerate(self.cam_topics):
            self.create_subscription(
                CompressedVideo,
                topic,
                lambda msg, idx=i: self._on_video(idx, msg),
                10,
            )

        # ---------- Speed source ----------
        self._speed_mps = 0.0
        speed_src = self.get_parameter("speed_source").value
        if speed_src == "vehicle_state":
            self.create_subscription(
                VehicleState,
                self.get_parameter("vehicle_state_topic").value,
                self._on_vehicle_state,
                10,
            )
        elif speed_src == "twist":
            self.create_subscription(
                TwistStamped,
                self.get_parameter("twist_topic").value,
                self._on_twist,
                10,
            )
        else:
            raise RuntimeError(f"speed_source must be 'vehicle_state' or 'twist', got {speed_src!r}")

        # ---------- Publishers + inference timer ----------
        self.path_pub = self.create_publisher(PathMsg, "/tfv6/predicted_path", 1)
        self.route_pub = self.create_publisher(PathMsg, "/tfv6/predicted_route", 1)
        self.target_speed_pub = self.create_publisher(Float32, "/tfv6/target_speed", 1)

        self.ego_frame_id = self.get_parameter("ego_frame_id").value

        rate = float(self.get_parameter("inference_rate_hz").value)
        self._inference_timer = self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(
            f"TFv6 ready. cams={self.cam_topics} slots={self.slot_mapping} "
            f"speed_src={speed_src} device={self.device} rate={rate}Hz"
        )

    # ---------- Sensor callbacks ----------

    def _on_video(self, idx: int, msg: CompressedVideo) -> None:
        if msg.format.lower() != "h264":
            self.get_logger().warn(f"Camera {idx} has format {msg.format!r}, expected h264")
            return
        try:
            packet = av.Packet(bytes(msg.data))
            decoded_any = False
            for frame in self._decoders[idx].decode(packet):
                bgr = frame.to_ndarray(format="bgr24")
                with self._frame_lock:
                    self._latest_frame[idx] = bgr
                decoded_any = True
            if decoded_any:
                # foxglove_msgs/CompressedVideo uses a top-level `timestamp`
                # field (not header.stamp).
                stamp_ns = (
                    msg.timestamp.sec * 10**9 + msg.timestamp.nanosec
                )
                with self._frame_lock:
                    if stamp_ns > self._latest_stamp_ns:
                        self._latest_stamp_ns = stamp_ns
                        self._last_advance_wall_t = time.monotonic()
        except av.AVError as exc:
            # h264 decoders drop frames until they see the first keyframe;
            # rosbag playback that starts mid-stream will trigger this.
            self.get_logger().debug(f"Camera {idx} decode error (waiting for keyframe?): {exc}")

    def _on_vehicle_state(self, msg: VehicleState) -> None:
        # v_ego is in km/h, see naplab-niro/msg/VehicleState.msg
        self._speed_mps = float(msg.v_ego) / 3.6

    def _on_twist(self, msg: TwistStamped) -> None:
        v = math.hypot(msg.twist.linear.x, msg.twist.linear.y)
        self._speed_mps = float(v)

    # ---------- Inference tick ----------

    @torch.inference_mode()
    def _tick(self) -> None:
        if self._stopped:
            return
        if (
            self._wp_log is not None
            and self._last_advance_wall_t is not None
            and (time.monotonic() - self._last_advance_wall_t)
            > self._bag_idle_timeout_s
        ):
            self.get_logger().info(
                f"No new camera frame for "
                f"{self._bag_idle_timeout_s:.1f}s -- assuming bag finished. "
                "Stopping inference."
            )
            self._inference_timer.cancel()
            if self._wp_log is not None:
                try:
                    self._wp_log.flush()
                    self._wp_log.close()
                except Exception:
                    pass
                self._wp_log = None
            self._stopped = True
            return

        with self._frame_lock:
            if self.camera_input_mode == "split_thirds":
                needed_idx = [self.split_front_index, self.split_rear_index]
            else:
                needed_idx = sorted(set(self.slot_mapping))
            if any(self._latest_frame[i] is None for i in needed_idx):
                missing = [self.cam_topics[i] for i in needed_idx if self._latest_frame[i] is None]
                self.get_logger().info(
                    f"Waiting for h264 keyframe on: {missing}", throttle_duration_sec=2.0
                )
                return
            if self.camera_input_mode == "split_thirds":
                front = self._latest_frame[self.split_front_index].copy()
                rear = self._latest_frame[self.split_rear_index].copy()
                cams_bgr = _split_thirds(front) + _split_thirds(rear)
            else:
                cams_bgr = [self._latest_frame[s].copy() for s in self.slot_mapping]
            stamp_ns = self._latest_stamp_ns

        if not self._logged_input_layout:
            if self.camera_input_mode == "split_thirds":
                fh, fw = front.shape[:2]
                rh, rw = rear.shape[:2]
                self.get_logger().info(
                    f"split_thirds: front {fw}x{fh} -> 3x{fw // 3}x{fh}, "
                    f"rear {rw}x{rh} -> 3x{rw // 3}x{rh}, "
                    f"each resized to {CAM_W}x{CAM_H} for the model"
                )
            else:
                shapes = [c.shape[:2] for c in cams_bgr]
                self.get_logger().info(
                    f"duplicate: slot sizes (HxW) = {shapes}, "
                    f"each resized to {CAM_W}x{CAM_H} for the model"
                )
            self._logged_input_layout = True

        speed = self._speed_mps
        stitched = self._stitch(cams_bgr)
        if self._input_image_dir is not None:
            self._save_input_image(stitched, stamp_ns)
        data = self._build_data_dict(stitched, speed, stamp_ns)
        pred = self.net(data)

        stamp = self.get_clock().now().to_msg()
        if pred.pred_future_waypoints is not None:
            self._publish_path(self.path_pub, pred.pred_future_waypoints[0], stamp)
        if pred.pred_route is not None:
            self._publish_path(self.route_pub, pred.pred_route[0], stamp)
        if pred.pred_target_speed_scalar is not None:
            self.target_speed_pub.publish(
                Float32(data=float(pred.pred_target_speed_scalar.item()))
            )

        if (
            self._wp_log is not None
            and stamp_ns > 0
            and pred.pred_future_waypoints is not None
        ):
            ts_val = (
                float(pred.pred_target_speed_scalar.item())
                if pred.pred_target_speed_scalar is not None
                else None
            )
            self._wp_log.write(
                json.dumps(
                    {
                        "stamp_ns": int(stamp_ns),
                        "speed_mps": float(speed),
                        "waypoints": pred.pred_future_waypoints[0].cpu().tolist(),
                        "target_speed_mps": ts_val,
                    }
                )
                + "\n"
            )
            self._wp_log.flush()

    # ---------- Pre / postprocessing ----------

    def _stitch(self, cams_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Return uint8 array (3, 384, 2304), RGB. Matches sensor_agent.tick()."""
        resized = []
        for img in cams_bgr:
            if img.shape[:2] != (CAM_H, CAM_W):
                img = cv2.resize(img, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)
            resized.append(img)
        stitched_bgr = np.concatenate(resized, axis=1)  # (384, 6*384=2304, 3) BGR
        stitched_rgb = cv2.cvtColor(stitched_bgr, cv2.COLOR_BGR2RGB)

        # JPEG q95 round-trip to match the train-test preprocessing.
        ok, jpg = cv2.imencode(
            ".jpg", stitched_rgb, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        )
        if not ok:
            raise RuntimeError("JPEG encode failed")
        decoded = cv2.imdecode(jpg, cv2.IMREAD_UNCHANGED)
        return np.transpose(decoded, (2, 0, 1))

    def _save_input_image(self, stitched_chw: np.ndarray, stamp_ns: int) -> None:
        """Save the exact (3,384,2304) RGB array fed to the model as a JPEG.

        Named <stamp_ns>.jpg so it joins with the waypoint log; falls back
        to a tick counter if no camera timestamp is available yet.
        """
        hwc_rgb = np.transpose(stitched_chw, (1, 2, 0)).astype(np.uint8)
        bgr = cv2.cvtColor(hwc_rgb, cv2.COLOR_RGB2BGR)
        name = (
            f"{int(stamp_ns)}.jpg"
            if stamp_ns > 0
            else f"tick_{self._img_counter:06d}.jpg"
        )
        self._img_counter += 1
        cv2.imwrite(
            str(self._input_image_dir / name),
            bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
        )

    def _build_data_dict(
        self, stitched_chw: np.ndarray, speed_mps: float, stamp_ns: int
    ) -> dict:
        rgb = torch.from_numpy(stitched_chw).to(self.device, dtype=torch.float32)[None]

        dists = [float(d) for d in self.get_parameter("target_point_distances_m").value]
        if len(dists) != 3:
            raise RuntimeError("target_point_distances_m must have exactly 3 entries")

        if self.gps_path is not None and stamp_ns > 0:
            tps_ego = self.gps_path.get_target_points_ego(stamp_ns, dists)
        else:
            tps_ego = np.asarray(
                [[dists[0], 0.0], [dists[1], 0.0], [dists[2], 0.0]],
                dtype=np.float64,
            )

        cmd = int(self.get_parameter("hardcoded_command").value)
        oh = command_to_one_hot(cmd)

        def tp(xy: np.ndarray) -> torch.Tensor:
            return torch.tensor(
                [[float(xy[0]), float(xy[1])]],
                device=self.device,
                dtype=torch.float32,
            )

        return {
            "rgb": rgb,
            "speed": torch.tensor([speed_mps], device=self.device, dtype=torch.float32),
            "command": torch.from_numpy(oh).to(self.device)[None],
            "next_command": torch.from_numpy(oh).to(self.device)[None],
            "target_point_previous": tp(tps_ego[0]),
            "target_point": tp(tps_ego[1]),
            "target_point_next": tp(tps_ego[2]),
            # The radar head stays wired in even with use_radar_detection=false;
            # we pass zeros so its forward pass succeeds. Planning ignores the result.
            "radar": torch.zeros((1, 300, 5), device=self.device, dtype=torch.float32),
        }

    def destroy_node(self) -> bool:
        if getattr(self, "_wp_log", None) is not None:
            try:
                self._wp_log.close()
            except Exception:
                pass
        return super().destroy_node()

    def _publish_path(self, pub, points_xy: torch.Tensor, stamp) -> None:
        msg = PathMsg()
        msg.header.stamp = stamp
        msg.header.frame_id = self.ego_frame_id
        for x, y in points_xy.cpu().tolist():
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.position.z = 0.0
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        pub.publish(msg)


def main() -> None:
    rclpy.init()
    node = TFv6VisionOnlyNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
