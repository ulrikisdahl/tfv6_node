# naplab-niro

ROS2 package for running the TFv6 vision-only autonomous-driving model on
real-world data recorded from the Kia Niro self-driving car. The model is
trained in CARLA, so this package's main job is the plumbing needed to feed
a real rosbag (4 cameras, GNSS, vehicle state) into the model and to
sanity-check what it predicts.

This README only covers the tooling we added for the TFv6 inference path.
The original C++ nodes (`gnss_node`, `comma_node`, `path_follower_node`,
`dashboard_server.py`) are unchanged and launched via the existing
`launch/car_control_all.launch.py`.

## Prerequisites

- ROS 2 **jazzy** sourced (`source /opt/ros/jazzy/setup.bash`).
- The workspace built and sourced:
  ```
  colcon build --packages-select car_control
  source install/setup.bash
  ```
  Python scripts are installed via `install(PROGRAMS ...)`, so any edit to
  `scripts/*.py` requires a rebuild unless the workspace was built with
  `--symlink-install`.
- Python deps for inference / decoding: `torch`, `av` (PyAV), `cv2`,
  `numpy`, `matplotlib`. Use the system `/usr/bin/python3` (3.12) — the
  project `.venv` does not have `rosbag2_py`.
- A rosbag with the expected topics in `rosbag/` (mcap or sqlite3). Default
  layout assumes:
  - `/cameras/{front,left,rear,right}/image_compressed` (foxglove_msgs/CompressedVideo, h264)
  - `/vehicle/state` (`car_control/VehicleState`, with `v_ego` in km/h)
  - `/gnss/odometry` (nav_msgs/Odometry) or `/gnss/pose`
- The `LEAD_PROJECT_ROOT` env var pointing at the TFv6 repo (defaults to
  `/home/ulrikyi/master/sim/mixture-of-styles`).

## End-to-end pipeline

The pipeline is three steps, each producing an artifact used by the next:

```
rosbag  --(extract_gps_path)-->  gps_path.npz
   |                                  |
   |--(ros2 run tfv6_node)------------+--> /tfv6/predicted_path
                                      |    /tfv6/predicted_route
                                      |    /tfv6/target_speed
                                      |    + optional waypoint log + input images
                                      v
                              compare_waypoints.py
                              plot_target_speed.py
```

## 1. Extract the driver's trajectory — `extract_gps_path.py`

Reads the GNSS topic once and writes a single `.npz` (`timestamps_ns`,
`xy`, `heading`, `altitude`) used both by the inference node (to synthesize
target points along the recorded route) and by the offline plotters (as the
ground-truth trajectory for ADE/FDE).

```
python3 scripts/extract_gps_path.py \
    --bag    rosbag/ \
    --output rosbag/gps_path.npz
```

Optional: `--topic /gnss/pose` if the bag has no `/gnss/odometry`. Prints
total duration and arc length when done.

To eyeball the path itself (and the sampled target points the node will
feed the model), use:

```
python3 scripts/visualize_gps_path.py --path rosbag/gps_path.npz \
    --tp-distances 2 4 6 --tick-stride 30 --output viz/gps.png
```

## 2. Run TFv6 inference — `tfv6_node.py`

Subscribes to the camera and speed topics, runs TFv6 at a fixed rate
(`inference_rate_hz`, default 5 Hz), and publishes:

- `/tfv6/predicted_path`  — `nav_msgs/Path`, future waypoints in ego frame
- `/tfv6/predicted_route` — `nav_msgs/Path`, route checkpoints in ego frame
- `/tfv6/target_speed`    — `std_msgs/Float32`, scalar m/s

Minimum invocation:

```
ros2 run car_control tfv6_node.py --ros-args \
    -p checkpoint_dir:=/path/to/outputs/checkpoints/vision_only \
    -p gps_path_file:=rosbag/gps_path.npz
```

In a separate terminal, play the bag:

```
ros2 bag play rosbag/
```

### Important parameters

| Parameter | Default | Notes |
|---|---|---|
| `checkpoint_dir` | *(required)* | Directory containing `config.json` and a single `*.pth`. |
| `gps_path_file` | `""` | If empty, target points are placed straight ahead on the ego x-axis (smoke-test only). |
| `inference_rate_hz` | `5.0` | Timer rate for the inference tick. |
| `device` | `"cuda:0"` | Pass `cpu` for laptop debug. |
| `speed_source` | `"vehicle_state"` | Alternative: `"twist"` (reads `/gnss/velocity`). |
| `target_point_distances_m` | `[2, 4, 6]` | Arc-length lookaheads for the three TPs. Must have exactly 3 entries. |

### Camera-input modes

The model expects 6 cameras stitched into a 2304×384 RGB strip; the bag
only has 4. `camera_input_mode` selects how to bridge that gap:

- `duplicate` (default) — pick each of the 6 model slots from
  `camera_topics` via `camera_slot_mapping` (default `[0,0,0,2,2,2]` =
  3×front, 3×rear).
- `split_thirds` — split the front image horizontally into 3 strips
  (left/mid/right) for slots 0-2, and the rear image likewise for slots
  3-5. Closer to the CARLA wide-stitched layout. `camera_slot_mapping` is
  ignored; `split_front_index` / `split_rear_index` pick which entries of
  `camera_topics` to split (defaults 0 = front, 2 = rear).

Example:

```
ros2 run car_control tfv6_node.py --ros-args \
    -p checkpoint_dir:=... \
    -p gps_path_file:=rosbag/gps_path.npz \
    -p camera_input_mode:=split_thirds
```

The node logs the per-slot resolution before/after resize on the first tick
so you can confirm what the model actually sees.

### Optional logging

| Parameter | Effect |
|---|---|
| `waypoint_log_file:=/tmp/predicted_waypoints.jsonl` | Writes one JSON line per tick: `stamp_ns`, `speed_mps`, `waypoints` (8×2), `target_speed_mps`. Consumed by `compare_waypoints.py` and `plot_target_speed.py`. |
| `input_image_dir:=/tmp/model_inputs` | Saves the exact stitched 2304×384 RGB image fed to the model as `<stamp_ns>.jpg` per tick. Works in both camera modes. Folder is created if missing. Filenames join with the waypoint log. |

## 3. Compare predictions vs the driver — `compare_waypoints.py`

Pairs each waypoint-log entry with the driver's trajectory at the same
wall-clock times (linearly interpolated from `gps_path.npz`), transforms
the driver positions into the ego frame at the tick pose, and reports
ADE / FDE plus a BEV grid of per-tick overlays.

```
python3 scripts/compare_waypoints.py \
    --log    /tmp/predicted_waypoints.jsonl \
    --path   rosbag/gps_path.npz \
    --output /tmp/wp_compare.png
```

- **ADE** = mean Euclidean distance between predicted and driver waypoints
  over the 8-step horizon (one number per tick).
- **FDE** = error at the final waypoint (step 8 ≈ 2.0 s ≈ 10 m ahead).
  Each subplot title shows `ADE`, `FDE`, and the predicted target speed.

Useful flags:

| Flag | Effect |
|---|---|
| `--dt 0.25` | Time between predicted waypoints (CARLA-mode TFv6 default). |
| `--grid R C` | Subplot grid (default 4×4); ticks are evenly sampled across the log. |
| `--bag rosbag/ --camera-topic /cameras/front/image_compressed` | Decode the matching front-camera frame for every plotted tick and show it next to the BEV plot (every other column). Requires the ROS env sourced. |
| `--min-heading-change-deg 5` | Keep only ticks where the driver turned at least 5° over the horizon — filters out straight-line driving. |

Caveat: `compare_waypoints.py` treats the driver as ground truth. The model
predicts in the ego BEV frame (x forward, y right, meters), re-anchored to
the ego every tick — not in the GNSS/ENU frame the path file is stored
in. The conversion happens here and in the node; both currently use the
ROS-convention `y = left` rotation, so on sharp turns the lateral
component of ADE/FDE is mirrored relative to the model's training
convention. Treat the metric as a smell test, not a benchmark.

## 4. Speed-over-time plot — `plot_target_speed.py`

Standalone time-series of predicted target speed vs actual ego speed,
read from the same waypoint log.

```
python3 scripts/plot_target_speed.py \
    --log    /tmp/predicted_waypoints.jsonl \
    --output /tmp/speed.png
```

Both lines come from the inference log so they share a tick rate; pauses
longer than 2× the median tick interval are broken with NaN so the plot
doesn't draw a spurious diagonal across the gap.

## Quick reference

```bash
# Build / source
colcon build --packages-select car_control
source install/setup.bash

# (Once per bag) Extract the driver path
python3 scripts/extract_gps_path.py --bag rosbag/ --output rosbag/gps_path.npz

# Run inference with full logging
ros2 run car_control tfv6_node.py --ros-args \
    -p checkpoint_dir:=/path/to/checkpoint \
    -p gps_path_file:=rosbag/gps_path.npz \
    -p waypoint_log_file:=/tmp/predicted_waypoints.jsonl \
    -p input_image_dir:=/tmp/model_inputs

# In another terminal
ros2 bag play rosbag/

# After playback finishes, evaluate
python3 scripts/compare_waypoints.py \
    --log /tmp/predicted_waypoints.jsonl \
    --path rosbag/gps_path.npz \
    --bag rosbag/ \
    --output /tmp/wp_compare.png

python3 scripts/plot_target_speed.py \
    --log /tmp/predicted_waypoints.jsonl \
    --output /tmp/speed.png
```
