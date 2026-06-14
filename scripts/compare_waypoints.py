#!/usr/bin/env python3
"""Compare predicted waypoints against the driver's actual trajectory.

Pairs each entry in the TFv6 waypoint log (produced by tfv6_node.py when
`waypoint_log_file` is set) with the driver's recorded GNSS trajectory at
the same wall-clock times. Driver poses are linearly interpolated at the
predicted waypoint timestamps (tick_t + i*dt for i=1..N), transformed
into the ego frame at the tick pose, then plotted overlaid on the
predicted waypoints. ADE and FDE (relative to the driver, treated as
ground truth) are printed and shown per-tick.

The model is assumed to predict at fixed temporal spacing (CARLA-mode
TFv6: 8 waypoints at 4 Hz, dt = 0.25 s). Pass --dt if you trained with a
different cadence.

Usage:
    python3 compare_waypoints.py \\
        --log    /path/to/predicted_waypoints.jsonl \\
        --path   /path/to/gps_path.npz
    python3 compare_waypoints.py --log ... --path ... --dt 0.5 --grid 3 4
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _interp_pose(ts: np.ndarray, xy: np.ndarray, t_query: int) -> np.ndarray:
    """Linear interpolation of (x, y) at a query nanosecond timestamp."""
    if t_query <= ts[0]:
        return xy[0]
    if t_query >= ts[-1]:
        return xy[-1]
    k = int(np.searchsorted(ts, t_query))  # ts[k-1] <= t_query < ts[k]
    span = float(ts[k] - ts[k - 1])
    alpha = (t_query - ts[k - 1]) / span if span > 0 else 0.0
    return xy[k - 1] + alpha * (xy[k] - xy[k - 1])


def _nearest_idx(ts: np.ndarray, t: int) -> int:
    idx = int(np.searchsorted(ts, t))
    if idx <= 0:
        return 0
    if idx >= len(ts):
        return len(ts) - 1
    return idx - 1 if (t - ts[idx - 1]) <= (ts[idx] - t) else idx


def world_to_ego(p_world: np.ndarray, ego_xy: np.ndarray, ego_yaw: float) -> np.ndarray:
    """World → ego frame (x forward, y left), matching tfv6_node.py."""
    delta = p_world - ego_xy
    c, s = math.cos(ego_yaw), math.sin(ego_yaw)
    x_ego = delta[..., 0] * c + delta[..., 1] * s
    y_ego = -delta[..., 0] * s + delta[..., 1] * c
    return np.stack([x_ego, y_ego], axis=-1)


def heading_change_deg(
    ts: np.ndarray, heading: np.ndarray, stamp_ns: int, horizon_s: float
) -> float:
    """Absolute change in driver heading between stamp_ns and stamp_ns+horizon.

    Returns NaN if the horizon falls outside the GNSS log. Wraps to [-pi, pi]
    so a heading that crosses the ±pi seam doesn't blow up.
    """
    end_t = stamp_ns + int(round(horizon_s * 1e9))
    if stamp_ns < ts[0] or end_t > ts[-1]:
        return float("nan")
    i0 = _nearest_idx(ts, stamp_ns)
    i1 = _nearest_idx(ts, end_t)
    dh = float(heading[i1] - heading[i0])
    dh = (dh + math.pi) % (2 * math.pi) - math.pi
    return abs(math.degrees(dh))


def driver_waypoints_ego(
    ts: np.ndarray,
    xy: np.ndarray,
    heading: np.ndarray,
    stamp_ns: int,
    dt_s: float,
    n: int,
) -> np.ndarray | None:
    """Sample driver pose at stamp_ns + i*dt for i=1..n in the ego frame.

    Returns None when the last requested timestamp falls outside the GNSS
    log (the bag's start/end), since extrapolation would invent data.
    """
    last_t = stamp_ns + int(round(n * dt_s * 1e9))
    if stamp_ns < ts[0] or last_t > ts[-1]:
        return None
    idx0 = _nearest_idx(ts, stamp_ns)
    ego_xy = xy[idx0]
    ego_yaw = float(heading[idx0])
    targets_t = stamp_ns + np.arange(1, n + 1) * int(round(dt_s * 1e9))
    sampled = np.stack(
        [_interp_pose(ts, xy, int(t)) for t in targets_t], axis=0
    )
    return world_to_ego(sampled, ego_xy, ego_yaw)


def load_camera_frames(
    bag_path: str, topic: str, target_ts_ns: list[int]
) -> dict[int, np.ndarray]:
    """Decode the camera frames whose timestamps best match `target_ts_ns`.

    Stream-decodes the bag once, keeping only the closest-stamp frame per
    target. Imports ROS/PyAV lazily so the script still runs without `--bag`.
    Requires the ROS env to be sourced (rosbag2_py / rclpy / av).
    """
    import av
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    storage_id = "mcap" if any(Path(bag_path).glob("*.mcap")) else "sqlite3"
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=bag_path, storage_id=storage_id),
        rosbag2_py.ConverterOptions("", ""),
    )
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if topic not in types:
        raise SystemExit(f"Camera topic {topic!r} not in bag {bag_path}")
    msg_cls = get_message(types[topic])
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    decoder = av.CodecContext.create("h264", "r")

    targets = np.asarray(sorted(target_ts_ns), dtype=np.int64)
    best_diff = np.full(len(targets), np.iinfo(np.int64).max, dtype=np.int64)
    best_frame: list[np.ndarray | None] = [None] * len(targets)
    cutoff = int(targets[-1]) + 2 * 10**9  # 2s slack past the last target

    while reader.has_next():
        recv_topic, raw, _ = reader.read_next()
        if recv_topic != topic:
            continue
        msg = deserialize_message(raw, msg_cls)
        msg_ts = msg.timestamp.sec * 10**9 + msg.timestamp.nanosec
        try:
            for fr in decoder.decode(av.Packet(bytes(msg.data))):
                bgr = fr.to_ndarray(format="bgr24")
                # update best match across all targets
                diffs = np.abs(targets - msg_ts)
                better = diffs < best_diff
                for i in np.nonzero(better)[0]:
                    best_diff[i] = diffs[i]
                    best_frame[i] = bgr
        except av.AVError:
            continue
        if msg_ts > cutoff:
            break

    return {int(t): f for t, f in zip(targets, best_frame) if f is not None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", required=True, help="JSONL of predicted waypoints")
    ap.add_argument("--path", required=True, help="gps_path.npz from extract_gps_path.py")
    ap.add_argument(
        "--dt",
        type=float,
        default=0.25,
        help="Seconds between predicted waypoints (CARLA-mode TFv6 default: 0.25)",
    )
    ap.add_argument(
        "--grid",
        type=int,
        nargs=2,
        default=[4, 4],
        metavar=("ROWS", "COLS"),
        help="Subplot grid size; ticks are uniformly sampled across the log",
    )
    ap.add_argument(
        "--bag",
        default="",
        help="If set, decode the matching front-camera frame for each plotted "
        "tick and show it alongside the waypoint plot. Requires the ROS env "
        "to be sourced (rosbag2_py + av).",
    )
    ap.add_argument(
        "--camera-topic",
        default="/cameras/front/image_compressed",
        help="Camera topic to decode when --bag is set.",
    )
    ap.add_argument(
        "--min-heading-change-deg",
        type=float,
        default=0.0,
        help="Keep only ticks where the driver's heading changed at least "
        "this many degrees over the prediction horizon. Filters out straight "
        "driving so the grid shows turning examples. 0 = no filter.",
    )
    ap.add_argument("--output", default="", help="If set, save figure here instead of showing")
    args = ap.parse_args()

    entries = []
    with open(args.log) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    if not entries:
        raise SystemExit(f"Empty log: {args.log}")

    data = np.load(args.path)
    ts = data["timestamps_ns"].astype(np.int64)
    xy = data["xy"].astype(np.float64)
    heading = data["heading"].astype(np.float64)

    pairs = []  # (entry_idx, pred_ego (n,2), driver_ego (n,2))
    skipped = 0
    for i, e in enumerate(entries):
        pred = np.asarray(e["waypoints"], dtype=np.float64)
        if pred.ndim != 2 or pred.shape[1] != 2:
            skipped += 1
            continue
        drv = driver_waypoints_ego(
            ts, xy, heading, int(e["stamp_ns"]), args.dt, pred.shape[0]
        )
        if drv is None:
            skipped += 1
            continue
        pairs.append((i, pred, drv))

    if not pairs:
        raise SystemExit(
            "No log entry had a fully-covered future horizon in the GNSS path. "
            "Check that --log and --path come from the same bag and that --dt "
            "matches the model's training cadence."
        )

    if args.min_heading_change_deg > 0.0:
        before = len(pairs)
        filtered = []
        for entry_idx, pred, drv in pairs:
            hc = heading_change_deg(
                ts, heading,
                int(entries[entry_idx]["stamp_ns"]),
                pred.shape[0] * args.dt,
            )
            if not math.isnan(hc) and hc >= args.min_heading_change_deg:
                filtered.append((entry_idx, pred, drv))
        pairs = filtered
        print(
            f"Steering filter: kept {len(pairs)}/{before} pairs with "
            f"|Δheading| >= {args.min_heading_change_deg:.1f}° over the "
            f"{pred.shape[0] * args.dt:.1f}s horizon"
        )
        if not pairs:
            raise SystemExit(
                "Steering filter removed all pairs; lower --min-heading-change-deg."
            )

    errs = np.stack(
        [np.linalg.norm(pred - drv, axis=1) for _, pred, drv in pairs], axis=0
    )  # (n_ticks, n_waypoints)
    ade = errs.mean(axis=1)
    fde = errs[:, -1]
    print(
        f"Compared {len(pairs)} of {len(entries)} log entries "
        f"(skipped {skipped} -- outside GNSS time range or malformed)"
    )
    print(
        f"  ADE: mean={ade.mean():.2f}m  median={np.median(ade):.2f}m  "
        f"p90={np.percentile(ade, 90):.2f}m"
    )
    print(
        f"  FDE: mean={fde.mean():.2f}m  median={np.median(fde):.2f}m  "
        f"p90={np.percentile(fde, 90):.2f}m"
    )

    rows, cols = args.grid
    n_plots = min(rows * cols, len(pairs))
    sel = np.linspace(0, len(pairs) - 1, n_plots).round().astype(int)

    frame_map: dict[int, np.ndarray] = {}
    if args.bag:
        wanted_ts = [int(entries[pairs[k][0]]["stamp_ns"]) for k in sel]
        print(f"Decoding {len(wanted_ts)} camera frames from {args.bag} ...")
        frame_map = load_camera_frames(args.bag, args.camera_topic, wanted_ts)
        print(f"  matched {len(frame_map)}/{len(wanted_ts)} frames")

    show_cam = bool(frame_map)
    fig_cols = cols * 2 if show_cam else cols
    fig, axes = plt.subplots(
        rows, fig_cols,
        figsize=(3 * fig_cols, 3 * rows),
        squeeze=False,
    )
    for ax in axes.flat:
        ax.set_visible(False)

    for n, k in enumerate(sel):
        r_idx, c_idx = divmod(n, cols)
        if show_cam:
            ax_img = axes[r_idx, 2 * c_idx]
            ax_plot = axes[r_idx, 2 * c_idx + 1]
            ax_img.set_visible(True)
            ts_key = int(entries[pairs[k][0]]["stamp_ns"])
            frame = frame_map.get(ts_key)
            if frame is not None:
                ax_img.imshow(frame[..., ::-1])  # BGR -> RGB
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            ax_img.set_title(f"tick {pairs[k][0]} front cam", fontsize=9)
        else:
            ax_plot = axes[r_idx, c_idx]

        ax_plot.set_visible(True)
        _, pred, drv = pairs[k]
        # BEV convention: right positive on x, forward positive on y
        # (ego frame: x forward, y left → flip y to get right-positive).
        ax_plot.plot(-pred[:, 1], pred[:, 0], "o-", color="tab:blue",
                     markersize=4, linewidth=1.5, label="predicted")
        ax_plot.plot(-drv[:, 1], drv[:, 0], "o-", color="tab:red",
                     markersize=4, linewidth=1.5, label="driver")
        ax_plot.scatter([0], [0], marker="^", s=70, color="black", zorder=5)
        ax_plot.axhline(0, color="lightgray", linewidth=0.5, zorder=0)
        ax_plot.axvline(0, color="lightgray", linewidth=0.5, zorder=0)
        ax_plot.set_aspect("equal", adjustable="datalim")
        ax_plot.grid(True, alpha=0.3)
        v_tgt = entries[pairs[k][0]].get("target_speed_mps")
        v_str = f"  v*={v_tgt:.2f}m/s" if v_tgt is not None else ""
        ax_plot.set_title(
            f"tick {pairs[k][0]}  ADE={ade[k]:.2f}m  FDE={errs[k, -1]:.2f}m"
            f"{v_str}",
            fontsize=9,
        )

    # Shared labels + single legend (only on the plot axes, not the cam tiles)
    plot_col_idxs = (
        [2 * c + 1 for c in range(cols)] if show_cam else list(range(cols))
    )
    for c in plot_col_idxs:
        if axes[-1, c].get_visible():
            axes[-1, c].set_xlabel("right [m]")
    first_plot_col = plot_col_idxs[0]
    for r in range(rows):
        if axes[r, first_plot_col].get_visible():
            axes[r, first_plot_col].set_ylabel("forward [m]")
    legend_ax = next(
        axes[r_idx, c]
        for r_idx in range(rows) for c in plot_col_idxs
        if axes[r_idx, c].get_visible()
    )
    handles, labels = legend_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    fig.suptitle(
        f"Predicted vs driver waypoints "
        f"(N={len(pairs)} ticks; dt={args.dt}s; "
        f"ADE mean={ade.mean():.2f}m, FDE mean={fde.mean():.2f}m)",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=150)
        print(f"Saved figure to {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
